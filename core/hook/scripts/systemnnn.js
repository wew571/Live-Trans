(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "systemnnn:text";
  const HOOK_NAME = "SystemNNN";
  const PRIMARY_LABEL = "SystemNNN · Lời thoại (systemnnn:text)";

  const PRIMARY_FLUSH_MS = 10;
  const BURST_GROUP_MS = 25;
  const REDRAW_DEDUP_MS = 1100;
  const MAX_LINE_BYTES = 1024;
  const MAX_TEXT_SECTION_BYTES = 4 * 1024 * 1024;
  const CHUNK_SIZE = 256 * 1024;
  const MIN_USER_ADDR = ptr("0x10000");

  const BACKLOG_RTTI = ".?AVCCommonBackLog@@";
  const PRINTMSG_RTTI = ".?AVCCommonPrintMessage@@";
  const SELECTMSG_RTTI = ".?AVCCommonSelectMessage@@";
  const GAMECB_RTTI = ".?AVCGameCallBack@@";
  const GAME_RTTI = ".?AVCGame@@";

  let modules;
  try {
    modules = Process.enumerateModules();
  } catch (_e) {
    return;
  }
  if (!modules || modules.length === 0) {
    return;
  }

  const mainExe = modules[0];
  const mainBase = mainExe && mainExe.base ? mainExe.base : null;
  const mainSize = mainExe && typeof mainExe.size === "number" ? mainExe.size : 0;
  const mainEnd = mainBase && mainSize > 0 ? mainBase.add(mainSize) : null;
  if (!mainBase || !mainEnd) {
    return;
  }

  const meta =
    typeof RT.parsePeMetadata === "function"
      ? RT.parsePeMetadata(mainBase, mainSize)
      : null;
  if (!meta || meta.isX64 || Process.arch !== "ia32" || !meta.sections || meta.sections.length === 0) {
    return;
  }

  const baseU32 = mainBase.toUInt32() >>> 0;

  let active = true;
  const attachedAddrs = new Set();

  // Multi-line dialogue burst accumulator (SystemNNN pushes all lines of a box within 0..1ms).
  let burstLines = [];
  let burstTimer = null;

  let lastCommittedRawHex = "";
  let lastCommittedSpeakerHex = "";
  let lastCommittedTs = 0;

  RT.registerCleanup(function () {
    active = false;
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
      burstTimer = null;
    }
    burstLines = [];
    lastCommittedRawHex = "";
    lastCommittedSpeakerHex = "";
    lastCommittedTs = 0;
    attachedAddrs.clear();
  });

  // ---------------------------------------------------------------------------
  // PE32 Section & Clean-Room MSVC x86 RTTI Helpers
  // ---------------------------------------------------------------------------

  function classifySections() {
    const codeSecs = [];
    const dataSecs = [];
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      if (!sec || !sec.span) {
        continue;
      }
      const lower = (sec.name || "").toLowerCase();
      const isExec = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      if (isExec) {
        codeSecs.push(sec);
      }
      if (
        lower.indexOf("rdata") !== -1 ||
        lower === ".data" ||
        (!isExec && lower !== ".reloc" && lower !== ".rsrc")
      ) {
        dataSecs.push(sec);
      }
    }
    return { codeSecs: codeSecs, dataSecs: dataSecs };
  }

  function isRvaInSections(rva, secs) {
    if (rva <= 0) {
      return false;
    }
    for (let i = 0; i < secs.length; i++) {
      const sec = secs[i];
      if (rva >= sec.rva && rva < sec.rva + sec.span) {
        return true;
      }
    }
    return false;
  }

  function encodeAsciiNull(str) {
    const out = new Uint8Array(str.length + 1);
    for (let i = 0; i < str.length; i++) {
      out[i] = str.charCodeAt(i) & 0xff;
    }
    out[str.length] = 0;
    return out;
  }

  function findPatternRvasInSections(secs, needle, requirePrevZero) {
    const hits = [];
    const seen = new Set();
    const nLen = needle.length;
    if (nLen === 0) {
      return hits;
    }
    const firstByte = needle[0];
    const overlap = Math.max(64, nLen + 8);

    for (let sIdx = 0; sIdx < secs.length; sIdx++) {
      const sec = secs[sIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mainBase.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const view = new Uint8Array(ab);
          const limit = view.length - nLen;
          const startPos = offset > 0 && requirePrevZero ? 1 : 0;
          for (let pos = startPos; pos <= limit; pos++) {
            if (view[pos] !== firstByte) {
              continue;
            }
            if (requirePrevZero && offset + pos > 0 && pos > 0 && view[pos - 1] !== 0) {
              continue;
            }
            let matched = true;
            for (let k = 1; k < nLen; k++) {
              if (view[pos + k] !== needle[k]) {
                matched = false;
                break;
              }
            }
            if (matched) {
              const rva = sec.rva + offset + pos;
              if (!seen.has(rva)) {
                seen.add(rva);
                hits.push(rva);
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - overlap;
      }
    }
    return hits;
  }

  function readVtableSlots(vtableRva, codeSecs, maxSlots) {
    const slots = [];
    const cap = maxSlots || 160;
    for (let idx = 0; idx < cap; idx++) {
      let fnPtr;
      try {
        fnPtr = mainBase.add(vtableRva + idx * 4).readPointer();
      } catch (_e) {
        break;
      }
      if (fnPtr.compare(mainBase) < 0 || fnPtr.compare(mainEnd) >= 0) {
        break;
      }
      const fnRva = fnPtr.sub(mainBase).toInt32();
      if (!isRvaInSections(fnRva, codeSecs)) {
        break;
      }
      slots.push(fnRva);
    }
    return slots;
  }

  function findMsvcRttiVtableX86(secs, className) {
    const needle = encodeAsciiNull(className);
    const nameRvas = findPatternRvasInSections(secs.dataSecs, needle, true);
    if (nameRvas.length === 0) {
      return null;
    }

    const tdVaSet = new Set();
    for (let i = 0; i < nameRvas.length; i++) {
      const tdRva = nameRvas[i] - 8;
      if (tdRva > 0) {
        tdVaSet.add((baseU32 + tdRva) >>> 0);
      }
    }

    const colVaSet = new Set();
    for (let sIdx = 0; sIdx < secs.dataSecs.length; sIdx++) {
      const sec = secs.dataSecs[sIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mainBase.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const dv = new DataView(ab);
          const limit = ab.byteLength - 20;
          for (let pos = 0; pos <= limit; pos += 4) {
            if (
              dv.getUint32(pos, true) === 0 &&
              dv.getUint32(pos + 4, true) === 0 &&
              dv.getUint32(pos + 8, true) === 0 &&
              tdVaSet.has(dv.getUint32(pos + 12, true) >>> 0)
            ) {
              const colRva = sec.rva + offset + pos;
              colVaSet.add((baseU32 + colRva) >>> 0);
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - 64;
      }
    }

    if (colVaSet.size === 0) {
      return null;
    }

    for (let sIdx = 0; sIdx < secs.dataSecs.length; sIdx++) {
      const sec = secs.dataSecs[sIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mainBase.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const dv = new DataView(ab);
          const limit = ab.byteLength - 8;
          for (let pos = 0; pos <= limit; pos += 4) {
            const candVa = dv.getUint32(pos, true) >>> 0;
            if (!colVaSet.has(candVa)) {
              continue;
            }
            const vtRva = sec.rva + offset + pos + 4;
            const slots = readVtableSlots(vtRva, secs.codeSecs, 160);
            if (slots.length > 0) {
              return {
                vtableRva: vtRva,
                vtablePtr: mainBase.add(vtRva),
                slots: slots,
              };
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - 64;
      }
    }
    return null;
  }

  function bestCluster(values, maxSpan) {
    const uniq = Array.from(new Set(values)).sort(function (a, b) {
      return a - b;
    });
    let best = [];
    for (let i = 0; i < uniq.length; i++) {
      const start = uniq[i];
      const cluster = [start];
      for (let j = i + 1; j < uniq.length; j++) {
        if (uniq[j] - start <= maxSpan) {
          cluster.push(uniq[j]);
        } else {
          break;
        }
      }
      if (cluster.length > best.length) {
        best = cluster;
      }
    }
    return best;
  }

  function loadPrimaryCodeSection(codeSecs) {
    let chosen = null;
    for (let i = 0; i < codeSecs.length; i++) {
      const sec = codeSecs[i];
      if ((sec.name || "").toLowerCase() === ".text") {
        chosen = sec;
        break;
      }
    }
    if (!chosen && codeSecs.length > 0) {
      chosen = codeSecs[0];
    }
    if (!chosen || !chosen.span) {
      return null;
    }
    const span = Math.min(chosen.span, MAX_TEXT_SECTION_BYTES);
    const bytes = new Uint8Array(span);
    let offset = 0;
    while (offset < span) {
      const take = Math.min(CHUNK_SIZE, span - offset);
      try {
        const ab = mainBase.add(chosen.rva + offset).readByteArray(take);
        if (ab) {
          bytes.set(new Uint8Array(ab), offset);
        }
      } catch (_e) {
        // Leave unread tail bytes as 0.
      }
      offset += take;
    }
    return {
      rva: chosen.rva,
      span: span,
      bytes: bytes,
      dv: new DataView(bytes.buffer),
    };
  }

  // ---------------------------------------------------------------------------
  // Zero-AOB Clean-Room Discovery of CCommonBackLog::AddMessage
  // ---------------------------------------------------------------------------

  function discoverBackLogAddMessage(secs) {
    const blVt = findMsvcRttiVtableX86(secs, BACKLOG_RTTI);
    if (!blVt || !blVt.slots || blVt.slots.length === 0) {
      return null;
    }
    const pmVt = findMsvcRttiVtableX86(secs, PRINTMSG_RTTI);
    const smVt = findMsvcRttiVtableX86(secs, SELECTMSG_RTTI);
    const gameVt =
      findMsvcRttiVtableX86(secs, GAMECB_RTTI) ||
      findMsvcRttiVtableX86(secs, GAME_RTTI);
    if (!gameVt || !gameVt.slots || gameVt.slots.length === 0) {
      return null;
    }

    const sharedSet = new Set();
    if (pmVt && pmVt.slots) {
      for (let i = 0; i < pmVt.slots.length; i++) {
        sharedSet.add(pmVt.slots[i]);
      }
    }
    if (smVt && smVt.slots) {
      for (let i = 0; i < smVt.slots.length; i++) {
        sharedSet.add(smVt.slots[i]);
      }
    }

    const blOwn = [];
    for (let i = 0; i < blVt.slots.length; i++) {
      if (!sharedSet.has(blVt.slots[i])) {
        blOwn.push(blVt.slots[i]);
      }
    }
    const blCluster = bestCluster(blOwn.length > 0 ? blOwn : blVt.slots, 0x4000);
    const gCluster = bestCluster(gameVt.slots, 0x20000);
    if (blCluster.length === 0 || gCluster.length === 0) {
      return null;
    }

    const code = loadPrimaryCodeSection(secs.codeSecs);
    if (!code || code.span < 0x40) {
      return null;
    }
    const trva = code.rva;
    const tend = trva + code.span;
    const tb = code.bytes;
    const dv = code.dv;

    const blMin = Math.max(trva, blCluster[0] - 0x1000);
    const blMax = Math.min(tend, blCluster[blCluster.length - 1] + 0x2000);
    const gMin = Math.max(trva, gCluster[0] - 0x4000);
    const gMax = Math.min(tend, gCluster[gCluster.length - 1] + 0x4000);

    // Collect direct E8 (`call`) and E9 (`jmp` tail-call) callers for targets inside [blMin..blMax].
    const callers = new Map();
    for (let i = 0; i <= tb.length - 5; i++) {
      const op = tb[i];
      if (op !== 0xe8 && op !== 0xe9) {
        continue;
      }
      const rel = dv.getInt32(i + 1, true);
      const dst = trva + i + 5 + rel;
      if (dst < blMin || dst > blMax) {
        continue;
      }
      let list = callers.get(dst);
      if (!list) {
        list = [];
        callers.set(dst, list);
      }
      list.push({ site: trva + i, op: op });
    }

    function isX86FnBoundary(rva) {
      const off = rva - trva;
      if (off === 0) {
        return true;
      }
      if (off < 0 || off >= tb.length || (rva & 0xf) !== 0) {
        return false;
      }
      const p1 = tb[off - 1];
      if (p1 === 0xcc || p1 === 0x90 || p1 === 0xc3) {
        return true;
      }
      if (off >= 3 && tb[off - 3] === 0xc2 && p1 === 0x00) {
        return true;
      }
      return false;
    }

    const candidates = [];
    callers.forEach(function (list, dst) {
      if (!isX86FnBoundary(dst)) {
        return;
      }
      let inBlCalls = 0;
      let inGameRefs = 0;
      for (let i = 0; i < list.length; i++) {
        const entry = list[i];
        if (entry.site >= blMin && entry.site <= blMax && entry.op === 0xe8) {
          inBlCalls++;
        } else if (entry.site >= gMin && entry.site <= gMax) {
          inGameRefs++;
        }
      }
      if (inBlCalls >= 2 && inGameRefs >= 1 && inBlCalls + inGameRefs === list.length) {
        candidates.push({
          fnRva: dst,
          inBlCalls: inBlCalls,
          inGameRefs: inGameRefs,
          total: list.length,
        });
      }
    });

    if (candidates.length === 0) {
      return null;
    }
    candidates.sort(function (a, b) {
      const aExact2 = a.inBlCalls === 2 ? 0 : 1;
      const bExact2 = b.inBlCalls === 2 ? 0 : 1;
      if (aExact2 !== bExact2) {
        return aExact2 - bExact2;
      }
      return a.total - b.total;
    });

    return {
      addMessageRva: candidates[0].fnRva,
      blMin: blMin,
      blMax: blMax,
      blVtablePtr: blVt.vtablePtr,
    };
  }

  // ---------------------------------------------------------------------------
  // Runtime String Reading, Multi-Line Burst Grouping & Speaker Separation
  // ---------------------------------------------------------------------------

  function attachUnique(target, callbacks) {
    if (!target || target.isNull()) {
      return false;
    }
    const key = target.toString();
    if (attachedAddrs.has(key)) {
      return false;
    }
    try {
      Interceptor.attach(target, callbacks);
      attachedAddrs.add(key);
      return true;
    } catch (_e) {
      return false;
    }
  }

  function claimGdiFallbackApis() {
    if (typeof RT.claimAddress !== "function") {
      return;
    }
    const dlls = ["gdi32.dll", "gdi32full.dll"];
    const apis = [
      "TextOutA",
      "TextOutW",
      "ExtTextOutA",
      "ExtTextOutW",
      "GetGlyphOutlineA",
    ];
    for (let i = 0; i < dlls.length; i++) {
      for (let j = 0; j < apis.length; j++) {
        const addr = RT.findExport(dlls[i], apis[j]);
        if (addr && !addr.isNull()) {
          RT.claimAddress(addr);
        }
      }
    }
  }

  function readCp932LineBytes(ptrVal) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      if (ptrVal.compare(MIN_USER_ADDR) < 0 || (ptrVal.toUInt32() >>> 0) > 0x7fff0000) {
        return null;
      }
    } catch (_e) {
      return null;
    }
    const out = [];
    let hasVisible = false;
    try {
      for (let i = 0; i < MAX_LINE_BYTES; i++) {
        const b = ptrVal.add(i).readU8();
        if (b === 0) {
          break;
        }
        if ((b >= 0x81 && b <= 0x9f) || (b >= 0xe0 && b <= 0xfc)) {
          const b2 = ptrVal.add(i + 1).readU8();
          if (b2 === 0) {
            break;
          }
          if (!(b === 0x81 && b2 === 0x40)) {
            hasVisible = true;
          }
          out.push(b, b2);
          i++;
          continue;
        }
        if (b > 0x20) {
          hasVisible = true;
        }
        out.push(b);
      }
    } catch (_e) {
      return null;
    }
    if (!hasVisible || out.length === 0) {
      return null;
    }
    return out;
  }

  function isPureSeparatorLine(bytes) {
    let i = 0;
    // Skip leading optional SystemNNN #color tag (# + 2-byte SJIS char) and spaces.
    while (i < bytes.length) {
      const b = bytes[i];
      if (b === 0x20 || b === 0x09) {
        i++;
        continue;
      }
      if (b === 0x81 && i + 1 < bytes.length && bytes[i + 1] === 0x40) {
        i += 2;
        continue;
      }
      if (b === 0x23 && i + 2 < bytes.length && ((bytes[i + 1] >= 0x81 && bytes[i + 1] <= 0x9f) || (bytes[i + 1] >= 0xe0 && bytes[i + 1] <= 0xfc))) {
        i += 3;
        continue;
      }
      break;
    }
    let sepCount = 0;
    while (i < bytes.length) {
      const b = bytes[i];
      if (b === 0x20 || b === 0x2d || b === 0x3d || b === 0x5f) {
        if (b !== 0x20) sepCount++;
        i++;
        continue;
      }
      if (i + 1 < bytes.length) {
        const b2 = bytes[i + 1];
        // ― (81 5c), ─ (84 9f), ━ (84 aa), ー (81 5b), 全角space (81 40)
        if (
          (b === 0x81 && (b2 === 0x5c || b2 === 0x5b || b2 === 0x40)) ||
          (b === 0x84 && (b2 === 0x9f || b2 === 0xaa))
        ) {
          if (!(b === 0x81 && b2 === 0x40)) sepCount++;
          i += 2;
          continue;
        }
      }
      return false;
    }
    return sepCount >= 3;
  }

  function startsWithOpeningQuote(bytes) {
    let i = 0;
    while (i < bytes.length) {
      const b = bytes[i];
      if (b === 0x20 || b === 0x09) {
        i++;
        continue;
      }
      if (b === 0x81 && i + 1 < bytes.length && bytes[i + 1] === 0x40) {
        i += 2;
        continue;
      }
      // Skip optional leading SystemNNN #color tag (# + 2-byte SJIS)
      if (b === 0x23 && i + 2 < bytes.length && ((bytes[i + 1] >= 0x81 && bytes[i + 1] <= 0x9f) || (bytes[i + 1] >= 0xe0 && bytes[i + 1] <= 0xfc))) {
        if (!(bytes[i + 1] === 0x81 && bytes[i + 2] === 0x6d)) {
          i += 3;
          continue;
        }
      }
      break;
    }
    if (i >= bytes.length) {
      return false;
    }
    const b = bytes[i];
    if (b === 0x22 || b === 0x28) {
      return true;
    }
    if (b === 0x81 && i + 1 < bytes.length) {
      const b2 = bytes[i + 1];
      // 「 (81 75), 『 (81 77), （ (81 69), “ (81 67)
      if (b2 === 0x75 || b2 === 0x77 || b2 === 0x69 || b2 === 0x67) {
        return true;
      }
    }
    return false;
  }

  function isWrappedInLenticularBrackets(bytes) {
    if (bytes.length < 6) {
      return false;
    }
    return (
      bytes[0] === 0x81 &&
      bytes[1] === 0x79 &&
      bytes[bytes.length - 2] === 0x81 &&
      bytes[bytes.length - 1] === 0x7a
    );
  }

  function isSpeakerNameplateLine(bytes) {
    if (bytes.length < 2 || bytes.length > 40) {
      return false;
    }
    let nonTagBytes = 0;
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      if ((b >= 0x81 && b <= 0x9f) || (b >= 0xe0 && b <= 0xfc)) {
        if (i + 1 < bytes.length) {
          const b2 = bytes[i + 1];
          // Reject dialogue quotes 「」『』 or sentence punctuation 、。！
          if (b === 0x81 && ((b2 >= 0x75 && b2 <= 0x78) || b2 === 0x41 || b2 === 0x42 || b2 === 0x49)) {
            return false;
          }
          nonTagBytes += 2;
          i++;
          continue;
        }
      }
      if (b === 0x21 || b === 0x2c || b === 0x2e) {
        return false;
      }
      if (b === 0x23 && i + 2 < bytes.length) {
        // #color or #［ruby］
        if (bytes[i + 1] === 0x81 && bytes[i + 2] === 0x6d) {
          i += 2;
          while (i + 1 < bytes.length && !(bytes[i] === 0x81 && bytes[i + 1] === 0x6e)) {
            i++;
          }
          i++;
          continue;
        }
        i += 2;
        continue;
      }
      nonTagBytes++;
    }
    return nonTagBytes >= 2 && nonTagBytes <= 32;
  }

  function joinLinesWithNewline(lines) {
    const joined = [];
    for (let i = 0; i < lines.length; i++) {
      if (i > 0) {
        joined.push(0x0a);
      }
      const line = lines[i];
      for (let j = 0; j < line.length; j++) {
        joined.push(line[j]);
      }
    }
    return joined;
  }

  function flushBurst() {
    burstTimer = null;
    if (!active || RT._disposed || burstLines.length === 0) {
      burstLines = [];
      return;
    }
    const lines = burstLines;
    burstLines = [];

    let speakerHex = "";
    let bodyLines = lines;

    if (
      lines.length >= 2 &&
      (isWrappedInLenticularBrackets(lines[0]) ||
        (isSpeakerNameplateLine(lines[0]) && startsWithOpeningQuote(lines[1])))
    ) {
      speakerHex = RT.bytesToHex(lines[0]);
      bodyLines = lines.slice(1);
    }

    const bodyBytes = joinLinesWithNewline(bodyLines);
    const rawHex = RT.bytesToHex(bodyBytes);
    if (!rawHex) {
      return;
    }

    const now = Date.now();
    if (
      rawHex === lastCommittedRawHex &&
      speakerHex === lastCommittedSpeakerHex &&
      now - lastCommittedTs < REDRAW_DEDUP_MS
    ) {
      lastCommittedTs = now;
      return;
    }

    lastCommittedRawHex = rawHex;
    lastCommittedSpeakerHex = speakerHex;
    lastCommittedTs = now;

    const payload = {
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      rawHex: rawHex,
      encoding: "cp932",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    };
    if (speakerHex) {
      payload.speakerHex = speakerHex;
    }
    RT.emit(payload);
  }

  function enqueueBackLogLine(bytes) {
    if (isPureSeparatorLine(bytes)) {
      return;
    }
    burstLines.push(bytes);
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
    }
    burstTimer = setTimeout(flushBurst, BURST_GROUP_MS);
  }

  // ---------------------------------------------------------------------------
  // Installation
  // ---------------------------------------------------------------------------

  const secs = classifySections();
  if (secs.codeSecs.length === 0) {
    return;
  }

  const info = discoverBackLogAddMessage(secs);
  if (!info || !info.addMessageRva) {
    return;
  }

  const addMsgAddr = mainBase.add(info.addMessageRva);
  const attached = attachUnique(addMsgAddr, {
    onEnter(args) {
      if (!active || RT._disposed) {
        return;
      }
      // Exclude internal CCommonBackLog title/separator calls (`ret` inside CCommonBackLog code range).
      if (this.returnAddress.compare(mainBase) >= 0 && this.returnAddress.compare(mainEnd) < 0) {
        const retRva = this.returnAddress.sub(mainBase).toInt32();
        if (retRva >= info.blMin && retRva <= info.blMax) {
          return;
        }
      }
      const bytes = readCp932LineBytes(args[0]);
      if (!bytes) {
        return;
      }
      enqueueBackLogLine(bytes);
    },
  });

  if (attached) {
    claimGdiFallbackApis();
  }
})();
