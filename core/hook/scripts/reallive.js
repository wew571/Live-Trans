(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "reallive:text";
  const HOOK_NAME = "RealLive";
  const PRIMARY_LABEL = "RealLive · Lời thoại (reallive:text)";

  const PRIMARY_FLUSH_MS = 10;
  const BURST_FLUSH_MS = 45;
  const NAMEPLATE_PAIR_MS = 120;
  const SPEAKER_TTL_MS = 2000;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const MAX_BURST_BYTES = 2048;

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
  const mainEnd =
    mainBase && typeof mainExe.size === "number" ? mainBase.add(mainExe.size) : null;
  if (!mainBase || !mainEnd) {
    return;
  }

  const meta =
    typeof RT.parsePeMetadata === "function"
      ? RT.parsePeMetadata(mainBase, mainExe.size)
      : null;

  if (!meta || meta.isX64 || Process.arch !== "ia32") {
    return;
  }

  let active = true;
  const attachedAddrs = new Set();

  // Per-thread active charDrawFn caller tracking (distinguishes nameplate vs dialogue callers).
  const activeCharDrawByTid = new Map();
  // Active character bursts keyed by caller stream key.
  const burstsByKey = new Map();
  let lastPrimaryCallerKey = "";

  // Pending nameplate burst awaiting immediately-following dialogue burst.
  let pendingNameplate = null;
  // Rolling max dialogue glyph width to filter smaller furigana/ruby glyphs.
  let maxDialogueGlyphSize = 0;

  let lastCommittedKey = "";
  let lastCommittedTs = 0;

  RT.registerCleanup(function () {
    active = false;
    for (const st of burstsByKey.values()) {
      if (st && st.timer !== null) {
        clearTimeout(st.timer);
        st.timer = null;
      }
    }
    burstsByKey.clear();
    activeCharDrawByTid.clear();
    if (pendingNameplate !== null && pendingNameplate.timer !== null) {
      clearTimeout(pendingNameplate.timer);
      pendingNameplate.timer = null;
    }
    pendingNameplate = null;
    lastPrimaryCallerKey = "";
    maxDialogueGlyphSize = 0;
    attachedAddrs.clear();
  });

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

  function isDuplicateCommit(key, now) {
    if (key === lastCommittedKey && now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS) {
      lastCommittedTs = now;
      return true;
    }
    lastCommittedKey = key;
    lastCommittedTs = now;
    return false;
  }

  // ---------------------------------------------------------------------------
  // PE Import Table & Clean-Room Call-Graph Discovery (Zero AOB)
  // ---------------------------------------------------------------------------

  function collectCodeSections() {
    const codeSecs = [];
    if (!meta || !meta.sections) {
      return codeSecs;
    }
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const lower = sec.name.toLowerCase();
      if ((sec.characteristics & 0x20000020) !== 0 || lower === ".text") {
        codeSecs.push(sec);
      }
    }
    return codeSecs;
  }

  function findSectionForRva(rva, secs) {
    for (let i = 0; i < secs.length; i++) {
      const s = secs[i];
      if (rva >= s.rva && rva < s.rva + s.span) {
        return s;
      }
    }
    return null;
  }

  function readAsciiSafe(addr, maxLen) {
    if (!addr || addr.isNull()) {
      return "";
    }
    const limit = maxLen || 128;
    let out = "";
    try {
      for (let i = 0; i < limit; i++) {
        const b = addr.add(i).readU8();
        if (b === 0) {
          break;
        }
        if (b < 0x20 || b > 0x7e) {
          return "";
        }
        out += String.fromCharCode(b);
      }
    } catch (_e) {
      return "";
    }
    return out;
  }

  // Parse PE32 Import Directory in-memory to find the exact live IAT slot VA for dll!func.
  function findPe32ImportIatVa(dllNameLower, funcName) {
    try {
      const peOff = mainBase.add(0x3c).readU32() >>> 0;
      const opt = mainBase.add(peOff + 24);
      if (opt.readU16() !== 0x010b) {
        return 0;
      }
      const numDirs = opt.add(92).readU32() >>> 0;
      if (numDirs < 2) {
        return 0;
      }
      const impRva = opt.add(104).readU32() >>> 0;
      const impSize = opt.add(108).readU32() >>> 0;
      if (!impRva || !impSize || impRva >= meta.imageSize) {
        return 0;
      }

      const baseU32 = mainBase.toUInt32() >>> 0;
      const maxDescs = Math.min(256, Math.floor(impSize / 20) + 1);
      for (let d = 0; d < maxDescs; d++) {
        const desc = mainBase.add(impRva + d * 20);
        const oft = desc.readU32() >>> 0;
        const nameRva = desc.add(12).readU32() >>> 0;
        const ft = desc.add(16).readU32() >>> 0;
        if (!nameRva && !ft) {
          break;
        }
        if (!nameRva || !ft || nameRva >= meta.imageSize || ft >= meta.imageSize) {
          continue;
        }
        const dll = readAsciiSafe(mainBase.add(nameRva), 128).toLowerCase();
        if (dll !== dllNameLower) {
          continue;
        }
        const lookupRva = oft || ft;
        if (lookupRva >= meta.imageSize) {
          continue;
        }
        for (let idx = 0; idx < 4096; idx++) {
          const entry = mainBase.add(lookupRva + idx * 4).readU32() >>> 0;
          if (entry === 0) {
            break;
          }
          if ((entry & 0x80000000) !== 0 || entry + 2 >= meta.imageSize) {
            continue;
          }
          const sym = readAsciiSafe(mainBase.add(entry + 2), 128);
          if (sym === funcName) {
            return (baseU32 + ft + idx * 4) >>> 0;
          }
        }
      }
    } catch (_e) {
      return 0;
    }
    return 0;
  }

  function isValidPrologueStartByte(b) {
    return (
      b === 0x55 ||
      b === 0x53 ||
      b === 0x56 ||
      b === 0x57 ||
      b === 0x51 ||
      b === 0x6a ||
      b === 0x81 ||
      b === 0x83 ||
      b === 0x8b ||
      b === 0xa1 ||
      b === 0x33 ||
      b === 0xb8
    );
  }

  function findFunctionStartX86(codeSecs, insideRva, maxBack) {
    const sec = findSectionForRva(insideRva, codeSecs);
    if (!sec) {
      return 0;
    }
    const back = maxBack || 0x1800;
    const scanStart = Math.max(sec.rva, insideRva - back);
    const readLen = insideRva - scanStart + 4;
    if (readLen < 4) {
      return 0;
    }
    let ab = null;
    try {
      ab = mainBase.add(scanStart).readByteArray(Math.min(readLen, sec.rva + sec.span - scanStart));
    } catch (_e) {
      return 0;
    }
    if (!ab) {
      return 0;
    }
    const buf = new Uint8Array(ab);
    const maxPos = insideRva - scanStart;

    for (let pos = maxPos; pos >= 0; pos--) {
      const candRva = scanStart + pos;
      const b0 = buf[pos];
      if (b0 === 0xcc || b0 === 0x90) {
        continue;
      }

      if (pos + 2 < buf.length && b0 === 0x55 && buf[pos + 1] === 0x8b && buf[pos + 2] === 0xec) {
        if (
          candRva === sec.rva ||
          (pos >= 1 && (buf[pos - 1] === 0xcc || buf[pos - 1] === 0x90 || buf[pos - 1] === 0xc3))
        ) {
          return candRva;
        }
      }

      if (
        (candRva & 0x0f) === 0 &&
        pos >= 2 &&
        isValidPrologueStartByte(b0) &&
        ((buf[pos - 1] === 0xcc && buf[pos - 2] === 0xcc) ||
          (buf[pos - 1] === 0x90 && buf[pos - 2] === 0x90))
      ) {
        return candRva;
      }

      // Also catch FPO functions directly following `ret` + `cc` padding (even if not 16-byte aligned).
      if (
        pos >= 3 &&
        isValidPrologueStartByte(b0) &&
        buf[pos - 1] === 0xcc &&
        buf[pos - 2] === 0xcc &&
        (buf[pos - 3] === 0xc3 || buf[pos - 3] === 0xcc)
      ) {
        return candRva;
      }
    }
    return 0;
  }

  function findFunctionEndX86(codeSecs, startRva, maxLen) {
    const sec = findSectionForRva(startRva, codeSecs);
    if (!sec) {
      return startRva + 0x100;
    }
    const limit = Math.min(maxLen || 0x400, sec.rva + sec.span - startRva);
    let ab = null;
    try {
      ab = mainBase.add(startRva).readByteArray(limit);
    } catch (_e) {
      return startRva + 0x100;
    }
    if (!ab) {
      return startRva + 0x100;
    }
    const buf = new Uint8Array(ab);
    for (let i = 8; i <= buf.length - 2; i++) {
      if (buf[i] === 0xcc && buf[i + 1] === 0xcc) {
        return startRva + i;
      }
    }
    return startRva + limit;
  }

  function findIatXrefsInCode(codeSecs, iatVa) {
    const hits = [];
    if (!iatVa) {
      return hits;
    }
    const b0 = iatVa & 0xff;
    const b1 = (iatVa >>> 8) & 0xff;
    const b2 = (iatVa >>> 16) & 0xff;
    const b3 = (iatVa >>> 24) & 0xff;

    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 16;

    for (let cIdx = 0; cIdx < codeSecs.length; cIdx++) {
      const sec = codeSecs[cIdx];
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
          const limit = view.length - 4;
          for (let i = 2; i <= limit; i++) {
            if (
              view[i] !== b0 ||
              view[i + 1] !== b1 ||
              view[i + 2] !== b2 ||
              view[i + 3] !== b3
            ) {
              continue;
            }
            const p1 = view[i - 1];
            const p2 = view[i - 2];
            const isIndirectCallOrLoad =
              (p2 === 0xff && p1 === 0x15) || // call [iat]
              (p2 === 0x8b && (p1 & 0xc7) === 0x05) || // mov reg, [iat]
              p1 === 0xa1; // mov eax, [iat]
            if (isIndirectCallOrLoad) {
              const hitRva = sec.rva + offset + (p1 === 0xa1 ? i - 1 : i - 2);
              if (hits.indexOf(hitRva) === -1) {
                hits.push(hitRva);
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - OVERLAP;
      }
    }
    return hits;
  }

  function findDirectE8Callers(codeSecs, targetRva) {
    const hits = [];
    if (!targetRva) {
      return hits;
    }
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 8;

    for (let cIdx = 0; cIdx < codeSecs.length; cIdx++) {
      const sec = codeSecs[cIdx];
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
          const dv = new DataView(ab);
          const limit = view.length - 5;
          for (let i = 0; i <= limit; i++) {
            if (view[i] !== 0xe8) {
              continue;
            }
            const rel = dv.getInt32(i + 1, true);
            const callRva = sec.rva + offset + i;
            if (((callRva + 5 + rel) >>> 0) === targetRva) {
              if (hits.indexOf(callRva) === -1) {
                hits.push(callRva);
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - OVERLAP;
      }
    }
    return hits;
  }

  // Inspect RealLive's glyphDrawFn prologue to verify Shift-JIS dash check (0x815c)
  // and dynamically resolve which stack argument holds `uChar`.
  function analyzeGlyphDrawPrologue(fnRva) {
    let ab = null;
    try {
      ab = mainBase.add(fnRva).readByteArray(48);
    } catch (_e) {
      return { hasDashRemap: false, uCharArgIdx: 4 };
    }
    if (!ab) {
      return { hasDashRemap: false, uCharArgIdx: 4 };
    }
    const buf = new Uint8Array(ab);

    let dashPos = -1;
    for (let i = 0; i <= buf.length - 6; i++) {
      // `cmp reg, 0x815c` (81 f8..ff 5c 81 00 00) or `cmp eax, 0x815c` (3d 5c 81 00 00)
      if (
        buf[i] === 0x81 &&
        buf[i + 1] >= 0xf8 &&
        buf[i + 1] <= 0xff &&
        buf[i + 2] === 0x5c &&
        buf[i + 3] === 0x81 &&
        buf[i + 4] === 0x00 &&
        buf[i + 5] === 0x00
      ) {
        dashPos = i;
        break;
      }
      if (
        buf[i] === 0x3d &&
        buf[i + 1] === 0x5c &&
        buf[i + 2] === 0x81 &&
        buf[i + 3] === 0x00 &&
        buf[i + 4] === 0x00
      ) {
        dashPos = i;
        break;
      }
    }

    if (dashPos === -1) {
      return { hasDashRemap: false, uCharArgIdx: 4 };
    }

    // Track `sub esp, imm8` and `push reg` before `dashPos` to decode `mov reg, [esp + disp8]` or `[ebp + disp8]`.
    let stackDelta = 0;
    let usesEbp = false;
    let uCharArgIdx = 4;
    let p = 0;
    while (p < dashPos) {
      const b = buf[p];
      if (b === 0x55 && p + 2 < dashPos && buf[p + 1] === 0x8b && buf[p + 2] === 0xec) {
        usesEbp = true;
        stackDelta += 4;
        p += 3;
        continue;
      }
      if (b >= 0x50 && b <= 0x57) {
        stackDelta += 4;
        p += 1;
        continue;
      }
      if (b === 0x83 && p + 2 < dashPos && buf[p + 1] === 0xec) {
        stackDelta += buf[p + 2];
        p += 3;
        continue;
      }
      // `mov reg, [esp + disp8]` -> 8b <modrm: 01 reg 100> 24 <disp8>
      if (
        b === 0x8b &&
        p + 3 < dashPos &&
        (buf[p + 1] & 0xc7) === 0x44 &&
        buf[p + 2] === 0x24
      ) {
        const disp = buf[p + 3];
        const argOff = disp - stackDelta;
        if (argOff >= 4 && argOff <= 0x40 && (argOff & 3) === 0) {
          uCharArgIdx = (argOff - 4) >>> 2;
        }
        p += 4;
        continue;
      }
      // `mov reg, [ebp + disp8]` -> 8b <modrm: 01 reg 101> <disp8>
      if (usesEbp && b === 0x8b && p + 2 < dashPos && (buf[p + 1] & 0xc7) === 0x45) {
        const disp = buf[p + 2];
        if (disp >= 8 && disp <= 0x44 && (disp & 3) === 0) {
          uCharArgIdx = (disp - 8) >>> 2;
        }
        p += 3;
        continue;
      }
      p += 1;
    }

    return { hasDashRemap: true, uCharArgIdx: uCharArgIdx };
  }

  function discoverRealLiveTargets() {
    const codeSecs = collectCodeSections();
    if (codeSecs.length === 0) {
      return null;
    }

    const iatVa = findPe32ImportIatVa("gdi32.dll", "GetGlyphOutlineA");
    if (!iatVa) {
      return null;
    }

    const iatXrefs = findIatXrefsInCode(codeSecs, iatVa);
    if (iatXrefs.length === 0) {
      return null;
    }

    const rasterFuncs = [];
    for (let i = 0; i < iatXrefs.length; i++) {
      const fnRva = findFunctionStartX86(codeSecs, iatXrefs[i], 0x400);
      if (fnRva && rasterFuncs.indexOf(fnRva) === -1) {
        rasterFuncs.push(fnRva);
      }
    }
    if (rasterFuncs.length === 0) {
      return null;
    }

    let glyphDrawRva = 0;
    let uCharArgIdx = 4;

    for (let r = 0; r < rasterFuncs.length; r++) {
      const callers = findDirectE8Callers(codeSecs, rasterFuncs[r]);
      const drawCands = [];
      for (let c = 0; c < callers.length; c++) {
        const fnRva = findFunctionStartX86(codeSecs, callers[c], 0x800);
        if (fnRva && fnRva !== rasterFuncs[r] && drawCands.indexOf(fnRva) === -1) {
          drawCands.push(fnRva);
        }
      }
      for (let d = 0; d < drawCands.length; d++) {
        const info = analyzeGlyphDrawPrologue(drawCands[d]);
        if (info.hasDashRemap) {
          glyphDrawRva = drawCands[d];
          uCharArgIdx = info.uCharArgIdx;
          break;
        }
      }
      if (glyphDrawRva) {
        break;
      }
      // Fallback: unique direct caller of unique GetGlyphOutlineA rasterizer.
      if (!glyphDrawRva && rasterFuncs.length === 1 && drawCands.length === 1) {
        glyphDrawRva = drawCands[0];
        uCharArgIdx = 4;
      }
    }

    if (!glyphDrawRva) {
      return null;
    }

    // Identify message-window charDrawFn: caller of glyphDrawFn with the highest fan-in (>= 4 callers).
    const drawCallSites = findDirectE8Callers(codeSecs, glyphDrawRva);
    const callerFuncs = new Set();
    for (let i = 0; i < drawCallSites.length; i++) {
      const fnRva = findFunctionStartX86(codeSecs, drawCallSites[i], 0x800);
      if (fnRva && fnRva !== glyphDrawRva) {
        callerFuncs.add(fnRva);
      }
    }

    let bestCharDrawRva = 0;
    let bestScore = 0;
    for (const fnRva of callerFuncs.values()) {
      const fnCallers = findDirectE8Callers(codeSecs, fnRva);
      if (fnCallers.length < 4) {
        continue;
      }
      let msgSiteBonus = 0;
      for (let k = 0; k < fnCallers.length; k++) {
        const role = classifyCharDrawCallSite(mainBase.add(fnCallers[k] + 5));
        if (role === "dialogue" || role === "nameplate") {
          msgSiteBonus = 100;
          break;
        }
      }
      const score = fnCallers.length + msgSiteBonus;
      if (score > bestScore) {
        bestScore = score;
        bestCharDrawRva = fnRva;
      }
    }

    const charDrawEndRva = bestCharDrawRva
      ? findFunctionEndX86(codeSecs, bestCharDrawRva, 0x200)
      : 0;

    return {
      glyphDrawRva: glyphDrawRva,
      uCharArgIdx: uCharArgIdx,
      charDrawRva: bestCharDrawRva,
      charDrawEndRva: charDrawEndRva,
    };
  }

  // ---------------------------------------------------------------------------
  // CP932 Glyph Decoding, Burst Coalescing, and Nameplate Pairing
  // ---------------------------------------------------------------------------

  function uCharToCp932Bytes(uChar) {
    if (uChar === 0) {
      return null;
    }
    if (uChar <= 0xff) {
      if ((uChar >= 0x20 && uChar <= 0x7e) || (uChar >= 0xa1 && uChar <= 0xdf)) {
        return [uChar];
      }
      return null;
    }
    const hi = (uChar >>> 8) & 0xff;
    const lo = uChar & 0xff;
    const validLead = (hi >= 0x81 && hi <= 0x9f) || (hi >= 0xe0 && hi <= 0xfc);
    const validTrail = lo >= 0x40 && lo <= 0xfc && lo !== 0x7f;
    if (validLead && validTrail) {
      return [hi, lo];
    }
    return null;
  }

  function isMeaningfulCp932Bytes(bytes) {
    if (!bytes || bytes.length === 0) {
      return false;
    }
    let i = 0;
    while (i < bytes.length) {
      const b = bytes[i];
      if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) {
        i += 1;
        continue;
      }
      if (b === 0x81 && i + 1 < bytes.length && bytes[i + 1] === 0x40) {
        i += 2;
        continue;
      }
      return true;
    }
    return false;
  }

  function isLikelySpeakerCp932(bytes) {
    if (!bytes || bytes.length === 0 || bytes.length > 32) {
      return false;
    }
    if (!isMeaningfulCp932Bytes(bytes)) {
      return false;
    }
    for (let i = 0; i < bytes.length; i++) {
      const b0 = bytes[i];
      if (b0 === 0x0a || b0 === 0x0d || b0 === 0x22) {
        return false;
      }
      if ((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) {
        const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
        // Reject Shift-JIS 「(81 75) 」(81 76) 『(81 77) 』(81 78) 。(81 42) 、(81 41) 【(81 79) 】(81 7a)
        if (
          b0 === 0x81 &&
          (b1 === 0x41 ||
            b1 === 0x42 ||
            b1 === 0x75 ||
            b1 === 0x76 ||
            b1 === 0x77 ||
            b1 === 0x78 ||
            b1 === 0x79 ||
            b1 === 0x7a)
        ) {
          return false;
        }
        i += 1;
      }
    }
    return true;
  }

  // Classify RealLive's charDrawFn call site (`add edi, 0x48` = nameplate vs `add edi, 0x20` = dialogue).
  function classifyCharDrawCallSite(retAddr) {
    if (!retAddr || retAddr.isNull()) {
      return "unknown";
    }
    try {
      if (retAddr.compare(mainBase.add(16)) < 0 || retAddr.compare(mainEnd) >= 0) {
        return "unknown";
      }
      const ab = retAddr.sub(16).readByteArray(16);
      if (!ab) {
        return "unknown";
      }
      const v = new Uint8Array(ab);
      for (let i = v.length - 3; i >= 0; i--) {
        if (v[i] === 0x83 && v[i + 1] === 0xc7) {
          if (v[i + 2] === 0x48) {
            return "nameplate";
          }
          if (v[i + 2] === 0x20) {
            return "dialogue";
          }
        }
      }
    } catch (_e) {
      return "unknown";
    }
    return "unknown";
  }

  function commitPrimaryDialogue(rawHex, speakerHex) {
    if (!active || RT._disposed || !rawHex) {
      return;
    }
    const now = Date.now();
    const dedupKey = (speakerHex || "") + "|" + rawHex;
    if (isDuplicateCommit(dedupKey, now)) {
      return;
    }

    const opts = {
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
      opts.speakerHex = speakerHex;
    }
    RT.emit(opts);
  }

  function flushPendingNameplate() {
    if (pendingNameplate === null) {
      return;
    }
    const item = pendingNameplate;
    pendingNameplate = null;
    if (item.timer !== null) {
      clearTimeout(item.timer);
      item.timer = null;
    }
    if (item.role !== "nameplate") {
      commitPrimaryDialogue(item.rawHex, "");
    }
  }

  function flushBurst(burstKey) {
    const st = burstsByKey.get(burstKey);
    if (!st) {
      return;
    }
    burstsByKey.delete(burstKey);
    if (st.timer !== null) {
      clearTimeout(st.timer);
      st.timer = null;
    }
    if (!active || RT._disposed || !isMeaningfulCp932Bytes(st.bytes)) {
      return;
    }

    const rawHex = RT.bytesToHex(st.bytes);
    if (!rawHex) {
      return;
    }

    if (!st.isPrimary) {
      RT.emit({
        stream: "reallive:ui|" + st.callerTag,
        hook: HOOK_NAME,
        label: "RealLive · UI (" + st.callerTag + ")",
        rawHex: rawHex,
        encoding: "cp932",
        flushMs: PRIMARY_FLUSH_MS,
        autoSelect: false,
        priority: 40,
      });
      return;
    }

    const now = Date.now();
    let speakerHex = "";

    if (pendingNameplate !== null) {
      const prev = pendingNameplate;
      if (prev.timer !== null) {
        clearTimeout(prev.timer);
        prev.timer = null;
      }
      pendingNameplate = null;

      if (
        prev.callerKey !== burstKey &&
        prev.rawHex !== rawHex &&
        now - prev.ts <= SPEAKER_TTL_MS
      ) {
        speakerHex = prev.rawHex;
      } else {
        commitPrimaryDialogue(prev.rawHex, "");
      }
    }

    const treatAsNameplate =
      !speakerHex &&
      (st.role === "nameplate" ||
        (st.role === "unknown" && isLikelySpeakerCp932(st.bytes)));

    if (treatAsNameplate) {
      pendingNameplate = {
        callerKey: burstKey,
        role: st.role,
        rawHex: rawHex,
        ts: now,
        timer: setTimeout(function () {
          flushPendingNameplate();
        }, NAMEPLATE_PAIR_MS),
      };
      return;
    }

    commitPrimaryDialogue(rawHex, speakerHex);
  }

  function appendGlyph(burstKey, bytes, isPrimary, role, callerTag) {
    if (!active || RT._disposed || !bytes || bytes.length === 0) {
      return;
    }

    // If primary message caller switches (e.g. nameplate -> dialogue), flush prior primary burst first.
    if (isPrimary && lastPrimaryCallerKey && lastPrimaryCallerKey !== burstKey) {
      if (burstsByKey.has(lastPrimaryCallerKey)) {
        flushBurst(lastPrimaryCallerKey);
      }
    }
    if (isPrimary) {
      lastPrimaryCallerKey = burstKey;
      // Once a dialogue burst begins from a different caller, hold pending nameplate until dialogue finishes typing.
      if (
        pendingNameplate !== null &&
        pendingNameplate.callerKey !== burstKey &&
        pendingNameplate.timer !== null
      ) {
        clearTimeout(pendingNameplate.timer);
        pendingNameplate.timer = null;
      }
    }

    let st = burstsByKey.get(burstKey);
    if (!st) {
      st = {
        bytes: [],
        isPrimary: isPrimary,
        role: role,
        callerTag: callerTag,
        timer: null,
      };
      burstsByKey.set(burstKey, st);
    }

    if (st.bytes.length + bytes.length <= MAX_BURST_BYTES) {
      for (let i = 0; i < bytes.length; i++) {
        st.bytes.push(bytes[i]);
      }
    }

    if (st.timer !== null) {
      clearTimeout(st.timer);
      st.timer = null;
    }
    st.timer = setTimeout(function () {
      flushBurst(burstKey);
    }, BURST_FLUSH_MS);
  }

  // ---------------------------------------------------------------------------
  // Bootstrap Discovery & Hook Installation
  // ---------------------------------------------------------------------------

  const targets = discoverRealLiveTargets();
  if (!targets || !targets.glyphDrawRva) {
    return;
  }

  const charDrawStart = targets.charDrawRva ? mainBase.add(targets.charDrawRva) : null;
  const charDrawEnd = targets.charDrawEndRva ? mainBase.add(targets.charDrawEndRva) : null;

  if (charDrawStart) {
    attachUnique(charDrawStart, {
      onEnter(_args) {
        if (!active || RT._disposed) {
          return;
        }
        const ret = this.returnAddress;
        const role = classifyCharDrawCallSite(ret);
        const tag =
          typeof RT.callerTag === "function"
            ? RT.callerTag(this.context, ret)
            : ret
              ? ret.toString()
              : "unknown";
        activeCharDrawByTid.set(this.threadId, {
          key: "msg|" + tag,
          role: role,
          tag: tag,
        });
      },
      onLeave(_retval) {
        activeCharDrawByTid.delete(this.threadId);
      },
    });
  }

  const uCharArgIdx = targets.uCharArgIdx;
  attachUnique(mainBase.add(targets.glyphDrawRva), {
    onEnter(args) {
      this._claimed = false;
      if (!active || RT._disposed) {
        return;
      }
      if (typeof RT.claimInvocation === "function") {
        RT.claimInvocation(this);
        this._claimed = true;
      }
      try {
        const uChar = args[uCharArgIdx].toUInt32() & 0xffff;
        const cp932 = uCharToCp932Bytes(uChar);
        if (!cp932) {
          return;
        }

        const ret = this.returnAddress;
        const inCharDraw =
          charDrawStart !== null &&
          charDrawEnd !== null &&
          ret !== null &&
          ret.compare(charDrawStart) >= 0 &&
          ret.compare(charDrawEnd) < 0;

        // Filter smaller ruby/furigana glyphs relative to observed dialogue font bitmap width.
        const glyphWidth = args[2].toUInt32() >>> 0;
        if (inCharDraw && glyphWidth >= 8 && glyphWidth <= 96) {
          if (glyphWidth > maxDialogueGlyphSize) {
            maxDialogueGlyphSize = glyphWidth;
          } else if (
            maxDialogueGlyphSize >= 20 &&
            glyphWidth <= 15 &&
            glyphWidth * 100 <= maxDialogueGlyphSize * 55
          ) {
            return;
          }
        }

        if (inCharDraw) {
          const ctx = activeCharDrawByTid.get(this.threadId);
          const key = ctx ? ctx.key : "msg|charDraw";
          const role = ctx ? ctx.role : "unknown";
          const tag = ctx ? ctx.tag : "charDraw";
          appendGlyph(key, cp932, true, role, tag);
        } else if (!charDrawStart) {
          // Variant RealLive without distinct charDrawFn: treat glyphDrawFn callers directly.
          const tag =
            typeof RT.callerTag === "function"
              ? RT.callerTag(this.context, ret)
              : ret
                ? ret.toString()
                : "unknown";
          appendGlyph("direct|" + tag, cp932, true, "unknown", tag);
        } else {
          const tag =
            typeof RT.callerTag === "function"
              ? RT.callerTag(this.context, ret)
              : ret
                ? ret.toString()
                : "unknown";
          appendGlyph("ui|" + tag, cp932, false, "ui", tag);
        }
      } catch (_e) {
        // Never disrupt game thread.
      }
    },
    onLeave(_retval) {
      if (this._claimed && typeof RT.releaseInvocation === "function") {
        RT.releaseInvocation(this);
      }
    },
  });
})();
