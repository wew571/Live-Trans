(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "cmvs:text";
  const CHOICE_STREAM = "cmvs:choice";
  const HOOK_NAME = "CMVS";
  const PRIMARY_LABEL = "CMVS · Lời thoại (cmvs:text)";
  const CHOICE_LABEL = "CMVS · Lựa chọn (cmvs:choice)";

  const PRIMARY_FLUSH_MS = 10;
  const SPEAKER_PAIR_MS = 120;
  const CHOICE_EXPIRE_MS = 60;
  const REDRAW_DEDUP_MS = 1100;
  const MAX_TEXT_BYTES = 2048;
  const MAX_TEXT_SECTION_BYTES = 4 * 1024 * 1024;
  const CHUNK_SIZE = 256 * 1024;
  const MIN_USER_ADDR = ptr("0x10000");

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
  if (!mainBase || mainSize <= 0) {
    return;
  }

  const meta =
    typeof RT.parsePeMetadata === "function"
      ? RT.parsePeMetadata(mainBase, mainSize)
      : null;
  if (!meta || !meta.sections || meta.sections.length === 0) {
    return;
  }

  const isX64 = Boolean(meta.isX64);
  if ((isX64 && Process.arch !== "x64") || (!isX64 && Process.arch !== "ia32")) {
    return;
  }

  let active = true;
  const attachedAddrs = new Set();

  // Pending speaker nameplate waiting for immediate DrawMessageText on the same `this` (0..2ms).
  let pendingName = null;
  let lastDialogueSelfKey = "";

  // Redraw dedup state.
  let lastCommittedRawHex = "";
  let lastCommittedSpeakerHex = "";
  let lastCommittedTs = 0;

  let lastChoiceRawHex = "";
  let lastChoiceTs = 0;

  RT.registerCleanup(function () {
    active = false;
    if (pendingName !== null && pendingName.timer !== null) {
      clearTimeout(pendingName.timer);
      pendingName.timer = null;
    }
    pendingName = null;
    lastDialogueSelfKey = "";
    lastCommittedRawHex = "";
    lastCommittedSpeakerHex = "";
    lastCommittedTs = 0;
    lastChoiceRawHex = "";
    lastChoiceTs = 0;
    attachedAddrs.clear();
  });

  // ---------------------------------------------------------------------------
  // PE32 / PE64 In-Memory Import Table, .pdata & .text Helpers (Clean-Room)
  // ---------------------------------------------------------------------------

  function readAsciiCStringAtRva(rva, maxLen) {
    if (rva <= 0 || rva >= meta.imageSize) {
      return "";
    }
    const lim = maxLen || 128;
    let out = "";
    try {
      const p = mainBase.add(rva);
      for (let i = 0; i < lim; i++) {
        const b = p.add(i).readU8();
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

  function findImportIatRva(targetDllLower, targetFnName) {
    try {
      const peOff = mainBase.add(0x3c).readU32();
      const optOff = peOff + 24;
      const ddOff = optOff + (isX64 ? 112 : 96);
      const impRva = mainBase.add(ddOff + 8).readU32();
      if (!impRva || impRva >= meta.imageSize) {
        return 0;
      }

      const step = isX64 ? 8 : 4;
      for (let descOff = 0; descOff < 0x4000; descOff += 20) {
        const descPtr = mainBase.add(impRva + descOff);
        const ilt = descPtr.readU32();
        const nameRva = descPtr.add(12).readU32();
        const iat = descPtr.add(16).readU32();
        if (nameRva === 0 && iat === 0) {
          break;
        }
        const dllName = readAsciiCStringAtRva(nameRva, 64).toLowerCase();
        if (dllName !== targetDllLower && dllName !== targetDllLower.replace(/\.dll$/, "")) {
          continue;
        }
        const thunkRva = ilt !== 0 ? ilt : iat;
        if (!thunkRva || thunkRva >= meta.imageSize) {
          continue;
        }
        for (let idx = 0; idx < 2048; idx++) {
          const tPtr = mainBase.add(thunkRva + idx * step);
          const lo = tPtr.readU32();
          if (isX64) {
            const hi = tPtr.add(4).readU32();
            if (lo === 0 && hi === 0) {
              break;
            }
            if ((hi & 0x80000000) !== 0) {
              continue;
            }
          } else {
            if (lo === 0) {
              break;
            }
            if ((lo & 0x80000000) !== 0) {
              continue;
            }
          }
          const fnName = readAsciiCStringAtRva((lo & 0x7fffffff) + 2, 96);
          if (fnName === targetFnName) {
            return iat + idx * step;
          }
        }
      }
    } catch (_e) {
      return 0;
    }
    return 0;
  }

  function loadPdataRangesX64() {
    if (!isX64) {
      return [];
    }
    const ranges = [];
    try {
      const peOff = mainBase.add(0x3c).readU32();
      const ddOff = peOff + 24 + 112;
      const pdataRva = mainBase.add(ddOff + 24).readU32();
      const pdataSz = mainBase.add(ddOff + 28).readU32();
      if (!pdataRva || !pdataSz || pdataRva + pdataSz > meta.imageSize) {
        return [];
      }
      const cap = Math.min(pdataSz, 2 * 1024 * 1024);
      const ab = mainBase.add(pdataRva).readByteArray(cap);
      if (!ab) {
        return [];
      }
      const dv = new DataView(ab);
      for (let off = 0; off + 12 <= ab.byteLength; off += 12) {
        const b = dv.getUint32(off, true);
        const e = dv.getUint32(off + 4, true);
        if (b === 0 && e === 0) {
          break;
        }
        if (e > b) {
          ranges.push([b, e]);
        }
      }
    } catch (_e) {
      return [];
    }
    return ranges;
  }

  function loadPrimaryCodeSection() {
    let chosen = null;
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      if (!sec || !sec.span) {
        continue;
      }
      const lower = (sec.name || "").toLowerCase();
      if (lower === ".text") {
        chosen = sec;
        break;
      }
      if (!chosen && (sec.characteristics & 0x20000020) !== 0) {
        chosen = sec;
      }
    }
    if (!chosen) {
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
  // Zero-AOB Clean-Room Discovery:
  //   GetGlyphOutlineA IAT -> L0 -> BFS(1..3) -> DrawMessageText (\\{/}cs)
  //   -> adjacent DrawName sibling (\\{/}, callers >= 2, not a helper callee)
  // ---------------------------------------------------------------------------

  function lowerBound(arr, val) {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (arr[mid] < val) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  function upperBound(arr, val) {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (arr[mid] <= val) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  function discoverCmvsTextAndNameHooks() {
    const ggoIatRva = findImportIatRva("gdi32.dll", "GetGlyphOutlineA");
    if (!ggoIatRva) {
      return null;
    }

    const code = loadPrimaryCodeSection();
    if (!code || code.span < 0x40) {
      return null;
    }
    const trva = code.rva;
    const tend = trva + code.span;
    const tb = code.bytes;
    const dv = code.dv;

    // 1. Collect all direct E8 calls and caller maps inside .text.
    const callersOf = new Map();
    const callSites = [];
    const callTargets = [];
    for (let i = 0; i <= tb.length - 5; i++) {
      if (tb[i] !== 0xe8) {
        continue;
      }
      const rel = dv.getInt32(i + 1, true);
      const dst = trva + i + 5 + rel;
      if (dst >= trva && dst < tend) {
        const site = trva + i;
        let list = callersOf.get(dst);
        if (!list) {
          list = [];
          callersOf.set(dst, list);
        }
        list.push(site);
        callSites.push(site);
        callTargets.push(dst);
      }
    }
    const sortedTargets = Array.from(callersOf.keys()).sort(function (a, b) {
      return a - b;
    });
    if (sortedTargets.length === 0) {
      return null;
    }

    const pdata = loadPdataRangesX64();

    function isX86FnBoundary(rva) {
      const off = rva - trva;
      if (off === 0) {
        return true;
      }
      if (off < 0 || off >= tb.length) {
        return false;
      }
      if ((rva & 0xf) !== 0) {
        return false;
      }
      const p1 = tb[off - 1];
      if (p1 === 0xcc || p1 === 0x90 || p1 === 0xc3) {
        return true;
      }
      // MSVC __thiscall/__stdcall `ret imm16` (`C2 xx 00`) landing directly on a 16-byte boundary.
      if (off >= 3 && tb[off - 3] === 0xc2 && p1 === 0x00) {
        return true;
      }
      return false;
    }

    function findEnclosingFunction(site) {
      if (isX64 && pdata.length > 0) {
        let lo = 0;
        let hi = pdata.length - 1;
        let idx = -1;
        while (lo <= hi) {
          const mid = (lo + hi) >>> 1;
          const b = pdata[mid][0];
          const e = pdata[mid][1];
          if (site >= b && site < e) {
            idx = mid;
            break;
          } else if (site < b) {
            hi = mid - 1;
          } else {
            lo = mid + 1;
          }
        }
        if (idx >= 0) {
          const segEnd = pdata[idx][1];
          if (callersOf.has(pdata[idx][0])) {
            return { fn: pdata[idx][0], end: segEnd };
          }
          // Walk back chained unwind entries until reaching the real E8 entry point.
          for (let j = idx - 1; j >= Math.max(0, idx - 6); j--) {
            if (callersOf.has(pdata[j][0])) {
              return { fn: pdata[j][0], end: segEnd };
            }
          }
          return { fn: pdata[idx][0], end: segEnd };
        }
      }

      // x86 (or x64 fallback if .pdata is stripped): locate nearest E8 boundary <= site.
      let pos = upperBound(sortedTargets, site) - 1;
      while (pos >= 0 && site - sortedTargets[pos] < 0x3000) {
        const cand = sortedTargets[pos];
        if (isX86FnBoundary(cand)) {
          let end = Math.min(tend, cand + 0x1600);
          for (let k = pos + 1; k < sortedTargets.length; k++) {
            const nx = sortedTargets[k];
            if (nx - cand < 0x60) {
              continue;
            }
            if (isX86FnBoundary(nx)) {
              end = nx;
              break;
            }
          }
          return { fn: cand, end: end };
        }
        pos--;
      }
      return null;
    }

    // 2. Locate all `call [GetGlyphOutlineA]` sites in .text.
    const ggoSites = [];
    if (!isX64) {
      const targetVa = ((mainBase.toUInt32() >>> 0) + ggoIatRva) >>> 0;
      for (let i = 0; i <= tb.length - 6; i++) {
        if (tb[i] === 0xff && tb[i + 1] === 0x15 && dv.getUint32(i + 2, true) === targetVa) {
          ggoSites.push(trva + i);
        }
      }
    } else {
      for (let i = 0; i <= tb.length - 6; i++) {
        if (tb[i] === 0xff && tb[i + 1] === 0x15) {
          const disp = dv.getInt32(i + 2, true);
          if (trva + i + 6 + disp === ggoIatRva) {
            ggoSites.push(trva + i);
          }
        }
      }
    }
    if (ggoSites.length === 0) {
      return null;
    }

    // 3. BFS up to 3 caller hops above L0 (`GetGlyphOutlineA` wrapper).
    const visited = new Map();
    const ancestors = new Map();
    let frontier = new Map();
    for (let i = 0; i < ggoSites.length; i++) {
      const enc = findEnclosingFunction(ggoSites[i]);
      if (enc && !visited.has(enc.fn)) {
        visited.set(enc.fn, enc.end);
        frontier.set(enc.fn, enc.end);
      }
    }

    for (let depth = 1; depth <= 3; depth++) {
      const next = new Map();
      frontier.forEach(function (_end, fn) {
        const sites = callersOf.get(fn);
        if (!sites) {
          return;
        }
        for (let i = 0; i < sites.length; i++) {
          const enc = findEnclosingFunction(sites[i]);
          if (enc && !visited.has(enc.fn)) {
            visited.set(enc.fn, enc.end);
            next.set(enc.fn, enc.end);
            ancestors.set(enc.fn, { end: enc.end, depth: depth });
          }
        }
      });
      frontier = next;
    }

    function scanTagCharMask(fnRva, endRva) {
      // Bitmask: 1='\\', 2='{', 4='/', 8='}', 16='c', 32='s'
      const span = Math.min(0x1800, endRva - fnRva);
      if (span <= 4) {
        return 0;
      }
      const startOff = fnRva - trva;
      const lim = Math.min(tb.length - 4, startOff + span);
      let mask = 0;
      for (let i = startOff; i < lim; i++) {
        const b0 = tb[i];
        const b1 = tb[i + 1];
        let ch = 0;
        if (b0 === 0x3c) {
          ch = b1;
        } else if ((b0 === 0x80 || b0 === 0x83) && ((b1 >= 0xf8 && b1 <= 0xff) || (b1 >= 0x38 && b1 <= 0x3f))) {
          ch = tb[i + 2];
        } else if (b0 === 0x80 && ((b1 >= 0x78 && b1 <= 0x7f) || b1 === 0x3c)) {
          ch = tb[i + 3];
        }
        if (ch === 0x5c) mask |= 1;
        else if (ch === 0x7b) mask |= 2;
        else if (ch === 0x2f) mask |= 4;
        else if (ch === 0x7d) mask |= 8;
        else if (ch === 0x63) mask |= 16;
        else if (ch === 0x73) mask |= 32;
        if (mask === 63) {
          break;
        }
      }
      return mask;
    }

    // 4. Identify DrawMessageText (requires all 6 CMVS parser tokens: \, {, /, }, c, s).
    const dtCandidates = [];
    ancestors.forEach(function (info, fnRva) {
      const mask = scanTagCharMask(fnRva, info.end);
      if (mask === 63) {
        const cList = callersOf.get(fnRva);
        dtCandidates.push({
          fnRva: fnRva,
          endRva: info.end,
          depth: info.depth,
          callerCount: cList ? cList.length : 0,
          span: info.end - fnRva,
        });
      }
    });
    if (dtCandidates.length === 0) {
      return null;
    }
    dtCandidates.sort(function (a, b) {
      if (a.depth !== b.depth) {
        return a.depth - b.depth;
      }
      const aThree = a.callerCount >= 3 ? 1 : 0;
      const bThree = b.callerCount >= 3 ? 1 : 0;
      if (aThree !== bThree) {
        return bThree - aThree;
      }
      return b.span - a.span;
    });
    const drawText = dtCandidates[0];

    // 5. Locate adjacent DrawName sibling ([-0x600 .. +0x400] around DrawMessageText):
    //    must parse `\\{/}` (mask & 15 === 15), have >= 2 direct callers, and NOT be a callee helper of DrawMessageText.
    const dtCallees = new Set();
    const startIdx = lowerBound(callSites, drawText.fnRva);
    for (let i = startIdx; i < callSites.length && callSites[i] < drawText.endRva; i++) {
      dtCallees.add(callTargets[i]);
    }

    const dnCandidates = [];
    const winLo = Math.max(trva, drawText.fnRva - 0x600);
    const winHi = Math.min(tend, drawText.endRva + 0x400);
    for (let i = lowerBound(sortedTargets, winLo); i < sortedTargets.length && sortedTargets[i] <= winHi; i++) {
      const cand = sortedTargets[i];
      if (cand === drawText.fnRva || dtCallees.has(cand)) {
        continue;
      }
      if (!isX64 && !isX86FnBoundary(cand)) {
        continue;
      }
      const cList = callersOf.get(cand);
      if (!cList || cList.length < 2) {
        continue;
      }
      const enc = findEnclosingFunction(cand);
      if (!enc || enc.fn !== cand) {
        continue;
      }
      const mask = scanTagCharMask(cand, enc.end);
      if ((mask & 15) === 15) {
        dnCandidates.push({
          fnRva: cand,
          endRva: enc.end,
          dist: Math.abs(cand - drawText.fnRva),
          callerCount: cList.length,
        });
      }
    }
    dnCandidates.sort(function (a, b) {
      return a.dist - b.dist;
    });

    return {
      drawTextRva: drawText.fnRva,
      drawNameRva: dnCandidates.length > 0 ? dnCandidates[0].fnRva : 0,
    };
  }

  // ---------------------------------------------------------------------------
  // Runtime String Reading, Speaker/Dialogue Pairing, & Choice Isolation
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
      "GetGlyphOutlineA",
      "TextOutA",
      "TextOutW",
      "ExtTextOutA",
      "ExtTextOutW",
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

  function readCp932Bytes(ptrVal) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      if (ptrVal.compare(MIN_USER_ADDR) < 0) {
        return null;
      }
      if (!isX64 && (ptrVal.toUInt32() >>> 0) > 0x7fff0000) {
        return null;
      }
    } catch (_e) {
      return null;
    }
    const out = [];
    let hasVisible = false;
    try {
      for (let i = 0; i < MAX_TEXT_BYTES; i++) {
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

  function startsWithBackslashWTag(bytes) {
    return (
      bytes.length >= 3 &&
      bytes[0] === 0x5c &&
      bytes[1] === 0x77 &&
      (bytes[2] === 0x63 || bytes[2] === 0x73)
    );
  }

  function clearPendingName() {
    if (pendingName !== null) {
      if (pendingName.timer !== null) {
        clearTimeout(pendingName.timer);
        pendingName.timer = null;
      }
      pendingName = null;
    }
  }

  function emitChoice(rawHex, now) {
    if (!active || RT._disposed || !rawHex) {
      return;
    }
    if (rawHex === lastChoiceRawHex && now - lastChoiceTs < REDRAW_DEDUP_MS) {
      lastChoiceTs = now;
      return;
    }
    lastChoiceRawHex = rawHex;
    lastChoiceTs = now;
    RT.emit({
      stream: CHOICE_STREAM,
      hook: HOOK_NAME,
      label: CHOICE_LABEL,
      rawHex: rawHex,
      encoding: "cp932",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: false,
      priority: 85,
    });
  }

  function handleNameOrChoice(selfKey, bytes) {
    const rawHex = RT.bytesToHex(bytes);
    if (!rawHex) {
      return;
    }
    const isNameTag = startsWithBackslashWTag(bytes);
    const now = Date.now();

    // Flush any previous unconsumed choice button before replacing pendingName.
    if (
      pendingName !== null &&
      !pendingName.isNameTag &&
      pendingName.selfKey !== lastDialogueSelfKey
    ) {
      emitChoice(pendingName.rawHex, now);
    }
    clearPendingName();

    const item = {
      rawHex: rawHex,
      selfKey: selfKey,
      isNameTag: isNameTag,
      ts: now,
      timer: null,
    };
    item.timer = setTimeout(function () {
      if (pendingName === item) {
        pendingName = null;
        item.timer = null;
        // If no DrawMessageText followed on the same object and this isn't a `\wc` nameplate,
        // it is an isolated choice button (e.g. Kunado `はい` on a separate choice object).
        if (!item.isNameTag && item.selfKey !== lastDialogueSelfKey) {
          emitChoice(item.rawHex, Date.now());
        }
      }
    }, CHOICE_EXPIRE_MS);
    pendingName = item;
  }

  function handleDialogueText(selfKey, bytes) {
    const rawHex = RT.bytesToHex(bytes);
    if (!rawHex) {
      return;
    }
    const now = Date.now();
    lastDialogueSelfKey = selfKey;

    let speakerHex = "";
    if (
      pendingName !== null &&
      pendingName.selfKey === selfKey &&
      now - pendingName.ts <= SPEAKER_PAIR_MS
    ) {
      speakerHex = pendingName.rawHex;
      clearPendingName();
    } else if (pendingName !== null && now - pendingName.ts > SPEAKER_PAIR_MS) {
      clearPendingName();
    }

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

  // ---------------------------------------------------------------------------
  // Installation
  // ---------------------------------------------------------------------------

  const hooks = discoverCmvsTextAndNameHooks();
  if (!hooks || !hooks.drawTextRva) {
    return;
  }

  function extractSelfAndText(ctx, args) {
    if (isX64) {
      return { selfPtr: ctx.rcx, textPtr: ctx.rdx };
    }
    return { selfPtr: ctx.ecx, textPtr: args[0] };
  }

  const drawTextAddr = mainBase.add(hooks.drawTextRva);
  const attachedText = attachUnique(drawTextAddr, {
    onEnter(args) {
      if (!active || RT._disposed) {
        return;
      }
      const pair = extractSelfAndText(this.context, args);
      const bytes = readCp932Bytes(pair.textPtr);
      if (!bytes) {
        return;
      }
      handleDialogueText(pair.selfPtr.toString(), bytes);
    },
  });

  if (attachedText && hooks.drawNameRva) {
    const drawNameAddr = mainBase.add(hooks.drawNameRva);
    attachUnique(drawNameAddr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        const pair = extractSelfAndText(this.context, args);
        const bytes = readCp932Bytes(pair.textPtr);
        if (!bytes) {
          return;
        }
        handleNameOrChoice(pair.selfPtr.toString(), bytes);
      },
    });
  }

  if (attachedText) {
    claimGdiFallbackApis();
  }
})();
