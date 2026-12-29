(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "qlie:text";
  const HOOK_NAME = "QLIE";
  const PRIMARY_LABEL = "QLIE · Lời thoại (qlie:text)";

  const PRIMARY_FLUSH_MS = 10;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const MAX_STRING_CHARS = 8192;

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

  const baseU32 = mainBase.toUInt32() >>> 0;
  const endU32 = (baseU32 + meta.imageSize) >>> 0;

  let active = true;
  const attachedAddrs = new Set();
  let lastCommittedKey = "";
  let lastCommittedTs = 0;

  RT.registerCleanup(function () {
    active = false;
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

  function isInMainModuleU32(va) {
    return va >= baseU32 + 0x1000 && va < endU32;
  }

  function isDuplicateCommit(commitKey, now) {
    if (commitKey === lastCommittedKey && now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS) {
      lastCommittedTs = now;
      return true;
    }
    lastCommittedKey = commitKey;
    lastCommittedTs = now;
    return false;
  }

  // ---------------------------------------------------------------------------
  // Clean-Room Delphi VMT & Extended RTTI Discovery (Delphi 7–2007 ANSI & XE/10.x Unicode)
  // ---------------------------------------------------------------------------

  function collectSections() {
    const codeSecs = [];
    const vmtSecs = [];
    if (!meta || !meta.sections) {
      return { codeSecs: codeSecs, vmtSecs: vmtSecs };
    }
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const lower = sec.name.toLowerCase();
      const isCode = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      if (isCode) {
        codeSecs.push(sec);
      }
      if (isCode || lower === ".rdata" || lower === ".data") {
        vmtSecs.push(sec);
      }
    }
    return { codeSecs: codeSecs, vmtSecs: vmtSecs };
  }

  function readShortString(va) {
    if (!isInMainModuleU32(va)) {
      return null;
    }
    try {
      const p = ptr(va);
      const len = p.readU8();
      if (len === 0 || len > 64 || !isInMainModuleU32(va + 1 + len)) {
        return null;
      }
      const ab = p.add(1).readByteArray(len);
      if (!ab) {
        return null;
      }
      const bytes = new Uint8Array(ab);
      let out = "";
      for (let i = 0; i < bytes.length; i++) {
        const b = bytes[i];
        if (b < 0x20 || b > 0x7e) {
          return null;
        }
        out += String.fromCharCode(b);
      }
      return out;
    } catch (_e) {
      return null;
    }
  }

  // Scan for Delphi x86 VMT headers of QLIE's core classes (`TImoLogData`, `TMessageLib`).
  // Both Delphi 7/2007 ANSI (`selfOff=0x4c, nameOff=0x2c`) and Delphi 2009+/XE/10.x Unicode
  // (`selfOff=0x58, nameOff=0x38`) place `vmtClassName` at `+0x20` from `vmtSelfPtr`.
  function discoverQlieVmts(vmtSecs) {
    const wanted = { TImoLogData: null, TMessageLib: null };
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 0x60;

    for (let sIdx = 0; sIdx < vmtSecs.length; sIdx++) {
      const sec = vmtSecs[sIdx];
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
          const limit = ab.byteLength - 0x5c;
          for (let i = 0; i <= limit; i += 4) {
            const selfPtr = dv.getUint32(i, true) >>> 0;
            const slotVa = (baseU32 + sec.rva + offset + i) >>> 0;
            let selfOff = 0;
            let isUnicode = false;
            if (selfPtr === ((slotVa + 0x58) >>> 0)) {
              selfOff = 0x58;
              isUnicode = true;
            } else if (selfPtr === ((slotVa + 0x4c) >>> 0)) {
              selfOff = 0x4c;
              isUnicode = false;
            } else {
              continue;
            }
            const cnameVa = dv.getUint32(i + 0x20, true) >>> 0;
            const cname = readShortString(cnameVa);
            if (!cname || (cname !== "TImoLogData" && cname !== "TMessageLib")) {
              continue;
            }
            if (wanted[cname] === null) {
              wanted[cname] = {
                name: cname,
                vmtVa: selfPtr,
                cnameVa: cnameVa,
                cnameLen: cname.length,
                selfOff: selfOff,
                methodTblOff: isUnicode ? 0x40 : 0x38,
                isUnicode: isUnicode,
              };
              if (wanted.TImoLogData && wanted.TMessageLib) {
                return wanted;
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
    return wanted;
  }

  // Parse Delphi 2010+/XE/10.x Extended RTTI method table (`vmt - methodTblOff`) by exact method name.
  function findExtendedRttiMethod(vmtInfo, methodName) {
    if (!vmtInfo || !vmtInfo.isUnicode) {
      return 0;
    }
    try {
      const mtVa = ptr(vmtInfo.vmtVa - vmtInfo.methodTblOff).readU32() >>> 0;
      if (!isInMainModuleU32(mtVa)) {
        return 0;
      }
      let cur = ptr(mtVa);
      const pubCnt = cur.readU16();
      cur = cur.add(2);
      if (pubCnt > 512) {
        return 0;
      }
      for (let i = 0; i < pubCnt; i++) {
        const recSz = cur.readU16();
        if (recSz < 8 || recSz > 1024) {
          return 0;
        }
        const codeVa = cur.add(2).readU32() >>> 0;
        const nlen = cur.add(6).readU8();
        if (nlen === methodName.length) {
          const nm = readShortString(cur.add(6).toUInt32() >>> 0);
          if (nm === methodName && isInMainModuleU32(codeVa)) {
            return codeVa;
          }
        }
        cur = cur.add(recSz);
      }

      const exCnt = cur.readU16();
      cur = cur.add(2);
      if (exCnt === 0 || exCnt > 512) {
        return 0;
      }
      for (let i = 0; i < exCnt; i++) {
        const infoVa = cur.readU32() >>> 0;
        cur = cur.add(8);
        if (!isInMainModuleU32(infoVa)) {
          continue;
        }
        const infoPtr = ptr(infoVa);
        const codeVa = infoPtr.add(2).readU32() >>> 0;
        const nm = readShortString((infoVa + 6) >>> 0);
        if (nm === methodName && isInMainModuleU32(codeVa)) {
          return codeVa;
        }
      }
    } catch (_e) {
      return 0;
    }
    return 0;
  }

  function hasDirectCallerInCode(codeSecs, targetVa) {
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
          const v = new Uint8Array(ab);
          const dv = new DataView(ab);
          const limit = v.length - 5;
          for (let i = 0; i <= limit; i++) {
            if (v[i] !== 0xe8) {
              continue;
            }
            const callVa = (baseU32 + sec.rva + offset + i) >>> 0;
            const rel = dv.getInt32(i + 1, true);
            if (((callVa + 5 + rel) >>> 0) === targetVa) {
              return true;
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - OVERLAP;
      }
    }
    return false;
  }

  // Locate `TImoLogData::AddText`:
  //   1. Delphi 2010+/XE/10.x Extended RTTI method table lookup ("AddText")
  //   2. Universal Delphi VMT code-range fallback: first `push ebp; mov ebp, esp` (`55 8b ec`)
  //      function with a `.text` caller strictly between `TImoLogData` VMT and `TImoLogData::Destroy`.
  function discoverLogAddText(vmtInfo, codeSecs) {
    if (!vmtInfo) {
      return 0;
    }
    const rttiAddr = findExtendedRttiMethod(vmtInfo, "AddText");
    if (rttiAddr) {
      return rttiAddr;
    }
    try {
      const destroyVa = ptr(vmtInfo.vmtVa - 4).readU32() >>> 0;
      const startVa = Math.max(vmtInfo.vmtVa, (vmtInfo.cnameVa + 1 + vmtInfo.cnameLen) >>> 0) >>> 0;
      if (!isInMainModuleU32(destroyVa) || destroyVa <= startVa || destroyVa - startVa > 0x4000) {
        return 0;
      }
      const span = destroyVa - startVa;
      const ab = ptr(startVa).readByteArray(span);
      if (!ab) {
        return 0;
      }
      const v = new Uint8Array(ab);
      for (let i = 0; i <= v.length - 3; i++) {
        if (v[i] === 0x55 && v[i + 1] === 0x8b && v[i + 2] === 0xec) {
          const candVa = (startVa + i) >>> 0;
          if (hasDirectCallerInCode(codeSecs, candVa)) {
            return candVa;
          }
        }
      }
    } catch (_e) {
      return 0;
    }
    return 0;
  }

  // Find Delphi literal string (ANSI or UTF-16LE) with exact Delphi length header (`[va-4] === len`).
  function findDelphiStringLiteralVas(vmtSecs, text, isUnicode) {
    const hits = [];
    const needle = isUnicode ? new Uint8Array(text.length * 2) : new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      if (isUnicode) {
        needle[i * 2] = code & 0xff;
        needle[i * 2 + 1] = (code >>> 8) & 0xff;
      } else {
        needle[i] = code & 0xff;
      }
    }
    const nLen = needle.length;
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = Math.max(32, nLen + 12);

    for (let sIdx = 0; sIdx < vmtSecs.length; sIdx++) {
      const sec = vmtSecs[sIdx];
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
          const v = new Uint8Array(ab);
          const dv = new DataView(ab);
          const limit = v.length - nLen - 1;
          for (let i = 8; i <= limit; i++) {
            if (v[i] !== needle[0]) {
              continue;
            }
            let matched = true;
            for (let k = 1; k < nLen; k++) {
              if (v[i + k] !== needle[k]) {
                matched = false;
                break;
              }
            }
            if (!matched) {
              continue;
            }
            const declLen = dv.getUint32(i - 4, true) >>> 0;
            const refCnt = dv.getInt32(i - 8, true);
            if (declLen !== text.length || refCnt !== -1) {
              continue;
            }
            const va = (baseU32 + sec.rva + offset + i) >>> 0;
            if (hits.indexOf(va) === -1) {
              hits.push(va);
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

  function findNearbyCalleesForImm(codeSecs, targetVa, minCallee, maxCallee) {
    const callees = [];
    const b0 = targetVa & 0xff;
    const b1 = (targetVa >>> 8) & 0xff;
    const b2 = (targetVa >>> 16) & 0xff;
    const b3 = (targetVa >>> 24) & 0xff;
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 64;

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
          const v = new Uint8Array(ab);
          const dv = new DataView(ab);
          const limit = v.length - 4;
          for (let i = 0; i <= limit; i++) {
            if (v[i] !== b0 || v[i + 1] !== b1 || v[i + 2] !== b2 || v[i + 3] !== b3) {
              continue;
            }
            const scanEnd = Math.min(v.length - 5, i + 0x38);
            for (let k = i + 4; k <= scanEnd; k++) {
              if (v[k] !== 0xe8) {
                continue;
              }
              const callVa = (baseU32 + sec.rva + offset + k) >>> 0;
              const rel = dv.getInt32(k + 1, true);
              const dst = (callVa + 5 + rel) >>> 0;
              if (dst > minCallee && dst < maxCallee && callees.indexOf(dst) === -1) {
                callees.push(dst);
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
    return callees;
  }

  // Tier 2 fallback: locate `TMessageLib::AddText` via Extended RTTI or `[p,%d,%d]`/`[n,%d]` xref intersection.
  function discoverMessageLibAddText(vmtInfo, codeSecs, vmtSecs) {
    if (!vmtInfo) {
      return 0;
    }
    const rttiAddr = findExtendedRttiMethod(vmtInfo, "AddText");
    if (rttiAddr) {
      return rttiAddr;
    }
    try {
      const initVa = ptr(vmtInfo.vmtVa + 4).readU32() >>> 0;
      const timeMoveVa = ptr(vmtInfo.vmtVa + 8).readU32() >>> 0;
      if (
        !isInMainModuleU32(initVa) ||
        !isInMainModuleU32(timeMoveVa) ||
        timeMoveVa <= initVa ||
        timeMoveVa - initVa > 0x4000
      ) {
        return 0;
      }
      const pVas = findDelphiStringLiteralVas(vmtSecs, "[p,%d,%d]", vmtInfo.isUnicode);
      const nVas = findDelphiStringLiteralVas(vmtSecs, "[n,%d]", vmtInfo.isUnicode);
      const pCallees = [];
      for (let i = 0; i < pVas.length; i++) {
        const found = findNearbyCalleesForImm(codeSecs, pVas[i], initVa, timeMoveVa);
        for (let j = 0; j < found.length; j++) {
          if (pCallees.indexOf(found[j]) === -1) {
            pCallees.push(found[j]);
          }
        }
      }
      if (pCallees.length === 1) {
        return pCallees[0];
      }
      for (let i = 0; i < nVas.length; i++) {
        const found = findNearbyCalleesForImm(codeSecs, nVas[i], initVa, timeMoveVa);
        for (let j = 0; j < found.length; j++) {
          if (pCallees.indexOf(found[j]) !== -1) {
            return found[j];
          }
        }
      }
      return pCallees.length > 0 ? pCallees[0] : 0;
    } catch (_e) {
      return 0;
    }
  }

  // Check if `TImoLogData::AddText` guards `edx == nil` early (`mov esi, edx; ... test esi, esi; jz`),
  // which statically implies `edx` is the mandatory text slot rather than an optional speaker slot.
  function probeEdxNullGuard(fnVa) {
    try {
      const ab = ptr(fnVa).readByteArray(48);
      if (!ab) {
        return false;
      }
      const v = new Uint8Array(ab);
      let edxToEsi = false;
      for (let i = 0; i < v.length - 4; i++) {
        if (v[i] === 0x8b && v[i + 1] === 0xf2) {
          edxToEsi = true;
        } else if (edxToEsi && v[i] === 0x85 && v[i + 1] === 0xf6) {
          if (v[i + 2] === 0x74 || (v[i + 2] === 0x0f && v[i + 3] === 0x84)) {
            return true;
          }
        } else if (v[i] === 0x85 && v[i + 1] === 0xd2) {
          if (v[i + 2] === 0x74 || (v[i + 2] === 0x0f && v[i + 3] === 0x84)) {
            return true;
          }
        }
      }
    } catch (_e) {
      return false;
    }
    return false;
  }

  // ---------------------------------------------------------------------------
  // Delphi String Reading & Studio-Agnostic (text, speaker) Slot Resolution
  // ---------------------------------------------------------------------------

  function readDelphiString(ptrVal, preferUnicode) {
    if (!ptrVal || ptrVal.isNull() || ptrVal.compare(ptr(0x10000)) < 0) {
      return null;
    }
    try {
      const len = ptrVal.sub(4).readS32();
      if (len <= 0 || len > MAX_STRING_CHARS) {
        return null;
      }
      if (preferUnicode) {
        const elemSize = ptrVal.sub(10).readU16();
        if (elemSize === 2) {
          const ab = ptrVal.readByteArray(len * 2);
          if (!ab) {
            return null;
          }
          const view = new Uint8Array(ab);
          return {
            encoding: "utf-16le",
            rawHex: RT.bytesToHex(view),
            preview: ptrVal.readUtf16String(len) || "",
            rawView: null,
            charLen: len,
          };
        }
        if (elemSize !== 1) {
          return null;
        }
      }
      const ab = ptrVal.readByteArray(len);
      if (!ab) {
        return null;
      }
      const view = new Uint8Array(ab);
      let ascii = "";
      for (let i = 0; i < view.length; i++) {
        const b = view[i];
        ascii += b >= 0x20 && b <= 0x7e ? String.fromCharCode(b) : " ";
      }
      return {
        encoding: "cp932",
        rawHex: RT.bytesToHex(view),
        preview: ascii,
        rawView: view,
        charLen: len,
      };
    } catch (_e) {
      return null;
    }
  }

  function hasCp932Pair(view, hi, lo) {
    for (let i = 0; i < view.length - 1; i++) {
      const b = view[i];
      if ((b >= 0x81 && b <= 0x9f) || (b >= 0xe0 && b <= 0xfc)) {
        if (b === hi && view[i + 1] === lo) {
          return true;
        }
        i += 1;
      }
    }
    return false;
  }

  function isMeaningfulString(strObj) {
    if (!strObj || !strObj.rawHex) {
      return false;
    }
    if (strObj.encoding === "utf-16le") {
      return strObj.preview.replace(/[\s\u3000]/g, "").length > 0;
    }
    const v = strObj.rawView;
    if (!v) {
      return false;
    }
    for (let i = 0; i < v.length; i++) {
      const b = v[i];
      if (b <= 0x20) {
        continue;
      }
      if (b === 0x81 && i + 1 < v.length && v[i + 1] === 0x40) {
        i += 1;
        continue;
      }
      return true;
    }
    return false;
  }

  // Score how strongly a Delphi string looks like dialogue text vs a speaker nameplate.
  // Used only if a game's first observed spoken call arrives before any single-slot narration line.
  function scoreDialogueLikeness(strObj) {
    let score = 0;
    if (strObj.encoding === "utf-16le") {
      const s = strObj.preview.trim();
      if (/^[「『（(]/.test(s)) {
        score += 40;
      }
      if (/\[(?:n|rb,)/i.test(s) || /[。！？…‥]/.test(s)) {
        score += 25;
      }
      if (s.indexOf("＠") !== -1 || s.indexOf("@") !== -1) {
        score -= 35;
      }
      score += Math.min(20, Math.floor(s.length / 4));
      return score;
    }

    const v = strObj.rawView;
    if (!v || v.length === 0) {
      return 0;
    }
    // Skip leading ASCII whitespace or full-width space (0x81 0x40)
    let start = 0;
    while (start < v.length) {
      if (v[start] <= 0x20) {
        start += 1;
      } else if (v[start] === 0x81 && start + 1 < v.length && v[start + 1] === 0x40) {
        start += 2;
      } else {
        break;
      }
    }
    if (
      start + 1 < v.length &&
      v[start] === 0x81 &&
      (v[start + 1] === 0x75 || v[start + 1] === 0x77 || v[start + 1] === 0x69)
    ) {
      score += 40; // 「 『 （
    } else if (start < v.length && v[start] === 0x28) {
      score += 40; // (
    }
    if (
      /\[(?:n|rb,)/i.test(strObj.preview) ||
      hasCp932Pair(v, 0x81, 0x42) || // 。
      hasCp932Pair(v, 0x81, 0x49) || // ！
      hasCp932Pair(v, 0x81, 0x48) || // ？
      hasCp932Pair(v, 0x81, 0x63) // …
    ) {
      score += 25;
    }
    if (hasCp932Pair(v, 0x81, 0x97) || strObj.preview.indexOf("@") !== -1) {
      score -= 35; // Internal＠Display speaker format
    }
    score += Math.min(20, Math.floor(v.length / 6));
    return score;
  }

  function isFallbackMessageNoise(strObj) {
    const trimmed = strObj.preview
      .replace(/\[(?:r?(?:f|s|c|pi|p)|w|spd|st|cc|lim|nn?|r)(?:,[^\]\r\n]*)?\]/gi, "")
      .trim();
    if (strObj.encoding === "utf-16le") {
      const bare = trimmed.replace(/[\s\u3000]/g, "");
      if (!bare) {
        return true;
      }
      if (bare === "※未使用" || bare === "【名前】" || bare.toLowerCase() === "none") {
        return true;
      }
      if (bare.length >= 6 && /^あ+$/.test(bare)) {
        return true;
      }
      return false;
    }
    // For CP932 fallback: reject strings that contain ONLY ASCII control tags (`[f,0]`, `[n]`, etc.)
    const v = strObj.rawView;
    if (!v) {
      return true;
    }
    let hasNonAscii = false;
    for (let i = 0; i < v.length; i++) {
      if (v[i] >= 0x80) {
        hasNonAscii = true;
        break;
      }
    }
    if (!hasNonAscii) {
      return trimmed.length === 0 || trimmed.toLowerCase() === "none";
    }
    return false;
  }

  function emitQlieEvent(textObj, speakerObj) {
    const speakerHex = speakerObj && isMeaningfulString(speakerObj) ? speakerObj.rawHex : "";
    const commitKey = speakerHex + "|" + textObj.rawHex;
    const now = Date.now();
    if (isDuplicateCommit(commitKey, now)) {
      return;
    }
    const payload = {
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      rawHex: textObj.rawHex,
      encoding: textObj.encoding,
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
  // Bootstrap Discovery & Hook Installation
  // ---------------------------------------------------------------------------

  const secs = collectSections();
  if (secs.codeSecs.length === 0 || secs.vmtSecs.length === 0) {
    return;
  }

  const vmts = discoverQlieVmts(secs.vmtSecs);
  const logAddVa = discoverLogAddText(vmts.TImoLogData, secs.codeSecs);
  let hooked = false;

  if (logAddVa) {
    const isUnicode = vmts.TImoLogData.isUnicode;
    const staticTextHint = probeEdxNullGuard(logAddVa) ? 0 : -1;
    let lockedTextSlot = -1; // 0 = (edx=text, ecx=speaker), 1 = (edx=speaker, ecx=text)

    hooked = attachUnique(ptr(logAddVa), {
      onEnter(_args) {
        this._claimed = false;
        if (!active || RT._disposed) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
          this._claimed = true;
        }
        try {
          const s1 = readDelphiString(this.context.edx, isUnicode);
          const s2 = readDelphiString(this.context.ecx, isUnicode);
          const has1 = isMeaningfulString(s1);
          const has2 = isMeaningfulString(s2);
          if (!has1 && !has2) {
            return;
          }

          let textObj = null;
          let speakerObj = null;

          if (has1 && !has2) {
            lockedTextSlot = 0;
            textObj = s1;
          } else if (has2 && !has1) {
            lockedTextSlot = 1;
            textObj = s2;
          } else if (lockedTextSlot === 0) {
            textObj = s1;
            speakerObj = s2;
          } else if (lockedTextSlot === 1) {
            textObj = s2;
            speakerObj = s1;
          } else {
            const score1 = scoreDialogueLikeness(s1);
            const score2 = scoreDialogueLikeness(s2);
            if (score1 > score2 || (score1 === score2 && staticTextHint === 0)) {
              textObj = s1;
              speakerObj = s2;
            } else {
              textObj = s2;
              speakerObj = s1;
            }
          }

          if (textObj) {
            emitQlieEvent(textObj, speakerObj);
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
  } else {
    // Tier 2 fallback for older QLIE builds without TImoLogData: TMessageLib::AddText(Self=eax, text=edx).
    const msgAddVa = discoverMessageLibAddText(vmts.TMessageLib, secs.codeSecs, secs.vmtSecs);
    if (msgAddVa) {
      const isUnicode = vmts.TMessageLib.isUnicode;
      hooked = attachUnique(ptr(msgAddVa), {
        onEnter(_args) {
          this._claimed = false;
          if (!active || RT._disposed) {
            return;
          }
          if (typeof RT.claimInvocation === "function") {
            RT.claimInvocation(this);
            this._claimed = true;
          }
          try {
            const s = readDelphiString(this.context.edx, isUnicode);
            if (!isMeaningfulString(s) || isFallbackMessageNoise(s)) {
              return;
            }
            emitQlieEvent(s, null);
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
    }
  }

  // Suppress noisy GDI glyph rasterization (`ExtTextOutA`/`ExtTextOutW`) once QLIE primary hook is active.
  if (hooked && typeof RT.claimAddress === "function") {
    const gdiApis = ["ExtTextOutA", "ExtTextOutW", "TextOutA", "TextOutW"];
    for (let i = 0; i < gdiApis.length; i++) {
      const apiAddr =
        RT.findExport("gdi32full.dll", gdiApis[i]) || RT.findExport("gdi32.dll", gdiApis[i]);
      if (apiAddr && !apiAddr.isNull()) {
        RT.claimAddress(apiAddr);
      }
    }
  }
})();
