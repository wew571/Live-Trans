(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "nexas:text";
  const HOOK_NAME = "NeXAS";
  const PRIMARY_LABEL = "NeXAS · Lời thoại (nexas:text)";

  const PRIMARY_FLUSH_MS = 10;
  const SPEAKER_PAIR_MS = 40;
  const EXACT_DEDUP_WINDOW_MS = 5000;
  const PREFIX_SUPPRESS_WINDOW_MS = 4000;
  const EXTENSION_WINDOW_MS = 30000;
  const MAX_TEXT_BYTES = 2048;
  const CHUNK_SIZE = 256 * 1024;
  const MIN_USER_ADDR = ptr("0x10000");

  const CSTRING_RTTI = ".?AVCString@@";
  const CBALLOON_RTTI = ".?AVCBalloonString@@";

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

  // Pending dialogue/speaker pairing slot (NeXAS fires dialogue CString then speaker CString within 0..15ms).
  let pending = null;

  // Committed state for @k/@e continuation extensions, pre-truncation prefix suppression, and resume dedup.
  let lastCommittedRawHex = "";
  let lastCommittedSpeakerHex = "";
  let lastCommittedSelfKey = "";
  let lastCommittedTs = 0;

  RT.registerCleanup(function () {
    active = false;
    if (pending !== null && pending.timer !== null) {
      clearTimeout(pending.timer);
      pending.timer = null;
    }
    pending = null;
    lastCommittedRawHex = "";
    lastCommittedSpeakerHex = "";
    lastCommittedSelfKey = "";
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

  function readVtableSlots(vtableRva, codeSecs) {
    const slots = [];
    for (let idx = 0; idx < 32; idx++) {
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

    // 1. Locate CompleteObjectLocator(s): [sig=0, offset=0, cdOffset=0, pTypeDescriptor=tdVa]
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

    // 2. Locate vtable[-1] == colVa with valid vtable[0] in code sections.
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
            const slots = readVtableSlots(vtRva, secs.codeSecs);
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

  function computeClassCodeRange(vtableInfo, codeSecs) {
    if (!vtableInfo || !vtableInfo.slots || vtableInfo.slots.length === 0) {
      return null;
    }
    const unique = Array.from(new Set(vtableInfo.slots)).sort(function (a, b) {
      return a - b;
    });
    let bestCluster = [];
    for (let i = 0; i < unique.length; i++) {
      const start = unique[i];
      const cluster = [start];
      for (let j = i + 1; j < unique.length; j++) {
        if (unique[j] - start <= 0x10000) {
          cluster.push(unique[j]);
        } else {
          break;
        }
      }
      if (cluster.length > bestCluster.length) {
        bestCluster = cluster;
      }
    }
    if (bestCluster.length === 0) {
      return null;
    }
    const minSlot = bestCluster[0];
    const maxSlot = bestCluster[bestCluster.length - 1];
    let secMin = 0;
    let secMax = meta.imageSize;
    for (let i = 0; i < codeSecs.length; i++) {
      const sec = codeSecs[i];
      if (minSlot >= sec.rva && minSlot < sec.rva + sec.span) {
        secMin = sec.rva;
        secMax = sec.rva + sec.span;
        break;
      }
    }
    return {
      minRva: Math.max(secMin, minSlot - 0x4000),
      maxRva: Math.min(secMax, maxSlot + 0x4000),
    };
  }

  // ---------------------------------------------------------------------------
  // Zero-AOB Clean-Room Discovery of CString::ParseTags + {strKind, strOff}
  // ---------------------------------------------------------------------------

  function isValidSwitchJumpTable(tblRva, jmpSiteRva, secs) {
    if (!isRvaInSections(tblRva, secs.codeSecs) && !isRvaInSections(tblRva, secs.dataSecs)) {
      return 0;
    }
    let ab = null;
    try {
      ab = mainBase.add(tblRva).readByteArray(64);
    } catch (_e) {
      return 0;
    }
    if (!ab) {
      return 0;
    }
    const dv = new DataView(ab);
    let valid = 0;
    for (let k = 0; k < 16; k++) {
      const dstVa = dv.getUint32(k * 4, true) >>> 0;
      if (dstVa < baseU32) {
        break;
      }
      const dstRva = (dstVa - baseU32) >>> 0;
      if (isRvaInSections(dstRva, secs.codeSecs) && Math.abs(dstRva - jmpSiteRva) < 0x8000) {
        valid++;
      } else {
        break;
      }
    }
    return valid;
  }

  function findEnclosingFunctionAndLayout(atCmpRva, sec) {
    const backLen = Math.min(288, atCmpRva - sec.rva);
    if (backLen < 16) {
      return null;
    }
    const readStartRva = atCmpRva - backLen;
    let ab = null;
    try {
      ab = mainBase.add(readStartRva).readByteArray(backLen + 4);
    } catch (_e) {
      return null;
    }
    if (!ab) {
      return null;
    }
    const view = new Uint8Array(ab);
    const dv = new DataView(ab);

    let fnPos = -1;
    for (let i = backLen - 3; i >= 1; i--) {
      const prev = view[i - 1];
      if (prev !== 0xcc && prev !== 0x90 && prev !== 0xc3) {
        continue;
      }
      const b0 = view[i];
      const b1 = view[i + 1];
      const b2 = view[i + 2];
      // Standard MSVC x86 frame (`push ebp; mov ebp, esp`) or SEH prologue (`mov eax, fs:[0]` / `push -1; push handler`)
      if (
        (b0 === 0x55 && b1 === 0x8b && b2 === 0xec) ||
        (i + 6 <= backLen &&
          b0 === 0x64 &&
          b1 === 0xa1 &&
          b2 === 0x00 &&
          view[i + 3] === 0x00 &&
          view[i + 4] === 0x00 &&
          view[i + 5] === 0x00) ||
        (b0 === 0x6a && b1 === 0xff && b2 === 0x68)
      ) {
        fnPos = i;
        break;
      }
    }
    if (fnPos === -1 && readStartRva === sec.rva) {
      fnPos = 0;
    }
    if (fnPos === -1) {
      return null;
    }

    const fnRva = readStartRva + fnPos;
    // Extract string storage kind & offset inside [fnPos .. backLen]:
    // 1. Modern MSVC std::string SSO: `lea reg, [self + disp32]` followed by `cmp reg, 0x10` (83 f8..ff 10).
    let strKind = "";
    let strOff = -1;
    for (let p = fnPos; p <= backLen - 3; p++) {
      if (view[p] === 0x83 && (view[p + 1] & 0xf8) === 0xf8 && view[p + 2] === 0x10) {
        const qStart = Math.max(fnPos, p - 24);
        for (let q = qStart; q <= p - 6; q++) {
          if (view[q] === 0x8d && (view[q + 1] & 0xc0) === 0x80 && (view[q + 1] & 7) !== 4) {
            const disp = dv.getUint32(q + 2, true) >>> 0;
            if (disp >= 0x10 && disp <= 0x1000) {
              strKind = "std_string";
              strOff = disp;
              break;
            }
          }
        }
        if (strKind) {
          break;
        }
      }
    }

    // 2. Classic C-string pointer (`char*`): `mov reg, [self + disp8/disp32]` immediately before `cmp ..., 0x40`.
    if (!strKind) {
      const scanLo = Math.max(fnPos, backLen - 40);
      for (let q = backLen - 3; q >= scanLo; q--) {
        if (view[q] === 0x8b && (view[q + 1] & 0xc0) === 0x40 && (view[q + 1] & 7) !== 4 && (view[q + 1] & 7) !== 5) {
          const disp8 = view[q + 2];
          if (disp8 >= 0x10 && disp8 <= 0x7c) {
            strKind = "cstr_ptr";
            strOff = disp8;
            break;
          }
        }
        if (q + 6 <= backLen && view[q] === 0x8b && (view[q + 1] & 0xc0) === 0x80 && (view[q + 1] & 7) !== 4 && (view[q + 1] & 7) !== 5) {
          const disp32 = dv.getUint32(q + 2, true) >>> 0;
          if (disp32 >= 0x10 && disp32 <= 0x1000) {
            strKind = "cstr_ptr";
            strOff = disp32;
            break;
          }
        }
      }
    }

    if (!strKind || strOff < 0) {
      return null;
    }
    return {
      fnRva: fnRva,
      strKind: strKind,
      strOff: strOff,
    };
  }

  function discoverParseTags(secs, cStrRange) {
    const candidates = [];
    const seenFn = new Set();

    for (let sIdx = 0; sIdx < secs.codeSecs.length; sIdx++) {
      const sec = secs.codeSecs[sIdx];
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
          const limit = view.length - 7;
          const startPos = offset > 0 ? 64 : 64;
          for (let i = startPos; i <= limit; i++) {
            // Indirect switch jump: `jmp dword ptr [reg*4 + tblVa]` (ff 24 <sib> <tblVa>)
            if (view[i] !== 0xff || view[i + 1] !== 0x24 || (view[i + 2] & 0xc7) !== 0x85) {
              continue;
            }
            const siteRva = sec.rva + offset + i;
            const tblVa = dv.getUint32(i + 3, true) >>> 0;
            if (tblVa < baseU32) {
              continue;
            }
            const tblRva = (tblVa - baseU32) >>> 0;
            const validEntries = isValidSwitchJumpTable(tblRva, siteRva, secs);
            if (validEntries < 10) {
              continue;
            }

            // Require a byte compare against '@' (0x40) within 64 bytes before the switch jump.
            let atPos = -1;
            const winLo = i - 64;
            for (let j = winLo; j <= i - 2; j++) {
              const b0 = view[j];
              if (b0 === 0x3c && view[j + 1] === 0x40) {
                atPos = j;
              } else if (
                j + 3 <= i &&
                b0 === 0x80 &&
                (view[j + 1] & 0x38) === 0x38 &&
                view[j + 2] === 0x40
              ) {
                atPos = j;
              } else if (
                j + 4 <= i &&
                b0 === 0x80 &&
                view[j + 1] === 0x3c &&
                view[j + 3] === 0x40
              ) {
                atPos = j;
              } else if (
                j + 4 <= i &&
                b0 === 0x80 &&
                (view[j + 1] & 0xf8) === 0x78 &&
                view[j + 3] === 0x40
              ) {
                atPos = j;
              }
            }
            if (atPos === -1) {
              continue;
            }

            const atRva = sec.rva + offset + atPos;
            const info = findEnclosingFunctionAndLayout(atRva, sec);
            if (!info || seenFn.has(info.fnRva)) {
              continue;
            }
            seenFn.add(info.fnRva);

            const inCStr =
              Boolean(cStrRange) &&
              info.fnRva >= cStrRange.minRva &&
              info.fnRva < cStrRange.maxRva;
            candidates.push({
              fnRva: info.fnRva,
              strKind: info.strKind,
              strOff: info.strOff,
              validEntries: validEntries,
              inCStr: inCStr,
            });
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - 128;
      }
    }

    if (candidates.length === 0) {
      return null;
    }
    candidates.sort(function (a, b) {
      if (a.inCStr !== b.inCStr) {
        return a.inCStr ? -1 : 1;
      }
      return b.validEntries - a.validEntries;
    });
    return candidates[0];
  }

  // ---------------------------------------------------------------------------
  // Runtime String Reading, Speaker/Dialogue Pairing, & Deduplication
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

  function readCStringBytes(ptrVal, maxBytes) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      if (ptrVal.compare(MIN_USER_ADDR) < 0) {
        return null;
      }
    } catch (_e) {
      return null;
    }
    const limit = maxBytes || MAX_TEXT_BYTES;
    const out = [];
    try {
      for (let i = 0; i < limit; i++) {
        const b = ptrVal.add(i).readU8();
        if (b === 0) {
          break;
        }
        out.push(b);
      }
    } catch (_e) {
      return out.length > 0 ? out : null;
    }
    return out;
  }

  function readCStringObjectBytes(selfPtr, strKind, strOff) {
    if (!selfPtr || selfPtr.isNull()) {
      return null;
    }
    try {
      if (selfPtr.compare(MIN_USER_ADDR) < 0) {
        return null;
      }
      const fieldPtr = selfPtr.add(strOff);
      if (strKind === "std_string") {
        const len = fieldPtr.add(16).readU32();
        const cap = fieldPtr.add(20).readU32();
        if (len === 0 || len > 16384 || cap < 15 || cap < len || cap > 65536) {
          return null;
        }
        const bufPtr = cap >= 16 ? fieldPtr.readPointer() : fieldPtr;
        if (bufPtr.compare(MIN_USER_ADDR) < 0) {
          return null;
        }
        const take = Math.min(len, MAX_TEXT_BYTES);
        const ab = bufPtr.readByteArray(take);
        if (!ab) {
          return null;
        }
        const view = new Uint8Array(ab);
        const out = [];
        for (let i = 0; i < view.length; i++) {
          if (view[i] === 0) {
            break;
          }
          out.push(view[i]);
        }
        return out;
      }

      const cstrPtr = fieldPtr.readPointer();
      return readCStringBytes(cstrPtr, MAX_TEXT_BYTES);
    } catch (_e) {
      return null;
    }
  }

  // Classify raw CP932 bytes: dialogue body vs speaker nameplate (without needing a JS CP932 decoder).
  function analyzeRawCp932Bytes(bytes) {
    let hasQuote = false;
    let hasSentenceEnd = false;
    let hasDialogueTag = false;
    let hasVisibleByte = false;
    let nonTagBytes = 0;

    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      if (b === 0x0a || b === 0x0d) {
        hasSentenceEnd = true;
        continue;
      }
      // Shift-JIS 2-byte character
      if ((b >= 0x81 && b <= 0x9f) || (b >= 0xe0 && b <= 0xfc)) {
        if (i + 1 < bytes.length) {
          const b2 = bytes[i + 1];
          // 「 (81 75), 」 (81 76), 『 (81 77), 』 (81 78)
          if (b === 0x81 && b2 >= 0x75 && b2 <= 0x78) {
            hasQuote = true;
          }
          // 。 (81 42), ！ (81 49)
          if (b === 0x81 && (b2 === 0x42 || b2 === 0x49)) {
            hasSentenceEnd = true;
          }
          // Non-fullwidth-space visible char (fullwidth space is 81 40)
          if (!(b === 0x81 && b2 === 0x40)) {
            hasVisibleByte = true;
          }
          nonTagBytes += 2;
          i++;
          continue;
        }
      }
      if (b === 0x40 && i + 1 < bytes.length) {
        const next = bytes[i + 1];
        // @v, @V, @h, @H, @n, @r, @t, @s, @k, @e, @m, @f, @w, @i
        if (
          next === 0x76 || next === 0x56 ||
          next === 0x68 || next === 0x48 ||
          next === 0x6e || next === 0x72 ||
          next === 0x74 || next === 0x73 ||
          next === 0x6b || next === 0x65 ||
          next === 0x6d || next === 0x66 ||
          next === 0x77 || next === 0x69
        ) {
          hasDialogueTag = true;
          // Skip tag payload roughly for nonTagBytes estimate
          if (next === 0x76 || next === 0x56 || next === 0x68 || next === 0x48) {
            i++;
            while (
              i + 1 < bytes.length &&
              ((bytes[i + 1] >= 0x30 && bytes[i + 1] <= 0x39) ||
                (bytes[i + 1] >= 0x41 && bytes[i + 1] <= 0x5a) ||
                (bytes[i + 1] >= 0x61 && bytes[i + 1] <= 0x7a) ||
                bytes[i + 1] === 0x5f)
            ) {
              i++;
            }
            continue;
          }
          if (next === 0x6e || next === 0x6b || next === 0x65) {
            i++;
            continue;
          }
        }
      }
      if (b === 0x21) {
        hasSentenceEnd = true;
      }
      if (b > 0x20) {
        hasVisibleByte = true;
      }
      nonTagBytes++;
    }

    const isSpeakerLike =
      hasVisibleByte &&
      !hasQuote &&
      !hasSentenceEnd &&
      !hasDialogueTag &&
      nonTagBytes >= 2 &&
      nonTagBytes <= 36;

    const isDialogueLike =
      hasVisibleByte &&
      (hasQuote || hasSentenceEnd || hasDialogueTag || nonTagBytes > 24);

    return {
      hasVisibleByte: hasVisibleByte,
      nonTagBytes: nonTagBytes,
      isSpeakerLike: isSpeakerLike,
      isDialogueLike: isDialogueLike,
    };
  }

  function commitDialogue(rawHex, speakerHex, selfKey, now) {
    if (!active || RT._disposed || !rawHex) {
      return;
    }
    if (
      rawHex === lastCommittedRawHex &&
      (speakerHex || "") === lastCommittedSpeakerHex &&
      now - lastCommittedTs < EXACT_DEDUP_WINDOW_MS
    ) {
      lastCommittedTs = now;
      return;
    }

    lastCommittedRawHex = rawHex;
    lastCommittedSpeakerHex = speakerHex || "";
    lastCommittedSelfKey = selfKey || "";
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

  function flushPending() {
    if (pending === null) {
      return;
    }
    const item = pending;
    pending = null;
    if (item.timer !== null) {
      clearTimeout(item.timer);
      item.timer = null;
    }
    commitDialogue(item.rawHex, "", item.selfKey, Date.now());
  }

  function handleParsedString(selfKey, bytes) {
    const info = analyzeRawCp932Bytes(bytes);
    if (!info.hasVisibleByte) {
      return;
    }
    const rawHex = RT.bytesToHex(bytes);
    if (!rawHex) {
      return;
    }

    const now = Date.now();

    // 1. If a dialogue line is currently pending (within SPEAKER_PAIR_MS = 40ms):
    if (pending !== null) {
      if (rawHex === pending.rawHex) {
        return;
      }
      // Strict prefix of pending full text (e.g. MaterialBrave balloon pre-truncating at @k) -> keep full text!
      if (pending.rawHex.startsWith(rawHex) && rawHex.length < pending.rawHex.length) {
        return;
      }
      // Strict extension of pending text -> replace with extended text and keep waiting briefly.
      if (rawHex.startsWith(pending.rawHex) && rawHex.length > pending.rawHex.length) {
        pending.rawHex = rawHex;
        pending.info = info;
        pending.selfKey = selfKey;
        return;
      }
      // Standard NeXAS pairing: Dialogue arrived first, Speaker nameplate arrives immediately after (0..15ms).
      if (
        info.isSpeakerLike &&
        (pending.info.isDialogueLike || pending.info.nonTagBytes >= info.nonTagBytes)
      ) {
        const dlg = pending;
        pending = null;
        if (dlg.timer !== null) {
          clearTimeout(dlg.timer);
          dlg.timer = null;
        }
        commitDialogue(dlg.rawHex, rawHex, dlg.selfKey, now);
        return;
      }
      // Defensive reverse pairing: Speaker arrived first, Dialogue arrives immediately after.
      if (pending.info.isSpeakerLike && info.isDialogueLike) {
        const sp = pending;
        pending = null;
        if (sp.timer !== null) {
          clearTimeout(sp.timer);
          sp.timer = null;
        }
        commitDialogue(rawHex, sp.rawHex, selfKey, now);
        return;
      }

      // Unrelated second text (e.g. choice list or rapid click) -> flush pending first.
      flushPending();
    }

    // 2. Compare against the most recently committed dialogue line:
    if (lastCommittedRawHex) {
      const elapsed = now - lastCommittedTs;
      // Exact duplicate re-parse on resume/redraw (same active CString anytime, or cloned CString within 5s).
      if (
        rawHex === lastCommittedRawHex &&
        (selfKey === lastCommittedSelfKey || elapsed < EXACT_DEDUP_WINDOW_MS)
      ) {
        lastCommittedTs = now;
        return;
      }
      // Truncated prefix of the just-committed full line (MaterialBrave balloon @k re-parse).
      if (
        lastCommittedRawHex.startsWith(rawHex) &&
        rawHex.length < lastCommittedRawHex.length &&
        elapsed < PREFIX_SUPPRESS_WINDOW_MS
      ) {
        return;
      }
      // Progressive @k / @e continuation extending the active box (Aozora) -> preserve active speaker!
      if (
        rawHex.startsWith(lastCommittedRawHex) &&
        rawHex.length > lastCommittedRawHex.length &&
        elapsed < EXTENSION_WINDOW_MS
      ) {
        commitDialogue(rawHex, lastCommittedSpeakerHex, selfKey, now);
        return;
      }
    }

    // 4. Queue as pending to allow immediate speaker nameplate pairing (40ms window).
    pending = {
      rawHex: rawHex,
      info: info,
      selfKey: selfKey,
      ts: now,
      timer: setTimeout(flushPending, SPEAKER_PAIR_MS),
    };
  }

  // ---------------------------------------------------------------------------
  // Installation
  // ---------------------------------------------------------------------------

  const secs = classifySections();
  if (secs.codeSecs.length === 0) {
    return;
  }

  const cStrVt = findMsvcRttiVtableX86(secs, CSTRING_RTTI);
  const cBalloonVt = findMsvcRttiVtableX86(secs, CBALLOON_RTTI);
  const cStrRange = computeClassCodeRange(cStrVt, secs.codeSecs);

  const parseInfo = discoverParseTags(secs, cStrRange);
  if (!parseInfo) {
    return;
  }

  const validVtableKeys = new Set();
  if (cStrVt && cStrVt.vtablePtr) {
    validVtableKeys.add(cStrVt.vtablePtr.toString());
  }
  if (cBalloonVt && cBalloonVt.vtablePtr) {
    validVtableKeys.add(cBalloonVt.vtablePtr.toString());
  }

  function hasValidCStringVtable(candPtr) {
    if (!candPtr || candPtr.isNull()) {
      return false;
    }
    try {
      if (candPtr.compare(MIN_USER_ADDR) < 0) {
        return false;
      }
      const vt = candPtr.readPointer();
      return validVtableKeys.has(vt.toString());
    } catch (_e) {
      return false;
    }
  }

  const parseAddr = mainBase.add(parseInfo.fnRva);
  const attached = attachUnique(parseAddr, {
    onEnter(args) {
      if (!active || RT._disposed) {
        return;
      }
      const ecxPtr = this.context.ecx;
      const arg0Ptr = args[0];
      let selfPtr = null;

      if (validVtableKeys.size > 0) {
        if (hasValidCStringVtable(ecxPtr)) {
          selfPtr = ecxPtr;
        } else if (hasValidCStringVtable(arg0Ptr)) {
          selfPtr = arg0Ptr;
        } else {
          return;
        }
      } else {
        // Stripped-RTTI fallback: probe ecx first, then args[0] (LTCG stack-passed `this`).
        const bEcx = readCStringObjectBytes(ecxPtr, parseInfo.strKind, parseInfo.strOff);
        if (bEcx && bEcx.length > 0) {
          handleParsedString(ecxPtr.toString(), bEcx);
          return;
        }
        const bArg0 = readCStringObjectBytes(arg0Ptr, parseInfo.strKind, parseInfo.strOff);
        if (bArg0 && bArg0.length > 0) {
          handleParsedString(arg0Ptr.toString(), bArg0);
        }
        return;
      }

      const bytes = readCStringObjectBytes(selfPtr, parseInfo.strKind, parseInfo.strOff);
      if (!bytes || bytes.length === 0) {
        return;
      }
      handleParsedString(selfPtr.toString(), bytes);
    },
  });

  if (attached) {
    claimGdiFallbackApis();
  }
})();
