(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "catsystem2:text";
  const HOOK_NAME = "CatSystem2";
  const PRIMARY_LABEL = "CatSystem2 · Lời thoại (catsystem2:text)";

  const PRIMARY_FLUSH_MS = 10;
  const NAMEPLATE_PAIR_MS = 35;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const SPEAKER_TTL_MS = 2000;
  const MAX_SCAN_BYTES = 4096;
  const MAX_UTF16_CHARS = 1024;

  // CatSystem2 kcTask* virtual message dispatcher slot index (slot[7], 6 stack args, ret 0x18).
  const TASK_MSG_SLOT = 7;
  // Upper switch table index for SetText inside kcTaskStringPlane2 / Nv / UTF8.
  const SET_TEXT_CASE_INDEX = 2;

  const PLANE2_RTTI = ".?AVkcTaskStringPlane2@@";
  const PLANENV_RTTI = ".?AVkcTaskStringPlaneNv@@";
  const PLANEUTF8_RTTI = ".?AVkcTaskStringPlaneUTF8@@";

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

  let active = true;

  // Caller address ranges for live display string-plane wrappers (SP2 / SPNv) vs backlog callers.
  const liveCallerRangesA = [];
  const liveCallerRangesW = [];

  // Speaker captured from backlog/log Core_SetA call right before SP2_Set live dialogue (CP932 games like harumina).
  let pendingLogSpeakerHex = "";
  let pendingLogSpeakerTs = 0;

  // Separate-instance nameplate pairing (e.g. `\\pc涼太` on nameplate `this` right before dialogue `this` on UTF-16/UTF-8 games like ana).
  let pendingNameplate = null;

  let lastCommittedKey = "";
  let lastCommittedTs = 0;

  const attachedAddrs = new Set();

  RT.registerCleanup(function () {
    active = false;
    if (pendingNameplate !== null && pendingNameplate.timer !== null) {
      clearTimeout(pendingNameplate.timer);
      pendingNameplate.timer = null;
    }
    pendingNameplate = null;
    pendingLogSpeakerHex = "";
    pendingLogSpeakerTs = 0;
    liveCallerRangesA.length = 0;
    liveCallerRangesW.length = 0;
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

  function readCStringBytes(ptrVal, maxBytes) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      if (ptrVal.compare(ptr(0x10000)) < 0) {
        return null;
      }
    } catch (_e) {
      return null;
    }
    const limit = maxBytes || MAX_SCAN_BYTES;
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

  function readWideStringSafe(ptrVal, maxChars) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      if (ptrVal.compare(ptr(0x10000)) < 0) {
        return null;
      }
    } catch (_e) {
      return null;
    }
    const limit = maxChars || MAX_UTF16_CHARS;
    try {
      let s = ptrVal.readUtf16String(limit);
      if (typeof s !== "string") {
        return null;
      }
      const nul = s.indexOf("\x00");
      if (nul !== -1) {
        s = s.slice(0, nul);
      }
      return s;
    } catch (_e) {
      return null;
    }
  }

  // Strip CatSystem2 inline control prefixes/markers solely for speaker/empty classification.
  const CS2_CTRL_PREVIEW_RE =
    /\\(?:pc|pl|pr|fn|wf|wp|tl|tr|tc|fr|fl)(?![A-Za-z]);?|\\(?:fc|cl|c)[0-9a-fA-F]{1,8};?|\\(?:f|s|w)[+-]?\d+;?|\\[@kpnr](?![A-Za-z])|[\uffff\uf8f1-\uf8f3]/g;

  function stripControlPreview(str) {
    if (!str) {
      return "";
    }
    return str.replace(CS2_CTRL_PREVIEW_RE, "").trim();
  }

  function isMeaningfulAnsiBytes(bytes) {
    if (!bytes || bytes.length === 0) {
      return false;
    }
    // Drop CatSystem2 1-byte private wait markers (0xfd / 0xfe / 0xff).
    if (bytes.length === 1 && bytes[0] >= 0xf0) {
      return false;
    }
    // Check whether stripping ASCII escape tags leaves any visible text.
    let i = 0;
    while (i < bytes.length) {
      const b = bytes[i];
      if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d || b >= 0xfd) {
        i += 1;
        continue;
      }
      if (b === 0x81 && i + 1 < bytes.length && bytes[i + 1] === 0x40) {
        i += 2;
        continue;
      }
      if (b === 0xe3 && i + 2 < bytes.length && bytes[i + 1] === 0x80 && bytes[i + 2] === 0x80) {
        i += 3;
        continue;
      }
      if (b === 0x5c && i + 1 < bytes.length) {
        // Skip short backslash control sequence (e.g. \pc, \@, \n, \fn)
        const c1 = bytes[i + 1];
        if (c1 === 0x40 || c1 === 0x6e || c1 === 0x72 || c1 === 0x6b) {
          i += 2;
          continue;
        }
        if (
          i + 2 < bytes.length &&
          ((c1 === 0x70 && (bytes[i + 2] === 0x63 || bytes[i + 2] === 0x6c || bytes[i + 2] === 0x72)) ||
            (c1 === 0x66 && (bytes[i + 2] === 0x6e || bytes[i + 2] === 0x72 || bytes[i + 2] === 0x6c)))
        ) {
          i += 3;
          continue;
        }
      }
      if (b >= 0x21) {
        return true;
      }
      i += 1;
    }
    return false;
  }

  function isLikelySpeakerWide(rawStr) {
    const cleaned = stripControlPreview(rawStr);
    if (!cleaned || cleaned.length > 36) {
      return false;
    }
    if (/[「」『』。、\r\n]/.test(cleaned)) {
      return false;
    }
    if (/^[0-9a-zA-Z_./\\-]+$/.test(cleaned) && (cleaned.indexOf("_") !== -1 || cleaned.indexOf("/") !== -1)) {
      return false;
    }
    return true;
  }

  function isLikelySpeakerAnsiBytes(bytes) {
    if (!bytes || bytes.length === 0 || bytes.length > 64) {
      return false;
    }
    if (!isMeaningfulAnsiBytes(bytes)) {
      return false;
    }
    for (let i = 0; i < bytes.length; i++) {
      const b0 = bytes[i];
      if (b0 === 0x0a || b0 === 0x0d || b0 === 0x22 || b0 === 0x5b || b0 === 0x5d) {
        return false;
      }
      if ((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) {
        const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
        // Reject Shift-JIS 「(81 75) 」(81 76) 『(81 77) 』(81 78) 。(81 42) 、(81 41)
        if (
          b0 === 0x81 &&
          (b1 === 0x41 || b1 === 0x42 || b1 === 0x75 || b1 === 0x76 || b1 === 0x77 || b1 === 0x78)
        ) {
          return false;
        }
        i += 1;
      }
    }
    return true;
  }

  // ---------------------------------------------------------------------------
  // PE Section & MSVC x86 RTTI / Switch-Table Discovery (Zero AOB)
  // ---------------------------------------------------------------------------

  function collectSections() {
    const codeSecs = [];
    const rdataSecs = [];
    const dataSecs = [];
    if (!meta || !meta.sections || meta.sections.length === 0) {
      return { codeSecs: codeSecs, rdataSecs: rdataSecs, dataSecs: dataSecs };
    }
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const lower = sec.name.toLowerCase();
      const isExec = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      if (isExec) {
        codeSecs.push(sec);
      } else if (lower.indexOf("rdata") !== -1) {
        rdataSecs.push(sec);
        dataSecs.push(sec);
      } else if (lower !== ".reloc" && lower !== ".rsrc" && lower !== ".pdata") {
        dataSecs.push(sec);
      }
    }
    if (rdataSecs.length === 0) {
      for (let i = 0; i < dataSecs.length; i++) {
        rdataSecs.push(dataSecs[i]);
      }
    }
    return { codeSecs: codeSecs, rdataSecs: rdataSecs, dataSecs: dataSecs };
  }

  function isRvaInSections(rva, secs) {
    for (let i = 0; i < secs.length; i++) {
      const s = secs[i];
      if (rva >= s.rva && rva < s.rva + s.span) {
        return true;
      }
    }
    return false;
  }

  function asciiToNulBytes(str) {
    const arr = new Uint8Array(str.length + 1);
    for (let i = 0; i < str.length; i++) {
      arr[i] = str.charCodeAt(i) & 0xff;
    }
    arr[str.length] = 0;
    return arr;
  }

  function readU32Safe(addr) {
    try {
      return addr.readU32() >>> 0;
    } catch (_e) {
      return 0;
    }
  }

  function findBytesInSections(secs, needle, requireNulBefore) {
    const hits = [];
    const CHUNK_SIZE = 256 * 1024;
    const nLen = needle.length;
    const overlap = Math.max(32, nLen + 4);
    const first = needle[0];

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
          for (let pos = 0; pos <= limit; pos++) {
            if (view[pos] !== first) {
              continue;
            }
            if (requireNulBefore && offset + pos > 0 && pos > 0 && view[pos - 1] !== 0) {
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
              const hitRva = sec.rva + offset + pos;
              if (hits.indexOf(hitRva) === -1) {
                hits.push(hitRva);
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

  function findU32AlignedInSections(secs, targetU32) {
    const hits = [];
    const CHUNK_SIZE = 256 * 1024;
    const b0 = targetU32 & 0xff;
    const b1 = (targetU32 >>> 8) & 0xff;
    const b2 = (targetU32 >>> 16) & 0xff;
    const b3 = (targetU32 >>> 24) & 0xff;

    for (let sIdx = 0; sIdx < secs.length; sIdx++) {
      const sec = secs[sIdx];
      let offset = 0;
      while (offset + 4 <= sec.span) {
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
          for (let pos = 0; pos <= limit; pos += 4) {
            if (
              view[pos] === b0 &&
              view[pos + 1] === b1 &&
              view[pos + 2] === b2 &&
              view[pos + 3] === b3
            ) {
              hits.push(sec.rva + offset + pos);
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE;
      }
    }
    return hits;
  }

  function findRttiSlotRva(secs, clsName, slotIdx) {
    const baseU32 = mainBase.toUInt32() >>> 0;
    const nameHits = findBytesInSections(secs.dataSecs, asciiToNulBytes(clsName), true);
    for (let h = 0; h < nameHits.length; h++) {
      const nameRva = nameHits[h];
      if (nameRva < 8) {
        continue;
      }
      const tdVa = (baseU32 + nameRva - 8) >>> 0;
      const colHits = findU32AlignedInSections(secs.rdataSecs, tdVa);
      for (let k = 0; k < colHits.length; k++) {
        const tdFieldRva = colHits[k];
        if (tdFieldRva < 12) {
          continue;
        }
        const colRva = tdFieldRva - 12;
        const colAddr = mainBase.add(colRva);
        if (
          readU32Safe(colAddr) !== 0 ||
          readU32Safe(colAddr.add(4)) !== 0 ||
          readU32Safe(colAddr.add(8)) !== 0
        ) {
          continue;
        }
        const colVa = (baseU32 + colRva) >>> 0;
        const vtMetaHits = findU32AlignedInSections(secs.rdataSecs, colVa);
        for (let v = 0; v < vtMetaHits.length; v++) {
          const vtRva = vtMetaHits[v] + 4;
          let validSlots = 0;
          for (let s = 0; s <= slotIdx; s++) {
            const sv = readU32Safe(mainBase.add(vtRva + s * 4));
            if (sv > baseU32 && isRvaInSections((sv - baseU32) >>> 0, secs.codeSecs)) {
              validSlots += 1;
            }
          }
          if (validSlots < slotIdx + 1) {
            continue;
          }
          const targetVa = readU32Safe(mainBase.add(vtRva + slotIdx * 4));
          return (targetVa - baseU32) >>> 0;
        }
      }
    }
    return 0;
  }

  // Follow kcTaskStringPlane*::slot[7] upper command switch table -> case 2 (SetText).
  function resolveCase2RvaFromDispatcher(secs, slot7Rva) {
    if (!slot7Rva) {
      return 0;
    }
    const baseU32 = mainBase.toUInt32() >>> 0;
    let ab = null;
    try {
      ab = mainBase.add(slot7Rva).readByteArray(0x180);
    } catch (_e) {
      return 0;
    }
    if (!ab) {
      return 0;
    }
    const view = new Uint8Array(ab);
    const dv = new DataView(ab);

    let jgDestRva = 0;
    for (let i = 0; i <= view.length - 12; i++) {
      // `cmp ecx, imm32` (81 f9 <imm32>) followed by `jg rel32` (0f 8f <rel32>)
      if (view[i] === 0x81 && view[i + 1] === 0xf9 && view[i + 6] === 0x0f && view[i + 7] === 0x8f) {
        const imm = dv.getUint32(i + 2, true);
        if (imm >= 0x100 && imm <= 0x400) {
          const rel = dv.getInt32(i + 8, true);
          const dest = (slot7Rva + i + 12 + rel) >>> 0;
          if (isRvaInSections(dest, secs.codeSecs)) {
            jgDestRva = dest;
            break;
          }
        }
      }
    }
    if (!jgDestRva) {
      return 0;
    }

    let jgAb = null;
    try {
      jgAb = mainBase.add(jgDestRva).readByteArray(64);
    } catch (_e) {
      return 0;
    }
    if (!jgAb) {
      return 0;
    }
    const jgView = new Uint8Array(jgAb);
    const jgDv = new DataView(jgAb);

    for (let j = 0; j <= jgView.length - 7; j++) {
      // `jmp dword ptr [eax*4 + jumpTableVa]` (ff 24 85 <va>)
      if (jgView[j] === 0xff && jgView[j + 1] === 0x24 && jgView[j + 2] === 0x85) {
        const jtVa = jgDv.getUint32(j + 3, true);
        if (jtVa <= baseU32) {
          continue;
        }
        const jtRva = (jtVa - baseU32) >>> 0;
        const case2Va = readU32Safe(mainBase.add(jtRva + SET_TEXT_CASE_INDEX * 4));
        if (case2Va > baseU32) {
          const case2Rva = (case2Va - baseU32) >>> 0;
          if (isRvaInSections(case2Rva, secs.codeSecs)) {
            return case2Rva;
          }
        }
      }
    }
    return 0;
  }

  // Inspect a candidate SetText wrapper:
  //   mov ecx, [ecx+8]; test ecx, ecx; jnz +5; xor eax, eax; ret 4
  //   push [esp+4]; call Core_Set; mov eax, 1; ret 4
  // Returns inner Core_Set RVA if matched, else 0.
  function unwrapSetTextCoreCall(secs, wrapperRva) {
    if (!wrapperRva) {
      return 0;
    }
    let ab = null;
    try {
      ab = mainBase.add(wrapperRva).readByteArray(36);
    } catch (_e) {
      return 0;
    }
    if (!ab) {
      return 0;
    }
    const view = new Uint8Array(ab);
    const dv = new DataView(ab);

    // Must contain `ret 4` (c2 04 00) within 32 bytes and `push [esp+4]; call rel32` (ff 74 24 04 e8)
    let hasRet4 = false;
    for (let i = 0; i <= view.length - 3; i++) {
      if (view[i] === 0xc2 && view[i + 1] === 0x04 && view[i + 2] === 0x00) {
        hasRet4 = true;
        break;
      }
    }
    if (!hasRet4) {
      return 0;
    }
    for (let i = 0; i <= view.length - 9; i++) {
      if (
        view[i] === 0xff &&
        view[i + 1] === 0x74 &&
        view[i + 2] === 0x24 &&
        view[i + 3] === 0x04 &&
        view[i + 4] === 0xe8
      ) {
        const rel = dv.getInt32(i + 5, true);
        const coreRva = (wrapperRva + i + 9 + rel) >>> 0;
        if (isRvaInSections(coreRva, secs.codeSecs)) {
          return coreRva;
        }
      }
    }
    return 0;
  }

  // Scan direct calls inside `case2Rva` (first 96 bytes) for a wrapper calling `Core_Set`.
  function resolveWrapperAndCoreFromCase2(secs, case2Rva) {
    if (!case2Rva) {
      return null;
    }
    let ab = null;
    try {
      ab = mainBase.add(case2Rva).readByteArray(96);
    } catch (_e) {
      return null;
    }
    if (!ab) {
      return null;
    }
    const view = new Uint8Array(ab);
    const dv = new DataView(ab);

    let firstCodeCall = 0;
    for (let i = 0; i <= view.length - 5; i++) {
      if (view[i] !== 0xe8) {
        continue;
      }
      const rel = dv.getInt32(i + 1, true);
      const targetRva = (case2Rva + i + 5 + rel) >>> 0;
      if (!isRvaInSections(targetRva, secs.codeSecs)) {
        continue;
      }
      if (!firstCodeCall) {
        firstCodeCall = targetRva;
      }
      const coreRva = unwrapSetTextCoreCall(secs, targetRva);
      if (coreRva) {
        return { wrapperRva: targetRva, coreRva: coreRva };
      }
    }
    if (firstCodeCall) {
      return { wrapperRva: firstCodeCall, coreRva: 0 };
    }
    return null;
  }

  function isInCallerRanges(addr, ranges) {
    if (!addr || addr.isNull()) {
      return false;
    }
    for (let i = 0; i < ranges.length; i++) {
      const r = ranges[i];
      if (addr.compare(r.start) >= 0 && addr.compare(r.end) < 0) {
        return true;
      }
    }
    return false;
  }

  // ---------------------------------------------------------------------------
  // Dialogue Emission & Dual-Mode Speaker Pairing
  // ---------------------------------------------------------------------------

  function commitDialogue(optsPayload) {
    if (!active || RT._disposed) {
      return;
    }
    const now = Date.now();
    const dedupKey =
      (optsPayload.speaker || "") +
      "|" +
      (optsPayload.speakerHex || "") +
      "|" +
      (optsPayload.text || optsPayload.rawHex || "");
    if (isDuplicateCommit(dedupKey, now)) {
      return;
    }

    const emitOpts = {
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    };
    if (optsPayload.text !== undefined) {
      emitOpts.text = optsPayload.text;
      emitOpts.encoding = "utf-16le";
    } else {
      emitOpts.rawHex = optsPayload.rawHex;
      emitOpts.encoding = "auto";
    }
    if (optsPayload.speaker) {
      emitOpts.speaker = optsPayload.speaker;
    } else if (optsPayload.speakerHex) {
      emitOpts.speakerHex = optsPayload.speakerHex;
    }
    RT.emit(emitOpts);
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
    if (item.isWide) {
      commitDialogue({ text: item.text });
    } else {
      commitDialogue({ rawHex: item.rawHex });
    }
  }

  function handleLiveAnsi(thisPtr, textPtr) {
    const bytes = readCStringBytes(textPtr, MAX_SCAN_BYTES);
    if (bytes === null) {
      return;
    }
    if (bytes.length === 0) {
      // Empty clear call resets pending speaker before the next narration line.
      pendingLogSpeakerHex = "";
      pendingLogSpeakerTs = 0;
      return;
    }
    if (!isMeaningfulAnsiBytes(bytes)) {
      return;
    }
    const rawHex = RT.bytesToHex(bytes);
    if (!rawHex) {
      return;
    }

    const now = Date.now();
    const thisKey = thisPtr && !thisPtr.isNull() ? thisPtr.toString() : "0x0";
    let speakerHex = "";

    // 1. Backlog-supplied speaker (e.g. harumina: Core_SetA from backlog right before SP2_Set).
    if (pendingLogSpeakerHex && now - pendingLogSpeakerTs <= SPEAKER_TTL_MS && pendingLogSpeakerHex !== rawHex) {
      speakerHex = pendingLogSpeakerHex;
    }
    pendingLogSpeakerHex = "";
    pendingLogSpeakerTs = 0;

    // 2. Separate-instance nameplate pairing (different `this` right before dialogue `this`).
    if (pendingNameplate !== null) {
      const prev = pendingNameplate;
      if (prev.timer !== null) {
        clearTimeout(prev.timer);
        prev.timer = null;
      }
      pendingNameplate = null;

      if (!speakerHex && !prev.isWide && prev.thisKey !== thisKey && prev.rawHex !== rawHex && now - prev.ts <= SPEAKER_TTL_MS) {
        speakerHex = prev.rawHex;
      } else {
        if (prev.isWide) {
          commitDialogue({ text: prev.text });
        } else {
          commitDialogue({ rawHex: prev.rawHex });
        }
      }
    }

    if (!speakerHex && isLikelySpeakerAnsiBytes(bytes)) {
      pendingNameplate = {
        isWide: false,
        thisKey: thisKey,
        rawHex: rawHex,
        ts: now,
        timer: setTimeout(function () {
          flushPendingNameplate();
        }, NAMEPLATE_PAIR_MS),
      };
      return;
    }

    commitDialogue({ rawHex: rawHex, speakerHex: speakerHex });
  }

  function handleBacklogAnsi(textPtr) {
    const bytes = readCStringBytes(textPtr, 128);
    if (!bytes || bytes.length === 0) {
      return;
    }
    if (isLikelySpeakerAnsiBytes(bytes)) {
      const hex = RT.bytesToHex(bytes);
      if (hex) {
        pendingLogSpeakerHex = hex;
        pendingLogSpeakerTs = Date.now();
      }
    }
  }

  function handleLiveWide(thisPtr, textPtr) {
    const rawText = readWideStringSafe(textPtr, MAX_UTF16_CHARS);
    if (rawText === null) {
      return;
    }
    if (rawText.length === 0) {
      return;
    }
    const cleaned = stripControlPreview(rawText);
    if (!cleaned) {
      // Bare control tags such as "\pc" or "\uffff" carry no dialogue text.
      return;
    }

    const now = Date.now();
    const thisKey = thisPtr && !thisPtr.isNull() ? thisPtr.toString() : "0x0";
    let speaker = "";

    if (pendingNameplate !== null) {
      const prev = pendingNameplate;
      if (prev.timer !== null) {
        clearTimeout(prev.timer);
        prev.timer = null;
      }
      pendingNameplate = null;

      if (prev.isWide && prev.thisKey !== thisKey && prev.text !== rawText && now - prev.ts <= SPEAKER_TTL_MS) {
        speaker = prev.text;
      } else if (prev.isWide) {
        commitDialogue({ text: prev.text });
      } else {
        commitDialogue({ rawHex: prev.rawHex });
      }
    }

    if (!speaker && isLikelySpeakerWide(rawText)) {
      pendingNameplate = {
        isWide: true,
        thisKey: thisKey,
        text: rawText,
        ts: now,
        timer: setTimeout(function () {
          flushPendingNameplate();
        }, NAMEPLATE_PAIR_MS),
      };
      return;
    }

    commitDialogue({ text: rawText, speaker: speaker });
  }

  // ---------------------------------------------------------------------------
  // Bootstrap Discovery & Hook Installation
  // ---------------------------------------------------------------------------

  if (!meta || meta.isX64 || Process.arch !== "ia32") {
    return;
  }
  const secs = collectSections();
  if (secs.codeSecs.length === 0 || secs.rdataSecs.length === 0) {
    return;
  }

  const sp2Slot7 = findRttiSlotRva(secs, PLANE2_RTTI, TASK_MSG_SLOT);
  const spNvSlot7 = findRttiSlotRva(secs, PLANENV_RTTI, TASK_MSG_SLOT);
  const spU8Slot7 = findRttiSlotRva(secs, PLANEUTF8_RTTI, TASK_MSG_SLOT);

  const sp2Info = resolveWrapperAndCoreFromCase2(secs, resolveCase2RvaFromDispatcher(secs, sp2Slot7));
  const spNvInfo = resolveWrapperAndCoreFromCase2(secs, resolveCase2RvaFromDispatcher(secs, spNvSlot7));
  const spU8Info = resolveWrapperAndCoreFromCase2(secs, resolveCase2RvaFromDispatcher(secs, spU8Slot7));

  // Register live-display caller address ranges for ANSI/UTF-8 Core_SetA
  if (sp2Info && sp2Info.wrapperRva) {
    liveCallerRangesA.push({
      start: mainBase.add(sp2Info.wrapperRva),
      end: mainBase.add(sp2Info.wrapperRva + 0x40),
    });
  }
  if (spNvInfo && spNvInfo.wrapperRva) {
    liveCallerRangesA.push({
      start: mainBase.add(spNvInfo.wrapperRva),
      end: mainBase.add(spNvInfo.wrapperRva + 0x200),
    });
  }

  // Attach Core_SetA (handles BOTH live SP2/SPNv display AND backlog speaker correlation)
  const coreARva = (sp2Info && sp2Info.coreRva) || (spNvInfo && spNvInfo.coreRva) || 0;
  if (coreARva) {
    attachUnique(mainBase.add(coreARva), {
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
          if (isInCallerRanges(this.returnAddress, liveCallerRangesA)) {
            const thisPtr = this.context && this.context.ecx ? this.context.ecx : ptr(0);
            handleLiveAnsi(thisPtr, args[0]);
          } else {
            handleBacklogAnsi(args[0]);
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
  } else if (sp2Info && sp2Info.wrapperRva) {
    // Fallback if wrapper did not delegate to a separate Core_SetA
    attachUnique(mainBase.add(sp2Info.wrapperRva), {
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
          const thisPtr = this.context && this.context.ecx ? this.context.ecx : ptr(0);
          handleLiveAnsi(thisPtr, args[0]);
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

  // Attach Core_SetW / SPU8_SetW for UTF-16LE / UTF-8 CatSystem2 games (e.g. 2018+)
  if (spU8Info && spU8Info.wrapperRva) {
    liveCallerRangesW.push({
      start: mainBase.add(spU8Info.wrapperRva),
      end: mainBase.add(spU8Info.wrapperRva + 0x40),
    });
    const targetWRva = spU8Info.coreRva || spU8Info.wrapperRva;
    const checkCallerW = Boolean(spU8Info.coreRva);
    attachUnique(mainBase.add(targetWRva), {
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
          if (!checkCallerW || isInCallerRanges(this.returnAddress, liveCallerRangesW)) {
            const thisPtr = this.context && this.context.ecx ? this.context.ecx : ptr(0);
            handleLiveWide(thisPtr, args[0]);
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
  }
})();
