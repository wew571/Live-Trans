(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "bgi:text";
  const HOOK_NAME = "BGI";
  const PRIMARY_LABEL = "BGI / Ethornell · Lời thoại (bgi:text)";

  const PRIMARY_FLUSH_MS = 10;
  const NAMEPLATE_PAIR_MS = 35;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const SPEAKER_TTL_MS = 2000;
  const MB_PAIR_WINDOW_MS = 60;
  const MAX_SCAN_BYTES = 4096;
  const MAX_UTF16_CHARS = 512;

  // CProcDspMsgEx / CProcDspMsgExVE vtable slot index for dialogue display (ret 0x34, 13 stack args; args[2] = pText).
  const MSG_EX_DISPLAY_SLOT = 13;
  const MSG_EX_TAG_PARSER_SLOT = 15;
  const MSG_EX_RET_IMM16 = 0x34;

  const RTTI_CLASS_NAMES = [
    ".?AVCProcDspMsgEx@@",
    ".?AVCProcDspMsgExVE@@",
  ];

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
  let primaryAttached = false;

  // MultiByteToWideChar(932) -> UTF-16 speaker correlation (used by BGI 1.6x UTF-8 games
  // where script VM converts CP932 dialogue + speaker to UTF-8 right before slot[13]).
  const lastMbByCaller = new Map();
  const pendingSpeakerByText = new Map();

  // Separate-instance CProcDspMsgEx nameplate pairing (for BGI games drawing speaker
  // names via a second CProcDspMsgEx object right before the main dialogue object).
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
    lastMbByCaller.clear();
    pendingSpeakerByText.clear();
    attachedAddrs.clear();
  });

  function isInMainExe(addr) {
    if (!addr || addr.isNull()) {
      return false;
    }
    try {
      return addr.compare(mainBase.add(0x1000)) >= 0 && addr.compare(mainEnd) < 0;
    } catch (_e) {
      return false;
    }
  }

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
    return out.length > 0 ? out : null;
  }

  function hasNonWhitespaceBytes(bytes) {
    if (!bytes || bytes.length === 0) {
      return false;
    }
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) {
        continue;
      }
      // Shift-JIS fullwidth space 0x81 0x40
      if (b === 0x81 && i + 1 < bytes.length && bytes[i + 1] === 0x40) {
        i += 1;
        continue;
      }
      // UTF-8 fullwidth space E3 80 80
      if (
        b === 0xe3 &&
        i + 2 < bytes.length &&
        bytes[i + 1] === 0x80 &&
        bytes[i + 2] === 0x80
      ) {
        i += 2;
        continue;
      }
      if (b >= 0x21) {
        return true;
      }
    }
    return false;
  }

  function tryDecodeUtf8Strict(bytes) {
    if (!bytes || bytes.length === 0) {
      return null;
    }
    const chars = [];
    let i = 0;
    const len = bytes.length;
    while (i < len) {
      const b0 = bytes[i];
      if (b0 < 0x80) {
        if ((b0 >= 0x01 && b0 <= 0x08) || b0 === 0x0b || b0 === 0x0c || (b0 >= 0x0e && b0 <= 0x1f) || b0 === 0x7f) {
          return null;
        }
        chars.push(String.fromCharCode(b0));
        i += 1;
      } else if ((b0 & 0xe0) === 0xc0) {
        if (i + 1 >= len) {
          return null;
        }
        const b1 = bytes[i + 1];
        if ((b1 & 0xc0) !== 0x80) {
          return null;
        }
        const cp = ((b0 & 0x1f) << 6) | (b1 & 0x3f);
        if (cp < 0x80 || (cp >= 0x80 && cp <= 0x9f)) {
          return null;
        }
        chars.push(String.fromCharCode(cp));
        i += 2;
      } else if ((b0 & 0xf0) === 0xe0) {
        if (i + 2 >= len) {
          return null;
        }
        const b1 = bytes[i + 1];
        const b2 = bytes[i + 2];
        if ((b1 & 0xc0) !== 0x80 || (b2 & 0xc0) !== 0x80) {
          return null;
        }
        const cp = ((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f);
        if (cp < 0x800 || (cp >= 0xd800 && cp <= 0xdfff) || (cp >= 0xe000 && cp <= 0xf8ff)) {
          return null;
        }
        chars.push(String.fromCharCode(cp));
        i += 3;
      } else if ((b0 & 0xf8) === 0xf0) {
        if (i + 3 >= len) {
          return null;
        }
        const b1 = bytes[i + 1];
        const b2 = bytes[i + 2];
        const b3 = bytes[i + 3];
        if ((b1 & 0xc0) !== 0x80 || (b2 & 0xc0) !== 0x80 || (b3 & 0xc0) !== 0x80) {
          return null;
        }
        const cp =
          ((b0 & 0x07) << 18) |
          ((b1 & 0x3f) << 12) |
          ((b2 & 0x3f) << 6) |
          (b3 & 0x3f);
        if (cp < 0x10000 || cp > 0x10ffff) {
          return null;
        }
        chars.push(String.fromCodePoint(cp));
        i += 4;
      } else {
        return null;
      }
    }
    return chars.join("");
  }

  const ASSET_FILE_RE = /^[\w.\-/\\]+\.(?:png|jpe?g|bmp|ogg|wav|arc|dat|bin|txt|ini|cfg|exe|dll|ttf|otf)$/i;
  const FILE_PATH_RE = /^(?:[A-Za-z]:[\\/]|\\\\|\.\.?[\\/]|\/[A-Za-z0-9_.\-]+(?:\/[A-Za-z0-9_.\-]+)+|[A-Za-z0-9_.\-]+(?:[\\/][A-Za-z0-9_.\-]+)+)$/;

  function isAssetOrPath(str) {
    return ASSET_FILE_RE.test(str) || FILE_PATH_RE.test(str);
  }

  function isLikelySpeakerString(str) {
    if (!str) {
      return false;
    }
    const trimmed = str.trim();
    if (!trimmed || trimmed.length > 36) {
      return false;
    }
    if (/[「」『』。、\r\n<>]/.test(trimmed)) {
      return false;
    }
    if (isAssetOrPath(trimmed)) {
      return false;
    }
    if (/^[0-9a-zA-Z_]+$/.test(trimmed) && (trimmed.indexOf("_") !== -1 || /\d/.test(trimmed))) {
      return false;
    }
    return true;
  }

  function isLikelySpeakerBytes(bytes, utf8Text) {
    if (utf8Text !== null) {
      return isLikelySpeakerString(utf8Text);
    }
    if (!bytes || bytes.length === 0 || bytes.length > 64) {
      return false;
    }
    if (!hasNonWhitespaceBytes(bytes)) {
      return false;
    }
    for (let i = 0; i < bytes.length; i++) {
      const b0 = bytes[i];
      if (b0 === 0x0a || b0 === 0x0d || b0 === 0x3c || b0 === 0x3e || b0 === 0x22) {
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

  function isLikelyDialogueText(str) {
    if (!str) {
      return false;
    }
    const trimmed = str.trim();
    if (trimmed.length < 2) {
      return false;
    }
    if (isAssetOrPath(trimmed)) {
      return false;
    }
    return /[「」『』（）？！。、…―\n]/.test(trimmed) || trimmed.length >= 6;
  }

  // ---------------------------------------------------------------------------
  // PE Section & Structural Vtable Helpers (Zero AOB)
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

  function asciiToNulBytes(str) {
    const arr = new Uint8Array(str.length + 1);
    for (let i = 0; i < str.length; i++) {
      arr[i] = str.charCodeAt(i) & 0xff;
    }
    arr[str.length] = 0;
    return arr;
  }

  function hasRetImm16(fnAddr, imm16) {
    try {
      const ab = fnAddr.readByteArray(128);
      if (!ab) {
        return false;
      }
      const view = new Uint8Array(ab);
      const lo = imm16 & 0xff;
      const hi = (imm16 >>> 8) & 0xff;
      for (let i = 0; i <= view.length - 3; i++) {
        if (view[i] === 0xc2 && view[i + 1] === lo && view[i + 2] === hi) {
          return true;
        }
      }
    } catch (_e) {
      return false;
    }
    return false;
  }

  function readU32Safe(addr) {
    try {
      return addr.readU32() >>> 0;
    } catch (_e) {
      return 0;
    }
  }

  // Tier 1: Standard MSVC x86 RTTI (TypeDescriptor -> CompleteObjectLocator -> vtable -> slot[13])
  function discoverViaMsvcRtti(secs) {
    const targets = [];
    if (!meta || meta.isX64 || Process.arch !== "ia32") {
      return targets;
    }
    const baseU32 = mainBase.toUInt32() >>> 0;
    const seen = new Set();

    for (let cIdx = 0; cIdx < RTTI_CLASS_NAMES.length; cIdx++) {
      const clsName = RTTI_CLASS_NAMES[cIdx];
      const nameHits = findBytesInSections(secs.dataSecs, asciiToNulBytes(clsName), true);
      for (let h = 0; h < nameHits.length; h++) {
        const nameRva = nameHits[h];
        if (nameRva < 8) {
          continue;
        }
        const tdVa = (baseU32 + nameRva - 8) >>> 0;
        // MSVC x86 RTTICompleteObjectLocator: { signature=0, offset=0, cdOffset=0, pTypeDescriptor=tdVa }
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
            const slot13Va = readU32Safe(mainBase.add(vtRva + MSG_EX_DISPLAY_SLOT * 4));
            if (slot13Va <= baseU32) {
              continue;
            }
            const slot13Rva = (slot13Va - baseU32) >>> 0;
            if (!isRvaInSections(slot13Rva, secs.codeSecs)) {
              continue;
            }
            // Validate preceding slots point into executable code
            let validSlots = 0;
            for (let s = 0; s <= MSG_EX_DISPLAY_SLOT; s++) {
              const sv = readU32Safe(mainBase.add(vtRva + s * 4));
              if (sv > baseU32 && isRvaInSections((sv - baseU32) >>> 0, secs.codeSecs)) {
                validSlots += 1;
              }
            }
            if (validSlots < 12) {
              continue;
            }
            const fnAddr = mainBase.add(slot13Rva);
            const key = fnAddr.toString();
            if (!seen.has(key)) {
              seen.add(key);
              targets.push(fnAddr);
            }
          }
        }
      }
    }
    return targets;
  }

  // Tier 2: Pre-RTTI structural discovery (<L> tag xref -> slot[15] in .rdata vtable -> slot[13] ret 0x34)
  function discoverViaTagTableVtable(secs) {
    const targets = [];
    if (
      !meta ||
      meta.isX64 ||
      Process.arch !== "ia32" ||
      typeof RT.findStaticStringXrefs !== "function"
    ) {
      return targets;
    }

    const xrefsByStr = RT.findStaticStringXrefs(mainExe, ["<L>"]);
    const hits = xrefsByStr && Array.isArray(xrefsByStr["<L>"]) ? xrefsByStr["<L>"] : [];
    if (hits.length === 0) {
      return targets;
    }

    const baseU32 = mainBase.toUInt32() >>> 0;
    const seen = new Set();

    function recordTarget(fnRva) {
      const fnAddr = mainBase.add(fnRva);
      const key = fnAddr.toString();
      if (!seen.has(key)) {
        seen.add(key);
        targets.push(fnAddr);
      }
    }

    for (let h = 0; h < hits.length; h++) {
      const xrefRva = hits[h].instrRva;
      if (!xrefRva || xrefRva <= 0) {
        continue;
      }
      const minFnRva = xrefRva > 0x800 ? xrefRva - 0x800 : 0;

      for (let sIdx = 0; sIdx < secs.rdataSecs.length; sIdx++) {
        const sec = secs.rdataSecs[sIdx];
        const minSlotOff = MSG_EX_TAG_PARSER_SLOT * 4;
        if (sec.span <= minSlotOff + 4) {
          continue;
        }
        let ab = null;
        try {
          ab = mainBase.add(sec.rva).readByteArray(sec.span);
        } catch (_e) {
          ab = null;
        }
        if (!ab) {
          continue;
        }
        const dv = new DataView(ab);
        for (let off = minSlotOff; off <= sec.span - 4; off += 4) {
          const val = dv.getUint32(off, true);
          if (val <= baseU32) {
            continue;
          }
          const fnRva = (val - baseU32) >>> 0;
          if (fnRva < minFnRva || fnRva > xrefRva) {
            continue;
          }
          const slot13Val = dv.getUint32(off - (MSG_EX_TAG_PARSER_SLOT - MSG_EX_DISPLAY_SLOT) * 4, true);
          if (slot13Val <= baseU32) {
            continue;
          }
          const slot13Rva = (slot13Val - baseU32) >>> 0;
          if (!isRvaInSections(slot13Rva, secs.codeSecs)) {
            continue;
          }
          if (!hasRetImm16(mainBase.add(slot13Rva), MSG_EX_RET_IMM16)) {
            continue;
          }
          let prevCode = 0;
          for (let k = 1; k <= MSG_EX_TAG_PARSER_SLOT; k++) {
            const pv = dv.getUint32(off - k * 4, true);
            if (pv > baseU32 && isRvaInSections((pv - baseU32) >>> 0, secs.codeSecs)) {
              prevCode += 1;
            }
          }
          if (prevCode < 12) {
            continue;
          }
          recordTarget(slot13Rva);

          // Check adjacent CProcDspMsgExVE vtable immediately following in .rdata
          const veScanEnd = Math.min(sec.span - 4, off + 24 * 4);
          for (let veOff = off + 4; veOff <= veScanEnd; veOff += 4) {
            const veVal = dv.getUint32(veOff, true);
            if (veVal <= baseU32) {
              continue;
            }
            const veRva = (veVal - baseU32) >>> 0;
            if (
              veRva !== slot13Rva &&
              isRvaInSections(veRva, secs.codeSecs) &&
              hasRetImm16(mainBase.add(veRva), MSG_EX_RET_IMM16)
            ) {
              recordTarget(veRva);
              break;
            }
          }
        }
      }
    }
    return targets;
  }

  // ---------------------------------------------------------------------------
  // Dialogue Emission & Speaker Pairing
  // ---------------------------------------------------------------------------

  function commitDialogue(rawHex, speakerStr, speakerHex) {
    if (!active || RT._disposed || !rawHex) {
      return;
    }
    const now = Date.now();
    const dedupKey = (speakerStr || "") + "|" + (speakerHex || "") + "|" + rawHex;
    if (isDuplicateCommit(dedupKey, now)) {
      return;
    }
    const opts = {
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      rawHex: rawHex,
      encoding: "auto",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    };
    if (speakerStr) {
      opts.speaker = speakerStr;
    } else if (speakerHex) {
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
    commitDialogue(item.rawHex, "", "");
  }

  function consumeMbSpeakerForText(utf8Text, now) {
    if (!utf8Text) {
      return "";
    }
    const entry = pendingSpeakerByText.get(utf8Text);
    if (!entry) {
      return "";
    }
    pendingSpeakerByText.delete(utf8Text);
    if (now - entry.ts <= SPEAKER_TTL_MS) {
      return entry.speaker;
    }
    return "";
  }

  function handleDisplayMessage(thisPtr, textPtr) {
    if (!active || RT._disposed) {
      return;
    }
    const bytes = readCStringBytes(textPtr, MAX_SCAN_BYTES);
    if (!bytes || !hasNonWhitespaceBytes(bytes)) {
      return;
    }
    const rawHex = RT.bytesToHex(bytes);
    if (!rawHex) {
      return;
    }

    const now = Date.now();
    const thisKey = thisPtr && !thisPtr.isNull() ? thisPtr.toString() : "0x0";
    const utf8Text = tryDecodeUtf8Strict(bytes);

    // 1. Exact text-key speaker match from VM CP932->UTF8 pre-conversion (e.g. BGI 1.667+).
    let speakerStr = consumeMbSpeakerForText(utf8Text, now);
    let speakerHex = "";

    // 2. Separate-instance nameplate pairing (different `this` firing right before dialogue).
    if (pendingNameplate !== null) {
      const prev = pendingNameplate;
      if (prev.timer !== null) {
        clearTimeout(prev.timer);
        prev.timer = null;
      }
      pendingNameplate = null;

      if (
        !speakerStr &&
        prev.thisKey !== thisKey &&
        prev.rawHex !== rawHex &&
        now - prev.ts <= SPEAKER_TTL_MS
      ) {
        speakerHex = prev.rawHex;
      } else {
        // Same `this` or already matched a speaker: flush previous standalone line first.
        commitDialogue(prev.rawHex, "", "");
      }
    }

    // If this call has no paired speaker yet and looks like a standalone short speaker label
    // on its own `this` instance, hold briefly for a different-`this` dialogue call.
    if (!speakerStr && !speakerHex && isLikelySpeakerBytes(bytes, utf8Text)) {
      pendingNameplate = {
        thisKey: thisKey,
        rawHex: rawHex,
        ts: now,
        timer: setTimeout(function () {
          flushPendingNameplate();
        }, NAMEPLATE_PAIR_MS),
      };
      return;
    }

    commitDialogue(rawHex, speakerStr, speakerHex);
  }

  function hookDisplayTargets(targets) {
    let hookedAny = false;
    for (let i = 0; i < targets.length; i++) {
      const ok = attachUnique(targets[i], {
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
            handleDisplayMessage(thisPtr, args[2]);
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
      if (ok) {
        hookedAny = true;
      }
    }
    return hookedAny;
  }

  // ---------------------------------------------------------------------------
  // Auxiliary MultiByteToWideChar(932) Speaker Correlator
  // ---------------------------------------------------------------------------

  function attachSpeakerCorrelator() {
    const mbtwAddr =
      RT.findExport("kernelbase.dll", "MultiByteToWideChar") ||
      RT.findExport("kernel32.dll", "MultiByteToWideChar");
    if (!mbtwAddr || mbtwAddr.isNull()) {
      return;
    }

    attachUnique(mbtwAddr, {
      onEnter(args) {
        this._track = false;
        if (!active || RT._disposed || !primaryAttached) {
          return;
        }
        const cp = args[0].toUInt32();
        if (cp !== 932) {
          return;
        }
        const cchDst = args[5].toInt32();
        if (cchDst <= 0 || !args[4] || args[4].isNull()) {
          return;
        }
        if (!isInMainExe(this.returnAddress)) {
          return;
        }
        this._track = true;
        this._dst = args[4];
        this._callerKey = this.returnAddress.toString();
      },
      onLeave(retval) {
        if (!this._track || !active || RT._disposed) {
          return;
        }
        const n = retval.toInt32();
        if (n <= 1) {
          return;
        }
        let s = "";
        try {
          s = (this._dst.readUtf16String(Math.min(n, MAX_UTF16_CHARS)) || "").replace(/\x00+$/, "");
        } catch (_e) {
          return;
        }
        if (!s || !s.trim()) {
          return;
        }

        const now = Date.now();
        const prev = lastMbByCaller.get(this._callerKey);
        if (
          prev &&
          now - prev.ts <= MB_PAIR_WINDOW_MS &&
          prev.text !== s &&
          isLikelyDialogueText(prev.text) &&
          isLikelySpeakerString(s)
        ) {
          if (pendingSpeakerByText.size >= 32) {
            pendingSpeakerByText.clear();
          }
          pendingSpeakerByText.set(prev.text, { speaker: s.trim(), ts: now });
          lastMbByCaller.delete(this._callerKey);
          return;
        }

        if (isLikelyDialogueText(s)) {
          if (lastMbByCaller.size >= 16) {
            lastMbByCaller.clear();
          }
          lastMbByCaller.set(this._callerKey, { text: s, ts: now });
        } else {
          lastMbByCaller.delete(this._callerKey);
        }
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Bootstrap Discovery
  // ---------------------------------------------------------------------------

  const secs = collectSections();
  if (secs.codeSecs.length === 0 || secs.rdataSecs.length === 0) {
    return;
  }

  let targets = discoverViaMsvcRtti(secs);
  if (targets.length === 0) {
    targets = discoverViaTagTableVtable(secs);
  }

  if (targets.length > 0 && hookDisplayTargets(targets)) {
    primaryAttached = true;
    attachSpeakerCorrelator();
  }
})();
