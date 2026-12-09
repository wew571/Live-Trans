// Clean-Room Apache-2.0 Unreal Engine 4 & 5 Text Hook Adapter (Frida 17.31.0)
(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const TEST_CFG = globalThis.__MGL_UNREAL_TEST_CONFIG || null;
  const PTR_SIZE = Process.pointerSize;
  const ENTRY_STRIDE = PTR_SIZE * 2;
  const MIN_USER_PTR = ptr("0x10000");
  const MAX_FSTRING_LEN = 4096;
  const MAX_SCAN_RANGE_BYTES = 128 * 1024 * 1024;
  const FLUSH_MS = 90;

  const HOOK_NAME = "UnrealUMG";
  const STREAM_PREFIX = "unreal:umg_text|";

  // Exact ASCII literals in UHT FNativeFunctionLookup: "SetText\0" & "Conv_StringToText\0"
  const PAT_SET_TEXT_ASCII = "53 65 74 54 65 78 74 00";
  const PAT_CONV_STR_TO_TEXT_ASCII = "43 6f 6e 76 5f 53 74 72 69 6e 67 54 6f 54 65 78 74 00";

  const UMG_SIBLING_NAMES = new Set([
    "GetText",
    "SetColorAndOpacity",
    "SetOpacity",
    "SetAutoWrapText",
    "SetMinDesiredWidth",
    "SetJustification",
    "GetDecoratorByClass",
    "SetTextStyleSet",
    "ClearAllDefaultStyleOverrides",
  ]);

  const KISMET_TEXT_SIBLING_NAMES = new Set([
    "Conv_TextToString",
    "Format",
    "TextIsEmpty",
    "TextIsTransient",
    "EqualEqual_TextText",
    "NotEqual_TextText",
    "FindTextInLocalizationTable",
    "GetEmptyText",
    "AsNumber_Int",
    "TextTrimPrecedingAndTrailing",
  ]);

  const UE_MODULAR_DLL_RE =
    /(?:^|[-_.])(?:umg|core|coreuobject|engine|unrealengine|slate|slatecore|kismet)(?:[-_.]|\.(?:dll|exe)$)/i;

  const EXACT_UMG_EXPORT_SYMS = [
    "?SetText@UTextBlock@@UEAAXVFText@@@Z",
    "?SetText@UTextBlock@@QEAAXVFText@@@Z",
    "?SetText@UTextBlock@@UEAAXAEBVFText@@@Z",
    "?SetText@UTextBlock@@QEAAXAEBVFText@@@Z",
    "?SetText@UTextBlock@@UAEXVFText@@@Z",
    "?SetText@UTextBlock@@QAEXABVFText@@@Z",
    "?execSetText@UTextBlock@@SAXPEAVUObject@@AEAUFFrame@@QEAX@Z",
    "?SetText@URichTextBlock@@UEAAXAEBVFText@@@Z",
    "?SetText@URichTextBlock@@QEAAXAEBVFText@@@Z",
    "?SetText@URichTextBlock@@UEAAXVFText@@@Z",
    "?SetText@URichTextBlock@@UAEXABVFText@@@Z",
    "?execSetText@URichTextBlock@@SAXPEAVUObject@@AEAUFFrame@@QEAX@Z",
  ];

  const EXACT_CONV_EXPORT_SYMS = [
    "?FromString@FText@@SA?AV1@AEBVFString@@@Z",
    "?FromString@FText@@SA?AV1@$$QEAVFString@@@Z",
    "?FromString@FText@@SA?AV1@ABVFString@@@Z",
    "?FromString@FText@@SA?AV1@$$QAVFString@@@Z",
    "?Conv_StringToText@UKismetTextLibrary@@SA?AVFText@@VFString@@@Z",
    "?Conv_StringToText@UKismetTextLibrary@@SA?AVFText@@AEBVFString@@@Z",
    "?execConv_StringToText@UKismetTextLibrary@@SAXPEAVUObject@@AEAUFFrame@@QEAX@Z",
  ];

  const EXPORT_UMG_SET_TEXT_RE =
    /^(?:\?(?:exec)?SetText@(?:UTextBlock|URichTextBlock|STextBlock|SRichTextBlock)@@|_ZN\d+(?:UTextBlock|URichTextBlock)\d*(?:exec)?SetTextE)/;
  const EXPORT_CONV_TEXT_RE =
    /^(?:\?FromString@FText@@|\?(?:exec)?Conv_StringToText@UKismetTextLibrary@@|_ZN5FText10FromStringE|_ZN\d+UKismetTextLibrary\d*(?:exec)?Conv_StringToTextE)/;

  const INLINE_RICH_TAG_RE = /<[^<>]+>/g;

  let active = true;
  const hookedAddrs = new Set();
  const widgetCoalescers = new Map();

  RT.registerCleanup(function () {
    active = false;
    for (const entry of widgetCoalescers.values()) {
      if (entry.timer !== null) {
        clearTimeout(entry.timer);
        entry.timer = null;
      }
    }
    widgetCoalescers.clear();
    hookedAddrs.clear();
  });

  function isAsciiIdentByte(b) {
    return (
      (b >= 0x30 && b <= 0x39) ||
      (b >= 0x41 && b <= 0x5a) ||
      (b >= 0x61 && b <= 0x7a) ||
      b === 0x5f ||
      b === 0x3a
    );
  }

  function isPlausiblePtr(p) {
    if (!p || p.isNull()) {
      return false;
    }
    try {
      return p.compare(MIN_USER_PTR) >= 0;
    } catch (_e) {
      return false;
    }
  }

  function ptrToLeHexPattern(p) {
    const width = PTR_SIZE * 2;
    let rawHex = p.toString(16).replace(/^0x/i, "").toLowerCase();
    if (rawHex.length > width) {
      rawHex = rawHex.slice(rawHex.length - width);
    } else {
      while (rawHex.length < width) {
        rawHex = "0" + rawHex;
      }
    }
    const parts = new Array(PTR_SIZE);
    for (let i = 0; i < PTR_SIZE; i++) {
      const start = width - (i + 1) * 2;
      parts[i] = rawHex.slice(start, start + 2);
    }
    return parts.join(" ");
  }

  function stripRichTagsForPrefix(s) {
    if (!s || s.indexOf("<") === -1) {
      return s || "";
    }
    return s.replace(INLINE_RICH_TAG_RE, "");
  }

  function resolveCallerTag(context, returnAddr) {
    if (returnAddr && !returnAddr.isNull()) {
      let directMod = null;
      try {
        directMod = Process.findModuleByAddress(returnAddr);
      } catch (_e) {
        directMod = null;
      }
      if (directMod && !RT.isSystemModule(directMod)) {
        return RT.callerTag(context, returnAddr);
      }
      if (!directMod) {
        const rawHex = returnAddr.toString(16).replace(/^0x/i, "").toLowerCase();
        return "anon+0x" + (rawHex || "0");
      }
    }
    return RT.callerTag(context, returnAddr);
  }

  function emitWidgetEntry(key) {
    const entry = widgetCoalescers.get(key);
    if (!entry) {
      return;
    }
    widgetCoalescers.delete(key);
    entry.timer = null;
    if (!active || RT._disposed || !entry.text) {
      return;
    }
    RT.emit({
      stream: entry.stream,
      hook: HOOK_NAME,
      label: "Unreal · UMG (" + entry.callerTag + ")",
      text: entry.text,
      encoding: "utf-16-le",
      autoSelect: false,
      flushMs: 0,
    });
  }

  function scheduleWidgetText(callerTag, instancePtr, text) {
    if (!active || RT._disposed || typeof text !== "string") {
      return;
    }
    const trimmed = text.trim();
    if (trimmed.length === 0) {
      return;
    }

    const stream = STREAM_PREFIX + callerTag;
    const instId = instancePtr && !instancePtr.isNull() ? instancePtr.toString() : "static";
    const key = stream + "#" + instId;
    const plainNext = stripRichTagsForPrefix(text);

    let entry = widgetCoalescers.get(key);
    if (!entry) {
      entry = {
        stream: stream,
        callerTag: callerTag,
        text: text,
        plain: plainNext,
        timer: null,
      };
      widgetCoalescers.set(key, entry);
    } else {
      const prevText = entry.text;
      const plainPrev = entry.plain;
      if (text === prevText) {
        // Identical frame redraw; refresh timer below.
      } else if (
        (text.length > prevText.length && text.startsWith(prevText)) ||
        (plainPrev.length >= 1 &&
          plainNext.length > plainPrev.length &&
          plainNext.startsWith(plainPrev))
      ) {
        entry.text = text;
        entry.plain = plainNext;
      } else if (
        (prevText.startsWith(text) && text.length >= 2) ||
        (plainNext.length >= 2 && plainPrev.startsWith(plainNext))
      ) {
        // Ignore shorter prefix redraw.
      } else {
        // Distinct utterance on the same widget: flush previous line first.
        if (entry.timer !== null) {
          clearTimeout(entry.timer);
          entry.timer = null;
        }
        widgetCoalescers.delete(key);
        RT.emit({
          stream: entry.stream,
          hook: HOOK_NAME,
          label: "Unreal · UMG (" + entry.callerTag + ")",
          text: prevText,
          encoding: "utf-16-le",
          autoSelect: false,
          flushMs: 5,
        });
        entry = {
          stream: stream,
          callerTag: callerTag,
          text: text,
          plain: plainNext,
          timer: null,
        };
        widgetCoalescers.set(key, entry);
      }
    }

    if (entry.timer !== null) {
      clearTimeout(entry.timer);
    }
    entry.timer = setTimeout(function () {
      emitWidgetEntry(key);
    }, FLUSH_MS);
  }

  // Safe read-only FString reader: { TCHAR* Data (+0), int32 ArrayNum (+ptrSize), int32 ArrayMax (+ptrSize+4) }
  function tryReadFString(ptrCandidate) {
    if (!isPlausiblePtr(ptrCandidate)) {
      return null;
    }
    try {
      if (!ptrCandidate.and(1).isNull()) {
        return null;
      }
      const dataPtr = ptrCandidate.readPointer();
      if (!isPlausiblePtr(dataPtr) || !dataPtr.and(1).isNull()) {
        return null;
      }
      const arrayNum = ptrCandidate.add(PTR_SIZE).readS32();
      const arrayMax = ptrCandidate.add(PTR_SIZE + 4).readS32();
      if (arrayNum < 2 || arrayNum > arrayMax || arrayMax > MAX_FSTRING_LEN) {
        return null;
      }
      const strLen = arrayNum - 1;
      if (dataPtr.add(strLen * 2).readU16() !== 0) {
        return null;
      }
      const checkLen = strLen < 32 ? strLen : 32;
      for (let i = 0; i < checkLen; i++) {
        const cu = dataPtr.add(i * 2).readU16();
        if (
          cu === 0 ||
          cu === 0xfffe ||
          cu === 0xffff ||
          (cu < 0x20 && cu !== 0x09 && cu !== 0x0a && cu !== 0x0d)
        ) {
          return null;
        }
      }
      const str = dataPtr.readUtf16String(strLen);
      return typeof str === "string" && str.length > 0 ? str : null;
    } catch (_e) {
      return null;
    }
  }

  // Safe read-only FText reader: FText holds TSharedRef<ITextData> (ITextData* at +0)
  function tryReadITextData(tdPtr) {
    if (!isPlausiblePtr(tdPtr) || !tdPtr.and(PTR_SIZE - 1).isNull()) {
      return null;
    }
    const step = PTR_SIZE === 8 ? 8 : 4;
    for (let off = 0; off <= 0x48; off += step) {
      const inlineStr = tryReadFString(tdPtr.add(off));
      if (inlineStr !== null) {
        return inlineStr;
      }
    }
    for (let off = 0; off <= 0x30; off += PTR_SIZE) {
      try {
        const sharedStrPtr = tdPtr.add(off).readPointer();
        const sharedStr = tryReadFString(sharedStrPtr);
        if (sharedStr !== null) {
          return sharedStr;
        }
      } catch (_e) {
        // Ignore non-pointer fields inside ITextData.
      }
    }
    return null;
  }

  function tryReadFText(ptrCandidate) {
    if (!isPlausiblePtr(ptrCandidate)) {
      return null;
    }
    const directFStr = tryReadFString(ptrCandidate);
    if (directFStr !== null) {
      return directFStr;
    }
    const tdOffsets = PTR_SIZE === 8 ? [0x0, 0x8, 0x10] : [0x0, 0x4, 0x8];
    for (let i = 0; i < tdOffsets.length; i++) {
      try {
        const tdPtr = ptrCandidate.add(tdOffsets[i]).readPointer();
        const text = tryReadITextData(tdPtr);
        if (text !== null) {
          return text;
        }
      } catch (_e) {
        // Continue probing next candidate offset.
      }
    }
    return null;
  }

  // Blueprint VM FFrame reader: execSetText(UObject* Context, FFrame& Stack, void* Result)
  // Stack.Locals sits at +0x20 (or +0x28 with padded FOutputDevice) on x64, +0x10 / +0x14 on x86.
  function tryReadExecFrame(stackPtr) {
    if (!isPlausiblePtr(stackPtr) || !stackPtr.and(PTR_SIZE - 1).isNull()) {
      return null;
    }
    const localsOffsets = PTR_SIZE === 8 ? [0x20, 0x28, 0x18, 0x30] : [0x10, 0x14, 0x0c, 0x18];
    for (let i = 0; i < localsOffsets.length; i++) {
      try {
        const localsPtr = stackPtr.add(localsOffsets[i]).readPointer();
        if (!isPlausiblePtr(localsPtr)) {
          continue;
        }
        const direct = tryReadFText(localsPtr);
        if (direct !== null) {
          return direct;
        }
        const secondSlot = tryReadFText(localsPtr.add(PTR_SIZE));
        if (secondSlot !== null) {
          return secondSlot;
        }
      } catch (_e) {
        // Ignore invalid frame offset.
      }
    }
    return null;
  }

  function attachUnique(targetPtr, kind) {
    if (!isPlausiblePtr(targetPtr)) {
      return false;
    }
    const key = targetPtr.toString();
    if (hookedAddrs.has(key)) {
      return false;
    }
    try {
      Interceptor.attach(targetPtr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          const arg0 = args[0];
          const arg1 = args[1];
          let extracted = null;
          let widgetInstance = arg0;

          if (kind === "conv") {
            // Static FText::FromString(outFText*, const FString&) or execConv_StringToText(Context, FFrame&, Result*)
            extracted =
              tryReadFText(arg1) ||
              tryReadExecFrame(arg1) ||
              tryReadFString(arg0) ||
              tryReadFText(arg0);
            this._convNeedLeave = extracted === null;
            this._convOut0 = arg0;
            this._convOut2 = args[2];
            this._convCallerTag = resolveCallerTag(this.context, this.returnAddress);
          } else {
            // Direct C++ SetText(this, const FText&) OR UHT thunk execSetText(Context, FFrame&, Result)
            extracted = tryReadFText(arg1) || tryReadExecFrame(arg1);
          }

          if (extracted !== null) {
            const callerTag =
              this._convCallerTag || resolveCallerTag(this.context, this.returnAddress);
            scheduleWidgetText(callerTag, widgetInstance, extracted);
          }
        },
        onLeave(_retval) {
          if (!active || RT._disposed || !this._convNeedLeave) {
            return;
          }
          const extracted = tryReadFText(this._convOut2) || tryReadFText(this._convOut0);
          if (extracted !== null) {
            scheduleWidgetText(this._convCallerTag || "unknown+0x0", this._convOut0, extracted);
          }
        },
      });
      hookedAddrs.add(key);
      return true;
    } catch (_e) {
      return false;
    }
  }

  // Path A: Probe modular UE DLL exports (UMG / Core / Engine / UnrealEngine)
  function installModularExportHooks(allModules) {
    let installed = 0;
    const forcedTarget =
      TEST_CFG && typeof TEST_CFG.targetModule === "string"
        ? TEST_CFG.targetModule.toLowerCase()
        : null;

    for (let i = 0; i < allModules.length; i++) {
      const mod = allModules[i];
      if (!mod || typeof mod.name !== "string" || RT.isSystemModule(mod)) {
        continue;
      }
      const lower = mod.name.toLowerCase();
      const isCandidate =
        UE_MODULAR_DLL_RE.test(lower) || (forcedTarget !== null && lower === forcedTarget);
      if (!isCandidate) {
        continue;
      }

      for (let s = 0; s < EXACT_UMG_EXPORT_SYMS.length; s++) {
        let addr = null;
        try {
          addr = mod.findExportByName(EXACT_UMG_EXPORT_SYMS[s]);
        } catch (_e) {
          addr = null;
        }
        if (addr && attachUnique(addr, "set_text")) {
          installed++;
        }
      }

      for (let s = 0; s < EXACT_CONV_EXPORT_SYMS.length; s++) {
        let addr = null;
        try {
          addr = mod.findExportByName(EXACT_CONV_EXPORT_SYMS[s]);
        } catch (_e) {
          addr = null;
        }
        if (addr && attachUnique(addr, "conv")) {
          installed++;
        }
      }

      if (typeof mod.enumerateExports === "function") {
        let exps = null;
        try {
          exps = mod.enumerateExports();
        } catch (_e) {
          exps = null;
        }
        if (exps) {
          for (let e = 0; e < exps.length; e++) {
            const exp = exps[e];
            if (!exp || exp.type !== "function" || typeof exp.name !== "string" || !exp.address) {
              continue;
            }
            if (EXPORT_UMG_SET_TEXT_RE.test(exp.name)) {
              if (attachUnique(exp.address, "set_text")) {
                installed++;
              }
            } else if (EXPORT_CONV_TEXT_RE.test(exp.name)) {
              if (attachUnique(exp.address, "conv")) {
                installed++;
              }
            }
          }
        }
      }
    }
    return installed;
  }

  // Path B: Monolithic shipping UHT FNativeFunctionLookup table scan in .rdata / .data
  function collectUniqueRanges(mod, prots) {
    const rawList = [];
    const seen = new Set();
    for (let p = 0; p < prots.length; p++) {
      let ranges = null;
      try {
        ranges = mod.enumerateRanges(prots[p]);
      } catch (_e) {
        ranges = null;
      }
      if (!ranges) {
        continue;
      }
      for (let i = 0; i < ranges.length; i++) {
        const r = ranges[i];
        if (
          !r ||
          !r.base ||
          typeof r.size !== "number" ||
          r.size <= 0 ||
          r.size > MAX_SCAN_RANGE_BYTES
        ) {
          continue;
        }
        // Skip executable ranges when gathering non-executable data sections
        if (
          prots[p] !== "--x" &&
          typeof r.protection === "string" &&
          r.protection.indexOf("x") !== -1
        ) {
          continue;
        }
        const key = r.base.toString();
        if (!seen.has(key)) {
          seen.add(key);
          rawList.push({ base: r.base, size: r.size });
        }
      }
    }
    rawList.sort(function (a, b) {
      return a.base.compare(b.base);
    });
    const merged = [];
    for (let i = 0; i < rawList.length; i++) {
      const cur = rawList[i];
      if (merged.length > 0) {
        const prev = merged[merged.length - 1];
        if (
          prev.base.add(prev.size).equals(cur.base) &&
          prev.size + cur.size <= MAX_SCAN_RANGE_BYTES
        ) {
          prev.size += cur.size;
          continue;
        }
      }
      merged.push(cur);
    }
    return merged;
  }

  function isValidExecTarget(addr, execRanges) {
    if (!isPlausiblePtr(addr)) {
      return false;
    }
    let inExec = false;
    for (let i = 0; i < execRanges.length; i++) {
      const er = execRanges[i];
      if (addr.compare(er.base) >= 0 && addr.compare(er.base.add(er.size)) < 0) {
        inExec = true;
        break;
      }
    }
    if (!inExec) {
      return false;
    }
    try {
      const firstByte = addr.readU8();
      return firstByte !== 0x00 && firstByte !== 0xcc;
    } catch (_e) {
      return false;
    }
  }

  function isInsideRanges(addr, ranges) {
    if (!isPlausiblePtr(addr)) {
      return false;
    }
    for (let i = 0; i < ranges.length; i++) {
      const r = ranges[i];
      if (addr.compare(r.base) >= 0 && addr.compare(r.base.add(r.size)) < 0) {
        return true;
      }
    }
    return false;
  }

  function tryReadShortAsciiIdent(strPtr, maxLen) {
    if (!isPlausiblePtr(strPtr)) {
      return null;
    }
    try {
      const raw = strPtr.readByteArray(maxLen);
      if (!raw) {
        return null;
      }
      const bytes = new Uint8Array(raw);
      let len = 0;
      while (len < bytes.length && bytes[len] !== 0) {
        const b = bytes[len];
        const isIdent =
          (b >= 0x30 && b <= 0x39 && len > 0) ||
          (b >= 0x41 && b <= 0x5a) ||
          (b >= 0x61 && b <= 0x7a) ||
          b === 0x5f;
        if (!isIdent) {
          return null;
        }
        len++;
      }
      if (len < 3 || len >= bytes.length || bytes[len] !== 0) {
        return null;
      }
      let out = "";
      for (let i = 0; i < len; i++) {
        out += String.fromCharCode(bytes[i]);
      }
      return out;
    } catch (_e) {
      return null;
    }
  }

  function findExactAsciiStrings(dataRanges, hexPattern) {
    const matches = [];
    for (let i = 0; i < dataRanges.length; i++) {
      const r = dataRanges[i];
      let hits = null;
      try {
        hits = Memory.scanSync(r.base, r.size, hexPattern);
      } catch (_e) {
        continue;
      }
      for (let j = 0; j < hits.length; j++) {
        const addr = hits[j].address;
        try {
          if (addr.compare(r.base) > 0 && isAsciiIdentByte(addr.sub(1).readU8())) {
            continue;
          }
        } catch (_e) {
          continue;
        }
        matches.push(addr);
      }
    }
    return matches;
  }

  function hasVerifiedNeighbor(slotAddr, range, radiusEntries, siblingSet, dataRanges, execRanges) {
    const rBase = range.base;
    const rLimit = range.base.add(range.size - ENTRY_STRIDE);
    for (let delta = -radiusEntries; delta <= radiusEntries; delta++) {
      if (delta === 0) {
        continue;
      }
      const neighborSlot =
        delta > 0
          ? slotAddr.add(delta * ENTRY_STRIDE)
          : slotAddr.sub(-delta * ENTRY_STRIDE);
      if (neighborSlot.compare(rBase) < 0 || neighborSlot.compare(rLimit) > 0) {
        continue;
      }
      let neighborNamePtr = null;
      let neighborFuncPtr = null;
      try {
        neighborNamePtr = neighborSlot.readPointer();
        neighborFuncPtr = neighborSlot.add(PTR_SIZE).readPointer();
      } catch (_e) {
        continue;
      }
      if (
        !isInsideRanges(neighborNamePtr, dataRanges) ||
        !isValidExecTarget(neighborFuncPtr, execRanges)
      ) {
        continue;
      }
      const name = tryReadShortAsciiIdent(neighborNamePtr, 48);
      if (name !== null && siblingSet.has(name)) {
        return true;
      }
    }
    return false;
  }

  function scanLookupEntriesForStrings(
    strAddrs,
    radiusEntries,
    siblingSet,
    hookKind,
    dataRanges,
    execRanges
  ) {
    let installed = 0;
    const alignMask = PTR_SIZE - 1;

    for (let s = 0; s < strAddrs.length; s++) {
      const ptrPat = ptrToLeHexPattern(strAddrs[s]);
      for (let rIdx = 0; rIdx < dataRanges.length; rIdx++) {
        const range = dataRanges[rIdx];
        if (range.size < ENTRY_STRIDE) {
          continue;
        }
        const rLimit = range.base.add(range.size - ENTRY_STRIDE);
        let hits = null;
        try {
          hits = Memory.scanSync(range.base, range.size, ptrPat);
        } catch (_e) {
          continue;
        }
        for (let h = 0; h < hits.length; h++) {
          const slotAddr = hits[h].address;
          if (!slotAddr.and(alignMask).isNull() || slotAddr.compare(rLimit) > 0) {
            continue;
          }
          let funcPtr = null;
          try {
            funcPtr = slotAddr.add(PTR_SIZE).readPointer();
          } catch (_e) {
            continue;
          }
          if (!isValidExecTarget(funcPtr, execRanges)) {
            continue;
          }
          if (
            !hasVerifiedNeighbor(slotAddr, range, radiusEntries, siblingSet, dataRanges, execRanges)
          ) {
            continue;
          }
          if (attachUnique(funcPtr, hookKind)) {
            installed++;
          }
        }
      }
    }
    return installed;
  }

  function scanModuleLookupTable(mod) {
    if (!mod || !mod.base) {
      return 0;
    }
    const dataRanges =
      TEST_CFG && Array.isArray(TEST_CFG.dataRanges)
        ? TEST_CFG.dataRanges
        : collectUniqueRanges(mod, ["r--", "rw-"]);
    const execRanges =
      TEST_CFG && Array.isArray(TEST_CFG.execRanges)
        ? TEST_CFG.execRanges
        : collectUniqueRanges(mod, ["--x"]);

    if (dataRanges.length === 0 || execRanges.length === 0) {
      return 0;
    }

    let count = 0;
    const setTextStrs = findExactAsciiStrings(dataRanges, PAT_SET_TEXT_ASCII);
    if (setTextStrs.length > 0) {
      count += scanLookupEntriesForStrings(
        setTextStrs,
        12,
        UMG_SIBLING_NAMES,
        "set_text",
        dataRanges,
        execRanges
      );
    }

    const convStrs = findExactAsciiStrings(dataRanges, PAT_CONV_STR_TO_TEXT_ASCII);
    if (convStrs.length > 0) {
      count += scanLookupEntriesForStrings(
        convStrs,
        24,
        KISMET_TEXT_SIBLING_NAMES,
        "conv",
        dataRanges,
        execRanges
      );
    }
    return count;
  }

  function init() {
    let allModules = null;
    try {
      allModules = Process.enumerateModules();
    } catch (_e) {
      return;
    }
    if (!allModules || allModules.length === 0) {
      return;
    }

    installModularExportHooks(allModules);

    const targetModules = [];
    if (TEST_CFG && typeof TEST_CFG.targetModule === "string") {
      const overrideMod = RT.findModule(TEST_CFG.targetModule);
      if (overrideMod) {
        targetModules.push(overrideMod);
      }
    } else if (TEST_CFG && Array.isArray(TEST_CFG.targetModules)) {
      for (let i = 0; i < TEST_CFG.targetModules.length; i++) {
        const m = RT.findModule(TEST_CFG.targetModules[i]);
        if (m) {
          targetModules.push(m);
        }
      }
    } else {
      targetModules.push(allModules[0]);
      // Unreal shipping games sometimes use a small root launcher .exe loading <Project>-Win64-Shipping.dll/.exe
      for (let i = 1; i < allModules.length; i++) {
        const m = allModules[i];
        if (
          m &&
          typeof m.name === "string" &&
          !RT.isSystemModule(m) &&
          /(?:shipping|unreal|game)/i.test(m.name)
        ) {
          targetModules.push(m);
        }
      }
    }

    for (let i = 0; i < targetModules.length; i++) {
      scanModuleLookupTable(targetModules[i]);
    }
  }

  init();
})();
