// Clean-Room Apache-2.0 Godot 3 & Godot 4 Text Hook Adapter (Frida 17.31.0)
(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const TEST_CFG = globalThis.__MGL_GODOT_TEST_CONFIG || null;
  const PTR_SIZE = Process.pointerSize;
  const MIN_USER_PTR = ptr("0x10000");
  const MAX_CHARS = 4096;
  const MAX_UTF8_BYTES = 8192;
  const MAX_SCAN_RANGE_BYTES = 128 * 1024 * 1024;
  const BIND_FN_SCAN_RADIUS = 8192;
  const FLUSH_MS = 90;

  const HOOK_NAME = "GodotUI";
  const STREAM_LABEL_PREFIX = "godot:label|";
  const STREAM_RICH_PREFIX = "godot:rich_text|";
  const STREAM_GDEXT_PREFIX = "godot:gdext|";

  // Exact NUL-terminated ASCII method literals in ClassDB::bind_method
  const METHOD_PATTERNS = [
    { name: "set_text", hex: "73 65 74 5f 74 65 78 74 00" },
    { name: "append_text", hex: "61 70 70 65 6e 64 5f 74 65 78 74 00" },
    { name: "add_text", hex: "61 64 64 5f 74 65 78 74 00" },
    { name: "parse_bbcode", hex: "70 61 72 73 65 5f 62 62 63 6f 64 65 00" },
  ];

  // Confirmable Label / RichTextLabel property anchors inside _bind_methods
  const ANCHOR_PATTERNS = [
    { name: "autowrap_mode", kind: "label", hex: "61 75 74 6f 77 72 61 70 5f 6d 6f 64 65 00" },
    { name: "autowrap", kind: "label", hex: "61 75 74 6f 77 72 61 70 00" },
    {
      name: "visible_characters",
      kind: "label",
      hex: "76 69 73 69 62 6c 65 5f 63 68 61 72 61 63 74 65 72 73 00",
    },
    { name: "bbcode_enabled", kind: "rich_text", hex: "62 62 63 6f 64 65 5f 65 6e 61 62 6c 65 64 00" },
  ];

  // Path A: GDExtension C string construction exports
  const GDEXT_STRING_EXPORTS = [
    { sym: "gdextension_interface_string_new_with_utf32_chars", enc: "utf-32-le", hasLen: false },
    {
      sym: "gdextension_interface_string_new_with_utf32_chars_and_len",
      enc: "utf-32-le",
      hasLen: true,
    },
    { sym: "gdextension_interface_string_new_with_utf32_chars_len", enc: "utf-32-le", hasLen: true },
    { sym: "gdextension_interface_string_new_with_utf16_chars", enc: "utf-16-le", hasLen: false },
    {
      sym: "gdextension_interface_string_new_with_utf16_chars_and_len",
      enc: "utf-16-le",
      hasLen: true,
    },
    { sym: "gdextension_interface_string_new_with_utf16_chars_len", enc: "utf-16-le", hasLen: true },
    { sym: "gdextension_interface_string_new_with_utf8_chars", enc: "utf-8", hasLen: false },
    { sym: "gdextension_interface_string_new_with_utf8_chars_and_len", enc: "utf-8", hasLen: true },
    { sym: "gdextension_interface_string_new_with_utf8_chars_len", enc: "utf-8", hasLen: true },
  ];

  const INLINE_BBCODE_RE = /\[[^\[\]]+\]/g;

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
      b === 0x5f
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

  function isValidTextCodepoint(cp) {
    if (cp === 0x09 || cp === 0x0a || cp === 0x0d) {
      return true;
    }
    if (cp < 0x20 || cp === 0x7f || cp > 0x10ffff) {
      return false;
    }
    if (cp >= 0xd800 && cp <= 0xdfff) {
      return false;
    }
    if (cp === 0xfffe || cp === 0xffff) {
      return false;
    }
    return true;
  }

  function stripBbcodeForPrefix(s) {
    if (!s || s.indexOf("[") === -1) {
      return s || "";
    }
    return s.replace(INLINE_BBCODE_RE, "");
  }

  function concatArrayBuffers(bufA, bufB) {
    const viewA = new Uint8Array(bufA);
    const viewB = new Uint8Array(bufB);
    const merged = new Uint8Array(viewA.length + viewB.length);
    merged.set(viewA, 0);
    merged.set(viewB, viewA.length);
    return merged.buffer;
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

  function buildEmitOpts(entry, flushOverride) {
    const opts = {
      stream: entry.stream,
      hook: HOOK_NAME,
      label: entry.label,
      encoding: entry.encoding,
      autoSelect: false,
      flushMs: flushOverride,
    };
    if (entry.rawBytes) {
      opts.rawBytes = entry.rawBytes;
    } else {
      opts.text = entry.text;
    }
    return opts;
  }

  function flushWidgetEntry(key) {
    const entry = widgetCoalescers.get(key);
    if (!entry) {
      return;
    }
    widgetCoalescers.delete(key);
    entry.timer = null;
    if (!active || RT._disposed) {
      return;
    }
    RT.emit(buildEmitOpts(entry, 0));
  }

  function scheduleGodotPayload(streamPrefix, uiKindLabel, callerTag, instancePtr, methodName, decoded) {
    if (!active || RT._disposed || !decoded || !decoded.previewText) {
      return;
    }
    if (decoded.previewText.trim().length === 0) {
      return;
    }

    const stream = streamPrefix + callerTag;
    const label = "Godot · " + uiKindLabel + " (" + callerTag + ")";
    const instId = instancePtr && !instancePtr.isNull() ? instancePtr.toString() : "static";
    const key = stream + "#" + instId;
    const nextPreview = decoded.previewText;
    const plainNext = stripBbcodeForPrefix(nextPreview);
    const isAppendCall = methodName === "append_text" || methodName === "add_text";

    let entry = widgetCoalescers.get(key);
    if (!entry) {
      entry = {
        stream: stream,
        label: label,
        encoding: decoded.encoding,
        rawBytes: decoded.rawBytes || null,
        text: decoded.text || null,
        preview: nextPreview,
        plain: plainNext,
        timer: null,
      };
      widgetCoalescers.set(key, entry);
    } else {
      const prevPreview = entry.preview;
      const plainPrev = entry.plain;
      if (nextPreview === prevPreview) {
        // Identical frame redraw; refresh timer.
      } else if (
        (nextPreview.length > prevPreview.length && nextPreview.startsWith(prevPreview)) ||
        (plainPrev.length >= 1 &&
          plainNext.length > plainPrev.length &&
          plainNext.startsWith(plainPrev))
      ) {
        entry.encoding = decoded.encoding;
        entry.rawBytes = decoded.rawBytes || null;
        entry.text = decoded.text || null;
        entry.preview = nextPreview;
        entry.plain = plainNext;
      } else if (
        !isAppendCall &&
        ((prevPreview.startsWith(nextPreview) && nextPreview.length >= 2) ||
          (plainNext.length >= 2 && plainPrev.startsWith(plainNext)))
      ) {
        // Ignore shorter prefix redraw on set_text / parse_bbcode.
      } else if (isAppendCall && entry.encoding === decoded.encoding) {
        // Incremental append_text / add_text chunks on the same RichTextLabel within 90 ms
        if (entry.rawBytes && decoded.rawBytes) {
          entry.rawBytes = concatArrayBuffers(entry.rawBytes, decoded.rawBytes);
        } else if (typeof entry.text === "string" && typeof decoded.text === "string") {
          entry.text = entry.text + decoded.text;
        }
        entry.preview = prevPreview + nextPreview;
        entry.plain = stripBbcodeForPrefix(entry.preview);
      } else {
        // Replacement with a brand-new line on the same widget: flush previous utterance first.
        if (entry.timer !== null) {
          clearTimeout(entry.timer);
          entry.timer = null;
        }
        widgetCoalescers.delete(key);
        RT.emit(buildEmitOpts(entry, 5));
        entry = {
          stream: stream,
          label: label,
          encoding: decoded.encoding,
          rawBytes: decoded.rawBytes || null,
          text: decoded.text || null,
          preview: nextPreview,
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
      flushWidgetEntry(key);
    }, FLUSH_MS);
  }

  // Dual Godot 4 CowData<char32_t> (UTF-32LE, 4B/char) & Godot 3 CowData<wchar_t> (UTF-16LE, 2B/char) reader
  function tryReadUtf32Chars(dataPtr, explicitLen, g4HeaderUnits, g3HeaderUnits) {
    if (!isPlausiblePtr(dataPtr)) {
      return null;
    }
    try {
      const maxScan =
        typeof explicitLen === "number" && explicitLen > 0
          ? explicitLen < MAX_CHARS
            ? explicitLen
            : MAX_CHARS
          : MAX_CHARS;
      const cp0 = dataPtr.readU32();
      if (!isValidTextCodepoint(cp0)) {
        return null;
      }

      const codepoints = [cp0];
      let terminated = false;
      for (let idx = 1; idx <= maxScan; idx++) {
        if (typeof explicitLen === "number" && explicitLen > 0 && idx === maxScan) {
          terminated = true;
          break;
        }
        const cp = dataPtr.add(idx * 4).readU32();
        if (cp === 0) {
          terminated = true;
          break;
        }
        if (idx === maxScan || !isValidTextCodepoint(cp)) {
          return null;
        }
        codepoints.push(cp);
      }
      if (!terminated) {
        return null;
      }

      const charCount = codepoints.length;
      if (
        charCount === 1 &&
        explicitLen === null &&
        cp0 <= 0xffff &&
        g4HeaderUnits === 0 &&
        g3HeaderUnits === 2
      ) {
        // 1-char BMP string with explicit Godot 3 [uint32 refc][uint32 size=2] header
        return null;
      }

      const rawBytes = dataPtr.readByteArray(charCount * 4);
      if (!rawBytes) {
        return null;
      }
      let preview = "";
      for (let i = 0; i < charCount; i++) {
        preview += String.fromCodePoint(codepoints[i]);
      }
      return {
        encoding: "utf-32-le",
        rawBytes: rawBytes,
        text: null,
        previewText: preview,
      };
    } catch (_e) {
      return null;
    }
  }

  function tryReadUtf16Chars(dataPtr, explicitLen) {
    if (!isPlausiblePtr(dataPtr)) {
      return null;
    }
    try {
      const maxScan =
        typeof explicitLen === "number" && explicitLen > 0
          ? explicitLen < MAX_CHARS
            ? explicitLen
            : MAX_CHARS
          : MAX_CHARS;

      let len = 0;
      let terminated = false;
      while (len <= maxScan) {
        if (typeof explicitLen === "number" && explicitLen > 0 && len === maxScan) {
          terminated = len > 0;
          break;
        }
        const cu = dataPtr.add(len * 2).readU16();
        if (cu === 0) {
          terminated = len > 0;
          break;
        }
        if (len === maxScan) {
          return null;
        }
        if (cu >= 0xd800 && cu <= 0xdbff) {
          if (len + 1 >= maxScan) {
            return null;
          }
          const low = dataPtr.add((len + 1) * 2).readU16();
          if (low < 0xdc00 || low > 0xdfff) {
            return null;
          }
          len += 2;
          continue;
        }
        if (
          (cu >= 0xdc00 && cu <= 0xdfff) ||
          cu === 0xfffe ||
          cu === 0xffff ||
          (cu < 0x20 && cu !== 0x09 && cu !== 0x0a && cu !== 0x0d)
        ) {
          return null;
        }
        len++;
      }

      if (!terminated || len <= 0) {
        return null;
      }
      const str = dataPtr.readUtf16String(len);
      if (typeof str !== "string" || str.length === 0) {
        return null;
      }
      return {
        encoding: "utf-16-le",
        rawBytes: null,
        text: str,
        previewText: str,
      };
    } catch (_e) {
      return null;
    }
  }

  function tryReadUtf8Chars(dataPtr, explicitLen) {
    if (!isPlausiblePtr(dataPtr)) {
      return null;
    }
    try {
      let str = null;
      if (typeof explicitLen === "number" && explicitLen > 0) {
        const clamped = explicitLen < MAX_UTF8_BYTES ? explicitLen : MAX_UTF8_BYTES;
        str = dataPtr.readUtf8String(clamped);
      } else {
        str = dataPtr.readUtf8String(MAX_UTF8_BYTES);
      }
      if (typeof str !== "string" || str.length === 0) {
        return null;
      }
      return {
        encoding: "utf-8",
        rawBytes: null,
        text: str,
        previewText: str,
      };
    } catch (_e) {
      return null;
    }
  }

  function tryReadCowDataAtPtr(dataPtr) {
    if (!isPlausiblePtr(dataPtr) || !dataPtr.and(1).isNull()) {
      return null;
    }

    let g4HeaderUnits = 0;
    let g3HeaderUnits = 0;
    try {
      const m4 = dataPtr.sub(4).readU32();
      const m8 = dataPtr.sub(8).readU32();
      if (PTR_SIZE === 8 && m4 === 0 && m8 >= 1 && m8 <= MAX_CHARS + 1) {
        // Godot 4 x64 uint64_t size header right before _ptr
        g4HeaderUnits = m8;
      } else if (m8 >= 1 && m8 <= 0x100000 && m4 >= 1 && m4 <= MAX_CHARS + 1) {
        // Godot 3 [uint32_t refc][uint32_t size] header right before _ptr
        g3HeaderUnits = m4;
      }
    } catch (_e) {
      // Raw test buffer near page start without preceding CowData header is still valid.
    }

    const utf32 = tryReadUtf32Chars(dataPtr, null, g4HeaderUnits, g3HeaderUnits);
    if (utf32 !== null) {
      return utf32;
    }
    return tryReadUtf16Chars(dataPtr, null);
  }

  function tryReadGodotStringRef(strRef) {
    if (!isPlausiblePtr(strRef)) {
      return null;
    }
    let dataPtr = null;
    try {
      dataPtr = strRef.readPointer();
    } catch (_e) {
      return null;
    }
    const direct = tryReadCowDataAtPtr(dataPtr);
    if (direct !== null) {
      return direct;
    }

    // Fallback for MethodBind::ptrcall(Object*, const void** p_args, void* r_ret) where p_args[0] is const String*
    if (isPlausiblePtr(dataPtr) && dataPtr.and(PTR_SIZE - 1).isNull()) {
      try {
        const nestedDataPtr = dataPtr.readPointer();
        return tryReadCowDataAtPtr(nestedDataPtr);
      } catch (_e) {
        return null;
      }
    }
    return null;
  }

  function attachClassDbMethod(targetPtr, streamKind, methodName) {
    if (!isPlausiblePtr(targetPtr)) {
      return false;
    }
    const key = targetPtr.toString();
    if (hookedAddrs.has(key)) {
      return false;
    }
    const streamPrefix = streamKind === "rich_text" ? STREAM_RICH_PREFIX : STREAM_LABEL_PREFIX;
    const uiKindLabel = streamKind === "rich_text" ? "RichTextLabel" : "Label";

    try {
      Interceptor.attach(targetPtr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          let instancePtr = args[0];
          let decoded = tryReadGodotStringRef(args[1]);
          if (decoded === null && Process.arch === "ia32") {
            // ia32 __thiscall passes `this` in ecx and `const String&` at [esp+4] (args[0])
            instancePtr = this.context.ecx;
            decoded = tryReadGodotStringRef(args[0]);
          }
          if (decoded === null) {
            return;
          }
          const callerTag = resolveCallerTag(this.context, this.returnAddress);
          scheduleGodotPayload(
            streamPrefix,
            uiKindLabel,
            callerTag,
            instancePtr,
            methodName,
            decoded
          );
        },
      });
      hookedAddrs.add(key);
      return true;
    } catch (_e) {
      return false;
    }
  }

  function attachGdExtStringExport(targetPtr, spec) {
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
          const destPtr = args[0];
          const contentsPtr = args[1];
          let explicitLen = null;
          if (spec.hasLen) {
            try {
              const rawLen = args[2].toInt32();
              if (rawLen === 0) {
                return;
              }
              if (rawLen > 0) {
                explicitLen = rawLen;
              }
            } catch (_e) {
              explicitLen = null;
            }
          }

          let decoded = null;
          if (spec.enc === "utf-32-le") {
            decoded = tryReadUtf32Chars(contentsPtr, explicitLen, 0, 0);
          } else if (spec.enc === "utf-16-le") {
            decoded = tryReadUtf16Chars(contentsPtr, explicitLen);
          } else {
            decoded = tryReadUtf8Chars(contentsPtr, explicitLen);
          }
          if (decoded === null) {
            return;
          }
          const callerTag = resolveCallerTag(this.context, this.returnAddress);
          scheduleGodotPayload(
            STREAM_GDEXT_PREFIX,
            "GDExtension",
            callerTag,
            destPtr,
            spec.sym,
            decoded
          );
        },
      });
      hookedAddrs.add(key);
      return true;
    } catch (_e) {
      return false;
    }
  }

  // Path A: GDExtension / exported C symbols
  function installGdExtensionExportHooks(modulesToProbe) {
    let count = 0;
    for (let m = 0; m < modulesToProbe.length; m++) {
      const mod = modulesToProbe[m];
      if (!mod || RT.isSystemModule(mod)) {
        continue;
      }
      for (let i = 0; i < GDEXT_STRING_EXPORTS.length; i++) {
        const spec = GDEXT_STRING_EXPORTS[i];
        let addr = null;
        try {
          addr = mod.findExportByName(spec.sym);
        } catch (_e) {
          addr = null;
        }
        if (addr && attachGdExtStringExport(addr, spec)) {
          count++;
        }
      }
    }
    return count;
  }

  // Path B: ClassDB::bind_method .rdata -> .text xref discovery
  function collectRanges(mod, prot) {
    const rawList = [];
    let ranges = null;
    try {
      ranges = mod.enumerateRanges(prot);
    } catch (_e) {
      return rawList;
    }
    if (!ranges) {
      return rawList;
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
      rawList.push({ base: r.base, size: r.size });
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

  function findExactAsciiStrings(roRanges, hexPattern) {
    const out = [];
    for (let i = 0; i < roRanges.length; i++) {
      const r = roRanges[i];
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
        out.push(addr);
      }
    }
    return out;
  }

  function readS32Le(bytes, off) {
    return (
      bytes[off] |
      (bytes[off + 1] << 8) |
      (bytes[off + 2] << 16) |
      (bytes[off + 3] << 24)
    );
  }

  function readU32Le(bytes, off) {
    return (
      (bytes[off] |
        (bytes[off + 1] << 8) |
        (bytes[off + 2] << 16) |
        (bytes[off + 3] << 24)) >>>
      0
    );
  }

  function toLe32Pattern(u32) {
    const v = u32 >>> 0;
    const parts = new Array(4);
    for (let i = 0; i < 4; i++) {
      const b = (v >>> (i * 8)) & 0xff;
      parts[i] = (b < 16 ? "0" : "") + b.toString(16);
    }
    return parts.join(" ");
  }

  function isFunctionBoundaryAt(bytes, idx) {
    const len = bytes.length;
    if (idx + 1 < len && bytes[idx] === 0xc3 && bytes[idx + 1] === 0xcc) {
      return true;
    }
    if (
      idx + 3 < len &&
      bytes[idx] === 0xcc &&
      bytes[idx + 1] === 0xcc &&
      bytes[idx + 2] === 0xcc &&
      bytes[idx + 3] === 0xcc
    ) {
      return true;
    }
    if (
      idx + 4 < len &&
      bytes[idx] === 0xc3 &&
      bytes[idx + 1] === 0x55 &&
      bytes[idx + 2] === 0x48 &&
      bytes[idx + 3] === 0x89 &&
      bytes[idx + 4] === 0xe5
    ) {
      return true;
    }
    if (
      idx + 3 < len &&
      bytes[idx] === 0xc3 &&
      bytes[idx + 1] === 0x55 &&
      bytes[idx + 2] === 0x8b &&
      bytes[idx + 3] === 0xec
    ) {
      return true;
    }
    return false;
  }

  function resolveEnclosingFunctionBounds(modBase, rangeStartRva, rangeEndRva, instrRva) {
    const winStartRva =
      instrRva - BIND_FN_SCAN_RADIUS > rangeStartRva
        ? instrRva - BIND_FN_SCAN_RADIUS
        : rangeStartRva;
    const winEndRva =
      instrRva + BIND_FN_SCAN_RADIUS < rangeEndRva
        ? instrRva + BIND_FN_SCAN_RADIUS
        : rangeEndRva;
    const winLen = winEndRva - winStartRva;
    if (winLen < 16) {
      return [winStartRva, winEndRva];
    }

    let raw = null;
    try {
      raw = modBase.add(winStartRva).readByteArray(winLen);
    } catch (_e) {
      return [winStartRva, winEndRva];
    }
    if (!raw) {
      return [winStartRva, winEndRva];
    }
    const bytes = new Uint8Array(raw);
    const center = instrRva - winStartRva;

    let fnStartOff = 0;
    for (let k = center - 1; k >= 0; k--) {
      if (isFunctionBoundaryAt(bytes, k)) {
        let nextCode = bytes[k] === 0xc3 ? k + 1 : k + 1;
        while (nextCode < center && bytes[nextCode] === 0xcc) {
          nextCode++;
        }
        fnStartOff = nextCode;
        break;
      }
    }

    let fnEndOff = bytes.length;
    for (let k = center + 7; k < bytes.length; k++) {
      if (isFunctionBoundaryAt(bytes, k)) {
        fnEndOff = bytes[k] === 0xc3 ? k + 1 : k;
        break;
      }
    }

    return [winStartRva + fnStartOff, winStartRva + fnEndOff];
  }

  function scanClassDbXrefsX64(mod, roRanges, execRanges) {
    const modBase = mod.base;
    const methodRvaMap = new Map();
    for (let i = 0; i < METHOD_PATTERNS.length; i++) {
      const spec = METHOD_PATTERNS[i];
      const addrs = findExactAsciiStrings(roRanges, spec.hex);
      for (let j = 0; j < addrs.length; j++) {
        methodRvaMap.set(addrs[j].sub(modBase).toInt32(), spec.name);
      }
    }
    if (methodRvaMap.size === 0) {
      return 0;
    }

    const anchorRvaMap = new Map();
    for (let i = 0; i < ANCHOR_PATTERNS.length; i++) {
      const spec = ANCHOR_PATTERNS[i];
      const addrs = findExactAsciiStrings(roRanges, spec.hex);
      for (let j = 0; j < addrs.length; j++) {
        anchorRvaMap.set(addrs[j].sub(modBase).toInt32(), spec.kind);
      }
    }
    if (anchorRvaMap.size === 0) {
      return 0;
    }

    const execBounds = [];
    for (let i = 0; i < execRanges.length; i++) {
      const er = execRanges[i];
      const startRva = er.base.sub(modBase).toInt32();
      execBounds.push([startRva, startRva + er.size, er]);
    }

    function isExecRva(rva) {
      for (let i = 0; i < execBounds.length; i++) {
        if (rva >= execBounds[i][0] && rva < execBounds[i][1]) {
          return true;
        }
      }
      return false;
    }

    const methodLeaHits = [];
    const anchorLeaHits = [];
    const codeLeaXrefCounts = new Map();
    const CHUNK_STEP = 65536;

    for (let e = 0; e < execBounds.length; e++) {
      const rangeStartRva = execBounds[e][0];
      const rangeEndRva = execBounds[e][1];
      const er = execBounds[e][2];
      if (er.size < 7) {
        continue;
      }

      for (let rel = 0; rel + 7 <= er.size; rel += CHUNK_STEP) {
        const readLen = rel + CHUNK_STEP + 6 <= er.size ? CHUNK_STEP + 6 : er.size - rel;
        const limit = readLen - 6;
        let raw = null;
        try {
          raw = er.base.add(rel).readByteArray(readLen);
        } catch (_e) {
          continue;
        }
        if (!raw) {
          continue;
        }
        const bytes = new Uint8Array(raw);
        for (let i = 0; i < limit; i++) {
          if (bytes[i + 1] !== 0x8d) {
            continue;
          }
          const rex = bytes[i];
          if ((rex !== 0x48 && rex !== 0x4c) || (bytes[i + 2] & 0xc7) !== 0x05) {
            continue;
          }
          const disp = readS32Le(bytes, i + 3);
          const instrRva = rangeStartRva + rel + i;
          const targetRva = instrRva + 7 + disp;

          const methodName = methodRvaMap.get(targetRva);
          if (methodName !== undefined) {
            methodLeaHits.push({
              instrRva: instrRva,
              methodName: methodName,
              rangeStartRva: rangeStartRva,
              rangeEndRva: rangeEndRva,
            });
            continue;
          }

          const anchorKind = anchorRvaMap.get(targetRva);
          if (anchorKind !== undefined) {
            anchorLeaHits.push({ instrRva: instrRva, kind: anchorKind });
            continue;
          }

          if (isExecRva(targetRva)) {
            codeLeaXrefCounts.set(targetRva, (codeLeaXrefCounts.get(targetRva) || 0) + 1);
          }
        }
      }
    }

    if (methodLeaHits.length === 0 || anchorLeaHits.length === 0) {
      return 0;
    }

    let installed = 0;
    for (let h = 0; h < methodLeaHits.length; h++) {
      const hit = methodLeaHits[h];
      const bounds = resolveEnclosingFunctionBounds(
        modBase,
        hit.rangeStartRva,
        hit.rangeEndRva,
        hit.instrRva
      );
      const fnStartRva = bounds[0];
      const fnEndRva = bounds[1];

      let hasLabelAnchor = false;
      let hasRichAnchor = false;
      for (let a = 0; a < anchorLeaHits.length; a++) {
        const anc = anchorLeaHits[a];
        if (anc.instrRva >= fnStartRva && anc.instrRva < fnEndRva) {
          if (anc.kind === "rich_text") {
            hasRichAnchor = true;
          } else {
            hasLabelAnchor = true;
          }
        }
      }
      if (!hasLabelAnchor && !hasRichAnchor) {
        continue;
      }

      const streamKind =
        hit.methodName !== "set_text" || hasRichAnchor ? "rich_text" : "label";

      // Inspect [-48..+96] local call window inside [fnStartRva, fnEndRva] for target method LEA
      const localStartRva =
        hit.instrRva - 48 > fnStartRva ? hit.instrRva - 48 : fnStartRva;
      const localEndRva =
        hit.instrRva + 96 + 7 < fnEndRva ? hit.instrRva + 96 + 7 : fnEndRva;
      const localLen = localEndRva - localStartRva;
      if (localLen < 7) {
        continue;
      }

      let localRaw = null;
      try {
        localRaw = modBase.add(localStartRva).readByteArray(localLen);
      } catch (_e) {
        continue;
      }
      if (!localRaw) {
        continue;
      }
      const lBytes = new Uint8Array(localRaw);
      const hitLocalOff = hit.instrRva - localStartRva;

      let bestRva = null;
      let bestScore = 0x7fffffff;

      for (let off = 0; off + 7 <= lBytes.length; off++) {
        if (off === hitLocalOff || lBytes[off + 1] !== 0x8d) {
          continue;
        }
        const rex = lBytes[off];
        if ((rex !== 0x48 && rex !== 0x4c) || (lBytes[off + 2] & 0xc7) !== 0x05) {
          continue;
        }
        const disp = readS32Le(lBytes, off + 3);
        const candInstrRva = localStartRva + off;
        const candTargetRva = candInstrRva + 7 + disp;

        if (!isExecRva(candTargetRva)) {
          continue;
        }
        if (candTargetRva >= fnStartRva && candTargetRva < fnEndRva) {
          continue;
        }
        const xrefCount = codeLeaXrefCounts.get(candTargetRva) || 0;
        if (xrefCount > 4) {
          continue;
        }
        const candPtr = modBase.add(candTargetRva);
        try {
          const b0 = candPtr.readU8();
          if (b0 === 0x00 || b0 === 0xcc) {
            continue;
          }
        } catch (_e) {
          continue;
        }

        // Count intervening CALL rel32 (0xE8) instructions to prefer same-statement LEA loads
        const spanLo = off < hitLocalOff ? off + 7 : hitLocalOff + 7;
        const spanHi = off < hitLocalOff ? hitLocalOff : off;
        let callPenalty = 0;
        for (let c = spanLo; c < spanHi; c++) {
          if (lBytes[c] === 0xe8) {
            callPenalty += 40;
          }
        }
        const dist = Math.abs(candInstrRva - hit.instrRva) + callPenalty;
        if (dist < bestScore) {
          bestScore = dist;
          bestRva = candTargetRva;
        }
      }

      if (bestRva !== null) {
        if (attachClassDbMethod(modBase.add(bestRva), streamKind, hit.methodName)) {
          installed++;
        }
      }
    }

    return installed;
  }

  function scanClassDbXrefsIa32(mod, roRanges, execRanges) {
    const modBase = mod.base;
    const anchorU32Map = new Map();
    for (let i = 0; i < ANCHOR_PATTERNS.length; i++) {
      const spec = ANCHOR_PATTERNS[i];
      const addrs = findExactAsciiStrings(roRanges, spec.hex);
      for (let j = 0; j < addrs.length; j++) {
        anchorU32Map.set(addrs[j].toUInt32(), spec.kind);
      }
    }
    if (anchorU32Map.size === 0) {
      return 0;
    }

    const execBounds = [];
    for (let i = 0; i < execRanges.length; i++) {
      const er = execRanges[i];
      const startU32 = er.base.toUInt32();
      const startRva = er.base.sub(modBase).toInt32();
      execBounds.push([startU32, (startU32 + er.size) >>> 0, startRva, startRva + er.size, er]);
    }
    const isExecU32 = function (val) {
      for (let i = 0; i < execBounds.length; i++) {
        if (val >= execBounds[i][0] && val < execBounds[i][1]) {
          return true;
        }
      }
      return false;
    };

    let installed = 0;
    for (let m = 0; m < METHOD_PATTERNS.length; m++) {
      const spec = METHOD_PATTERNS[m];
      const strAddrs = findExactAsciiStrings(roRanges, spec.hex);
      for (let s = 0; s < strAddrs.length; s++) {
        const pat = toLe32Pattern(strAddrs[s].toUInt32());
        for (let e = 0; e < execBounds.length; e++) {
          const rStartRva = execBounds[e][2];
          const rEndRva = execBounds[e][3];
          const er = execBounds[e][4];
          let xrefs = null;
          try {
            xrefs = Memory.scanSync(er.base, er.size, pat);
          } catch (_e) {
            continue;
          }
          for (let x = 0; x < xrefs.length; x++) {
            const hitRva = xrefs[x].address.sub(modBase).toInt32();
            const bounds = resolveEnclosingFunctionBounds(modBase, rStartRva, rEndRva, hitRva);
            const fnLen = bounds[1] - bounds[0];
            if (fnLen < 12) {
              continue;
            }
            let fnBuf = null;
            try {
              fnBuf = modBase.add(bounds[0]).readByteArray(fnLen);
            } catch (_e) {
              continue;
            }
            if (!fnBuf) {
              continue;
            }
            const fnBytes = new Uint8Array(fnBuf);
            let hasLabel = false;
            let hasRich = false;
            for (let p = 0; p + 4 <= fnBytes.length; p++) {
              const kind = anchorU32Map.get(readU32Le(fnBytes, p));
              if (kind === "rich_text") {
                hasRich = true;
              } else if (kind === "label") {
                hasLabel = true;
              }
            }
            if (!hasLabel && !hasRich) {
              continue;
            }
            const streamKind = spec.name !== "set_text" || hasRich ? "rich_text" : "label";

            const relHit = hitRva - bounds[0];
            const wLo = relHit > 48 ? relHit - 48 : 0;
            const wHi = relHit + 96 < fnBytes.length - 4 ? relHit + 96 : fnBytes.length - 4;
            let bestPtr = null;
            let bestDist = 0x7fffffff;
            for (let pos = wLo; pos <= wHi; pos++) {
              if (pos === relHit || pos < 1) {
                continue;
              }
              const candU32 = readU32Le(fnBytes, pos);
              if (!isExecU32(candU32)) {
                continue;
              }
              const op = fnBytes[pos - 1];
              const isPushOrMov =
                op === 0x68 ||
                (op >= 0xb8 && op <= 0xbf) ||
                (pos >= 2 && fnBytes[pos - 2] === 0xc7);
              if (!isPushOrMov) {
                continue;
              }
              const cp = ptr(candU32);
              try {
                const b0 = cp.readU8();
                if (b0 === 0x00 || b0 === 0xcc) {
                  continue;
                }
              } catch (_e) {
                continue;
              }
              const d = Math.abs(pos - relHit);
              if (d < bestDist) {
                bestDist = d;
                bestPtr = cp;
              }
            }
            if (bestPtr && attachClassDbMethod(bestPtr, streamKind, spec.name)) {
              installed++;
            }
          }
        }
      }
    }
    return installed;
  }

  function scanModuleClassDb(mod) {
    if (!mod || !mod.base) {
      return 0;
    }
    const roRanges =
      TEST_CFG && Array.isArray(TEST_CFG.roRanges)
        ? TEST_CFG.roRanges
        : collectRanges(mod, "r--");
    const execRanges =
      TEST_CFG && Array.isArray(TEST_CFG.execRanges)
        ? TEST_CFG.execRanges
        : collectRanges(mod, "--x");

    if (roRanges.length === 0 || execRanges.length === 0) {
      return 0;
    }
    if (Process.arch === "x64") {
      return scanClassDbXrefsX64(mod, roRanges, execRanges);
    }
    if (Process.arch === "ia32") {
      return scanClassDbXrefsIa32(mod, roRanges, execRanges);
    }
    return 0;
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
    }

    const exportProbeModules =
      TEST_CFG && targetModules.length > 0 ? targetModules : allModules;
    installGdExtensionExportHooks(exportProbeModules);

    for (let i = 0; i < targetModules.length; i++) {
      scanModuleClassDb(targetModules[i]);
    }
  }

  init();
})();
