(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const STREAM_ID = "rgss:draw_text";
  const HOOK_NAME = "RGSS";
  const STREAM_LABEL = "RPG Maker · RGSS (rgss:draw_text)";
  const FLUSH_MS = 40;
  const GLYPH_FLUSH_MS = 120;
  const BURST_COALESCE_MS = 45;
  const QUEUE_GAP_MS = 46;
  const MAX_SCAN_LEN = 2048;
  const DEDUP_WINDOW_MS = 550;

  const ETO_GLYPH_INDEX = 0x0010;
  const GGO_GLYPH_INDEX = 0x0080;
  const GGO_FORMAT_MASK = 0x007f;

  const RGSS_DLL_RE = /^rgss[123][^/\\]*\.dll$/i;
  const RUBY_EXPORTS = ["RGSSEval", "rb_str_new_cstr", "rb_str_new"];

  const SHORT_ASCII_IDENT_RE = /^[a-zA-Z0-9_./:\-]{1,32}$/;
  const RGSS_ASSET_PATH_RE =
    /^(?:(?:Graphics|Audio|Data|System|Fonts|Movies)[/\\][^\r\n「」『』]+|[^\r\n「」『』"']+\.(?:rvdata2?|rxdata|rgss(?:ad|[23]a)|png|jpe?g|bmp|gif|ogg|wav|mp3|wma|midi?|ttf|otf|ini|dll|exe|rb))$/i;
  const SLASH_PATH_RE = /^[a-zA-Z0-9_.\-]+([/\\][a-zA-Z0-9_.\-]+)+$/;
  const ASCII_PUNCT_DIGITS_RE = /^[0-9\s!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]+$/;
  const SINGLE_ASCII_TOKEN_RE = /^[\x21-\x7e]+$/;
  const RUBY_CODE_RE =
    /(?:\b(?:class|module|def|alias|attr_accessor|attr_reader|attr_writer|include|extend|require|begin|rescue|ensure)\b|\$game_[a-z0-9_]*|@[a-z_][a-z0-9_]*|\bRGSS|\bWindow_[A-Z]|\bScene_[A-Z])/;
  const CJK_OR_QUOTE_RE =
    /[「」『』【】、。！？…‥\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uff01-\uff60]/;
  const MULTI_WORD_PROSE_RE = /[A-Za-z\u00c0-\u1eff]{2,}\s+[A-Za-z\u00c0-\u1eff]{2,}/;

  function findRgssModules() {
    let modules;
    try {
      modules = Process.enumerateModules();
    } catch (_e) {
      return [];
    }
    const found = [];
    for (let i = 0; i < modules.length; i++) {
      const mod = modules[i];
      if (!mod || typeof mod.name !== "string" || !mod.base || typeof mod.size !== "number") {
        continue;
      }
      let matched = RGSS_DLL_RE.test(mod.name);
      if (!matched && !RT.isSystemModule(mod)) {
        for (let j = 0; j < RUBY_EXPORTS.length; j++) {
          const expPtr = RT.findExport(mod.name, RUBY_EXPORTS[j]);
          if (expPtr && !expPtr.isNull()) {
            matched = true;
            break;
          }
        }
      }
      if (matched) {
        found.push({
          name: mod.name,
          base: mod.base,
          end: mod.base.add(mod.size),
        });
      }
    }
    return found;
  }

  const rgssModules = findRgssModules();
  if (rgssModules.length === 0) {
    return;
  }

  let active = true;
  let burstText = "";
  let burstTimer = null;
  let drainTimer = null;
  let emitBusy = false;
  const emitQueue = [];
  const threadGuards = new Map();
  const recentFingerprints = new Map();

  RT.registerCleanup(function () {
    active = false;
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
      burstTimer = null;
    }
    burstText = "";
    if (drainTimer !== null) {
      clearTimeout(drainTimer);
      drainTimer = null;
    }
    emitQueue.length = 0;
    emitBusy = false;
    threadGuards.clear();
    recentFingerprints.clear();
  });

  function isAddrInRgss(addr) {
    if (!addr || addr.isNull()) {
      return false;
    }
    for (let i = 0; i < rgssModules.length; i++) {
      const m = rgssModules[i];
      if (addr.compare(m.base) >= 0 && addr.compare(m.end) < 0) {
        return true;
      }
    }
    return false;
  }

  function isCallFromRgss(context, returnAddr) {
    if (isAddrInRgss(returnAddr)) {
      return true;
    }
    if (!context) {
      return false;
    }
    try {
      const frames = Thread.backtrace(context, Backtracer.FUZZY);
      const limit = frames.length < 10 ? frames.length : 10;
      for (let i = 0; i < limit; i++) {
        if (isAddrInRgss(frames[i])) {
          return true;
        }
      }
    } catch (_e) {
      // Fall back to direct return address result.
    }
    return false;
  }

  function isDuplicateRecent(fingerprint) {
    const now = Date.now();
    const prevTs = recentFingerprints.get(fingerprint);
    if (prevTs !== undefined && now - prevTs < DEDUP_WINDOW_MS) {
      recentFingerprints.delete(fingerprint);
      recentFingerprints.set(fingerprint, now);
      return true;
    }
    if (prevTs !== undefined) {
      recentFingerprints.delete(fingerprint);
    } else if (recentFingerprints.size >= 96) {
      const firstKey = recentFingerprints.keys().next().value;
      if (firstKey !== undefined) {
        recentFingerprints.delete(firstKey);
      }
    }
    recentFingerprints.set(fingerprint, now);
    return false;
  }

  function emitRgssNow(item) {
    const opts = {
      stream: STREAM_ID,
      hook: HOOK_NAME,
      label: STREAM_LABEL,
      encoding: item.encoding,
      flushMs: FLUSH_MS,
      autoSelect: true,
      priority: 95,
    };
    if (item.text !== null) {
      opts.text = item.text;
    } else {
      opts.rawHex = item.rawHex;
    }
    RT.emit(opts);
  }

  function scheduleDrain() {
    if (drainTimer !== null) {
      clearTimeout(drainTimer);
    }
    drainTimer = setTimeout(function () {
      drainTimer = null;
      if (!active || RT._disposed) {
        emitQueue.length = 0;
        emitBusy = false;
        return;
      }
      if (emitQueue.length === 0) {
        emitBusy = false;
        return;
      }
      const next = emitQueue.shift();
      emitRgssNow(next);
      scheduleDrain();
    }, QUEUE_GAP_MS);
  }

  function enqueueRgssPayload(item) {
    if (!active || RT._disposed) {
      return;
    }
    if (!emitBusy) {
      emitBusy = true;
      emitRgssNow(item);
      scheduleDrain();
      return;
    }
    emitQueue.push(item);
  }

  function flushGlyphBurst() {
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
      burstTimer = null;
    }
    const pending = burstText;
    burstText = "";
    if (!active || RT._disposed || pending.length === 0) {
      return;
    }
    if (!/\S/.test(pending)) {
      return;
    }
    if (isDuplicateRecent("T:" + pending)) {
      return;
    }
    RT.emit({
      stream: STREAM_ID,
      hook: HOOK_NAME,
      label: STREAM_LABEL,
      text: pending,
      encoding: "utf-16le",
      flushMs: GLYPH_FLUSH_MS,
      autoSelect: true,
      priority: 95,
    });
  }

  function pushGlyphChar(ch) {
    if (!active || RT._disposed || !ch) {
      return;
    }
    burstText += ch;
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
    }
    burstTimer = setTimeout(flushGlyphBurst, BURST_COALESCE_MS);
  }

  function decodeUtf8Strict(bytes) {
    const len = bytes.length;
    const cps = [];
    let i = 0;
    while (i < len) {
      const b0 = bytes[i];
      if (b0 < 0x80) {
        cps.push(b0);
        i += 1;
      } else if (b0 >= 0xc2 && b0 <= 0xdf) {
        if (i + 1 >= len) {
          return null;
        }
        const b1 = bytes[i + 1];
        if ((b1 & 0xc0) !== 0x80) {
          return null;
        }
        cps.push(((b0 & 0x1f) << 6) | (b1 & 0x3f));
        i += 2;
      } else if (b0 >= 0xe0 && b0 <= 0xef) {
        if (i + 2 >= len) {
          return null;
        }
        const b1 = bytes[i + 1];
        const b2 = bytes[i + 2];
        if ((b1 & 0xc0) !== 0x80 || (b2 & 0xc0) !== 0x80) {
          return null;
        }
        if ((b0 === 0xe0 && b1 < 0xa0) || (b0 === 0xed && b1 >= 0xa0)) {
          return null;
        }
        cps.push(((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f));
        i += 3;
      } else if (b0 >= 0xf0 && b0 <= 0xf4) {
        if (i + 3 >= len) {
          return null;
        }
        const b1 = bytes[i + 1];
        const b2 = bytes[i + 2];
        const b3 = bytes[i + 3];
        if ((b1 & 0xc0) !== 0x80 || (b2 & 0xc0) !== 0x80 || (b3 & 0xc0) !== 0x80) {
          return null;
        }
        if ((b0 === 0xf0 && b1 < 0x90) || (b0 === 0xf4 && b1 >= 0x90)) {
          return null;
        }
        cps.push(
          ((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f)
        );
        i += 4;
      } else {
        return null;
      }
    }

    let out = "";
    for (let offset = 0; offset < cps.length; offset += 256) {
      out += String.fromCodePoint.apply(null, cps.slice(offset, offset + 256));
    }
    return out;
  }

  function readNulTerminatedBytes(strPtr) {
    if (!strPtr || strPtr.isNull()) {
      return null;
    }
    const out = [];
    for (let i = 0; i < MAX_SCAN_LEN; i++) {
      const b = strPtr.add(i).readU8();
      if (b === 0) {
        break;
      }
      out.push(b);
    }
    return out.length > 0 ? Uint8Array.from(out) : null;
  }

  function isNoiseRubyString(text) {
    const s = text.trim();
    if (s.length === 0) {
      return true;
    }
    if (SHORT_ASCII_IDENT_RE.test(s)) {
      return true;
    }
    if (RGSS_ASSET_PATH_RE.test(s) || SLASH_PATH_RE.test(s)) {
      return true;
    }
    if (ASCII_PUNCT_DIGITS_RE.test(s)) {
      return true;
    }
    if (RUBY_CODE_RE.test(s)) {
      return true;
    }
    if (CJK_OR_QUOTE_RE.test(s)) {
      return false;
    }
    if (SINGLE_ASCII_TOKEN_RE.test(s)) {
      return true;
    }
    return !MULTI_WORD_PROSE_RE.test(s);
  }

  function processRubyBytes(bytes) {
    if (!active || RT._disposed || !bytes || bytes.length === 0) {
      return;
    }
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      if (b === 0 || b === 0x7f || (b < 0x20 && b !== 0x09 && b !== 0x0a && b !== 0x0d)) {
        return;
      }
    }

    const utf8Text = decodeUtf8Strict(bytes);
    if (utf8Text !== null) {
      if (isNoiseRubyString(utf8Text)) {
        return;
      }
      if (isDuplicateRecent("T:" + utf8Text)) {
        return;
      }
      enqueueRgssPayload({ text: utf8Text, rawHex: null, encoding: "utf-8" });
      return;
    }

    let dbcsPairs = 0;
    let halfKatakana = 0;
    let idx = 0;
    while (idx < bytes.length) {
      const b0 = bytes[idx];
      if (b0 < 0x80) {
        idx += 1;
        continue;
      }
      if ((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) {
        if (idx + 1 >= bytes.length) {
          return;
        }
        const b1 = bytes[idx + 1];
        if (b1 < 0x40 || b1 === 0x7f || b1 > 0xfc) {
          return;
        }
        dbcsPairs += 1;
        idx += 2;
        continue;
      }
      if (b0 >= 0xa1 && b0 <= 0xdf) {
        halfKatakana += 1;
        idx += 1;
        continue;
      }
      return;
    }
    if (dbcsPairs < 1 && halfKatakana < 2) {
      return;
    }
    const rawHex = RT.bytesToHex(bytes);
    if (!rawHex || isDuplicateRecent("H:" + rawHex)) {
      return;
    }
    enqueueRgssPayload({ text: null, rawHex: rawHex, encoding: "auto" });
  }

  function readWideStringBounded(strPtr, charCount) {
    if (!strPtr || strPtr.isNull() || charCount === 0 || charCount < -1) {
      return "";
    }
    if (charCount > 0) {
      const capped = charCount > MAX_SCAN_LEN ? MAX_SCAN_LEN : charCount;
      let actual = 0;
      for (let i = 0; i < capped; i++) {
        const ch = strPtr.add(i * 2).readU16();
        if (ch === 0) {
          break;
        }
        actual = i + 1;
      }
      return actual > 0 ? strPtr.readUtf16String(actual) || "" : "";
    }
    // charCount === -1 (NUL-terminated DrawTextW)
    let len = 0;
    for (let i = 0; i < MAX_SCAN_LEN; i++) {
      const ch = strPtr.add(i * 2).readU16();
      if (ch === 0) {
        break;
      }
      len = i + 1;
    }
    return len > 0 ? strPtr.readUtf16String(len) || "" : "";
  }

  function handleRgssWideDraw(strPtr, charCount) {
    let text;
    try {
      text = readWideStringBounded(strPtr, charCount);
    } catch (_e) {
      return;
    }
    if (!text || !/\S/.test(text)) {
      return;
    }
    if (text.length === 1) {
      pushGlyphChar(text);
      return;
    }
    flushGlyphBurst();
    if (isDuplicateRecent("T:" + text)) {
      return;
    }
    RT.emit({
      stream: STREAM_ID,
      hook: HOOK_NAME,
      label: STREAM_LABEL,
      text: text,
      encoding: "utf-16le",
      flushMs: FLUSH_MS,
      autoSelect: true,
      priority: 95,
    });
  }

  const hookedAddrs = new Set();

  function attachUnique(targetPtr, callbacks) {
    if (!targetPtr || targetPtr.isNull()) {
      return;
    }
    const key = targetPtr.toString();
    if (hookedAddrs.has(key)) {
      return;
    }
    try {
      Interceptor.attach(targetPtr, callbacks);
      hookedAddrs.add(key);
    } catch (_e) {
      // Skip unhookable stub exports safely.
    }
  }

  // 1. Hook Ruby VM string / eval exports on RGSS module(s)
  for (let i = 0; i < rgssModules.length; i++) {
    const modName = rgssModules[i].name;

    const cstrExports = ["RGSSEval", "rb_str_new_cstr"];
    for (let j = 0; j < cstrExports.length; j++) {
      const fnPtr = RT.findExport(modName, cstrExports[j]);
      attachUnique(fnPtr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          try {
            processRubyBytes(readNulTerminatedBytes(args[0]));
          } catch (_e) {
            // Never propagate hook errors into RGSS VM.
          }
        },
      });
    }

    const rbStrNewPtr = RT.findExport(modName, "rb_str_new");
    attachUnique(rbStrNewPtr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        try {
          const ptrArg = args[0];
          const lenVal = args[1];
          if (
            !ptrArg ||
            ptrArg.isNull() ||
            !lenVal ||
            lenVal.compare(ptr(0)) <= 0 ||
            lenVal.compare(ptr(MAX_SCAN_LEN)) > 0
          ) {
            return;
          }
          const ab = ptrArg.readByteArray(lenVal.toInt32());
          if (ab) {
            processRubyBytes(new Uint8Array(ab));
          }
        } catch (_e) {
          // Ignore transient invalid pointers.
        }
      },
    });
  }

  // 2. Hook GDI / User32 text rendering filtered specifically to RGSS*.dll callers
  if (Process.platform !== "windows") {
    return;
  }

  function enterTopLevelGdi(inv) {
    if (!active || RT._disposed) {
      inv._rgssTracked = false;
      return false;
    }
    const tid = inv.threadId;
    const now = Date.now();
    const guard = threadGuards.get(tid);
    if (guard && guard.depth > 0 && now - guard.ts < 250) {
      guard.depth += 1;
      inv._rgssTracked = true;
      return false;
    }
    threadGuards.set(tid, { depth: 1, ts: now });
    inv._rgssTracked = true;
    return true;
  }

  function leaveTopLevelGdi(inv) {
    if (!inv._rgssTracked) {
      return;
    }
    const tid = inv.threadId;
    const guard = threadGuards.get(tid);
    if (!guard) {
      return;
    }
    if (guard.depth <= 1) {
      threadGuards.delete(tid);
    } else {
      guard.depth -= 1;
    }
  }

  function attachRgssGdi(targetPtr, handler) {
    attachUnique(targetPtr, {
      onEnter(args) {
        if (!enterTopLevelGdi(this)) {
          return;
        }
        try {
          if (!isCallFromRgss(this.context, this.returnAddress)) {
            return;
          }
          handler(this, args);
        } catch (_e) {
          // Never destabilize rendering thread.
        }
      },
      onLeave(_retval) {
        leaveTopLevelGdi(this);
      },
    });
  }

  function findGdiTarget(apiName) {
    return RT.findExport("gdi32full.dll", apiName) || RT.findExport("gdi32.dll", apiName);
  }

  attachRgssGdi(findGdiTarget("TextOutW"), function (_inv, args) {
    const count = args[4].toInt32();
    if (count > 0) {
      handleRgssWideDraw(args[3], count);
    }
  });

  attachRgssGdi(findGdiTarget("ExtTextOutW"), function (_inv, args) {
    const options = args[3].toUInt32();
    if ((options & ETO_GLYPH_INDEX) !== 0) {
      return;
    }
    const count = args[6].toInt32();
    if (count > 0) {
      handleRgssWideDraw(args[5], count);
    }
  });

  attachRgssGdi(findGdiTarget("GetGlyphOutlineW"), function (_inv, args) {
    const uChar = args[1].toUInt32();
    const fuFormat = args[2].toUInt32();
    if ((fuFormat & GGO_GLYPH_INDEX) !== 0) {
      return;
    }
    if ((fuFormat & GGO_FORMAT_MASK) === 0) {
      return;
    }
    const isSpace = uChar === 0x20 || uChar === 0x00a0 || uChar === 0x3000;
    if (!isSpace) {
      const cjBuffer = args[4].toUInt32();
      const pvBuffer = args[5];
      if (cjBuffer === 0 || !pvBuffer || pvBuffer.isNull()) {
        return;
      }
    }
    if (uChar < 0x20 || uChar === 0x7f || uChar > 0x10ffff || (uChar >= 0xd800 && uChar <= 0xdfff)) {
      return;
    }
    pushGlyphChar(String.fromCodePoint(uChar));
  });

  attachRgssGdi(RT.findExport("user32.dll", "DrawTextW"), function (_inv, args) {
    const cchText = args[2].toInt32();
    if (cchText === -1 || cchText > 0) {
      handleRgssWideDraw(args[1], cchText);
    }
  });
})();
