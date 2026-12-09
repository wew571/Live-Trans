(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const STREAM_ID = "artemis:ast_text";
  const HOOK_NAME = "Artemis";
  const STREAM_LABEL = "Artemis · Kịch bản Lua (artemis:ast_text)";
  const FLUSH_MS = 20;
  const QUEUE_GAP_MS = 26;
  const MAX_SCAN_BYTES = 2048;
  const DEDUP_WINDOW_MS = 450;

  const LUA_MODULE_RE = /^lua[0-9a-z_.-]*\.dll$/i;
  const LUA_EXPORTS = [
    "lua_tolstring",
    "lua_pushlstring",
    "lua_pushstring",
    "luaL_loadbufferx",
    "luaL_loadbuffer",
  ];

  const SHORT_ASCII_IDENT_RE = /^[a-zA-Z0-9_./:\-]{1,32}$/;
  const ASSET_PATH_EXT_RE =
    /^[^\r\n「」『』"']+\.(ast|png|jpe?g|bmp|gif|webp|ogg|wav|mp3|opus|pfs|luac?|ttf|otf|mp4|webm|avi|ogv|dat|ini|cfg|csv|tsv|json|xml|txt|log|sav)(\.\d+)?$/i;
  const SLASH_PATH_RE = /^[a-zA-Z0-9_.\-]+([/\\][a-zA-Z0-9_.\-]+)+$/;
  const ASCII_PUNCT_DIGITS_RE = /^[0-9\s!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]+$/;
  const SINGLE_ASCII_TOKEN_RE = /^[\x21-\x7e]+$/;
  const LUA_CODE_SYNTAX_RE = /\b(function|local|return|elseif|require)\b/;
  const CJK_OR_QUOTE_RE =
    /[「」『』【】、。！？…‥\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uff01-\uff60]/;
  const MULTI_WORD_PROSE_RE = /[A-Za-z\u00c0-\u1eff]{2,}\s+[A-Za-z\u00c0-\u1eff]{2,}/;

  let active = true;
  let drainTimer = null;
  let emitBusy = false;
  const emitQueue = [];
  const recentFingerprints = new Map();

  RT.registerCleanup(function () {
    active = false;
    if (drainTimer !== null) {
      clearTimeout(drainTimer);
      drainTimer = null;
    }
    emitQueue.length = 0;
    emitBusy = false;
    recentFingerprints.clear();
  });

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
        if (b0 === 0xe0 && b1 < 0xa0) {
          return null;
        }
        if (b0 === 0xed && b1 >= 0xa0) {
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
        if (b0 === 0xf0 && b1 < 0x90) {
          return null;
        }
        if (b0 === 0xf4 && b1 >= 0x90) {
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
    const chunkSize = 256;
    for (let offset = 0; offset < cps.length; offset += chunkSize) {
      out += String.fromCodePoint.apply(null, cps.slice(offset, offset + chunkSize));
    }
    return out;
  }

  function readNulTerminatedBytes(strPtr) {
    if (!strPtr || strPtr.isNull()) {
      return null;
    }
    const out = [];
    for (let i = 0; i < MAX_SCAN_BYTES; i++) {
      const b = strPtr.add(i).readU8();
      if (b === 0) {
        break;
      }
      out.push(b);
    }
    return out.length > 0 ? Uint8Array.from(out) : null;
  }

  function readSizedBytes(strPtr, byteLen) {
    if (!strPtr || strPtr.isNull() || byteLen <= 0 || byteLen > MAX_SCAN_BYTES) {
      return null;
    }
    const ab = strPtr.readByteArray(byteLen);
    if (!ab) {
      return null;
    }
    return new Uint8Array(ab);
  }

  function readSizeTPtr(sizePtr) {
    if (!sizePtr || sizePtr.isNull()) {
      return -1;
    }
    if (Process.pointerSize === 8) {
      const u64 = sizePtr.readU64();
      if (u64.compare(uint64(MAX_SCAN_BYTES)) > 0) {
        return MAX_SCAN_BYTES + 1;
      }
      return u64.toNumber();
    }
    return sizePtr.readU32();
  }

  function hasBinaryControlBytes(bytes) {
    if (bytes.length > 0 && bytes[0] === 0x1b) {
      return true;
    }
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      if (b === 0 || b === 0x7f) {
        return true;
      }
      if (b < 0x20 && b !== 0x09 && b !== 0x0a && b !== 0x0d) {
        return true;
      }
    }
    return false;
  }

  function isNoiseUtf8(text) {
    const s = text.trim();
    if (s.length === 0) {
      return true;
    }
    if (SHORT_ASCII_IDENT_RE.test(s)) {
      return true;
    }
    if (ASSET_PATH_EXT_RE.test(s) || SLASH_PATH_RE.test(s)) {
      return true;
    }
    if (ASCII_PUNCT_DIGITS_RE.test(s)) {
      return true;
    }
    if (LUA_CODE_SYNTAX_RE.test(s) && /[=(){};]/.test(s)) {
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

  function isPlausibleLegacyDbcs(bytes) {
    let dbcsPairs = 0;
    let halfKatakana = 0;
    let i = 0;
    while (i < bytes.length) {
      const b0 = bytes[i];
      if (b0 < 0x80) {
        i += 1;
        continue;
      }
      if ((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) {
        if (i + 1 >= bytes.length) {
          return false;
        }
        const b1 = bytes[i + 1];
        if (b1 < 0x40 || b1 === 0x7f || b1 > 0xfc) {
          return false;
        }
        dbcsPairs += 1;
        i += 2;
        continue;
      }
      if (b0 >= 0xa1 && b0 <= 0xdf) {
        halfKatakana += 1;
        i += 1;
        continue;
      }
      return false;
    }
    return dbcsPairs >= 1 || halfKatakana >= 2;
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
    } else if (recentFingerprints.size >= 64) {
      const firstKey = recentFingerprints.keys().next().value;
      if (firstKey !== undefined) {
        recentFingerprints.delete(firstKey);
      }
    }
    recentFingerprints.set(fingerprint, now);
    return false;
  }

  function emitPayloadNow(item) {
    const opts = {
      stream: STREAM_ID,
      hook: HOOK_NAME,
      label: STREAM_LABEL,
      encoding: item.encoding,
      flushMs: FLUSH_MS,
      autoSelect: true,
      priority: 100,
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
      emitPayloadNow(next);
      scheduleDrain();
    }, QUEUE_GAP_MS);
  }

  function enqueuePayload(item) {
    if (!active || RT._disposed) {
      return;
    }
    if (!emitBusy) {
      emitBusy = true;
      emitPayloadNow(item);
      scheduleDrain();
      return;
    }
    emitQueue.push(item);
  }

  function processLuaBytes(bytes) {
    if (!active || RT._disposed || !bytes || bytes.length === 0) {
      return;
    }
    if (hasBinaryControlBytes(bytes)) {
      return;
    }

    const utf8Text = decodeUtf8Strict(bytes);
    if (utf8Text !== null) {
      if (isNoiseUtf8(utf8Text)) {
        return;
      }
      if (isDuplicateRecent("U:" + utf8Text)) {
        return;
      }
      enqueuePayload({ text: utf8Text, rawHex: null, encoding: "utf-8" });
      return;
    }

    if (!isPlausibleLegacyDbcs(bytes)) {
      return;
    }
    const rawHex = RT.bytesToHex(bytes);
    if (!rawHex || isDuplicateRecent("H:" + rawHex)) {
      return;
    }
    enqueuePayload({ text: null, rawHex: rawHex, encoding: "auto" });
  }

  function collectLuaModules() {
    let modules;
    try {
      modules = Process.enumerateModules();
    } catch (_e) {
      return [];
    }
    const primary = [];
    const fallback = [];
    for (let i = 0; i < modules.length; i++) {
      const mod = modules[i];
      if (!mod || typeof mod.name !== "string") {
        continue;
      }
      if (i === 0 || LUA_MODULE_RE.test(mod.name) || /\.exe$/i.test(mod.name)) {
        primary.push(mod);
      } else if (!RT.isSystemModule(mod)) {
        fallback.push(mod);
      }
    }

    const matched = [];
    const candidates = primary.concat(fallback);
    for (let i = 0; i < candidates.length; i++) {
      const mod = candidates[i];
      for (let j = 0; j < LUA_EXPORTS.length; j++) {
        const ptrExp = RT.findExport(mod.name, LUA_EXPORTS[j]);
        if (ptrExp && !ptrExp.isNull()) {
          matched.push(mod);
          break;
        }
      }
    }
    return matched;
  }

  const luaModules = collectLuaModules();
  if (luaModules.length === 0) {
    return;
  }

  const hookedAddrs = new Set();
  let hookedStringFnCount = 0;

  function attachOnce(targetPtr, callbacks) {
    if (!targetPtr || targetPtr.isNull()) {
      return false;
    }
    const key = targetPtr.toString();
    if (hookedAddrs.has(key)) {
      return false;
    }
    try {
      Interceptor.attach(targetPtr, callbacks);
      hookedAddrs.add(key);
      return true;
    } catch (_e) {
      return false;
    }
  }

  for (let i = 0; i < luaModules.length; i++) {
    const modName = luaModules[i].name;

    const tolstringPtr = RT.findExport(modName, "lua_tolstring");
    if (
      attachOnce(tolstringPtr, {
        onEnter(args) {
          this.lenPtr = args[2];
        },
        onLeave(retval) {
          if (!active || RT._disposed || !retval || retval.isNull()) {
            return;
          }
          try {
            const knownLen = readSizeTPtr(this.lenPtr);
            if (knownLen === 0 || knownLen > MAX_SCAN_BYTES) {
              return;
            }
            const bytes =
              knownLen > 0 ? readSizedBytes(retval, knownLen) : readNulTerminatedBytes(retval);
            processLuaBytes(bytes);
          } catch (_e) {
            // Never propagate memory read exceptions onto target thread.
          }
        },
      })
    ) {
      hookedStringFnCount += 1;
    }

    const pushlstringPtr = RT.findExport(modName, "lua_pushlstring");
    if (
      attachOnce(pushlstringPtr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          try {
            const strPtr = args[1];
            const lenPtrVal = args[2];
            if (
              !strPtr ||
              strPtr.isNull() ||
              !lenPtrVal ||
              lenPtrVal.compare(ptr(0)) <= 0 ||
              lenPtrVal.compare(ptr(MAX_SCAN_BYTES)) > 0
            ) {
              return;
            }
            const bytes = readSizedBytes(strPtr, lenPtrVal.toInt32());
            processLuaBytes(bytes);
          } catch (_e) {
            // Ignore unreadable transient buffers.
          }
        },
      })
    ) {
      hookedStringFnCount += 1;
    }

    const pushstringPtr = RT.findExport(modName, "lua_pushstring");
    if (
      attachOnce(pushstringPtr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          try {
            const bytes = readNulTerminatedBytes(args[1]);
            processLuaBytes(bytes);
          } catch (_e) {
            // Ignore unreadable transient buffers.
          }
        },
      })
    ) {
      hookedStringFnCount += 1;
    }
  }

  // Fallback when only luaL_loadbufferx / luaL_loadbuffer are exported without string push/read exports
  if (hookedStringFnCount === 0) {
    for (let i = 0; i < luaModules.length; i++) {
      const modName = luaModules[i].name;
      const loadExportNames = ["luaL_loadbufferx", "luaL_loadbuffer"];
      for (let j = 0; j < loadExportNames.length; j++) {
        const loadPtr = RT.findExport(modName, loadExportNames[j]);
        attachOnce(loadPtr, {
          onEnter(args) {
            if (!active || RT._disposed) {
              return;
            }
            try {
              const buffPtr = args[1];
              const szVal = args[2];
              if (
                !buffPtr ||
                buffPtr.isNull() ||
                !szVal ||
                szVal.compare(ptr(0)) <= 0 ||
                szVal.compare(ptr(MAX_SCAN_BYTES)) > 0
              ) {
                return;
              }
              const bytes = readSizedBytes(buffPtr, szVal.toInt32());
              processLuaBytes(bytes);
            } catch (_e) {
              // Ignore unreadable buffer load errors.
            }
          },
        });
      }
    }
  }
})();
