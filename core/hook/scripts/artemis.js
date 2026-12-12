(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const TEST_CFG = globalThis.__MGL_ARTEMIS_TEST_CONFIG || null;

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

  // Lua 5.1 luaH_get() type dispatch on MSVC x64. The wildcard bytes are branch
  // distances, which vary with compiler optimization. This is a VM capability
  // signature, not a per-game RVA: the scan result is validated through .pdata.
  const LUA51_TABLE_GET_PATTERN =
    "8b 7a 08 48 8b da 4c 8b c1 8b d7 85 ff 74 ?? 83 ea 03 74 ?? 83 fa 01 75";
  const LUA51_TABLE_GET_PATTERN_BYTES = 24;
  const LUA_TSTRING = 4;
  const LUA51_TSTRING_LEN_OFFSET = 0x10;
  const LUA51_TSTRING_PAYLOAD_OFFSET = 0x18;
  const LUA51_STRING_CACHE_MS = 300;
  const LUA51_STRING_CACHE_LIMIT = 1024;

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
  const lua51StringCache = new Map();

  RT.registerCleanup(function () {
    active = false;
    if (drainTimer !== null) {
      clearTimeout(drainTimer);
      drainTimer = null;
    }
    emitQueue.length = 0;
    emitBusy = false;
    recentFingerprints.clear();
    lua51StringCache.clear();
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

  function isConfiguredTargetModule(modName) {
    if (!TEST_CFG || !Array.isArray(TEST_CFG.targetModuleNames)) {
      return false;
    }
    const lower = String(modName || "").toLowerCase();
    for (let i = 0; i < TEST_CFG.targetModuleNames.length; i++) {
      const want = TEST_CFG.targetModuleNames[i];
      if (typeof want === "string" && want.toLowerCase() === lower) {
        return true;
      }
    }
    return false;
  }

  function collectLuaModules() {
    let modules;
    try {
      modules = Process.enumerateModules();
    } catch (_e) {
      return [];
    }
    const restrictToTargets = Boolean(TEST_CFG && Array.isArray(TEST_CFG.targetModuleNames));
    const primary = [];
    const fallback = [];
    for (let i = 0; i < modules.length; i++) {
      const mod = modules[i];
      if (!mod || typeof mod.name !== "string") {
        continue;
      }
      if (restrictToTargets) {
        if (isConfiguredTargetModule(mod.name)) {
          primary.push(mod);
        }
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

  function collectStaticCandidateModules() {
    const out = [];
    const seenBases = new Set();

    function pushMod(mod) {
      if (!mod || !mod.base || mod.base.isNull()) {
        return;
      }
      const key = mod.base.toString();
      if (seenBases.has(key)) {
        return;
      }
      seenBases.add(key);
      out.push(mod);
    }

    if (TEST_CFG && Array.isArray(TEST_CFG.targetModuleNames)) {
      for (let i = 0; i < TEST_CFG.targetModuleNames.length; i++) {
        const targetName = TEST_CFG.targetModuleNames[i];
        if (typeof targetName !== "string" || !targetName) {
          continue;
        }
        const direct = RT.findModule(targetName);
        if (direct) {
          pushMod(direct);
          continue;
        }
        // Fallback for LoadLibraryExW(..., DONT_RESOLVE_DLL_REFERENCES) mapped PE images
        try {
          const lowerSuffix = "\\" + targetName.toLowerCase();
          const lowerExact = targetName.toLowerCase();
          const ranges = Process.enumerateRanges("r--");
          for (let r = 0; r < ranges.length; r++) {
            const rg = ranges[r];
            const fp = rg && rg.file && typeof rg.file.path === "string" ? rg.file.path : "";
            if (!fp) {
              continue;
            }
            const normFp = fp.replace(/\//g, "\\").toLowerCase();
            if (normFp === lowerExact || normFp.endsWith(lowerSuffix)) {
              const meta =
                typeof RT.parsePeMetadata === "function" ? RT.parsePeMetadata(rg.base, 0) : null;
              if (meta && meta.imageSize > 0) {
                pushMod({ name: targetName, base: rg.base, size: meta.imageSize, path: fp });
                break;
              }
            }
          }
        } catch (_e) {
          // Ignore range fallback errors.
        }
      }
      return out;
    }

    try {
      const modules = Process.enumerateModules();
      for (let i = 0; i < modules.length; i++) {
        const mod = modules[i];
        if (!mod || typeof mod.name !== "string") {
          continue;
        }
        if (i === 0 || /\.exe$/i.test(mod.name) || LUA_MODULE_RE.test(mod.name)) {
          pushMod(mod);
        }
      }
    } catch (_e) {
      // Ignore module enumeration failures.
    }
    return out;
  }

  function isRvaInCodeSection(meta, rva) {
    if (!meta || rva <= 0) {
      return false;
    }
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const isExec = (sec.characteristics & 0x20000020) !== 0 || sec.name.toLowerCase() === ".text";
      if (isExec && rva >= sec.rva && rva < sec.rva + sec.span) {
        return true;
      }
    }
    return false;
  }

  function findValidCallsInRvaWindow(mod, meta, startRva, maxBytes) {
    const calls = [];
    if (!mod || !meta || startRva <= 0 || maxBytes < 5) {
      return calls;
    }
    let ab = null;
    try {
      ab = mod.base.add(startRva).readByteArray(maxBytes);
    } catch (_e) {
      return calls;
    }
    if (!ab) {
      return calls;
    }
    const bytes = new Uint8Array(ab);
    const requirePdata = Boolean(
      meta.isX64 && meta.pdataSize >= 12 && typeof RT.isX64PdataFunctionStart === "function"
    );
    for (let i = 0; i <= bytes.length - 5; i++) {
      if (bytes[i] !== 0xe8) {
        continue;
      }
      const rel =
        bytes[i + 1] | (bytes[i + 2] << 8) | (bytes[i + 3] << 16) | (bytes[i + 4] << 24);
      const callRva = startRva + i;
      const targetRva = callRva + 5 + rel;
      if (!isRvaInCodeSection(meta, targetRva)) {
        continue;
      }
      if (requirePdata && !RT.isX64PdataFunctionStart(mod.base, meta.imageSize, targetRva, meta)) {
        continue;
      }
      calls.push({ offset: i, callRva: callRva, targetRva: targetRva, windowBytes: bytes });
    }
    return calls;
  }

  function pointerDeltaToRva(address, base) {
    try {
      const hex = address
        .sub(base)
        .toString(16)
        .replace(/^0x/i, "");
      const value = parseInt(hex, 16);
      return Number.isFinite(value) ? value : -1;
    } catch (_e) {
      return -1;
    }
  }

  function getX64PdataFunctionEndRva(mod, meta, beginRva) {
    if (!mod || !meta || !meta.isX64 || meta.pdataRva <= 0 || beginRva <= 0) {
      return 0;
    }
    try {
      const pdataBase = mod.base.add(meta.pdataRva);
      const count = Math.floor(meta.pdataSize / 12);
      for (let i = 0; i < count; i++) {
        const entry = pdataBase.add(i * 12);
        const beg = entry.readU32();
        if (beg === beginRva) {
          return entry.add(4).readU32();
        }
      }
    } catch (_e) {
      // Ignore malformed/unreadable pdata.
    }
    return 0;
  }

  function findLua51TableGetRva(mod, meta) {
    if (
      !mod ||
      !meta ||
      !meta.isX64 ||
      meta.pdataRva <= 0 ||
      typeof Memory === "undefined" ||
      typeof Memory.scanSync !== "function"
    ) {
      return 0;
    }

    const candidates = new Set();
    for (let s = 0; s < meta.sections.length; s++) {
      const sec = meta.sections[s];
      const isExec =
        (sec.characteristics & 0x20000020) !== 0 || sec.name.toLowerCase() === ".text";
      if (!isExec || sec.span < LUA51_TABLE_GET_PATTERN_BYTES) {
        continue;
      }
      let hits = [];
      try {
        hits = Memory.scanSync(
          mod.base.add(sec.rva),
          sec.span,
          LUA51_TABLE_GET_PATTERN
        );
      } catch (_e) {
        continue;
      }
      for (let h = 0; h < hits.length; h++) {
        const hitRva = pointerDeltaToRva(hits[h].address, mod.base);
        if (hitRva <= 0) {
          continue;
        }
        const beginRva = RT.resolveX64PdataBeginRva(mod.base, meta.imageSize, hitRva);
        if (beginRva <= 0 || hitRva - beginRva > 0x30 || candidates.has(beginRva)) {
          continue;
        }
        const endRva = getX64PdataFunctionEndRva(mod, meta, beginRva);
        const fnLen = endRva > beginRva ? endRva - beginRva : 0;
        // luaH_get is a small dispatcher. Reject accidental matches inside very
        // large VM/interpreter functions; the real Lua 5.1 body is ~0x110 bytes.
        if (fnLen < 0x30 || fnLen > 0x220) {
          continue;
        }
        candidates.add(beginRva);
      }
    }

    if (candidates.size === 0) {
      return 0;
    }
    const sorted = Array.from(candidates).sort(function (a, b) {
      return a - b;
    });
    return sorted[0];
  }

  function resolveStaticLuaRvas(mod) {
    if (
      !mod ||
      typeof RT.parsePeMetadata !== "function" ||
      typeof RT.findStaticStringXrefs !== "function"
    ) {
      return null;
    }
    const meta = RT.parsePeMetadata(mod.base, mod.size);
    if (!meta) {
      return null;
    }
    const anchors = ["string slice too long", "Lua 5.1", "Lua 5.2", "Lua 5.3", "Lua 5.4"];
    const xrefs = RT.findStaticStringXrefs(mod, anchors);
    let luaVersion = 0;
    if ((xrefs["Lua 5.1"] || []).length > 0) {
      luaVersion = 51;
    } else if ((xrefs["Lua 5.2"] || []).length > 0) {
      luaVersion = 52;
    } else if ((xrefs["Lua 5.3"] || []).length > 0) {
      luaVersion = 53;
    } else if ((xrefs["Lua 5.4"] || []).length > 0) {
      luaVersion = 54;
    }

    let tolstringRva = 0;
    const sliceHits = xrefs["string slice too long"] || [];
    for (let i = 0; i < sliceHits.length && tolstringRva === 0; i++) {
      const fnStart = sliceHits[i].funcBeginRva;
      if (!fnStart || fnStart <= 0) {
        continue;
      }
      const calls = findValidCallsInRvaWindow(mod, meta, fnStart, 72);
      if (calls.length === 0) {
        continue;
      }
      const candA = calls[0].targetRva;
      tolstringRva = candA;

      // Unwrap non-inlined luaL_checklstring -> lua_tolstring when candA immediately tests RAX for NULL
      const innerCalls = findValidCallsInRvaWindow(mod, meta, candA, 32);
      if (innerCalls.length > 0) {
        const ic = innerCalls[0];
        const postStart = ic.offset + 5;
        const postEnd = Math.min(ic.windowBytes.length - 2, postStart + 12);
        let hasNullTest = false;
        let hasLuaStringTagCmp = false;
        for (let k = postStart; k <= postEnd; k++) {
          if (
            ic.windowBytes[k] === 0x48 &&
            ic.windowBytes[k + 1] === 0x85 &&
            ic.windowBytes[k + 2] === 0xc0
          ) {
            hasNullTest = true;
          }
          if (ic.windowBytes[k] === 0x08 && ic.windowBytes[k + 1] === 0x04) {
            hasLuaStringTagCmp = true;
          }
        }
        if (hasNullTest && !hasLuaStringTagCmp) {
          tolstringRva = ic.targetRva;
        }
      }
    }

    let pushlstringRva = 0;
    let newlstrOrPushRva = 0;
    const luaVerAnchors = ["Lua 5.1", "Lua 5.2", "Lua 5.3", "Lua 5.4"];
    for (let v = 0; v < luaVerAnchors.length && newlstrOrPushRva === 0; v++) {
      const verHits = xrefs[luaVerAnchors[v]] || [];
      for (let h = 0; h < verHits.length && newlstrOrPushRva === 0; h++) {
        const hitRva = verHits[h].instrRva;
        const calls = findValidCallsInRvaWindow(mod, meta, hitRva, 44);
        if (calls.length === 0) {
          continue;
        }
        let chosen = calls[0].targetRva;
        for (let c = 0; c < calls.length; c++) {
          const callEntry = calls[c];
          const lookbackStart = Math.max(0, callEntry.offset - 20);
          for (let bIdx = lookbackStart; bIdx < callEntry.offset; bIdx++) {
            if (
              (callEntry.windowBytes[bIdx] === 0xb8 &&
                bIdx + 4 <= callEntry.offset &&
                callEntry.windowBytes[bIdx + 1] === 0x07 &&
                callEntry.windowBytes[bIdx + 2] === 0x00) ||
              (callEntry.windowBytes[bIdx] === 0x6a && callEntry.windowBytes[bIdx + 1] === 0x07)
            ) {
              chosen = callEntry.targetRva;
              break;
            }
          }
        }
        newlstrOrPushRva = chosen;
      }
    }

    if (newlstrOrPushRva > 0) {
      pushlstringRva = newlstrOrPushRva;
      // When base_open inlined lua_pushlstring into luaS_newlstr, locate the real lua_pushlstring
      // wrapper in lapi.c right after lua_tolstring in .pdata.
      if (meta.isX64 && meta.pdataRva > 0 && tolstringRva > 0) {
        try {
          const pdataBase = mod.base.add(meta.pdataRva);
          const count = Math.floor(meta.pdataSize / 12);
          for (let i = 0; i < count; i++) {
            const entry = pdataBase.add(i * 12);
            const beg = entry.readU32();
            if (beg <= tolstringRva) {
              continue;
            }
            if (beg > tolstringRva + 0x400) {
              break;
            }
            const end = entry.add(4).readU32();
            const fnLen = end - beg;
            if (fnLen < 32 || fnLen > 180) {
              continue;
            }
            const fnCalls = findValidCallsInRvaWindow(mod, meta, beg, fnLen);
            let callsNewlstr = false;
            for (let c = 0; c < fnCalls.length; c++) {
              if (fnCalls[c].targetRva === newlstrOrPushRva) {
                callsNewlstr = true;
                break;
              }
            }
            if (callsNewlstr) {
              pushlstringRva = beg;
              break;
            }
          }
        } catch (_e) {
          // Keep newlstrOrPushRva fallback.
        }
      }
    }

    if (tolstringRva <= 0 && pushlstringRva <= 0) {
      return null;
    }
    const tableGetRva = luaVersion === 51 ? findLua51TableGetRva(mod, meta) : 0;
    return {
      moduleName: mod.name,
      luaVersion: luaVersion,
      tolstringRva: tolstringRva,
      pushlstringRva: pushlstringRva,
      tableGetRva: tableGetRva,
    };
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

  function attachTolstringHook(tolstringPtr) {
    return attachOnce(tolstringPtr, {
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
    });
  }

  function attachPushlstringHook(pushlstringPtr) {
    return attachOnce(pushlstringPtr, {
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
    });
  }

  function readLua51TStringBytes(objPtr) {
    if (!objPtr || objPtr.isNull()) {
      return null;
    }
    const lenU64 = objPtr.add(LUA51_TSTRING_LEN_OFFSET).readU64();
    if (lenU64.compare(uint64(0)) <= 0 || lenU64.compare(uint64(MAX_SCAN_BYTES)) > 0) {
      return null;
    }
    return readSizedBytes(
      objPtr.add(LUA51_TSTRING_PAYLOAD_OFFSET),
      lenU64.toNumber()
    );
  }

  function readCachedLua51TStringBytes(objPtr) {
    const cacheKey = objPtr.toString();
    const now = Date.now();
    const cached = lua51StringCache.get(cacheKey);
    if (cached && now - cached.ts <= LUA51_STRING_CACHE_MS) {
      return cached.bytes;
    }
    const bytes = readLua51TStringBytes(objPtr);
    if (bytes !== null) {
      if (!cached && lua51StringCache.size >= LUA51_STRING_CACHE_LIMIT) {
        const firstKey = lua51StringCache.keys().next().value;
        if (firstKey !== undefined) {
          lua51StringCache.delete(firstKey);
        }
      }
      lua51StringCache.delete(cacheKey);
      lua51StringCache.set(cacheKey, { ts: now, bytes: bytes });
    }
    return bytes;
  }

  function readLua51TValueStringBytes(tvaluePtr) {
    if (!tvaluePtr || tvaluePtr.isNull()) {
      return null;
    }
    if (tvaluePtr.add(8).readU32() !== LUA_TSTRING) {
      return null;
    }
    const objPtr = tvaluePtr.readPointer();
    if (!objPtr || objPtr.isNull()) {
      return null;
    }
    return readCachedLua51TStringBytes(objPtr);
  }

  // Statically linked Lua does not need to stringify a value through the public
  // API when a visual-novel script displays it. The common semantic handoff is
  // instead luaH_get(): the VM fetches an already-interned TString object out of
  // a Lua table and passes that object pointer onward. Reading the returned
  // TValue here observes dialogue at display time even when lua_tolstring and
  // lua_pushlstring are silent.
  function attachLua51TableGetHook(tableGetPtr) {
    return attachOnce(tableGetPtr, {
      onLeave(retval) {
        if (!active || RT._disposed || !retval || retval.isNull()) {
          return;
        }
        try {
          const bytes = readLua51TValueStringBytes(retval);
          processLuaBytes(bytes);
        } catch (_e) {
          // Never propagate memory read exceptions onto target thread.
        }
      },
    });
  }

  const luaModules = collectLuaModules();
  for (let i = 0; i < luaModules.length; i++) {
    const modName = luaModules[i].name;

    if (attachTolstringHook(RT.findExport(modName, "lua_tolstring"))) {
      hookedStringFnCount += 1;
    }

    if (attachPushlstringHook(RT.findExport(modName, "lua_pushlstring"))) {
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

  // Fallback A: when only luaL_loadbufferx / luaL_loadbuffer are exported without string push/read exports
  if (hookedStringFnCount === 0 && luaModules.length > 0) {
    for (let i = 0; i < luaModules.length; i++) {
      const modName = luaModules[i].name;
      const loadExportNames = ["luaL_loadbufferx", "luaL_loadbuffer"];
      for (let j = 0; j < loadExportNames.length; j++) {
        const loadPtr = RT.findExport(modName, loadExportNames[j]);
        if (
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
          })
        ) {
          hookedStringFnCount += 1;
        }
      }
    }
  }

  // Fallback B: statically-linked Lua 5.1-5.4 inside Game.exe (export_size === 0, e.g. Stella of The End)
  if (hookedStringFnCount === 0) {
    const staticCandidates = collectStaticCandidateModules();
    for (let i = 0; i < staticCandidates.length; i++) {
      const mod = staticCandidates[i];
      const resolved = resolveStaticLuaRvas(mod);
      if (!resolved) {
        continue;
      }
      globalThis.__MGL_ARTEMIS_STATIC_RESOLVED = resolved;
      if (TEST_CFG && TEST_CFG.skipAttach) {
        break;
      }
      if (resolved.tolstringRva > 0 && attachTolstringHook(mod.base.add(resolved.tolstringRva))) {
        hookedStringFnCount += 1;
      }
      if (
        resolved.pushlstringRva > 0 &&
        attachPushlstringHook(mod.base.add(resolved.pushlstringRva))
      ) {
        hookedStringFnCount += 1;
      }
      if (
        resolved.tableGetRva > 0 &&
        attachLua51TableGetHook(mod.base.add(resolved.tableGetRva))
      ) {
        hookedStringFnCount += 1;
      }
      if (hookedStringFnCount > 0) {
        break;
      }
    }
  }
})();
