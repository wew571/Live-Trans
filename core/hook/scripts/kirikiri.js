(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const FT_STREAM_ID = "krkr:tjs_text";
  const HOOK_NAME = "Kirikiri";
  const TJS_LABEL = "Kirikiri · Lời thoại (krkr:tjs_text)";
  const FT_LABEL = "Kirikiri · FreeType (krkr:tjs_text)";
  const TJS_FLUSH_MS = 25;
  const TJS_COALESCE_MS = 90;
  const TJS_HESITATION_COALESCE_MS = 480;
  const TJS_SPEAKER_WAIT_MS = 85;
  const TJS_DEDUP_WINDOW_MS = 1200;
  const FT_FLUSH_MS = 120;
  const GDI_FLUSH_MS = 135;
  const FT_COALESCE_MS = 30;
  const GDI_BURST_COALESCE_MS = 55;
  const MAX_WIDE_SCAN = 2048;
  const DEDUP_WINDOW_MS = 550;
  const GLYPH_FRAME_GAP_MS = 8;
  const MAX_SINGLE_CHAR_STREAK = 6;
  const GGO_FORMAT_MASK = 0x007f;

  const ETO_GLYPH_INDEX = 0x0010;
  const GGO_GLYPH_INDEX = 0x0080;

  // Exact UTF-16LE literals in Kirikiri2 / KirikiriZ tTJSNC_Layer: L"drawText\0" & L"Layer\0"
  const PAT_DRAWTEXT_UTF16 = "64 00 72 00 61 00 77 00 54 00 65 00 78 00 74 00 00 00";
  const PAT_LAYER_UTF16 = "4c 00 61 00 79 00 65 00 72 00 00 00";
  const DIALOGUE_QUOTE_START_RE = /^[\s\u3000]*[「『（(“"']/;
  const TJS_HAS_WORD_CHAR_RE =
    /[0-9A-Za-z\u00c0-\u024f\u1e00-\u1eff\u3005\u3041-\u309f\u30a1-\u30fa\u30fd-\u30ff\u3400-\u9fff\uff10-\uff19\uff21-\uff3a\uff41-\uff5a]/;
  const TJS_PAUSE_TAIL_RE = /[.…‥・⋯ー〜~、，,\s\u3000]$/;
  const SPEAKER_REJECT_QUOTE_RE = /[「」『』“”"']/;
  const SPEAKER_UI_TOKEN_RE =
    /^(?:SAVE|LOAD|AUTO|SKIP|LOG|BACK|CONFIG|SYSTEM|TITLE|Q\.SAVE|Q\.LOAD|START|EXIT|YES|NO|\d+)$/i;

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

  let active = true;
  let tjsHasFired = false;
  let ftHasFired = false;
  let ftBurstBuf = "";
  let ftBurstTimer = null;
  let pendingSpeaker = null;
  const tjsLayers = new Map();
  const recentTjsLines = new Map();
  const gdiBursts = new Map();
  const threadGuards = new Map();
  const recentGdiWide = new Map();

  function clearAllGdiAndFtPending() {
    if (ftBurstTimer !== null) {
      clearTimeout(ftBurstTimer);
      ftBurstTimer = null;
    }
    ftBurstBuf = "";
    for (const b of gdiBursts.values()) {
      if (b.timer !== null) {
        clearTimeout(b.timer);
        b.timer = null;
      }
    }
    gdiBursts.clear();
  }

  RT.registerCleanup(function () {
    active = false;
    if (pendingSpeaker !== null && pendingSpeaker.timer !== null) {
      clearTimeout(pendingSpeaker.timer);
    }
    pendingSpeaker = null;
    for (const st of tjsLayers.values()) {
      if (st.timer !== null) {
        clearTimeout(st.timer);
        st.timer = null;
      }
    }
    tjsLayers.clear();
    recentTjsLines.clear();
    clearAllGdiAndFtPending();
    threadGuards.clear();
    recentGdiWide.clear();
  });

  function flushFtBurst() {
    if (ftBurstTimer !== null) {
      clearTimeout(ftBurstTimer);
      ftBurstTimer = null;
    }
    const chunk = ftBurstBuf;
    ftBurstBuf = "";
    if (!active || RT._disposed || tjsHasFired || chunk.length === 0 || !/\S/.test(chunk)) {
      return;
    }
    RT.emit({
      stream: FT_STREAM_ID,
      hook: HOOK_NAME,
      label: FT_LABEL,
      text: chunk,
      encoding: "utf-8",
      flushMs: FT_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    });
  }

  function pushFtCodePoint(charCode) {
    if (
      !active ||
      RT._disposed ||
      tjsHasFired ||
      charCode < 0x20 ||
      charCode === 0x7f ||
      charCode > 0x10ffff ||
      (charCode >= 0xd800 && charCode <= 0xdfff)
    ) {
      return;
    }
    let ch;
    try {
      ch = String.fromCodePoint(charCode);
    } catch (_e) {
      return;
    }
    if (!ch) {
      return;
    }
    ftHasFired = true;
    ftBurstBuf += ch;
    if (ftBurstTimer !== null) {
      clearTimeout(ftBurstTimer);
    }
    ftBurstTimer = setTimeout(flushFtBurst, FT_COALESCE_MS);
  }

  const hookedAddrs = new Set();

  function attachUnique(targetPtr, callbacks) {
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

  // 0. Hook Kirikiri2 / KirikiriZ TJS2 Layer.drawText(x, y, text, color, ...) upstream of TVPFontCache
  //    using 100% read-only static .rdata/.text discovery + read-only tTJSVariant memory inspection.
  function isIdentWchar(code) {
    return (
      (code >= 0x30 && code <= 0x39) ||
      (code >= 0x41 && code <= 0x5a) ||
      (code >= 0x61 && code <= 0x7a) ||
      code === 0x5f
    );
  }

  function findExactUtf16Addrs(ranges, hexPattern) {
    const out = [];
    for (let i = 0; i < ranges.length; i++) {
      const r = ranges[i];
      if (!r || !r.base || typeof r.size !== "number" || r.size <= 0 || r.size > 32 * 1024 * 1024) {
        continue;
      }
      let hits;
      try {
        hits = Memory.scanSync(r.base, r.size, hexPattern);
      } catch (_e) {
        continue;
      }
      for (let j = 0; j < hits.length; j++) {
        const addr = hits[j].address;
        try {
          if (addr.compare(r.base.add(2)) >= 0 && isIdentWchar(addr.sub(2).readU16())) {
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

  function readU32Le(bytes, off) {
    return (
      (bytes[off] |
        (bytes[off + 1] << 8) |
        (bytes[off + 2] << 16) |
        (bytes[off + 3] << 24)) >>>
      0
    );
  }

  function readS32Le(bytes, off) {
    return (
      bytes[off] |
      (bytes[off + 1] << 8) |
      (bytes[off + 2] << 16) |
      (bytes[off + 3] << 24)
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

  function findTjsDrawTextCallbacks() {
    const callbacks = [];
    const seen = new Set();
    const arch = Process.arch;
    if (arch !== "ia32" && arch !== "x64") {
      return callbacks;
    }

    for (let m = 0; m < modules.length; m++) {
      const mod = modules[m];
      if (!mod || !mod.base || typeof mod.name !== "string") {
        continue;
      }
      if (m > 0) {
        if (RT.isSystemModule(mod)) {
          continue;
        }
        if (/^(?:python3\d*\.dll|_ctypes\.pyd|libffi[^.]*\.dll)$/i.test(mod.name)) {
          continue;
        }
      }

      let roRanges;
      try {
        roRanges = mod.enumerateRanges("r--");
      } catch (_e) {
        continue;
      }
      if (!roRanges || roRanges.length === 0) {
        continue;
      }

      const drawTextAddrs = findExactUtf16Addrs(roRanges, PAT_DRAWTEXT_UTF16);
      if (drawTextAddrs.length === 0) {
        continue;
      }
      const layerAddrs = findExactUtf16Addrs(roRanges, PAT_LAYER_UTF16);
      if (layerAddrs.length === 0) {
        continue;
      }

      let execRanges;
      try {
        execRanges = mod.enumerateRanges("--x");
      } catch (_e) {
        continue;
      }
      if (!execRanges || execRanges.length === 0) {
        continue;
      }

      if (arch === "ia32") {
        const layerU32Set = new Set();
        for (let i = 0; i < layerAddrs.length; i++) {
          layerU32Set.add(layerAddrs[i].toUInt32());
        }
        const execBounds = [];
        for (let i = 0; i < execRanges.length; i++) {
          const er = execRanges[i];
          if (er && er.base && typeof er.size === "number" && er.size > 0) {
            const start = er.base.toUInt32();
            execBounds.push([start, (start + er.size) >>> 0, er.base, er.size]);
          }
        }
        const isExecU32 = function (val) {
          for (let i = 0; i < execBounds.length; i++) {
            if (val >= execBounds[i][0] && val < execBounds[i][1]) {
              return true;
            }
          }
          return false;
        };

        for (let d = 0; d < drawTextAddrs.length; d++) {
          const pat = toLe32Pattern(drawTextAddrs[d].toUInt32());
          for (let e = 0; e < execBounds.length; e++) {
            const rBaseU32 = execBounds[e][0];
            const rEndU32 = execBounds[e][1];
            const rBase = execBounds[e][2];
            const rSize = execBounds[e][3];
            let xrefs;
            try {
              xrefs = Memory.scanSync(rBase, rSize, pat);
            } catch (_e) {
              continue;
            }
            for (let x = 0; x < xrefs.length; x++) {
              const hitAddr = xrefs[x].address;
              const hitU32 = hitAddr.toUInt32();
              const winStartU32 = hitU32 > rBaseU32 + 56 ? hitU32 - 56 : rBaseU32;
              const winEndU32 = hitU32 + 56 < rEndU32 ? hitU32 + 56 : rEndU32;
              if (winEndU32 - winStartU32 < 8) {
                continue;
              }
              let winBuf;
              try {
                winBuf = ptr(winStartU32).readByteArray(winEndU32 - winStartU32);
              } catch (_e) {
                continue;
              }
              if (!winBuf) {
                continue;
              }
              const winBytes = new Uint8Array(winBuf);
              let hasLayerNearby = false;
              for (let p = 0; p + 4 <= winBytes.length; p++) {
                if (layerU32Set.has(readU32Le(winBytes, p))) {
                  hasLayerNearby = true;
                  break;
                }
              }
              if (!hasLayerNearby) {
                continue;
              }

              const backStartU32 = hitU32 > rBaseU32 + 136 ? hitU32 - 136 : rBaseU32;
              const backLen = hitU32 - backStartU32;
              if (backLen < 5) {
                continue;
              }
              let backBuf;
              try {
                backBuf = ptr(backStartU32).readByteArray(backLen);
              } catch (_e) {
                continue;
              }
              if (!backBuf) {
                continue;
              }
              const backBytes = new Uint8Array(backBuf);
              for (let pos = backBytes.length - 4; pos >= 1; pos--) {
                const candU32 = readU32Le(backBytes, pos);
                if (!isExecU32(candU32)) {
                  continue;
                }
                const op1 = backBytes[pos - 1];
                const isPushOrMovReg = op1 === 0x68 || (op1 >= 0xb8 && op1 <= 0xbf);
                const isMovMemDisp0 =
                  pos >= 2 &&
                  backBytes[pos - 2] === 0xc7 &&
                  op1 <= 0x07 &&
                  op1 !== 0x04 &&
                  op1 !== 0x05;
                const isMovMemDisp8 =
                  pos >= 3 &&
                  backBytes[pos - 3] === 0xc7 &&
                  backBytes[pos - 2] >= 0x40 &&
                  backBytes[pos - 2] <= 0x47 &&
                  backBytes[pos - 2] !== 0x44;
                const isMovEspDisp8 =
                  pos >= 4 &&
                  backBytes[pos - 4] === 0xc7 &&
                  backBytes[pos - 3] === 0x44;
                if (!isPushOrMovReg && !isMovMemDisp0 && !isMovMemDisp8 && !isMovEspDisp8) {
                  continue;
                }
                const cbPtr = ptr(candU32);
                try {
                  const firstByte = cbPtr.readU8();
                  if (firstByte === 0x00 || firstByte === 0xcc) {
                    continue;
                  }
                } catch (_e) {
                  continue;
                }
                const key = cbPtr.toString();
                if (!seen.has(key)) {
                  seen.add(key);
                  callbacks.push(cbPtr);
                }
                break;
              }
            }
          }
        }
      } else {
        const drawTextSet = new Set();
        for (let i = 0; i < drawTextAddrs.length; i++) {
          drawTextSet.add(drawTextAddrs[i].toString());
        }
        const layerSet = new Set();
        for (let i = 0; i < layerAddrs.length; i++) {
          layerSet.add(layerAddrs[i].toString());
        }
        const isExecPtr = function (p) {
          for (let i = 0; i < execRanges.length; i++) {
            const er = execRanges[i];
            if (
              er &&
              er.base &&
              typeof er.size === "number" &&
              p.compare(er.base) >= 0 &&
              p.compare(er.base.add(er.size)) < 0
            ) {
              return true;
            }
          }
          return false;
        };
        const decodeRipLea = function (chunkBase, bytes, off) {
          if (off < 0 || off + 7 > bytes.length) {
            return null;
          }
          const rex = bytes[off];
          if ((rex !== 0x48 && rex !== 0x4c) || bytes[off + 1] !== 0x8d) {
            return null;
          }
          if ((bytes[off + 2] & 0xc7) !== 0x05) {
            return null;
          }
          const disp = readS32Le(bytes, off + 3);
          const nextRip = chunkBase.add(off + 7);
          return disp >= 0 ? nextRip.add(disp) : nextRip.sub(0 - disp);
        };

        const CHUNK_STEP = 65536;
        const CHUNK_OVERLAP = 256;
        for (let e = 0; e < execRanges.length; e++) {
          const er = execRanges[e];
          if (!er || !er.base || typeof er.size !== "number" || er.size < 14) {
            continue;
          }
          for (let rel = 0; rel < er.size; rel += CHUNK_STEP) {
            const cStart = rel > CHUNK_OVERLAP ? rel - CHUNK_OVERLAP : 0;
            const cLen =
              cStart + CHUNK_STEP + CHUNK_OVERLAP < er.size
                ? CHUNK_STEP + CHUNK_OVERLAP
                : er.size - cStart;
            const chunkBase = er.base.add(cStart);
            let rawBuf;
            try {
              rawBuf = chunkBase.readByteArray(cLen);
            } catch (_e) {
              continue;
            }
            if (!rawBuf) {
              continue;
            }
            const bytes = new Uint8Array(rawBuf);
            for (let i = 0; i + 7 <= bytes.length; i++) {
              const target = decodeRipLea(chunkBase, bytes, i);
              if (!target || !drawTextSet.has(target.toString())) {
                continue;
              }
              const jStart = i > 80 ? i - 80 : 0;
              const jEnd = i + 80 < bytes.length - 7 ? i + 80 : bytes.length - 7;
              let hasLayer = false;
              for (let j = jStart; j <= jEnd; j++) {
                const lt = decodeRipLea(chunkBase, bytes, j);
                if (lt && layerSet.has(lt.toString())) {
                  hasLayer = true;
                  break;
                }
              }
              if (!hasLayer) {
                continue;
              }

              let foundCb = null;
              const kMin = i > 160 ? i - 160 : 0;
              for (let k = i - 7; k >= kMin; k--) {
                const ct = decodeRipLea(chunkBase, bytes, k);
                if (ct && isExecPtr(ct)) {
                  foundCb = ct;
                  break;
                }
              }
              if (!foundCb) {
                const fMax = i + 56 < bytes.length - 7 ? i + 56 : bytes.length - 7;
                for (let k = i + 7; k <= fMax; k++) {
                  if (bytes[k] === 0xe8) {
                    break;
                  }
                  const ct = decodeRipLea(chunkBase, bytes, k);
                  if (ct && isExecPtr(ct)) {
                    foundCb = ct;
                    break;
                  }
                }
              }
              if (foundCb) {
                const key = foundCb.toString();
                if (!seen.has(key)) {
                  seen.add(key);
                  callbacks.push(foundCb);
                }
              }
            }
          }
        }
      }
    }
    return callbacks;
  }

  const PTR_SIZE = Process.pointerSize;
  const TJS_VT_OFFSET = PTR_SIZE * 2;
  const TJS_VS_SHORT_LEN = 21;
  const TJS_VS_LAYOUTS =
    PTR_SIZE === 4
      ? [[4, 8, 52]]
      : [
          [8, 16, 60],
          [4, 12, 56],
        ];

  function tryReadVariantStringLayout(vs, longOff, shortOff, lenOff) {
    const len = vs.add(lenOff).readS32();
    if (len < 0 || len > 4096) {
      return null;
    }
    if (len === 0) {
      return "";
    }
    const longPtr = vs.add(longOff).readPointer();
    let strBuf;
    if (len > TJS_VS_SHORT_LEN) {
      if (longPtr.isNull()) {
        return null;
      }
      strBuf = longPtr;
    } else {
      strBuf = longPtr.isNull() ? vs.add(shortOff) : longPtr;
    }
    if (strBuf.add(len * 2).readU16() !== 0) {
      return null;
    }
    return strBuf.readUtf16String(len);
  }

  function readTjsVariantString(varPtr) {
    if (!varPtr || varPtr.isNull()) {
      return null;
    }
    try {
      const vt = varPtr.add(TJS_VT_OFFSET).readS32();
      if (vt !== 2) {
        return null;
      }
      const vs = varPtr.readPointer();
      if (vs.isNull()) {
        return "";
      }
      for (let i = 0; i < TJS_VS_LAYOUTS.length; i++) {
        const layout = TJS_VS_LAYOUTS[i];
        try {
          const s = tryReadVariantStringLayout(vs, layout[0], layout[1], layout[2]);
          if (s !== null) {
            return s;
          }
        } catch (_e) {
          // Try alternate packing layout.
        }
      }
    } catch (_e) {
      return null;
    }
    return null;
  }

  function readTjsVariantInt(varPtr) {
    if (!varPtr || varPtr.isNull()) {
      return null;
    }
    try {
      const vt = varPtr.add(TJS_VT_OFFSET).readS32();
      if (vt === 4) {
        return varPtr.readS32();
      }
      if (vt === 5) {
        return Math.round(varPtr.readDouble());
      }
    } catch (_e) {
      return null;
    }
    return null;
  }

  function isDuplicateTjsLine(line) {
    const now = Date.now();
    const prev = recentTjsLines.get(line);
    if (prev !== undefined && now - prev < TJS_DEDUP_WINDOW_MS) {
      recentTjsLines.delete(line);
      recentTjsLines.set(line, now);
      return true;
    }
    if (prev !== undefined) {
      recentTjsLines.delete(line);
    } else if (recentTjsLines.size >= 64) {
      const oldest = recentTjsLines.keys().next().value;
      if (oldest !== undefined) {
        recentTjsLines.delete(oldest);
      }
    }
    recentTjsLines.set(line, now);
    return false;
  }

  function isSpeakerCandidate(line) {
    if (!line || line.length < 1 || line.length > 16) {
      return false;
    }
    if (/[\r\n]/.test(line) || SPEAKER_REJECT_QUOTE_RE.test(line)) {
      return false;
    }
    if (/[。！!、，,…‥]$/.test(line)) {
      return false;
    }
    if (line.length >= 2 && /[^?？][?？]$/.test(line)) {
      return false;
    }
    if (SPEAKER_UI_TOKEN_RE.test(line)) {
      return false;
    }
    return true;
  }

  function hasOtherActiveTjsLayer(excludeKey) {
    for (const entry of tjsLayers.entries()) {
      if (
        entry[0] !== excludeKey &&
        (entry[1].buf.length > 0 || entry[1].passText.length > 0)
      ) {
        return true;
      }
    }
    return false;
  }

  function commitTjsPass(st) {
    const pass = st.passText;
    st.passText = "";
    st.passCount = 0;
    st.passStartX = null;
    st.passStartY = null;
    st.lastX = null;
    st.lastY = null;
    st.anchorText = "";
    if (!pass) {
      return false;
    }
    if (st.lastFlushedLine) {
      if (pass.length < st.lastFlushedLine.length || !pass.startsWith(st.lastFlushedLine)) {
        st.lastFlushedLine = "";
      } else if (pass === st.lastFlushedLine) {
        return false;
      }
    }
    if (st.buf.length === 0) {
      st.buf = pass;
      return true;
    }
    if (pass === st.buf) {
      return false;
    }
    if (pass.length > st.buf.length && pass.startsWith(st.buf)) {
      st.buf = pass;
      return true;
    }
    if (st.buf.length > pass.length && st.buf.startsWith(pass)) {
      return false;
    }
    st.buf += pass;
    return true;
  }

  function emitTjsDialogue(text, speaker) {
    if (!active || RT._disposed || !text) {
      return;
    }
    RT.emit({
      stream: FT_STREAM_ID,
      hook: HOOK_NAME,
      label: TJS_LABEL,
      speaker: speaker || "",
      text: text,
      encoding: "utf-8",
      flushMs: TJS_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    });
  }

  function armPendingSpeakerTimer() {
    if (!pendingSpeaker) {
      return;
    }
    if (pendingSpeaker.timer !== null) {
      clearTimeout(pendingSpeaker.timer);
    }
    pendingSpeaker.timer = setTimeout(function () {
      if (!pendingSpeaker || !active || RT._disposed) {
        pendingSpeaker = null;
        return;
      }
      if (
        hasOtherActiveTjsLayer(pendingSpeaker.layerKey) &&
        Date.now() - pendingSpeaker.ts < 5000
      ) {
        armPendingSpeakerTimer();
        return;
      }
      const standalone = pendingSpeaker.text;
      pendingSpeaker = null;
      emitTjsDialogue(standalone, "");
    }, TJS_SPEAKER_WAIT_MS);
  }

  function isUnclosedTjsQuote(s) {
    if (!s) {
      return false;
    }
    const trimmed = s.trim();
    if (trimmed.startsWith("「")) {
      return trimmed.indexOf("」") === -1;
    }
    if (trimmed.startsWith("『")) {
      return trimmed.indexOf("』") === -1;
    }
    if (trimmed.startsWith("（")) {
      return trimmed.indexOf("）") === -1;
    }
    if (trimmed.startsWith("“")) {
      return trimmed.indexOf("”") === -1;
    }
    return false;
  }

  function computeTjsCoalesceMs(st) {
    const cur = (st.passText.length >= st.buf.length ? st.passText : st.buf).trim();
    if (!cur) {
      return TJS_COALESCE_MS;
    }
    if (isUnclosedTjsQuote(cur) && (!TJS_HAS_WORD_CHAR_RE.test(cur) || TJS_PAUSE_TAIL_RE.test(cur))) {
      return TJS_HESITATION_COALESCE_MS;
    }
    if (!TJS_HAS_WORD_CHAR_RE.test(cur) && /^[.…‥・⋯]+$/.test(cur)) {
      return TJS_HESITATION_COALESCE_MS;
    }
    return TJS_COALESCE_MS;
  }

  function flushTjsLayer(layerKey) {
    const st = tjsLayers.get(layerKey);
    if (!st) {
      return;
    }
    if (st.timer !== null) {
      clearTimeout(st.timer);
      st.timer = null;
    }
    if (st.passText.length > 0) {
      commitTjsPass(st);
    }
    const line = st.buf.trim();
    if (!active || RT._disposed || line.length === 0) {
      st.buf = "";
      st.anchorText = "";
      return;
    }
    // Hold unclosed wordless hesitation prefixes (e.g. "「……") across long voice pauses without losing speaker
    if (!TJS_HAS_WORD_CHAR_RE.test(line)) {
      if (isUnclosedTjsQuote(line) && Date.now() - st.lastMs < 4000) {
        st.buf = line;
        return;
      }
      st.buf = "";
      st.anchorText = "";
      st.lastFlushedLine = line;
      return;
    }
    st.buf = "";
    st.anchorText = "";
    if (line === st.lastFlushedLine) {
      return;
    }
    st.lastFlushedLine = line;
    if (isDuplicateTjsLine(line)) {
      return;
    }

    if (isSpeakerCandidate(line)) {
      if (pendingSpeaker !== null) {
        if (pendingSpeaker.timer !== null) {
          clearTimeout(pendingSpeaker.timer);
        }
        const prevStandalone = pendingSpeaker.text;
        pendingSpeaker = null;
        if (prevStandalone !== line) {
          emitTjsDialogue(prevStandalone, "");
        }
      }
      pendingSpeaker = {
        text: line,
        layerKey: layerKey,
        ts: Date.now(),
        timer: null,
      };
      armPendingSpeakerTimer();
      return;
    }

    let speaker = "";
    const isQuotedDialogue = DIALOGUE_QUOTE_START_RE.test(line);
    if (pendingSpeaker !== null) {
      if (pendingSpeaker.timer !== null) {
        clearTimeout(pendingSpeaker.timer);
      }
      const held = pendingSpeaker.text;
      pendingSpeaker = null;
      if (isQuotedDialogue) {
        speaker = held;
      } else {
        emitTjsDialogue(held, "");
      }
    } else if (isQuotedDialogue) {
      for (const entry of tjsLayers.entries()) {
        const otherKey = entry[0];
        const otherSt = entry[1];
        if (
          otherKey === layerKey ||
          (otherSt.buf.length === 0 && otherSt.passText.length === 0)
        ) {
          continue;
        }
        if (otherSt.passText.length > 0) {
          commitTjsPass(otherSt);
        }
        const cand = otherSt.buf.trim();
        if (isSpeakerCandidate(cand)) {
          if (otherSt.timer !== null) {
            clearTimeout(otherSt.timer);
            otherSt.timer = null;
          }
          otherSt.buf = "";
          otherSt.lastFlushedLine = cand;
          otherSt.anchorText = "";
          isDuplicateTjsLine(cand);
          speaker = cand;
          break;
        }
      }
    }

    emitTjsDialogue(line, speaker);
  }

  function scheduleTjsLayerFlush(layerKey, st) {
    if (st.timer !== null) {
      clearTimeout(st.timer);
    }
    const delayMs = computeTjsCoalesceMs(st);
    st.timer = setTimeout(function () {
      flushTjsLayer(layerKey);
    }, delayMs);
  }

  function onTjsLayerDrawText(args) {
    if (!active || RT._disposed) {
      return;
    }
    const numParams = args[1].toInt32();
    if (numParams < 3) {
      return;
    }
    const paramArr = args[2];
    if (!paramArr || paramArr.isNull()) {
      return;
    }
    const textVar = paramArr.add(PTR_SIZE * 2).readPointer();
    const text = readTjsVariantString(textVar);
    if (text === null || text.length === 0) {
      return;
    }

    const objThis = args[3];
    const layerKey = objThis ? objThis.toString() : "0";
    let st = tjsLayers.get(layerKey);
    if (!st) {
      if (tjsLayers.size >= 64) {
        for (const entry of tjsLayers.entries()) {
          if (
            entry[1].buf.length === 0 &&
            entry[1].passText.length === 0 &&
            entry[1].timer === null
          ) {
            tjsLayers.delete(entry[0]);
            break;
          }
        }
      }
      st = {
        buf: "",
        passText: "",
        passCount: 0,
        passStartX: null,
        passStartY: null,
        lastX: null,
        lastY: null,
        anchorX: null,
        anchorY: null,
        anchorColor: null,
        anchorText: "",
        anchorMs: -1,
        lastMs: -1,
        lastFlushedLine: "",
        timer: null,
      };
      tjsLayers.set(layerKey, st);
    }

    if (st.buf.length === 0 && st.passText.length === 0 && !/\S/.test(text)) {
      return;
    }

    const x = readTjsVariantInt(paramArr.readPointer());
    const y = readTjsVariantInt(paramArr.add(PTR_SIZE).readPointer());
    const color =
      numParams >= 4 ? readTjsVariantInt(paramArr.add(PTR_SIZE * 3).readPointer()) : null;
    const now = Date.now();

    if (st.lastMs >= 0 && now - st.lastMs >= 200) {
      st.lastFlushedLine = "";
    }

    // 1. Suppress same-frame per-character shadow / outline / faux-bold draws on the same Layer
    if (st.anchorText === text && st.anchorMs >= 0 && now - st.anchorMs < 10) {
      if (x !== null && y !== null && st.anchorX !== null && st.anchorY !== null) {
        const dx = Math.abs(x - st.anchorX);
        const dy = Math.abs(y - st.anchorY);
        if (dx === 0 && dy === 0) {
          st.lastMs = now;
          return;
        }
        if (
          color !== null &&
          st.anchorColor !== null &&
          color !== st.anchorColor &&
          dx <= 12 &&
          dy <= 12
        ) {
          st.lastMs = now;
          return;
        }
        if (dx <= 4 && dy <= 4) {
          st.lastMs = now;
          return;
        }
      }
    }

    if (!tjsHasFired) {
      tjsHasFired = true;
      clearAllGdiAndFtPending();
    }

    // 2. Detect start of a new frame/line-wise redraw pass on this Layer (e.g. KAGEX TextRender 60FPS loop)
    let passCommittedChanged = false;
    if (st.passText.length > 0) {
      let isNewPass = false;
      if (
        x !== null &&
        y !== null &&
        st.passStartX !== null &&
        st.passStartY !== null &&
        Math.abs(x - st.passStartX) <= 6 &&
        Math.abs(y - st.passStartY) <= 6 &&
        text[0] === st.passText[0]
      ) {
        isNewPass = true;
      } else if (
        st.passCount >= 2 &&
        x !== null &&
        y !== null &&
        st.lastX !== null &&
        st.lastY !== null &&
        text[0] === st.passText[0] &&
        (y < st.lastY - 10 || (Math.abs(y - st.lastY) <= 8 && x < st.lastX - 6))
      ) {
        isNewPass = true;
      } else if (
        text.length >= 2 &&
        st.passText.length >= 2 &&
        (text.startsWith(st.passText) || st.passText.startsWith(text))
      ) {
        isNewPass = true;
      }
      if (isNewPass) {
        passCommittedChanged = commitTjsPass(st);
      }
    }

    if (st.passCount === 0) {
      st.passStartX = x;
      st.passStartY = y;
    }
    st.passCount += 1;
    st.lastX = x;
    st.lastY = y;
    st.anchorX = x;
    st.anchorY = y;
    st.anchorColor = color;
    st.anchorText = text;
    st.anchorMs = now;
    st.lastMs = now;

    if (
      text.length >= 2 &&
      st.passText.length > 0 &&
      text.length >= st.passText.length &&
      text.startsWith(st.passText)
    ) {
      st.passText = text;
    } else {
      st.passText += text;
    }

    const grewBeyondBuf =
      st.passText.length > st.buf.length ||
      (st.buf.length > 0 && !st.buf.startsWith(st.passText));
    if (st.lastFlushedLine && st.buf.length === 0 && st.passText === st.lastFlushedLine) {
      if (st.timer !== null) {
        clearTimeout(st.timer);
        st.timer = null;
      }
      return;
    }
    if (passCommittedChanged || grewBeyondBuf || st.timer === null) {
      scheduleTjsLayerFlush(layerKey, st);
    }
  }

  const tjsCallbacks = findTjsDrawTextCallbacks();
  for (let i = 0; i < tjsCallbacks.length; i++) {
    attachUnique(tjsCallbacks[i], {
      onEnter(args) {
        try {
          onTjsLayerDrawText(args);
        } catch (_e) {
          // Never allow TJS hook errors to disrupt Kirikiri main thread.
        }
      },
    });
  }

  // 1. Hook FreeType FT_Load_Char(face, char_code, load_flags) across any loaded module
  for (let i = 0; i < modules.length; i++) {
    const mod = modules[i];
    if (!mod || typeof mod.name !== "string") {
      continue;
    }
    const ftPtr = RT.findExport(mod.name, "FT_Load_Char");
    if (!ftPtr || ftPtr.isNull()) {
      continue;
    }
    if (typeof RT.claimAddress === "function") {
      RT.claimAddress(ftPtr);
    }
    attachUnique(ftPtr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
        }
        try {
          const charCode = args[1].toUInt32();
          pushFtCodePoint(charCode);
        } catch (_e) {
          // Never allow FreeType hook errors to disrupt game thread.
        }
      },
      onLeave(_retval) {
        if (typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
      },
    });
  }

  // 2. Hook Win32 GDI glyph/text APIs when caller is the main Kirikiri .exe
  if (Process.platform !== "windows" || !mainBase || !mainEnd) {
    return;
  }

  function isInMainExe(addr) {
    return Boolean(
      addr && !addr.isNull() && addr.compare(mainBase) >= 0 && addr.compare(mainEnd) < 0
    );
  }

  function isCallerMainExe(context, returnAddr) {
    if (isInMainExe(returnAddr)) {
      return true;
    }
    if (returnAddr && !returnAddr.isNull()) {
      try {
        const directMod = Process.findModuleByAddress(returnAddr);
        if (directMod && !RT.isSystemModule(directMod)) {
          return directMod.base.equals(mainBase);
        }
      } catch (_e) {
        // Continue to fuzzy backtrace inspection.
      }
    }
    if (!context) {
      return false;
    }
    try {
      const frames = Thread.backtrace(context, Backtracer.FUZZY);
      const limit = frames.length < 8 ? frames.length : 8;
      for (let i = 0; i < limit; i++) {
        const addr = frames[i];
        if (!addr || addr.isNull()) {
          continue;
        }
        const frameMod = Process.findModuleByAddress(addr);
        if (frameMod && !RT.isSystemModule(frameMod)) {
          return frameMod.base.equals(mainBase);
        }
      }
    } catch (_e) {
      // Ignore backtrace errors.
    }
    return false;
  }

  function commitGdiFrame(b, frameTs) {
    if (b.frameCount <= 0 || b.frameText.length === 0) {
      return false;
    }
    const frame = b.frameText;
    const count = b.frameCount;
    b.frameText = "";
    b.frameCount = 0;

    if (count >= 2) {
      if (
        (frame === b.lastFrameText || frame === b.burstText) &&
        b.lastFrameMs >= 0 &&
        frameTs - b.lastFrameMs < DEDUP_WINDOW_MS
      ) {
        b.lastFrameText = frame;
        b.lastFrameMs = frameTs;
        b.sameSingleStreak = 0;
        return false;
      }
      b.lastFrameText = frame;
      b.lastFrameMs = frameTs;
      b.sameSingleStreak = 0;
      if (b.burstText.length >= 2 && frame.length > b.burstText.length && frame.startsWith(b.burstText)) {
        b.burstText = frame;
      } else {
        b.burstText += frame;
      }
      return true;
    }

    if (
      frame === b.lastFrameText &&
      b.lastFrameMs >= 0 &&
      frameTs - b.lastFrameMs < DEDUP_WINDOW_MS
    ) {
      b.lastFrameMs = frameTs;
      b.sameSingleStreak += 1;
      if (b.sameSingleStreak > MAX_SINGLE_CHAR_STREAK) {
        return false;
      }
    } else {
      b.lastFrameText = frame;
      b.lastFrameMs = frameTs;
      b.sameSingleStreak = 1;
    }
    b.burstText += frame;
    return true;
  }

  function scheduleGdiBurstFlush(b, delayMs) {
    if (b.timer !== null) {
      clearTimeout(b.timer);
    }
    const stream = b.stream;
    b.timer = setTimeout(function () {
      flushGdiBurst(stream, false);
    }, delayMs);
  }

  function flushGdiBurst(stream, forceImmediate) {
    const b = gdiBursts.get(stream);
    if (!b) {
      return;
    }
    if (b.timer !== null) {
      clearTimeout(b.timer);
      b.timer = null;
    }
    if (!active || RT._disposed || ftHasFired || tjsHasFired) {
      b.frameText = "";
      b.frameCount = 0;
      b.burstText = "";
      return;
    }
    const now = Date.now();
    if (!forceImmediate && b.frameCount > 0 && b.lastCallMs >= 0 && now - b.lastCallMs < GLYPH_FRAME_GAP_MS) {
      scheduleGdiBurstFlush(b, GLYPH_FRAME_GAP_MS - (now - b.lastCallMs) + 1);
      return;
    }
    if (b.frameCount > 0) {
      commitGdiFrame(b, b.lastCallMs >= 0 ? b.lastCallMs : now);
    }
    const text = b.burstText;
    b.burstText = "";
    if (!text || !/\S/.test(text)) {
      return;
    }
    RT.emit({
      stream: b.stream,
      hook: HOOK_NAME,
      label: b.label,
      text: text,
      encoding: "utf-16le",
      flushMs: GDI_FLUSH_MS - GDI_BURST_COALESCE_MS,
      autoSelect: false,
      priority: 0,
    });
  }

  function pushGdiGlyphBurst(tag, ch) {
    const now = Date.now();
    const stream = "krkr:glyph|" + tag;
    const label = "Kirikiri · GDI (" + tag + ")";
    let b = gdiBursts.get(stream);
    if (!b) {
      b = {
        stream: stream,
        label: label,
        frameText: "",
        frameCount: 0,
        lastCallMs: -1,
        lastFrameText: "",
        lastFrameMs: -1,
        sameSingleStreak: 0,
        burstText: "",
        timer: null,
      };
      gdiBursts.set(stream, b);
    }
    let changed = false;
    if (b.frameCount > 0 && b.lastCallMs >= 0 && now - b.lastCallMs >= GLYPH_FRAME_GAP_MS) {
      changed = commitGdiFrame(b, b.lastCallMs);
    }
    b.frameText += ch;
    b.frameCount += 1;
    b.lastCallMs = now;
    if (changed || b.timer === null) {
      scheduleGdiBurstFlush(b, GDI_BURST_COALESCE_MS);
    }
  }

  function isRealGlyphOutlineFetch(uChar, fuFormat, cjBuffer, pvBuffer) {
    if ((fuFormat & GGO_GLYPH_INDEX) !== 0) {
      return false;
    }
    if ((fuFormat & GGO_FORMAT_MASK) === 0) {
      return false;
    }
    const isSpace = uChar === 0x20 || uChar === 0x00a0 || uChar === 0x3000;
    if (!isSpace && (cjBuffer === 0 || !pvBuffer || pvBuffer.isNull())) {
      return false;
    }
    return true;
  }

  function isDuplicateGdiWide(key) {
    const now = Date.now();
    const prev = recentGdiWide.get(key);
    if (prev !== undefined && now - prev < DEDUP_WINDOW_MS) {
      recentGdiWide.delete(key);
      recentGdiWide.set(key, now);
      return true;
    }
    if (prev !== undefined) {
      recentGdiWide.delete(key);
    } else if (recentGdiWide.size >= 64) {
      const oldestKey = recentGdiWide.keys().next().value;
      if (oldestKey !== undefined) {
        recentGdiWide.delete(oldestKey);
      }
    }
    recentGdiWide.set(key, now);
    return false;
  }

  function emitKrkrWide(context, returnAddr, strPtr, count) {
    if (!strPtr || strPtr.isNull() || count <= 0) {
      return;
    }
    const limit = count > MAX_WIDE_SCAN ? MAX_WIDE_SCAN : count;
    let actual = 0;
    let text;
    try {
      for (let i = 0; i < limit; i++) {
        if (strPtr.add(i * 2).readU16() === 0) {
          break;
        }
        actual = i + 1;
      }
      if (actual <= 0) {
        return;
      }
      text = strPtr.readUtf16String(actual);
    } catch (_e) {
      return;
    }
    if (!text || !/\S/.test(text)) {
      return;
    }
    const tag = RT.callerTag(context, returnAddr);
    if (actual === 1) {
      pushGdiGlyphBurst(tag, text);
      return;
    }
    const stream = "krkr:glyph|" + tag;
    flushGdiBurst(stream, true);
    if (isDuplicateGdiWide(stream + "|" + text)) {
      return;
    }
    RT.emit({
      stream: stream,
      hook: HOOK_NAME,
      label: "Kirikiri · GDI (" + tag + ")",
      text: text,
      encoding: "utf-16le",
      flushMs: GDI_FLUSH_MS,
      autoSelect: false,
      priority: 0,
    });
  }

  function enterTopLevelGdi(inv) {
    if (!active || RT._disposed) {
      inv._krkrTracked = false;
      return false;
    }
    const tid = inv.threadId;
    const now = Date.now();
    const guard = threadGuards.get(tid);
    if (guard && guard.depth > 0 && now - guard.ts < 250) {
      guard.depth += 1;
      inv._krkrTracked = true;
      return false;
    }
    threadGuards.set(tid, { depth: 1, ts: now });
    inv._krkrTracked = true;
    return true;
  }

  function leaveTopLevelGdi(inv) {
    if (!inv._krkrTracked) {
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

  function hookKrkrGdi(apiName, handler) {
    const target = RT.findExport("gdi32full.dll", apiName) || RT.findExport("gdi32.dll", apiName);
    attachUnique(target, {
      onEnter(args) {
        if (!enterTopLevelGdi(this)) {
          return;
        }
        try {
          if (!isCallerMainExe(this.context, this.returnAddress)) {
            return;
          }
          this._hookClaimed = true;
          if (typeof RT.claimInvocation === "function") {
            RT.claimInvocation(this);
          }
          if (tjsHasFired || ftHasFired) {
            return;
          }
          handler(this, args);
        } catch (_e) {
          // Never destabilize game rendering thread.
        }
      },
      onLeave(_retval) {
        if (typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
        leaveTopLevelGdi(this);
      },
    });
  }

  hookKrkrGdi("GetGlyphOutlineW", function (inv, args) {
    const uChar = args[1].toUInt32();
    const fuFormat = args[2].toUInt32();
    const cjBuffer = args[4].toUInt32();
    const pvBuffer = args[5];
    if (!isRealGlyphOutlineFetch(uChar, fuFormat, cjBuffer, pvBuffer)) {
      return;
    }
    if (uChar < 0x20 || uChar === 0x7f || uChar > 0x10ffff || (uChar >= 0xd800 && uChar <= 0xdfff)) {
      return;
    }
    const tag = RT.callerTag(inv.context, inv.returnAddress);
    pushGdiGlyphBurst(tag, String.fromCodePoint(uChar));
  });

  hookKrkrGdi("TextOutW", function (inv, args) {
    const count = args[4].toInt32();
    if (count > 0) {
      emitKrkrWide(inv.context, inv.returnAddress, args[3], count);
    }
  });

  hookKrkrGdi("ExtTextOutW", function (inv, args) {
    const options = args[3].toUInt32();
    if ((options & ETO_GLYPH_INDEX) !== 0) {
      return;
    }
    const count = args[6].toInt32();
    if (count > 0) {
      emitKrkrWide(inv.context, inv.returnAddress, args[5], count);
    }
  });
})();
