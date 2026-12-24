(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const PRIMARY_STREAM = "nscripter:text";
  const STRING_STREAM = "nscripter:string";
  const HOOK_NAME = "NScripter";
  const PRIMARY_LABEL = "NScripter · Lời thoại (nscripter:text)";
  const STRING_LABEL = "NScripter · Chuỗi giao diện (nscripter:string)";

  const TEXT_FLUSH_MS = 10;
  const BURST_COALESCE_MS = 135;
  const STRING_FLUSH_MS = 25;
  const SHADOW_TWIN_WINDOW_MS = 18;
  const REDRAW_DEDUP_WINDOW_MS = 650;
  const SPACE_CONTINUATION_MS = 500;
  const MAX_SCAN_BYTES = 2048;

  const GGO_GLYPH_INDEX = 0x0080;
  const GGO_FORMAT_MASK = 0x007f;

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
  let nativeMethodHasFired = false;
  let metricsHasFired = false;
  let renderStringHasFired = false;
  let fontGlyphHasFired = false;
  let onsDrawCharDiscoveryDone = false;
  let onsTextArgVerified = -1;
  let onsProbeAttempts = 0;
  const onsProbeSjisMatches = [0, 0];
  let onsXyVerified = false;
  let onsLastProbeX = -1;
  let onsLastProbeY = -1;
  let pnsXyVerified = false;
  let pnsLastProbeX = -1;
  let pnsLastProbeY = -1;
  let lastBurstGlyphX = -1;
  let lastBurstGlyphY = -1;

  const attachedAddrs = new Set();
  const threadDrawState = new Map();
  const recentStrings = new Map();

  let burstBuf = "";
  let burstAnsiHex = "";
  let burstIsAnsi = false;
  let burstPriority = 100;
  let burstTimer = null;
  let lastCommittedText = "";
  let lastCommittedTs = 0;
  let lastDialogueCharTs = 0;

  let lastTwinGlyph = null;

  RT.registerCleanup(function () {
    active = false;
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
      burstTimer = null;
    }
    burstBuf = "";
    burstAnsiHex = "";
    burstIsAnsi = false;
    lastDialogueCharTs = 0;
    lastBurstGlyphX = -1;
    lastBurstGlyphY = -1;
    lastTwinGlyph = null;
    attachedAddrs.clear();
    threadDrawState.clear();
    recentStrings.clear();
  });

  function isValidCodePoint(cp) {
    if (cp < 0x20 || cp === 0x7f || cp > 0x10ffff) {
      return false;
    }
    if (cp >= 0xd800 && cp <= 0xdfff) {
      return false;
    }
    return true;
  }

  function isValidAnsiGlyph(uChar) {
    if (uChar <= 0xff) {
      return uChar >= 0x20 && uChar !== 0x7f ? 1 : 0;
    }
    if (uChar <= 0xffff) {
      const lead = (uChar >>> 8) & 0xff;
      const trail = uChar & 0xff;
      if (lead >= 0x81 && trail >= 0x40 && trail !== 0x7f) {
        return 2;
      }
    }
    return 0;
  }

  function byteToHex(val) {
    const n = val & 0xff;
    return (n < 16 ? "0" : "") + n.toString(16);
  }

  function getThreadState(tid) {
    let st = threadDrawState.get(tid);
    if (!st) {
      st = {
        drawCharDepth: 0,
        drawCharEmitted: false,
        drawCharPendingSpace: "",
        drawStringDepth: 0,
        onsDrawCharDepth: 0,
        onsDrawCharEmitted: false,
        onsDrawCharPendingSpace: "",
        onsProbeArg0: null,
        onsProbeArg1: null,
        onsLastTextPtr: null,
        onsLastTextStep: 0,
        onsCurX: -1,
        onsCurY: -1,
        pnsLastTextPtr: null,
        pnsLastTextStep: 0,
      };
      threadDrawState.set(tid, st);
    }
    return st;
  }

  function flushPrimaryBurst() {
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
      burstTimer = null;
    }
    const isAnsi = burstIsAnsi;
    const textChunk = burstBuf;
    const hexChunk = burstAnsiHex;
    const prio = burstPriority;
    burstBuf = "";
    burstAnsiHex = "";
    burstIsAnsi = false;
    lastBurstGlyphX = -1;
    lastBurstGlyphY = -1;

    if (!active || RT._disposed) {
      return;
    }

    const now = Date.now();
    if (isAnsi) {
      if (!hexChunk || hexChunk.length === 0) {
        return;
      }
      if (
        hexChunk.length >= 6 &&
        hexChunk === lastCommittedText &&
        now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS
      ) {
        lastCommittedTs = now;
        return;
      }
      if (hexChunk.length >= 6) {
        lastCommittedText = hexChunk;
        lastCommittedTs = now;
      }
      RT.emit({
        stream: PRIMARY_STREAM,
        hook: HOOK_NAME,
        label: PRIMARY_LABEL,
        rawHex: hexChunk,
        encoding: "cp932",
        flushMs: TEXT_FLUSH_MS,
        autoSelect: true,
        priority: prio,
      });
      return;
    }

    if (!textChunk || !/\S/.test(textChunk)) {
      return;
    }
    if (
      textChunk.length >= 2 &&
      textChunk === lastCommittedText &&
      now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS
    ) {
      lastCommittedTs = now;
      return;
    }
    if (textChunk.length >= 2) {
      lastCommittedText = textChunk;
      lastCommittedTs = now;
    }
    RT.emit({
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      text: textChunk,
      encoding: "utf-8",
      flushMs: TEXT_FLUSH_MS,
      autoSelect: true,
      priority: prio,
    });
  }

  function schedulePrimaryFlush() {
    if (burstTimer !== null) {
      clearTimeout(burstTimer);
    }
    burstTimer = setTimeout(flushPrimaryBurst, BURST_COALESCE_MS);
  }

  function pushPrimaryUnicode(ch, priority) {
    if (!active || RT._disposed || !ch) {
      return;
    }
    if (burstIsAnsi && burstAnsiHex.length > 0) {
      flushPrimaryBurst();
    }
    burstIsAnsi = false;
    burstBuf += ch;
    if (/\S/.test(ch)) {
      lastDialogueCharTs = Date.now();
    }
    if (typeof priority === "number" && priority > burstPriority) {
      burstPriority = priority;
    }
    schedulePrimaryFlush();
  }

  function pushPrimaryAnsiHex(hexStr, priority) {
    if (!active || RT._disposed || !hexStr) {
      return;
    }
    if (!burstIsAnsi && burstBuf.length > 0) {
      flushPrimaryBurst();
    }
    burstIsAnsi = true;
    burstAnsiHex += hexStr;
    lastDialogueCharTs = Date.now();
    if (typeof priority === "number" && priority > burstPriority) {
      burstPriority = priority;
    }
    schedulePrimaryFlush();
  }

  function inspectTwoFrameCaller(context, returnAddr) {
    const r0 = returnAddr && !returnAddr.isNull() ? returnAddr.toString() : "0x0";
    let r0Mod = null;
    if (returnAddr && !returnAddr.isNull()) {
      try {
        r0Mod = Process.findModuleByAddress(returnAddr);
      } catch (_e) {
        r0Mod = null;
      }
    }
    let fallbackR1 = "";
    let fallbackAddr = null;
    let verifiedR1 = "";
    let verifiedAddr = null;
    if (context) {
      try {
        const frames = Thread.backtrace(context, Backtracer.FUZZY);
        for (let i = 0; i < frames.length && i < 12; i++) {
          const f = frames[i];
          if (!f || f.isNull()) {
            continue;
          }
          const fs = f.toString();
          if (fs === r0) {
            continue;
          }
          const mod = Process.findModuleByAddress(f);
          if (!mod || RT.isSystemModule(mod)) {
            continue;
          }
          if (!fallbackAddr) {
            fallbackR1 = fs;
            fallbackAddr = f;
          }
          // Verify direct `call rel32` (0xE8) whose callee contains returnAddr (`r0`),
          // filtering out stale return addresses left inside -fomit-frame-pointer stack frames.
          if (r0Mod && mod.base.equals(r0Mod.base) && f.compare(mod.base.add(5)) >= 0) {
            try {
              if (f.sub(5).readU8() === 0xe8) {
                const rel = f.sub(4).readS32();
                const callee = f.add(rel);
                if (
                  callee.compare(returnAddr) <= 0 &&
                  returnAddr.sub(callee).compare(ptr(0x1000)) < 0
                ) {
                  verifiedR1 = fs;
                  verifiedAddr = f;
                  break;
                }
              }
            } catch (_e) {
              // Ignore unreadable call-site probes.
            }
          }
        }
      } catch (_e) {
        // Ignore backtrace errors.
      }
    }
    const r1 = verifiedR1 || fallbackR1;
    const parentAddr = verifiedAddr || fallbackAddr;
    return {
      key: r1 ? r0 + "|" + r1 : r0,
      parentAddr: parentAddr,
      verifiedParent: Boolean(verifiedAddr),
    };
  }

  function buildTwoFrameCallerKey(context, returnAddr) {
    return inspectTwoFrameCaller(context, returnAddr).key;
  }

  function peekThreeBytes(ptrVal) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      if (ptrVal.compare(ptr(0x10000)) < 0) {
        return null;
      }
      const b0 = ptrVal.readU8();
      if (b0 === 0) {
        return null;
      }
      let b1 = 0;
      let b2 = 0;
      try {
        b1 = ptrVal.add(1).readU8();
        b2 = ptrVal.add(2).readU8();
      } catch (_e) {
        // End of page after first byte is fine for 1-byte ASCII.
      }
      return { b0: b0, b1: b1, b2: b2 };
    } catch (_e) {
      return null;
    }
  }

  function matchPeekedBytesToCodePoint(peek, uChar) {
    if (!peek) {
      return 0;
    }
    const b0 = peek.b0;
    const b1 = peek.b1;
    const b2 = peek.b2;
    if (uChar < 0x80) {
      return b0 === uChar ? 2 : 0;
    }
    if ((b0 & 0xe0) === 0xc0 && (b1 & 0xc0) === 0x80) {
      const cp2 = ((b0 & 0x1f) << 6) | (b1 & 0x3f);
      if (cp2 === uChar) {
        return 2;
      }
    }
    if ((b0 & 0xf0) === 0xe0 && (b1 & 0xc0) === 0x80 && (b2 & 0xc0) === 0x80) {
      const cp3 = ((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f);
      if (cp3 === uChar) {
        return 2;
      }
    }
    // Shift-JIS / CP932 2-byte character converted to Unicode by ONScripter
    if (((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) && b1 >= 0x40 && b1 !== 0x7f) {
      return 1;
    }
    return 0;
  }

  function decodePendingSpaceFromPeek(peek) {
    if (!peek) {
      return "";
    }
    if (peek.b0 === 0x20) {
      return " ";
    }
    if (peek.b0 === 0x0a) {
      return "\n";
    }
    if (peek.b0 === 0x81 && peek.b1 === 0x40) {
      return "\u3000";
    }
    if (peek.b0 === 0xe3 && peek.b1 === 0x80 && peek.b2 === 0x80) {
      return "\u3000";
    }
    return "";
  }

  function estimateCharByteStep(peek) {
    if (!peek) {
      return 0;
    }
    const b0 = peek.b0;
    const b1 = peek.b1;
    const b2 = peek.b2;
    if (b0 < 0x80) {
      return 1;
    }
    if ((b0 & 0xe0) === 0xc0 && (b1 & 0xc0) === 0x80) {
      return 2;
    }
    if ((b0 & 0xf0) === 0xe0 && (b1 & 0xc0) === 0x80 && (b2 & 0xc0) === 0x80) {
      return 3;
    }
    if ((b0 & 0xf8) === 0xf0 && (b1 & 0xc0) === 0x80 && (b2 & 0xc0) === 0x80) {
      return 4;
    }
    if (((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) && b1 >= 0x40 && b1 !== 0x7f) {
      return 2;
    }
    return 1;
  }

  function detectSkippedWrapSpace(prevPtr, prevStep, curPtr) {
    if (!prevPtr || prevStep <= 0 || !curPtr || curPtr.isNull()) {
      return "";
    }
    try {
      const expected = prevPtr.add(prevStep);
      if (curPtr.compare(expected) <= 0) {
        return "";
      }
      const gap = curPtr.sub(expected).toInt32();
      if (gap < 1 || gap > 3) {
        return "";
      }
      const peek = peekThreeBytes(expected);
      if (!peek) {
        return "";
      }
      if (peek.b0 === 0x20 || peek.b0 === 0x0a || (gap >= 2 && peek.b0 === 0x0d && peek.b1 === 0x0a)) {
        return " ";
      }
      if (gap >= 2 && peek.b0 === 0x81 && peek.b1 === 0x40) {
        return "\u3000";
      }
      if (gap === 3 && peek.b0 === 0xe3 && peek.b1 === 0x80 && peek.b2 === 0x80) {
        return "\u3000";
      }
    } catch (_e) {
      return "";
    }
    return "";
  }

  function findNearestCalledFunctionIa32(mod, targetRva, excludeRva) {
    const meta = RT.parsePeMetadata(mod.base, mod.size);
    if (!meta || meta.isX64 || !meta.sections || meta.sections.length === 0) {
      return -1;
    }
    const winLo = Math.max(0x1000, targetRva - 0x1000);
    const counts = new Map();
    const CHUNK = 256 * 1024;
    for (let s = 0; s < meta.sections.length; s++) {
      const sec = meta.sections[s];
      const lower = sec.name.toLowerCase();
      const isExec = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      if (!isExec || sec.span < 8) {
        continue;
      }
      let off = 0;
      while (off < sec.span) {
        const readLen = Math.min(CHUNK, sec.span - off);
        let ab = null;
        try {
          ab = mod.base.add(sec.rva + off).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const view = new Uint8Array(ab);
          const lim = view.length - 5;
          for (let i = 0; i <= lim; i++) {
            if (view[i] !== 0xe8) {
              continue;
            }
            const rel =
              view[i + 1] | (view[i + 2] << 8) | (view[i + 3] << 16) | (view[i + 4] << 24);
            const dest = sec.rva + off + i + 5 + rel;
            if (dest >= winLo && dest < targetRva && dest !== excludeRva) {
              counts.set(dest, (counts.get(dest) || 0) + 1);
            }
          }
        }
        if (off + readLen >= sec.span) {
          break;
        }
        off += CHUNK - 8;
      }
    }
    let bestMulti = -1;
    let bestSingle = -1;
    for (const [dest, cnt] of counts.entries()) {
      let prevOk = false;
      try {
        const prev = mod.base.add(dest - 1).readU8();
        prevOk =
          prev === 0x90 || prev === 0xcc || prev === 0xc3 || prev === 0xc2 || prev === 0xeb;
      } catch (_e) {
        prevOk = false;
      }
      if (cnt >= 2 && dest > bestMulti) {
        bestMulti = dest;
      }
      if (prevOk && dest > bestSingle) {
        bestSingle = dest;
      }
    }
    return bestMulti > 0 ? bestMulti : bestSingle;
  }

  function isAsciiWordOrPunct(cp) {
    return cp >= 0x21 && cp <= 0x7e;
  }

  function maybeInsertWrapSpace(curX, curY, nextCp) {
    if (curX < 0 || curY < 0) {
      return;
    }
    if (
      lastBurstGlyphY >= 0 &&
      curY > lastBurstGlyphY &&
      curY - lastBurstGlyphY < 200 &&
      curX < lastBurstGlyphX &&
      burstBuf.length > 0 &&
      !/\s$/.test(burstBuf) &&
      isAsciiWordOrPunct(nextCp)
    ) {
      const prevCp = burstBuf.charCodeAt(burstBuf.length - 1);
      if (isAsciiWordOrPunct(prevCp)) {
        pushPrimaryUnicode(" ", 100);
      }
    }
    lastBurstGlyphX = curX;
    lastBurstGlyphY = curY;
  }

  function tryDiscoverOnsDrawChar(parentAddr) {
    if (onsDrawCharDiscoveryDone || !parentAddr || parentAddr.isNull()) {
      return;
    }
    onsDrawCharDiscoveryDone = true;
    let mod = null;
    try {
      mod = Process.findModuleByAddress(parentAddr);
    } catch (_e) {
      mod = null;
    }
    if (!mod || !mod.base || RT.isSystemModule(mod)) {
      return;
    }
    const parentRva = parentAddr.sub(mod.base).toUInt32();
    if (parentRva < 0x1000 || parentRva >= mod.size) {
      return;
    }

    let drawGlyphRva = -1;
    try {
      if (parentAddr.sub(5).readU8() === 0xe8) {
        drawGlyphRva = (parentRva + parentAddr.sub(4).readS32()) >>> 0;
      }
    } catch (_e) {
      drawGlyphRva = -1;
    }

    let beginRva = -1;
    if (Process.arch === "x64") {
      beginRva = RT.resolveX64PdataBeginRva(mod.base, mod.size, parentRva);
    } else if (Process.arch === "ia32") {
      beginRva = findNearestCalledFunctionIa32(mod, parentRva, drawGlyphRva);
    }
    if (beginRva <= 0 || beginRva >= parentRva) {
      return;
    }

    if (drawGlyphRva > 0 && drawGlyphRva < mod.size) {
      attachUnique(mod.base.add(drawGlyphRva), {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          const st = threadDrawState.get(this.threadId);
          if (!st || st.onsDrawCharDepth <= 0 || st.onsDrawCharEmitted) {
            return;
          }
          try {
            const xyPtr = args[4];
            if (!xyPtr || xyPtr.isNull() || xyPtr.compare(ptr(0x10000)) < 0) {
              return;
            }
            const x = xyPtr.readS32();
            const y = xyPtr.add(4).readS32();
            if (x < 0 || x >= 4096 || y < 0 || y >= 4096) {
              return;
            }
            if (!onsXyVerified) {
              if (onsLastProbeY === y && x > onsLastProbeX && x - onsLastProbeX < 160) {
                onsXyVerified = true;
              }
              onsLastProbeX = x;
              onsLastProbeY = y;
            }
            if (onsXyVerified) {
              st.onsCurX = x;
              st.onsCurY = y;
            }
          } catch (_e) {
            // Ignore non-pointer xy args on differing builds.
          }
        },
      });
    }

    const drawCharAddr = mod.base.add(beginRva);
    attachUnique(drawCharAddr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        const st = getThreadState(this.threadId);
        st.onsDrawCharDepth += 1;
        st.onsDrawCharEmitted = false;
        st.onsDrawCharPendingSpace = "";
        st.onsCurX = -1;
        st.onsCurY = -1;
        if (onsTextArgVerified >= 0) {
          const sPtr = args[onsTextArgVerified];
          const peek = peekThreeBytes(sPtr);
          if (
            !nativeMethodHasFired &&
            burstBuf.length > 0 &&
            !/\s$/.test(burstBuf)
          ) {
            const skippedSpace = detectSkippedWrapSpace(st.onsLastTextPtr, st.onsLastTextStep, sPtr);
            if (skippedSpace.length > 0) {
              pushPrimaryUnicode(skippedSpace, 100);
            }
          }
          st.onsDrawCharPendingSpace = decodePendingSpaceFromPeek(peek);
          st.onsLastTextPtr = sPtr && !sPtr.isNull() ? sPtr : null;
          st.onsLastTextStep = estimateCharByteStep(peek);
        } else if (onsProbeAttempts < 24) {
          st.onsProbeArg0 = peekThreeBytes(args[0]);
          st.onsProbeArg1 = peekThreeBytes(args[1]);
        }
      },
      onLeave(_retval) {
        const st = threadDrawState.get(this.threadId);
        if (!st) {
          return;
        }
        if (
          active &&
          !RT._disposed &&
          !nativeMethodHasFired &&
          onsTextArgVerified >= 0 &&
          !st.onsDrawCharEmitted &&
          st.onsDrawCharPendingSpace.length > 0 &&
          (burstBuf.length > 0 || Date.now() - lastDialogueCharTs < SPACE_CONTINUATION_MS)
        ) {
          pushPrimaryUnicode(st.onsDrawCharPendingSpace, 100);
        }
        st.onsDrawCharDepth = Math.max(0, st.onsDrawCharDepth - 1);
        st.onsDrawCharPendingSpace = "";
        st.onsProbeArg0 = null;
        st.onsProbeArg1 = null;
      },
    });
  }

  function isShadowTwinCall(codeKey, callerKey) {
    const now = Date.now();
    if (
      lastTwinGlyph &&
      lastTwinGlyph.code === codeKey &&
      lastTwinGlyph.caller !== callerKey &&
      now - lastTwinGlyph.ts < SHADOW_TWIN_WINDOW_MS &&
      !lastTwinGlyph.twinSkipped
    ) {
      lastTwinGlyph.twinSkipped = true;
      lastTwinGlyph.ts = now;
      return true;
    }
    lastTwinGlyph = {
      code: codeKey,
      caller: callerKey,
      ts: now,
      twinSkipped: false,
    };
    return false;
  }

  function emitCompleteString(stream, label, text, rawHex, encoding, autoSelect, priority) {
    if (!active || RT._disposed) {
      return;
    }
    const key = stream + "|" + (text !== null ? "T:" + text : "H:" + rawHex);
    const now = Date.now();
    const prevTs = recentStrings.get(key);
    if (prevTs !== undefined && now - prevTs < REDRAW_DEDUP_WINDOW_MS) {
      recentStrings.set(key, now);
      return;
    }
    if (recentStrings.size > 256) {
      recentStrings.clear();
    }
    recentStrings.set(key, now);

    const opts = {
      stream: stream,
      hook: HOOK_NAME,
      label: label,
      encoding: encoding || "utf-8",
      flushMs: STRING_FLUSH_MS,
      autoSelect: Boolean(autoSelect),
      priority: priority,
    };
    if (text !== null) {
      opts.text = text;
    } else {
      opts.rawHex = rawHex;
    }
    RT.emit(opts);
  }

  function readCStringBytes(ptrVal, maxBytes) {
    if (!ptrVal || ptrVal.isNull()) {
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

  function decodeFirstCharFromPtr(ptrVal) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      const b0 = ptrVal.readU8();
      if (b0 === 0 || b0 === 0x7e /* ~ style tag */ || b0 === 0x5e /* ^ */) {
        return null;
      }
      if (b0 < 0x80) {
        if (b0 === 0x0a) {
          return { text: "\n", rawHex: null };
        }
        if (b0 >= 0x20 && b0 !== 0x7f) {
          return { text: String.fromCharCode(b0), rawHex: null };
        }
        return null;
      }
      if ((b0 & 0xe0) === 0xc0) {
        const b1 = ptrVal.add(1).readU8();
        if ((b1 & 0xc0) === 0x80) {
          const cp = ((b0 & 0x1f) << 6) | (b1 & 0x3f);
          if (isValidCodePoint(cp)) {
            return { text: String.fromCodePoint(cp), rawHex: null };
          }
        }
      } else if ((b0 & 0xf0) === 0xe0) {
        const b1 = ptrVal.add(1).readU8();
        const b2 = ptrVal.add(2).readU8();
        if ((b1 & 0xc0) === 0x80 && (b2 & 0xc0) === 0x80) {
          const cp = ((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f);
          if (isValidCodePoint(cp)) {
            return { text: String.fromCodePoint(cp), rawHex: null };
          }
        }
      } else if ((b0 & 0xf8) === 0xf0) {
        const b1 = ptrVal.add(1).readU8();
        const b2 = ptrVal.add(2).readU8();
        const b3 = ptrVal.add(3).readU8();
        if ((b1 & 0xc0) === 0x80 && (b2 & 0xc0) === 0x80 && (b3 & 0xc0) === 0x80) {
          const cp =
            ((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f);
          if (isValidCodePoint(cp)) {
            return { text: String.fromCodePoint(cp), rawHex: null };
          }
        }
      }
      // Fallback: Shift-JIS / CP932 2-byte character
      if ((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) {
        const b1 = ptrVal.add(1).readU8();
        if (b1 >= 0x40 && b1 !== 0x7f) {
          return { text: null, rawHex: byteToHex(b0) + byteToHex(b1) };
        }
      }
    } catch (_e) {
      return null;
    }
    return null;
  }

  function attachUnique(target, callbacks, claimExport) {
    if (!target || target.isNull()) {
      return false;
    }
    const key = target.toString();
    if (attachedAddrs.has(key)) {
      return false;
    }
    try {
      if (claimExport && typeof RT.claimAddress === "function") {
        RT.claimAddress(target);
      }
      Interceptor.attach(target, callbacks);
      attachedAddrs.add(key);
      return true;
    } catch (_e) {
      return false;
    }
  }

  function hookTtfGlyphMetrics(target, is32) {
    return attachUnique(
      target,
      {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          if (typeof RT.claimInvocation === "function") {
            RT.claimInvocation(this);
          }
          if (nativeMethodHasFired) {
            return;
          }
          try {
            const uChar = is32 ? args[1].toUInt32() : args[1].toUInt32() & 0xffff;
            if (!isValidCodePoint(uChar)) {
              return;
            }
            const st = threadDrawState.get(this.threadId);
            if (st && st.onsDrawCharDepth > 0) {
              if (onsTextArgVerified < 0 && onsProbeAttempts < 24) {
                onsProbeAttempts += 1;
                const m0 = matchPeekedBytesToCodePoint(st.onsProbeArg0, uChar);
                const m1 = matchPeekedBytesToCodePoint(st.onsProbeArg1, uChar);
                if (m0 === 2 && m1 < 2) {
                  onsTextArgVerified = 0;
                } else if (m1 === 2 && m0 < 2) {
                  onsTextArgVerified = 1;
                } else if (m0 === 1 && m1 === 0) {
                  onsProbeSjisMatches[0] += 1;
                  if (onsProbeSjisMatches[0] >= 2) {
                    onsTextArgVerified = 0;
                  }
                } else if (m1 === 1 && m0 === 0) {
                  onsProbeSjisMatches[1] += 1;
                  if (onsProbeSjisMatches[1] >= 2) {
                    onsTextArgVerified = 1;
                  }
                }
              }
              if (st.onsDrawCharEmitted) {
                return;
              }
              st.onsDrawCharEmitted = true;
              metricsHasFired = true;
              if (onsXyVerified && st.onsCurX >= 0 && st.onsCurY >= 0) {
                maybeInsertWrapSpace(st.onsCurX, st.onsCurY, uChar);
              }
              pushPrimaryUnicode(String.fromCodePoint(uChar), 100);
              return;
            }
            const callerInfo = inspectTwoFrameCaller(this.context, this.returnAddress);
            if (!onsDrawCharDiscoveryDone && callerInfo.verifiedParent && callerInfo.parentAddr) {
              tryDiscoverOnsDrawChar(callerInfo.parentAddr);
            }
            if (isShadowTwinCall("M:" + uChar, callerInfo.key)) {
              return;
            }
            metricsHasFired = true;
            pushPrimaryUnicode(String.fromCodePoint(uChar), 100);
          } catch (_e) {
            // Never disrupt target render thread.
          }
        },
        onLeave(_retval) {
          if (typeof RT.releaseInvocation === "function") {
            RT.releaseInvocation(this);
          }
        },
      },
      true
    );
  }

  function hookFontGlyphFallback(target, is16) {
    return attachUnique(
      target,
      {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          if (typeof RT.claimInvocation === "function") {
            RT.claimInvocation(this);
          }
          if (nativeMethodHasFired || metricsHasFired || renderStringHasFired) {
            return;
          }
          try {
            const uChar = is16 ? args[1].toUInt32() & 0xffff : args[1].toUInt32();
            if (!isValidCodePoint(uChar)) {
              return;
            }
            const callerKey = buildTwoFrameCallerKey(this.context, this.returnAddress);
            if (isShadowTwinCall("G:" + uChar, callerKey)) {
              return;
            }
            fontGlyphHasFired = true;
            pushPrimaryUnicode(String.fromCodePoint(uChar), 98);
          } catch (_e) {
            // Ignore glyph read failures.
          }
        },
        onLeave(_retval) {
          if (typeof RT.releaseInvocation === "function") {
            RT.releaseInvocation(this);
          }
        },
      },
      true
    );
  }

  function hookTtfStringApi(target, mode) {
    return attachUnique(
      target,
      {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          if (typeof RT.claimInvocation === "function") {
            RT.claimInvocation(this);
          }
          if (nativeMethodHasFired || metricsHasFired) {
            return;
          }
          try {
            const strPtr = args[1];
            if (!strPtr || strPtr.isNull()) {
              return;
            }
            const callerKey = buildTwoFrameCallerKey(this.context, this.returnAddress);
            if (mode === "utf16") {
              const txt = strPtr.readUtf16String();
              if (!txt || !/\S/.test(txt)) {
                return;
              }
              if (isShadowTwinCall("S16:" + txt, callerKey)) {
                return;
              }
              renderStringHasFired = true;
              if (txt.length === 1) {
                pushPrimaryUnicode(txt, 100);
              } else {
                emitCompleteString(PRIMARY_STREAM, PRIMARY_LABEL, txt, null, "utf-16-le", true, 100);
              }
            } else if (mode === "utf8") {
              const txt = strPtr.readUtf8String();
              if (!txt || !/\S/.test(txt)) {
                return;
              }
              if (isShadowTwinCall("S8:" + txt, callerKey)) {
                return;
              }
              renderStringHasFired = true;
              if (txt.length === 1) {
                pushPrimaryUnicode(txt, 100);
              } else {
                emitCompleteString(PRIMARY_STREAM, PRIMARY_LABEL, txt, null, "utf-8", true, 100);
              }
            } else {
              const bytes = readCStringBytes(strPtr, MAX_SCAN_BYTES);
              if (!bytes || bytes.length === 0) {
                return;
              }
              const hex = RT.bytesToHex(bytes);
              if (!hex || isShadowTwinCall("SA:" + hex, callerKey)) {
                return;
              }
              renderStringHasFired = true;
              emitCompleteString(PRIMARY_STREAM, PRIMARY_LABEL, null, hex, "auto", true, 100);
            }
          } catch (_e) {
            // Ignore malformed text pointers.
          }
        },
        onLeave(_retval) {
          if (typeof RT.releaseInvocation === "function") {
            RT.releaseInvocation(this);
          }
        },
      },
      true
    );
  }

  // Path A: COFF symbol-assisted Ponscripter / ONScripter native method hooks
  function installEngineSymbols(symbols) {
    if (!active || RT._disposed || !symbols || typeof symbols !== "object") {
      return 0;
    }
    let symBase = mainBase;
    if (typeof symbols.moduleName === "string" && symbols.moduleName.length > 0) {
      const targetMod = RT.findModule(symbols.moduleName);
      if (targetMod && targetMod.base) {
        symBase = targetMod.base;
      }
    }
    if (!symBase) {
      return 0;
    }
    let installed = 0;

    const pDrawCharRva = typeof symbols.ponscripter_draw_char === "number" ? symbols.ponscripter_draw_char : 0;
    const pDrawGlyphRva = typeof symbols.ponscripter_draw_glyph === "number" ? symbols.ponscripter_draw_glyph : 0;
    const pDrawStringRva = typeof symbols.ponscripter_draw_string === "number" ? symbols.ponscripter_draw_string : 0;

    if (pDrawCharRva > 0 && pDrawGlyphRva > 0) {
      const charAddr = symBase.add(pDrawCharRva);
      const glyphAddr = symBase.add(pDrawGlyphRva);
      const okChar = attachUnique(charAddr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          const st = getThreadState(this.threadId);
          st.drawCharDepth += 1;
          st.drawCharEmitted = false;
          st.drawCharPendingSpace = "";
          try {
            const sPtr = args[0];
            if (sPtr && !sPtr.isNull()) {
              const peek = peekThreeBytes(sPtr);
              if (
                st.drawStringDepth === 0 &&
                burstBuf.length > 0 &&
                !/\s$/.test(burstBuf)
              ) {
                const skippedSpace = detectSkippedWrapSpace(st.pnsLastTextPtr, st.pnsLastTextStep, sPtr);
                if (skippedSpace.length > 0) {
                  pushPrimaryUnicode(skippedSpace, 100);
                }
              }
              st.drawCharPendingSpace = decodePendingSpaceFromPeek(peek);
              st.pnsLastTextPtr = sPtr;
              st.pnsLastTextStep = estimateCharByteStep(peek);
            }
          } catch (_e) {
            st.drawCharPendingSpace = "";
          }
        },
        onLeave(_retval) {
          const st = threadDrawState.get(this.threadId);
          if (!st) {
            return;
          }
          if (
            active &&
            !RT._disposed &&
            !st.drawCharEmitted &&
            st.drawStringDepth === 0 &&
            st.drawCharPendingSpace.length > 0 &&
            (burstBuf.length > 0 || Date.now() - lastDialogueCharTs < SPACE_CONTINUATION_MS)
          ) {
            pushPrimaryUnicode(st.drawCharPendingSpace, 100);
          }
          st.drawCharDepth = Math.max(0, st.drawCharDepth - 1);
          st.drawCharPendingSpace = "";
        },
      });
      const okGlyph = attachUnique(glyphAddr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          const st = threadDrawState.get(this.threadId);
          if (!st || st.drawCharDepth <= 0 || st.drawStringDepth > 0 || st.drawCharEmitted) {
            return;
          }
          try {
            // PonscripterLabel::drawGlyph(dst_surface, fi, color, Uint16 text, float x, int y, ...) -> args[3..5]
            const uChar = args[3].toUInt32() & 0xffff;
            if (!isValidCodePoint(uChar)) {
              return;
            }
            try {
              const xBits = args[4].toUInt32();
              const yVal = args[5].toInt32();
              if (xBits < 0x45800000 && yVal >= 0 && yVal < 4096) {
                if (!pnsXyVerified) {
                  if (pnsLastProbeY === yVal && xBits > pnsLastProbeX) {
                    pnsXyVerified = true;
                  }
                  pnsLastProbeX = xBits;
                  pnsLastProbeY = yVal;
                }
                if (pnsXyVerified) {
                  maybeInsertWrapSpace(xBits, yVal, uChar);
                }
              }
            } catch (_e) {
              // Ignore optional float/int coordinate reads.
            }
            st.drawCharEmitted = true;
            nativeMethodHasFired = true;
            pushPrimaryUnicode(String.fromCodePoint(uChar), 100);
          } catch (_e) {
            // Ignore glyph read errors.
          }
        },
      });
      if (okChar) installed += 1;
      if (okGlyph) installed += 1;
    } else if (pDrawCharRva > 0) {
      const charAddr = symBase.add(pDrawCharRva);
      if (
        attachUnique(charAddr, {
          onEnter(args) {
            if (!active || RT._disposed) {
              return;
            }
            const decoded = decodeFirstCharFromPtr(args[0]);
            if (!decoded) {
              return;
            }
            nativeMethodHasFired = true;
            if (decoded.text !== null) {
              pushPrimaryUnicode(decoded.text, 100);
            } else if (decoded.rawHex !== null) {
              pushPrimaryAnsiHex(decoded.rawHex, 100);
            }
          },
        })
      ) {
        installed += 1;
      }
    }

    if (pDrawStringRva > 0) {
      const strAddr = symBase.add(pDrawStringRva);
      if (
        attachUnique(strAddr, {
          onEnter(args) {
            if (!active || RT._disposed) {
              return;
            }
            const st = getThreadState(this.threadId);
            st.drawStringDepth += 1;
            try {
              const sPtr = args[0];
              if (!sPtr || sPtr.isNull()) {
                return;
              }
              const bytes = readCStringBytes(sPtr, MAX_SCAN_BYTES);
              if (!bytes || bytes.length === 0) {
                return;
              }
              const hex = RT.bytesToHex(bytes);
              if (hex) {
                emitCompleteString(STRING_STREAM, STRING_LABEL, null, hex, "auto", false, 80);
              }
            } catch (_e) {
              // Ignore string sprite read errors.
            }
          },
          onLeave(_retval) {
            const st = threadDrawState.get(this.threadId);
            if (st) {
              st.drawStringDepth = Math.max(0, st.drawStringDepth - 1);
            }
          },
        })
      ) {
        installed += 1;
      }
    }

    const oDrawCharRva = typeof symbols.onscripter_draw_char === "number" ? symbols.onscripter_draw_char : 0;
    if (oDrawCharRva > 0 && installed === 0) {
      const addr = symBase.add(oDrawCharRva);
      if (
        attachUnique(addr, {
          onEnter(args) {
            if (!active || RT._disposed) {
              return;
            }
            const decoded = decodeFirstCharFromPtr(args[0]);
            if (!decoded) {
              return;
            }
            nativeMethodHasFired = true;
            if (decoded.text !== null) {
              pushPrimaryUnicode(decoded.text, 100);
            } else if (decoded.rawHex !== null) {
              pushPrimaryAnsiHex(decoded.rawHex, 100);
            }
          },
        })
      ) {
        installed += 1;
      }
    }

    const ttfMetricsRva = typeof symbols.ttf_glyph_metrics === "number" ? symbols.ttf_glyph_metrics : 0;
    if (ttfMetricsRva > 0) {
      if (hookTtfGlyphMetrics(symBase.add(ttfMetricsRva), false)) {
        installed += 1;
      }
    }

    const ftLoadCharRva = typeof symbols.ft_load_char === "number" ? symbols.ft_load_char : 0;
    if (ftLoadCharRva > 0) {
      if (hookFontGlyphFallback(symBase.add(ftLoadCharRva), false)) {
        installed += 1;
      }
    }

    return installed;
  }

  RT.applyEngineSymbols = installEngineSymbols;

  // Path B: Exported SDL_ttf & FreeType APIs across loaded non-system modules (including static .exe exports)
  const TTF_UTF8_APIS = [
    "TTF_RenderUTF8_Solid",
    "TTF_RenderUTF8_Shaded",
    "TTF_RenderUTF8_Blended",
    "TTF_RenderUTF8_Blended_Wrapped",
    "TTF_RenderUTF8_LCD",
    "TTF_RenderUTF8_LCD_Wrapped",
  ];
  const TTF_UNICODE_APIS = [
    "TTF_RenderUNICODE_Solid",
    "TTF_RenderUNICODE_Shaded",
    "TTF_RenderUNICODE_Blended",
    "TTF_RenderUNICODE_Blended_Wrapped",
    "TTF_RenderUNICODE_LCD",
    "TTF_RenderUNICODE_LCD_Wrapped",
  ];
  const TTF_TEXT_APIS = [
    "TTF_RenderText_Solid",
    "TTF_RenderText_Shaded",
    "TTF_RenderText_Blended",
    "TTF_RenderText_Blended_Wrapped",
    "TTF_RenderText_LCD",
    "TTF_RenderText_LCD_Wrapped",
  ];
  const TTF_GLYPH16_APIS = [
    "TTF_RenderGlyph_Solid",
    "TTF_RenderGlyph_Shaded",
    "TTF_RenderGlyph_Blended",
    "TTF_RenderGlyph_LCD",
  ];
  const TTF_GLYPH32_APIS = [
    "TTF_RenderGlyph32_Solid",
    "TTF_RenderGlyph32_Shaded",
    "TTF_RenderGlyph32_Blended",
    "TTF_RenderGlyph32_LCD",
  ];

  for (let i = 0; i < modules.length; i++) {
    const mod = modules[i];
    if (!mod || typeof mod.name !== "string" || /frida/i.test(mod.name) || RT.isSystemModule(mod)) {
      continue;
    }

    const metrics16 = RT.findExport(mod.name, "TTF_GlyphMetrics");
    if (metrics16 && !metrics16.isNull()) {
      hookTtfGlyphMetrics(metrics16, false);
    }
    const metrics32 = RT.findExport(mod.name, "TTF_GlyphMetrics32");
    if (metrics32 && !metrics32.isNull()) {
      hookTtfGlyphMetrics(metrics32, true);
    }

    for (let k = 0; k < TTF_UTF8_APIS.length; k++) {
      const target = RT.findExport(mod.name, TTF_UTF8_APIS[k]);
      if (target && !target.isNull()) {
        hookTtfStringApi(target, "utf8");
      }
    }
    for (let k = 0; k < TTF_UNICODE_APIS.length; k++) {
      const target = RT.findExport(mod.name, TTF_UNICODE_APIS[k]);
      if (target && !target.isNull()) {
        hookTtfStringApi(target, "utf16");
      }
    }
    for (let k = 0; k < TTF_TEXT_APIS.length; k++) {
      const target = RT.findExport(mod.name, TTF_TEXT_APIS[k]);
      if (target && !target.isNull()) {
        hookTtfStringApi(target, "auto");
      }
    }
    for (let k = 0; k < TTF_GLYPH16_APIS.length; k++) {
      const target = RT.findExport(mod.name, TTF_GLYPH16_APIS[k]);
      if (target && !target.isNull()) {
        hookFontGlyphFallback(target, true);
      }
    }
    for (let k = 0; k < TTF_GLYPH32_APIS.length; k++) {
      const target = RT.findExport(mod.name, TTF_GLYPH32_APIS[k]);
      if (target && !target.isNull()) {
        hookFontGlyphFallback(target, false);
      }
    }
    const ftLoadChar = RT.findExport(mod.name, "FT_Load_Char");
    if (ftLoadChar && !ftLoadChar.isNull()) {
      hookFontGlyphFallback(ftLoadChar, false);
    }
  }

  // Path C: Scoped Win32 GDI fallback for original closed-source NScripter (nscr.exe)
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
    if (context) {
      try {
        const frames = Thread.backtrace(context, Backtracer.FUZZY);
        for (let i = 0; i < frames.length && i < 6; i++) {
          const f = frames[i];
          if (isInMainExe(f)) {
            return true;
          }
          if (f && !f.isNull()) {
            const mod = Process.findModuleByAddress(f);
            if (mod && !RT.isSystemModule(mod)) {
              return false;
            }
          }
        }
      } catch (_e) {
        return false;
      }
    }
    return false;
  }

  function hasHigherPathFired() {
    return nativeMethodHasFired || metricsHasFired || renderStringHasFired || fontGlyphHasFired;
  }

  function hookGdiApi(apiName, onMainCall) {
    const target = RT.findExport("gdi32full.dll", apiName) || RT.findExport("gdi32.dll", apiName);
    if (!target || target.isNull()) {
      return;
    }
    attachUnique(target, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        if (!isCallerMainExe(this.context, this.returnAddress)) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
        }
        if (hasHigherPathFired()) {
          return;
        }
        try {
          onMainCall(this, args);
        } catch (_e) {
          // Ignore GDI argument errors.
        }
      },
      onLeave(_retval) {
        if (typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
      },
    });
  }

  hookGdiApi("GetGlyphOutlineA", function (inv, args) {
    const uChar = args[1].toUInt32() & 0xffff;
    const fuFormat = args[2].toUInt32();
    if ((fuFormat & GGO_GLYPH_INDEX) !== 0 || (fuFormat & GGO_FORMAT_MASK) === 0) {
      return;
    }
    const isSpace = uChar === 0x20 || uChar === 0xa0 || uChar === 0x8140;
    if (!isSpace) {
      const cjBuffer = args[4].toUInt32();
      const pvBuffer = args[5];
      if (cjBuffer === 0 || !pvBuffer || pvBuffer.isNull()) {
        return;
      }
    }
    const byteLen = isValidAnsiGlyph(uChar);
    if (byteLen <= 0) {
      return;
    }
    const callerKey = buildTwoFrameCallerKey(inv.context, inv.returnAddress);
    if (isShadowTwinCall("GA:" + uChar, callerKey)) {
      return;
    }
    const hex =
      byteLen === 2
        ? byteToHex((uChar >>> 8) & 0xff) + byteToHex(uChar & 0xff)
        : byteToHex(uChar & 0xff);
    pushPrimaryAnsiHex(hex, 95);
  });

  hookGdiApi("GetGlyphOutlineW", function (inv, args) {
    const uChar = args[1].toUInt32();
    const fuFormat = args[2].toUInt32();
    if ((fuFormat & GGO_GLYPH_INDEX) !== 0 || (fuFormat & GGO_FORMAT_MASK) === 0) {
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
    if (!isValidCodePoint(uChar)) {
      return;
    }
    const callerKey = buildTwoFrameCallerKey(inv.context, inv.returnAddress);
    if (isShadowTwinCall("GW:" + uChar, callerKey)) {
      return;
    }
    pushPrimaryUnicode(String.fromCodePoint(uChar), 95);
  });

  hookGdiApi("TextOutA", function (inv, args) {
    const count = args[4].toInt32();
    if (count <= 0 || count > MAX_SCAN_BYTES || !args[3] || args[3].isNull()) {
      return;
    }
    const rawBuf = args[3].readByteArray(count);
    const hex = RT.bytesToHex(rawBuf);
    if (!hex) {
      return;
    }
    const callerKey = buildTwoFrameCallerKey(inv.context, inv.returnAddress);
    if (isShadowTwinCall("TA:" + hex, callerKey)) {
      return;
    }
    if (count <= 2) {
      pushPrimaryAnsiHex(hex, 95);
    } else {
      emitCompleteString(PRIMARY_STREAM, PRIMARY_LABEL, null, hex, "cp932", true, 95);
    }
  });

  hookGdiApi("TextOutW", function (inv, args) {
    const count = args[4].toInt32();
    if (count <= 0 || count > MAX_SCAN_BYTES || !args[3] || args[3].isNull()) {
      return;
    }
    const text = args[3].readUtf16String(count);
    if (!text || !/\S/.test(text)) {
      return;
    }
    const callerKey = buildTwoFrameCallerKey(inv.context, inv.returnAddress);
    if (isShadowTwinCall("TW:" + text, callerKey)) {
      return;
    }
    if (count === 1) {
      pushPrimaryUnicode(text, 95);
    } else {
      emitCompleteString(PRIMARY_STREAM, PRIMARY_LABEL, text, null, "utf-16-le", true, 95);
    }
  });
})();
