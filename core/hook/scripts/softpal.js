(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const PRIMARY_STREAM = "softpal:text";
  const SPRITE_STREAM = "softpal:sprite";
  const HOOK_NAME = "Softpal";
  const PRIMARY_LABEL = "Softpal · Lời thoại (softpal:text)";
  const SPRITE_LABEL = "Softpal · Chuỗi giao diện (softpal:sprite)";

  const SURFACE_COALESCE_MS = 135;
  const TEXT_FLUSH_MS = 10;
  const SPRITE_FLUSH_MS = 25;
  const SPEAKER_EXPIRE_MS = 1200;
  const REDRAW_DEDUP_WINDOW_MS = 650;
  const MAX_SCAN_BYTES = 2048;

  let active = true;
  let palAttached = false;
  let getFontSizeFn = null;
  let fallbackFontSize = 0;
  let mainFontSize = 0;
  let maxSurfaceHeight = 0;

  let activeSurfaceKey = "";
  let pendingSpeaker = null;
  let lastCommittedKey = "";
  let lastCommittedTs = 0;

  const attachedAddrs = new Set();
  const threadState = new Map();
  const surfaces = new Map();
  const recentSprites = new Map();

  function clearAllSurfaces() {
    for (const s of surfaces.values()) {
      if (s.timer !== null) {
        clearTimeout(s.timer);
        s.timer = null;
      }
    }
    surfaces.clear();
    activeSurfaceKey = "";
  }

  RT.registerCleanup(function () {
    active = false;
    clearAllSurfaces();
    pendingSpeaker = null;
    getFontSizeFn = null;
    attachedAddrs.clear();
    threadState.clear();
    recentSprites.clear();
  });

  function getThreadState(tid) {
    let st = threadState.get(tid);
    if (!st) {
      st = {
        drawDepth: 0,
        createTextDepth: 0,
      };
      threadState.set(tid, st);
    }
    return st;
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

  function hasNonWhitespaceCp932(bytes) {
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
      if (b >= 0x21) {
        return true;
      }
    }
    return false;
  }

  function looksLikeCp932SpeakerBytes(bytes) {
    if (!bytes || bytes.length === 0 || bytes.length > 48) {
      return false;
    }
    if (!hasNonWhitespaceCp932(bytes)) {
      return false;
    }
    // Skip leading ASCII or fullwidth spaces
    let idx = 0;
    while (idx < bytes.length) {
      const b = bytes[idx];
      if (b === 0x20 || b === 0x09) {
        idx += 1;
      } else if (b === 0x81 && idx + 1 < bytes.length && bytes[idx + 1] === 0x40) {
        idx += 2;
      } else {
        break;
      }
    }
    if (idx >= bytes.length) {
      return false;
    }
    const b0 = bytes[idx];
    const b1 = idx + 1 < bytes.length ? bytes[idx + 1] : 0;
    // Reject dialogue opening quotes: ASCII " ( ' or Shift-JIS 「(81 75) 『(81 77) （(81 69)
    if (b0 === 0x22 || b0 === 0x27 || b0 === 0x28) {
      return false;
    }
    if (b0 === 0x81 && (b1 === 0x75 || b1 === 0x77 || b1 === 0x69)) {
      return false;
    }
    // Reject strings containing sentence-ending punctuation or quotes
    for (let i = idx; i < bytes.length; i++) {
      const c0 = bytes[i];
      if (c0 === 0x0a || c0 === 0x0d || c0 === 0x21 || c0 === 0x3f) {
        return false;
      }
      if ((c0 >= 0x81 && c0 <= 0x9f) || (c0 >= 0xe0 && c0 <= 0xfc)) {
        const c1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
        if (c0 === 0x81 && (c1 === 0x42 || c1 === 0x48 || c1 === 0x49 || c1 === 0x75 || c1 === 0x76 || c1 === 0x77 || c1 === 0x78)) {
          return false;
        }
        i += 1;
      }
    }
    return true;
  }

  function readCurrentFontSize() {
    if (getFontSizeFn) {
      try {
        const sz = getFontSizeFn() & 0xffff;
        if (sz > 0 && sz < 256) {
          return sz;
        }
      } catch (_e) {
        // Fall through to tracked setter size.
      }
    }
    return fallbackFontSize;
  }

  function flushSurface(surfaceKey) {
    const surf = surfaces.get(surfaceKey);
    if (!surf) {
      return;
    }
    if (surf.timer !== null) {
      clearTimeout(surf.timer);
      surf.timer = null;
    }
    const bytes = surf.bytes;
    const bufH = surf.bufH;
    surf.bytes = [];
    if (activeSurfaceKey === surfaceKey) {
      activeSurfaceKey = "";
    }

    if (!active || RT._disposed || bytes.length === 0 || !hasNonWhitespaceCp932(bytes)) {
      return;
    }

    const hexPayload = RT.bytesToHex(bytes);
    if (!hexPayload) {
      return;
    }

    const now = Date.now();
    // Classify short single-row nameplate buffers (e.g. 1024x64 vs 1024x256 dialogue box)
    const isShortNameplateSurface =
      maxSurfaceHeight >= 96 &&
      bufH > 0 &&
      bufH <= 80 &&
      bufH <= Math.floor(maxSurfaceHeight * 0.65);

    if (isShortNameplateSurface && looksLikeCp932SpeakerBytes(bytes)) {
      pendingSpeaker = {
        hex: hexPayload,
        ts: now,
      };
      return;
    }

    let speakerHex = "";
    if (pendingSpeaker !== null) {
      if (now - pendingSpeaker.ts < SPEAKER_EXPIRE_MS && pendingSpeaker.hex !== hexPayload) {
        speakerHex = pendingSpeaker.hex;
      }
      pendingSpeaker = null;
    }

    const dedupKey = speakerHex + "|" + hexPayload;
    if (
      hexPayload.length >= 6 &&
      dedupKey === lastCommittedKey &&
      now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS
    ) {
      lastCommittedTs = now;
      return;
    }
    if (hexPayload.length >= 6) {
      lastCommittedKey = dedupKey;
      lastCommittedTs = now;
    }

    const emitOpts = {
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      rawHex: hexPayload,
      encoding: "cp932",
      flushMs: TEXT_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    };
    if (speakerHex.length > 0) {
      emitOpts.speakerHex = speakerHex;
    }
    RT.emit(emitOpts);
  }

  function pushSurfaceBytes(surfaceKey, bytes, bufW, bufH) {
    if (!active || RT._disposed || !bytes || bytes.length === 0) {
      return;
    }
    if (bufH > 0 && bufH <= 2048 && bufH > maxSurfaceHeight) {
      maxSurfaceHeight = bufH;
    }

    // Flush any previously active surface immediately so speaker nameplates settle
    // before the dialogue box starts accumulating on its own surface.
    if (activeSurfaceKey && activeSurfaceKey !== surfaceKey) {
      flushSurface(activeSurfaceKey);
    }

    let surf = surfaces.get(surfaceKey);
    if (!surf) {
      if (surfaces.size >= 32) {
        clearAllSurfaces();
      }
      surf = {
        key: surfaceKey,
        bytes: [],
        bufW: bufW,
        bufH: bufH,
        timer: null,
      };
      surfaces.set(surfaceKey, surf);
    } else {
      if (bufW > 0) surf.bufW = bufW;
      if (bufH > 0) surf.bufH = bufH;
    }

    for (let i = 0; i < bytes.length; i++) {
      surf.bytes.push(bytes[i]);
    }
    activeSurfaceKey = surfaceKey;

    if (surf.timer !== null) {
      clearTimeout(surf.timer);
    }
    surf.timer = setTimeout(function () {
      flushSurface(surfaceKey);
    }, SURFACE_COALESCE_MS);
  }

  function emitSpriteText(bytes) {
    if (!active || RT._disposed || !bytes || !hasNonWhitespaceCp932(bytes)) {
      return;
    }
    const hexPayload = RT.bytesToHex(bytes);
    if (!hexPayload) {
      return;
    }
    const now = Date.now();
    const prevTs = recentSprites.get(hexPayload);
    if (prevTs !== undefined && now - prevTs < REDRAW_DEDUP_WINDOW_MS) {
      recentSprites.set(hexPayload, now);
      return;
    }
    if (recentSprites.size > 128) {
      recentSprites.clear();
    }
    recentSprites.set(hexPayload, now);

    RT.emit({
      stream: SPRITE_STREAM,
      hook: HOOK_NAME,
      label: SPRITE_LABEL,
      rawHex: hexPayload,
      encoding: "cp932",
      flushMs: SPRITE_FLUSH_MS,
      autoSelect: false,
      priority: 80,
    });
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

  function tryAttachPal() {
    if (!active || RT._disposed || palAttached) {
      return palAttached;
    }
    const palMod = RT.findModule("Pal.dll");
    if (!palMod || !palMod.base) {
      return false;
    }

    const drawTextAddr = RT.findExport(palMod.name, "PalFontDrawText");
    const createTextAddr = RT.findExport(palMod.name, "PalSpriteCreateText");
    const createTextExAddr = RT.findExport(palMod.name, "PalSpriteCreateTextEx");
    if (!drawTextAddr && !createTextAddr && !createTextExAddr) {
      return false;
    }

    const getFontSzAddr = RT.findExport(palMod.name, "PalFontGetFontSize");
    if (getFontSzAddr && !getFontSzAddr.isNull()) {
      try {
        getFontSizeFn = new NativeFunction(getFontSzAddr, "uint16", []);
        RT.keepAlive(getFontSizeFn);
      } catch (_e) {
        getFontSizeFn = null;
      }
    }

    const setFontSzAddr = RT.findExport(palMod.name, "PalFontSetFontSize");
    if (setFontSzAddr && !setFontSzAddr.isNull()) {
      attachUnique(setFontSzAddr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          const sz = args[0].toUInt32() & 0xffff;
          if (sz > 0 && sz < 256) {
            fallbackFontSize = sz;
          }
        },
      });
    }

    let hookedAny = false;

    if (drawTextAddr && !drawTextAddr.isNull()) {
      if (
        attachUnique(drawTextAddr, {
          onEnter(args) {
            if (!active || RT._disposed) {
              return;
            }
            if (typeof RT.claimInvocation === "function") {
              RT.claimInvocation(this);
            }
            const st = getThreadState(this.threadId);
            st.drawDepth += 1;
            // Guard against PalFontDrawText's recursive self-call when invoked outside PalFontBegin..End,
            // and skip nested calls coming from PalSpriteCreateText(Ex).
            if (st.drawDepth > 1 || st.createTextDepth > 0) {
              return;
            }
            try {
              const bytes = readCStringBytes(args[1], MAX_SCAN_BYTES);
              if (!bytes || bytes.length === 0) {
                return;
              }
              const surfaceKey = args[0] ? args[0].toString() : "0x0";
              const bufW = args[4].toInt32();
              const bufH = args[5].toInt32();
              const fontSz = readCurrentFontSize();
              if (
                fontSz >= 16 &&
                fontSz <= 96 &&
                (bufH >= 96 || (maxSurfaceHeight === 0 && bufH > 0))
              ) {
                if (fontSz > mainFontSize) {
                  mainFontSize = fontSz;
                }
              }
              // Filter out ruby/furigana rendered at ~50% of dialogue font size.
              if (
                fontSz > 0 &&
                mainFontSize >= 18 &&
                fontSz <= Math.floor(mainFontSize * 0.65)
              ) {
                return;
              }
              pushSurfaceBytes(surfaceKey, bytes, bufW, bufH);
            } catch (_e) {
              // Never disrupt game render thread.
            }
          },
          onLeave(_retval) {
            const st = threadState.get(this.threadId);
            if (st) {
              st.drawDepth = Math.max(0, st.drawDepth - 1);
            }
            if (typeof RT.releaseInvocation === "function") {
              RT.releaseInvocation(this);
            }
          },
        })
      ) {
        hookedAny = true;
      }
    }

    function hookSpriteCreateText(addr) {
      if (!addr || addr.isNull()) {
        return false;
      }
      return attachUnique(addr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          if (typeof RT.claimInvocation === "function") {
            RT.claimInvocation(this);
          }
          const st = getThreadState(this.threadId);
          st.createTextDepth += 1;
          if (st.createTextDepth > 1) {
            return;
          }
          try {
            const bytes = readCStringBytes(args[1], MAX_SCAN_BYTES);
            if (bytes && bytes.length > 0) {
              emitSpriteText(bytes);
            }
          } catch (_e) {
            // Ignore malformed text pointer.
          }
        },
        onLeave(_retval) {
          const st = threadState.get(this.threadId);
          if (st) {
            st.createTextDepth = Math.max(0, st.createTextDepth - 1);
          }
          if (typeof RT.releaseInvocation === "function") {
            RT.releaseInvocation(this);
          }
        },
      });
    }

    if (hookSpriteCreateText(createTextAddr)) {
      hookedAny = true;
    }
    if (hookSpriteCreateText(createTextExAddr)) {
      hookedAny = true;
    }

    if (hookedAny) {
      palAttached = true;
    }
    return palAttached;
  }

  if (!tryAttachPal() && Process.platform === "windows") {
    const loaderApis = ["LoadLibraryA", "LoadLibraryW", "LoadLibraryExA", "LoadLibraryExW"];
    for (let i = 0; i < loaderApis.length; i++) {
      const api = loaderApis[i];
      const target = RT.findExport("kernelbase.dll", api) || RT.findExport("kernel32.dll", api);
      if (!target || target.isNull()) {
        continue;
      }
      attachUnique(target, {
        onLeave(retval) {
          if (!active || RT._disposed || palAttached) {
            return;
          }
          if (retval && !retval.isNull()) {
            tryAttachPal();
          }
        },
      });
    }
  }
})();
