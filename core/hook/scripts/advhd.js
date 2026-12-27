(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "advhd:text";
  const HOOK_NAME = "AdvHD";
  const PRIMARY_LABEL = "AdvHD · Lời thoại (advhd:text)";

  const PRIMARY_FLUSH_MS = 10;
  const MB_SETTLE_MS = 60;
  const MB_PRELOAD_TAIL_MS = 85;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const SPEAKER_TTL_MS = 1500;
  const MAX_SCAN_BYTES = 2048;
  const MAX_UTF16_CHARS = 1024;
  const RUBY_SIZE_RATIO = 0.65;

  // COM vtable indices from public Windows dwrite.h:
  // IDWriteFactory: IUnknown(0..2), ..., CreateTextLayout(18), CreateGdiCompatibleTextLayout(19)
  // IDWriteTextFormat: IUnknown(0..2), Set*(3..10), Get*(11..24), GetFontSize(25)
  const DWRITE_FACTORY_TYPE_SHARED = 0;
  const DWRITE_VT_RELEASE = 2;
  const DWRITE_VT_CREATE_TEXT_LAYOUT = 18;
  const DWRITE_VT_CREATE_GDI_TEXT_LAYOUT = 19;
  const DWRITE_FMT_VT_GET_FONT_SIZE = 25;

  // IID_IDWriteFactory = {b859ee5a-d838-4b5b-a2e8-1adc7d93db48}
  const IID_IDWRITE_FACTORY = [
    0x5a, 0xee, 0x59, 0xb8, 0x38, 0xd8, 0x5b, 0x4b,
    0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48,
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

  const IS_IA32 = Process.arch === "ia32";
  const COM_ABI = IS_IA32 ? "stdcall" : "default";

  let active = true;
  let dwriteAttached = false;
  let dwriteHasFired = false;

  // DirectWrite state (AdvHD 2.2+ x64 / x86)
  let dwMainFontSize = 0;
  let dwPendingSpeaker = "";
  let dwPendingSpeakerTs = 0;

  // MultiByteToWideChar CP932 state (AdvHD 1.5 - 1.9+)
  let mbSettleTimer = null;
  let mbSuppressUntilTs = 0;
  let mbPendingSpeakerHex = "";
  let mbPendingSpeakerTs = 0;
  let mbBatchDialogues = [];
  let mbBatchDisplayStks = [];
  const preloadIntersections = [];
  const confirmedDisplayFrames = new Set();
  const preloadOnlyFrames = new Set();

  let lastCommittedKey = "";
  let lastCommittedTs = 0;

  const attachedAddrs = new Set();
  const fontSizeFnCache = new Map();

  RT.registerCleanup(function () {
    active = false;
    if (mbSettleTimer !== null) {
      clearTimeout(mbSettleTimer);
      mbSettleTimer = null;
    }
    mbBatchDialogues = [];
    mbBatchDisplayStks = [];
    mbPendingSpeakerHex = "";
    dwPendingSpeaker = "";
    preloadIntersections.length = 0;
    confirmedDisplayFrames.clear();
    preloadOnlyFrames.clear();
    attachedAddrs.clear();
    fontSizeFnCache.clear();
  });

  const OVERLAY_OR_GFX_RE = /^(d3d|d2d|dxgi|dwrite|rtss|gameoverlay|discord|nv|ati|amd|igdum|igd10|igd12|clr|mscor)/i;

  function isIgnoredModule(mod) {
    if (!mod || typeof mod.name !== "string") {
      return false;
    }
    return RT.isSystemModule(mod) || OVERLAY_OR_GFX_RE.test(mod.name);
  }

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

  function isAllowedNonMainCaller(addr) {
    if (!addr || addr.isNull()) {
      return false;
    }
    try {
      const mod = Process.findModuleByAddress(addr);
      if (mod) {
        return !isIgnoredModule(mod);
      }
      // Dynamic/JIT/unpacked executable code outside static modules
      const range = Process.findRangeByAddress(addr);
      return !!(range && range.protection && range.protection.indexOf("x") !== -1);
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

  function isPrecededByCallX86(addr) {
    try {
      if (addr.sub(5).readU8() === 0xe8) {
        return true;
      }
      if (addr.sub(6).readU8() === 0xff && (addr.sub(5).readU8() & 0x38) === 0x10) {
        return true;
      }
      if (addr.sub(2).readU8() === 0xff && (addr.sub(1).readU8() & 0x38) === 0x10) {
        return true;
      }
      if (addr.sub(3).readU8() === 0xff && (addr.sub(2).readU8() & 0x38) === 0x10) {
        return true;
      }
      if (addr.sub(4).readU8() === 0xff && (addr.sub(3).readU8() & 0x38) === 0x10) {
        return true;
      }
    } catch (_e) {
      return false;
    }
    return false;
  }

  function walkMainStack(ctx, returnAddr) {
    const out = [];
    const seen = new Set();

    function pushIfMain(addr) {
      if (!isInMainExe(addr)) {
        return;
      }
      const rva = addr.sub(mainBase).toString(16);
      if (!seen.has(rva)) {
        seen.add(rva);
        out.push(rva);
      }
    }

    pushIfMain(returnAddr);

    if (IS_IA32 && ctx && ctx.esp) {
      const sp = ctx.esp;
      for (let off = 0; off < 0x400 && out.length < 8; off += 4) {
        let val;
        try {
          val = sp.add(off).readPointer();
        } catch (_e) {
          break;
        }
        if (isInMainExe(val) && isPrecededByCallX86(val)) {
          pushIfMain(val);
        }
      }
    } else if (ctx) {
      try {
        const frames = Thread.backtrace(ctx, Backtracer.ACCURATE);
        for (let i = 0; i < frames.length && out.length < 8; i++) {
          pushIfMain(frames[i]);
        }
      } catch (_e) {
        // Ignore backtrace errors.
      }
    }
    if (out.length > 0) {
      return out;
    }

    // Fallback for unpacked/JIT callers (e.g. non-PE executable stubs or .NET test hosts)
    function pushNonSystem(addr) {
      if (!isAllowedNonMainCaller(addr)) {
        return;
      }
      const key = "dyn:" + addr.toString();
      if (!seen.has(key)) {
        seen.add(key);
        out.push(key);
      }
    }

    pushNonSystem(returnAddr);
    if (ctx) {
      let frames = [];
      try {
        frames = Thread.backtrace(ctx, Backtracer.ACCURATE);
      } catch (_e) {
        frames = [];
      }
      for (let i = 0; i < frames.length && out.length < 8; i++) {
        pushNonSystem(frames[i]);
      }
      if (out.length <= 1) {
        try {
          const fuzzy = Thread.backtrace(ctx, Backtracer.FUZZY);
          for (let i = 0; i < fuzzy.length && out.length < 8; i++) {
            pushNonSystem(fuzzy[i]);
          }
        } catch (_e) {
          // Ignore fuzzy errors.
        }
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Branch A: DirectWrite COM vtable (AdvHD 2.2+ x64 / x86)
  // ---------------------------------------------------------------------------

  function queryTextFormatFontSize(fmtPtr) {
    if (!fmtPtr || fmtPtr.isNull()) {
      return 0;
    }
    try {
      const vt = fmtPtr.readPointer();
      if (!vt || vt.isNull()) {
        return 0;
      }
      const fnAddr = vt.add(DWRITE_FMT_VT_GET_FONT_SIZE * Process.pointerSize).readPointer();
      if (!fnAddr || fnAddr.isNull()) {
        return 0;
      }
      const key = fnAddr.toString();
      let fn = fontSizeFnCache.get(key);
      if (!fn) {
        if (fontSizeFnCache.size > 32) {
          fontSizeFnCache.clear();
        }
        fn = new NativeFunction(fnAddr, "float", ["pointer"], COM_ABI);
        fontSizeFnCache.set(key, fn);
      }
      const sz = fn(fmtPtr);
      return Number.isFinite(sz) && sz > 0 && sz < 512 ? sz : 0;
    } catch (_e) {
      return 0;
    }
  }

  function readLayoutBox(ctx, args) {
    let maxW = 0;
    let maxH = 0;
    try {
      if (IS_IA32) {
        if (ctx && ctx.esp) {
          maxW = ctx.esp.add(4 + 4 * 4).readFloat();
          maxH = ctx.esp.add(4 + 5 * 4).readFloat();
        }
      } else if (ctx && ctx.rsp) {
        // Win64 ABI: args 0..3 in RCX/RDX/R8/R9, stack args 4..5 at [rsp+0x28] and [rsp+0x30]
        maxW = ctx.rsp.add(0x28).readFloat();
        maxH = ctx.rsp.add(0x30).readFloat();
      }
    } catch (_e) {
      maxW = 0;
      maxH = 0;
    }
    if (!Number.isFinite(maxW) || maxW < 0) {
      maxW = 0;
    }
    if (!Number.isFinite(maxH) || maxH < 0) {
      maxH = 0;
    }
    return { maxW: maxW, maxH: maxH };
  }

  function isLikelyDirectWriteSpeaker(trimmed, maxW, maxH, fontSize) {
    if (!trimmed || trimmed.length > 36 || trimmed.indexOf("\n") !== -1) {
      return false;
    }
    if (/[「」『』。、]/.test(trimmed)) {
      return false;
    }
    const baseSize = dwMainFontSize > 0 ? dwMainFontSize : fontSize > 0 ? fontSize : 22;
    const heightCeiling = Math.max(55, baseSize * 2.3);
    if (maxH > 0 && maxH <= heightCeiling && (maxW <= 0 || maxW <= 480)) {
      return true;
    }
    return false;
  }

  function handleCreateTextLayout(ctx, returnAddr, args) {
    if (!active || RT._disposed) {
      return;
    }
    // Restrict to calls originating from the game executable or non-system/JIT game code.
    if (!isInMainExe(returnAddr) && !isAllowedNonMainCaller(returnAddr)) {
      const stk = walkMainStack(ctx, returnAddr);
      if (stk.length === 0) {
        return;
      }
    }

    const sPtr = args[1];
    const len = args[2].toUInt32();
    const fmtPtr = args[3];
    const box = readLayoutBox(ctx, args);
    const fontSize = queryTextFormatFontSize(fmtPtr);
    const now = Date.now();

    if (len === 0 || !sPtr || sPtr.isNull()) {
      if (box.maxH > 0 && box.maxH <= 55) {
        dwPendingSpeaker = "";
        dwPendingSpeakerTs = 0;
      }
      return;
    }

    let rawText = "";
    try {
      rawText = sPtr.readUtf16String(Math.min(len, MAX_UTF16_CHARS)) || "";
    } catch (_e) {
      return;
    }
    const trimmed = rawText.replace(/\x00/g, "").trim();
    if (!trimmed) {
      return;
    }

    // Track main dialogue font size from full-height dialogue boxes.
    if (fontSize >= 12 && (box.maxH <= 0 || box.maxH > 60)) {
      if (trimmed.length >= 8 || dwMainFontSize === 0) {
        dwMainFontSize = fontSize;
      } else if (fontSize > dwMainFontSize) {
        dwMainFontSize = fontSize;
      }
    }

    // Drop ruby furigana and bouten emphasis dots (e.g. fontSize 8 vs 21).
    if (fontSize > 0 && dwMainFontSize > 0 && fontSize <= dwMainFontSize * RUBY_SIZE_RATIO) {
      return;
    }

    // Separate speaker nameplate box (e.g. 220x30 right before 800x100 dialogue).
    if (isLikelyDirectWriteSpeaker(trimmed, box.maxW, box.maxH, fontSize)) {
      dwPendingSpeaker = trimmed;
      dwPendingSpeakerTs = now;
      return;
    }

    let speaker = "";
    if (dwPendingSpeaker && now - dwPendingSpeakerTs <= SPEAKER_TTL_MS) {
      speaker = dwPendingSpeaker;
    }
    dwPendingSpeaker = "";
    dwPendingSpeakerTs = 0;

    const dedupKey = "DW|" + speaker + "|" + trimmed;
    if (isDuplicateCommit(dedupKey, now)) {
      return;
    }

    dwriteHasFired = true;
    RT.emit({
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      text: trimmed,
      speaker: speaker,
      encoding: "utf16le",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    });
  }

  function tryAttachDirectWrite() {
    if (!active || RT._disposed || dwriteAttached) {
      return dwriteAttached;
    }
    const dwMod = RT.findModule("dwrite.dll");
    if (!dwMod || !dwMod.base) {
      return false;
    }
    const dcfAddr = RT.findExport("dwrite.dll", "DWriteCreateFactory");
    if (!dcfAddr || dcfAddr.isNull()) {
      return false;
    }

    let vt = null;
    try {
      const DWriteCreateFactory = new NativeFunction(
        dcfAddr,
        "int32",
        ["uint32", "pointer", "pointer"],
        COM_ABI
      );
      const iidBuf = Memory.alloc(16);
      iidBuf.writeByteArray(IID_IDWRITE_FACTORY);
      const outPtr = Memory.alloc(Process.pointerSize);
      outPtr.writePointer(ptr(0));
      const hr = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, iidBuf, outPtr);
      if (hr !== 0) {
        return false;
      }
      const fac = outPtr.readPointer();
      if (!fac || fac.isNull()) {
        return false;
      }
      vt = fac.readPointer();
      try {
        const relAddr = vt.add(DWRITE_VT_RELEASE * Process.pointerSize).readPointer();
        if (relAddr && !relAddr.isNull()) {
          new NativeFunction(relAddr, "uint32", ["pointer"], COM_ABI)(fac);
        }
      } catch (_e) {
        // Ignore release error.
      }
    } catch (_e) {
      return false;
    }

    if (!vt || vt.isNull()) {
      return false;
    }

    let hookedAny = false;
    const slots = [DWRITE_VT_CREATE_TEXT_LAYOUT, DWRITE_VT_CREATE_GDI_TEXT_LAYOUT];
    for (let i = 0; i < slots.length; i++) {
      let fnAddr = null;
      try {
        fnAddr = vt.add(slots[i] * Process.pointerSize).readPointer();
      } catch (_e) {
        continue;
      }
      if (!fnAddr || fnAddr.isNull()) {
        continue;
      }
      const ok = attachUnique(fnAddr, {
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
            handleCreateTextLayout(this.context, this.returnAddress, args);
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

    if (hookedAny) {
      dwriteAttached = true;
    }
    return dwriteAttached;
  }

  // ---------------------------------------------------------------------------
  // Branch B: MultiByteToWideChar CP932 .ws2 Pipeline (AdvHD 1.5 - 1.9+)
  // ---------------------------------------------------------------------------

  function readMultiByteRaw(srcPtr, cbLen) {
    if (!srcPtr || srcPtr.isNull()) {
      return null;
    }
    try {
      if (srcPtr.compare(ptr(0x10000)) < 0) {
        return null;
      }
    } catch (_e) {
      return null;
    }
    const maxLen = cbLen > 0 ? Math.min(cbLen, MAX_SCAN_BYTES) : MAX_SCAN_BYTES;
    const out = [];
    try {
      for (let i = 0; i < maxLen; i++) {
        const b = srcPtr.add(i).readU8();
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

  function hasNonWhitespaceCp932(bytes, startIdx) {
    const start = startIdx || 0;
    for (let i = start; i < bytes.length; i++) {
      const b = bytes[i];
      if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) {
        continue;
      }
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

  function classifyAdvHdMultiByte(bytes) {
    if (!bytes || bytes.length < 3) {
      return null;
    }
    // 1. Speaker prefix: %LF, %LC, %LR (AdvHD .ws2 speaker name opcode payload)
    if (
      bytes.length <= 96 &&
      bytes[0] === 0x25 &&
      bytes[1] === 0x4c &&
      (bytes[2] === 0x46 || bytes[2] === 0x43 || bytes[2] === 0x52)
    ) {
      if (hasNonWhitespaceCp932(bytes, 3)) {
        return { kind: "speaker", payload: bytes.slice(3) };
      }
      return null;
    }

    // 2. Dialogue payload containing AdvHD %K or %P script markers (not followed by [a-z])
    let hasScriptMarker = false;
    let hiBytes = 0;
    let printableBytes = 0;
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      if (b >= 0x80) {
        hiBytes += 1;
        printableBytes += 1;
      } else if (b >= 0x21 && b <= 0x7e) {
        printableBytes += 1;
      }
      if (
        b === 0x25 &&
        i + 1 < bytes.length &&
        (bytes[i + 1] === 0x4b || bytes[i + 1] === 0x50)
      ) {
        const nextB = i + 2 < bytes.length ? bytes[i + 2] : 0;
        if (!(nextB >= 0x61 && nextB <= 0x7a)) {
          hasScriptMarker = true;
        }
      }
    }
    if (!hasScriptMarker) {
      return null;
    }
    if (hiBytes < 2 && printableBytes < 6) {
      return null;
    }
    return { kind: "dialogue", payload: bytes };
  }

  function recomputePreloadOnlyFrames() {
    if (confirmedDisplayFrames.size === 0 || preloadIntersections.length === 0) {
      return;
    }
    preloadOnlyFrames.clear();
    for (let i = 0; i < preloadIntersections.length; i++) {
      const inter = preloadIntersections[i];
      for (let j = 0; j < inter.length; j++) {
        const f = inter[j];
        if (!confirmedDisplayFrames.has(f)) {
          preloadOnlyFrames.add(f);
        }
      }
    }
  }

  function recordPreloadIntersection(stks) {
    if (!stks || stks.length === 0) {
      return;
    }
    let common = stks[0].slice();
    for (let i = 1; i < stks.length; i++) {
      const curSet = new Set(stks[i]);
      common = common.filter(function (f) {
        return curSet.has(f);
      });
    }
    if (common.length === 0) {
      return;
    }
    const sig = common.join(",");
    for (let i = 0; i < preloadIntersections.length; i++) {
      if (preloadIntersections[i].join(",") === sig) {
        recomputePreloadOnlyFrames();
        return;
      }
    }
    if (preloadIntersections.length < 16) {
      preloadIntersections.push(common);
    }
    recomputePreloadOnlyFrames();
  }

  function isKnownPreloadStack(stk) {
    if (!stk || stk.length === 0) {
      return false;
    }
    if (preloadOnlyFrames.size > 0) {
      for (let i = 0; i < stk.length; i++) {
        if (preloadOnlyFrames.has(stk[i])) {
          return true;
        }
      }
      return false;
    }
    if (preloadIntersections.length > 0) {
      const stkSet = new Set(stk);
      for (let i = 0; i < preloadIntersections.length; i++) {
        const inter = preloadIntersections[i];
        let allMatch = true;
        for (let j = 0; j < inter.length; j++) {
          if (!stkSet.has(inter[j])) {
            allMatch = false;
            break;
          }
        }
        if (allMatch) {
          return true;
        }
      }
    }
    return false;
  }

  function flushMbBatch() {
    mbSettleTimer = null;
    if (!active || RT._disposed || dwriteHasFired) {
      mbBatchDialogues = [];
      mbBatchDisplayStks = [];
      return;
    }
    if (mbBatchDialogues.length !== 1) {
      mbBatchDialogues = [];
      mbBatchDisplayStks = [];
      return;
    }

    const item = mbBatchDialogues[0];
    const stks = mbBatchDisplayStks;
    mbBatchDialogues = [];
    mbBatchDisplayStks = [];
    mbPendingSpeakerHex = "";
    mbPendingSpeakerTs = 0;

    for (let i = 0; i < stks.length; i++) {
      const stk = stks[i];
      for (let j = 0; j < stk.length; j++) {
        confirmedDisplayFrames.add(stk[j]);
      }
    }
    recomputePreloadOnlyFrames();

    const now = Date.now();
    const dedupKey = "MB|" + item.speakerHex + "|" + item.rawHex;
    if (isDuplicateCommit(dedupKey, now)) {
      return;
    }

    const opts = {
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      rawHex: item.rawHex,
      encoding: "cp932",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    };
    if (item.speakerHex.length > 0) {
      opts.speakerHex = item.speakerHex;
    }
    RT.emit(opts);
  }

  function handleMultiByteAdvHd(kind, payloadBytes, stk) {
    const now = Date.now();
    if (now < mbSuppressUntilTs) {
      return;
    }
    if (isKnownPreloadStack(stk)) {
      return;
    }

    const hexPayload = RT.bytesToHex(payloadBytes);
    if (!hexPayload) {
      return;
    }

    if (kind === "speaker") {
      mbPendingSpeakerHex = hexPayload;
      mbPendingSpeakerTs = now;
      return;
    }

    // Check if identical dialogue already in current settle batch (e.g. dual call on AdvHD 1.9).
    for (let i = 0; i < mbBatchDialogues.length; i++) {
      if (mbBatchDialogues[i].rawHex === hexPayload) {
        if (!mbBatchDialogues[i].speakerHex && mbPendingSpeakerHex && now - mbPendingSpeakerTs <= SPEAKER_TTL_MS) {
          mbBatchDialogues[i].speakerHex = mbPendingSpeakerHex;
        }
        if (stk.length > 0) {
          mbBatchDisplayStks.push(stk);
        }
        return;
      }
    }

    let speakerHex = "";
    if (mbPendingSpeakerHex && now - mbPendingSpeakerTs <= SPEAKER_TTL_MS) {
      speakerHex = mbPendingSpeakerHex;
    }
    mbPendingSpeakerHex = "";
    mbPendingSpeakerTs = 0;

    mbBatchDialogues.push({
      rawHex: hexPayload,
      speakerHex: speakerHex,
      stk: stk,
    });
    if (stk.length > 0) {
      mbBatchDisplayStks.push(stk);
    }

    // 2+ distinct dialogue lines within MB_SETTLE_MS => scene-preload burst!
    if (mbBatchDialogues.length >= 2) {
      if (mbSettleTimer !== null) {
        clearTimeout(mbSettleTimer);
        mbSettleTimer = null;
      }
      const burstStks = [];
      for (let i = 0; i < mbBatchDialogues.length; i++) {
        if (mbBatchDialogues[i].stk.length > 0) {
          burstStks.push(mbBatchDialogues[i].stk);
        }
      }
      recordPreloadIntersection(burstStks);
      mbBatchDialogues = [];
      mbBatchDisplayStks = [];
      mbPendingSpeakerHex = "";
      mbPendingSpeakerTs = 0;
      mbSuppressUntilTs = now + MB_PRELOAD_TAIL_MS;
      return;
    }

    if (mbSettleTimer !== null) {
      clearTimeout(mbSettleTimer);
    }
    mbSettleTimer = setTimeout(flushMbBatch, MB_SETTLE_MS);
  }

  function attachMultiByteHook() {
    const target =
      RT.findExport("kernel32.dll", "MultiByteToWideChar") ||
      RT.findExport("kernelbase.dll", "MultiByteToWideChar");
    if (!target || target.isNull()) {
      return;
    }
    attachUnique(target, {
      onEnter(args) {
        this._claimed = false;
        if (!active || RT._disposed || dwriteHasFired) {
          return;
        }
        // Skip the 0-length buffer-size query pass.
        if (args[5].toInt32() <= 0) {
          return;
        }
        const srcPtr = args[2];
        if (!srcPtr || srcPtr.isNull()) {
          return;
        }
        const directMain = isInMainExe(this.returnAddress);
        let stk = null;
        if (!directMain) {
          stk = walkMainStack(this.context, this.returnAddress);
          if (stk.length === 0) {
            return;
          }
        }
        const rawBytes = readMultiByteRaw(srcPtr, args[3].toInt32());
        const classified = classifyAdvHdMultiByte(rawBytes);
        if (!classified) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
          this._claimed = true;
        }
        if (stk === null) {
          stk = walkMainStack(this.context, this.returnAddress);
        }
        try {
          handleMultiByteAdvHd(classified.kind, classified.payload, stk);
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

  // Install Branch A (DirectWrite for AdvHD 2.2+) and Branch B (MultiByteToWideChar for AdvHD 1.5 - 1.9+).
  const hasDWrite = tryAttachDirectWrite();
  attachMultiByteHook();

  // If dwrite.dll wasn't loaded yet at attach time, watch LoadLibrary so late-loaded DirectWrite attaches cleanly.
  if (!hasDWrite) {
    const loaderApis = ["LoadLibraryA", "LoadLibraryW", "LoadLibraryExA", "LoadLibraryExW"];
    for (let i = 0; i < loaderApis.length; i++) {
      const api = loaderApis[i];
      const target = RT.findExport("kernelbase.dll", api) || RT.findExport("kernel32.dll", api);
      if (!target || target.isNull()) {
        continue;
      }
      attachUnique(target, {
        onLeave(retval) {
          if (!active || RT._disposed || dwriteAttached) {
            return;
          }
          if (retval && !retval.isNull()) {
            tryAttachDirectWrite();
          }
        },
      });
    }
  }
})();
