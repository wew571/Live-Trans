(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const qpcPtr =
    RT.findExport("kernel32.dll", "QueryPerformanceCounter") ||
    RT.findExport("kernelbase.dll", "QueryPerformanceCounter");
  const qpfPtr =
    RT.findExport("kernel32.dll", "QueryPerformanceFrequency") ||
    RT.findExport("kernelbase.dll", "QueryPerformanceFrequency");
  if (!qpcPtr || qpcPtr.isNull() || !qpfPtr || qpfPtr.isNull()) {
    return;
  }

  const C_DEDUP_SOURCE = [
    "#include <stdint.h>",
    "",
    "#if defined(__i386__) || defined(_M_IX86)",
    "#define WINAPI __attribute__((stdcall))",
    "#else",
    "#define WINAPI",
    "#endif",
    "",
    "extern int WINAPI qpc_fn(uint64_t *counter);",
    "extern int WINAPI qpf_fn(uint64_t *freq);",
    "",
    "#define MAX_SCAN_LEN 2048",
    "#define TABLE_SIZE 64",
    "#define MIN_USER_ADDR ((uintptr_t)0x10000U)",
    "",
    "typedef struct {",
    "    uint64_t caller;",
    "    uint64_t hash;",
    "    uint64_t last_ticks;",
    "    uint64_t emit_frame_id;",
    "    uint64_t used;",
    "} dedup_slot_t;",
    "",
    "typedef struct {",
    "    uint64_t suppress_ticks;",
    "    uint64_t frame_gap_ticks;",
    "    uint64_t last_call_ticks;",
    "    uint64_t current_frame_id;",
    "    uint64_t has_prev_call;",
    "    dedup_slot_t slots[TABLE_SIZE];",
    "} dedup_state_t;",
    "",
    "extern dedup_state_t g_state;",
    "",
    "void init_state(void) {",
    "    uint64_t freq = 0;",
    "    qpf_fn(&freq);",
    "    if (freq == 0) {",
    "        freq = 10000000ULL;",
    "    }",
    "    uint64_t scale = 1ULL;",
    "    while (freq > 0x3FFFFFFFULL) {",
    "        freq >>= 1;",
    "        scale <<= 1;",
    "    }",
    "    uint32_t freq32 = (uint32_t)freq;",
    "    uint32_t khz = freq32 / 1000U;",
    "    uint32_t rem = freq32 - (khz * 1000U);",
    "    uint64_t suppress = ((uint64_t)khz * 650ULL + (uint64_t)((rem * 650U) / 1000U)) * scale;",
    "    uint64_t gap = ((uint64_t)khz * 7ULL + (uint64_t)((rem * 7U) / 1000U)) * scale;",
    "    g_state.suppress_ticks = (suppress > 0) ? suppress : 1ULL;",
    "    g_state.frame_gap_ticks = (gap > 0) ? gap : 1ULL;",
    "    g_state.last_call_ticks = 0;",
    "    g_state.current_frame_id = 1;",
    "    g_state.has_prev_call = 0;",
    "    for (int i = 0; i < TABLE_SIZE; i++) {",
    "        g_state.slots[i].caller = 0;",
    "        g_state.slots[i].hash = 0;",
    "        g_state.slots[i].last_ticks = 0;",
    "        g_state.slots[i].emit_frame_id = 0;",
    "        g_state.slots[i].used = 0;",
    "    }",
    "}",
    "",
    "static uint64_t query_now_ticks(void) {",
    "    uint64_t counter = 0;",
    "    qpc_fn(&counter);",
    "    return counter;",
    "}",
    "",
    "static int is_ws_w(uint16_t ch) {",
    "    return (ch <= 0x0020U) || (ch == 0x007FU) || (ch == 0x00A0U) || (ch == 0x3000U) || (ch == 0xFEFFU);",
    "}",
    "",
    "static int is_ws_a(uint8_t b) {",
    "    return (b <= 0x20U) || (b == 0x7FU);",
    "}",
    "",
    "static int check_and_record(uintptr_t caller, uint64_t hash, int resolved_len, int allow_burst) {",
    "    uint64_t caller_key = (uint64_t)caller;",
    "    uint64_t now_ticks = query_now_ticks();",
    "    if (!g_state.has_prev_call) {",
    "        g_state.has_prev_call = 1;",
    "        g_state.current_frame_id = 1;",
    "    } else if ((now_ticks > g_state.last_call_ticks) && ((now_ticks - g_state.last_call_ticks) >= g_state.frame_gap_ticks)) {",
    "        g_state.current_frame_id += 1;",
    "    }",
    "    g_state.last_call_ticks = now_ticks;",
    "    uint64_t frame_id = g_state.current_frame_id;",
    "",
    "    int free_idx = -1;",
    "    int oldest_idx = 0;",
    "    uint64_t oldest_ticks = ~(uint64_t)0;",
    "",
    "    for (int i = 0; i < TABLE_SIZE; i++) {",
    "        if (!g_state.slots[i].used) {",
    "            if (free_idx < 0) {",
    "                free_idx = i;",
    "            }",
    "            continue;",
    "        }",
    "        if (g_state.slots[i].caller == caller_key && g_state.slots[i].hash == hash) {",
    "            uint64_t elapsed = (now_ticks >= g_state.slots[i].last_ticks) ? (now_ticks - g_state.slots[i].last_ticks) : 0;",
    "            g_state.slots[i].last_ticks = now_ticks;",
    "            if (allow_burst && g_state.slots[i].emit_frame_id == frame_id) {",
    "                return resolved_len;",
    "            }",
    "            if (elapsed < g_state.suppress_ticks) {",
    "                return 0;",
    "            }",
    "            g_state.slots[i].emit_frame_id = frame_id;",
    "            return resolved_len;",
    "        }",
    "        if (g_state.slots[i].last_ticks < oldest_ticks) {",
    "            oldest_ticks = g_state.slots[i].last_ticks;",
    "            oldest_idx = i;",
    "        }",
    "    }",
    "",
    "    int target = (free_idx >= 0) ? free_idx : oldest_idx;",
    "    g_state.slots[target].caller = caller_key;",
    "    g_state.slots[target].hash = hash;",
    "    g_state.slots[target].last_ticks = now_ticks;",
    "    g_state.slots[target].emit_frame_id = frame_id;",
    "    g_state.slots[target].used = 1;",
    "    return resolved_len;",
    "}",
    "",
    "int should_emit_w(const uint16_t *buf, int char_count, uintptr_t caller) {",
    "    if (!buf || ((uintptr_t)buf < MIN_USER_ADDR) || char_count == 0 || char_count < -1) {",
    "        return 0;",
    "    }",
    "    int limit = (char_count < 0 || char_count > MAX_SCAN_LEN) ? MAX_SCAN_LEN : char_count;",
    "    uint64_t hash = 14695981039346656037ULL;",
    "    int actual_len = 0;",
    "    int has_non_ws = 0;",
    "",
    "    for (int i = 0; i < limit; i++) {",
    "        uint16_t ch = buf[i];",
    "        if (ch == 0) {",
    "            break;",
    "        }",
    "        if (!is_ws_w(ch)) {",
    "            has_non_ws = 1;",
    "        }",
    "        hash ^= (uint64_t)(ch & 0xFFU);",
    "        hash *= 1099511628211ULL;",
    "        hash ^= (uint64_t)((ch >> 8) & 0xFFU);",
    "        hash *= 1099511628211ULL;",
    "        actual_len = i + 1;",
    "    }",
    "",
    "    if (!has_non_ws || actual_len <= 0) {",
    "        return 0;",
    "    }",
    "    if (actual_len == 1) {",
    "        return 1;",
    "    }",
    "    return check_and_record(caller, hash, actual_len, 0);",
    "}",
    "",
    "int should_emit_a(const uint8_t *buf, int byte_count, uintptr_t caller) {",
    "    if (!buf || ((uintptr_t)buf < MIN_USER_ADDR) || byte_count == 0 || byte_count < -1) {",
    "        return 0;",
    "    }",
    "    int limit = (byte_count < 0 || byte_count > MAX_SCAN_LEN) ? MAX_SCAN_LEN : byte_count;",
    "    uint64_t hash = 14695981039346656037ULL;",
    "    int actual_len = 0;",
    "    int has_non_ws = 0;",
    "",
    "    for (int i = 0; i < limit; i++) {",
    "        uint8_t b = buf[i];",
    "        if (b == 0) {",
    "            break;",
    "        }",
    "        if (!is_ws_a(b)) {",
    "            has_non_ws = 1;",
    "        }",
    "        hash ^= (uint64_t)b;",
    "        hash *= 1099511628211ULL;",
    "        actual_len = i + 1;",
    "    }",
    "",
    "    if (!has_non_ws || actual_len <= 0) {",
    "        return 0;",
    "    }",
    "    int is_single_dbcs = (actual_len == 2) &&",
    "        ((buf[0] >= 0x81U && buf[0] <= 0x9FU) || (buf[0] >= 0xE0U && buf[0] <= 0xFCU));",
    "    if (actual_len == 1 || is_single_dbcs) {",
    "        return actual_len;",
    "    }",
    "    return check_and_record(caller, hash, actual_len, 0);",
    "}",
    "",
    "int should_emit_utf8(const uint8_t *buf, int byte_count, uintptr_t caller) {",
    "    if (!buf || ((uintptr_t)buf < MIN_USER_ADDR) || byte_count == 0 || byte_count < -1) {",
    "        return 0;",
    "    }",
    "    int limit = (byte_count < 0 || byte_count > MAX_SCAN_LEN) ? MAX_SCAN_LEN : byte_count;",
    "    uint64_t hash = 14695981039346656037ULL;",
    "    int actual_len = 0;",
    "    int has_non_ws = 0;",
    "",
    "    for (int i = 0; i < limit; i++) {",
    "        uint8_t b = buf[i];",
    "        if (b == 0) {",
    "            break;",
    "        }",
    "        if (!is_ws_a(b)) {",
    "            has_non_ws = 1;",
    "        }",
    "        hash ^= (uint64_t)b;",
    "        hash *= 1099511628211ULL;",
    "        actual_len = i + 1;",
    "    }",
    "",
    "    if (actual_len <= 0) {",
    "        return 0;",
    "    }",
    "    int is_single_cp = 0;",
    "    if (actual_len == 1 && buf[0] >= 0x20U && buf[0] != 0x7FU && buf[0] < 0x80U) {",
    "        is_single_cp = 1;",
    "    } else if (actual_len == 2 && (buf[0] & 0xE0U) == 0xC0U && (buf[1] & 0xC0U) == 0x80U) {",
    "        is_single_cp = 1;",
    "    } else if (actual_len == 3 && (buf[0] & 0xF0U) == 0xE0U && (buf[1] & 0xC0U) == 0x80U && (buf[2] & 0xC0U) == 0x80U) {",
    "        is_single_cp = 1;",
    "    } else if (actual_len == 4 && (buf[0] & 0xF8U) == 0xF0U && (buf[1] & 0xC0U) == 0x80U && (buf[2] & 0xC0U) == 0x80U && (buf[3] & 0xC0U) == 0x80U) {",
    "        is_single_cp = 1;",
    "    }",
    "    if (is_single_cp) {",
    "        return actual_len;",
    "    }",
    "    if (!has_non_ws) {",
    "        return 0;",
    "    }",
    "    return check_and_record(caller, hash, actual_len, 0);",
    "}",
    "",
    "int should_emit_glyph(uint32_t uchar, uintptr_t caller) {",
    "    (void)caller;",
    "    if (uchar < 0x20U || uchar == 0x7FU || uchar > 0x10FFFFU || (uchar >= 0xD800U && uchar <= 0xDFFFU)) {",
    "        return 0;",
    "    }",
    "    return 1;",
    "}",
    "",
    "int should_emit_glyph_a(uint32_t uchar, uintptr_t caller) {",
    "    (void)caller;",
    "    if (uchar <= 0xFFU) {",
    "        if (uchar < 0x20U || uchar == 0x7FU) {",
    "            return 0;",
    "        }",
    "        return 1;",
    "    }",
    "    if (uchar <= 0xFFFFU) {",
    "        uint32_t lead = (uchar >> 8) & 0xFFU;",
    "        uint32_t trail = uchar & 0xFFU;",
    "        if (lead >= 0x81U && trail >= 0x40U && trail != 0x7FU) {",
    "            return 2;",
    "        }",
    "    }",
    "    return 0;",
    "}",
  ].join("\n");

  const heldCModules = [];
  let stateMem = Memory.alloc(4096);
  let cm = new CModule(C_DEDUP_SOURCE, {
    qpc_fn: qpcPtr,
    qpf_fn: qpfPtr,
    g_state: stateMem,
  });
  heldCModules.push(stateMem, cm);
  RT.keepAlive(stateMem);
  RT.keepAlive(cm);

  const initState = new NativeFunction(cm.init_state, "void", []);
  let shouldEmitW = new NativeFunction(cm.should_emit_w, "int", ["pointer", "int", "pointer"]);
  let shouldEmitA = new NativeFunction(cm.should_emit_a, "int", ["pointer", "int", "pointer"]);
  let shouldEmitUtf8 = new NativeFunction(cm.should_emit_utf8, "int", ["pointer", "int", "pointer"]);
  let shouldEmitGlyph = new NativeFunction(cm.should_emit_glyph, "int", ["uint32", "pointer"]);
  let shouldEmitGlyphA = new NativeFunction(cm.should_emit_glyph_a, "int", ["uint32", "pointer"]);
  RT.keepAlive(shouldEmitW);
  RT.keepAlive(shouldEmitA);
  RT.keepAlive(shouldEmitUtf8);
  RT.keepAlive(shouldEmitGlyph);
  RT.keepAlive(shouldEmitGlyphA);

  initState();

  let active = true;
  const threadGuards = new Map();
  const burstByStream = new Map();
  const attachedTargets = new Set();

  RT.registerCleanup(function () {
    active = false;
    for (const b of burstByStream.values()) {
      if (b.timer !== null) {
        clearTimeout(b.timer);
        b.timer = null;
      }
    }
    burstByStream.clear();
    threadGuards.clear();
    attachedTargets.clear();
    shouldEmitW = null;
    shouldEmitA = null;
    shouldEmitUtf8 = null;
    shouldEmitGlyph = null;
    shouldEmitGlyphA = null;
    const cmRef = cm;
    cm = null;
    stateMem = null;
    heldCModules.length = 0;
    if (cmRef && typeof cmRef.dispose === "function") {
      try {
        cmRef.dispose();
      } catch (_e) {
        // Ignore CModule disposal errors after detachAll.
      }
    }
  });

  const ETO_GLYPH_INDEX = 0x0010;
  const GGO_GLYPH_INDEX = 0x0080;
  const GGO_FORMAT_MASK = 0x007f;
  const GDI_FLUSH_MS = 135;
  const BURST_COALESCE_MS = 50;
  const GLYPH_FRAME_GAP_MS = 7;
  const GLYPH_DEDUP_WINDOW_MS = 650;
  const MAX_SINGLE_CHAR_STREAK = 6;

  function commitSingleCharFrame(b, frameTs) {
    if (b.frameCount <= 0 || b.framePayload.length === 0) {
      return false;
    }
    const frame = b.framePayload;
    const count = b.frameCount;
    b.framePayload = "";
    b.frameCount = 0;

    if (count >= 2) {
      if (
        (frame === b.lastFramePayload || frame === b.burstPayload) &&
        b.lastFrameMs >= 0 &&
        frameTs - b.lastFrameMs < GLYPH_DEDUP_WINDOW_MS
      ) {
        b.lastFramePayload = frame;
        b.lastFrameMs = frameTs;
        b.sameSingleStreak = 0;
        return false;
      }
      b.lastFramePayload = frame;
      b.lastFrameMs = frameTs;
      b.sameSingleStreak = 0;
      const minPrefixUnits = b.isAnsi ? 6 : 2;
      if (
        b.burstPayload.length >= minPrefixUnits &&
        frame.length > b.burstPayload.length &&
        frame.startsWith(b.burstPayload)
      ) {
        b.burstPayload = frame;
      } else {
        b.burstPayload += frame;
      }
      return true;
    }

    if (
      frame === b.lastFramePayload &&
      b.lastFrameMs >= 0 &&
      frameTs - b.lastFrameMs < GLYPH_DEDUP_WINDOW_MS
    ) {
      b.lastFrameMs = frameTs;
      b.sameSingleStreak += 1;
      if (b.sameSingleStreak > MAX_SINGLE_CHAR_STREAK) {
        return false;
      }
    } else {
      b.lastFramePayload = frame;
      b.lastFrameMs = frameTs;
      b.sameSingleStreak = 1;
    }
    b.burstPayload += frame;
    return true;
  }

  function scheduleBurstFlush(b, delayMs) {
    if (b.timer !== null) {
      clearTimeout(b.timer);
    }
    const stream = b.stream;
    b.timer = setTimeout(function () {
      flushBurst(stream, false);
    }, delayMs);
  }

  function flushBurst(stream, forceImmediate) {
    const b = burstByStream.get(stream);
    if (!b) {
      return;
    }
    if (b.timer !== null) {
      clearTimeout(b.timer);
      b.timer = null;
    }
    if (!active || RT._disposed) {
      b.framePayload = "";
      b.frameCount = 0;
      b.burstPayload = "";
      return;
    }
    const now = Date.now();
    if (!forceImmediate && b.frameCount > 0 && b.lastCallMs >= 0 && now - b.lastCallMs < GLYPH_FRAME_GAP_MS) {
      scheduleBurstFlush(b, GLYPH_FRAME_GAP_MS - (now - b.lastCallMs) + 1);
      return;
    }
    if (b.frameCount > 0) {
      commitSingleCharFrame(b, b.lastCallMs >= 0 ? b.lastCallMs : now);
    }
    const payload = b.burstPayload;
    b.burstPayload = "";
    if (!payload || payload.length === 0) {
      return;
    }
    if (b.isAnsi) {
      RT.emit({
        stream: b.stream,
        hook: b.hook,
        label: b.label,
        rawHex: payload,
        encoding: b.encoding || "cp932",
        flushMs: GDI_FLUSH_MS - BURST_COALESCE_MS,
        autoSelect: false,
      });
    } else if (/\S/.test(payload)) {
      RT.emit({
        stream: b.stream,
        hook: b.hook,
        label: b.label,
        text: payload,
        encoding: b.encoding || "utf-16le",
        flushMs: GDI_FLUSH_MS - BURST_COALESCE_MS,
        autoSelect: false,
      });
    }
  }

  function pushSingleCharBurst(stream, hook, label, isAnsi, payload, encoding) {
    const now = Date.now();
    let b = burstByStream.get(stream);
    if (b && (b.isAnsi !== isAnsi || (encoding && b.encoding !== encoding))) {
      flushBurst(stream, true);
      burstByStream.delete(stream);
      b = null;
    }
    if (!b) {
      b = {
        stream: stream,
        hook: hook,
        label: label,
        isAnsi: isAnsi,
        encoding: encoding || (isAnsi ? "cp932" : "utf-16le"),
        framePayload: "",
        frameCount: 0,
        lastCallMs: -1,
        lastFramePayload: "",
        lastFrameMs: -1,
        sameSingleStreak: 0,
        burstPayload: "",
        timer: null,
      };
      burstByStream.set(stream, b);
    }
    let changed = false;
    if (b.frameCount > 0 && b.lastCallMs >= 0 && now - b.lastCallMs >= GLYPH_FRAME_GAP_MS) {
      changed = commitSingleCharFrame(b, b.lastCallMs);
    }
    b.framePayload += payload;
    b.frameCount += 1;
    b.lastCallMs = now;
    if (changed || b.timer === null) {
      scheduleBurstFlush(b, BURST_COALESCE_MS);
    }
  }

  function enterTopLevelGdi(invocation) {
    if (!active || RT._disposed) {
      invocation._gdiTracked = false;
      return false;
    }
    const tid = invocation.threadId;
    const now = Date.now();
    const guard = threadGuards.get(tid);
    if (guard && guard.depth > 0 && now - guard.ts < 250) {
      guard.depth += 1;
      invocation._gdiTracked = true;
      return false;
    }
    threadGuards.set(tid, { depth: 1, ts: now });
    invocation._gdiTracked = true;
    return true;
  }

  function leaveTopLevelGdi(invocation) {
    if (!invocation._gdiTracked) {
      return;
    }
    const tid = invocation.threadId;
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

  function byteToHex(val) {
    const n = val & 0xff;
    return (n < 16 ? "0" : "") + n.toString(16);
  }

  function emitWide(apiName, context, returnAddr, strPtr, charCount, streamPrefix, hookPrefix) {
    if (!active || !shouldEmitW || !strPtr || strPtr.isNull()) {
      return;
    }
    const resolvedLen = shouldEmitW(strPtr, charCount, returnAddr || ptr(0));
    if (resolvedLen <= 0) {
      return;
    }
    let text;
    try {
      text = strPtr.readUtf16String(resolvedLen);
    } catch (_e) {
      return;
    }
    if (!text || text.length === 0) {
      return;
    }
    const sPrefix = streamPrefix || "gdi:";
    const hPrefix = hookPrefix || "GDI:";
    const tag = RT.callerTag(context, returnAddr);
    const stream = sPrefix + apiName + "|" + tag;
    const hook = hPrefix + apiName;
    const label = apiName + " (" + tag + ")";
    if (resolvedLen === 1) {
      pushSingleCharBurst(stream, hook, label, false, text, "utf-16le");
      return;
    }
    flushBurst(stream, true);
    RT.emit({
      stream: stream,
      hook: hook,
      label: label,
      text: text,
      encoding: "utf-16le",
      flushMs: GDI_FLUSH_MS,
      autoSelect: false,
    });
  }

  function emitAnsi(apiName, context, returnAddr, strPtr, byteCount, streamPrefix, hookPrefix, encoding) {
    if (!active || !shouldEmitA || !strPtr || strPtr.isNull()) {
      return;
    }
    const resolvedLen = shouldEmitA(strPtr, byteCount, returnAddr || ptr(0));
    if (resolvedLen <= 0) {
      return;
    }
    let rawBuf;
    try {
      rawBuf = strPtr.readByteArray(resolvedLen);
    } catch (_e) {
      return;
    }
    const rawHex = RT.bytesToHex(rawBuf);
    if (!rawHex || rawHex.length === 0) {
      return;
    }
    const sPrefix = streamPrefix || "gdi:";
    const hPrefix = hookPrefix || "GDI:";
    const enc = encoding || "cp932";
    const tag = RT.callerTag(context, returnAddr);
    const stream = sPrefix + apiName + "|" + tag;
    const hook = hPrefix + apiName;
    const label = apiName + " (" + tag + ")";
    let isSingleChar = resolvedLen === 1;
    if (resolvedLen === 2) {
      const b0 = parseInt(rawHex.slice(0, 2), 16);
      isSingleChar = (b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc);
    }
    if (isSingleChar) {
      pushSingleCharBurst(stream, hook, label, true, rawHex, enc);
      return;
    }
    flushBurst(stream, true);
    RT.emit({
      stream: stream,
      hook: hook,
      label: label,
      rawHex: rawHex,
      encoding: enc,
      flushMs: GDI_FLUSH_MS,
      autoSelect: false,
    });
  }

  function emitUtf8(apiName, context, returnAddr, strPtr, byteCount, streamPrefix, hookPrefix) {
    if (!active || !shouldEmitUtf8 || !strPtr || strPtr.isNull()) {
      return;
    }
    const resolvedLen = shouldEmitUtf8(strPtr, byteCount, returnAddr || ptr(0));
    if (resolvedLen <= 0) {
      return;
    }
    let text;
    try {
      text = strPtr.readUtf8String(resolvedLen);
    } catch (_e) {
      return;
    }
    if (!text || text.length === 0) {
      return;
    }
    const sPrefix = streamPrefix || "font:";
    const hPrefix = hookPrefix || "Font:";
    const tag = RT.callerTag(context, returnAddr);
    const stream = sPrefix + apiName + "|" + tag;
    const hook = hPrefix + apiName;
    const label = apiName + " (" + tag + ")";
    const isSingleCodePoint =
      text.length === 1 ||
      (text.length === 2 &&
        text.charCodeAt(0) >= 0xd800 &&
        text.charCodeAt(0) <= 0xdbff &&
        text.charCodeAt(1) >= 0xdc00 &&
        text.charCodeAt(1) <= 0xdfff);
    if (isSingleCodePoint) {
      pushSingleCharBurst(stream, hook, label, false, text, "utf-8");
      return;
    }
    flushBurst(stream, true);
    RT.emit({
      stream: stream,
      hook: hook,
      label: label,
      text: text,
      encoding: "utf-8",
      flushMs: GDI_FLUSH_MS,
      autoSelect: false,
    });
  }

  function emitGlyph(apiName, context, returnAddr, uChar, streamPrefix, hookPrefix) {
    if (!active || !shouldEmitGlyph) {
      return;
    }
    if (shouldEmitGlyph(uChar, returnAddr || ptr(0)) <= 0) {
      return;
    }
    let glyphText;
    try {
      glyphText = String.fromCodePoint(uChar);
    } catch (_e) {
      return;
    }
    if (!glyphText) {
      return;
    }
    const sPrefix = streamPrefix || "gdi:";
    const hPrefix = hookPrefix || "GDI:";
    const tag = RT.callerTag(context, returnAddr);
    const stream = sPrefix + apiName + "|" + tag;
    const hook = hPrefix + apiName;
    const label = apiName + " (" + tag + ")";
    pushSingleCharBurst(stream, hook, label, false, glyphText, "utf-16le");
  }

  function emitGlyphAnsi(apiName, context, returnAddr, uChar, streamPrefix, hookPrefix) {
    if (!active || !shouldEmitGlyphA) {
      return;
    }
    const byteLen = shouldEmitGlyphA(uChar, returnAddr || ptr(0));
    if (byteLen <= 0) {
      return;
    }
    const rawHex =
      byteLen === 2
        ? byteToHex((uChar >>> 8) & 0xff) + byteToHex(uChar & 0xff)
        : byteToHex(uChar & 0xff);
    const sPrefix = streamPrefix || "gdi:";
    const hPrefix = hookPrefix || "GDI:";
    const tag = RT.callerTag(context, returnAddr);
    const stream = sPrefix + apiName + "|" + tag;
    const hook = hPrefix + apiName;
    const label = apiName + " (" + tag + ")";
    pushSingleCharBurst(stream, hook, label, true, rawHex, "cp932");
  }

  function attachTarget(target, handler) {
    if (!target || target.isNull()) {
      return;
    }
    const key = target.toString();
    if (attachedTargets.has(key)) {
      return;
    }
    if (typeof RT.isAddressClaimed === "function" && RT.isAddressClaimed(target)) {
      return;
    }
    try {
      Interceptor.attach(target, {
        onEnter(args) {
          if (
            this._hookClaimed ||
            (typeof RT.isInvocationClaimed === "function" && RT.isInvocationClaimed(this))
          ) {
            return;
          }
          if (!enterTopLevelGdi(this)) {
            return;
          }
          try {
            handler(this, args);
          } catch (_e) {
            // Never allow hook handler errors to destabilize target thread.
          }
        },
        onLeave(_retval) {
          leaveTopLevelGdi(this);
        },
      });
      attachedTargets.add(key);
    } catch (_e) {
      // Skip non-hookable stub exports gracefully.
    }
  }

  function hookGdiExport(apiName, handler) {
    // On Windows 10/11, gdi32.dll exports delay-load IAT thunks whose unresolved
    // __tailMerge resolver only runs once on the first call, whereas gdi32full.dll
    // holds the real implementation. Hook gdi32full.dll when present, else gdi32.dll
    // (never both, avoiding double-hooking).
    const target = RT.findExport("gdi32full.dll", apiName) || RT.findExport("gdi32.dll", apiName);
    attachTarget(target, handler);
  }

  function hookUser32Export(apiName, handler) {
    const target = RT.findExport("user32.dll", apiName);
    attachTarget(target, handler);
  }

  hookGdiExport("TextOutW", function (inv, args) {
    const count = args[4].toInt32();
    if (count > 0) {
      emitWide("TextOutW", inv.context, inv.returnAddress, args[3], count);
    }
  });

  hookGdiExport("TextOutA", function (inv, args) {
    const count = args[4].toInt32();
    if (count > 0) {
      emitAnsi("TextOutA", inv.context, inv.returnAddress, args[3], count);
    }
  });

  hookGdiExport("ExtTextOutW", function (inv, args) {
    const options = args[3].toUInt32();
    if ((options & ETO_GLYPH_INDEX) !== 0) {
      return;
    }
    const count = args[6].toInt32();
    if (count > 0) {
      emitWide("ExtTextOutW", inv.context, inv.returnAddress, args[5], count);
    }
  });

  hookGdiExport("ExtTextOutA", function (inv, args) {
    const options = args[3].toUInt32();
    if ((options & ETO_GLYPH_INDEX) !== 0) {
      return;
    }
    const count = args[6].toInt32();
    if (count > 0) {
      emitAnsi("ExtTextOutA", inv.context, inv.returnAddress, args[5], count);
    }
  });

  hookGdiExport("GetGlyphOutlineW", function (inv, args) {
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
    if (uChar >= 0x20) {
      emitGlyph("GetGlyphOutlineW", inv.context, inv.returnAddress, uChar);
    }
  });

  hookGdiExport("GetGlyphOutlineA", function (inv, args) {
    const uChar = args[1].toUInt32() & 0xffff;
    const fuFormat = args[2].toUInt32();
    if ((fuFormat & GGO_GLYPH_INDEX) !== 0) {
      return;
    }
    if ((fuFormat & GGO_FORMAT_MASK) === 0) {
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
    if (uChar >= 0x20) {
      emitGlyphAnsi("GetGlyphOutlineA", inv.context, inv.returnAddress, uChar);
    }
  });

  // user32.dll DrawText family
  hookUser32Export("DrawTextW", function (inv, args) {
    const cchText = args[2].toInt32();
    if (cchText === -1 || cchText > 0) {
      emitWide("DrawTextW", inv.context, inv.returnAddress, args[1], cchText);
    }
  });

  hookUser32Export("DrawTextA", function (inv, args) {
    const cchText = args[2].toInt32();
    if (cchText === -1 || cchText > 0) {
      emitAnsi("DrawTextA", inv.context, inv.returnAddress, args[1], cchText);
    }
  });

  hookUser32Export("DrawTextExW", function (inv, args) {
    const cchText = args[2].toInt32();
    if (cchText === -1 || cchText > 0) {
      emitWide("DrawTextExW", inv.context, inv.returnAddress, args[1], cchText);
    }
  });

  hookUser32Export("DrawTextExA", function (inv, args) {
    const cchText = args[2].toInt32();
    if (cchText === -1 || cchText > 0) {
      emitAnsi("DrawTextExA", inv.context, inv.returnAddress, args[1], cchText);
    }
  });

  // Shared FreeType & SDL_ttf fallback across loaded non-system modules (including static .exe exports).
  const SDL_TTF_UTF8_APIS = [
    "TTF_RenderUTF8_Solid",
    "TTF_RenderUTF8_Shaded",
    "TTF_RenderUTF8_Blended",
    "TTF_RenderUTF8_Blended_Wrapped",
    "TTF_RenderUTF8_LCD",
    "TTF_RenderUTF8_LCD_Wrapped",
  ];
  const SDL_TTF_UNICODE_APIS = [
    "TTF_RenderUNICODE_Solid",
    "TTF_RenderUNICODE_Shaded",
    "TTF_RenderUNICODE_Blended",
    "TTF_RenderUNICODE_Blended_Wrapped",
    "TTF_RenderUNICODE_LCD",
    "TTF_RenderUNICODE_LCD_Wrapped",
  ];
  const SDL_TTF_TEXT_APIS = [
    "TTF_RenderText_Solid",
    "TTF_RenderText_Shaded",
    "TTF_RenderText_Blended",
    "TTF_RenderText_Blended_Wrapped",
    "TTF_RenderText_LCD",
    "TTF_RenderText_LCD_Wrapped",
  ];
  const SDL_TTF_GLYPH16_APIS = [
    "TTF_RenderGlyph_Solid",
    "TTF_RenderGlyph_Shaded",
    "TTF_RenderGlyph_Blended",
    "TTF_RenderGlyph_LCD",
  ];
  const SDL_TTF_GLYPH32_APIS = [
    "TTF_RenderGlyph32_Solid",
    "TTF_RenderGlyph32_Shaded",
    "TTF_RenderGlyph32_Blended",
    "TTF_RenderGlyph32_LCD",
  ];

  function attachFontExports() {
    let loadedModules;
    try {
      loadedModules = Process.enumerateModules();
    } catch (_e) {
      return;
    }
    for (let i = 0; i < loadedModules.length; i++) {
      const mod = loadedModules[i];
      if (!mod || typeof mod.name !== "string") {
        continue;
      }
      if (/frida/i.test(mod.name) || RT.isSystemModule(mod)) {
        continue;
      }

      for (let k = 0; k < SDL_TTF_UTF8_APIS.length; k++) {
        const apiName = SDL_TTF_UTF8_APIS[k];
        const target = RT.findExport(mod.name, apiName);
        if (target && !target.isNull()) {
          attachTarget(target, function (inv, args) {
            emitUtf8(apiName, inv.context, inv.returnAddress, args[1], -1, "font:", "Font:");
          });
        }
      }

      for (let k = 0; k < SDL_TTF_UNICODE_APIS.length; k++) {
        const apiName = SDL_TTF_UNICODE_APIS[k];
        const target = RT.findExport(mod.name, apiName);
        if (target && !target.isNull()) {
          attachTarget(target, function (inv, args) {
            emitWide(apiName, inv.context, inv.returnAddress, args[1], -1, "font:", "Font:");
          });
        }
      }

      for (let k = 0; k < SDL_TTF_TEXT_APIS.length; k++) {
        const apiName = SDL_TTF_TEXT_APIS[k];
        const target = RT.findExport(mod.name, apiName);
        if (target && !target.isNull()) {
          attachTarget(target, function (inv, args) {
            emitAnsi(apiName, inv.context, inv.returnAddress, args[1], -1, "font:", "Font:", "auto");
          });
        }
      }

      for (let k = 0; k < SDL_TTF_GLYPH16_APIS.length; k++) {
        const apiName = SDL_TTF_GLYPH16_APIS[k];
        const target = RT.findExport(mod.name, apiName);
        if (target && !target.isNull()) {
          attachTarget(target, function (inv, args) {
            const uChar = args[1].toUInt32() & 0xffff;
            if (uChar >= 0x20) {
              emitGlyph(apiName, inv.context, inv.returnAddress, uChar, "font:", "Font:");
            }
          });
        }
      }

      for (let k = 0; k < SDL_TTF_GLYPH32_APIS.length; k++) {
        const apiName = SDL_TTF_GLYPH32_APIS[k];
        const target = RT.findExport(mod.name, apiName);
        if (target && !target.isNull()) {
          attachTarget(target, function (inv, args) {
            const uChar = args[1].toUInt32();
            if (uChar >= 0x20) {
              emitGlyph(apiName, inv.context, inv.returnAddress, uChar, "font:", "Font:");
            }
          });
        }
      }

      const ftLoadChar = RT.findExport(mod.name, "FT_Load_Char");
      if (ftLoadChar && !ftLoadChar.isNull()) {
        attachTarget(ftLoadChar, function (inv, args) {
          const uChar = args[1].toUInt32();
          if (uChar >= 0x20) {
            emitGlyph("FT_Load_Char", inv.context, inv.returnAddress, uChar, "font:", "Font:");
          }
        });
      }
    }
  }

  attachFontExports();
})();
