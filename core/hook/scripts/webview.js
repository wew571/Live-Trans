(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const MARKER_PREFIX = "__MGL_HOOK__";
  const MARKER_LEN = 12;

  const INJECTED_PAGE_SHIM = [
    "(function () {",
    '  "use strict";',
    '  var win = (typeof window !== "undefined" && window) ? window : globalThis;',
    "  if (!win) {",
    "    return;",
    "  }",
    '  var doc = (typeof document !== "undefined" && document) ? document : (win.document || null);',
    '  var MO = (typeof MutationObserver === "function") ? MutationObserver : (win.MutationObserver || null);',
    '  var con = (typeof console !== "undefined" && console) ? console : (win.console || null);',
    "  var setTimer = (typeof win.setTimeout === 'function') ? win.setTimeout.bind(win) : setTimeout;",
    "  var clearTimer = (typeof win.clearTimeout === 'function') ? win.clearTimeout.bind(win) : clearTimeout;",
    "  var setTick = (typeof win.setInterval === 'function') ? win.setInterval.bind(win) : setInterval;",
    "  var clearTick = (typeof win.clearInterval === 'function') ? win.clearInterval.bind(win) : clearInterval;",
    "",
    "  var IGNORE_TAGS = {",
    "    SCRIPT: 1,",
    "    STYLE: 1,",
    "    NOSCRIPT: 1,",
    "    TEMPLATE: 1,",
    "    SVG: 1,",
    "    HEAD: 1,",
    "    META: 1,",
    "    LINK: 1,",
    "    TITLE: 1",
    "  };",
    "  var PURE_NUM_RE = /^[\\d\\s.,:%+\\-/*=()\\[\\]]+$/;",
    "  var MV_SPEAKER_ESC_RE = /\\\\n[crw]?<([^>\\r\\n]+)>/i;",
    "  var LF_SPEAKER_TAG_RE = /^\\n<([^=>/\\r\\n]{1,24})>/;",
    "",
    "  function bridgeSend(payload) {",
    "    if (!payload || typeof payload.text !== 'string' || payload.text.length === 0) {",
    "      return;",
    "    }",
    '    var markerStr = "__MGL_HOOK__" + JSON.stringify(payload);',
    "    if (con && typeof con.debug === 'function') {",
    "      try {",
    "        con.debug(markerStr);",
    "      } catch (_e) {}",
    "    }",
    "    if (typeof TextEncoder === 'function') {",
    "      try {",
    "        new TextEncoder().encode(markerStr);",
    "      } catch (_e) {}",
    "    }",
    "    if (typeof Buffer === 'function' && typeof Buffer.from === 'function') {",
    "      try {",
    "        Buffer.from(markerStr, 'utf8');",
    "      } catch (_e) {}",
    "    }",
    "    if (typeof win.__mglNativeBridge === 'function') {",
    "      try {",
    "        win.__mglNativeBridge(markerStr);",
    "      } catch (_e) {}",
    "    }",
    "  }",
    "",
    "  win.__mglHookInstall = function () {",
    "    if (win.__mglHookInstalled) {",
    "      return true;",
    "    }",
    "    win.__mglHookInstalled = true;",
    "    var disposed = false;",
    "    var restorers = [];",
    "    var canvasStates = new Map();",
    "    var domObserver = null;",
    "    var domTimer = null;",
    "    var pendingDomText = '';",
    "    var pendingDomKind = 'dom';",
    "    var lastDomEmitted = '';",
    "    var lastDomEmittedAt = 0;",
    "    var lastTyranoSpeaker = '';",
    "    var retryTimer = null;",
    "    var retryCount = 0;",
    "    var rmmvHooked = false;",
    "    var tyranoHooked = false;",
    "    var canvasHooked = false;",
    "",
    "    function extractRmmvPayload() {",
    "      var gm = win.$gameMessage;",
    "      if (!gm || typeof gm.allText !== 'function') {",
    "        return null;",
    "      }",
    "      var rawText = '';",
    "      try {",
    "        rawText = String(gm.allText() || '');",
    "      } catch (_e) {",
    "        return null;",
    "      }",
    "      var speaker = '';",
    "      if (typeof gm.speakerName === 'function') {",
    "        try {",
    "          speaker = String(gm.speakerName() || '').trim();",
    "        } catch (_e) {",
    "          speaker = '';",
    "        }",
    "      }",
    "      var mvMatch = MV_SPEAKER_ESC_RE.exec(rawText);",
    "      if (mvMatch) {",
    "        if (!speaker) {",
    "          speaker = String(mvMatch[1] || '').trim();",
    "        }",
    "        rawText = rawText.replace(MV_SPEAKER_ESC_RE, '').replace(/^\\r?\\n/, '');",
    "      } else if (!speaker && rawText.charCodeAt(0) === 10) {",
    "        var lfMatch = LF_SPEAKER_TAG_RE.exec(rawText);",
    "        if (lfMatch) {",
    "          speaker = String(lfMatch[1] || '').trim();",
    "          rawText = rawText.slice(lfMatch[0].length).replace(/^\\r?\\n/, '');",
    "        }",
    "      }",
    "      if (!/\\S/.test(rawText)) {",
    "        return null;",
    "      }",
    "      return { speaker: speaker, text: rawText };",
    "    }",
    "",
    "    function tryHookRmmv() {",
    "      if (rmmvHooked || !win.Window_Message || !win.Window_Message.prototype) {",
    "        return;",
    "      }",
    "      var proto = win.Window_Message.prototype;",
    "      if (typeof proto.startMessage !== 'function' || proto.startMessage.__mglWrapped) {",
    "        return;",
    "      }",
    "      var origStart = proto.startMessage;",
    "      var wrappedStart = function () {",
    "        var beforeInfo = !disposed ? extractRmmvPayload() : null;",
    "        var ret = origStart.apply(this, arguments);",
    "        if (!disposed) {",
    "          var info = beforeInfo || extractRmmvPayload();",
    "          if (info) {",
    "            bridgeSend({ kind: 'rmmv', speaker: info.speaker, text: info.text });",
    "          }",
    "        }",
    "        return ret;",
    "      };",
    "      wrappedStart.__mglWrapped = true;",
    "      proto.startMessage = wrappedStart;",
    "      rmmvHooked = true;",
    "      restorers.push(function () {",
    "        if (proto.startMessage === wrappedStart) {",
    "          proto.startMessage = origStart;",
    "        }",
    "      });",
    "    }",
    "",
    "    function readTyranoSpeaker(tyr) {",
    "      var curDoc = doc || win.document || null;",
    "      if (curDoc && typeof curDoc.querySelector === 'function') {",
    "        try {",
    "          var area = curDoc.querySelector('.chara_name_area');",
    "          if (area && typeof area.textContent === 'string') {",
    "            var domName = area.textContent.trim();",
    "            if (domName.length > 0) {",
    "              return domName;",
    "            }",
    "          }",
    "        } catch (_e) {}",
    "      }",
    "      if (lastTyranoSpeaker) {",
    "        return lastTyranoSpeaker;",
    "      }",
    "      if (tyr && tyr.kag && tyr.kag.stat && typeof tyr.kag.stat.jchar === 'string') {",
    "        return tyr.kag.stat.jchar.trim();",
    "      }",
    "      return '';",
    "    }",
    "",
    "    function tryHookTyrano() {",
    "      if (tyranoHooked) {",
    "        return;",
    "      }",
    "      var tyr = win.TYRANO || win.tyrano;",
    "      if (!tyr || !tyr.kag || !tyr.kag.tag) {",
    "        return;",
    "      }",
    "      var tagObj = tyr.kag.tag;",
    "      if (tagObj.chara_ptext && typeof tagObj.chara_ptext.start === 'function' && !tagObj.chara_ptext.start.__mglWrapped) {",
    "        var origChara = tagObj.chara_ptext.start;",
    "        var wrappedChara = function (pm) {",
    "          if (!disposed && pm && typeof pm.name === 'string') {",
    "            lastTyranoSpeaker = pm.name.trim();",
    "          }",
    "          return origChara.apply(this, arguments);",
    "        };",
    "        wrappedChara.__mglWrapped = true;",
    "        tagObj.chara_ptext.start = wrappedChara;",
    "        restorers.push(function () {",
    "          if (tagObj.chara_ptext.start === wrappedChara) {",
    "            tagObj.chara_ptext.start = origChara;",
    "          }",
    "        });",
    "      }",
    "      if (!tagObj.text || typeof tagObj.text.start !== 'function' || tagObj.text.start.__mglWrapped) {",
    "        return;",
    "      }",
    "      var origTextStart = tagObj.text.start;",
    "      var wrappedTextStart = function (pm) {",
    "        if (!disposed && pm) {",
    "          var val = typeof pm.val === 'string' ? pm.val : (typeof pm.text === 'string' ? pm.text : '');",
    "          if (val && /\\S/.test(val)) {",
    "            var spk = readTyranoSpeaker(tyr);",
    "            bridgeSend({ kind: 'tyrano', speaker: spk, text: val });",
    "          }",
    "        }",
    "        return origTextStart.apply(this, arguments);",
    "      };",
    "      wrappedTextStart.__mglWrapped = true;",
    "      tagObj.text.start = wrappedTextStart;",
    "      tyranoHooked = true;",
    "      restorers.push(function () {",
    "        if (tagObj.text.start === wrappedTextStart) {",
    "          tagObj.text.start = origTextStart;",
    "        }",
    "      });",
    "    }",
    "",
    "    function flushCanvasState(st) {",
    "      if (!st) {",
    "        return;",
    "      }",
    "      if (st.timer !== null) {",
    "        clearTimer(st.timer);",
    "        st.timer = null;",
    "      }",
    "      var line = st.buf;",
    "      st.buf = '';",
    "      st.hasPos = false;",
    "      if (disposed || !line || !/\\S/.test(line)) {",
    "        return;",
    "      }",
    "      var now = Date.now();",
    "      if (line === st.lastEmitted && (now - st.lastEmittedAt) < 650) {",
    "        st.lastEmittedAt = now;",
    "        return;",
    "      }",
    "      st.lastEmitted = line;",
    "      st.lastEmittedAt = now;",
    "      bridgeSend({ kind: 'canvas', text: line });",
    "    }",
    "",
    "    function tryHookCanvas() {",
    "      if (canvasHooked || !win.CanvasRenderingContext2D || !win.CanvasRenderingContext2D.prototype) {",
    "        return;",
    "      }",
    "      var cProto = win.CanvasRenderingContext2D.prototype;",
    "      if (typeof cProto.fillText !== 'function' || cProto.fillText.__mglWrapped) {",
    "        return;",
    "      }",
    "      var origFill = cProto.fillText;",
    "      var wrappedFill = function (text, x, y) {",
    "        if (!disposed && text !== null && text !== undefined) {",
    "          var str = String(text);",
    "          if (str.length > 0) {",
    "            var nx = Number(x);",
    "            var ny = Number(y);",
    "            if (!isFinite(nx)) { nx = 0; }",
    "            if (!isFinite(ny)) { ny = 0; }",
    "            var key = (this && typeof this === 'object') ? this : cProto;",
    "            var st = canvasStates.get(key);",
    "            if (!st) {",
    "              st = { buf: '', lastX: 0, lastY: 0, hasPos: false, timer: null, lastEmitted: '', lastEmittedAt: 0 };",
    "              canvasStates.set(key, st);",
    "            }",
    "            if (st.hasPos) {",
    "              var sameLine = Math.abs(ny - st.lastY) <= 6 && nx >= (st.lastX - 1);",
    "              if (!sameLine) {",
    "                flushCanvasState(st);",
    "              }",
    "            }",
    "            st.buf += str;",
    "            st.lastX = nx;",
    "            st.lastY = ny;",
    "            st.hasPos = true;",
    "            if (st.timer !== null) {",
    "              clearTimer(st.timer);",
    "            }",
    "            st.timer = setTimer(function () {",
    "              flushCanvasState(st);",
    "            }, 110);",
    "          }",
    "        }",
    "        return origFill.apply(this, arguments);",
    "      };",
    "      wrappedFill.__mglWrapped = true;",
    "      cProto.fillText = wrappedFill;",
    "      canvasHooked = true;",
    "      restorers.push(function () {",
    "        if (cProto.fillText === wrappedFill) {",
    "          cProto.fillText = origFill;",
    "        }",
    "      });",
    "    }",
    "",
    "    function isVisibleElement(el) {",
    "      var cur = el;",
    "      var depth = 0;",
    "      while (cur && depth < 32) {",
    "        if (cur.tagName && IGNORE_TAGS[String(cur.tagName).toUpperCase()]) {",
    "          return false;",
    "        }",
    "        if (cur.hidden === true) {",
    "          return false;",
    "        }",
    "        if (typeof cur.getAttribute === 'function' && cur.getAttribute('aria-hidden') === 'true') {",
    "          return false;",
    "        }",
    "        if (typeof win.getComputedStyle === 'function') {",
    "          try {",
    "            var st = win.getComputedStyle(cur);",
    "            if (st && (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0')) {",
    "              return false;",
    "            }",
    "          } catch (_e) {}",
    "        }",
    "        cur = cur.parentElement || null;",
    "        depth += 1;",
    "      }",
    "      return true;",
    "    }",
    "",
    "    function hasAncestorClass(el, clsName) {",
    "      var cur = el;",
    "      var depth = 0;",
    "      while (cur && depth < 16) {",
    "        if (typeof cur.className === 'string' && (' ' + cur.className + ' ').indexOf(' ' + clsName + ' ') !== -1) {",
    "          return true;",
    "        }",
    "        cur = cur.parentElement || null;",
    "        depth += 1;",
    "      }",
    "      return false;",
    "    }",
    "",
    "    function flushDomPending() {",
    "      domTimer = null;",
    "      var out = pendingDomText;",
    "      var outKind = pendingDomKind;",
    "      pendingDomText = '';",
    "      pendingDomKind = 'dom';",
    "      if (disposed || !out || out.length < 2) {",
    "        return;",
    "      }",
    "      var now = Date.now();",
    "      if (out === lastDomEmitted && (now - lastDomEmittedAt) < 650) {",
    "        lastDomEmittedAt = now;",
    "        return;",
    "      }",
    "      lastDomEmitted = out;",
    "      lastDomEmittedAt = now;",
    "      if (outKind === 'tyrano') {",
    "        bridgeSend({ kind: 'tyrano', speaker: readTyranoSpeaker(win.TYRANO || win.tyrano), text: out });",
    "      } else {",
    "        bridgeSend({ kind: 'dom', text: out });",
    "      }",
    "    }",
    "",
    "    function queueDomCandidate(rawStr, elHint) {",
    "      if (!rawStr) {",
    "        return;",
    "      }",
    "      if (elHint && hasAncestorClass(elHint, 'chara_name_area')) {",
    "        return;",
    "      }",
    "      var isTyranoMsg = elHint && hasAncestorClass(elHint, 'message_inner');",
    "      if (isTyranoMsg && tyranoHooked) {",
    "        return;",
    "      }",
    "      var clean = String(rawStr).replace(/\\s+/g, ' ').trim();",
    "      if (clean.length < 2 || PURE_NUM_RE.test(clean)) {",
    "        return;",
    "      }",
    "      if (isTyranoMsg) {",
    "        pendingDomKind = 'tyrano';",
    "      }",
    "      if (!pendingDomText) {",
    "        pendingDomText = clean;",
    "      } else if (clean === pendingDomText) {",
    "        // keep",
    "      } else if (clean.length > pendingDomText.length && clean.indexOf(pendingDomText) === 0) {",
    "        pendingDomText = clean;",
    "      } else if (pendingDomText.indexOf(clean) === 0) {",
    "        // ignore shorter prefix",
    "      } else {",
    "        pendingDomText = pendingDomText + (isTyranoMsg ? '' : '\\n') + clean;",
    "      }",
    "      if (domTimer !== null) {",
    "        clearTimer(domTimer);",
    "      }",
    "      domTimer = setTimer(flushDomPending, 80);",
    "    }",
    "",
    "    function tryHookDom() {",
    "      var curDoc = doc || win.document || null;",
    "      if (domObserver || !MO || !curDoc || !curDoc.body) {",
    "        return;",
    "      }",
    "      try {",
    "        domObserver = new MO(function (mutations) {",
    "          if (disposed || !mutations) {",
    "            return;",
    "          }",
    "          for (var i = 0; i < mutations.length; i++) {",
    "            var m = mutations[i];",
    "            if (!m) {",
    "              continue;",
    "            }",
    "            if (m.type === 'characterData' && m.target) {",
    "              var pEl = m.target.parentElement || null;",
    "              if (pEl && isVisibleElement(pEl)) {",
    "                var val = m.target.nodeValue !== undefined ? m.target.nodeValue : m.target.textContent;",
    "                queueDomCandidate(val, pEl);",
    "              }",
    "            } else if (m.type === 'childList' && m.addedNodes) {",
    "              for (var j = 0; j < m.addedNodes.length; j++) {",
    "                var node = m.addedNodes[j];",
    "                if (!node) {",
    "                  continue;",
    "                }",
    "                if (node.nodeType === 3) {",
    "                  var tp = node.parentElement || (m.target && m.target.nodeType === 1 ? m.target : null);",
    "                  if (tp && isVisibleElement(tp)) {",
    "                    queueDomCandidate(node.nodeValue !== undefined ? node.nodeValue : node.textContent, tp);",
    "                  }",
    "                } else if (node.nodeType === 1 && isVisibleElement(node)) {",
    "                  queueDomCandidate(node.textContent || '', node);",
    "                }",
    "              }",
    "            }",
    "          }",
    "        });",
    "        domObserver.observe(curDoc.body, { subtree: true, childList: true, characterData: true });",
    "      } catch (_e) {",
    "        domObserver = null;",
    "      }",
    "    }",
    "",
    "    function scanAll() {",
    "      if (disposed) {",
    "        return;",
    "      }",
    "      tryHookRmmv();",
    "      tryHookTyrano();",
    "      tryHookCanvas();",
    "      tryHookDom();",
    "    }",
    "",
    "    scanAll();",
    "    retryTimer = setTick(function () {",
    "      retryCount += 1;",
    "      scanAll();",
    "      if ((rmmvHooked || tyranoHooked) && canvasHooked && domObserver) {",
    "        clearTick(retryTimer);",
    "        retryTimer = null;",
    "      } else if (retryCount >= 120) {",
    "        clearTick(retryTimer);",
    "        retryTimer = null;",
    "      }",
    "    }, 500);",
    "",
    "    win.__mglHookDispose = function () {",
    "      disposed = true;",
    "      win.__mglHookInstalled = false;",
    "      if (retryTimer !== null) {",
    "        clearTick(retryTimer);",
    "        retryTimer = null;",
    "      }",
    "      if (domTimer !== null) {",
    "        clearTimer(domTimer);",
    "        domTimer = null;",
    "      }",
    "      if (domObserver) {",
    "        try {",
    "          domObserver.disconnect();",
    "        } catch (_e) {}",
    "        domObserver = null;",
    "      }",
    "      canvasStates.forEach(function (st) {",
    "        if (st && st.timer !== null) {",
    "          clearTimer(st.timer);",
    "          st.timer = null;",
    "        }",
    "      });",
    "      canvasStates.clear();",
    "      while (restorers.length > 0) {",
    "        var fn = restorers.pop();",
    "        try {",
    "          fn();",
    "        } catch (_e) {}",
    "      }",
    "      return true;",
    "    };",
    "    return true;",
    "  };",
    "",
    "  win.__mglHookInstall();",
    "})();",
  ].join("\n");

  globalThis.__MGL_WEBVIEW_PAGE_SHIM = INJECTED_PAGE_SHIM;

  const qpcPtr =
    RT.findExport("kernel32.dll", "QueryPerformanceCounter") ||
    RT.findExport("kernelbase.dll", "QueryPerformanceCounter");
  const qpfPtr =
    RT.findExport("kernel32.dll", "QueryPerformanceFrequency") ||
    RT.findExport("kernelbase.dll", "QueryPerformanceFrequency");
  if (!qpcPtr || qpcPtr.isNull() || !qpfPtr || qpfPtr.isNull()) {
    return;
  }

  // Strictly ia32 & x64 TinyCC compatible: ZERO '/' and ZERO '%' anywhere in C source.
  const C_V8_FILTER_SOURCE = [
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
    "#define RING_SIZE 32",
    "#define MAX_LAYER_B_LEN 1024",
    "#define MAX_MARKER_LEN 16384",
    "#define MIN_USER_ADDR ((uintptr_t)0x10000U)",
    "#define CH_SLASH 0x2FU",
    "",
    "typedef struct {",
    "    uint64_t dedup_ticks;",
    "    uint32_t layer_a_active;",
    "    uint32_t ring_head;",
    "    uint64_t ring_hashes[RING_SIZE];",
    "    uint64_t ring_ticks[RING_SIZE];",
    "    uint8_t ring_used[RING_SIZE];",
    "} v8_filter_state_t;",
    "",
    "extern v8_filter_state_t g_state;",
    "",
    "void init_state(void) {",
    "    uint64_t freq = 0;",
    "    qpf_fn(&freq);",
    "    if (freq == 0ULL) {",
    "        freq = 10000000ULL;",
    "    }",
    "    uint64_t ticks = (freq >> 1) * 3ULL;",
    "    g_state.dedup_ticks = (ticks > 0ULL) ? ticks : 1ULL;",
    "    g_state.layer_a_active = 0U;",
    "    g_state.ring_head = 0U;",
    "    for (int i = 0; i < RING_SIZE; i++) {",
    "        g_state.ring_hashes[i] = 0ULL;",
    "        g_state.ring_ticks[i] = 0ULL;",
    "        g_state.ring_used[i] = 0U;",
    "    }",
    "}",
    "",
    "void set_layer_a_active(int active) {",
    "    g_state.layer_a_active = (active != 0) ? 1U : 0U;",
    "}",
    "",
    "static uint64_t query_now_ticks(void) {",
    "    uint64_t counter = 0ULL;",
    "    qpc_fn(&counter);",
    "    return counter;",
    "}",
    "",
    "static uint8_t to_lower_ascii(uint8_t c) {",
    "    return (c >= 0x41U && c <= 0x5AU) ? (uint8_t)(c + 0x20U) : c;",
    "}",
    "",
    "static int is_ascii_alpha(uint8_t c) {",
    "    return (c >= 0x41U && c <= 0x5AU) || (c >= 0x61U && c <= 0x7AU);",
    "}",
    "",
    "static int is_ascii_digit(uint8_t c) {",
    "    return (c >= 0x30U && c <= 0x39U);",
    "}",
    "",
    "static int is_trim_ws(uint8_t c) {",
    "    return (c == 0x20U) || (c == 0x09U) || (c == 0x0AU) || (c == 0x0DU);",
    "}",
    "",
    "static int has_marker_prefix(const uint8_t *p, int len) {",
    "    if (len < 14) {",
    "        return 0;",
    "    }",
    "    return (p[0] == 0x5FU && p[1] == 0x5FU && p[2] == 0x4DU && p[3] == 0x47U &&",
    "            p[4] == 0x4CU && p[5] == 0x5FU && p[6] == 0x48U && p[7] == 0x4FU &&",
    "            p[8] == 0x4FU && p[9] == 0x4BU && p[10] == 0x5FU && p[11] == 0x5FU);",
    "}",
    "",
    "static int starts_with_ci(const uint8_t *p, int len, const char *lit, int lit_len) {",
    "    if (len < lit_len) {",
    "        return 0;",
    "    }",
    "    for (int i = 0; i < lit_len; i++) {",
    "        if (to_lower_ascii(p[i]) != (uint8_t)lit[i]) {",
    "            return 0;",
    "        }",
    "    }",
    "    return 1;",
    "}",
    "",
    "static int ends_with_ci(const uint8_t *p, int len, const char *lit, int lit_len) {",
    "    if (len < lit_len) {",
    "        return 0;",
    "    }",
    "    int base = len - lit_len;",
    "    for (int i = 0; i < lit_len; i++) {",
    "        if (to_lower_ascii(p[base + i]) != (uint8_t)lit[i]) {",
    "            return 0;",
    "        }",
    "    }",
    "    return 1;",
    "}",
    "",
    "static int is_url_or_path(const uint8_t *p, int len) {",
    "    if (p[0] == CH_SLASH) {",
    "        return 1;",
    "    }",
    "    if (len >= 2 && p[0] == 0x5CU && p[1] == 0x5CU) {",
    "        return 1;",
    "    }",
    "    if (len >= 2 && p[0] == 0x2EU && p[1] == CH_SLASH) {",
    "        return 1;",
    "    }",
    "    if (len >= 3 && p[0] == 0x2EU && p[1] == 0x2EU && p[2] == CH_SLASH) {",
    "        return 1;",
    "    }",
    "    if (len >= 3 && is_ascii_alpha(p[0]) && p[1] == 0x3AU && (p[2] == 0x5CU || p[2] == CH_SLASH)) {",
    "        return 1;",
    "    }",
    "    if (is_ascii_alpha(p[0])) {",
    "        int colon = -1;",
    "        int lim = (len < 22) ? len : 22;",
    "        for (int i = 1; i < lim; i++) {",
    "            uint8_t c = p[i];",
    "            if (c == 0x3AU) {",
    "                colon = i;",
    "                break;",
    "            }",
    "            if (!is_ascii_alpha(c) && !is_ascii_digit(c) && c != 0x2DU && c != 0x2BU && c != 0x2EU) {",
    "                break;",
    "            }",
    "        }",
    "        if (colon >= 2 && (colon + 2) < len && p[colon + 1] == CH_SLASH && p[colon + 2] == CH_SLASH) {",
    "            return 1;",
    "        }",
    "    }",
    "    if (starts_with_ci(p, len, \"data:\", 5) ||",
    "        starts_with_ci(p, len, \"blob:\", 5) ||",
    "        starts_with_ci(p, len, \"about:\", 6) ||",
    "        starts_with_ci(p, len, \"mailto:\", 7) ||",
    "        starts_with_ci(p, len, \"javascript:\", 11)) {",
    "        return 1;",
    "    }",
    "    if (ends_with_ci(p, len, \".js\", 3) ||",
    "        ends_with_ci(p, len, \".json\", 5) ||",
    "        ends_with_ci(p, len, \".png\", 4) ||",
    "        ends_with_ci(p, len, \".jpg\", 4) ||",
    "        ends_with_ci(p, len, \".jpeg\", 5) ||",
    "        ends_with_ci(p, len, \".webp\", 5) ||",
    "        ends_with_ci(p, len, \".ogg\", 4) ||",
    "        ends_with_ci(p, len, \".wav\", 4) ||",
    "        ends_with_ci(p, len, \".mp3\", 4) ||",
    "        ends_with_ci(p, len, \".m4a\", 4) ||",
    "        ends_with_ci(p, len, \".css\", 4) ||",
    "        ends_with_ci(p, len, \".html\", 5) ||",
    "        ends_with_ci(p, len, \".woff\", 5) ||",
    "        ends_with_ci(p, len, \".woff2\", 6)) {",
    "        return 1;",
    "    }",
    "    return 0;",
    "}",
    "",
    "int inspect_v8_buffer(const uint8_t *buf, int byte_len, int is_one_byte, int *out_start, int *out_len) {",
    "    if (!buf || ((uintptr_t)buf < MIN_USER_ADDR) || !out_start || !out_len || byte_len == 0 || byte_len < -1) {",
    "        return 0;",
    "    }",
    "    if (buf[0] == 0x5FU && buf[1] == 0x5FU) {",
    "        int mcap = (byte_len < 0 || byte_len > MAX_MARKER_LEN) ? MAX_MARKER_LEN : byte_len;",
    "        int mlen = 0;",
    "        for (int i = 0; i < mcap; i++) {",
    "            if (buf[i] == 0U) {",
    "                break;",
    "            }",
    "            mlen = i + 1;",
    "        }",
    "        if (has_marker_prefix(buf, mlen)) {",
    "            *out_start = 0;",
    "            *out_len = mlen;",
    "            return 2;",
    "        }",
    "    }",
    "",
    "    if (g_state.layer_a_active != 0U) {",
    "        return 0;",
    "    }",
    "",
    "    int bcap = (byte_len < 0) ? (MAX_LAYER_B_LEN + 1) : byte_len;",
    "    if (bcap > (MAX_LAYER_B_LEN + 1)) {",
    "        bcap = MAX_LAYER_B_LEN + 1;",
    "    }",
    "    int raw_len = 0;",
    "    for (int i = 0; i < bcap; i++) {",
    "        if (buf[i] == 0U) {",
    "            break;",
    "        }",
    "        raw_len = i + 1;",
    "    }",
    "    if (raw_len <= 0 || raw_len > MAX_LAYER_B_LEN) {",
    "        return 0;",
    "    }",
    "",
    "    int start = 0;",
    "    while (start < raw_len && is_trim_ws(buf[start])) {",
    "        start += 1;",
    "    }",
    "    int end = raw_len;",
    "    while (end > start && is_trim_ws(buf[end - 1])) {",
    "        end -= 1;",
    "    }",
    "    int tlen = end - start;",
    "    if (tlen < 2) {",
    "        return 0;",
    "    }",
    "",
    "    const uint8_t *p = buf + start;",
    "    uint8_t first = p[0];",
    "    uint8_t last = p[tlen - 1];",
    "",
    "    if (first == 0x7BU || last == 0x7DU || (first == 0x5BU && last == 0x5DU) || last == 0x3BU) {",
    "        return 0;",
    "    }",
    "    if (first == 0x3CU && (last == 0x3EU || p[1] == 0x21U || p[1] == 0x3FU || p[1] == CH_SLASH || is_ascii_alpha(p[1]))) {",
    "        return 0;",
    "    }",
    "    if (is_url_or_path(p, tlen)) {",
    "        return 0;",
    "    }",
    "    if (starts_with_ci(p, tlen, \"function \", 9) ||",
    "        starts_with_ci(p, tlen, \"function(\", 9) ||",
    "        starts_with_ci(p, tlen, \"rgba(\", 5) ||",
    "        starts_with_ci(p, tlen, \"rgb(\", 4) ||",
    "        starts_with_ci(p, tlen, \"calc(\", 5) ||",
    "        starts_with_ci(p, tlen, \"url(\", 4)) {",
    "        return 0;",
    "    }",
    "    if (tlen == 10 && starts_with_ci(p, tlen, \"use strict\", 10)) {",
    "        return 0;",
    "    }",
    "",
    "    uint64_t hash = 14695981039346656037ULL;",
    "    int char_count = 0;",
    "    int has_non_ascii = 0;",
    "    int ascii_alpha_count = 0;",
    "    int word_count = 0;",
    "    int in_word = 0;",
    "    int seen_space = 0;",
    "    int first_token_has_slash = 0;",
    "    int has_css_px = 0;",
    "",
    "    int idx = 0;",
    "    while (idx < tlen) {",
    "        uint8_t b = p[idx];",
    "        if (b < 0x20U) {",
    "            if (b != 0x09U && b != 0x0AU && b != 0x0DU) {",
    "                return 0;",
    "            }",
    "        } else if (b == 0x7FU) {",
    "            return 0;",
    "        }",
    "",
    "        if (b < 0x80U) {",
    "            hash ^= (uint64_t)b;",
    "            hash *= 1099511628211ULL;",
    "            char_count += 1;",
    "            if (is_trim_ws(b)) {",
    "                in_word = 0;",
    "                seen_space = 1;",
    "            } else {",
    "                if (!in_word) {",
    "                    word_count += 1;",
    "                    in_word = 1;",
    "                }",
    "                if (is_ascii_alpha(b)) {",
    "                    ascii_alpha_count += 1;",
    "                }",
    "                if (!seen_space && (b == CH_SLASH || b == 0x5CU)) {",
    "                    first_token_has_slash = 1;",
    "                }",
    "                if (is_ascii_digit(b) && (idx + 2) < tlen &&",
    "                    to_lower_ascii(p[idx + 1]) == 0x70U && to_lower_ascii(p[idx + 2]) == 0x78U) {",
    "                    if ((idx + 3) == tlen || is_trim_ws(p[idx + 3]) || p[idx + 3] == 0x2CU) {",
    "                        has_css_px = 1;",
    "                    }",
    "                }",
    "                if (b == 0x3DU && (idx + 1) < tlen && (p[idx + 1] == 0x3EU || p[idx + 1] == 0x3DU)) {",
    "                    return 0;",
    "                }",
    "            }",
    "            idx += 1;",
    "        } else if (is_one_byte != 0) {",
    "            if (b < 0xA0U) {",
    "                return 0;",
    "            }",
    "            hash ^= (uint64_t)b;",
    "            hash *= 1099511628211ULL;",
    "            char_count += 1;",
    "            has_non_ascii = 1;",
    "            if (!in_word) {",
    "                word_count += 1;",
    "                in_word = 1;",
    "            }",
    "            idx += 1;",
    "        } else {",
    "            int seq = 0;",
    "            if (b >= 0xC2U && b <= 0xDFU) {",
    "                seq = 2;",
    "            } else if (b >= 0xE0U && b <= 0xEFU) {",
    "                seq = 3;",
    "            } else if (b >= 0xF0U && b <= 0xF4U) {",
    "                seq = 4;",
    "            } else {",
    "                return 0;",
    "            }",
    "            if ((idx + seq) > tlen) {",
    "                return 0;",
    "            }",
    "            uint8_t b1 = p[idx + 1];",
    "            if ((b1 & 0xC0U) != 0x80U) {",
    "                return 0;",
    "            }",
    "            if ((b == 0xE0U && b1 < 0xA0U) || (b == 0xEDU && b1 >= 0xA0U) ||",
    "                (b == 0xF0U && b1 < 0x90U) || (b == 0xF4U && b1 >= 0x90U)) {",
    "                return 0;",
    "            }",
    "            for (int k = 0; k < seq; k++) {",
    "                uint8_t cb = p[idx + k];",
    "                if (k > 0 && (cb & 0xC0U) != 0x80U) {",
    "                    return 0;",
    "                }",
    "                hash ^= (uint64_t)cb;",
    "                hash *= 1099511628211ULL;",
    "            }",
    "            char_count += 1;",
    "            has_non_ascii = 1;",
    "            if (!in_word) {",
    "                word_count += 1;",
    "                in_word = 1;",
    "            }",
    "            idx += seq;",
    "        }",
    "    }",
    "",
    "    if (char_count < 2) {",
    "        return 0;",
    "    }",
    "    if (!has_non_ascii) {",
    "        if (ascii_alpha_count < 2 || word_count < 2 || first_token_has_slash || has_css_px) {",
    "            return 0;",
    "        }",
    "    }",
    "",
    "    if (hash == 0ULL) {",
    "        hash = 1ULL;",
    "    }",
    "    uint64_t now = query_now_ticks();",
    "    for (int i = 0; i < RING_SIZE; i++) {",
    "        if (g_state.ring_used[i] != 0U && g_state.ring_hashes[i] == hash) {",
    "            uint64_t prev = g_state.ring_ticks[i];",
    "            uint64_t elapsed = (now >= prev) ? (now - prev) : 0ULL;",
    "            g_state.ring_ticks[i] = now;",
    "            if (elapsed < g_state.dedup_ticks) {",
    "                return 0;",
    "            }",
    "            *out_start = start;",
    "            *out_len = tlen;",
    "            return 1;",
    "        }",
    "    }",
    "",
    "    uint32_t slot = g_state.ring_head & 31U;",
    "    g_state.ring_hashes[slot] = hash;",
    "    g_state.ring_ticks[slot] = now;",
    "    g_state.ring_used[slot] = 1U;",
    "    g_state.ring_head = (slot + 1U) & 31U;",
    "    *out_start = start;",
    "    *out_len = tlen;",
    "    return 1;",
    "}",
    "",
    "int inspect_v8_utf8_value(const void *u_ptr, const uint8_t **out_buf, int *out_len) {",
    "    if (!u_ptr || ((uintptr_t)u_ptr < MIN_USER_ADDR) || !out_buf || !out_len) {",
    "        return 0;",
    "    }",
    "    const uint8_t *str = *(const uint8_t * const *)u_ptr;",
    "    int32_t len = *(const int32_t *)((const uint8_t *)u_ptr + sizeof(void *));",
    "    if (!str || ((uintptr_t)str < MIN_USER_ADDR) || len <= 0 || len > 0x100000) {",
    "        return 0;",
    "    }",
    "    int start = 0;",
    "    int tlen = 0;",
    "    int verdict = inspect_v8_buffer(str, (int)len, 0, &start, &tlen);",
    "    if (verdict > 0) {",
    "        *out_buf = str + start;",
    "        *out_len = tlen;",
    "    }",
    "    return verdict;",
    "}",
  ].join("\n");

  let stateMem = Memory.alloc(4096);
  let scratchMem = Memory.alloc(64);
  let cm = new CModule(C_V8_FILTER_SOURCE, {
    qpc_fn: qpcPtr,
    qpf_fn: qpfPtr,
    g_state: stateMem,
  });
  RT.keepAlive(stateMem);
  RT.keepAlive(scratchMem);
  RT.keepAlive(cm);

  const initState = new NativeFunction(cm.init_state, "void", []);
  let setLayerAActiveC = new NativeFunction(cm.set_layer_a_active, "void", ["int"]);
  let inspectV8Buffer = new NativeFunction(cm.inspect_v8_buffer, "int", [
    "pointer",
    "int",
    "int",
    "pointer",
    "pointer",
  ]);
  let inspectV8Utf8Value = new NativeFunction(cm.inspect_v8_utf8_value, "int", [
    "pointer",
    "pointer",
    "pointer",
  ]);
  RT.keepAlive(setLayerAActiveC);
  RT.keepAlive(inspectV8Buffer);
  RT.keepAlive(inspectV8Utf8Value);

  initState();

  let active = true;
  let layerAActive = 0;
  let lastMarkerRaw = "";
  let lastMarkerTs = 0;
  let scanTimer = null;
  let v8InjectorListener = null;
  let v8ShimAttempted = false;
  const hookedAddrs = new Set();

  RT.registerCleanup(function () {
    active = false;
    if (scanTimer !== null) {
      clearInterval(scanTimer);
      scanTimer = null;
    }
    if (v8InjectorListener !== null) {
      try {
        v8InjectorListener.detach();
      } catch (_e) {}
      v8InjectorListener = null;
    }
    hookedAddrs.clear();
    setLayerAActiveC = null;
    inspectV8Buffer = null;
    inspectV8Utf8Value = null;
    const cmRef = cm;
    cm = null;
    stateMem = null;
    scratchMem = null;
    if (cmRef && typeof cmRef.dispose === "function") {
      try {
        cmRef.dispose();
      } catch (_e) {}
    }
  });

  function activateLayerA() {
    if (layerAActive === 0) {
      layerAActive = 1;
      if (setLayerAActiveC) {
        setLayerAActiveC(1);
      }
    }
  }

  function decodeLatin1(bufPtr, byteLen) {
    const ab = bufPtr.readByteArray(byteLen);
    if (!ab) {
      return "";
    }
    const bytes = new Uint8Array(ab);
    const chars = new Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) {
      chars[i] = String.fromCharCode(bytes[i]);
    }
    return chars.join("");
  }

  function extractJsonFromMarkerLine(rawStr) {
    if (!rawStr || typeof rawStr !== "string") {
      return null;
    }
    const idx = rawStr.indexOf(MARKER_PREFIX);
    if (idx === -1) {
      return null;
    }
    let body = rawStr.slice(idx + MARKER_LEN).trim();
    if (body.length < 2) {
      return null;
    }
    if (idx > 0 && rawStr.charAt(idx - 1) === '"') {
      const sourceTail = body.lastIndexOf('", source:');
      if (sourceTail !== -1) {
        try {
          const unescaped = JSON.parse('"' + body.slice(0, sourceTail) + '"');
          if (typeof unescaped === "string") {
            body = unescaped.trim();
          }
        } catch (_e) {}
      }
    }
    if (body.charAt(0) !== "{") {
      return null;
    }
    const lastBrace = body.lastIndexOf("}");
    if (lastBrace === -1) {
      return null;
    }
    return body.slice(0, lastBrace + 1);
  }

  function handleMarkerPayload(rawStr) {
    if (!active || RT._disposed) {
      return false;
    }
    const jsonBody = extractJsonFromMarkerLine(rawStr);
    if (!jsonBody) {
      return false;
    }
    const now = Date.now();
    if (jsonBody === lastMarkerRaw && now - lastMarkerTs < 25) {
      return true;
    }
    let parsed;
    try {
      parsed = JSON.parse(jsonBody);
    } catch (_e) {
      return false;
    }
    if (!parsed || typeof parsed !== "object" || typeof parsed.text !== "string" || parsed.text.length === 0) {
      return false;
    }

    lastMarkerRaw = jsonBody;
    lastMarkerTs = now;
    activateLayerA();

    const kind = parsed.kind;
    const speaker = typeof parsed.speaker === "string" ? parsed.speaker : "";
    const text = parsed.text;

    if (kind === "rmmv") {
      RT.emit({
        stream: "webview:rmmv_message",
        hook: "WebView:RMMV",
        turn: { role: "dialogue" },
        label: "RPG Maker MV/MZ · Lời thoại",
        speaker: speaker,
        text: text,
        encoding: "utf-8",
        autoSelect: true,
        priority: 98,
        flushMs: 20,
      });
      return true;
    }
    if (kind === "tyrano") {
      RT.emit({
        stream: "webview:tyrano_text",
        hook: "WebView:Tyrano",
        label: "TyranoScript · Lời thoại",
        speaker: speaker,
        text: text,
        encoding: "utf-8",
        autoSelect: true,
        priority: 98,
        flushMs: 20,
      });
      return true;
    }
    if (kind === "canvas") {
      RT.emit({
        stream: "webview:canvas_text",
        hook: "WebView:Canvas2D",
        label: "WebView · Canvas 2D",
        speaker: "",
        text: text,
        encoding: "utf-8",
        autoSelect: false,
        priority: 80,
        flushMs: 40,
      });
      return true;
    }
    if (kind === "dom") {
      RT.emit({
        stream: "webview:dom_text",
        hook: "WebView:DOM",
        label: "WebView · DOM HTML",
        speaker: "",
        text: text,
        encoding: "utf-8",
        autoSelect: false,
        priority: 78,
        flushMs: 80,
      });
      return true;
    }
    return false;
  }

  function emitLayerBNative(text) {
    if (!active || RT._disposed || layerAActive !== 0 || !text || text.length === 0) {
      return;
    }
    RT.emit({
      stream: "webview:v8_native",
      hook: "WebView:V8String",
      label: "WebView · V8 String",
      speaker: "",
      text: text,
      encoding: "utf-8",
      autoSelect: false,
      priority: 72,
      flushMs: 120,
    });
  }

  // Layer-A Native Receiver 1: OutputDebugStringW / OutputDebugStringA
  // Note: On Windows 10/11, OutputDebugStringW lossily converts UTF-16 to the system ANSI codepage
  // ('???' for CJK on non-Japanese locales) and internally calls OutputDebugStringA on the same thread.
  // Claiming the invocation in OutputDebugStringW prevents OutputDebugStringA from emitting lossy ANSI.
  function hookOutputDebugStrings() {
    const odsW =
      RT.findExport("kernelbase.dll", "OutputDebugStringW") ||
      RT.findExport("kernel32.dll", "OutputDebugStringW");
    if (odsW && !odsW.isNull()) {
      const keyW = odsW.toString();
      if (!hookedAddrs.has(keyW)) {
        hookedAddrs.add(keyW);
        try {
          Interceptor.attach(odsW, {
            onEnter(args) {
              if (!active || RT._disposed) {
                return;
              }
              RT.claimInvocation(this);
              const lpStr = args[0];
              if (!lpStr || lpStr.isNull()) {
                return;
              }
              try {
                const firstPair = lpStr.readU32();
                // Fast-path: 0x005f005f === L"__" or first wchar === L'[' (0x005b, Chromium CONSOLE prefix)
                if (firstPair === 0x005f005f) {
                  if (
                    lpStr.add(4).readU32() === 0x0047004d &&
                    lpStr.add(8).readU32() === 0x005f004c &&
                    lpStr.add(12).readU32() === 0x004f0048 &&
                    lpStr.add(16).readU32() === 0x004b004f &&
                    lpStr.add(20).readU32() === 0x005f005f
                  ) {
                    const str = lpStr.readUtf16String();
                    if (str) {
                      handleMarkerPayload(str);
                    }
                  }
                } else if ((firstPair & 0xffff) === 0x005b) {
                  const logLine = lpStr.readUtf16String();
                  if (logLine && logLine.indexOf(MARKER_PREFIX) !== -1) {
                    handleMarkerPayload(logLine);
                  }
                }
              } catch (_e) {}
            },
            onLeave(_retval) {
              RT.releaseInvocation(this);
            },
          });
        } catch (_e) {}
      }
    }

    const odsA =
      RT.findExport("kernelbase.dll", "OutputDebugStringA") ||
      RT.findExport("kernel32.dll", "OutputDebugStringA");
    if (odsA && !odsA.isNull()) {
      const keyA = odsA.toString();
      if (!hookedAddrs.has(keyA)) {
        hookedAddrs.add(keyA);
        try {
          Interceptor.attach(odsA, {
            onEnter(args) {
              if (!active || RT._disposed || RT.isInvocationClaimed(this)) {
                return;
              }
              const lpStr = args[0];
              if (!lpStr || lpStr.isNull()) {
                return;
              }
              try {
                const firstDw = lpStr.readU32();
                if (firstDw === 0x474d5f5f) {
                  if (
                    lpStr.add(4).readU32() === 0x4f485f4c &&
                    lpStr.add(8).readU32() === 0x5f5f4b4f
                  ) {
                    const str = lpStr.readUtf8String();
                    if (str) {
                      handleMarkerPayload(str);
                    }
                  }
                } else if ((firstDw & 0xff) === 0x5b) {
                  const logLine = lpStr.readUtf8String();
                  if (logLine && logLine.indexOf(MARKER_PREFIX) !== -1) {
                    handleMarkerPayload(logLine);
                  }
                }
              } catch (_e) {}
            },
          });
        } catch (_e) {}
      }
    }
  }

  // Layer-A + Layer-B V8 String Materializer Hooks
  function attachUtf8ValueHook(addr, symName) {
    if (!addr || addr.isNull()) {
      return;
    }
    const key = addr.toString();
    if (hookedAddrs.has(key)) {
      return;
    }
    hookedAddrs.add(key);
    const isThiscall = Process.arch === "ia32" && typeof symName === "string" && symName.indexOf("@@QAE@") !== -1;
    try {
      Interceptor.attach(addr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            this._uPtr = null;
            return;
          }
          this._uPtr = isThiscall ? this.context.ecx : args[0];
        },
        onLeave(_retval) {
          if (!active || RT._disposed || !inspectV8Utf8Value || !scratchMem) {
            return;
          }
          const uPtr = this._uPtr;
          if (!uPtr || uPtr.isNull()) {
            return;
          }
          try {
            const outBufSlot = scratchMem;
            const outLenSlot = scratchMem.add(16);
            const verdict = inspectV8Utf8Value(uPtr, outBufSlot, outLenSlot);
            if (verdict <= 0) {
              return;
            }
            const strPtr = outBufSlot.readPointer();
            const byteLen = outLenSlot.readS32();
            if (!strPtr || strPtr.isNull() || byteLen <= 0) {
              return;
            }
            const decoded = strPtr.readUtf8String(byteLen);
            if (!decoded) {
              return;
            }
            if (verdict === 2) {
              handleMarkerPayload(decoded);
            } else if (verdict === 1) {
              emitLayerBNative(decoded);
            }
          } catch (_e) {}
        },
      });
    } catch (_e) {}
  }

  function attachWriteBufferHook(addr, symName, isOneByte) {
    if (!addr || addr.isNull()) {
      return;
    }
    const key = addr.toString();
    if (hookedAddrs.has(key)) {
      return;
    }
    hookedAddrs.add(key);
    const nameStr = typeof symName === "string" ? symName : "";
    const isThiscall = Process.arch === "ia32" && nameStr.indexOf("@@QBE") !== -1;
    const hasIsolate = nameStr.indexOf("Isolate@") !== -1 || nameStr.indexOf("7Isolate") !== -1;
    const bufArgIdx = (isThiscall ? 0 : 1) + (hasIsolate ? 1 : 0);

    try {
      Interceptor.attach(addr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            this._buf = null;
            return;
          }
          const buf = args[bufArgIdx];
          this._buf = buf && !buf.isNull() ? buf : null;
        },
        onLeave(retval) {
          if (!active || RT._disposed || !inspectV8Buffer || !scratchMem) {
            return;
          }
          const buf = this._buf;
          if (!buf) {
            return;
          }
          const written = retval.toInt32();
          if (written <= 0) {
            return;
          }
          try {
            const outStartSlot = scratchMem.add(32);
            const outLenSlot = scratchMem.add(40);
            const verdict = inspectV8Buffer(buf, written, isOneByte ? 1 : 0, outStartSlot, outLenSlot);
            if (verdict <= 0) {
              return;
            }
            const startOff = outStartSlot.readS32();
            const byteLen = outLenSlot.readS32();
            if (byteLen <= 0) {
              return;
            }
            const targetPtr = startOff > 0 ? buf.add(startOff) : buf;
            const decoded = isOneByte ? decodeLatin1(targetPtr, byteLen) : targetPtr.readUtf8String(byteLen);
            if (!decoded) {
              return;
            }
            if (verdict === 2) {
              handleMarkerPayload(decoded);
            } else if (verdict === 1) {
              emitLayerBNative(decoded);
            }
          } catch (_e) {}
        },
      });
    } catch (_e) {}
  }

  // One-Shot Main-Thread V8 Shim Injector (x64 unambiguous MSVC ABI verification)
  function tryInstallOneShotV8ShimInjector(mod) {
    if (v8ShimAttempted || v8InjectorListener !== null || Process.arch !== "x64") {
      return;
    }
    let exportsList;
    try {
      exportsList = mod.enumerateExports();
    } catch (_e) {
      return;
    }

    let getCurrentAddr = null;
    let getCurrentCtxAddr = null;
    let newFromUtf8Addr = null;
    let newFromOneByteAddr = null;
    let scriptCompileAddr = null;
    let scriptRunAddr = null;

    for (let i = 0; i < exportsList.length; i++) {
      const exp = exportsList[i];
      if (!exp || exp.type !== "function" || typeof exp.name !== "string") {
        continue;
      }
      const n = exp.name;
      if (n === "?GetCurrent@Isolate@v8@@SAPEAV12@XZ") {
        getCurrentAddr = exp.address;
      } else if (n === "?GetCurrentContext@Isolate@v8@@QEAA?AV?$Local@VContext@v8@@@2@XZ") {
        getCurrentCtxAddr = exp.address;
      } else if (
        n === "?NewFromUtf8@String@v8@@SA?AV?$MaybeLocal@VString@v8@@@2@PEAVIsolate@2@PEBDW4NewStringType@2@H@Z"
      ) {
        newFromUtf8Addr = exp.address;
      } else if (
        n === "?NewFromOneByte@String@v8@@SA?AV?$MaybeLocal@VString@v8@@@2@PEAVIsolate@2@PEBEW4NewStringType@2@H@Z"
      ) {
        newFromOneByteAddr = exp.address;
      } else if (
        n ===
        "?Compile@Script@v8@@SA?AV?$MaybeLocal@VScript@v8@@@2@V?$Local@VContext@v8@@@2@V?$Local@VString@v8@@@2@PEAVScriptOrigin@2@@Z"
      ) {
        scriptCompileAddr = exp.address;
      } else if (n === "?Run@Script@v8@@QEAA?AV?$MaybeLocal@VValue@v8@@@2@V?$Local@VContext@v8@@@2@@Z") {
        scriptRunAddr = exp.address;
      }
    }

    const newStrAddr = newFromUtf8Addr || newFromOneByteAddr;
    if (!getCurrentAddr || !getCurrentCtxAddr || !newStrAddr || !scriptCompileAddr || !scriptRunAddr) {
      return;
    }

    try {
      const fnGetCurrent = new NativeFunction(getCurrentAddr, "pointer", []);
      const fnGetCurrentCtx = new NativeFunction(getCurrentCtxAddr, "pointer", ["pointer", "pointer"]);
      const fnNewStr = new NativeFunction(newStrAddr, "pointer", [
        "pointer",
        "pointer",
        "pointer",
        "int",
        "int",
      ]);
      const fnCompile = new NativeFunction(scriptCompileAddr, "pointer", [
        "pointer",
        "pointer",
        "pointer",
        "pointer",
      ]);
      const fnRun = new NativeFunction(scriptRunAddr, "pointer", ["pointer", "pointer", "pointer"]);
      const shimUtf8 = Memory.allocUtf8String(INJECTED_PAGE_SHIM);
      const slotsMem = Memory.alloc(64);
      RT.keepAlive(shimUtf8);
      RT.keepAlive(slotsMem);

      v8InjectorListener = Interceptor.attach(scriptRunAddr, {
        onEnter(args) {
          if (v8ShimAttempted || !active || RT._disposed) {
            return;
          }
          v8ShimAttempted = true;
          const listenerRef = v8InjectorListener;
          v8InjectorListener = null;
          if (listenerRef) {
            try {
              listenerRef.detach();
            } catch (_e) {}
          }
          try {
            const isolate = fnGetCurrent();
            if (!isolate || isolate.isNull()) {
              return;
            }
            const ctxSlot = slotsMem;
            ctxSlot.writePointer(ptr(0));
            fnGetCurrentCtx(isolate, ctxSlot);
            const ctxVal = ctxSlot.readPointer();
            if (!ctxVal || ctxVal.isNull()) {
              return;
            }
            // Runtime ABI proof: compare caller's Local<Context> arg (args[2]) against ctxSlot
            const callerCtxArg = args[2];
            let passLocalByPtr = false;
            if (callerCtxArg.equals(ctxVal)) {
              passLocalByPtr = false;
            } else if (!callerCtxArg.isNull() && callerCtxArg.readPointer().equals(ctxVal)) {
              passLocalByPtr = true;
            } else {
              return;
            }

            const strSlot = slotsMem.add(16);
            strSlot.writePointer(ptr(0));
            fnNewStr(strSlot, isolate, shimUtf8, 0, -1);
            const strVal = strSlot.readPointer();
            if (!strVal || strVal.isNull()) {
              return;
            }

            const scriptSlot = slotsMem.add(32);
            scriptSlot.writePointer(ptr(0));
            const ctxArg = passLocalByPtr ? ctxSlot : ctxVal;
            const strArg = passLocalByPtr ? strSlot : strVal;
            fnCompile(scriptSlot, ctxArg, strArg, ptr(0));
            const scriptVal = scriptSlot.readPointer();
            if (!scriptVal || scriptVal.isNull()) {
              return;
            }

            const outValSlot = slotsMem.add(48);
            outValSlot.writePointer(ptr(0));
            fnRun(scriptVal, outValSlot, ctxArg);
          } catch (_e) {
            // Gracefully fall back to Layer-B CModule filter on any V8 ABI mismatch.
          }
        },
      });
    } catch (_e) {
      v8InjectorListener = null;
    }
  }

  function collectCandidateModules() {
    const names = ["nw.dll", "node.dll", "libnode.dll", "electron.exe"];
    const cfg = globalThis.__MGL_WEBVIEW_TEST_CONFIG;
    if (cfg && typeof cfg === "object") {
      const extra = Array.isArray(cfg.extraModules)
        ? cfg.extraModules
        : Array.isArray(cfg.modules)
          ? cfg.modules
          : [];
      for (let i = 0; i < extra.length; i++) {
        if (typeof extra[i] === "string" && extra[i].length > 0) {
          names.push(extra[i]);
        }
      }
    }

    const result = [];
    const seenBases = new Set();
    for (let i = 0; i < names.length; i++) {
      const mod = RT.findModule(names[i]);
      if (mod && mod.base) {
        const bKey = mod.base.toString();
        if (!seenBases.has(bKey)) {
          seenBases.add(bKey);
          result.push(mod);
        }
      }
    }

    try {
      const allMods = Process.enumerateModules();
      if (allMods && allMods.length > 0 && allMods[0] && allMods[0].base) {
        const mainMod = allMods[0];
        const mainKey = mainMod.base.toString();
        if (!seenBases.has(mainKey)) {
          seenBases.add(mainKey);
          result.push(mainMod);
        }
      }
    } catch (_e) {}

    return result;
  }

  function applyDirectTestTargets() {
    const cfg = globalThis.__MGL_WEBVIEW_TEST_CONFIG;
    if (!cfg || typeof cfg !== "object") {
      return;
    }
    if (Array.isArray(cfg.utf8ValueTargets)) {
      for (let i = 0; i < cfg.utf8ValueTargets.length; i++) {
        attachUtf8ValueHook(ptr(cfg.utf8ValueTargets[i]), "??0Utf8Value@String@v8@@");
      }
    }
    if (Array.isArray(cfg.writeUtf8Targets)) {
      for (let i = 0; i < cfg.writeUtf8Targets.length; i++) {
        attachWriteBufferHook(ptr(cfg.writeUtf8Targets[i]), "?WriteUtf8@String@v8@@Isolate@", false);
      }
    }
    if (Array.isArray(cfg.writeOneByteTargets)) {
      for (let i = 0; i < cfg.writeOneByteTargets.length; i++) {
        attachWriteBufferHook(ptr(cfg.writeOneByteTargets[i]), "?WriteOneByte@String@v8@@Isolate@", true);
      }
    }
  }

  function scanAndInstallHooks() {
    if (!active || RT._disposed) {
      return 0;
    }
    hookOutputDebugStrings();
    applyDirectTestTargets();

    const mods = collectCandidateModules();
    let v8Found = 0;
    for (let m = 0; m < mods.length; m++) {
      const mod = mods[m];
      let exportsList;
      try {
        exportsList = mod.enumerateExports();
      } catch (_e) {
        continue;
      }
      for (let i = 0; i < exportsList.length; i++) {
        const exp = exportsList[i];
        if (!exp || exp.type !== "function" || typeof exp.name !== "string") {
          continue;
        }
        const name = exp.name;
        if (
          name.indexOf("??0Utf8Value@String@v8@@") === 0 ||
          /^_ZN2v86String9Utf8ValueC[12]E/.test(name)
        ) {
          attachUtf8ValueHook(exp.address, name);
          v8Found += 1;
        } else if (
          name.indexOf("?WriteUtf8@String@v8@@") === 0 ||
          name.indexOf("?WriteUtf8V2@String@v8@@") === 0 ||
          /^_ZNK2v86String9WriteUtf8/.test(name)
        ) {
          attachWriteBufferHook(exp.address, name, false);
          v8Found += 1;
        } else if (
          name.indexOf("?WriteOneByte@String@v8@@") === 0 ||
          name.indexOf("?WriteOneByteV2@String@v8@@") === 0 ||
          /^_ZNK2v86String12WriteOneByte/.test(name)
        ) {
          attachWriteBufferHook(exp.address, name, true);
          v8Found += 1;
        }
      }
      if (layerAActive === 0) {
        tryInstallOneShotV8ShimInjector(mod);
      }
    }
    return v8Found;
  }

  const initialCount = scanAndInstallHooks();
  if (initialCount === 0) {
    let retries = 0;
    scanTimer = setInterval(function () {
      retries += 1;
      const found = scanAndInstallHooks();
      if (found > 0 || retries >= 10 || !active || RT._disposed) {
        if (scanTimer !== null) {
          clearInterval(scanTimer);
          scanTimer = null;
        }
      }
    }, 500);
  }
})();
