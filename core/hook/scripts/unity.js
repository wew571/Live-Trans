(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const TEST_CFG =
    typeof globalThis.__MGL_UNITY_TEST_CONFIG === "object" &&
    globalThis.__MGL_UNITY_TEST_CONFIG !== null
      ? globalThis.__MGL_UNITY_TEST_CONFIG
      : null;

  const COALESCE_MS =
    TEST_CFG && typeof TEST_CFG.coalesceMs === "number" && TEST_CFG.coalesceMs >= 10
      ? TEST_CFG.coalesceMs
      : 110;
  const RETRY_INTERVAL_MS =
    TEST_CFG && typeof TEST_CFG.retryIntervalMs === "number" && TEST_CFG.retryIntervalMs >= 10
      ? TEST_CFG.retryIntervalMs
      : 500;
  const MAX_RETRY_ATTEMPTS =
    TEST_CFG && typeof TEST_CFG.maxRetries === "number" && TEST_CFG.maxRetries >= 0
      ? TEST_CFG.maxRetries
      : 10;

  const SAME_STREAM_EMIT_GAP_MS = 16;
  const WIDGET_REPEAT_SUPPRESS_MS = 2500;
  const MAX_CACHE_ENTRIES = 1024;
  const MAX_WIDGET_IDS = 4096;
  const MAX_ASSEMBLIES = 4096;
  const MAX_STRING_CHARS = 4096;
  const MIN_VALID_USER_PTR = ptr("0x10000");

  const PTR_SIZE = Process.pointerSize;
  const STRING_LEN_OFFSET = PTR_SIZE * 2;
  const STRING_CHARS_OFFSET = STRING_LEN_OFFSET + 4;

  const DEFAULT_IL2CPP_MODULES = ["GameAssembly.dll"];
  const DEFAULT_MONO_MODULES = ["mono-2.0-bdwgc.dll", "mono.dll", "mono-2.0-sgen.dll"];

  const MONO_FALLBACK_ASSEMBLIES = [
    "Unity.TextMeshPro",
    "Unity.TextMeshPro.dll",
    "UnityEngine.UI",
    "UnityEngine.UI.dll",
    "UnityEngine.TextRenderingModule",
    "UnityEngine.TextRenderingModule.dll",
    "UnityEngine",
    "UnityEngine.dll",
    "Assembly-CSharp",
    "Assembly-CSharp.dll",
  ];

  const UNITY_TARGETS = [
    {
      ns: "TMPro",
      cls: "TMP_Text",
      method: "set_text",
      argc: 1,
      kind: "tmp_text",
      hookName: "Unity:TMP_Text.set_text",
      uiTitle: "Unity · TMP",
    },
    {
      ns: "TMPro",
      cls: "TextMeshProUGUI",
      method: "set_text",
      argc: 1,
      kind: "tmp_text",
      hookName: "Unity:TextMeshProUGUI.set_text",
      uiTitle: "Unity · TMP",
    },
    {
      ns: "TMPro",
      cls: "TextMeshPro",
      method: "set_text",
      argc: 1,
      kind: "tmp_text",
      hookName: "Unity:TextMeshPro.set_text",
      uiTitle: "Unity · TMP",
    },
    {
      ns: "UnityEngine.UI",
      cls: "Text",
      method: "set_text",
      argc: 1,
      kind: "ui_text",
      hookName: "Unity:UI.Text.set_text",
      uiTitle: "Unity · UI Text",
    },
    {
      ns: "UnityEngine",
      cls: "TextMesh",
      method: "set_text",
      argc: 1,
      kind: "ui_text",
      hookName: "Unity:TextMesh.set_text",
      uiTitle: "Unity · TextMesh",
    },
  ];

  const TMP_SIMPLE_TAGS =
    "b|i|u|s|sup|sub|nobr|allcaps|smallcaps|lowercase|uppercase|page|strikethrough";
  const TMP_PARAM_TAGS =
    "color|size|alpha|mark|cspace|mspace|line-height|line-indent|margin|pos|space" +
    "|voffset|width|indent|align|font|font-weight|material|sprite|link|gradient" +
    "|rotate|scale|style";
  const TMP_TAG_STRIP_RE = new RegExp(
    "<#[0-9a-fA-F]{3,8}>" +
      "|</(?:" +
      TMP_SIMPLE_TAGS +
      "|" +
      TMP_PARAM_TAGS +
      ")\\s*>" +
      "|<(?:(?:" +
      TMP_SIMPLE_TAGS +
      ")(?:\\s*/?|=[^<>]*|\\s+[A-Za-z_:][\\w:.-]*\\s*=[^<>]*)" +
      "|(?:" +
      TMP_PARAM_TAGS +
      ")(?:\\s+[^<>]*|=[^<>]*)?/?)>",
    "gi"
  );

  const INTERNAL_UNITY_UI_PREFIX_RE = /^(?:TMPro\.|UnityEngine\.UI\.|UnityEngine\.TextMesh[:.])/i;

  let active = true;
  let retryTimer = null;
  let retryCount = 0;

  const cStringCache = new Map();
  const hookedAddresses = new Set();
  const seenMonoMethods = new Set();
  const reentrantWidgets = new Set();
  const pendingByWidget = new Map();
  const lastByWidget = new Map();
  const widgetIds = new Map();
  let nextWidgetId = 0;

  // The native instance never leaves this adapter. A reused slot after clear
  // gets a new generation so a late timer cannot revive the previous text.
  function widgetSource(key, op) {
    let widget = widgetIds.get(key);
    if (!widget) {
      if (op === "clear") return null;
      if (widgetIds.size >= MAX_WIDGET_IDS) {
        // Capacity pressure is not evidence that a visible widget disappeared:
        // never emit clear on eviction, and prefer cleared or non-pending LRU entries.
        let evicted = false;
        for (const [oldKey, old] of widgetIds) {
          if (old.cleared) {
            widgetIds.delete(oldKey);
            evicted = true;
            break;
          }
        }
        if (!evicted) {
          for (const oldKey of widgetIds.keys()) {
            if (!pendingByWidget.has(oldKey)) {
              widgetIds.delete(oldKey);
              evicted = true;
              break;
            }
          }
        }
        if (!evicted) {
          const oldestKey = widgetIds.keys().next().value;
          if (oldestKey !== undefined) widgetIds.delete(oldestKey);
        }
      }
      widget = { id: String(++nextWidgetId), generation: 1, seq: 0, cleared: false };
    }
    if (widget.cleared) {
      if (op === "clear") return null;
      widget.generation++;
      widget.cleared = false;
    }
    widgetIds.delete(key);
    widgetIds.set(key, widget);
    widget.cleared = op === "clear";
    return { object_id: widget.id, generation: widget.generation, seq: ++widget.seq, op: op };
  }

  function clearWidget(key, stream) {
    const entry = pendingByWidget.get(key);
    if (entry && entry.timer !== null) clearTimeout(entry.timer);
    pendingByWidget.delete(key);
    lastByWidget.delete(key);
    const source = widgetSource(key, "clear");
    if (source) RT.emit({ stream: stream, source: source });
  }
  const streamQueues = new Map();
  const monoPmipCache = new Map();

  function getCStringPtr(str) {
    let cached = cStringCache.get(str);
    if (cached) {
      return cached;
    }
    const buf = Memory.alloc(str.length * 4 + 4);
    buf.writeUtf8String(str);
    RT.keepAlive(buf);
    cStringCache.set(str, buf);
    return buf;
  }

  function toNativePtr(val) {
    if (!val) {
      return null;
    }
    if (val instanceof NativePointer) {
      return val.isNull() ? null : val;
    }
    if (typeof val === "string" || typeof val === "number") {
      try {
        const p = ptr(val);
        return p.isNull() ? null : p;
      } catch (_e) {
        return null;
      }
    }
    return null;
  }

  function resolveExport(mod, overrideMap, sym) {
    if (overrideMap && Object.prototype.hasOwnProperty.call(overrideMap, sym)) {
      const ov = toNativePtr(overrideMap[sym]);
      if (ov) {
        return ov;
      }
    }
    if (!mod) {
      return null;
    }
    try {
      const p = mod.findExportByName(sym);
      return p && !p.isNull() ? p : null;
    } catch (_e) {
      return null;
    }
  }

  function findFirstLoadedModule(candidates) {
    for (let i = 0; i < candidates.length; i++) {
      const mod = RT.findModule(candidates[i]);
      if (mod) {
        return mod;
      }
    }
    return null;
  }

  function pruneMapFifo(map, maxEntries) {
    while (map.size >= maxEntries) {
      const oldestKey = map.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      map.delete(oldestKey);
    }
  }

  function extractVisibleText(raw) {
    if (!raw) {
      return "";
    }
    return raw.indexOf("<") === -1 ? raw : raw.replace(TMP_TAG_STRIP_RE, "");
  }

  function readUnityString(strPtr) {
    if (!strPtr || strPtr.isNull()) {
      return null;
    }
    try {
      if (strPtr.compare(MIN_VALID_USER_PTR) < 0) {
        return null;
      }
      const len = strPtr.add(STRING_LEN_OFFSET).readS32();
      if (len === 0) {
        return "";
      }
      if (len < 0 || len > MAX_STRING_CHARS) {
        return null;
      }
      return strPtr.add(STRING_CHARS_OFFSET).readUtf16String(len);
    } catch (_e) {
      return null;
    }
  }

  function formatMonoPmipSymbol(rawStr) {
    if (!rawStr || typeof rawStr !== "string") {
      return null;
    }
    let s = rawStr.trim();
    if (s.length === 0) {
      return null;
    }
    s = s.replace(/\s*\+\s*0x[0-9a-fA-F]+[\s\S]*$/, "");
    s = s.replace(/\s*\[[^\]]*\][\s\S]*$/, "");
    s = s.replace(/^\(wrapper\s+[^)]*\)\s*/i, "");
    s = s.replace(/\s*\([^)]*\)\s*$/, "");
    s = s.trim();
    return s.length > 0 ? s : null;
  }

  function queryMonoPmipCached(monoPmipFn, ip) {
    if (!monoPmipFn || !ip || ip.isNull()) {
      return null;
    }
    const key = ip.toString();
    if (monoPmipCache.has(key)) {
      return monoPmipCache.get(key);
    }
    let parsed = null;
    try {
      const cstrPtr = monoPmipFn(ip);
      if (cstrPtr && !cstrPtr.isNull()) {
        const raw = cstrPtr.readUtf8String();
        parsed = formatMonoPmipSymbol(raw);
      }
    } catch (_e) {
      parsed = null;
    }
    pruneMapFifo(monoPmipCache, MAX_CACHE_ENTRIES);
    monoPmipCache.set(key, parsed);
    return parsed;
  }

  function resolveMonoCallerSite(monoPmipFn, context, returnAddr) {
    if (!monoPmipFn) {
      return "mono_jit";
    }
    const directSym = queryMonoPmipCached(monoPmipFn, returnAddr);
    if (directSym && !INTERNAL_UNITY_UI_PREFIX_RE.test(directSym)) {
      return directSym;
    }
    if (context) {
      try {
        const frames = Thread.backtrace(context, Backtracer.FUZZY);
        const limit = Math.min(frames.length, 6);
        for (let i = 0; i < limit; i++) {
          const sym = queryMonoPmipCached(monoPmipFn, frames[i]);
          if (sym && !INTERNAL_UNITY_UI_PREFIX_RE.test(sym)) {
            return sym;
          }
        }
      } catch (_e) {
        // Fall through to directSym or mono_jit fallback.
      }
    }
    return directSym || "mono_jit";
  }

  function emitToRuntimeNow(item) {
    if (!active || RT._disposed) {
      return;
    }
    RT.emit({
      stream: item.stream,
      hook: item.hook,
      label: item.label,
      text: item.text,
      source: item.source,
      encoding: "utf-16-le",
      flushMs: 0,
      autoSelect: false,
      priority: 0,
    });
  }

  function scheduleStreamQueueDrain(stream, qState) {
    if (qState.timer !== null) {
      clearTimeout(qState.timer);
    }
    qState.timer = setTimeout(function () {
      qState.timer = null;
      if (!active || RT._disposed) {
        qState.items.length = 0;
        qState.busy = false;
        return;
      }
      if (qState.items.length === 0) {
        qState.busy = false;
        streamQueues.delete(stream);
        return;
      }
      const nextItem = qState.items.shift();
      emitToRuntimeNow(nextItem);
      scheduleStreamQueueDrain(stream, qState);
    }, SAME_STREAM_EMIT_GAP_MS);
  }

  function enqueueStreamEmit(item) {
    if (!active || RT._disposed) {
      return;
    }
    let qState = streamQueues.get(item.stream);
    if (!qState || !qState.busy) {
      qState = { busy: true, timer: null, items: [] };
      streamQueues.set(item.stream, qState);
      emitToRuntimeNow(item);
      scheduleStreamQueueDrain(item.stream, qState);
      return;
    }
    qState.items.push(item);
  }

  function flushWidgetPending(widgetKey) {
    const entry = pendingByWidget.get(widgetKey);
    if (!entry) {
      return;
    }
    pendingByWidget.delete(widgetKey);
    if (entry.timer !== null) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }
    if (!active || RT._disposed || !entry.text || entry.text.trim().length === 0) {
      return;
    }
    const now = Date.now();
    const prev = lastByWidget.get(widgetKey);
    if (
      prev &&
      (prev.text === entry.text || (entry.visText.length > 0 && prev.visText === entry.visText)) &&
      now - prev.ts < WIDGET_REPEAT_SUPPRESS_MS
    ) {
      prev.ts = now;
      return;
    }
    pruneMapFifo(lastByWidget, MAX_CACHE_ENTRIES);
    lastByWidget.set(widgetKey, {
      text: entry.text,
      visText: entry.visText,
      ts: now,
    });
    // Identified widgets already have independent timers. Only legacy text
    // needs the stream queue to avoid concatenation in the character buffer.
    const deliver = entry.source ? emitToRuntimeNow : enqueueStreamEmit;
    deliver({
      source: entry.source,
      stream: entry.stream,
      hook: entry.hook,
      label: entry.label,
      text: entry.text,
    });
  }

  function scheduleWidgetTimer(widgetKey, entry) {
    if (entry.timer !== null) {
      clearTimeout(entry.timer);
    }
    entry.timer = setTimeout(function () {
      entry.timer = null;
      if (pendingByWidget.get(widgetKey) === entry) flushWidgetPending(widgetKey);
    }, COALESCE_MS);
  }

  function recordWidgetText(target, callerSite, instanceKey, rawText) {
    if (!active || RT._disposed) {
      return;
    }
    const stream = "unity:" + target.kind + "|" + callerSite;
    const widgetKey = stream + "#" + instanceKey;

    const identified = instanceKey !== "0x0";
    if (rawText.length === 0 || rawText.trim().length === 0) {
      if (identified) {
        clearWidget(widgetKey, stream);
        return;
      }
      if (pendingByWidget.has(widgetKey)) {
        flushWidgetPending(widgetKey);
      }
      lastByWidget.delete(widgetKey);
      return;
    }

    const visText = extractVisibleText(rawText).trim();
    if (visText.length === 0) {
      return;
    }

    const existing = pendingByWidget.get(widgetKey);
    if (existing) {
      if (rawText === existing.text) {
        // Identical 60-FPS MonoBehaviour.Update() redraw while pending: do not push deadline out.
        return;
      }
      if (visText.length >= existing.visText.length && visText.startsWith(existing.visText)) {
        // Progressive typewriter extension (including closing rich-text tags or <alpha=#00> reveal).
        if (identified) existing.source = widgetSource(widgetKey, "update");
        existing.text = rawText;
        existing.visText = visText;
        scheduleWidgetTimer(widgetKey, existing);
        return;
      }
      if (existing.visText.length > visText.length && existing.visText.startsWith(visText)) {
        // Shorter prefix redraw on same widget; retain fuller text.
        return;
      }
      if (identified) {
        if (existing.timer !== null) clearTimeout(existing.timer);
        pendingByWidget.delete(widgetKey);
      } else {
        flushWidgetPending(widgetKey);
      }
    } else {
      const now = Date.now();
      const prev = lastByWidget.get(widgetKey);
      if (
        prev &&
        (prev.text === rawText || prev.visText === visText) &&
        now - prev.ts < WIDGET_REPEAT_SUPPRESS_MS
      ) {
        prev.ts = now;
        return;
      }
    }

    const entry = {
      stream: stream,
      source: identified ? widgetSource(widgetKey, "update") : null,
      hook: target.hookName,
      label: target.uiTitle + " (" + callerSite + ")",
      text: rawText,
      visText: visText,
      timer: null,
    };
    pendingByWidget.set(widgetKey, entry);
    scheduleWidgetTimer(widgetKey, entry);
  }

  function attachSetTextHook(methodPtr, target, runtimeMode, monoPmipFn) {
    if (!methodPtr || methodPtr.isNull() || methodPtr.compare(MIN_VALID_USER_PTR) < 0) {
      return false;
    }
    const addrKey = methodPtr.toString();
    if (hookedAddresses.has(addrKey)) {
      return true;
    }
    try {
      Interceptor.attach(methodPtr, {
        onEnter(args) {
          if (!active || RT._disposed) {
            return;
          }
          let thisPtr;
          let strPtr;
          try {
            thisPtr = args[0];
            strPtr = args[1];
          } catch (_e) {
            return;
          }
          const instanceKey = thisPtr && !thisPtr.isNull() ? thisPtr.toString() : "0x0";
          const reentrantKey = String(this.threadId || 0) + ":" + instanceKey;
          if (reentrantWidgets.has(reentrantKey)) {
            return;
          }
          reentrantWidgets.add(reentrantKey);
          this._mglUnityReentrantKey = reentrantKey;
          RT.claimInvocation(this);

          const text = readUnityString(strPtr);
          if (text === null) {
            return;
          }

          const callerSite =
            runtimeMode === "mono"
              ? resolveMonoCallerSite(monoPmipFn, this.context, this.returnAddress)
              : RT.callerTag(this.context, this.returnAddress);

          recordWidgetText(target, callerSite, instanceKey, text);
        },
        onLeave(_retval) {
          if (this._mglUnityReentrantKey) {
            reentrantWidgets.delete(this._mglUnityReentrantKey);
            this._mglUnityReentrantKey = null;
          }
          RT.releaseInvocation(this);
        },
      });
      hookedAddresses.add(addrKey);
      return true;
    } catch (_e) {
      return false;
    }
  }

  function tryInstallIl2Cpp() {
    const overrideMap = TEST_CFG && TEST_CFG.il2cppExports ? TEST_CFG.il2cppExports : null;
    const modCandidates =
      TEST_CFG && Array.isArray(TEST_CFG.il2cppModules) && TEST_CFG.il2cppModules.length > 0
        ? TEST_CFG.il2cppModules
        : DEFAULT_IL2CPP_MODULES;
    const mod = findFirstLoadedModule(modCandidates);
    if (!mod && !overrideMap) {
      return 0;
    }

    const pDomainGet = resolveExport(mod, overrideMap, "il2cpp_domain_get");
    const pGetAssemblies = resolveExport(mod, overrideMap, "il2cpp_domain_get_assemblies");
    const pGetImage = resolveExport(mod, overrideMap, "il2cpp_assembly_get_image");
    const pClassFromName = resolveExport(mod, overrideMap, "il2cpp_class_from_name");
    const pMethodFromName = resolveExport(mod, overrideMap, "il2cpp_class_get_method_from_name");

    if (!pDomainGet || !pGetAssemblies || !pGetImage || !pClassFromName || !pMethodFromName) {
      return 0;
    }

    const pThreadAttach = resolveExport(mod, overrideMap, "il2cpp_thread_attach");
    const pThreadCurrent = resolveExport(mod, overrideMap, "il2cpp_thread_current");

    const il2cppDomainGet = RT.keepAlive(new NativeFunction(pDomainGet, "pointer", []));
    const il2cppGetAssemblies = RT.keepAlive(
      new NativeFunction(pGetAssemblies, "pointer", ["pointer", "pointer"])
    );
    const il2cppGetImage = RT.keepAlive(new NativeFunction(pGetImage, "pointer", ["pointer"]));
    const il2cppClassFromName = RT.keepAlive(
      new NativeFunction(pClassFromName, "pointer", ["pointer", "pointer", "pointer"])
    );
    const il2cppMethodFromName = RT.keepAlive(
      new NativeFunction(pMethodFromName, "pointer", ["pointer", "pointer", "int"])
    );

    let domain;
    try {
      domain = il2cppDomainGet();
    } catch (_e) {
      return 0;
    }
    if (!domain || domain.isNull()) {
      return 0;
    }

    if (pThreadAttach) {
      try {
        let alreadyAttached = false;
        if (pThreadCurrent) {
          const il2cppThreadCurrent = new NativeFunction(pThreadCurrent, "pointer", []);
          const cur = il2cppThreadCurrent();
          alreadyAttached = Boolean(cur && !cur.isNull());
        }
        if (!alreadyAttached) {
          const il2cppThreadAttach = new NativeFunction(pThreadAttach, "pointer", ["pointer"]);
          il2cppThreadAttach(domain);
        }
      } catch (_e) {
        // Proceed even if thread attach is unnecessary on metadata-only lookups.
      }
    }

    const sizeOut = Memory.alloc(8);
    let assembliesPtr;
    try {
      assembliesPtr = il2cppGetAssemblies(domain, sizeOut);
    } catch (_e) {
      return 0;
    }
    if (!assembliesPtr || assembliesPtr.isNull()) {
      return 0;
    }

    const rawCount =
      PTR_SIZE === 8 ? sizeOut.readU64().toNumber() : sizeOut.readU32();
    if (rawCount <= 0) {
      return 0;
    }
    const count = Math.min(rawCount, MAX_ASSEMBLIES);

    let hookedCount = 0;
    for (let i = 0; i < count; i++) {
      let image = null;
      try {
        const asmPtr = assembliesPtr.add(i * PTR_SIZE).readPointer();
        if (!asmPtr || asmPtr.isNull()) {
          continue;
        }
        image = il2cppGetImage(asmPtr);
      } catch (_e) {
        image = null;
      }
      if (!image || image.isNull()) {
        continue;
      }

      for (let t = 0; t < UNITY_TARGETS.length; t++) {
        const target = UNITY_TARGETS[t];
        try {
          const klass = il2cppClassFromName(
            image,
            getCStringPtr(target.ns),
            getCStringPtr(target.cls)
          );
          if (!klass || klass.isNull()) {
            continue;
          }
          const methodInfo = il2cppMethodFromName(
            klass,
            getCStringPtr(target.method),
            target.argc
          );
          if (!methodInfo || methodInfo.isNull()) {
            continue;
          }
          const methodPtr = methodInfo.readPointer();
          if (methodPtr && !methodPtr.isNull()) {
            if (attachSetTextHook(methodPtr, target, "il2cpp", null)) {
              hookedCount += 1;
            }
          }
        } catch (_e) {
          // Continue scanning remaining targets and assemblies safely.
        }
      }
    }

    return hookedCount;
  }

  function tryInstallMono() {
    const overrideMap = TEST_CFG && TEST_CFG.monoExports ? TEST_CFG.monoExports : null;
    const modCandidates =
      TEST_CFG && Array.isArray(TEST_CFG.monoModules) && TEST_CFG.monoModules.length > 0
        ? TEST_CFG.monoModules
        : DEFAULT_MONO_MODULES;
    const mod = findFirstLoadedModule(modCandidates);
    if (!mod && !overrideMap) {
      return 0;
    }

    const pGetRootDomain = resolveExport(mod, overrideMap, "mono_get_root_domain");
    const pThreadAttach = resolveExport(mod, overrideMap, "mono_thread_attach");
    const pAsmForeach = resolveExport(mod, overrideMap, "mono_assembly_foreach");
    const pDomainAsmOpen = resolveExport(mod, overrideMap, "mono_domain_assembly_open");
    const pAsmGetImage = resolveExport(mod, overrideMap, "mono_assembly_get_image");
    const pClassFromName = resolveExport(mod, overrideMap, "mono_class_from_name");
    const pMethodFromName = resolveExport(mod, overrideMap, "mono_class_get_method_from_name");
    const pCompileMethod = resolveExport(mod, overrideMap, "mono_compile_method");

    if (
      !pGetRootDomain ||
      !pThreadAttach ||
      (!pAsmForeach && !pDomainAsmOpen) ||
      !pAsmGetImage ||
      !pClassFromName ||
      !pMethodFromName ||
      !pCompileMethod
    ) {
      return 0;
    }

    const pMonoPmip = resolveExport(mod, overrideMap, "mono_pmip");

    const monoGetRootDomain = RT.keepAlive(new NativeFunction(pGetRootDomain, "pointer", []));
    const monoThreadAttach = RT.keepAlive(
      new NativeFunction(pThreadAttach, "pointer", ["pointer"])
    );
    const monoAsmGetImage = RT.keepAlive(
      new NativeFunction(pAsmGetImage, "pointer", ["pointer"])
    );
    const monoClassFromName = RT.keepAlive(
      new NativeFunction(pClassFromName, "pointer", ["pointer", "pointer", "pointer"])
    );
    const monoMethodFromName = RT.keepAlive(
      new NativeFunction(pMethodFromName, "pointer", ["pointer", "pointer", "int"])
    );
    const monoCompileMethod = RT.keepAlive(
      new NativeFunction(pCompileMethod, "pointer", ["pointer"])
    );
    const monoPmipFn = pMonoPmip
      ? RT.keepAlive(new NativeFunction(pMonoPmip, "pointer", ["pointer"]))
      : null;

    let domain;
    try {
      domain = monoGetRootDomain();
    } catch (_e) {
      return 0;
    }
    if (!domain || domain.isNull()) {
      return 0;
    }

    try {
      monoThreadAttach(domain);
    } catch (_e) {
      return 0;
    }

    const assemblies = [];
    const seenAsmKeys = new Set();

    if (pAsmForeach) {
      try {
        const monoAsmForeach = new NativeFunction(pAsmForeach, "void", ["pointer", "pointer"]);
        const collectCb = new NativeCallback(
          function (asmPtr, _userData) {
            if (asmPtr && !asmPtr.isNull() && assemblies.length < MAX_ASSEMBLIES) {
              const k = asmPtr.toString();
              if (!seenAsmKeys.has(k)) {
                seenAsmKeys.add(k);
                assemblies.push(asmPtr);
              }
            }
          },
          "void",
          ["pointer", "pointer"]
        );
        monoAsmForeach(collectCb, ptr(0));
      } catch (_e) {
        // Fall through to mono_domain_assembly_open if available.
      }
    }

    if (assemblies.length === 0 && pDomainAsmOpen) {
      try {
        const monoDomainAsmOpen = new NativeFunction(pDomainAsmOpen, "pointer", [
          "pointer",
          "pointer",
        ]);
        for (let i = 0; i < MONO_FALLBACK_ASSEMBLIES.length; i++) {
          const asmPtr = monoDomainAsmOpen(domain, getCStringPtr(MONO_FALLBACK_ASSEMBLIES[i]));
          if (asmPtr && !asmPtr.isNull()) {
            const k = asmPtr.toString();
            if (!seenAsmKeys.has(k)) {
              seenAsmKeys.add(k);
              assemblies.push(asmPtr);
            }
          }
        }
      } catch (_e) {
        // Ignore fallback open errors.
      }
    }

    if (assemblies.length === 0) {
      return 0;
    }

    let hookedCount = 0;
    for (let i = 0; i < assemblies.length; i++) {
      let image = null;
      try {
        image = monoAsmGetImage(assemblies[i]);
      } catch (_e) {
        image = null;
      }
      if (!image || image.isNull()) {
        continue;
      }

      for (let t = 0; t < UNITY_TARGETS.length; t++) {
        const target = UNITY_TARGETS[t];
        try {
          const klass = monoClassFromName(
            image,
            getCStringPtr(target.ns),
            getCStringPtr(target.cls)
          );
          if (!klass || klass.isNull()) {
            continue;
          }
          const monoMethod = monoMethodFromName(
            klass,
            getCStringPtr(target.method),
            target.argc
          );
          if (!monoMethod || monoMethod.isNull()) {
            continue;
          }
          const methodKey = monoMethod.toString();
          if (seenMonoMethods.has(methodKey)) {
            hookedCount += 1;
            continue;
          }
          const nativePtr = monoCompileMethod(monoMethod);
          if (nativePtr && !nativePtr.isNull()) {
            seenMonoMethods.add(methodKey);
            if (attachSetTextHook(nativePtr, target, "mono", monoPmipFn)) {
              hookedCount += 1;
            }
          }
        } catch (_e) {
          // Continue scanning remaining classes and assemblies safely.
        }
      }
    }

    return hookedCount;
  }

  function tryDiscoverAndInstall() {
    if (!active || RT._disposed) {
      return true;
    }
    const il2cppHooks = tryInstallIl2Cpp();
    if (il2cppHooks > 0) {
      return true;
    }
    const monoHooks = tryInstallMono();
    return monoHooks > 0;
  }

  function scheduleStartupRetry() {
    if (!active || RT._disposed || retryCount >= MAX_RETRY_ATTEMPTS) {
      return;
    }
    retryTimer = setTimeout(function () {
      retryTimer = null;
      if (!active || RT._disposed) {
        return;
      }
      retryCount += 1;
      if (!tryDiscoverAndInstall()) {
        scheduleStartupRetry();
      }
    }, RETRY_INTERVAL_MS);
  }

  RT.registerCleanup(function () {
    active = false;
    if (retryTimer !== null) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    for (const entry of pendingByWidget.values()) {
      if (entry.timer !== null) {
        clearTimeout(entry.timer);
        entry.timer = null;
      }
    }
    pendingByWidget.clear();

    for (const qState of streamQueues.values()) {
      if (qState.timer !== null) {
        clearTimeout(qState.timer);
        qState.timer = null;
      }
      qState.items.length = 0;
      qState.busy = false;
    }
    streamQueues.clear();

    lastByWidget.clear();
    widgetIds.clear();
    monoPmipCache.clear();
    reentrantWidgets.clear();
    hookedAddresses.clear();
    seenMonoMethods.clear();
    cStringCache.clear();
  });

  if (!tryDiscoverAndInstall()) {
    scheduleStartupRetry();
  }
})();
