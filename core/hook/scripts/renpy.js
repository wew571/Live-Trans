(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const PYTHON_DLL_RE = /^python(27|3\d+)\.dll$/i;
  const STREAM_ID = "renpy:say";
  const HOOK_NAME = "RenPy";
  const STREAM_LABEL = "Ren'Py · Lời thoại (renpy:say)";
  const FLUSH_MS = 20;
  const QUEUE_GAP_MS = 26;
  const POLL_INTERVAL_MS = 500;

  function allocUtf8Buffer(str) {
    const buf = Memory.alloc(str.length * 4 + 4);
    buf.writeUtf8String(str);
    RT.keepAlive(buf);
    return buf;
  }

  function findPythonRuntime() {
    let modules;
    try {
      modules = Process.enumerateModules();
    } catch (_e) {
      return null;
    }
    for (let i = 0; i < modules.length; i++) {
      const mod = modules[i];
      if (!mod || typeof mod.name !== "string" || !PYTHON_DLL_RE.test(mod.name)) {
        continue;
      }
      const ensurePtr = RT.findExport(mod.name, "PyGILState_Ensure");
      const releasePtr = RT.findExport(mod.name, "PyGILState_Release");
      const runStrPtr = RT.findExport(mod.name, "PyRun_SimpleString");
      if (
        ensurePtr &&
        !ensurePtr.isNull() &&
        releasePtr &&
        !releasePtr.isNull() &&
        runStrPtr &&
        !runStrPtr.isNull()
      ) {
        const isInitPtr = RT.findExport(mod.name, "Py_IsInitialized");
        return {
          moduleName: mod.name,
          ensurePtr: ensurePtr,
          releasePtr: releasePtr,
          runStrPtr: runStrPtr,
          isInitPtr: isInitPtr,
        };
      }
    }
    return null;
  }

  const pySyms = findPythonRuntime();
  if (!pySyms) {
    return;
  }

  const pyGilEnsure = new NativeFunction(pySyms.ensurePtr, "int", []);
  const pyGilRelease = new NativeFunction(pySyms.releasePtr, "void", ["int"]);
  const pyRunSimpleString = new NativeFunction(pySyms.runStrPtr, "int", ["pointer"]);
  const pyIsInitialized =
    pySyms.isInitPtr && !pySyms.isInitPtr.isNull()
      ? new NativeFunction(pySyms.isInitPtr, "int", [])
      : null;

  RT.keepAlive(pyGilEnsure);
  RT.keepAlive(pyGilRelease);
  RT.keepAlive(pyRunSimpleString);
  if (pyIsInitialized) {
    RT.keepAlive(pyIsInitialized);
  }

  const hookedFlagPtr = Memory.alloc(4);
  hookedFlagPtr.writeS32(0);
  RT.keepAlive(hookedFlagPtr);

  let active = true;
  let pyInstalled = false;
  let pollTimer = null;
  let drainTimer = null;
  let sayBusy = false;
  const sayQueue = [];

  function emitSayNow(item) {
    RT.emit({
      stream: STREAM_ID,
      hook: HOOK_NAME,
      label: STREAM_LABEL,
      speaker: item.speaker,
      turn: { role: "dialogue" },
      text: item.text,
      encoding: "utf-8",
      flushMs: FLUSH_MS,
      autoSelect: true,
      priority: 100,
    });
  }

  function scheduleDrain() {
    if (drainTimer !== null) {
      clearTimeout(drainTimer);
    }
    drainTimer = setTimeout(function () {
      drainTimer = null;
      if (!active || RT._disposed) {
        sayQueue.length = 0;
        sayBusy = false;
        return;
      }
      if (sayQueue.length === 0) {
        sayBusy = false;
        return;
      }
      const next = sayQueue.shift();
      emitSayNow(next);
      scheduleDrain();
    }, QUEUE_GAP_MS);
  }

  function enqueueSay(speaker, text) {
    if (!active || RT._disposed || !text) {
      return;
    }
    if (!sayBusy) {
      sayBusy = true;
      emitSayNow({ speaker: speaker, text: text });
      scheduleDrain();
      return;
    }
    sayQueue.push({ speaker: speaker, text: text });
  }

  const sayNativeCallback = new NativeCallback(
    function (whoUtf8Ptr, whatUtf8Ptr) {
      if (!active || RT._disposed) {
        return;
      }
      let speaker = "";
      let text = "";
      try {
        speaker =
          !whoUtf8Ptr || whoUtf8Ptr.isNull() ? "" : whoUtf8Ptr.readUtf8String() || "";
      } catch (_e) {
        speaker = "";
      }
      try {
        text =
          !whatUtf8Ptr || whatUtf8Ptr.isNull() ? "" : whatUtf8Ptr.readUtf8String() || "";
      } catch (_e) {
        text = "";
      }
      if (!text || text.length === 0) {
        return;
      }
      enqueueSay(speaker, text);
    },
    "void",
    ["pointer", "pointer"]
  );
  RT.keepAlive(sayNativeCallback);

  const cbAddrLiteral = sayNativeCallback.toString();
  const flagAddrLiteral = hookedFlagPtr.toString();

  const pyInstallSource = [
    "import sys, ctypes",
    "try:",
    "    _ml_cfunc = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p)",
    "    sys._mangalens_renpy_cb = _ml_cfunc(" + cbAddrLiteral + ")",
    "    _ml_is_py2 = sys.version_info[0] < 3",
    "    _ml_str_types = (str, unicode) if _ml_is_py2 else (str,)",
    "    def _ml_to_text(v):",
    "        if v is None:",
    "            return ''",
    "        if _ml_is_py2:",
    "            if isinstance(v, unicode):",
    "                return v",
    "            if isinstance(v, bytes):",
    "                try:",
    "                    return v.decode('utf-8')",
    "                except Exception:",
    "                    return v.decode('latin-1', 'replace')",
    "            return unicode(v)",
    "        if isinstance(v, bytes):",
    "            return v.decode('utf-8', 'replace')",
    "        return str(v)",
    "    def _ml_to_utf8(s):",
    "        if not s:",
    "            return b''",
    "        if isinstance(s, bytes):",
    "            return s",
    "        return s.encode('utf-8', 'replace')",
    "    def _ml_try_hook():",
    "        _exp = sys.modules.get('renpy.exports')",
    "        if _exp is None:",
    "            _rp = sys.modules.get('renpy')",
    "            _exp = getattr(_rp, 'exports', None) if _rp is not None else None",
    "        if _exp is None or not hasattr(_exp, 'say'):",
    "            return",
    "        _cur = getattr(_exp, 'say', None)",
    "        if _cur is None or not callable(_cur):",
    "            return",
    "        if not getattr(_cur, '_mangalens_wrapped', False):",
    "            _orig = _cur",
    "            def _ml_say_wrap(*args, **kwargs):",
    "                try:",
    "                    _cb = getattr(sys, '_mangalens_renpy_cb', None)",
    "                    if _cb is not None:",
    "                        _who = args[0] if len(args) >= 1 else kwargs.get('who')",
    "                        _what = args[1] if len(args) >= 2 else kwargs.get('what')",
    "                        _nm = getattr(_who, 'name', None)",
    "                        if _nm is not None:",
    "                            _sp = _ml_to_text(_nm)",
    "                        elif isinstance(_who, _ml_str_types):",
    "                            _sp = _ml_to_text(_who)",
    "                        else:",
    "                            _sp = ''",
    "                        _tx = _ml_to_text(_what) if _what is not None else ''",
    "                        _cb(_ml_to_utf8(_sp), _ml_to_utf8(_tx))",
    "                except Exception:",
    "                    pass",
    "                return _orig(*args, **kwargs)",
    "            _ml_say_wrap._mangalens_wrapped = True",
    "            _ml_say_wrap._mangalens_orig = _orig",
    "            _exp.say = _ml_say_wrap",
    "        ctypes.c_int.from_address(" + flagAddrLiteral + ").value = 1",
    "    sys._mangalens_renpy_hook = _ml_try_hook",
    "    _ml_try_hook()",
    "except Exception:",
    "    pass",
  ].join("\n");

  const pyPollSource = [
    "import sys",
    "try:",
    "    _fn = getattr(sys, '_mangalens_renpy_hook', None)",
    "    if _fn is not None:",
    "        _fn()",
    "except Exception:",
    "    pass",
  ].join("\n");

  const pyCleanupSource = [
    "import sys",
    "try:",
    "    _exp = sys.modules.get('renpy.exports')",
    "    if _exp is None:",
    "        _rp = sys.modules.get('renpy')",
    "        _exp = getattr(_rp, 'exports', None) if _rp is not None else None",
    "    if _exp is not None:",
    "        _cur = getattr(_exp, 'say', None)",
    "        if getattr(_cur, '_mangalens_wrapped', False):",
    "            _exp.say = _cur._mangalens_orig",
    "    for _attr in ('_mangalens_renpy_cb', '_mangalens_renpy_hook'):",
    "        if hasattr(sys, _attr):",
    "            delattr(sys, _attr)",
    "except Exception:",
    "    pass",
  ].join("\n");

  const pyInstallBuf = allocUtf8Buffer(pyInstallSource);
  const pyPollBuf = allocUtf8Buffer(pyPollSource);
  const pyCleanupBuf = allocUtf8Buffer(pyCleanupSource);

  function runWithGil(codeBuf) {
    if (pyIsInitialized && pyIsInitialized() === 0) {
      return false;
    }
    const gstate = pyGilEnsure();
    try {
      pyRunSimpleString(codeBuf);
    } finally {
      pyGilRelease(gstate);
    }
    return true;
  }

  function tryInstallOrPoll() {
    if (!active || RT._disposed) {
      return true;
    }
    if (!pyInstalled) {
      if (!runWithGil(pyInstallBuf)) {
        return false;
      }
      pyInstalled = true;
    } else if (hookedFlagPtr.readS32() === 0) {
      runWithGil(pyPollBuf);
    }
    return hookedFlagPtr.readS32() === 1;
  }

  function stopPolling() {
    if (pollTimer !== null) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  RT.registerCleanup(function () {
    active = false;
    stopPolling();
    if (drainTimer !== null) {
      clearTimeout(drainTimer);
      drainTimer = null;
    }
    sayQueue.length = 0;
    sayBusy = false;
    if (pyInstalled) {
      try {
        runWithGil(pyCleanupBuf);
      } catch (_e) {
        // Ignore teardown errors if target VM is already shutting down.
      }
      pyInstalled = false;
    }
  });

  if (!tryInstallOrPoll()) {
    pollTimer = setInterval(function () {
      if (tryInstallOrPoll()) {
        stopPolling();
      }
    }, POLL_INTERVAL_MS);
  }
})();
