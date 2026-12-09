(function () {
  "use strict";

  const HEX_TABLE = new Array(256);
  for (let i = 0; i < 256; i++) {
    HEX_TABLE[i] = (i < 16 ? "0" : "") + i.toString(16);
  }

  const SYSTEM_DLL_EXACT = new Set([
    "gdi32.dll",
    "gdi32full.dll",
    "user32.dll",
    "win32u.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "ntdll.dll",
    "usp10.dll",
    "dwrite.dll",
    "imm32.dll",
    "msvcrt.dll",
    "ucrtbase.dll",
    "comctl32.dll",
    "uxtheme.dll",
    "advapi32.dll",
    "ole32.dll",
    "oleaut32.dll",
    "combase.dll",
    "rpcrt4.dll",
    "sechost.dll",
    "shell32.dll",
    "shlwapi.dll",
    "msctf.dll",
    "textshaping.dll",
    "fontsub.dll",
    "lpk.dll",
  ]);

  const NON_SYSTEM_RUNTIME_RE = /^(python|lua|rgss|_ctypes|libffi)/i;
  const SYSTEM_CRT_PREFIX_RE = /^(vcruntime|msvcp|msvcr|concrt|vccorlib|api-ms-win-|ext-ms-win-)/i;
  const MODULE_EXT_RE = /\.(dll|exe|pyd|drv|ocx)$/i;

  const pendingByStream = new Map();
  const lastEmittedByStream = new Map();
  const claimedThreads = new Map();
  const cleanupCallbacks = [];
  const keepAliveRefs = [];

  function stripExt(lowerName) {
    return lowerName.replace(MODULE_EXT_RE, "");
  }

  function formatRva(mod, addr) {
    const rvaHex = addr.sub(mod.base).toString(16).replace(/^0x/i, "").toLowerCase();
    return mod.name + "+0x" + (rvaHex || "0");
  }

  function flushStream(stream) {
    const state = pendingByStream.get(stream);
    if (!state) {
      return;
    }
    pendingByStream.delete(stream);
    state.timer = null;

    if (HookRuntime._disposed) {
      return;
    }

    const finalText = state.hasText ? state.textBuf : null;
    const finalHex = state.hasHex ? state.hexBuf : null;
    if ((finalText === null || finalText.length === 0) && (finalHex === null || finalHex.length === 0)) {
      return;
    }

    const dedupKey =
      (finalText !== null ? "T:" + finalText : "") +
      "|" +
      (finalHex !== null ? "H:" + finalHex : "") +
      "|S:" +
      (state.speaker || "");
    const now = Date.now();
    const prev = lastEmittedByStream.get(stream);
    if (prev && prev.key === dedupKey && now - prev.ts < 500) {
      prev.ts = now;
      return;
    }
    lastEmittedByStream.set(stream, { key: dedupKey, ts: now });

    const hookName = state.hook || "Hook";
    send({
      type: "text_event",
      stream: state.stream,
      hook: hookName,
      label: state.label || hookName + " (" + state.stream + ")",
      speaker: state.speaker || "",
      text: finalText,
      rawHex: finalHex,
      encoding: state.encoding || "utf-8",
      auto_select: Boolean(state.autoSelect),
      priority: state.priority || 0,
    });
  }

  const HookRuntime = {
    _disposed: false,
    _keepAlive: keepAliveRefs,

    keepAlive(ref) {
      if (ref !== null && ref !== undefined) {
        keepAliveRefs.push(ref);
      }
      return ref;
    },

    claimInvocation(inv) {
      if (!inv) {
        return;
      }
      inv._hookClaimed = true;
      const tid = inv.threadId;
      if (tid === undefined) {
        return;
      }
      const now = Date.now();
      const cur = claimedThreads.get(tid);
      if (cur && cur.depth > 0 && now - cur.ts < 250) {
        cur.depth += 1;
        cur.ts = now;
      } else {
        claimedThreads.set(tid, { depth: 1, ts: now });
      }
      inv._rtClaimTracked = true;
    },

    releaseInvocation(inv) {
      if (!inv || !inv._rtClaimTracked) {
        return;
      }
      inv._rtClaimTracked = false;
      const tid = inv.threadId;
      const cur = claimedThreads.get(tid);
      if (!cur) {
        return;
      }
      if (cur.depth <= 1) {
        claimedThreads.delete(tid);
      } else {
        cur.depth -= 1;
      }
    },

    isInvocationClaimed(inv) {
      if (!inv) {
        return false;
      }
      if (inv._hookClaimed) {
        return true;
      }
      const tid = inv.threadId;
      if (tid === undefined) {
        return false;
      }
      const cur = claimedThreads.get(tid);
      if (!cur || cur.depth <= 0) {
        return false;
      }
      if (Date.now() - cur.ts >= 250) {
        claimedThreads.delete(tid);
        return false;
      }
      return true;
    },

    findModule(name) {
      if (!name || typeof name !== "string") {
        return null;
      }
      try {
        const direct = Process.findModuleByName(name);
        if (direct) {
          return direct;
        }
      } catch (_e) {
        // Fall through to case-insensitive enumeration.
      }

      let modules;
      try {
        modules = Process.enumerateModules();
      } catch (_e) {
        return null;
      }

      const lower = name.toLowerCase();
      for (let i = 0; i < modules.length; i++) {
        const mod = modules[i];
        if (mod && typeof mod.name === "string" && mod.name.toLowerCase() === lower) {
          return mod;
        }
      }

      const targetStem = stripExt(lower);
      for (let i = 0; i < modules.length; i++) {
        const mod = modules[i];
        if (mod && typeof mod.name === "string" && stripExt(mod.name.toLowerCase()) === targetStem) {
          return mod;
        }
      }
      return null;
    },

    findGlobalExport(exportName) {
      if (!exportName || typeof exportName !== "string") {
        return null;
      }
      try {
        if (typeof Module.findGlobalExportByName === "function") {
          return Module.findGlobalExportByName(exportName);
        }
        return Module.findExportByName(null, exportName);
      } catch (_e) {
        return null;
      }
    },

    findExport(moduleName, exportName) {
      if (!exportName || typeof exportName !== "string") {
        return null;
      }
      if (!moduleName) {
        return HookRuntime.findGlobalExport(exportName);
      }
      const mod = HookRuntime.findModule(moduleName);
      if (!mod) {
        return null;
      }
      try {
        return mod.findExportByName(exportName);
      } catch (_e) {
        return null;
      }
    },

    isSystemModule(mod) {
      if (!mod || typeof mod.name !== "string") {
        return false;
      }
      const lowerName = mod.name.toLowerCase();
      if (NON_SYSTEM_RUNTIME_RE.test(lowerName)) {
        return false;
      }
      if (SYSTEM_DLL_EXACT.has(lowerName) || SYSTEM_CRT_PREFIX_RE.test(lowerName)) {
        return true;
      }
      if (typeof mod.path === "string" && mod.path.length > 0) {
        const normPath = mod.path.replace(/\//g, "\\").toLowerCase();
        if (
          normPath.indexOf("\\windows\\system32\\") !== -1 ||
          normPath.indexOf("\\windows\\syswow64\\") !== -1 ||
          normPath.indexOf("\\windows\\winsxs\\") !== -1
        ) {
          return true;
        }
      }
      return false;
    },

    callerTag(context, returnAddr) {
      let directMod = null;
      if (returnAddr && !returnAddr.isNull()) {
        try {
          directMod = Process.findModuleByAddress(returnAddr);
        } catch (_e) {
          directMod = null;
        }
        if (directMod && !HookRuntime.isSystemModule(directMod)) {
          return formatRva(directMod, returnAddr);
        }
      }

      if (context) {
        try {
          const frames = Thread.backtrace(context, Backtracer.FUZZY);
          for (let i = 0; i < frames.length; i++) {
            const addr = frames[i];
            if (!addr || addr.isNull()) {
              continue;
            }
            const frameMod = Process.findModuleByAddress(addr);
            if (frameMod && !HookRuntime.isSystemModule(frameMod)) {
              return formatRva(frameMod, addr);
            }
          }
        } catch (_e) {
          // Ignore fuzzy backtrace failures and use direct returnAddr fallback.
        }
      }

      if (directMod && returnAddr && !returnAddr.isNull()) {
        return formatRva(directMod, returnAddr);
      }
      if (returnAddr && !returnAddr.isNull()) {
        const rawHex = returnAddr.toString(16).replace(/^0x/i, "").toLowerCase();
        return "unknown+0x" + (rawHex || "0");
      }
      return "unknown+0x0";
    },

    bytesToHex(arrayBuffer) {
      if (!arrayBuffer) {
        return "";
      }
      let view;
      if (arrayBuffer instanceof ArrayBuffer) {
        view = new Uint8Array(arrayBuffer);
      } else if (ArrayBuffer.isView(arrayBuffer)) {
        view = new Uint8Array(arrayBuffer.buffer, arrayBuffer.byteOffset, arrayBuffer.byteLength);
      } else if (Array.isArray(arrayBuffer)) {
        view = Uint8Array.from(arrayBuffer);
      } else {
        return "";
      }
      if (view.length === 0) {
        return "";
      }
      const hexParts = new Array(view.length);
      for (let i = 0; i < view.length; i++) {
        hexParts[i] = HEX_TABLE[view[i]];
      }
      return hexParts.join("");
    },

    emit(opts) {
      if (HookRuntime._disposed || !opts || typeof opts.stream !== "string" || opts.stream.length === 0) {
        return;
      }

      const stream = opts.stream;
      const hasText = typeof opts.text === "string" && opts.text.length > 0;
      const chunkText = hasText ? opts.text : "";

      let chunkHex = "";
      if (typeof opts.rawHex === "string" && opts.rawHex.length > 0) {
        chunkHex = opts.rawHex.toLowerCase();
      } else if (opts.rawBytes) {
        chunkHex = HookRuntime.bytesToHex(opts.rawBytes);
      }
      const hasHex = chunkHex.length > 0;

      if (!hasText && !hasHex) {
        return;
      }

      const flushMs = typeof opts.flushMs === "number" && opts.flushMs >= 0 ? opts.flushMs : 20;
      const incomingAuto = opts.autoSelect !== undefined ? opts.autoSelect : opts.auto_select;

      let state = pendingByStream.get(stream);
      if (!state) {
        state = {
          stream: stream,
          hook: opts.hook || "Hook",
          label: opts.label || "",
          speaker: opts.speaker || "",
          hasText: hasText,
          textBuf: hasText ? chunkText : "",
          hasHex: hasHex,
          hexBuf: hasHex ? chunkHex : "",
          encoding: opts.encoding || (hasHex && !hasText ? "cp932" : "utf-8"),
          autoSelect: Boolean(incomingAuto),
          priority: typeof opts.priority === "number" ? opts.priority : 0,
          timer: null,
        };
        pendingByStream.set(stream, state);
      } else {
        if (opts.hook) {
          state.hook = opts.hook;
        }
        if (opts.label) {
          state.label = opts.label;
        }
        if (opts.speaker) {
          state.speaker = opts.speaker;
        }
        if (opts.encoding) {
          state.encoding = opts.encoding;
        }
        if (incomingAuto !== undefined) {
          state.autoSelect = Boolean(incomingAuto);
        }
        if (typeof opts.priority === "number" && opts.priority > state.priority) {
          state.priority = opts.priority;
        }

        if (hasText) {
          state.hasText = true;
          const cur = state.textBuf;
          if (cur.length === 0) {
            state.textBuf = chunkText;
          } else if (chunkText === cur && chunkText.length >= 2) {
            // Identical multi-char pending redraw; refresh timer below.
          } else if (chunkText.length > cur.length && chunkText.startsWith(cur)) {
            state.textBuf = chunkText;
          } else if (cur.startsWith(chunkText) && chunkText.length >= 2) {
            // Ignore shorter prefix redraw; keep full buffer.
          } else {
            state.textBuf = cur + chunkText;
          }
        }

        if (hasHex) {
          state.hasHex = true;
          const curHex = state.hexBuf;
          if (curHex.length === 0) {
            state.hexBuf = chunkHex;
          } else if (chunkHex === curHex && chunkHex.length >= 6) {
            // Identical multi-char pending byte buffer; refresh timer below.
          } else if (
            curHex.length >= 4 &&
            curHex.length % 2 === 0 &&
            chunkHex.length > curHex.length &&
            chunkHex.startsWith(curHex)
          ) {
            state.hexBuf = chunkHex;
          } else if (
            chunkHex.length >= 4 &&
            chunkHex.length % 2 === 0 &&
            curHex.startsWith(chunkHex)
          ) {
            // Ignore shorter byte prefix redraw.
          } else {
            state.hexBuf = curHex + chunkHex;
          }
        }
      }

      if (state.timer !== null) {
        clearTimeout(state.timer);
      }
      state.timer = setTimeout(function () {
        flushStream(stream);
      }, flushMs);
    },

    registerCleanup(fn) {
      if (typeof fn === "function") {
        cleanupCallbacks.push(fn);
      }
    },

    dispose() {
      HookRuntime._disposed = true;

      for (const state of pendingByStream.values()) {
        if (state.timer !== null) {
          clearTimeout(state.timer);
          state.timer = null;
        }
      }
      pendingByStream.clear();
      lastEmittedByStream.clear();
      claimedThreads.clear();

      try {
        Interceptor.detachAll();
        if (typeof Interceptor.flush === "function") {
          Interceptor.flush();
        }
      } catch (_e) {
        // Ignore detach errors during teardown.
      }

      while (cleanupCallbacks.length > 0) {
        const fn = cleanupCallbacks.pop();
        try {
          fn();
        } catch (_e) {
          // Ensure all remaining cleanup callbacks still execute.
        }
      }

      keepAliveRefs.length = 0;

      try {
        Interceptor.detachAll();
        if (typeof Interceptor.flush === "function") {
          Interceptor.flush();
        }
      } catch (_e) {
        // Ignore final flush errors.
      }
      return true;
    },
  };

  globalThis.HookRuntime = HookRuntime;

  rpc.exports = {
    dispose() {
      return HookRuntime.dispose();
    },
    testEmit(opts) {
      HookRuntime.emit(opts);
      return true;
    },
    discoverHooks(patterns, timeoutMs) {
      return typeof HookRuntime.discoverHooks === "function"
        ? HookRuntime.discoverHooks(patterns, timeoutMs)
        : { ok: false, pages: 0 };
    },
    applyAutoHooks(specs) {
      return typeof HookRuntime.applyAutoHooks === "function"
        ? HookRuntime.applyAutoHooks(specs)
        : 0;
    },
    runDotnetProbe(probeDllPath, runtimeConfigPath, outputJsonPath) {
      return typeof HookRuntime.runDotnetProbe === "function"
        ? HookRuntime.runDotnetProbe(probeDllPath, runtimeConfigPath, outputJsonPath)
        : false;
    },
    installDotnetHooks(descriptors) {
      return typeof HookRuntime.installDotnetHooks === "function"
        ? HookRuntime.installDotnetHooks(descriptors)
        : 0;
    },
  };
})();
