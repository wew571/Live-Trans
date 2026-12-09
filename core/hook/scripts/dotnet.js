(function () {
  "use strict";

  const HookRuntime = globalThis.HookRuntime;
  if (!HookRuntime) {
    return;
  }

  const PTR_SIZE = Process.pointerSize;
  const IS_X64 = Process.arch === "x64";
  const IS_IA32 = Process.arch === "ia32";
  const WIN_STDCALL_ABI = IS_IA32 ? "stdcall" : "default";
  const HOSTFXR_ABI = "default";
  // CRITICAL: `exceptions: "propagate"` prevents Frida's default VEH (`steal`) from
  // hijacking CLR managed SEH exceptions (0xE0434352, e.g. ReflectionTypeLoadException on
  // missing optional SMAPI mod dependencies) before C# `try/catch` handlers can catch them!
  const WIN_STDCALL_OPTS = { abi: WIN_STDCALL_ABI, exceptions: "propagate" };
  const HOSTFXR_CALL_OPTS = { abi: HOSTFXR_ABI, exceptions: "propagate" };
  const HDT_LOAD_ASSEMBLY_AND_GET_FUNCTION_POINTER = 5;

  const COALESCE_MS = 120;
  const REDRAW_DEDUP_MS = 1500;
  const MAX_STRING_CHARS = 4096;
  const MAX_SB_ARRAY_CHARS = 8192;
  const MAX_SB_CHUNKS = 8;
  const MIN_VALID_OBJECT_ADDR = ptr("0x10000");

  const CLR_RUNTIME_MODULE_RE = /^(coreclr|clr|mscorwks|clrjit|mscorjit)\.dll$/i;

  // Map<normalizedMethodHandle, Array<Descriptor>>
  const trackedHandles = new Map();
  // Map<normalizedCodeAddr, { bindings: Array<Descriptor>, bindingKeys: Set<string> }>
  const attachedTargets = new Map();
  // Map<streamId, { pendingText, meta, timer, lastCommitted, lastSeenTs, lastFlushTs }>
  const streamStates = new Map();
  const activeTimers = new Set();

  let jitHookInstalled = false;

  function normalizePtrKey(val) {
    if (val === null || val === undefined) {
      return "";
    }
    try {
      const p = ptr(val);
      if (p.isNull()) {
        return "";
      }
      return "0x" + p.toString(16).replace(/^0x/i, "").toLowerCase();
    } catch (_e) {
      return "";
    }
  }

  function isPlausibleManagedObject(objPtr) {
    if (!objPtr || objPtr.isNull() || objPtr.compare(MIN_VALID_OBJECT_ADDR) < 0) {
      return false;
    }
    try {
      const mt = objPtr.readPointer();
      if (!mt || mt.isNull() || mt.compare(MIN_VALID_OBJECT_ADDR) < 0) {
        return false;
      }
      // MethodTable pointers are pointer-aligned in both CoreCLR and .NET Framework.
      if (!mt.and(PTR_SIZE - 1).isNull()) {
        return false;
      }
      return true;
    } catch (_e) {
      return false;
    }
  }

  function readDotnetString(strPtr) {
    if (!isPlausibleManagedObject(strPtr)) {
      return null;
    }
    try {
      const len = strPtr.add(PTR_SIZE).readS32();
      if (len <= 0 || len > MAX_STRING_CHARS) {
        return null;
      }
      const text = strPtr.add(PTR_SIZE + 4).readUtf16String(len);
      if (typeof text !== "string" || text.length === 0) {
        return null;
      }
      return text.length > len ? text.slice(0, len) : text;
    } catch (_e) {
      return null;
    }
  }

  function readDotnetStringBuilder(sbPtr) {
    if (!isPlausibleManagedObject(sbPtr)) {
      return null;
    }
    try {
      const chunks = [];
      const visited = new Set();
      let cur = sbPtr;
      let totalChars = 0;

      for (let hop = 0; hop < MAX_SB_CHUNKS && cur && !cur.isNull(); hop++) {
        const key = cur.toString();
        if (visited.has(key)) {
          break;
        }
        visited.add(key);

        if (!isPlausibleManagedObject(cur)) {
          return null;
        }

        // System.Text.StringBuilder field layout (AutoLayout: references first, then int32s):
        //   +0          : MethodTable*
        //   +1*ptrSize  : char[] m_ChunkChars
        //   +2*ptrSize  : StringBuilder m_ChunkPrevious
        //   +3*ptrSize  : int32 m_ChunkLength
        //   +3*ptrSize+4: int32 m_ChunkOffset
        const charArr = cur.add(PTR_SIZE).readPointer();
        const prevChunk = cur.add(2 * PTR_SIZE).readPointer();
        const chunkLen = cur.add(3 * PTR_SIZE).readS32();
        const chunkOff = cur.add(3 * PTR_SIZE + 4).readS32();

        if (chunkLen < 0 || chunkLen > MAX_SB_ARRAY_CHARS || chunkOff < 0) {
          return null;
        }

        if (chunkLen > 0) {
          if (!isPlausibleManagedObject(charArr)) {
            return null;
          }
          // SZArray char[] layout:
          //   +0        : MethodTable*
          //   +ptrSize  : int32 Length
          //   +12..+15  : 4-byte alignment padding on x64 only
          //   +2*ptrSize: UTF-16LE elements on BOTH ia32 (+8) and x64 (+16)
          const arrLen = charArr.add(PTR_SIZE).readS32();
          if (arrLen < chunkLen || arrLen > MAX_SB_ARRAY_CHARS) {
            return null;
          }
          const rawChunk = charArr.add(2 * PTR_SIZE).readUtf16String(chunkLen);
          if (typeof rawChunk === "string" && rawChunk.length > 0) {
            const cleanChunk = rawChunk.length > chunkLen ? rawChunk.slice(0, chunkLen) : rawChunk;
            chunks.push(cleanChunk);
            totalChars += cleanChunk.length;
            if (totalChars > MAX_STRING_CHARS) {
              break;
            }
          }
        }

        cur = prevChunk;
      }

      if (chunks.length === 0) {
        return null;
      }
      chunks.reverse();
      return chunks.join("");
    } catch (_e) {
      return null;
    }
  }

  function decodeManagedArg(candidatePtr, argKind) {
    if (!candidatePtr || candidatePtr.isNull()) {
      return null;
    }
    if (argKind === "stringbuilder") {
      return readDotnetStringBuilder(candidatePtr);
    }
    return readDotnetString(candidatePtr);
  }

  function readAndDecodeClrArg(context, args, argIndex, argKind) {
    if (typeof argIndex !== "number" || argIndex < 0) {
      return null;
    }

    if (IS_X64 && context) {
      let regPtr = null;
      try {
        if (argIndex === 0) {
          regPtr = context.rcx;
        } else if (argIndex === 1) {
          regPtr = context.rdx;
        } else if (argIndex === 2) {
          regPtr = context.r8;
        } else if (argIndex === 3) {
          regPtr = context.r9;
        } else {
          regPtr = context.rsp.add(0x28 + (argIndex - 4) * 8).readPointer();
        }
      } catch (_e) {
        regPtr = null;
      }
      const decoded = decodeManagedArg(regPtr, argKind);
      if (decoded !== null) {
        return decoded;
      }
    }

    if (IS_IA32 && context) {
      // 32-bit CLR JIT passes the first two register-sized parameters (including `this`)
      // in ECX and EDX; remaining args live on the stack.
      const candidates = [];
      try {
        if (argIndex === 0) {
          candidates.push(context.ecx);
        } else if (argIndex === 1) {
          candidates.push(context.edx);
        } else {
          candidates.push(context.esp.add(4 + (argIndex - 2) * 4).readPointer());
        }
      } catch (_e) {
        // Fall through to args[argIndex] fallback.
      }
      for (let i = 0; i < candidates.length; i++) {
        const decoded = decodeManagedArg(candidates[i], argKind);
        if (decoded !== null) {
          return decoded;
        }
      }
    }

    if (args) {
      try {
        return decodeManagedArg(args[argIndex], argKind);
      } catch (_e) {
        return null;
      }
    }
    return null;
  }

  function isExecutableCodeTarget(target) {
    if (!target || target.isNull()) {
      return false;
    }
    try {
      const range = Process.findRangeByAddress(target);
      if (!range || typeof range.protection !== "string" || range.protection.indexOf("x") === -1) {
        return false;
      }
      const mod = Process.findModuleByAddress(target);
      if (mod && typeof mod.name === "string" && CLR_RUNTIME_MODULE_RE.test(mod.name)) {
        // Never follow an unpatched precode slot into coreclr.dll!ThePreStub.
        return false;
      }
      return true;
    } catch (_e) {
      return false;
    }
  }

  function unwrapJitStub(rawAddr) {
    let cur;
    try {
      cur = ptr(rawAddr);
    } catch (_e) {
      return null;
    }
    if (!cur || cur.isNull()) {
      return null;
    }

    const seen = new Set();
    for (let hop = 0; hop < 4; hop++) {
      const curKey = cur.toString();
      if (seen.has(curKey)) {
        break;
      }
      seen.add(curKey);

      let next = null;
      try {
        const b0 = cur.readU8();
        const b1 = cur.add(1).readU8();

        if (b0 === 0xeb) {
          // 2-byte short JMP rel8 (.NET Framework fixed-up FixupPrecode -> E9 rel32)
          const rel8 = cur.add(1).readS8();
          next = cur.add(2).add(rel8);
        } else if (b0 === 0xe9) {
          // 5-byte near JMP rel32
          const rel32 = cur.add(1).readS32();
          next = cur.add(5).add(rel32);
        } else if (b0 === 0xff && b1 === 0x25) {
          // 6-byte indirect JMP [rip + disp32] (x64) or JMP [abs32] (ia32)
          if (IS_X64) {
            const disp32 = cur.add(2).readS32();
            next = cur.add(6).add(disp32).readPointer();
          } else if (IS_IA32) {
            const abs32 = cur.add(2).readU32();
            next = ptr(abs32).readPointer();
          }
        } else if (IS_X64 && b0 === 0x48 && b1 === 0xff && cur.add(2).readU8() === 0x25) {
          // 7-byte REX.W indirect JMP [rip + disp32]
          const disp32 = cur.add(3).readS32();
          next = cur.add(7).add(disp32).readPointer();
        } else if (
          IS_X64 &&
          b0 === 0x48 &&
          b1 === 0xb8 &&
          cur.add(10).readU8() === 0xff &&
          cur.add(11).readU8() === 0xe0
        ) {
          // 12-byte far jump thunk: mov rax, imm64; jmp rax
          next = cur.add(2).readPointer();
        } else if (
          IS_X64 &&
          b0 === 0x4c &&
          b1 === 0x8b &&
          cur.add(2).readU8() === 0x15 &&
          cur.add(7).readU8() === 0xff &&
          cur.add(8).readU8() === 0x25
        ) {
          // .NET 8+ W^X FixupPrecode / StubPrecode:
          //   +0: 4C 8B 15 <disp1>  mov r10, [rip + disp1]
          //   +7: FF 25 <disp2>     jmp [rip + disp2]
          const disp2 = cur.add(9).readS32();
          next = cur.add(13).add(disp2).readPointer();
        } else if (
          IS_X64 &&
          b0 === 0x48 &&
          b1 === 0xb8 &&
          cur.add(10).readU8() === 0x66 &&
          cur.add(11).readU8() === 0xff &&
          cur.add(12).readU8() === 0x08 &&
          cur.add(13).readU8() === 0x0f &&
          cur.add(14).readU8() === 0x85
        ) {
          // .NET 6-10 x64 CallCountingStub (must NOT be patched directly because
          // OnCallCountThresholdReached inspects [stub + 2] for CallCountingStubData*!):
          //   +00: 48 B8 <imm64>  mov rax, CallCountingStubData*
          //   +10: 66 FF 08       dec word ptr [rax]
          //   +13: 0F 85 <rel32>  jne Tier0Target
          //   +19: E8 <rel32>     call OnCallCountThresholdReachedStub
          const rel32 = cur.add(15).readS32();
          next = cur.add(19).add(rel32);
        } else if (
          IS_IA32 &&
          b0 === 0xb8 &&
          cur.add(5).readU8() === 0x66 &&
          cur.add(6).readU8() === 0xff &&
          cur.add(7).readU8() === 0x08 &&
          cur.add(8).readU8() === 0x0f &&
          cur.add(9).readU8() === 0x85
        ) {
          // .NET 6-10 x86 CallCountingStub:
          //   +00: B8 <imm32>     mov eax, CallCountingStubData*
          //   +05: 66 FF 08       dec word ptr [eax]
          //   +08: 0F 85 <rel32>  jne Tier0Target
          const rel32 = cur.add(10).readS32();
          next = cur.add(14).add(rel32);
        } else if (
          IS_X64 &&
          b0 === 0x48 &&
          b1 === 0x8b &&
          cur.add(2).readU8() === 0x05 &&
          cur.add(7).readU8() === 0x66 &&
          cur.add(8).readU8() === 0xff &&
          cur.add(9).readU8() === 0x08 &&
          cur.add(10).readU8() === 0x74 &&
          cur.add(12).readU8() === 0xff &&
          cur.add(13).readU8() === 0x60 &&
          cur.add(14).readU8() === 0x08
        ) {
          // .NET 8+ CallCountingStub:
          //   +0 : 48 8B 05 <disp>  mov rax, [rip + disp] (CallCountingStubData*)
          //   +7 : 66 FF 08         dec word ptr [rax]
          //   +10: 74 <rel8>        je TriggerPromote
          //   +12: FF 60 08         jmp qword ptr [rax + 8] (TargetForMethod)
          const dataDisp = cur.add(3).readS32();
          const dataPtr = cur.add(7).add(dataDisp).readPointer();
          if (dataPtr && !dataPtr.isNull()) {
            next = dataPtr.add(8).readPointer();
          }
        }
      } catch (_e) {
        next = null;
      }

      if (!next || next.equals(cur) || !isExecutableCodeTarget(next)) {
        break;
      }
      cur = next;
    }

    return cur;
  }

  function dotnetCallerTag(context, returnAddr) {
    if (returnAddr && !returnAddr.isNull()) {
      let mod = null;
      try {
        mod = Process.findModuleByAddress(returnAddr);
      } catch (_e) {
        mod = null;
      }
      if (mod) {
        if (!HookRuntime.isSystemModule(mod) && !CLR_RUNTIME_MODULE_RE.test(mod.name || "")) {
          return HookRuntime.callerTag(null, returnAddr);
        }
      } else {
        // Anonymous VirtualAlloc JIT code heap: returnAddr is the exact C# caller call-site.
        const rawHex = returnAddr.toString(16).replace(/^0x/i, "").toLowerCase();
        return "jit+0x" + (rawHex || "0");
      }
    }
    return HookRuntime.callerTag(context, returnAddr);
  }

  function trackTimeout(fn, delayMs) {
    const id = setTimeout(function () {
      activeTimers.delete(id);
      fn();
    }, delayMs);
    activeTimers.add(id);
    return id;
  }

  function cancelTrackedTimeout(id) {
    if (id !== null && id !== undefined) {
      activeTimers.delete(id);
      clearTimeout(id);
    }
  }

  function dispatchCommittedLine(streamId, text, meta, state) {
    if (HookRuntime._disposed || !text) {
      return;
    }
    const now = Date.now();
    const elapsedSinceFlush = now - (state.lastFlushTs || 0);
    const payload = {
      stream: streamId,
      hook: meta.hook || "DotNet",
      label: meta.label || "",
      text: text,
      encoding: "utf-16-le",
      priority: meta.priority,
      autoSelect: meta.autoSelect,
      flushMs: 0,
    };

    if (elapsedSinceFlush >= 12) {
      state.lastFlushTs = now;
      HookRuntime.emit(payload);
    } else {
      // Stagger rapid back-to-back distinct lines slightly so runtime.js flushes the previous
      // 0-ms utterance instead of concatenating two separate complete .NET sentences.
      const waitMs = 15 - Math.max(0, elapsedSinceFlush);
      state.lastFlushTs = now + waitMs;
      trackTimeout(function () {
        if (!HookRuntime._disposed) {
          HookRuntime.emit(payload);
        }
      }, waitMs);
    }
  }

  function flushPendingDotnetStream(streamId) {
    const state = streamStates.get(streamId);
    if (!state || state.pendingText === null) {
      return;
    }
    if (state.timer !== null) {
      cancelTrackedTimeout(state.timer);
      state.timer = null;
    }

    const finalLine = state.pendingText;
    const meta = state.meta;
    state.pendingText = null;

    if (HookRuntime._disposed || !finalLine) {
      return;
    }

    const now = Date.now();
    if (finalLine === state.lastCommitted && now - state.lastSeenTs < REDRAW_DEDUP_MS) {
      state.lastSeenTs = now;
      return;
    }

    state.lastCommitted = finalLine;
    state.lastSeenTs = now;
    dispatchCommittedLine(streamId, finalLine, meta, state);
  }

  function submitDotnetText(streamId, rawText, binding) {
    if (HookRuntime._disposed || typeof rawText !== "string" || rawText.length === 0) {
      return;
    }
    if (rawText.trim().length === 0) {
      return;
    }

    const now = Date.now();
    let state = streamStates.get(streamId);
    if (!state) {
      state = {
        pendingText: null,
        meta: null,
        timer: null,
        lastCommitted: "",
        lastSeenTs: 0,
        lastFlushTs: 0,
      };
      streamStates.set(streamId, state);
    }

    const meta = {
      hook: binding.hook,
      label: binding.label,
      priority: binding.priority,
      autoSelect: binding.autoSelect,
    };

    if (state.pendingText === null) {
      // Suppress 60-FPS frame redraws of the active line (sliding 1500 ms window).
      if (rawText === state.lastCommitted && now - state.lastSeenTs < REDRAW_DEDUP_MS) {
        state.lastSeenTs = now;
        return;
      }
      // Ignore shorter prefix shadow/outline pass right after a full line committed.
      if (
        state.lastCommitted.length > rawText.length &&
        state.lastCommitted.startsWith(rawText) &&
        now - state.lastSeenTs < 400
      ) {
        return;
      }

      state.pendingText = rawText;
      state.meta = meta;
      state.timer = trackTimeout(function () {
        state.timer = null;
        flushPendingDotnetStream(streamId);
      }, COALESCE_MS);
      return;
    }

    // While coalescing an active typewriter sequence:
    const cur = state.pendingText;
    if (rawText === cur) {
      // Identical 60-FPS frame redraw (even 1-char "G" === "G"): do NOT concatenate
      // and do NOT reset the 120 ms timer so continuous 60-FPS rendering still flushes on time!
      return;
    }

    if (rawText.length > cur.length && rawText.startsWith(cur)) {
      // Typewriter revealed new characters -> replace prefix and extend 120 ms window.
      state.pendingText = rawText;
      state.meta = meta;
      if (state.timer !== null) {
        cancelTrackedTimeout(state.timer);
      }
      state.timer = trackTimeout(function () {
        state.timer = null;
        flushPendingDotnetStream(streamId);
      }, COALESCE_MS);
      return;
    }

    if (cur.length > rawText.length && cur.startsWith(rawText)) {
      // Shorter prefix redraw on same stream; preserve fuller pending text.
      return;
    }

    // Distinct new line arrived before previous line's 120 ms window expired -> flush previous first.
    flushPendingDotnetStream(streamId);
    state.pendingText = rawText;
    state.meta = meta;
    state.timer = trackTimeout(function () {
      state.timer = null;
      flushPendingDotnetStream(streamId);
    }, COALESCE_MS);
  }

  function normalizeDescriptor(desc) {
    if (!desc || typeof desc !== "object") {
      return null;
    }
    const stream = typeof desc.stream === "string" ? desc.stream.trim() : "";
    if (!stream) {
      return null;
    }
    const argIndex = typeof desc.argIndex === "number" ? desc.argIndex : -1;
    const argKind = typeof desc.argKind === "string" ? desc.argKind.toLowerCase() : "string";
    const returnKind = typeof desc.returnKind === "string" ? desc.returnKind.toLowerCase() : "";
    if (argIndex < 0 && returnKind !== "string") {
      return null;
    }
    const autoSelect = Boolean(
      desc.autoSelect !== undefined ? desc.autoSelect : desc.auto_select
    );
    const splitByCaller =
      desc.splitByCaller !== undefined
        ? Boolean(desc.splitByCaller)
        : !autoSelect && stream.indexOf("|") === -1;

    return {
      stream: stream,
      label: typeof desc.label === "string" ? desc.label : "",
      hook: typeof desc.hook === "string" && desc.hook ? desc.hook : "DotNet",
      addr: desc.addr,
      methodHandleKey: normalizePtrKey(desc.methodHandle),
      argIndex: argIndex,
      isStatic: Boolean(desc.isStatic),
      argKind: argKind,
      returnKind: returnKind,
      splitByCaller: splitByCaller,
      priority: typeof desc.priority === "number" ? desc.priority : 0,
      autoSelect: autoSelect,
    };
  }

  function attachDescriptorAtCodeAddress(rawCodeAddr, normDesc) {
    if (HookRuntime._disposed || !rawCodeAddr) {
      return false;
    }
    const unwrapped = unwrapJitStub(rawCodeAddr);
    if (!unwrapped || unwrapped.isNull()) {
      return false;
    }

    const addrKey = normalizePtrKey(unwrapped);
    if (!addrKey) {
      return false;
    }

    const bindingKey =
      normDesc.stream +
      "|" +
      String(normDesc.argIndex) +
      "|" +
      normDesc.argKind +
      "|" +
      normDesc.returnKind;

    let entry = attachedTargets.get(addrKey);
    if (entry) {
      if (entry.bindingKeys.has(bindingKey)) {
        return false;
      }
      entry.bindingKeys.add(bindingKey);
      entry.bindings.push(normDesc);
      return true;
    }

    const bindings = [normDesc];
    const bindingKeys = new Set([bindingKey]);
    const targetRecord = { bindings: bindings, bindingKeys: bindingKeys };

    try {
      Interceptor.attach(unwrapped, {
        onEnter(args) {
          if (HookRuntime._disposed) {
            return;
          }
          let cachedCaller = null;
          let hasReturnBindings = false;

          for (let i = 0; i < bindings.length; i++) {
            const b = bindings[i];
            if (b.returnKind === "string") {
              hasReturnBindings = true;
            }
            if (b.argIndex >= 0 && (b.argKind === "string" || b.argKind === "stringbuilder")) {
              const text = readAndDecodeClrArg(this.context, args, b.argIndex, b.argKind);
              if (text !== null && text.length > 0) {
                let targetStream = b.stream;
                if (b.splitByCaller && targetStream.indexOf("|") === -1) {
                  if (cachedCaller === null) {
                    cachedCaller = dotnetCallerTag(this.context, this.returnAddress);
                  }
                  targetStream = targetStream + "|" + cachedCaller;
                }
                submitDotnetText(targetStream, text, b);
              }
            }
          }

          if (hasReturnBindings) {
            this._mglDotnetHasRet = true;
            this._mglDotnetCaller = cachedCaller || dotnetCallerTag(this.context, this.returnAddress);
          }
        },
        onLeave(retval) {
          if (HookRuntime._disposed || !this._mglDotnetHasRet || !retval || retval.isNull()) {
            return;
          }
          for (let i = 0; i < bindings.length; i++) {
            const b = bindings[i];
            if (b.returnKind !== "string") {
              continue;
            }
            const text = readDotnetString(retval);
            if (text !== null && text.length > 0) {
              let targetStream = b.stream;
              if (b.splitByCaller && targetStream.indexOf("|") === -1) {
                const caller =
                  this._mglDotnetCaller || dotnetCallerTag(this.context, this.returnAddress);
                targetStream = targetStream + "|" + caller;
              }
              submitDotnetText(targetStream, text, b);
            }
          }
        },
      });
      attachedTargets.set(addrKey, targetRecord);
      return true;
    } catch (_e) {
      return false;
    }
  }

  function ensureJitPromotionHook() {
    if (jitHookInstalled || HookRuntime._disposed) {
      return;
    }

    const getJitExport =
      HookRuntime.findExport("clrjit.dll", "getJit") ||
      HookRuntime.findExport("mscorjit.dll", "getJit");
    if (!getJitExport || getJitExport.isNull()) {
      return;
    }

    try {
      const getJitFn = new NativeFunction(getJitExport, "pointer", [], WIN_STDCALL_OPTS);
      const jitInstance = getJitFn();
      if (!jitInstance || jitInstance.isNull()) {
        return;
      }
      const vtable = jitInstance.readPointer();
      if (!vtable || vtable.isNull()) {
        return;
      }
      // ICorJitCompiler::compileMethod(this, comp, info, flags, nativeEntryOut, nativeSizeOut)
      // is ALWAYS slot [0] in both CoreCLR and .NET Framework.
      const compileMethodAddr = vtable.readPointer();
      if (!compileMethodAddr || compileMethodAddr.isNull()) {
        return;
      }

      Interceptor.attach(compileMethodAddr, {
        onEnter(args) {
          if (HookRuntime._disposed || trackedHandles.size === 0) {
            return;
          }
          try {
            const infoPtr = args[2];
            const nativeEntryOut = args[4];
            if (!infoPtr || infoPtr.isNull() || !nativeEntryOut || nativeEntryOut.isNull()) {
              return;
            }
            // CORINFO_METHOD_INFO.ftn (offset 0) == RuntimeMethodHandle.Value
            const ftnKey = normalizePtrKey(infoPtr.readPointer());
            if (!ftnKey) {
              return;
            }
            const matched = trackedHandles.get(ftnKey);
            if (matched && matched.length > 0) {
              this._mglTrackedDescs = matched;
              this._mglNativeEntryOut = nativeEntryOut;
            }
          } catch (_e) {
            // Never disrupt CLR JIT compilation on read errors.
          }
        },
        onLeave(retval) {
          if (HookRuntime._disposed || !this._mglTrackedDescs || !this._mglNativeEntryOut) {
            return;
          }
          try {
            // CORJIT_OK === 0
            if (!retval || retval.toInt32() !== 0) {
              return;
            }
            const newNativeEntry = this._mglNativeEntryOut.readPointer();
            if (!newNativeEntry || newNativeEntry.isNull()) {
              return;
            }
            for (let i = 0; i < this._mglTrackedDescs.length; i++) {
              attachDescriptorAtCodeAddress(newNativeEntry, this._mglTrackedDescs[i]);
            }
          } catch (_e) {
            // Ignore errors during Tier-1 re-attach.
          }
        },
      });
      jitHookInstalled = true;
    } catch (_e) {
      // Ignore clrjit attach failures; initial PrepareMethod addresses still work.
    }
  }

  function installDotnetHooks(descriptors) {
    if (HookRuntime._disposed || !Array.isArray(descriptors)) {
      return 0;
    }

    let count = 0;
    for (let i = 0; i < descriptors.length; i++) {
      const norm = normalizeDescriptor(descriptors[i]);
      if (!norm) {
        continue;
      }

      if (norm.methodHandleKey) {
        let list = trackedHandles.get(norm.methodHandleKey);
        if (!list) {
          list = [];
          trackedHandles.set(norm.methodHandleKey, list);
        }
        list.push(norm);
      }

      if (norm.addr && attachDescriptorAtCodeAddress(norm.addr, norm)) {
        count += 1;
      }
    }

    if (trackedHandles.size > 0) {
      ensureJitPromotionHook();
    }
    return count;
  }

  function allocGuid(bytes) {
    const buf = Memory.alloc(16);
    buf.writeByteArray(bytes);
    return buf;
  }

  function parentDirOf(filePath) {
    if (!filePath || typeof filePath !== "string") {
      return "";
    }
    const idx = Math.max(filePath.lastIndexOf("\\"), filePath.lastIndexOf("/"));
    return idx > 0 ? filePath.slice(0, idx) : "";
  }

  function resolveCoreClrDirectDelegate(coreclrMod) {
    if (!coreclrMod) {
      return NULL;
    }
    const getHostExp = coreclrMod.findExportByName("GetCLRRuntimeHost");
    const createDelExp = coreclrMod.findExportByName("coreclr_create_delegate");
    if (!getHostExp || getHostExp.isNull() || !createDelExp || createDelExp.isNull()) {
      return NULL;
    }

    // IID_ICLRRuntimeHost2 {712AB73F-2C22-4807-AD7E-F501D7B72C2D}
    const iidHost2 = allocGuid([
      0x3f, 0xb7, 0x2a, 0x71, 0x22, 0x2c, 0x07, 0x48,
      0xad, 0x7e, 0xf5, 0x01, 0xd7, 0xb7, 0x2c, 0x2d,
    ]);

    const getHostFn = new NativeFunction(
      getHostExp,
      "int32",
      ["pointer", "pointer"],
      WIN_STDCALL_OPTS
    );
    const createDelegateFn = new NativeFunction(
      createDelExp,
      "int32",
      ["pointer", "uint32", "pointer", "pointer", "pointer", "pointer"],
      WIN_STDCALL_OPTS
    );

    const hostOut = Memory.alloc(PTR_SIZE);
    hostOut.writePointer(NULL);
    let pHost = NULL;

    try {
      if (getHostFn(iidHost2, hostOut) < 0) {
        return NULL;
      }
      pHost = hostOut.readPointer();
      if (!pHost || pHost.isNull()) {
        return NULL;
      }

      // CoreCLR always hosts a single default AppDomain with ID = 1.
      const domainId = 1;

      const utf8Asm = Memory.allocUtf8String("System.Private.CoreLib");
      const utf8Type = Memory.allocUtf8String(
        "Internal.Runtime.InteropServices.ComponentActivator"
      );
      const utf8Method = Memory.allocUtf8String("LoadAssemblyAndGetFunctionPointer");
      const delegateOut = Memory.alloc(PTR_SIZE);
      delegateOut.writePointer(NULL);

      const rc = createDelegateFn(
        pHost,
        domainId,
        utf8Asm,
        utf8Type,
        utf8Method,
        delegateOut
      );
      if (rc < 0) {
        return NULL;
      }
      return delegateOut.readPointer();
    } finally {
      releaseComObject(pHost);
    }
  }

  function runCoreClrProbe(hostfxrMod, coreclrMod, probeDllPath, runtimeConfigPath, outputJsonPath) {
    const delegateOut = Memory.alloc(PTR_SIZE);
    delegateOut.writePointer(NULL);
    let loadFnPtr = NULL;

    if (hostfxrMod) {
      const initExp = hostfxrMod.findExportByName("hostfxr_initialize_for_runtime_config");
      const getDelExp = hostfxrMod.findExportByName("hostfxr_get_runtime_delegate");
      const closeExp = hostfxrMod.findExportByName("hostfxr_close");

      if (getDelExp && !getDelExp.isNull()) {
        const initFn = initExp
          ? new NativeFunction(
              initExp,
              "int32",
              ["pointer", "pointer", "pointer"],
              HOSTFXR_CALL_OPTS
            )
          : null;
        const getDelegateFn = new NativeFunction(
          getDelExp,
          "int32",
          ["pointer", "int32", "pointer"],
          HOSTFXR_CALL_OPTS
        );
        const closeFn = closeExp
          ? new NativeFunction(closeExp, "int32", ["pointer"], HOSTFXR_CALL_OPTS)
          : null;

        if (initFn && typeof runtimeConfigPath === "string" && runtimeConfigPath.length > 0) {
          const utf16Config = Memory.allocUtf16String(runtimeConfigPath);
          const cxtOut = Memory.alloc(PTR_SIZE);
          cxtOut.writePointer(NULL);

          let rc = initFn(utf16Config, NULL, cxtOut);
          if (rc < 0) {
            const dotnetRoot =
              (coreclrMod && parentDirOf(coreclrMod.path)) || parentDirOf(runtimeConfigPath);
            const modules = Process.enumerateModules();
            const hostExePath = modules.length > 0 && modules[0].path ? modules[0].path : "";
            if (dotnetRoot) {
              const paramsBuf = Memory.alloc(3 * PTR_SIZE);
              const utf16Host = hostExePath ? Memory.allocUtf16String(hostExePath) : NULL;
              const utf16Root = Memory.allocUtf16String(dotnetRoot);
              paramsBuf.writePointer(ptr(3 * PTR_SIZE));
              paramsBuf.add(PTR_SIZE).writePointer(utf16Host);
              paramsBuf.add(2 * PTR_SIZE).writePointer(utf16Root);
              cxtOut.writePointer(NULL);
              rc = initFn(utf16Config, paramsBuf, cxtOut);
            }
          }

          const cxt = cxtOut.readPointer();
          if (rc >= 0 && cxt && !cxt.isNull()) {
            try {
              const dRc = getDelegateFn(
                cxt,
                HDT_LOAD_ASSEMBLY_AND_GET_FUNCTION_POINTER,
                delegateOut
              );
              if (dRc >= 0) {
                loadFnPtr = delegateOut.readPointer();
              }
            } finally {
              if (closeFn) {
                try {
                  closeFn(cxt);
                } catch (_e) {
                  // Ignore context close error.
                }
              }
            }
          }
        }

        if (!loadFnPtr || loadFnPtr.isNull()) {
          delegateOut.writePointer(NULL);
          const activeRc = getDelegateFn(
            NULL,
            HDT_LOAD_ASSEMBLY_AND_GET_FUNCTION_POINTER,
            delegateOut
          );
          if (activeRc >= 0) {
            loadFnPtr = delegateOut.readPointer();
          }
        }
      }
    }

    // Direct CoreCLR fallback for self-contained .NET 5-10 games (e.g. Stardew Valley .NET 6.0,
    // where hostfxr rejects includedFrameworks re-initialization with 0x80008093) and single-file hosts.
    if ((!loadFnPtr || loadFnPtr.isNull()) && coreclrMod) {
      loadFnPtr = resolveCoreClrDirectDelegate(coreclrMod);
    }

    if (!loadFnPtr || loadFnPtr.isNull()) {
      return false;
    }

    const loadAssemblyFn = new NativeFunction(
      loadFnPtr,
      "int32",
      ["pointer", "pointer", "pointer", "pointer", "pointer", "pointer"],
      WIN_STDCALL_OPTS
    );

    const baseName = String(probeDllPath).replace(/^.*[\\/]/, "");
    const asmName = baseName.replace(/\.dll$/i, "");
    const typeName = "MangaLens.HookProbe.Entry, " + asmName;

    const utf16ProbePath = Memory.allocUtf16String(String(probeDllPath));
    const utf16TypeName = Memory.allocUtf16String(typeName);
    const utf16MethodName = Memory.allocUtf16String("RunCoreClr");
    const entryFnOut = Memory.alloc(PTR_SIZE);
    entryFnOut.writePointer(NULL);

    let loadRc = loadAssemblyFn(
      utf16ProbePath,
      utf16TypeName,
      utf16MethodName,
      NULL,
      NULL,
      entryFnOut
    );
    if (loadRc < 0 && coreclrMod) {
      // Fallback for embedded .NET 8+ hosts initialized via raw coreclr_initialize without hostpolicy.dll:
      // ComponentActivator.LoadAssembly loads directly into AssemblyLoadContext.Default without AssemblyDependencyResolver.
      const getHostExp = coreclrMod.findExportByName("GetCLRRuntimeHost");
      const createDelExp = coreclrMod.findExportByName("coreclr_create_delegate");
      if (getHostExp && !getHostExp.isNull() && createDelExp && !createDelExp.isNull()) {
        const iidHost2 = allocGuid([
          0x3f, 0xb7, 0x2a, 0x71, 0x22, 0x2c, 0x07, 0x48,
          0xad, 0x7e, 0xf5, 0x01, 0xd7, 0xb7, 0x2c, 0x2d,
        ]);
        const getHostFn = new NativeFunction(
          getHostExp,
          "int32",
          ["pointer", "pointer"],
          WIN_STDCALL_OPTS
        );
        const createDelegateFn = new NativeFunction(
          createDelExp,
          "int32",
          ["pointer", "uint32", "pointer", "pointer", "pointer", "pointer"],
          WIN_STDCALL_OPTS
        );
        const hostOut = Memory.alloc(PTR_SIZE);
        hostOut.writePointer(NULL);
        let pHost = NULL;
        try {
          if (getHostFn(iidHost2, hostOut) >= 0) {
            pHost = hostOut.readPointer();
            if (pHost && !pHost.isNull()) {
              const utf8Asm = Memory.allocUtf8String("System.Private.CoreLib");
              const utf8Type = Memory.allocUtf8String(
                "Internal.Runtime.InteropServices.ComponentActivator"
              );
              const loadAsmOut = Memory.alloc(PTR_SIZE);
              const getFnOut = Memory.alloc(PTR_SIZE);
              loadAsmOut.writePointer(NULL);
              getFnOut.writePointer(NULL);
              if (
                createDelegateFn(
                  pHost,
                  1,
                  utf8Asm,
                  utf8Type,
                  Memory.allocUtf8String("LoadAssembly"),
                  loadAsmOut
                ) >= 0 &&
                createDelegateFn(
                  pHost,
                  1,
                  utf8Asm,
                  utf8Type,
                  Memory.allocUtf8String("GetFunctionPointer"),
                  getFnOut
                ) >= 0
              ) {
                const loadDefaultPtr = loadAsmOut.readPointer();
                const getFnPtr = getFnOut.readPointer();
                if (loadDefaultPtr && !loadDefaultPtr.isNull() && getFnPtr && !getFnPtr.isNull()) {
                  const loadDefaultFn = new NativeFunction(
                    loadDefaultPtr,
                    "int32",
                    ["pointer", "pointer", "pointer"],
                    WIN_STDCALL_OPTS
                  );
                  const getFn = new NativeFunction(
                    getFnPtr,
                    "int32",
                    ["pointer", "pointer", "pointer", "pointer", "pointer", "pointer"],
                    WIN_STDCALL_OPTS
                  );
                  if (loadDefaultFn(utf16ProbePath, NULL, NULL) >= 0) {
                    entryFnOut.writePointer(NULL);
                    loadRc = getFn(
                      utf16TypeName,
                      utf16MethodName,
                      NULL,
                      NULL,
                      NULL,
                      entryFnOut
                    );
                  }
                }
              }
            }
          }
        } finally {
          releaseComObject(pHost);
        }
      }
    }
    if (loadRc < 0) {
      return false;
    }

    const entryFnPtr = entryFnOut.readPointer();
    if (!entryFnPtr || entryFnPtr.isNull()) {
      return false;
    }

    const entryFn = new NativeFunction(
      entryFnPtr,
      "int32",
      ["pointer", "int32"],
      WIN_STDCALL_OPTS
    );
    const outStr = String(outputJsonPath);
    const utf16OutPath = Memory.allocUtf16String(outStr);
    const outByteLen = outStr.length * 2;

    const entryRc = entryFn(utf16OutPath, outByteLen);
    return entryRc === 0;
  }

  function releaseComObject(comPtr) {
    if (!comPtr || comPtr.isNull()) {
      return;
    }
    try {
      const vt = comPtr.readPointer();
      const releasePtr = vt.add(2 * PTR_SIZE).readPointer();
      if (releasePtr && !releasePtr.isNull()) {
        const releaseFn = new NativeFunction(releasePtr, "uint32", ["pointer"], WIN_STDCALL_OPTS);
        releaseFn(comPtr);
      }
    } catch (_e) {
      // Ignore COM Release failures.
    }
  }

  function runFrameworkProbe(mscoreeMod, probeDllPath, outputJsonPath) {
    const createInstExp = mscoreeMod.findExportByName("CLRCreateInstance");
    if (!createInstExp || createInstExp.isNull()) {
      return false;
    }

    // CLSID_CLRMetaHost   {9280188D-0E8E-4867-B30C-7FA83884E8DE}
    const clsidMetaHost = allocGuid([
      0x8d, 0x18, 0x80, 0x92, 0x8e, 0x0e, 0x67, 0x48,
      0xb3, 0x0c, 0x7f, 0xa8, 0x38, 0x84, 0xe8, 0xde,
    ]);
    // IID_ICLRMetaHost    {D332DB9E-B9B3-4125-8207-A14884F53216}
    const iidMetaHost = allocGuid([
      0x9e, 0xdb, 0x32, 0xd3, 0xb3, 0xb9, 0x25, 0x41,
      0x82, 0x07, 0xa1, 0x48, 0x84, 0xf5, 0x32, 0x16,
    ]);
    // IID_ICLRRuntimeInfo {BD39D1D2-BA2F-486A-89B0-B4B0CB466891}
    const iidRuntimeInfo = allocGuid([
      0xd2, 0xd1, 0x39, 0xbd, 0x2f, 0xba, 0x6a, 0x48,
      0x89, 0xb0, 0xb4, 0xb0, 0xcb, 0x46, 0x68, 0x91,
    ]);
    // CLSID_CLRRuntimeHost {90F1A06E-7712-4762-86B5-7A5EBA6BDB02}
    const clsidRuntimeHost = allocGuid([
      0x6e, 0xa0, 0xf1, 0x90, 0x12, 0x77, 0x62, 0x47,
      0x86, 0xb5, 0x7a, 0x5e, 0xba, 0x6b, 0xdb, 0x02,
    ]);
    // IID_ICLRRuntimeHost  {90F1A06C-7712-4762-86B5-7A5EBA6BDB02}
    const iidRuntimeHost = allocGuid([
      0x6c, 0xa0, 0xf1, 0x90, 0x12, 0x77, 0x62, 0x47,
      0x86, 0xb5, 0x7a, 0x5e, 0xba, 0x6b, 0xdb, 0x02,
    ]);

    const clrCreateInstance = new NativeFunction(
      createInstExp,
      "int32",
      ["pointer", "pointer", "pointer"],
      WIN_STDCALL_OPTS
    );

    const outPtr = Memory.alloc(PTR_SIZE);
    let metaHost = NULL;
    let runtimeInfo = NULL;
    let runtimeHost = NULL;

    try {
      outPtr.writePointer(NULL);
      if (clrCreateInstance(clsidMetaHost, iidMetaHost, outPtr) < 0) {
        return false;
      }
      metaHost = outPtr.readPointer();
      if (!metaHost || metaHost.isNull()) {
        return false;
      }

      // ICLRMetaHost::GetRuntime is vtable slot [3]
      const getRuntimePtr = metaHost.readPointer().add(3 * PTR_SIZE).readPointer();
      const getRuntimeFn = new NativeFunction(
        getRuntimePtr,
        "int32",
        ["pointer", "pointer", "pointer", "pointer"],
        WIN_STDCALL_OPTS
      );
      const utf16Ver = Memory.allocUtf16String("v4.0.30319");
      outPtr.writePointer(NULL);
      if (getRuntimeFn(metaHost, utf16Ver, iidRuntimeInfo, outPtr) < 0) {
        return false;
      }
      runtimeInfo = outPtr.readPointer();
      if (!runtimeInfo || runtimeInfo.isNull()) {
        return false;
      }

      // ICLRRuntimeInfo::GetInterface is vtable slot [9]
      const getInterfacePtr = runtimeInfo.readPointer().add(9 * PTR_SIZE).readPointer();
      const getInterfaceFn = new NativeFunction(
        getInterfacePtr,
        "int32",
        ["pointer", "pointer", "pointer", "pointer"],
        WIN_STDCALL_OPTS
      );
      outPtr.writePointer(NULL);
      if (getInterfaceFn(runtimeInfo, clsidRuntimeHost, iidRuntimeHost, outPtr) < 0) {
        return false;
      }
      runtimeHost = outPtr.readPointer();
      if (!runtimeHost || runtimeHost.isNull()) {
        return false;
      }

      // ICLRRuntimeHost::ExecuteInDefaultAppDomain is vtable slot [11]
      const execPtr = runtimeHost.readPointer().add(11 * PTR_SIZE).readPointer();
      const execFn = new NativeFunction(
        execPtr,
        "int32",
        ["pointer", "pointer", "pointer", "pointer", "pointer", "pointer"],
        WIN_STDCALL_OPTS
      );

      const utf16Dll = Memory.allocUtf16String(String(probeDllPath));
      const utf16Type = Memory.allocUtf16String("MangaLens.HookProbe.Entry");
      const utf16Method = Memory.allocUtf16String("RunInFramework");
      const utf16Arg = Memory.allocUtf16String(String(outputJsonPath));
      const retSlot = Memory.alloc(4);
      retSlot.writeU32(0xffffffff);

      const hr = execFn(runtimeHost, utf16Dll, utf16Type, utf16Method, utf16Arg, retSlot);
      return hr >= 0 && retSlot.readS32() === 0;
    } finally {
      releaseComObject(runtimeHost);
      releaseComObject(runtimeInfo);
      releaseComObject(metaHost);
    }
  }

  function runDotnetProbe(probeDllPath, runtimeConfigPath, outputJsonPath) {
    if (HookRuntime._disposed || !probeDllPath) {
      return false;
    }

    // Defensive 2-arg compatibility if caller passed (probeDllPath, outputJsonPath):
    if (
      outputJsonPath === undefined &&
      typeof runtimeConfigPath === "string" &&
      !/\.runtimeconfig\.json$/i.test(runtimeConfigPath)
    ) {
      outputJsonPath = runtimeConfigPath;
      runtimeConfigPath = "";
    }

    if (!outputJsonPath) {
      return false;
    }

    try {
      const hostfxrMod = HookRuntime.findModule("hostfxr.dll");
      const coreclrMod = HookRuntime.findModule("coreclr.dll");
      if (
        coreclrMod ||
        (hostfxrMod && typeof runtimeConfigPath === "string" && runtimeConfigPath.length > 0)
      ) {
        if (
          runCoreClrProbe(
            hostfxrMod,
            coreclrMod,
            probeDllPath,
            runtimeConfigPath || "",
            outputJsonPath
          )
        ) {
          return true;
        }
      }

      const clrMod = HookRuntime.findModule("clr.dll");
      const mscoreeMod = HookRuntime.findModule("mscoree.dll");
      if ((clrMod || mscoreeMod) && mscoreeMod) {
        if (runFrameworkProbe(mscoreeMod, probeDllPath, outputJsonPath)) {
          return true;
        }
      }
    } catch (_e) {
      return false;
    }

    return false;
  }

  HookRuntime.registerCleanup(function () {
    for (const timerId of activeTimers) {
      clearTimeout(timerId);
    }
    activeTimers.clear();
    for (const state of streamStates.values()) {
      state.timer = null;
      state.pendingText = null;
    }
    streamStates.clear();
    trackedHandles.clear();
    attachedTargets.clear();
    jitHookInstalled = false;
  });

  HookRuntime.runDotnetProbe = runDotnetProbe;
  HookRuntime.installDotnetHooks = installDotnetHooks;
  HookRuntime.unwrapDotnetJitStub = unwrapJitStub;

  if (typeof rpc !== "undefined" && rpc && rpc.exports) {
    rpc.exports.runDotnetProbe = function (probeDllPath, runtimeConfigPath, outputJsonPath) {
      return HookRuntime.runDotnetProbe(probeDllPath, runtimeConfigPath, outputJsonPath);
    };
    rpc.exports.installDotnetHooks = function (descriptors) {
      return HookRuntime.installDotnetHooks(descriptors);
    };
  }
})();
