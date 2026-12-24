(function () {
  "use strict";

  const HookRuntime = globalThis.HookRuntime;
  if (!HookRuntime) {
    return;
  }

  const PTR_SIZE = Process.pointerSize;
  const IS_X64 = Process.arch === "x64";
  const IS_IA32 = Process.arch === "ia32";
  const PAGE_SIZE = Process.pageSize || 4096;
  const PAGE_MASK = ptr(PTR_SIZE === 8 ? "0xfffffffffffff000" : "0xfffff000");
  const MIN_VALID_ADDR = ptr("0x10000");

  // Hard Safety Caps (§4.4 / Task 8 — chunked for 64-bit .NET/Unity/Unreal heaps)
  const MAX_SCAN_TOTAL_BYTES = 2048 * 1024 * 1024;
  const MAX_SINGLE_RANGE_BYTES = 1024 * 1024 * 1024;
  const SCAN_CHUNK_BYTES = 64 * 1024 * 1024;
  const SCAN_CHUNK_OVERLAP_BYTES = PAGE_SIZE;
  const MAX_MONITOR_PAGES = 16;
  const DEFAULT_MONITOR_MS = 5000;
  const WIN_STDCALL_ABI = IS_IA32 ? "stdcall" : "default";
  const NON_GAME_ENGINE_DLL_RE =
    /^(coreclr|clr|mscorwks|clrjit|mscorjit|hostfxr|hostpolicy|system\.private\.corelib|mscorlib|mscorlib\.ni|gameoverlayrenderer|gameoverlayrenderer64|steamclient|steamclient64|steam_api|steam_api64|vcruntime\d*|vcruntime\d*_\d*|msvcp\d*|ucrtbase|msvcrt|concrt\d*|vccorlib\d*|python\d*|_ctypes|libffi.*)\.(dll|pyd|exe)$/i;

  const COALESCE_MS = 110;
  const REDRAW_DEDUP_MS = 1500;
  const AUTO_HOOK_PRIORITY = 94;

  // Memory-assisted Discovery v2 parameters
  const HIT_RADIUS_BEFORE = 32;
  const HIT_RADIUS_AFTER = 256;
  const MONITOR_DISABLE_GRACE_MS = 20;
  const MONITOR_MIN_VEH_GRACE_MS = 20;
  const MONITOR_REARM_DELAY_MS = 24;
  const MAX_MONITOR_REARMS = 12;
  const MAX_CANDIDATE_FUNCTIONS = 16;
  const MAX_CALLER_DEPTH = 4;
  const MAX_STACK_SCAN_SLOTS = 48;
  const EVAL_SETTLE_MS = 45;
  const SPAM_WINDOW_MS = 250;
  const SPAM_MAX_CALLS = 20;

  const VALID_ENCODINGS = new Set(["utf-16-le", "utf-8", "utf-32-le", "cp932"]);
  const ORDERED_ENCODINGS = ["utf-16-le", "utf-32-le", "utf-8", "cp932"];

  const X64_PROBE_SLOTS = [
    "rcx",
    "rdx",
    "r8",
    "r9",
    "rcx+sso8",
    "rdx+sso8",
    "r8+sso8",
    "r9+sso8",
    "rcx+sso16",
    "rdx+sso16",
    "r8+sso16",
    "r9+sso16",
    "rcx+off0x18",
    "rdx+off0x18",
    "r8+off0x18",
    "r9+off0x18",
    "rcx+off0x10",
    "rdx+off0x10",
    "r8+off0x10",
    "r9+off0x10",
    "rcx+0x0",
    "rcx+0x8",
    "rcx+0x10",
    "rcx+0x18",
    "rdx+0x0",
    "rdx+0x8",
    "rdx+0x10",
    "rdx+0x18",
    "r8+0x0",
    "r8+0x8",
    "r8+0x10",
    "r8+0x18",
    "r9+0x0",
    "r9+0x8",
    "r9+0x10",
    "r9+0x18",
  ];

  const IA32_PROBE_SLOTS = [
    "eax",
    "ecx",
    "edx",
    "stack0",
    "stack1",
    "eax+sso8",
    "ecx+sso8",
    "edx+sso8",
    "stack0+sso8",
    "stack1+sso8",
    "eax+sso16",
    "ecx+sso16",
    "edx+sso16",
    "stack0+sso16",
    "stack1+sso16",
    "eax+off0x10",
    "ecx+off0x10",
    "edx+off0x10",
    "stack0+off0x10",
    "stack1+off0x10",
    "eax+off0x18",
    "ecx+off0x18",
    "edx+off0x18",
    "stack0+off0x18",
    "stack1+off0x18",
    "eax+0x0",
    "eax+0x4",
    "eax+0x8",
    "eax+0xc",
    "eax+0x10",
    "eax+0x14",
    "eax+0x18",
    "ecx+0x0",
    "ecx+0x8",
    "edx+0x0",
    "edx+0x8",
    "stack0+0x0",
    "stack0+0x8",
    "stack1+0x0",
    "stack1+0x8",
  ];

  const PROBE_SLOTS = IS_X64 ? X64_PROBE_SLOTS : IA32_PROBE_SLOTS;

  let monitorActive = false;
  let monitorStopping = false;
  let monitorRearmPending = false;
  let monitorRearmCount = 0;
  let lastOnAccessTs = 0;
  let monitorCollectTimer = null;
  let evalSettleTimer = null;
  let activeMonitorRanges = null;
  let activeMonitorCallbacks = null;
  let discoveryActive = false;
  let discoveryTimer = null;
  const pendingProbeTimers = new Set();
  const queuedCandidateProbes = [];
  const candidateListeners = [];
  const candidateTargets = new Set();

  // Map<normalizedSpecKey, InvocationListener>
  const installedAutoHooks = new Map();
  // Map<streamId, { pendingKey, pendingPayload, timer, lastCommittedKey, lastSeenTs }>
  const streamStates = new Map();
  const activeFlushTimers = new Set();

  function getTestConfig() {
    const cfg = globalThis.__MGL_AUTO_DISCOVER_TEST_CONFIG;
    return cfg && typeof cfg === "object" ? cfg : null;
  }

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

  function isPlausiblePtr(p) {
    return Boolean(p && !p.isNull() && p.compare(MIN_VALID_ADDR) >= 0);
  }

  function isFridaAgentName(name) {
    return typeof name === "string" && /frida/i.test(name);
  }

  function isSystemFilePath(filePath) {
    if (typeof filePath !== "string" || filePath.length === 0) {
      return false;
    }
    const norm = filePath.replace(/\//g, "\\").toLowerCase();
    return (
      norm.indexOf("\\windows\\system32\\") !== -1 ||
      norm.indexOf("\\windows\\syswow64\\") !== -1 ||
      norm.indexOf("\\windows\\winsxs\\") !== -1 ||
      norm.indexOf("frida-agent") !== -1
    );
  }

  function isAllowlistedModuleName(modName, testCfg) {
    if (!testCfg || !Array.isArray(testCfg.allowModuleNames) || typeof modName !== "string") {
      return false;
    }
    const lower = modName.toLowerCase();
    for (let i = 0; i < testCfg.allowModuleNames.length; i++) {
      const item = testCfg.allowModuleNames[i];
      if (typeof item === "string" && item.toLowerCase() === lower) {
        return true;
      }
    }
    return false;
  }

  function isValidGameModule(mod, testCfg) {
    if (!mod || typeof mod.name !== "string" || isFridaAgentName(mod.name)) {
      return false;
    }
    if (isAllowlistedModuleName(mod.name, testCfg)) {
      return true;
    }
    if (NON_GAME_ENGINE_DLL_RE.test(mod.name)) {
      return false;
    }
    return !HookRuntime.isSystemModule(mod);
  }

  let virtualQueryFn = undefined;
  let mbiScratch = null;
  const MBI_BYTE_SIZE = IS_X64 ? 48 : 28;
  const MBI_STATE_OFFSET = IS_X64 ? 32 : 16;
  const MBI_PROTECT_OFFSET = IS_X64 ? 36 : 20;

  function isGuardableCommittedPage(pageAddr) {
    if (virtualQueryFn === undefined) {
      const vqExp =
        HookRuntime.findExport("kernel32.dll", "VirtualQuery") ||
        HookRuntime.findExport("kernelbase.dll", "VirtualQuery");
      if (vqExp && !vqExp.isNull()) {
        virtualQueryFn = new NativeFunction(
          vqExp,
          "pointer",
          ["pointer", "pointer", "pointer"],
          { abi: WIN_STDCALL_ABI, exceptions: "propagate" }
        );
        mbiScratch = Memory.alloc(MBI_BYTE_SIZE);
      } else {
        virtualQueryFn = null;
      }
    }
    if (!virtualQueryFn || !mbiScratch) {
      return true;
    }
    try {
      const ret = virtualQueryFn(pageAddr, mbiScratch, ptr(MBI_BYTE_SIZE));
      if (!ret || ret.isNull()) {
        return false;
      }
      const state = mbiScratch.add(MBI_STATE_OFFSET).readU32();
      const protect = mbiScratch.add(MBI_PROTECT_OFFSET).readU32();
      // MEM_COMMIT === 0x1000; reject PAGE_NOACCESS (0x01), PAGE_NOCACHE (0x200), PAGE_WRITECOMBINE (0x400)
      if (state !== 0x1000 || (protect & 0x601) !== 0 || (protect & 0xff) === 0) {
        return false;
      }
      return true;
    } catch (_e) {
      return true;
    }
  }

  function disableMemoryMonitor() {
    monitorStopping = false;
    monitorRearmPending = false;
    activeMonitorRanges = null;
    activeMonitorCallbacks = null;
    if (monitorCollectTimer !== null) {
      clearTimeout(monitorCollectTimer);
      monitorCollectTimer = null;
    }
    if (monitorActive) {
      monitorActive = false;
      try {
        if (typeof MemoryAccessMonitor !== "undefined" && MemoryAccessMonitor) {
          MemoryAccessMonitor.disable();
        }
      } catch (_e) {
        // Never throw on teardown.
      }
    }
    if (discoveryActive && !HookRuntime._disposed && queuedCandidateProbes.length > 0) {
      flushQueuedCandidateProbes();
    }
  }

  function scheduleDisableMemoryMonitor(delayOverrideMs) {
    if (!monitorActive || monitorStopping) {
      return;
    }
    monitorStopping = true;
    monitorRearmPending = false;
    if (monitorCollectTimer !== null) {
      clearTimeout(monitorCollectTimer);
      monitorCollectTimer = null;
    }
    // CRITICAL:
    // 1) Never call MemoryAccessMonitor.disable() synchronously inside onAccess() (frida-gum
    //    holds its non-recursive GMutex inside the Windows VEH handler when pagesTotal > 1).
    // 2) Give at least a 20 ms grace tick so any concurrent PAGE_GUARD fault already waiting on
    //    the QuickJS isolate lock finishes invoking `self->on_access` before disable() clears it.
    const delayMs =
      typeof delayOverrideMs === "number" && delayOverrideMs >= 20 ? delayOverrideMs : 20;
    const timerId = setTimeout(function () {
      pendingProbeTimers.delete(timerId);
      disableMemoryMonitor();
    }, delayMs);
    pendingProbeTimers.add(timerId);
  }

  function scheduleRearmMemoryMonitor() {
    if (
      !discoveryActive ||
      !monitorActive ||
      monitorStopping ||
      monitorRearmPending ||
      monitorRearmCount >= MAX_MONITOR_REARMS ||
      !activeMonitorRanges ||
      !activeMonitorCallbacks
    ) {
      return;
    }
    monitorRearmPending = true;
    monitorRearmCount += 1;

    function attemptRearm(delayMs) {
      const timerId = setTimeout(function () {
        pendingProbeTimers.delete(timerId);
        if (
          !discoveryActive ||
          !monitorActive ||
          monitorStopping ||
          HookRuntime._disposed ||
          !activeMonitorRanges ||
          !activeMonitorCallbacks
        ) {
          monitorRearmPending = false;
          return;
        }
        const elapsed = Date.now() - lastOnAccessTs;
        if (elapsed < MONITOR_MIN_VEH_GRACE_MS) {
          attemptRearm(Math.max(20, MONITOR_REARM_DELAY_MS - elapsed));
          return;
        }
        monitorRearmPending = false;
        try {
          MemoryAccessMonitor.disable();
          MemoryAccessMonitor.enable(activeMonitorRanges, activeMonitorCallbacks);
        } catch (_e) {
          // Ignore re-arm errors if target memory protection changed.
        }
      }, delayMs);
      pendingProbeTimers.add(timerId);
    }

    attemptRearm(MONITOR_REARM_DELAY_MS);
  }

  function detachCandidateListeners() {
    queuedCandidateProbes.length = 0;
    while (candidateListeners.length > 0) {
      const entry = candidateListeners.pop();
      if (entry && !entry.promoted && entry.listener) {
        try {
          entry.listener.detach();
        } catch (_e) {
          // Ignore detach errors.
        }
      }
    }
    candidateTargets.clear();
  }

  function stopActiveDiscovery(immediateMonitorDisable) {
    const immediate = immediateMonitorDisable !== false;
    discoveryActive = false;
    queuedCandidateProbes.length = 0;
    if (discoveryTimer !== null) {
      clearTimeout(discoveryTimer);
      discoveryTimer = null;
    }
    if (monitorCollectTimer !== null) {
      clearTimeout(monitorCollectTimer);
      monitorCollectTimer = null;
    }
    if (evalSettleTimer !== null) {
      clearTimeout(evalSettleTimer);
      evalSettleTimer = null;
    }
    if (immediate) {
      for (const timerId of pendingProbeTimers) {
        clearTimeout(timerId);
      }
      pendingProbeTimers.clear();
      disableMemoryMonitor();
    } else {
      scheduleDisableMemoryMonitor(20);
    }
    detachCandidateListeners();
  }

  function trackFlushTimeout(fn, delayMs) {
    const id = setTimeout(function () {
      activeFlushTimers.delete(id);
      fn();
    }, delayMs);
    activeFlushTimers.add(id);
    return id;
  }

  function cancelFlushTimeout(id) {
    if (id !== null && id !== undefined) {
      activeFlushTimers.delete(id);
      clearTimeout(id);
    }
  }

  function flushAutoStream(streamId) {
    const state = streamStates.get(streamId);
    if (!state || !state.pendingPayload) {
      return;
    }
    if (state.timer !== null) {
      cancelFlushTimeout(state.timer);
      state.timer = null;
    }

    const payload = state.pendingPayload;
    const key = state.pendingKey;
    state.pendingPayload = null;
    state.pendingKey = "";

    if (HookRuntime._disposed) {
      return;
    }

    const now = Date.now();
    if (key === state.lastCommittedKey && now - state.lastSeenTs < REDRAW_DEDUP_MS) {
      state.lastSeenTs = now;
      return;
    }

    state.lastCommittedKey = key;
    state.lastSeenTs = now;

    HookRuntime.emit({
      stream: streamId,
      hook: "AutoHook",
      label: payload.label,
      text: payload.text || undefined,
      rawHex: payload.rawHex || undefined,
      encoding: payload.encoding,
      autoSelect: true,
      priority: AUTO_HOOK_PRIORITY,
      flushMs: 0,
    });
  }

  function submitAutoHookPayload(streamId, label, payload) {
    if (HookRuntime._disposed || !payload) {
      return;
    }
    const valKey = payload.text ? payload.text : payload.rawHex || "";
    if (!valKey) {
      return;
    }

    const isHexMode = !payload.text && Boolean(payload.rawHex);
    const now = Date.now();
    let state = streamStates.get(streamId);
    if (!state) {
      state = {
        pendingKey: "",
        pendingPayload: null,
        timer: null,
        lastCommittedKey: "",
        lastSeenTs: 0,
      };
      streamStates.set(streamId, state);
    }

    const nextEntry = {
      label: label,
      text: payload.text || null,
      rawHex: payload.rawHex || null,
      encoding: payload.encoding,
    };

    if (state.pendingPayload === null) {
      if (valKey === state.lastCommittedKey && now - state.lastSeenTs < REDRAW_DEDUP_MS) {
        state.lastSeenTs = now;
        return;
      }
      if (
        state.lastCommittedKey.length > valKey.length &&
        (!isHexMode || valKey.length % 2 === 0) &&
        state.lastCommittedKey.startsWith(valKey) &&
        now - state.lastSeenTs < 400
      ) {
        return;
      }

      state.pendingKey = valKey;
      state.pendingPayload = nextEntry;
      state.timer = trackFlushTimeout(function () {
        state.timer = null;
        flushAutoStream(streamId);
      }, COALESCE_MS);
      return;
    }

    const curKey = state.pendingKey;
    if (valKey === curKey) {
      return;
    }

    if (
      valKey.length > curKey.length &&
      (!isHexMode || curKey.length % 2 === 0) &&
      valKey.startsWith(curKey)
    ) {
      state.pendingKey = valKey;
      state.pendingPayload = nextEntry;
      if (state.timer !== null) {
        cancelFlushTimeout(state.timer);
      }
      state.timer = trackFlushTimeout(function () {
        state.timer = null;
        flushAutoStream(streamId);
      }, COALESCE_MS);
      return;
    }

    if (
      curKey.length > valKey.length &&
      (!isHexMode || valKey.length % 2 === 0) &&
      curKey.startsWith(valKey)
    ) {
      return;
    }

    flushAutoStream(streamId);
    state.pendingKey = valKey;
    state.pendingPayload = nextEntry;
    state.timer = trackFlushTimeout(function () {
      state.timer = null;
      flushAutoStream(streamId);
    }, COALESCE_MS);
  }

  function normalizeHexPattern(rawHex) {
    if (typeof rawHex !== "string") {
      return null;
    }
    const compact = rawHex.replace(/\s+/g, "").toLowerCase();
    if (compact.length < 4 || compact.length % 2 !== 0 || !/^[0-9a-f]+$/.test(compact)) {
      return null;
    }
    const byteCount = compact.length / 2;
    const rawBytes = new Array(byteCount);
    const parts = new Array(byteCount);
    let maskIdx = -1;
    for (let i = 0; i < byteCount; i++) {
      const hexPair = compact.slice(i * 2, i * 2 + 2);
      const val = parseInt(hexPair, 16);
      rawBytes[i] = val;
      parts[i] = hexPair;
      if (maskIdx === -1 && val !== 0) {
        maskIdx = i;
      }
    }
    if (maskIdx === -1) {
      return null;
    }
    // Wildcard one non-zero byte (`??` is stored as 0x00 in GumMatchPattern) and verify it via
    // readU8() on hit so Memory.scanSync can NEVER self-match Frida's own GumMatchPattern heap!
    const scanParts = parts.slice();
    scanParts[maskIdx] = "??";
    return {
      canonicalKey: parts.join(" "),
      scanPattern: scanParts.join(" "),
      verifyOffset: maskIdx,
      verifyByte: rawBytes[maskIdx],
      byteLen: byteCount,
    };
  }

  function compilePatternSpecs(patternSpecs) {
    if (!Array.isArray(patternSpecs)) {
      return [];
    }
    const byHex = new Map();
    for (let i = 0; i < patternSpecs.length; i++) {
      const item = patternSpecs[i];
      if (!item || typeof item !== "object") {
        continue;
      }
      const enc = typeof item.encoding === "string" ? item.encoding.trim().toLowerCase() : "";
      if (!VALID_ENCODINGS.has(enc)) {
        continue;
      }
      const norm = normalizeHexPattern(item.hex);
      if (!norm) {
        continue;
      }
      let group = byHex.get(norm.canonicalKey);
      if (!group) {
        group = {
          scanPattern: norm.scanPattern,
          verifyOffset: norm.verifyOffset,
          verifyByte: norm.verifyByte,
          byteLen: norm.byteLen,
          encodings: [],
        };
        byHex.set(norm.canonicalKey, group);
      }
      if (group.encodings.indexOf(enc) === -1) {
        group.encodings.push(enc);
      }
    }
    return Array.from(byHex.values());
  }

  function collectExcludedRangeBases() {
    const excluded = new Set();
    try {
      const probe = Memory.alloc(16);
      const fridaRange = Process.findRangeByAddress(probe);
      if (fridaRange && fridaRange.base) {
        excluded.add(normalizePtrKey(fridaRange.base));
      }
    } catch (_e) {
      // Ignore probe range lookup errors.
    }

    try {
      const threads = Process.enumerateThreads();
      for (let i = 0; i < threads.length; i++) {
        const ctx = threads[i] && threads[i].context;
        const sp = ctx && (ctx.sp || ctx.rsp || ctx.esp);
        if (!sp) {
          continue;
        }
        // Exclude stack pages around SP (+/- 64 KB) so PAGE_GUARD never hits active thread stacks.
        const probes = [sp, sp.sub(0x4000), sp.add(0x4000)];
        for (let j = 0; j < probes.length; j++) {
          try {
            const sr = Process.findRangeByAddress(probes[j]);
            if (sr && sr.base) {
              excluded.add(normalizePtrKey(sr.base));
            }
          } catch (_e2) {
            // Ignore unmapped stack boundary.
          }
        }
      }
    } catch (_e) {
      // Ignore thread enumeration errors.
    }
    return excluded;
  }

  function collectScannableRwRanges(testCfg) {
    if (testCfg && Array.isArray(testCfg.scanRanges) && testCfg.scanRanges.length > 0) {
      const custom = [];
      for (let i = 0; i < testCfg.scanRanges.length; i++) {
        const r = testCfg.scanRanges[i];
        if (r && r.base && typeof r.size === "number" && r.size > 0) {
          custom.push({ base: ptr(r.base), size: r.size, priority: 0 });
        }
      }
      return custom;
    }

    let rawRanges;
    try {
      rawRanges = Process.enumerateRanges("rw-");
    } catch (_e) {
      return [];
    }

    const excludedBases = collectExcludedRangeBases();
    const candidates = [];
    for (let i = 0; i < rawRanges.length; i++) {
      const r = rawRanges[i];
      if (!r || !r.base || typeof r.size !== "number") {
        continue;
      }
      if (r.size <= 0 || r.size > MAX_SINGLE_RANGE_BYTES) {
        continue;
      }
      if (excludedBases.has(normalizePtrKey(r.base))) {
        continue;
      }
      const filePath = r.file && typeof r.file.path === "string" ? r.file.path : "";
      if (filePath && isSystemFilePath(filePath)) {
        continue;
      }

      let mod = null;
      try {
        mod = Process.findModuleByAddress(r.base);
      } catch (_e) {
        mod = null;
      }

      let priority;
      if (mod) {
        if (!isValidGameModule(mod, testCfg)) {
          continue;
        }
        priority = 0;
      } else if (!filePath) {
        // Private / heap RW memory gets priority ahead of mapped non-module files.
        priority = r.size <= 16 * 1024 * 1024 ? 1 : 2;
      } else {
        priority = 3;
      }

      if (r.size <= SCAN_CHUNK_BYTES) {
        candidates.push({ base: r.base, size: r.size, priority: priority });
      } else {
        // Slice >64 MB heap segments with 1 KB overlap so boundary-straddling strings are never missed.
        const step = SCAN_CHUNK_BYTES - SCAN_CHUNK_OVERLAP_BYTES;
        let offset = 0;
        while (offset < r.size) {
          const sliceLen = Math.min(SCAN_CHUNK_BYTES, r.size - offset);
          candidates.push({
            base: r.base.add(offset),
            size: sliceLen,
            priority: priority,
          });
          if (offset + sliceLen >= r.size) {
            break;
          }
          offset += step;
        }
      }
    }

    candidates.sort(function (a, b) {
      if (a.priority !== b.priority) {
        return a.priority - b.priority;
      }
      return a.size - b.size;
    });
    return candidates;
  }

  function resolveCodeOwner(fromAddr, testCfg) {
    if (!isPlausiblePtr(fromAddr)) {
      return null;
    }

    if (testCfg && Array.isArray(testCfg.allowCodeRanges)) {
      for (let i = 0; i < testCfg.allowCodeRanges.length; i++) {
        const cr = testCfg.allowCodeRanges[i];
        if (!cr || !cr.base || typeof cr.size !== "number" || cr.size <= 0) {
          continue;
        }
        const base = ptr(cr.base);
        const end = base.add(cr.size);
        if (fromAddr.compare(base) >= 0 && fromAddr.compare(end) < 0) {
          return {
            base: base,
            size: cr.size,
            name: typeof cr.moduleName === "string" && cr.moduleName ? cr.moduleName : "TestCode.exe",
            isPeModule: Boolean(cr.isPeModule),
          };
        }
      }
    }

    let mod = null;
    try {
      mod = Process.findModuleByAddress(fromAddr);
    } catch (_e) {
      mod = null;
    }
    if (!isValidGameModule(mod, testCfg)) {
      return null;
    }
    return {
      base: mod.base,
      size: mod.size,
      name: mod.name,
      isPeModule: true,
    };
  }

  function resolveX64PdataFunctionStartRva(modBase, modSize, targetRva) {
    try {
      if (modBase.readU16() !== 0x5a4d) {
        return -1;
      }
      const peOff = modBase.add(0x3c).readU32();
      if (peOff < 0x40 || peOff + 24 + 144 > modSize) {
        return -1;
      }
      const nt = modBase.add(peOff);
      if (nt.readU32() !== 0x00004550) {
        return -1;
      }
      const machine = nt.add(4).readU16();
      const optSize = nt.add(20).readU16();
      if (machine !== 0x8664 || optSize < 144) {
        return -1;
      }

      const opt = nt.add(24);
      if (opt.readU16() !== 0x020b) {
        return -1;
      }
      const imageSize = Math.max(modSize || 0, opt.add(56).readU32());
      const numDirs = opt.add(108).readU32();
      if (numDirs <= 3) {
        return -1;
      }

      // Data Directory #3: IMAGE_DIRECTORY_ENTRY_EXCEPTION (.pdata), offset 112 + 3*8 = 136
      const pdataRva = opt.add(136).readU32();
      const pdataSize = opt.add(140).readU32();
      if (pdataRva === 0 || pdataSize < 12 || pdataRva + pdataSize > imageSize) {
        return -1;
      }

      const pdataBase = modBase.add(pdataRva);
      const count = Math.floor(pdataSize / 12);
      let lo = 0;
      let hi = count - 1;
      let hitBegin = -1;
      let hitUnwind = 0;

      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const entry = pdataBase.add(mid * 12);
        const beginRva = entry.readU32();
        const endRva = entry.add(4).readU32();
        if (targetRva < beginRva) {
          hi = mid - 1;
        } else if (targetRva >= endRva) {
          lo = mid + 1;
        } else {
          hitBegin = beginRva;
          hitUnwind = entry.add(8).readU32();
          break;
        }
      }

      if (hitBegin <= 0) {
        return -1;
      }

      // Follow low-bit RUNTIME_FUNCTION forwarding or UNW_FLAG_CHAININFO (0x4) up to 4 hops
      let curBegin = hitBegin;
      let curUnwind = hitUnwind;
      for (let hop = 0; hop < 4 && curUnwind > 0; hop++) {
        if ((curUnwind & 1) !== 0) {
          const refRva = curUnwind & ~1;
          if (refRva === 0 || refRva + 12 > imageSize) {
            break;
          }
          const refRf = modBase.add(refRva);
          const nextBegin = refRf.readU32();
          const nextEnd = refRf.add(4).readU32();
          const nextUnwind = refRf.add(8).readU32();
          if (nextBegin === 0 || nextBegin > curBegin || nextEnd <= nextBegin) {
            break;
          }
          curBegin = nextBegin;
          curUnwind = nextUnwind;
          continue;
        }

        if (curUnwind + 4 > imageSize) {
          break;
        }
        const uw = modBase.add(curUnwind);
        const verFlags = uw.readU8();
        const flags = (verFlags >>> 3) & 0x1f;
        // UNW_FLAG_CHAININFO === 0x4
        if ((flags & 0x04) === 0) {
          break;
        }
        const countOfCodes = uw.add(2).readU8();
        const alignedCodes = (countOfCodes + 1) & ~1;
        const chainedOff = 4 + alignedCodes * 2;
        if (curUnwind + chainedOff + 12 > imageSize) {
          break;
        }
        const chainedRf = uw.add(chainedOff);
        const parentBegin = chainedRf.readU32();
        const parentEnd = chainedRf.add(4).readU32();
        const parentUnwind = chainedRf.add(8).readU32();
        if (parentBegin === 0 || parentBegin > curBegin || parentEnd <= parentBegin) {
          break;
        }
        curBegin = parentBegin;
        curUnwind = parentUnwind;
      }

      return curBegin > 0 ? curBegin : -1;
    } catch (_e) {
      return -1;
    }
  }

  function hasPrologueBoundaryBefore(cand, minAddr) {
    if (cand.equals(minAddr)) {
      return true;
    }
    try {
      const prev1 = cand.sub(1).readU8();
      if (prev1 === 0xcc || prev1 === 0xc3) {
        return true;
      }
      if (cand.sub(minAddr).compare(ptr(3)) >= 0) {
        const prev3 = cand.sub(3).readU8();
        if (prev3 === 0xc2) {
          return true;
        }
        const prev2 = cand.sub(2).readU8();
        if (prev1 === 0x90 && (prev2 === 0xcc || prev2 === 0xc3 || prev2 === 0x90)) {
          return true;
        }
        if (prev1 === 0x00 && prev2 === 0x00 && cand.and(0xf).isNull()) {
          return true;
        }
      }
    } catch (_e) {
      return false;
    }
    return false;
  }

  function matchesStandardPrologue(cand) {
    try {
      const b0 = cand.readU8();
      const b1 = cand.add(1).readU8();
      const b2 = cand.add(2).readU8();
      const b3 = cand.add(3).readU8();

      if (IS_X64) {
        // 48 89 [4C|54|5C|74|7C] 24 disp8  (mov [rsp+disp8], rcx/rdx/rbx/rsi/rdi)
        if (
          b0 === 0x48 &&
          b1 === 0x89 &&
          (b2 === 0x5c || b2 === 0x4c || b2 === 0x54 || b2 === 0x74 || b2 === 0x7c) &&
          b3 === 0x24
        ) {
          return true;
        }
        // 48 83 EC imm8 / 48 81 EC imm32  (sub rsp, imm)
        if (b0 === 0x48 && (b1 === 0x83 || b1 === 0x81) && b2 === 0xec) {
          return true;
        }
        // 40 [53|55|56|57]  (rex push rbx/rbp/rsi/rdi)
        if (b0 === 0x40 && (b1 === 0x53 || b1 === 0x55 || b1 === 0x56 || b1 === 0x57)) {
          return true;
        }
        // 55 48 89 E5 / 55 48 8B EC  (push rbp; mov rbp, rsp)
        if (
          b0 === 0x55 &&
          b1 === 0x48 &&
          ((b2 === 0x89 && b3 === 0xe5) || (b2 === 0x8b && b3 === 0xec))
        ) {
          return true;
        }
      } else if (IS_IA32) {
        // 55 8B EC / 55 89 E5  (push ebp; mov ebp, esp)
        if (b0 === 0x55 && ((b1 === 0x8b && b2 === 0xec) || (b1 === 0x89 && b2 === 0xe5))) {
          return true;
        }
        // 83 EC imm8 / 81 EC imm32  (sub esp, imm)
        if ((b0 === 0x83 || b0 === 0x81) && b1 === 0xec) {
          return true;
        }
        // 53 56 / 56 57  (push ebx; push esi / push esi; push edi)
        if ((b0 === 0x53 && b1 === 0x56) || (b0 === 0x56 && b1 === 0x57)) {
          return true;
        }
      }
    } catch (_e) {
      return false;
    }
    return false;
  }

  function scanBackwardPrologue(ownerBase, fromAddr) {
    let minAddr = ownerBase;
    try {
      const codeRange = Process.findRangeByAddress(fromAddr);
      if (codeRange && codeRange.base && codeRange.base.compare(minAddr) > 0) {
        minAddr = codeRange.base;
      }
    } catch (_e) {
      // Keep ownerBase as lower bound.
    }

    const maxBack = Math.min(256, Math.max(0, fromAddr.sub(minAddr).toInt32()));
    for (let off = 0; off <= maxBack; off++) {
      const cand = fromAddr.sub(off);
      if (hasPrologueBoundaryBefore(cand, minAddr) && matchesStandardPrologue(cand)) {
        return cand;
      }
    }
    return null;
  }

  function resolveEnclosingFunction(owner, fromAddr, testCfg) {
    if (testCfg && Array.isArray(testCfg.knownFunctions)) {
      for (let i = 0; i < testCfg.knownFunctions.length; i++) {
        const kf = testCfg.knownFunctions[i];
        if (!kf || !kf.start || !kf.end) {
          continue;
        }
        const s = ptr(kf.start);
        const e = ptr(kf.end);
        if (fromAddr.compare(s) >= 0 && fromAddr.compare(e) < 0) {
          const entryAddr = kf.entry ? ptr(kf.entry) : s;
          const baseAddr = kf.moduleBase ? ptr(kf.moduleBase) : owner.base;
          const rvaHex = entryAddr.sub(baseAddr).toString(16).replace(/^0x/i, "").toLowerCase();
          return {
            moduleName: kf.moduleName || owner.name,
            entryAddr: entryAddr,
            rvaHex: rvaHex || "0",
          };
        }
      }
    }

    if (IS_X64 && owner.isPeModule) {
      const delta = fromAddr.sub(owner.base);
      const targetRva = delta.toInt32() >>> 0;
      const beginRva = resolveX64PdataFunctionStartRva(owner.base, owner.size, targetRva);
      if (beginRva > 0) {
        return {
          moduleName: owner.name,
          entryAddr: owner.base.add(beginRva),
          rvaHex: beginRva.toString(16).toLowerCase(),
        };
      }
    }

    const fallbackEntry = scanBackwardPrologue(owner.base, fromAddr);
    if (fallbackEntry && fallbackEntry.compare(owner.base) >= 0) {
      const rvaHex = fallbackEntry.sub(owner.base).toString(16).replace(/^0x/i, "").toLowerCase();
      return {
        moduleName: owner.name,
        entryAddr: fallbackEntry,
        rvaHex: rvaHex || "0",
      };
    }
    return null;
  }

  function parseSlotSpec(slotSpec) {
    if (typeof slotSpec !== "string") {
      return null;
    }
    const clean = slotSpec.trim().toLowerCase();
    const match =
      /^(arg[0-7]|rcx|rdx|r8|r9|eax|ecx|edx|stack[0-7])(?:\+(deref|0x[0-9a-f]{1,4}|off0x[0-9a-f]{1,4}|sso8|sso16))?$/.exec(
        clean
      );
    if (!match) {
      return null;
    }
    const baseName = match[1];
    const modPart = match[2] || "";
    let kind = "raw";
    let offset = 0;
    if (modPart === "deref") {
      kind = "deref";
      offset = 0;
    } else if (modPart.startsWith("0x")) {
      kind = "deref";
      offset = parseInt(modPart.slice(2), 16);
    } else if (modPart.startsWith("off0x")) {
      kind = "off";
      offset = parseInt(modPart.slice(5), 16);
      if (offset <= 0 || offset > 0x200) {
        return null;
      }
    } else if (modPart === "sso8") {
      kind = "sso8";
    } else if (modPart === "sso16") {
      kind = "sso16";
    }
    return {
      canonical: clean,
      baseName: baseName,
      kind: kind,
      offset: offset,
      hasDeref: kind === "deref",
      derefOffset: kind === "deref" ? offset : 0,
    };
  }

  function readSlotSizeField(ptrAddr) {
    if (IS_X64) {
      const u64 = ptrAddr.readU64();
      if (u64.compare(uint64(0x100000)) > 0) {
        return -1;
      }
      return u64.toNumber();
    }
    const u32 = ptrAddr.readU32();
    return u32 <= 0x100000 ? u32 : -1;
  }

  // Declarative SLOT_READERS registry: extend here to support additional engine string containers.
  const SLOT_READERS = {
    raw(basePtr, _parsedSlot) {
      return basePtr;
    },
    deref(basePtr, parsedSlot) {
      const target = basePtr.add(parsedSlot.offset).readPointer();
      return isPlausiblePtr(target) ? target : null;
    },
    off(basePtr, parsedSlot) {
      const target = basePtr.add(parsedSlot.offset);
      return isPlausiblePtr(target) ? target : null;
    },
    sso8(basePtr, _parsedSlot) {
      const sizeOff = 0x10;
      const capOff = IS_X64 ? 0x18 : 0x14;
      const size = readSlotSizeField(basePtr.add(sizeOff));
      const cap = readSlotSizeField(basePtr.add(capOff));
      if (size < 2 || size > 4096 || cap < 15 || cap > 65536) {
        return null;
      }
      if (cap === 15) {
        if (size >= 16 || basePtr.add(size).readU8() !== 0) {
          return null;
        }
        return basePtr;
      }
      if (size > cap) {
        return null;
      }
      const heapPtr = basePtr.readPointer();
      if (!isPlausiblePtr(heapPtr) || heapPtr.add(size).readU8() !== 0) {
        return null;
      }
      return heapPtr;
    },
    sso16(basePtr, _parsedSlot) {
      const sizeOff = 0x10;
      const capOff = IS_X64 ? 0x18 : 0x14;
      const size = readSlotSizeField(basePtr.add(sizeOff));
      const cap = readSlotSizeField(basePtr.add(capOff));
      if (size < 2 || size > 2048 || cap < 7 || cap > 32768) {
        return null;
      }
      if (cap === 7) {
        if (size >= 8 || basePtr.add(size * 2).readU16() !== 0) {
          return null;
        }
        return basePtr;
      }
      if (size > cap) {
        return null;
      }
      const heapPtr = basePtr.readPointer();
      if (!isPlausiblePtr(heapPtr) || heapPtr.add(size * 2).readU16() !== 0) {
        return null;
      }
      return heapPtr;
    },
  };

  function isSlotCompatibleWithEncoding(parsedSlot, encoding) {
    if (!parsedSlot) {
      return false;
    }
    if (parsedSlot.kind === "sso8") {
      return encoding === "utf-8" || encoding === "cp932";
    }
    if (parsedSlot.kind === "sso16") {
      return encoding === "utf-16-le";
    }
    return true;
  }

  function resolveBaseRegisterPointer(context, args, parsedSlot) {
    if (!parsedSlot || !context) {
      return null;
    }

    let basePtr = null;
    const b = parsedSlot.baseName;
    try {
      if (IS_X64) {
        if (b === "rcx" || b === "arg0") {
          basePtr = context.rcx;
        } else if (b === "rdx" || b === "arg1") {
          basePtr = context.rdx;
        } else if (b === "r8" || b === "arg2") {
          basePtr = context.r8;
        } else if (b === "r9" || b === "arg3") {
          basePtr = context.r9;
        } else if (b.startsWith("arg")) {
          const idx = parseInt(b.slice(3), 10);
          basePtr = context.rsp.add(0x28 + (idx - 4) * 8).readPointer();
        } else if (b.startsWith("stack")) {
          const sIdx = parseInt(b.slice(5), 10);
          basePtr = context.rsp.add(0x28 + sIdx * 8).readPointer();
        }
      } else if (IS_IA32) {
        if (b === "eax") {
          basePtr = context.eax;
        } else if (b === "ecx") {
          basePtr = context.ecx;
        } else if (b === "edx") {
          basePtr = context.edx;
        } else if (b.startsWith("stack")) {
          const sIdx = parseInt(b.slice(5), 10);
          basePtr = context.esp.add(4 + sIdx * 4).readPointer();
        } else if (b.startsWith("arg")) {
          const aIdx = parseInt(b.slice(3), 10);
          basePtr = context.esp.add(4 + aIdx * 4).readPointer();
        }
      }
    } catch (_e) {
      basePtr = null;
    }

    if (!basePtr && args && parsedSlot.baseName.startsWith("arg")) {
      try {
        const idx = parseInt(parsedSlot.baseName.slice(3), 10);
        basePtr = args[idx];
      } catch (_e) {
        basePtr = null;
      }
    }

    return isPlausiblePtr(basePtr) ? basePtr : null;
  }

  function resolveSlotPointer(context, args, parsedSlot) {
    const basePtr = resolveBaseRegisterPointer(context, args, parsedSlot);
    if (!basePtr) {
      return null;
    }
    const reader = SLOT_READERS[parsedSlot.kind];
    if (typeof reader !== "function") {
      return null;
    }
    try {
      return reader(basePtr, parsedSlot);
    } catch (_e) {
      return null;
    }
  }

  function isBadControlCodepoint(cp) {
    return (
      (cp >= 0x01 && cp <= 0x08) ||
      cp === 0x0b ||
      cp === 0x0c ||
      (cp >= 0x0e && cp <= 0x1f) ||
      (cp >= 0x7f && cp <= 0x9f)
    );
  }

  function isNaturalReadableChar(cp) {
    if ((cp >= 0x30 && cp <= 0x39) || (cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) {
      return true;
    }
    if (cp >= 0x00c0 && cp <= 0x024f) {
      return true;
    }
    if (cp >= 0x1e00 && cp <= 0x1eff) {
      return true;
    }
    // Hiragana, Katakana, CJK punctuation, Kanji, Fullwidth forms
    if (cp >= 0x3000 && cp <= 0x30ff) {
      return true;
    }
    if (cp >= 0x4e00 && cp <= 0x9fff) {
      return true;
    }
    if (cp >= 0xff01 && cp <= 0xff60) {
      return true;
    }
    return false;
  }

  function readPageSafeBytes(startPtr, maxBytes, stepUnit) {
    const out = [];
    let cur = startPtr;
    let remaining = maxBytes;

    while (remaining > 0) {
      const pageOffset = cur.and(PAGE_SIZE - 1).toInt32();
      const chunkLen = Math.min(remaining, PAGE_SIZE - pageOffset);
      if (chunkLen < stepUnit) {
        break;
      }
      let ab;
      try {
        ab = cur.readByteArray(chunkLen);
      } catch (_e) {
        break;
      }
      if (!ab) {
        break;
      }
      const view = new Uint8Array(ab);
      if (view.length < stepUnit) {
        break;
      }

      if (stepUnit === 1) {
        for (let i = 0; i < view.length; i++) {
          if (view[i] === 0) {
            return out;
          }
          out.push(view[i]);
        }
      } else if (stepUnit === 2) {
        const limit = view.length - (view.length % 2);
        for (let i = 0; i < limit; i += 2) {
          if (view[i] === 0 && view[i + 1] === 0) {
            return out;
          }
          out.push(view[i], view[i + 1]);
        }
      } else if (stepUnit === 4) {
        const limit = view.length - (view.length % 4);
        for (let i = 0; i < limit; i += 4) {
          if (view[i] === 0 && view[i + 1] === 0 && view[i + 2] === 0 && view[i + 3] === 0) {
            return out;
          }
          out.push(view[i], view[i + 1], view[i + 2], view[i + 3]);
        }
      }

      cur = cur.add(view.length);
      remaining -= view.length;
    }
    return out;
  }

  function readEncodedStringPayload(strPtr, encoding, strictProbe) {
    if (!isPlausiblePtr(strPtr)) {
      return null;
    }

    if (encoding === "utf-16-le") {
      const bytes = readPageSafeBytes(strPtr, 2048, 2);
      const unitCount = bytes.length >>> 1;
      if (unitCount < 2) {
        return null;
      }
      if (strictProbe && IS_X64 && bytes.length === 6) {
        // Canonical 48-bit x64 pointers (0x00007FF7........) have 6 non-zero bytes + 0x0000
        // where high word 0x7FF0..0x7FFF lands inside CJK Unified Ideographs (U+4E00..U+9FFF).
        // Reject live memory pointers (such as C++ vtables at [this+0x0])!
        try {
          const possiblePtr = strPtr.readPointer();
          if (isPlausiblePtr(possiblePtr) && Process.findRangeByAddress(possiblePtr) !== null) {
            return null;
          }
        } catch (_e) {
          // Not a valid pointer; continue checking UTF-16 text.
        }
      }
      let nonSpace = 0;
      let readable = 0;
      for (let i = 0; i < bytes.length; i += 2) {
        const u16 = bytes[i] | (bytes[i + 1] << 8);
        if (isBadControlCodepoint(u16)) {
          return null;
        }
        if (strictProbe && u16 >= 0xe000 && u16 <= 0xf8ff) {
          return null;
        }
        if (u16 >= 0xd800 && u16 <= 0xdbff) {
          if (i + 3 >= bytes.length) {
            return null;
          }
          const lo = bytes[i + 2] | (bytes[i + 3] << 8);
          if (lo < 0xdc00 || lo > 0xdfff) {
            return null;
          }
          i += 2;
          nonSpace += 1;
          readable += 1;
          continue;
        }
        if (u16 >= 0xdc00 && u16 <= 0xdfff) {
          return null;
        }
        if (u16 !== 0x20 && u16 !== 0x09 && u16 !== 0x0a && u16 !== 0x0d && u16 !== 0x3000) {
          nonSpace += 1;
        }
        if (isNaturalReadableChar(u16)) {
          readable += 1;
        }
      }
      if (nonSpace < 2 || (strictProbe && readable < 2)) {
        return null;
      }
      try {
        const text = strPtr.readUtf16String(unitCount);
        if (!text || text.trim().length < 2) {
          return null;
        }
        return { text: text, rawHex: null, encoding: "utf-16-le", readableCount: readable };
      } catch (_e) {
        return null;
      }
    }

    if (encoding === "utf-32-le") {
      const bytes = readPageSafeBytes(strPtr, 4096, 4);
      const cpCount = bytes.length >>> 2;
      if (cpCount < 2) {
        return null;
      }
      let nonSpace = 0;
      let readable = 0;
      for (let i = 0; i < bytes.length; i += 4) {
        const cp =
          (bytes[i] |
            (bytes[i + 1] << 8) |
            (bytes[i + 2] << 16) |
            (bytes[i + 3] * 0x1000000)) >>>
          0;
        if (cp === 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
          return null;
        }
        if (isBadControlCodepoint(cp)) {
          return null;
        }
        if (strictProbe && cp >= 0xe000 && cp <= 0xf8ff) {
          return null;
        }
        if (cp !== 0x20 && cp !== 0x09 && cp !== 0x0a && cp !== 0x0d && cp !== 0x3000) {
          nonSpace += 1;
        }
        if (isNaturalReadableChar(cp)) {
          readable += 1;
        }
      }
      if (nonSpace < 2 || (strictProbe && readable < 2)) {
        return null;
      }
      return {
        text: null,
        rawHex: HookRuntime.bytesToHex(bytes),
        encoding: "utf-32-le",
        readableCount: readable,
      };
    }

    if (encoding === "utf-8") {
      const bytes = readPageSafeBytes(strPtr, 1536, 1);
      if (bytes.length < 2) {
        return null;
      }
      let charCount = 0;
      let nonSpace = 0;
      let readable = 0;
      let idx = 0;
      while (idx < bytes.length) {
        const b0 = bytes[idx];
        let cp = 0;
        if (b0 < 0x80) {
          cp = b0;
          idx += 1;
        } else if (b0 >= 0xc2 && b0 <= 0xdf) {
          if (idx + 1 >= bytes.length) {
            return null;
          }
          const b1 = bytes[idx + 1];
          if ((b1 & 0xc0) !== 0x80) {
            return null;
          }
          cp = ((b0 & 0x1f) << 6) | (b1 & 0x3f);
          idx += 2;
        } else if (b0 >= 0xe0 && b0 <= 0xef) {
          if (idx + 2 >= bytes.length) {
            return null;
          }
          const b1 = bytes[idx + 1];
          const b2 = bytes[idx + 2];
          if ((b1 & 0xc0) !== 0x80 || (b2 & 0xc0) !== 0x80) {
            return null;
          }
          if ((b0 === 0xe0 && b1 < 0xa0) || (b0 === 0xed && b1 >= 0xa0)) {
            return null;
          }
          cp = ((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f);
          idx += 3;
        } else if (b0 >= 0xf0 && b0 <= 0xf4) {
          if (idx + 3 >= bytes.length) {
            return null;
          }
          const b1 = bytes[idx + 1];
          const b2 = bytes[idx + 2];
          const b3 = bytes[idx + 3];
          if ((b1 & 0xc0) !== 0x80 || (b2 & 0xc0) !== 0x80 || (b3 & 0xc0) !== 0x80) {
            return null;
          }
          if ((b0 === 0xf0 && b1 < 0x90) || (b0 === 0xf4 && b1 > 0x8f)) {
            return null;
          }
          cp =
            ((b0 & 0x07) << 18) |
            ((b1 & 0x3f) << 12) |
            ((b2 & 0x3f) << 6) |
            (b3 & 0x3f);
          idx += 4;
        } else {
          return null;
        }

        if (isBadControlCodepoint(cp) || (strictProbe && cp >= 0xe000 && cp <= 0xf8ff)) {
          return null;
        }
        charCount += 1;
        if (cp !== 0x20 && cp !== 0x09 && cp !== 0x0a && cp !== 0x0d && cp !== 0x3000) {
          nonSpace += 1;
        }
        if (isNaturalReadableChar(cp)) {
          readable += 1;
        }
      }
      if (charCount < 2 || nonSpace < 2 || (strictProbe && readable < 2)) {
        return null;
      }
      return {
        text: null,
        rawHex: HookRuntime.bytesToHex(bytes),
        encoding: "utf-8",
        readableCount: readable,
      };
    }

    if (encoding === "cp932") {
      const bytes = readPageSafeBytes(strPtr, 1024, 1);
      if (bytes.length < 2) {
        return null;
      }
      let charCount = 0;
      let nonSpace = 0;
      let idx = 0;
      while (idx < bytes.length) {
        const b0 = bytes[idx];
        if (b0 === 0x09 || b0 === 0x0a || b0 === 0x0d || (b0 >= 0x20 && b0 <= 0x7e)) {
          charCount += 1;
          if (b0 > 0x20) {
            nonSpace += 1;
          }
          idx += 1;
        } else if (b0 >= 0xa1 && b0 <= 0xdf) {
          charCount += 1;
          nonSpace += 1;
          idx += 1;
        } else if ((b0 >= 0x81 && b0 <= 0x9f) || (b0 >= 0xe0 && b0 <= 0xfc)) {
          if (idx + 1 >= bytes.length) {
            return null;
          }
          const b1 = bytes[idx + 1];
          if (!((b1 >= 0x40 && b1 <= 0x7e) || (b1 >= 0x80 && b1 <= 0xfc))) {
            return null;
          }
          charCount += 1;
          nonSpace += 1;
          idx += 2;
        } else {
          return null;
        }
      }
      if (charCount < 2 || nonSpace < 2) {
        return null;
      }
      return {
        text: null,
        rawHex: HookRuntime.bytesToHex(bytes),
        encoding: "cp932",
        readableCount: nonSpace,
      };
    }

    return null;
  }

  const PARSED_PROBE_SLOTS = PROBE_SLOTS.map(parseSlotSpec).filter(Boolean);

  function probeEntryArguments(context, args, matchedPages, candidateEncodings) {
    const resolvedSlots = [];
    for (let i = 0; i < PARSED_PROBE_SLOTS.length; i++) {
      const ps = PARSED_PROBE_SLOTS[i];
      const strPtr = resolveSlotPointer(context, args, ps);
      if (strPtr) {
        resolvedSlots.push({ slot: ps, ptr: strPtr });
      }
    }
    if (resolvedSlots.length === 0) {
      return null;
    }

    // Pass 1A: Exact matched buffer address from Memory.scanSync (100% bullseye)
    for (let i = 0; i < resolvedSlots.length; i++) {
      const item = resolvedSlots[i];
      const ptrKey = normalizePtrKey(item.ptr);
      const pageKey = normalizePtrKey(item.ptr.and(PAGE_MASK));
      const pageRec = matchedPages.get(pageKey);
      if (!pageRec || !pageRec.hitAddrs || !pageRec.hitAddrs.has(ptrKey)) {
        continue;
      }
      const pageEncs = Array.from(pageRec.encodings);
      for (let e = 0; e < pageEncs.length; e++) {
        const enc = pageEncs[e];
        if (!isSlotCompatibleWithEncoding(item.slot, enc)) {
          continue;
        }
        const payload = readEncodedStringPayload(item.ptr, enc, true);
        if (payload) {
          return {
            slotSpec: item.slot.canonical,
            parsedSlot: item.slot,
            encoding: enc,
            payload: payload,
            tier: 3,
            readableCount: payload.readableCount || 2,
          };
        }
      }
    }

    // Pass 1B: Same 4-KB monitored page match
    for (let i = 0; i < resolvedSlots.length; i++) {
      const item = resolvedSlots[i];
      const pageKey = normalizePtrKey(item.ptr.and(PAGE_MASK));
      const pageRec = matchedPages.get(pageKey);
      if (!pageRec) {
        continue;
      }
      const pageEncs = Array.from(pageRec.encodings);
      for (let e = 0; e < pageEncs.length; e++) {
        const enc = pageEncs[e];
        if (!isSlotCompatibleWithEncoding(item.slot, enc)) {
          continue;
        }
        const payload = readEncodedStringPayload(item.ptr, enc, true);
        if (payload) {
          return {
            slotSpec: item.slot.canonical,
            parsedSlot: item.slot,
            encoding: enc,
            payload: payload,
            tier: 2,
            readableCount: payload.readableCount || 2,
          };
        }
      }
    }

    // Pass 2: Newly allocated string buffer on next dialogue turn matching candidate encodings
    for (let i = 0; i < resolvedSlots.length; i++) {
      const item = resolvedSlots[i];
      for (let e = 0; e < candidateEncodings.length; e++) {
        const enc = candidateEncodings[e];
        if (!isSlotCompatibleWithEncoding(item.slot, enc)) {
          continue;
        }
        const payload = readEncodedStringPayload(item.ptr, enc, true);
        if (payload) {
          return {
            slotSpec: item.slot.canonical,
            parsedSlot: item.slot,
            encoding: enc,
            payload: payload,
            tier: 1,
            readableCount: payload.readableCount || 2,
          };
        }
      }
    }

    return null;
  }

  function buildAutoHookSpec(moduleName, rvaHex, slotSpec, encoding) {
    return "auto:" + moduleName + "+0x" + rvaHex + "|" + slotSpec + "|" + encoding;
  }

  function normalizeSpecKey(moduleName, rvaHex, slotSpec, encoding) {
    return (
      "auto:" +
      moduleName.toLowerCase() +
      "+0x" +
      rvaHex.toLowerCase() +
      "|" +
      slotSpec.toLowerCase() +
      "|" +
      encoding.toLowerCase()
    );
  }

  function computeCandidateScore(fnInfo, hit) {
    const depth = typeof fnInfo.callerDepth === "number" ? fnInfo.callerDepth : 0;
    const tierScore = (hit.tier || 1) * 1000;
    const depthBonus = depth >= 1 && depth <= 3 ? 250 : depth > 3 ? -100 : 0;
    const lenBonus = Math.min(240, (hit.readableCount || 2) * 6);
    const slotBonus =
      hit.parsedSlot && (hit.parsedSlot.kind === "sso8" || hit.parsedSlot.kind === "sso16")
        ? 40
        : 0;
    return tierScore + depthBonus + lenBonus + slotBonus;
  }

  function finalizeBestCandidate() {
    evalSettleTimer = null;
    if (HookRuntime._disposed || !discoveryActive) {
      return;
    }

    if (monitorActive) {
      const elapsed = Date.now() - lastOnAccessTs;
      if (elapsed < MONITOR_MIN_VEH_GRACE_MS) {
        evalSettleTimer = setTimeout(
          finalizeBestCandidate,
          Math.max(10, MONITOR_REARM_DELAY_MS - elapsed)
        );
        return;
      }
    }

    let winner = null;
    for (let i = 0; i < candidateListeners.length; i++) {
      const holder = candidateListeners[i];
      if (!holder || holder.isSpammer || !holder.bestMatch || !holder.listener) {
        continue;
      }
      if (!winner || holder.bestMatch.score > winner.bestMatch.score) {
        winner = holder;
      }
    }

    if (!winner) {
      return;
    }

    const best = winner.bestMatch;
    const fnInfo = winner.fnInfo;
    const hit = best.hit;
    const spec = buildAutoHookSpec(fnInfo.moduleName, fnInfo.rvaHex, hit.slotSpec, hit.encoding);
    const specKey = normalizeSpecKey(
      fnInfo.moduleName,
      fnInfo.rvaHex,
      hit.slotSpec,
      hit.encoding
    );
    const label = "Auto OCR (" + fnInfo.moduleName + "+0x" + fnInfo.rvaHex + ")";

    if (!installedAutoHooks.has(specKey)) {
      winner.promoted = true;
      winner.activatePromotion({
        spec: spec,
        label: label,
        parsedSlot: hit.parsedSlot,
        encoding: hit.encoding,
      });
      installedAutoHooks.set(specKey, winner.listener);
    }

    const emitPayload = winner.latestPayload || hit.payload;
    // Safe synchronous disable outside VEH (verified >= MONITOR_MIN_VEH_GRACE_MS since last fault)
    // so all PAGE_GUARD flags are guaranteed cleared before auto_hook_found is emitted.
    stopActiveDiscovery(true);
    submitAutoHookPayload(spec, label, emitPayload);
    send({
      type: "auto_hook_found",
      spec: spec,
    });
  }

  function scheduleEvalSettle() {
    if (evalSettleTimer !== null || !discoveryActive || HookRuntime._disposed) {
      return;
    }
    evalSettleTimer = setTimeout(function () {
      finalizeBestCandidate();
    }, EVAL_SETTLE_MS);
  }

  function looksLikeCallReturnAddress(retAddr, ownerBase) {
    try {
      const minDelta = retAddr.sub(ownerBase).toInt32();
      if (minDelta >= 5 && retAddr.sub(5).readU8() === 0xe8) {
        return true;
      }
      const maxBack = Math.min(7, minDelta);
      for (let off = 2; off <= maxBack; off++) {
        if (retAddr.sub(off).readU8() === 0xff) {
          const modrm = retAddr.sub(off - 1).readU8();
          if (((modrm >>> 3) & 0x07) === 2) {
            return true;
          }
        }
      }
    } catch (_e) {
      return false;
    }
    return false;
  }

  function collectCallerChainFunctions(fromAddr, cpuContext, testCfg) {
    const found = [];
    const seenKeys = new Set();
    let primaryModuleLower = "";

    function tryAddResolved(owner, probeAddr, depth) {
      const ownerLower = owner.name.toLowerCase();
      if (primaryModuleLower && ownerLower !== primaryModuleLower) {
        return false;
      }
      const fnInfo = resolveEnclosingFunction(owner, probeAddr, testCfg);
      if (!fnInfo) {
        return false;
      }
      const modLower = fnInfo.moduleName.toLowerCase();
      if (!primaryModuleLower) {
        primaryModuleLower = modLower;
      } else if (modLower !== primaryModuleLower) {
        return false;
      }
      const key = modLower + "+0x" + fnInfo.rvaHex;
      if (seenKeys.has(key)) {
        return true;
      }
      seenKeys.add(key);
      fnInfo.callerDepth = depth;
      found.push(fnInfo);
      return true;
    }

    if (isPlausiblePtr(fromAddr)) {
      const leafOwner = resolveCodeOwner(fromAddr, testCfg);
      if (leafOwner) {
        tryAddResolved(leafOwner, fromAddr, 0);
      }
    }

    // Pure-JS stack return-address scan (safe inside Windows VEH PAGE_GUARD without RtlVirtualUnwind).
    // Once locked onto a game module, stay within that same module so unwinding never crosses into
    // FFI / OS / host runtime frames.
    const sp = cpuContext ? (IS_X64 ? cpuContext.rsp : cpuContext.esp) : null;
    if (isPlausiblePtr(sp)) {
      for (
        let slotIdx = 0;
        slotIdx < MAX_STACK_SCAN_SLOTS && found.length <= MAX_CALLER_DEPTH;
        slotIdx++
      ) {
        let retCand = null;
        try {
          retCand = sp.add(slotIdx * PTR_SIZE).readPointer();
        } catch (_e) {
          break;
        }
        if (!isPlausiblePtr(retCand)) {
          continue;
        }
        const probeAddr = retCand.sub(1);
        const owner = resolveCodeOwner(probeAddr, testCfg);
        if (!owner) {
          continue;
        }
        if (primaryModuleLower && owner.name.toLowerCase() !== primaryModuleLower) {
          break;
        }
        if (!looksLikeCallReturnAddress(retCand, owner.base)) {
          continue;
        }
        const nextDepth = found.length;
        if (nextDepth > MAX_CALLER_DEPTH) {
          break;
        }
        tryAddResolved(owner, probeAddr, nextDepth);
      }
    }

    return found;
  }

  function attachCandidateListenerNow(fnInfo, matchedPages, candidateEncodings) {
    if (HookRuntime._disposed || !discoveryActive || monitorActive) {
      return;
    }

    let promotedConfig = null;
    const holder = {
      listener: null,
      promoted: false,
      isSpammer: false,
      firstCallTs: 0,
      windowCalls: 0,
      totalCalls: 0,
      checkedDirectCaller: false,
      bestMatch: null,
      latestPayload: null,
      fnInfo: fnInfo,
      activatePromotion(cfg) {
        promotedConfig = cfg;
      },
    };

    try {
      holder.listener = Interceptor.attach(fnInfo.entryAddr, {
        onEnter(args) {
          if (HookRuntime._disposed) {
            return;
          }

          if (promotedConfig !== null) {
            const strPtr = resolveSlotPointer(this.context, args, promotedConfig.parsedSlot);
            if (!strPtr) {
              return;
            }
            const payload = readEncodedStringPayload(strPtr, promotedConfig.encoding, false);
            if (payload) {
              submitAutoHookPayload(promotedConfig.spec, promotedConfig.label, payload);
            }
            return;
          }

          if (!discoveryActive || monitorActive || holder.isSpammer) {
            return;
          }

          // Dynamic 1-hop caller fallback at function entry ([rsp]/[esp] holds exact return address)
          const curDepth = typeof fnInfo.callerDepth === "number" ? fnInfo.callerDepth : 0;
          if (
            !holder.checkedDirectCaller &&
            curDepth < MAX_CALLER_DEPTH &&
            candidateTargets.size < MAX_CANDIDATE_FUNCTIONS
          ) {
            holder.checkedDirectCaller = true;
            try {
              const sp = IS_X64 ? this.context.rsp : this.context.esp;
              const retAddr = sp ? sp.readPointer() : null;
              if (isPlausiblePtr(retAddr)) {
                const curCfg = getTestConfig();
                const parentOwner = resolveCodeOwner(retAddr.sub(1), curCfg);
                if (
                  parentOwner &&
                  parentOwner.name.toLowerCase() === fnInfo.moduleName.toLowerCase() &&
                  looksLikeCallReturnAddress(retAddr, parentOwner.base)
                ) {
                  const parentFn = resolveEnclosingFunction(parentOwner, retAddr.sub(1), curCfg);
                  if (
                    parentFn &&
                    parentFn.moduleName.toLowerCase() === fnInfo.moduleName.toLowerCase()
                  ) {
                    parentFn.callerDepth = curDepth + 1;
                    scheduleCandidateProbe(parentFn, matchedPages, candidateEncodings);
                  }
                }
              }
            } catch (_e) {
              // Ignore stack return-address probe errors.
            }
          }

          const now = Date.now();
          if (holder.firstCallTs === 0 || now - holder.firstCallTs > SPAM_WINDOW_MS) {
            holder.firstCallTs = now;
            holder.windowCalls = 1;
          } else {
            holder.windowCalls += 1;
          }
          holder.totalCalls += 1;

          if (holder.windowCalls > SPAM_MAX_CALLS) {
            holder.isSpammer = true;
            holder.bestMatch = null;
            holder.latestPayload = null;
            try {
              if (holder.listener) {
                holder.listener.detach();
              }
            } catch (_e) {
              // Ignore detach errors on spammer eviction.
            }
            return;
          }

          const hit = probeEntryArguments(
            this.context,
            args,
            matchedPages,
            candidateEncodings
          );
          if (!hit) {
            return;
          }

          const score = computeCandidateScore(fnInfo, hit);
          holder.latestPayload = hit.payload;
          if (!holder.bestMatch || score >= holder.bestMatch.score) {
            holder.bestMatch = {
              hit: hit,
              score: score,
            };
          }
          scheduleEvalSettle();
        },
      });
      candidateListeners.push(holder);
    } catch (_e) {
      // Ignore unhookable short leaf stubs.
    }
  }

  function flushQueuedCandidateProbes() {
    if (HookRuntime._disposed || !discoveryActive || monitorActive) {
      return;
    }
    while (queuedCandidateProbes.length > 0) {
      const item = queuedCandidateProbes.shift();
      if (item) {
        attachCandidateListenerNow(item.fnInfo, item.matchedPages, item.candidateEncodings);
      }
    }
  }

  function scheduleCandidateProbe(fnInfo, matchedPages, candidateEncodings) {
    if (candidateTargets.size >= MAX_CANDIDATE_FUNCTIONS) {
      return;
    }
    const targetKey = fnInfo.moduleName.toLowerCase() + "+0x" + fnInfo.rvaHex;
    if (candidateTargets.has(targetKey)) {
      return;
    }
    candidateTargets.add(targetKey);

    // CRITICAL INVARIANT: Never attach Interceptor probes while MemoryAccessMonitor still holds
    // PAGE_GUARD on any page — otherwise SLOT_READERS memory reads inside onEnter could fault a
    // guarded page while holding Frida's QuickJS isolate lock!
    if (monitorActive) {
      queuedCandidateProbes.push({
        fnInfo: fnInfo,
        matchedPages: matchedPages,
        candidateEncodings: candidateEncodings,
      });
      return;
    }

    const timerId = setTimeout(function () {
      pendingProbeTimers.delete(timerId);
      attachCandidateListenerNow(fnInfo, matchedPages, candidateEncodings);
    }, 0);
    pendingProbeTimers.add(timerId);
  }

  function discoverHooks(patternSpecs, timeoutMs) {
    if (HookRuntime._disposed) {
      return { ok: false, pages: 0 };
    }

    stopActiveDiscovery();

    const compiledPatterns = compilePatternSpecs(patternSpecs);
    if (compiledPatterns.length === 0) {
      return { ok: false, pages: 0 };
    }

    const testCfg = getTestConfig();
    const pageCap = Math.min(
      MAX_MONITOR_PAGES,
      testCfg && typeof testCfg.maxMonitorPages === "number" && testCfg.maxMonitorPages > 0
        ? Math.floor(testCfg.maxMonitorPages)
        : MAX_MONITOR_PAGES
    );

    const ranges = collectScannableRwRanges(testCfg);
    const matchedPages = new Map();
    const globalEncodingsSet = new Set();
    let scannedBytes = 0;

    for (let rIdx = 0; rIdx < ranges.length; rIdx++) {
      if (matchedPages.size >= pageCap || scannedBytes >= MAX_SCAN_TOTAL_BYTES) {
        break;
      }
      const range = ranges[rIdx];
      if (scannedBytes + range.size > MAX_SCAN_TOTAL_BYTES) {
        continue;
      }
      scannedBytes += range.size;

      for (let pIdx = 0; pIdx < compiledPatterns.length; pIdx++) {
        const pat = compiledPatterns[pIdx];
        let hits;
        try {
          hits = Memory.scanSync(range.base, range.size, pat.scanPattern);
        } catch (_e) {
          continue;
        }
        if (!hits || hits.length === 0) {
          continue;
        }

        for (let hIdx = 0; hIdx < hits.length; hIdx++) {
          const hitAddr = hits[hIdx].address;
          if (!hitAddr) {
            continue;
          }
          try {
            if (hitAddr.add(pat.verifyOffset).readU8() !== pat.verifyByte) {
              continue;
            }
          } catch (_e) {
            continue;
          }
          const pageBase = hitAddr.and(PAGE_MASK);
          const pageKey = normalizePtrKey(pageBase);
          let pageRec = matchedPages.get(pageKey);
          if (!pageRec) {
            if (matchedPages.size >= pageCap || !isGuardableCommittedPage(pageBase)) {
              continue;
            }
            pageRec = {
              base: pageBase,
              size: PAGE_SIZE,
              encodings: new Set(),
              hitAddrs: new Set(),
              hitIntervals: [],
            };
            matchedPages.set(pageKey, pageRec);
          }
          pageRec.hitAddrs.add(normalizePtrKey(hitAddr));
          const intervalStart =
            hitAddr.compare(ptr(HIT_RADIUS_BEFORE)) > 0 ? hitAddr.sub(HIT_RADIUS_BEFORE) : ptr(0);
          const intervalEnd = hitAddr.add(pat.byteLen + HIT_RADIUS_AFTER);
          pageRec.hitIntervals.push({ start: intervalStart, end: intervalEnd });
          for (let eIdx = 0; eIdx < pat.encodings.length; eIdx++) {
            const enc = pat.encodings[eIdx];
            pageRec.encodings.add(enc);
            globalEncodingsSet.add(enc);
          }
        }
      }
    }

    if (matchedPages.size === 0) {
      return { ok: false, pages: 0 };
    }

    const candidateEncodings = ORDERED_ENCODINGS.filter(function (enc) {
      return globalEncodingsSet.has(enc);
    });
    const monitorRanges = Array.from(matchedPages.values()).map(function (rec) {
      return { base: rec.base, size: rec.size };
    });

    const effectiveTimeout =
      typeof timeoutMs === "number" && timeoutMs > 0 ? timeoutMs : DEFAULT_MONITOR_MS;

    function isPtrInHitIntervals(pageRec, candidatePtr) {
      for (let i = 0; i < pageRec.hitIntervals.length; i++) {
        const iv = pageRec.hitIntervals[i];
        if (candidatePtr.compare(iv.start) >= 0 && candidatePtr.compare(iv.end) <= 0) {
          return true;
        }
      }
      return false;
    }

    function isAddressWithinPageHits(pageRec, accessAddr, curCfg) {
      if (!pageRec || (curCfg && curCfg.disableRadiusFilter)) {
        return true;
      }
      if (!accessAddr || accessAddr.isNull() || !Array.isArray(pageRec.hitIntervals)) {
        return true;
      }
      if (isPtrInHitIntervals(pageRec, accessAddr)) {
        return true;
      }
      // Same-page struct/SSO/wrapper pointer indirection (e.g. reading wrapper->str_ptr before str_ptr[0])
      try {
        const derefPtr = accessAddr.readPointer();
        if (isPlausiblePtr(derefPtr) && isPtrInHitIntervals(pageRec, derefPtr)) {
          return true;
        }
      } catch (_e) {
        // Ignore unaligned or boundary read errors.
      }
      return false;
    }

    discoveryActive = true;
    monitorActive = true;
    monitorStopping = false;
    monitorRearmPending = false;
    monitorRearmCount = 0;
    lastOnAccessTs = 0;
    discoveryTimer = setTimeout(function () {
      if (!discoveryActive) {
        return;
      }
      stopActiveDiscovery();
      if (!HookRuntime._disposed) {
        send({ type: "auto_discover_timeout" });
      }
    }, effectiveTimeout);

    const monitorCallbacks = {
      onAccess(details) {
        lastOnAccessTs = Date.now();
        if (
          HookRuntime._disposed ||
          !discoveryActive ||
          !monitorActive ||
          !details ||
          !details.from
        ) {
          return;
        }
        const curTestCfg = getTestConfig();
        const accessAddr = details.address || null;
        if (accessAddr && !accessAddr.isNull()) {
          const accessPageKey = normalizePtrKey(accessAddr.and(PAGE_MASK));
          const pageRec = matchedPages.get(accessPageKey);
          if (pageRec && !isAddressWithinPageHits(pageRec, accessAddr, curTestCfg)) {
            // Unrelated 4KB page-mate access (e.g. Lua GC or adjacent variable): re-arm PAGE_GUARD without hooking!
            if (candidateTargets.size === 0) {
              scheduleRearmMemoryMonitor();
            }
            return;
          }
        }

        const chainFns = collectCallerChainFunctions(
          details.from,
          details.context || null,
          curTestCfg
        );
        if (chainFns.length === 0) {
          if (candidateTargets.size === 0) {
            scheduleRearmMemoryMonitor();
          }
          return;
        }

        for (let i = 0; i < chainFns.length; i++) {
          scheduleCandidateProbe(chainFns[i], matchedPages, candidateEncodings);
        }

        scheduleDisableMemoryMonitor(MONITOR_DISABLE_GRACE_MS);
      },
    };

    activeMonitorRanges = monitorRanges;
    activeMonitorCallbacks = monitorCallbacks;

    let activePages = monitorRanges.length;
    try {
      MemoryAccessMonitor.enable(monitorRanges, monitorCallbacks);
    } catch (_e) {
      activePages = 0;
      for (let i = 0; i < monitorRanges.length; i++) {
        try {
          MemoryAccessMonitor.disable();
        } catch (_e2) {
          // Ignore reset failure before single-page retry.
        }
        try {
          MemoryAccessMonitor.enable([monitorRanges[i]], monitorCallbacks);
          activePages = 1;
          break;
        } catch (_e3) {
          // Try next candidate page.
        }
      }
      if (activePages === 0) {
        stopActiveDiscovery();
        return { ok: false, pages: 0 };
      }
    }

    return { ok: true, pages: activePages };
  }

  function parseAutoHookSpec(rawSpec) {
    if (typeof rawSpec !== "string" || rawSpec.indexOf("\n") !== -1 || rawSpec.indexOf("\r") !== -1) {
      return null;
    }
    const parts = rawSpec.split("|");
    if (parts.length !== 3) {
      return null;
    }
    const targetPart = parts[0];
    const slotPart = parts[1];
    const encPart = parts[2].trim().toLowerCase();

    if (!targetPart.startsWith("auto:") || !VALID_ENCODINGS.has(encPart)) {
      return null;
    }

    const body = targetPart.slice(5);
    const lowerBody = body.toLowerCase();
    const sepIdx = lowerBody.lastIndexOf("+0x");
    if (sepIdx <= 0) {
      return null;
    }

    const moduleName = body.slice(0, sepIdx).trim();
    const rvaHex = body.slice(sepIdx + 3).trim().toLowerCase();
    if (!moduleName || !/^[0-9a-f]{1,16}$/.test(rvaHex)) {
      return null;
    }

    const parsedSlot = parseSlotSpec(slotPart);
    if (!parsedSlot) {
      return null;
    }

    return {
      rawSpec: rawSpec,
      moduleName: moduleName,
      rvaHex: rvaHex,
      parsedSlot: parsedSlot,
      encoding: encPart,
      specKey: normalizeSpecKey(moduleName, rvaHex, parsedSlot.canonical, encPart),
      label: "Auto OCR (" + moduleName + "+0x" + rvaHex + ")",
    };
  }

  function resolveModuleBaseForReplay(moduleName, testCfg) {
    const mod = HookRuntime.findModule(moduleName);
    if (mod && mod.base) {
      return mod.base;
    }
    if (testCfg && Array.isArray(testCfg.allowCodeRanges)) {
      const lower = moduleName.toLowerCase();
      for (let i = 0; i < testCfg.allowCodeRanges.length; i++) {
        const cr = testCfg.allowCodeRanges[i];
        if (
          cr &&
          cr.base &&
          typeof cr.moduleName === "string" &&
          cr.moduleName.toLowerCase() === lower
        ) {
          return ptr(cr.base);
        }
      }
    }
    return null;
  }

  function isSafeReplayTarget(moduleName, modBase, rvaHex, targetAddr, testCfg) {
    if (!IS_X64) {
      return true;
    }
    const realMod = HookRuntime.findModule(moduleName);
    if (!realMod || !realMod.base || !realMod.base.equals(modBase)) {
      // Synthetic allowCodeRanges test buffer without PE image
      return true;
    }
    try {
      if (modBase.readU16() !== 0x5a4d) {
        return true;
      }
      const targetRva = parseInt(rvaHex, 16);
      if (!(targetRva > 0)) {
        return false;
      }
      const meta =
        typeof HookRuntime.parsePeMetadata === "function"
          ? HookRuntime.parsePeMetadata(modBase, realMod.size)
          : null;
      if (!meta || !meta.isX64 || meta.pdataSize < 12) {
        return true;
      }
      const pdataBegin = resolveX64PdataFunctionStartRva(modBase, meta.imageSize, targetRva);
      if (pdataBegin === targetRva) {
        return true;
      }
      return matchesStandardPrologue(targetAddr);
    } catch (_e) {
      return true;
    }
  }

  function applyAutoHooks(specs) {
    if (HookRuntime._disposed || !Array.isArray(specs)) {
      return 0;
    }

    const testCfg = getTestConfig();
    let count = 0;

    for (let i = 0; i < specs.length; i++) {
      const parsed = parseAutoHookSpec(specs[i]);
      if (!parsed) {
        continue;
      }
      if (installedAutoHooks.has(parsed.specKey)) {
        count += 1;
        continue;
      }

      const modBase = resolveModuleBaseForReplay(parsed.moduleName, testCfg);
      if (!modBase || modBase.isNull()) {
        continue;
      }

      const targetAddr = modBase.add(ptr("0x" + parsed.rvaHex));
      if (!isSafeReplayTarget(parsed.moduleName, modBase, parsed.rvaHex, targetAddr, testCfg)) {
        continue;
      }
      try {
        const listener = Interceptor.attach(targetAddr, {
          onEnter(args) {
            if (HookRuntime._disposed) {
              return;
            }
            const strPtr = resolveSlotPointer(this.context, args, parsed.parsedSlot);
            if (!strPtr) {
              return;
            }
            const payload = readEncodedStringPayload(strPtr, parsed.encoding, false);
            if (payload) {
              submitAutoHookPayload(parsed.rawSpec, parsed.label, payload);
            }
          },
        });
        installedAutoHooks.set(parsed.specKey, listener);
        count += 1;
      } catch (_e) {
        // Skip invalid RVA if executable changed between updates.
      }
    }

    return count;
  }

  HookRuntime.registerCleanup(function () {
    stopActiveDiscovery();
    for (const timerId of activeFlushTimers) {
      clearTimeout(timerId);
    }
    activeFlushTimers.clear();
    streamStates.clear();
    installedAutoHooks.clear();
  });

  HookRuntime.discoverHooks = discoverHooks;
  HookRuntime.applyAutoHooks = applyAutoHooks;
})();
