(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT) {
    return;
  }

  const PRIMARY_STREAM = "exhibit:text";
  const CHOICE_STREAM = "exhibit:choice";
  const HOOK_NAME = "ExHIBIT";
  const PRIMARY_LABEL = "ExHIBIT · Lời thoại (exhibit:text)";
  const CHOICE_LABEL = "ExHIBIT · Lựa chọn (exhibit:choice)";

  const PRIMARY_FLUSH_MS = 10;
  const CHOICE_FLUSH_MS = 40;
  const REDRAW_DEDUP_WINDOW_MS = 650;
  const MAX_SCAN_BYTES = 4096;

  // On x86 MSVC __thiscall, `this` is in ECX so stack args[0..] are explicit params.
  // On x64 MSVC __thiscall, `this` is in RCX (args[0]) so explicit params shift by +1.
  const ARG_SHIFT = Process.arch === "x64" ? 1 : 0;

  let active = true;
  let residentAttached = false;
  let printExHasFired = false;
  let setHistoryHasFired = false;

  let lastCommittedKey = "";
  let lastCommittedTs = 0;

  const attachedAddrs = new Set();
  const threadState = new Map();
  const recentChoices = new Map();

  RT.registerCleanup(function () {
    active = false;
    attachedAddrs.clear();
    threadState.clear();
    recentChoices.clear();
  });

  function getThreadState(tid) {
    let st = threadState.get(tid);
    if (!st) {
      st = {
        printExDepth: 0,
        setHistoryDepth: 0,
        printDepth: 0,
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

  function emitDialogue(namePtr, textPtr, priority) {
    if (!active || RT._disposed) {
      return false;
    }
    const textBytes = readCStringBytes(textPtr, MAX_SCAN_BYTES);
    if (!textBytes || !hasNonWhitespaceCp932(textBytes)) {
      return false;
    }
    const textHex = RT.bytesToHex(textBytes);
    if (!textHex) {
      return false;
    }

    let speakerHex = "";
    const nameBytes = readCStringBytes(namePtr, 256);
    if (nameBytes && hasNonWhitespaceCp932(nameBytes)) {
      speakerHex = RT.bytesToHex(nameBytes);
    }

    const now = Date.now();
    const dedupKey = speakerHex + "|" + textHex;
    if (dedupKey === lastCommittedKey && now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS) {
      lastCommittedTs = now;
      return true;
    }
    lastCommittedKey = dedupKey;
    lastCommittedTs = now;

    const opts = {
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      rawHex: textHex,
      encoding: "cp932",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: priority || 100,
    };
    if (speakerHex.length > 0) {
      opts.speakerHex = speakerHex;
    }
    RT.emit(opts);
    return true;
  }

  function emitChoice(textPtr) {
    if (!active || RT._disposed) {
      return;
    }
    const bytes = readCStringBytes(textPtr, MAX_SCAN_BYTES);
    if (!bytes || !hasNonWhitespaceCp932(bytes)) {
      return;
    }
    const hexPayload = RT.bytesToHex(bytes);
    if (!hexPayload) {
      return;
    }
    const now = Date.now();
    const prevTs = recentChoices.get(hexPayload);
    if (prevTs !== undefined && now - prevTs < REDRAW_DEDUP_WINDOW_MS) {
      recentChoices.set(hexPayload, now);
      return;
    }
    if (recentChoices.size > 128) {
      recentChoices.clear();
    }
    recentChoices.set(hexPayload, now);

    RT.emit({
      stream: CHOICE_STREAM,
      hook: HOOK_NAME,
      label: CHOICE_LABEL,
      rawHex: hexPayload,
      encoding: "cp932",
      flushMs: CHOICE_FLUSH_MS,
      autoSelect: false,
      priority: 85,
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

  function hookPrintEx(addr) {
    return attachUnique(addr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
        }
        const st = getThreadState(this.threadId);
        st.printExDepth += 1;
        if (st.printExDepth > 1) {
          return;
        }
        try {
          // RetouchPrintManager::printEx(int msgId, int type, const char *pName, const char *pText, ...)
          if (emitDialogue(args[2 + ARG_SHIFT], args[3 + ARG_SHIFT], 100)) {
            printExHasFired = true;
          }
        } catch (_e) {
          // Never disrupt game thread.
        }
      },
      onLeave(_retval) {
        const st = threadState.get(this.threadId);
        if (st) {
          st.printExDepth = Math.max(0, st.printExDepth - 1);
        }
        if (typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
      },
    });
  }

  function hookSetHistory(addr) {
    return attachUnique(addr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
        }
        const st = getThreadState(this.threadId);
        st.setHistoryDepth += 1;
        if (printExHasFired || st.printExDepth > 0 || st.setHistoryDepth > 1) {
          return;
        }
        try {
          // RetouchPrintManager::setHistory(int msgId, int type, const char *pName, const char *pText, DWORD)
          if (emitDialogue(args[2 + ARG_SHIFT], args[3 + ARG_SHIFT], 98)) {
            setHistoryHasFired = true;
          }
        } catch (_e) {
          // Ignore malformed history pointers.
        }
      },
      onLeave(_retval) {
        const st = threadState.get(this.threadId);
        if (st) {
          st.setHistoryDepth = Math.max(0, st.setHistoryDepth - 1);
        }
        if (typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
      },
    });
  }

  function hookPrintFallback(addr, hasNameArg) {
    return attachUnique(addr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
        }
        const st = getThreadState(this.threadId);
        st.printDepth += 1;
        if (
          printExHasFired ||
          setHistoryHasFired ||
          st.printExDepth > 0 ||
          st.setHistoryDepth > 0 ||
          st.printDepth > 1
        ) {
          return;
        }
        try {
          if (hasNameArg) {
            emitDialogue(args[2 + ARG_SHIFT], args[3 + ARG_SHIFT], 96);
          } else {
            emitDialogue(null, args[1 + ARG_SHIFT], 96);
          }
        } catch (_e) {
          // Ignore malformed print pointers.
        }
      },
      onLeave(_retval) {
        const st = threadState.get(this.threadId);
        if (st) {
          st.printDepth = Math.max(0, st.printDepth - 1);
        }
        if (typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
      },
    });
  }

  function hookPrepareQuestion(addr) {
    return attachUnique(addr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        try {
          // RetouchSystem::prepareQuestion(int idx, const char *text)
          emitChoice(args[1 + ARG_SHIFT]);
        } catch (_e) {
          // Ignore malformed choice pointers.
        }
      },
    });
  }

  const PRINT_EX_RE = /^\?printEx@RetouchPrintManager@@(?:QAEX|QEAAX)HHPBD0/;
  const PRINT_EX_LOCALE_RE = /^\?printEx_(?:jp|en|cns)@RetouchPrintManager@@(?:QAEX|QEAAX)HHPBD0/;
  const SET_HISTORY_RE = /^\?setHistory@RetouchPrintManager@@(?:QAEX|QEAAX)HHPBD0/;
  const PRINT_4ARG_RE = /^\?print@RetouchPrintManager@@(?:QAEX|QEAAX)HHPBD0/;
  const PRINT_2ARG_RE = /^\?print@RetouchPrintManager@@(?:QAEX|QEAAX)HPBD/;
  const PREPARE_QUESTION_RE = /^\?prepareQuestion@RetouchSystem@@(?:QAEX|QEAAX)HPBD/;

  function tryAttachResident() {
    if (!active || RT._disposed || residentAttached) {
      return residentAttached;
    }
    const resMod = RT.findModule("resident.dll");
    if (!resMod || !resMod.base) {
      return false;
    }

    let exportsList;
    try {
      exportsList = resMod.enumerateExports();
    } catch (_e) {
      return false;
    }
    if (!exportsList || exportsList.length === 0) {
      return false;
    }

    const printExAddrs = [];
    const printExLocaleAddrs = [];
    const setHistoryAddrs = [];
    const print4Addrs = [];
    const print2Addrs = [];
    const choiceAddrs = [];

    for (let i = 0; i < exportsList.length; i++) {
      const exp = exportsList[i];
      if (!exp || exp.type !== "function" || !exp.address || exp.address.isNull()) {
        continue;
      }
      const nm = exp.name || "";
      if (PRINT_EX_RE.test(nm)) {
        printExAddrs.push(exp.address);
      } else if (PRINT_EX_LOCALE_RE.test(nm)) {
        printExLocaleAddrs.push(exp.address);
      } else if (SET_HISTORY_RE.test(nm)) {
        setHistoryAddrs.push(exp.address);
      } else if (PRINT_4ARG_RE.test(nm)) {
        print4Addrs.push(exp.address);
      } else if (PRINT_2ARG_RE.test(nm)) {
        print2Addrs.push(exp.address);
      } else if (PREPARE_QUESTION_RE.test(nm)) {
        choiceAddrs.push(exp.address);
      }
    }

    let hookedAny = false;
    const primaryPrintEx = printExAddrs.length > 0 ? printExAddrs : printExLocaleAddrs;
    for (let i = 0; i < primaryPrintEx.length; i++) {
      if (hookPrintEx(primaryPrintEx[i])) {
        hookedAny = true;
      }
    }
    for (let i = 0; i < setHistoryAddrs.length; i++) {
      if (hookSetHistory(setHistoryAddrs[i])) {
        hookedAny = true;
      }
    }
    if (primaryPrintEx.length === 0) {
      for (let i = 0; i < print4Addrs.length; i++) {
        if (hookPrintFallback(print4Addrs[i], true)) {
          hookedAny = true;
        }
      }
      for (let i = 0; i < print2Addrs.length; i++) {
        if (hookPrintFallback(print2Addrs[i], false)) {
          hookedAny = true;
        }
      }
    }
    for (let i = 0; i < choiceAddrs.length; i++) {
      if (hookPrepareQuestion(choiceAddrs[i])) {
        hookedAny = true;
      }
    }

    if (hookedAny) {
      residentAttached = true;
    }
    return residentAttached;
  }

  if (!tryAttachResident() && Process.platform === "windows") {
    const loaderApis = ["LoadLibraryA", "LoadLibraryW", "LoadLibraryExA", "LoadLibraryExW"];
    for (let i = 0; i < loaderApis.length; i++) {
      const api = loaderApis[i];
      const target = RT.findExport("kernelbase.dll", api) || RT.findExport("kernel32.dll", api);
      if (!target || target.isNull()) {
        continue;
      }
      attachUnique(target, {
        onLeave(retval) {
          if (!active || RT._disposed || residentAttached) {
            return;
          }
          if (retval && !retval.isNull()) {
            tryAttachResident();
          }
        },
      });
    }
  }
})();
