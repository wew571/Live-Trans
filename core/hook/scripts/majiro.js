(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "majiro:text";
  const HOOK_NAME = "Majiro";
  const PRIMARY_LABEL = "Majiro · Lời thoại (majiro:text)";

  const PRIMARY_FLUSH_MS = 10;
  const IDLE_FLUSH_MS = 350;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const MAX_CHUNK_BYTES = 2048;
  const NEWLINE_HEX = "0a";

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

  const meta =
    typeof RT.parsePeMetadata === "function"
      ? RT.parsePeMetadata(mainBase, mainExe.size)
      : null;

  if (!meta || meta.isX64 || Process.arch !== "ia32") {
    return;
  }

  const baseU32 = mainBase.toUInt32() >>> 0;
  const endU32 = (baseU32 + meta.imageSize) >>> 0;

  let active = true;
  const attachedAddrs = new Set();
  let pageChunks = [];
  let idleTimer = null;
  let lastPendingPtr = null;
  let lastPendingHex = "";
  let lastCommittedHex = "";
  let lastCommittedTs = 0;

  RT.registerCleanup(function () {
    active = false;
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
    pageChunks = [];
    lastPendingPtr = null;
    lastPendingHex = "";
    attachedAddrs.clear();
  });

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

  // ---------------------------------------------------------------------------
  // Clean-Room Majiro MJO VM Discovery (Zero AOB, covers V1.000 / V2.000 / V3.000)
  //   1. Unique string anchor `"t0x%08x"` -> `.text` xref -> `op_842` (`ctrl`)
  //   2. Direct caller of `op_842` -> immediately preceding `push 2; call op_841` (`proc`)
  //   3. First writable `.data` pointer load in `op_841` -> `g_PendingTextPtr`
  //   4. First writable `.data` pointer load in `op_842` -> `g_VmCtx`
  // ---------------------------------------------------------------------------

  function collectSections() {
    const codeSecs = [];
    const dataSecs = [];
    const writableDataSecs = [];
    if (!meta || !meta.sections) {
      return { codeSecs: codeSecs, dataSecs: dataSecs, writableDataSecs: writableDataSecs };
    }
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const lower = sec.name.toLowerCase();
      const isCode = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      const isWritable = (sec.characteristics & 0x80000000) !== 0;
      if (isCode) {
        codeSecs.push(sec);
      } else if (lower !== ".rsrc" && lower !== ".reloc") {
        dataSecs.push(sec);
      }
      if (!isCode && isWritable && lower !== ".rsrc" && lower !== ".reloc") {
        writableDataSecs.push(sec);
      }
    }
    return { codeSecs: codeSecs, dataSecs: dataSecs, writableDataSecs: writableDataSecs };
  }

  function isWritableDataVa(va, writableDataSecs) {
    if (va < baseU32 + 0x1000 || va >= endU32) {
      return false;
    }
    const rva = (va - baseU32) >>> 0;
    for (let i = 0; i < writableDataSecs.length; i++) {
      const sec = writableDataSecs[i];
      if (rva >= sec.rva && rva < sec.rva + sec.span) {
        return true;
      }
    }
    return false;
  }

  function findAsciiAnchorVas(dataSecs, anchor) {
    const hits = [];
    const needle = new Uint8Array(anchor.length + 1);
    for (let i = 0; i < anchor.length; i++) {
      needle[i] = anchor.charCodeAt(i) & 0xff;
    }
    needle[anchor.length] = 0;
    const nLen = needle.length;
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = Math.max(32, nLen + 4);

    for (let sIdx = 0; sIdx < dataSecs.length; sIdx++) {
      const sec = dataSecs[sIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mainBase.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const v = new Uint8Array(ab);
          const limit = v.length - nLen;
          for (let i = 0; i <= limit; i++) {
            if (v[i] !== needle[0]) {
              continue;
            }
            if (offset + i > 0 && i > 0 && v[i - 1] !== 0) {
              continue;
            }
            let matched = true;
            for (let k = 1; k < nLen; k++) {
              if (v[i + k] !== needle[k]) {
                matched = false;
                break;
              }
            }
            if (matched) {
              const va = (baseU32 + sec.rva + offset + i) >>> 0;
              if (hits.indexOf(va) === -1) {
                hits.push(va);
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - OVERLAP;
      }
    }
    return hits;
  }

  function findImm32RefsInCode(codeSecs, targetVa) {
    const hits = [];
    const b0 = targetVa & 0xff;
    const b1 = (targetVa >>> 8) & 0xff;
    const b2 = (targetVa >>> 16) & 0xff;
    const b3 = (targetVa >>> 24) & 0xff;
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 8;

    for (let cIdx = 0; cIdx < codeSecs.length; cIdx++) {
      const sec = codeSecs[cIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mainBase.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const v = new Uint8Array(ab);
          const limit = v.length - 4;
          for (let i = 0; i <= limit; i++) {
            if (v[i] === b0 && v[i + 1] === b1 && v[i + 2] === b2 && v[i + 3] === b3) {
              const va = (baseU32 + sec.rva + offset + i) >>> 0;
              if (hits.indexOf(va) === -1) {
                hits.push(va);
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - OVERLAP;
      }
    }
    return hits;
  }

  function findDirectCallersInCode(codeSecs, targetVa) {
    const callers = [];
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 8;

    for (let cIdx = 0; cIdx < codeSecs.length; cIdx++) {
      const sec = codeSecs[cIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mainBase.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const v = new Uint8Array(ab);
          const dv = new DataView(ab);
          const limit = v.length - 5;
          for (let i = 0; i <= limit; i++) {
            if (v[i] !== 0xe8) {
              continue;
            }
            const callVa = (baseU32 + sec.rva + offset + i) >>> 0;
            const rel = dv.getInt32(i + 1, true);
            if (((callVa + 5 + rel) >>> 0) === targetVa) {
              if (callers.indexOf(callVa) === -1) {
                callers.push(callVa);
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - OVERLAP;
      }
    }
    return callers;
  }

  function findEnclosingFunctionWithCallers(codeSecs, xrefVa) {
    const maxBack = 0x800;
    const startVa = Math.max(baseU32 + 0x1000, xrefVa - maxBack) >>> 0;
    const span = (xrefVa - startVa) >>> 0;
    if (span < 4) {
      return null;
    }
    let ab = null;
    try {
      ab = ptr(startVa).readByteArray(span);
    } catch (_e) {
      return null;
    }
    if (!ab) {
      return null;
    }
    const v = new Uint8Array(ab);
    for (let back = 1; back <= span - 2; back++) {
      const idx = span - back;
      const isPaddingBoundary =
        (v[idx - 1] === 0xcc && v[idx] !== 0xcc) ||
        (idx >= 2 && v[idx - 2] === 0x90 && v[idx - 1] === 0x90 && v[idx] !== 0x90);
      if (!isPaddingBoundary) {
        continue;
      }
      const candVa = (startVa + idx) >>> 0;
      const callers = findDirectCallersInCode(codeSecs, candVa);
      if (callers.length > 0) {
        return { fnVa: candVa, callers: callers };
      }
    }
    return null;
  }

  function findFirstWritableDataLoadVa(fnVa, scanBytes, writableDataSecs) {
    let ab = null;
    try {
      ab = ptr(fnVa).readByteArray(scanBytes);
    } catch (_e) {
      return 0;
    }
    if (!ab) {
      return 0;
    }
    const v = new Uint8Array(ab);
    const dv = new DataView(ab);
    for (let i = 0; i <= v.length - 5; i++) {
      // `mov eax, [imm32]` -> `a1 <va>`
      if (v[i] === 0xa1) {
        const va = dv.getUint32(i + 1, true) >>> 0;
        if (isWritableDataVa(va, writableDataSecs)) {
          return va;
        }
      }
      // `mov reg32, [imm32]` -> `8b (05|0d|15|1d|25|2d|35|3d) <va>`
      if (v[i] === 0x8b && (v[i + 1] & 0xc7) === 0x05 && i + 6 <= v.length) {
        const va = dv.getUint32(i + 2, true) >>> 0;
        if (isWritableDataVa(va, writableDataSecs)) {
          return va;
        }
      }
    }
    return 0;
  }

  function discoverMajiroTargets(secs) {
    const anchorVas = findAsciiAnchorVas(secs.dataSecs, "t0x%08x");
    for (let a = 0; a < anchorVas.length; a++) {
      const xrefs = findImm32RefsInCode(secs.codeSecs, anchorVas[a]);
      for (let x = 0; x < xrefs.length; x++) {
        const op842 = findEnclosingFunctionWithCallers(secs.codeSecs, xrefs[x]);
        if (!op842) {
          continue;
        }
        // In Majiro's MJO VM opcode switch, `push 2; call op_841; add esp, 4` immediately precedes `call op_842`.
        let op841Va = 0;
        for (let c = 0; c < op842.callers.length; c++) {
          const callSite = op842.callers[c];
          const preStart = Math.max(baseU32 + 0x1000, callSite - 28) >>> 0;
          const preLen = (callSite - preStart) >>> 0;
          let preAb = null;
          try {
            preAb = ptr(preStart).readByteArray(preLen);
          } catch (_e) {
            preAb = null;
          }
          if (!preAb) {
            continue;
          }
          const pre = new Uint8Array(preAb);
          const preDv = new DataView(preAb);
          for (let k = pre.length - 7; k >= 0; k--) {
            if (pre[k] === 0x6a && pre[k + 1] === 0x02 && pre[k + 2] === 0xe8) {
              const cva = (preStart + k + 2) >>> 0;
              const rel = preDv.getInt32(k + 3, true);
              const dst = (cva + 5 + rel) >>> 0;
              if (dst > baseU32 + 0x1000 && dst < endU32) {
                op841Va = dst;
                break;
              }
            }
          }
          if (op841Va) {
            break;
          }
        }
        if (!op841Va) {
          continue;
        }
        const gPendingVa = findFirstWritableDataLoadVa(op841Va, 32, secs.writableDataSecs);
        const gVmCtxVa = findFirstWritableDataLoadVa(op842.fnVa, 56, secs.writableDataSecs);
        if (gPendingVa) {
          return {
            op841Va: op841Va,
            op842Va: op842.fnVa,
            gPendingVa: gPendingVa,
            gVmCtxVa: gVmCtxVa,
          };
        }
      }
    }
    return null;
  }

  // ---------------------------------------------------------------------------
  // CP932 Chunk Reading, Multi-line Assembly, Ruby Filtering (`ctrl 'r'`) & Dedup
  // ---------------------------------------------------------------------------

  function readCStringHex(p) {
    if (!p || p.isNull() || p.compare(ptr(0x10000)) < 0) {
      return "";
    }
    try {
      let len = 0;
      while (len < MAX_CHUNK_BYTES && p.add(len).readU8() !== 0) {
        len += 1;
      }
      if (len === 0) {
        return "";
      }
      const ab = p.readByteArray(len);
      if (!ab) {
        return "";
      }
      return RT.bytesToHex(new Uint8Array(ab));
    } catch (_e) {
      return "";
    }
  }

  function isMeaningfulCp932Hex(hex) {
    if (!hex || hex.length < 2 || (hex.length & 1) !== 0) {
      return false;
    }
    for (let i = 0; i < hex.length; i += 2) {
      const b = parseInt(hex.slice(i, i + 2), 16);
      if (b <= 0x20) {
        continue;
      }
      if (b === 0x81 && i + 3 < hex.length && parseInt(hex.slice(i + 2, i + 4), 16) === 0x40) {
        i += 2;
        continue;
      }
      return true;
    }
    return false;
  }

  function cancelIdleTimer() {
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  }

  function scheduleIdleFlush() {
    cancelIdleTimer();
    if (!active || RT._disposed || pageChunks.length === 0) {
      return;
    }
    idleTimer = setTimeout(function () {
      idleTimer = null;
      flushPage();
    }, IDLE_FLUSH_MS);
  }

  function flushPage() {
    cancelIdleTimer();
    if (!active || RT._disposed || pageChunks.length === 0) {
      pageChunks = [];
      return;
    }
    let start = 0;
    let end = pageChunks.length;
    while (start < end && pageChunks[start] === NEWLINE_HEX) {
      start += 1;
    }
    while (end > start && pageChunks[end - 1] === NEWLINE_HEX) {
      end -= 1;
    }
    if (start >= end) {
      pageChunks = [];
      return;
    }
    const joinedHex = pageChunks.slice(start, end).join("");
    pageChunks = [];

    if (!isMeaningfulCp932Hex(joinedHex)) {
      return;
    }
    const now = Date.now();
    if (joinedHex === lastCommittedHex && now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS) {
      lastCommittedTs = now;
      return;
    }
    lastCommittedHex = joinedHex;
    lastCommittedTs = now;

    RT.emit({
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      rawHex: joinedHex,
      encoding: "cp932",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    });
  }

  // ---------------------------------------------------------------------------
  // Bootstrap Discovery & Hook Installation (100% onEnter-only, zero stack edits)
  // ---------------------------------------------------------------------------

  const secs = collectSections();
  if (secs.codeSecs.length === 0 || secs.dataSecs.length === 0) {
    return;
  }

  const target = discoverMajiroTargets(secs);
  if (!target || !target.op841Va || !target.gPendingVa) {
    return;
  }

  const gPendingAddr = ptr(target.gPendingVa);
  const gVmCtxAddr = target.gVmCtxVa ? ptr(target.gVmCtxVa) : null;

  const hookedProc = attachUnique(ptr(target.op841Va), {
    onEnter(_args) {
      if (!active || RT._disposed) {
        return;
      }
      try {
        const curPtr = gPendingAddr.readPointer();
        if (!curPtr || curPtr.isNull() || curPtr.compare(ptr(0x10000)) < 0) {
          return;
        }
        const curHex = readCStringHex(curPtr);
        if (!curHex) {
          return;
        }
        if (lastPendingPtr !== null && curPtr.equals(lastPendingPtr) && curHex === lastPendingHex) {
          // Same chunk still animating across frames: keep idle fallback deferred until typing ends.
          if (pageChunks.length > 0) {
            scheduleIdleFlush();
          }
          return;
        }
        lastPendingPtr = curPtr;
        lastPendingHex = curHex;
        pageChunks.push(curHex);
        scheduleIdleFlush();
      } catch (_e) {
        // Never disrupt game thread.
      }
    },
  });

  if (hookedProc && target.op842Va && gVmCtxAddr) {
    attachUnique(ptr(target.op842Va), {
      onEnter(_args) {
        if (!active || RT._disposed) {
          return;
        }
        // Reset per-chunk frame dedup whenever a VM ctrl opcode runs.
        lastPendingPtr = null;
        lastPendingHex = "";
        try {
          const ctx = gVmCtxAddr.readPointer();
          if (!ctx || ctx.isNull() || ctx.compare(ptr(0x10000)) < 0) {
            return;
          }
          const ip = ctx.readPointer();
          if (!ip || ip.isNull() || ip.compare(ptr(0x10000)) < 0) {
            return;
          }
          const strLen = ip.readU16();
          if (strLen !== 2 || ip.add(3).readU8() !== 0) {
            return;
          }
          const ctrlByte = ip.add(2).readU8();
          if (ctrlByte === 0x72) {
            // 'r': return from ruby/bouten overlay -> drop the ruby reading chunk just pushed.
            if (pageChunks.length > 0 && pageChunks[pageChunks.length - 1] !== NEWLINE_HEX) {
              pageChunks.pop();
            }
          } else if (ctrlByte === 0x6e) {
            // 'n': newline within same dialogue box.
            if (pageChunks.length > 0 && pageChunks[pageChunks.length - 1] !== NEWLINE_HEX) {
              pageChunks.push(NEWLINE_HEX);
              scheduleIdleFlush();
            }
          } else if (ctrlByte === 0x70 || ctrlByte === 0x6b || ctrlByte === 0x77) {
            // 'p' (pause/click wait), 'k' (key wait), 'w' (wipe window): commit assembled dialogue box.
            if (pageChunks.length > 0) {
              flushPage();
            }
          }
        } catch (_e) {
          // Never disrupt game thread.
        }
      },
    });
  }

  // Suppress mojibake GDI fallback (`TextOutA` -> `ExtTextOutW` and Win32 menu `DrawTextExW`) when Majiro VM hook is active.
  if (hookedProc && typeof RT.claimAddress === "function") {
    const gdiSpecs = [
      { dlls: ["gdi32full.dll", "gdi32.dll"], fn: "TextOutA" },
      { dlls: ["gdi32full.dll", "gdi32.dll"], fn: "TextOutW" },
      { dlls: ["gdi32full.dll", "gdi32.dll"], fn: "ExtTextOutA" },
      { dlls: ["gdi32full.dll", "gdi32.dll"], fn: "ExtTextOutW" },
      { dlls: ["gdi32full.dll", "gdi32.dll"], fn: "GetGlyphOutlineA" },
      { dlls: ["user32.dll"], fn: "DrawTextA" },
      { dlls: ["user32.dll"], fn: "DrawTextW" },
      { dlls: ["user32.dll"], fn: "DrawTextExA" },
      { dlls: ["user32.dll"], fn: "DrawTextExW" },
    ];
    for (let i = 0; i < gdiSpecs.length; i++) {
      const spec = gdiSpecs[i];
      for (let d = 0; d < spec.dlls.length; d++) {
        const apiAddr = RT.findExport(spec.dlls[d], spec.fn);
        if (apiAddr && !apiAddr.isNull()) {
          RT.claimAddress(apiAddr);
        }
      }
    }
  }
})();
