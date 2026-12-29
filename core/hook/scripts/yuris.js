(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "yuris:text";
  const HOOK_NAME = "YU-RIS";
  const PRIMARY_LABEL = "YU-RIS · Lời thoại (yuris:text)";

  const PRIMARY_FLUSH_MS = 10;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const MAX_WORD_SLICE_BYTES = 8192;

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

  let active = true;
  const attachedAddrs = new Set();
  let lastCommittedHex = "";
  let lastCommittedTs = 0;

  RT.registerCleanup(function () {
    active = false;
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

  function isDuplicateCommit(hexKey, now) {
    if (hexKey === lastCommittedHex && now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS) {
      lastCommittedTs = now;
      return true;
    }
    lastCommittedHex = hexKey;
    lastCommittedTs = now;
    return false;
  }

  // ---------------------------------------------------------------------------
  // PE Import Table & Clean-Room YU-RIS WORD Handler Discovery (Zero AOB)
  // ---------------------------------------------------------------------------

  function collectCodeSections() {
    const codeSecs = [];
    if (!meta || !meta.sections) {
      return codeSecs;
    }
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const lower = sec.name.toLowerCase();
      if ((sec.characteristics & 0x20000020) !== 0 || lower === ".text") {
        codeSecs.push(sec);
      }
    }
    return codeSecs;
  }

  function readAsciiSafe(addr, maxLen) {
    if (!addr || addr.isNull()) {
      return "";
    }
    const limit = maxLen || 128;
    let out = "";
    try {
      for (let i = 0; i < limit; i++) {
        const b = addr.add(i).readU8();
        if (b === 0) {
          break;
        }
        if (b < 0x20 || b > 0x7e) {
          return "";
        }
        out += String.fromCharCode(b);
      }
    } catch (_e) {
      return "";
    }
    return out;
  }

  // Parse PE32 Import Directory in-memory to find the live IAT slot VA for dll!func.
  function findPe32ImportIatVa(dllNameLower, funcName) {
    try {
      const peOff = mainBase.add(0x3c).readU32() >>> 0;
      const opt = mainBase.add(peOff + 24);
      if (opt.readU16() !== 0x010b) {
        return 0;
      }
      const numDirs = opt.add(92).readU32() >>> 0;
      if (numDirs < 2) {
        return 0;
      }
      const impRva = opt.add(104).readU32() >>> 0;
      const impSize = opt.add(108).readU32() >>> 0;
      if (!impRva || !impSize || impRva >= meta.imageSize) {
        return 0;
      }

      const baseU32 = mainBase.toUInt32() >>> 0;
      const maxDescs = Math.min(256, Math.floor(impSize / 20) + 1);
      for (let d = 0; d < maxDescs; d++) {
        const desc = mainBase.add(impRva + d * 20);
        const oft = desc.readU32() >>> 0;
        const nameRva = desc.add(12).readU32() >>> 0;
        const ft = desc.add(16).readU32() >>> 0;
        if (!nameRva && !ft) {
          break;
        }
        if (!nameRva || !ft || nameRva >= meta.imageSize || ft >= meta.imageSize) {
          continue;
        }
        const dll = readAsciiSafe(mainBase.add(nameRva), 128).toLowerCase();
        if (dll !== dllNameLower) {
          continue;
        }
        const lookupRva = oft || ft;
        if (lookupRva >= meta.imageSize) {
          continue;
        }
        for (let idx = 0; idx < 4096; idx++) {
          const entry = mainBase.add(lookupRva + idx * 4).readU32() >>> 0;
          if (entry === 0) {
            break;
          }
          if ((entry & 0x80000000) !== 0 || entry + 2 >= meta.imageSize) {
            continue;
          }
          const sym = readAsciiSafe(mainBase.add(entry + 2), 128);
          if (sym === funcName) {
            return (baseU32 + ft + idx * 4) >>> 0;
          }
        }
      }
    } catch (_e) {
      return 0;
    }
    return 0;
  }

  function findCallIatXrefs(codeSecs, iatVa) {
    const hits = [];
    if (!iatVa) {
      return hits;
    }
    const b0 = iatVa & 0xff;
    const b1 = (iatVa >>> 8) & 0xff;
    const b2 = (iatVa >>> 16) & 0xff;
    const b3 = (iatVa >>> 24) & 0xff;
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 16;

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
          const limit = v.length - 6;
          for (let i = 0; i <= limit; i++) {
            if (
              v[i] === 0xff &&
              v[i + 1] === 0x15 &&
              v[i + 2] === b0 &&
              v[i + 3] === b1 &&
              v[i + 4] === b2 &&
              v[i + 5] === b3
            ) {
              const rva = sec.rva + offset + i;
              if (hits.indexOf(rva) === -1) {
                hits.push(rva);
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

  // Extract YU-RIS's static Shift-JIS lead-byte table VA referenced right around `call [TextOutA]`.
  function discoverSjisTableVa(codeSecs) {
    const iatVa = findPe32ImportIatVa("gdi32.dll", "TextOutA");
    if (!iatVa) {
      return 0;
    }
    const xrefs = findCallIatXrefs(codeSecs, iatVa);
    const baseU32 = mainBase.toUInt32() >>> 0;
    const endU32 = (baseU32 + meta.imageSize) >>> 0;

    for (let x = 0; x < xrefs.length; x++) {
      const rva = xrefs[x];
      const startRva = Math.max(0x1000, rva - 40);
      let ab = null;
      try {
        ab = mainBase.add(startRva).readByteArray(80);
      } catch (_e) {
        ab = null;
      }
      if (!ab) {
        continue;
      }
      const v = new Uint8Array(ab);
      const dv = new DataView(ab);
      for (let i = 0; i <= v.length - 7; i++) {
        // `movzx reg32, byte ptr [reg + g_SjisTableVa]` -> `0f b6 (88|89|8a|8b|8e|8f) <va>`
        if (
          v[i] === 0x0f &&
          v[i + 1] === 0xb6 &&
          (v[i + 2] === 0x88 ||
            v[i + 2] === 0x89 ||
            v[i + 2] === 0x8a ||
            v[i + 2] === 0x8b ||
            v[i + 2] === 0x8e ||
            v[i + 2] === 0x8f)
        ) {
          const candVa = dv.getUint32(i + 3, true) >>> 0;
          if (candVa > baseU32 && candVa < endU32) {
            return candVa;
          }
        }
      }
    }
    return 0;
  }

  function containsU32Le(bytes, startIdx, valU32) {
    const b0 = valU32 & 0xff;
    const b1 = (valU32 >>> 8) & 0xff;
    const b2 = (valU32 >>> 16) & 0xff;
    const b3 = (valU32 >>> 24) & 0xff;
    const limit = bytes.length - 4;
    for (let i = startIdx; i <= limit; i++) {
      if (
        bytes[i] === b0 &&
        bytes[i + 1] === b1 &&
        bytes[i + 2] === b2 &&
        bytes[i + 3] === b3
      ) {
        return true;
      }
    }
    return false;
  }

  // Locate YU-RIS's VM `WORD` opcode handler and dynamically decode its buffer struct layout:
  //   - Bounds check `cmp reg, 0x1ffe` (8190-byte WORD buffer cap)
  //   - Followed by `call [memcpy]; add esp, 0x0c` (ff 15 <va> 83 c4 0c)
  //   - Followed by `mov eax/reg, [g_WordBufPtrVa]`, `lenOff`, `bufOff`, and `g_SjisTableVa` char-width loop
  //   - Preceded by `mov eax, <opcode>; call EvalCmdArgs` and function prologue.
  function discoverWordHandler(codeSecs, sjisTableVa) {
    const baseU32 = mainBase.toUInt32() >>> 0;
    const endU32 = (baseU32 + meta.imageSize) >>> 0;
    const CHUNK_SIZE = 256 * 1024;
    const OVERLAP = 256;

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
          const limit = v.length - 6;
          for (let i = 0; i <= limit; i++) {
            // `cmp reg, 0x1ffe` -> `81 f8..ff fe 1f 00 00`
            if (
              v[i] !== 0x81 ||
              v[i + 1] < 0xf8 ||
              v[i + 2] !== 0xfe ||
              v[i + 3] !== 0x1f ||
              v[i + 4] !== 0x00 ||
              v[i + 5] !== 0x00
            ) {
              continue;
            }
            const cmpRva = sec.rva + offset + i;
            let fwdAb = null;
            try {
              fwdAb = mainBase.add(cmpRva).readByteArray(200);
            } catch (_e) {
              fwdAb = null;
            }
            if (!fwdAb) {
              continue;
            }
            const fwd = new Uint8Array(fwdAb);
            const fwdDv = new DataView(fwdAb);

            // Find `call [memcpy]; add esp, 0x0c` (ff 15 <va> 83 c4 0c)
            let mcPos = -1;
            for (let k = 6; k <= fwd.length - 9; k++) {
              if (
                fwd[k] === 0xff &&
                fwd[k + 1] === 0x15 &&
                fwd[k + 6] === 0x83 &&
                fwd[k + 7] === 0xc4 &&
                fwd[k + 8] === 0x0c
              ) {
                mcPos = k;
                break;
              }
            }
            if (mcPos === -1) {
              continue;
            }

            // Require Shift-JIS table verification right after the copy loop (eliminates unrelated 0x1ffe handlers)
            if (sjisTableVa && !containsU32Le(fwd, mcPos + 9, sjisTableVa)) {
              continue;
            }

            // Decode `g_WordBufPtrVa`, `lenOff`, and `bufOff` right after `add esp, 0x0c`
            const afterOff = mcPos + 9;
            if (afterOff + 24 > fwd.length) {
              continue;
            }
            let structPtrVa = 0;
            let p = afterOff;
            if (fwd[p] === 0xa1) {
              structPtrVa = fwdDv.getUint32(p + 1, true) >>> 0;
              p += 5;
            } else if (fwd[p] === 0x8b && (fwd[p + 1] & 0xc7) === 0x05) {
              structPtrVa = fwdDv.getUint32(p + 2, true) >>> 0;
              p += 6;
            }
            if (structPtrVa <= baseU32 || structPtrVa >= endU32) {
              continue;
            }

            let lenOff = -1;
            let bufOff = -1;
            const scanEnd = Math.min(fwd.length - 3, afterOff + 36);
            for (let k = p; k <= scanEnd; k++) {
              if (fwd[k] === 0x8b && (fwd[k + 1] & 0xc0) === 0x40) {
                const disp = fwd[k + 2];
                if (lenOff === -1) {
                  lenOff = disp;
                } else if (bufOff === -1 && disp !== lenOff) {
                  bufOff = disp;
                  break;
                }
                k += 2;
              }
            }
            if (lenOff < 0 || bufOff < 0) {
              continue;
            }

            // Walk backwards up to 0x60 bytes to `mov eax, <opcode>; call EvalCmdArgs` + prologue
            const backStart = Math.max(sec.rva, cmpRva - 0x60);
            const backLen = cmpRva - backStart;
            let preAb = null;
            try {
              preAb = mainBase.add(backStart).readByteArray(backLen);
            } catch (_e) {
              preAb = null;
            }
            if (!preAb) {
              continue;
            }
            const pre = new Uint8Array(preAb);
            let evalIdx = -1;
            for (let k = pre.length - 10; k >= 0; k--) {
              if (
                pre[k] === 0xb8 &&
                pre[k + 3] === 0x00 &&
                pre[k + 4] === 0x00 &&
                pre[k + 5] === 0xe8
              ) {
                evalIdx = k;
                break;
              }
            }
            if (evalIdx === -1) {
              continue;
            }

            let s = evalIdx;
            while (s > 0) {
              if (s >= 3 && pre[s - 3] === 0x83 && pre[s - 2] === 0xec) {
                s -= 3;
              } else if (s >= 6 && pre[s - 6] === 0x81 && pre[s - 5] === 0xec) {
                s -= 6;
              } else if (
                s >= 3 &&
                pre[s - 3] === 0x55 &&
                pre[s - 2] === 0x8b &&
                pre[s - 1] === 0xec
              ) {
                s -= 3;
              } else if (pre[s - 1] >= 0x50 && pre[s - 1] <= 0x57) {
                s -= 1;
              } else {
                break;
              }
            }
            const wordFnRva = backStart + s;
            if (wordFnRva >= sec.rva && wordFnRva < cmpRva) {
              return {
                wordFnRva: wordFnRva,
                structPtrVa: structPtrVa,
                bufOff: bufOff,
                lenOff: lenOff,
              };
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - OVERLAP;
      }
    }
    return null;
  }

  function isMeaningfulCp932Bytes(view) {
    if (!view || view.length === 0) {
      return false;
    }
    let i = 0;
    while (i < view.length) {
      const b = view[i];
      if (b <= 0x20) {
        i += 1;
        continue;
      }
      if (b === 0x81 && i + 1 < view.length && view[i + 1] === 0x40) {
        i += 2;
        continue;
      }
      return true;
    }
    return false;
  }

  // ---------------------------------------------------------------------------
  // Bootstrap Discovery & Hook Installation
  // ---------------------------------------------------------------------------

  const codeSecs = collectCodeSections();
  if (codeSecs.length === 0) {
    return;
  }

  const sjisTableVa = discoverSjisTableVa(codeSecs);
  const target = discoverWordHandler(codeSecs, sjisTableVa);
  if (!target || !target.wordFnRva) {
    return;
  }

  const structPtrAddr = ptr(target.structPtrVa);
  const bufOff = target.bufOff;
  const lenOff = target.lenOff;

  const hooked = attachUnique(mainBase.add(target.wordFnRva), {
    onEnter(_args) {
      this._claimed = false;
      this._prevLen = 0;
      if (!active || RT._disposed) {
        return;
      }
      if (typeof RT.claimInvocation === "function") {
        RT.claimInvocation(this);
        this._claimed = true;
      }
      try {
        const st = structPtrAddr.readPointer();
        if (st && !st.isNull() && st.compare(ptr(0x10000)) >= 0) {
          this._prevLen = st.add(lenOff).readU32() >>> 0;
        }
      } catch (_e) {
        this._prevLen = 0;
      }
    },
    onLeave(_retval) {
      try {
        if (!active || RT._disposed) {
          return;
        }
        const st = structPtrAddr.readPointer();
        if (!st || st.isNull() || st.compare(ptr(0x10000)) < 0) {
          return;
        }
        const newLen = st.add(lenOff).readU32() >>> 0;
        const prevLen = this._prevLen >>> 0;
        if (newLen <= prevLen) {
          return;
        }
        const delta = newLen - prevLen;
        if (delta === 0 || delta > MAX_WORD_SLICE_BYTES) {
          return;
        }
        const buf = st.add(bufOff).readPointer();
        if (!buf || buf.isNull() || buf.compare(ptr(0x10000)) < 0) {
          return;
        }
        const ab = buf.add(prevLen).readByteArray(delta);
        if (!ab) {
          return;
        }
        const view = new Uint8Array(ab);
        if (!isMeaningfulCp932Bytes(view)) {
          return;
        }
        const rawHex = RT.bytesToHex(view);
        if (!rawHex) {
          return;
        }
        const now = Date.now();
        if (isDuplicateCommit(rawHex, now)) {
          return;
        }
        RT.emit({
          stream: PRIMARY_STREAM,
          hook: HOOK_NAME,
          label: PRIMARY_LABEL,
          rawHex: rawHex,
          encoding: "cp932",
          flushMs: PRIMARY_FLUSH_MS,
          autoSelect: true,
          priority: 100,
        });
      } catch (_e) {
        // Never disrupt game thread.
      } finally {
        if (this._claimed && typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
      }
    },
  });

  // Suppress noisy GDI TextOutA -> ExtTextOutW fallback once YU-RIS WORD hook is active.
  if (hooked && typeof RT.claimAddress === "function") {
    const gdiApis = ["TextOutA", "ExtTextOutA", "ExtTextOutW"];
    for (let i = 0; i < gdiApis.length; i++) {
      const apiAddr =
        RT.findExport("gdi32full.dll", gdiApis[i]) || RT.findExport("gdi32.dll", gdiApis[i]);
      if (apiAddr && !apiAddr.isNull()) {
        RT.claimAddress(apiAddr);
      }
    }
  }
})();
