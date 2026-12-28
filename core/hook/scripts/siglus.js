(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "siglus:text";
  const HOOK_NAME = "SiglusEngine";
  const PRIMARY_LABEL = "SiglusEngine · Lời thoại (siglus:text)";

  const PRIMARY_FLUSH_MS = 10;
  const COALESCE_MS = 25;
  const SPEAKER_TTL_MS = 2000;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const MAX_WSTRING_CHARS = 4096;

  // Clean-Room structural anchor inside SiglusEngine's message-overflow handler (UTF-16LE).
  const OVERFLOW_ANCHOR_STR = "メッセージがオーバーフローしました。";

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
  const pendingNamaeByWnd = new Map();
  const pendingMsgByWnd = new Map();
  let lastCommittedKey = "";
  let lastCommittedTs = 0;

  RT.registerCleanup(function () {
    active = false;
    for (const st of pendingMsgByWnd.values()) {
      if (st && st.timer !== null) {
        clearTimeout(st.timer);
        st.timer = null;
      }
    }
    pendingMsgByWnd.clear();
    pendingNamaeByWnd.clear();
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

  function isDuplicateCommit(key, now) {
    if (key === lastCommittedKey && now - lastCommittedTs < REDRAW_DEDUP_WINDOW_MS) {
      lastCommittedTs = now;
      return true;
    }
    lastCommittedKey = key;
    lastCommittedTs = now;
    return false;
  }

  // ---------------------------------------------------------------------------
  // PE Section Helpers & Clean-Room x86 Structural Discovery (Zero AOB)
  // ---------------------------------------------------------------------------

  function collectSections() {
    const codeSecs = [];
    const rdataSecs = [];
    const dataSecs = [];
    if (!meta || !meta.sections || meta.sections.length === 0) {
      return { codeSecs: codeSecs, rdataSecs: rdataSecs, dataSecs: dataSecs };
    }
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const lower = sec.name.toLowerCase();
      const isExec = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      if (isExec) {
        codeSecs.push(sec);
      } else if (lower.indexOf("rdata") !== -1) {
        rdataSecs.push(sec);
        dataSecs.push(sec);
      } else if (lower !== ".reloc" && lower !== ".rsrc" && lower !== ".pdata") {
        dataSecs.push(sec);
      }
    }
    if (rdataSecs.length === 0) {
      for (let i = 0; i < dataSecs.length; i++) {
        rdataSecs.push(dataSecs[i]);
      }
    }
    return { codeSecs: codeSecs, rdataSecs: rdataSecs, dataSecs: dataSecs };
  }

  function isRvaInSections(rva, secs) {
    for (let i = 0; i < secs.length; i++) {
      const s = secs[i];
      if (rva >= s.rva && rva < s.rva + s.span) {
        return true;
      }
    }
    return false;
  }

  function findSectionForRva(rva, secs) {
    for (let i = 0; i < secs.length; i++) {
      const s = secs[i];
      if (rva >= s.rva && rva < s.rva + s.span) {
        return s;
      }
    }
    return null;
  }

  function encodeUtf16LeNul(str) {
    const out = new Uint8Array((str.length + 1) * 2);
    for (let i = 0; i < str.length; i++) {
      const code = str.charCodeAt(i);
      out[i * 2] = code & 0xff;
      out[i * 2 + 1] = (code >>> 8) & 0xff;
    }
    out[str.length * 2] = 0;
    out[str.length * 2 + 1] = 0;
    return out;
  }

  function findBytesInSections(secs, needle) {
    const hits = [];
    const CHUNK_SIZE = 256 * 1024;
    const nLen = needle.length;
    const overlap = Math.max(64, nLen + 4);
    const first = needle[0];

    for (let sIdx = 0; sIdx < secs.length; sIdx++) {
      const sec = secs[sIdx];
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
          const view = new Uint8Array(ab);
          const limit = view.length - nLen;
          for (let pos = 0; pos <= limit; pos++) {
            if (view[pos] !== first) {
              continue;
            }
            let matched = true;
            for (let k = 1; k < nLen; k++) {
              if (view[pos + k] !== needle[k]) {
                matched = false;
                break;
              }
            }
            if (matched) {
              const hitRva = sec.rva + offset + pos;
              if (hits.indexOf(hitRva) === -1) {
                hits.push(hitRva);
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - overlap;
      }
    }
    return hits;
  }

  function findImmediateXrefsInCode(codeSecs, targetVas) {
    const hits = [];
    if (!targetVas || targetVas.length === 0) {
      return hits;
    }
    const vaSet = new Set(targetVas);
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
          const view = new Uint8Array(ab);
          const limit = view.length - 4;
          for (let i = 1; i <= limit; i++) {
            const op = view[i - 1];
            const isImmOp =
              op === 0x68 ||
              (op >= 0xb8 && op <= 0xbf) ||
              (i >= 2 && view[i - 2] === 0xc7) ||
              (i >= 3 && view[i - 3] === 0xc7);
            if (!isImmOp) {
              continue;
            }
            const imm =
              (view[i] |
                (view[i + 1] << 8) |
                (view[i + 2] << 16) |
                (view[i + 3] * 0x1000000)) >>>
              0;
            if (vaSet.has(imm)) {
              const instrRva = sec.rva + offset + i - 1;
              if (hits.indexOf(instrRva) === -1) {
                hits.push(instrRva);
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

  function isValidPrologueStartByte(b) {
    return (
      b === 0x55 || // push ebp
      b === 0x53 || // push ebx (VS2019+ stack align)
      b === 0x56 || // push esi
      b === 0x57 || // push edi
      b === 0x51 || // push ecx
      b === 0x6a || // push imm8
      b === 0x81 || // sub esp, imm32
      b === 0x83 || // sub esp, imm8
      b === 0x8b || // mov
      b === 0xa1 || // mov eax, [mem]
      b === 0x33 || // xor
      b === 0xb8    // mov eax, imm32
    );
  }

  // Walk backwards from an instruction inside a function to its MSVC x86 function start.
  // Supports both classic `55 8b ec` (VS2013-2017) and 16-byte aligned `53 8b dc` (VS2019-2022).
  function findFunctionStartX86(codeSecs, insideRva, maxBack) {
    const sec = findSectionForRva(insideRva, codeSecs);
    if (!sec) {
      return 0;
    }
    const back = maxBack || 0x1800;
    const scanStart = Math.max(sec.rva, insideRva - back);
    const readLen = insideRva - scanStart + 4;
    if (readLen < 4) {
      return 0;
    }
    let ab = null;
    try {
      ab = mainBase.add(scanStart).readByteArray(Math.min(readLen, sec.rva + sec.span - scanStart));
    } catch (_e) {
      return 0;
    }
    if (!ab) {
      return 0;
    }
    const buf = new Uint8Array(ab);
    const maxPos = insideRva - scanStart;

    for (let pos = maxPos; pos >= 0; pos--) {
      const candRva = scanStart + pos;
      const b0 = buf[pos];
      if (b0 === 0xcc || b0 === 0x90) {
        continue;
      }

      // 1. Standard `push ebp; mov ebp, esp` (55 8b ec) after padding or ret
      if (pos + 2 < buf.length && b0 === 0x55 && buf[pos + 1] === 0x8b && buf[pos + 2] === 0xec) {
        if (
          candRva === sec.rva ||
          (pos >= 1 && (buf[pos - 1] === 0xcc || buf[pos - 1] === 0x90 || buf[pos - 1] === 0xc3))
        ) {
          return candRva;
        }
      }

      // 2. VS2019+ stack-alignment prologue `push ebx; mov ebx, esp` (53 8b dc) after padding or ret
      if (pos + 2 < buf.length && b0 === 0x53 && buf[pos + 1] === 0x8b && buf[pos + 2] === 0xdc) {
        if (
          candRva === sec.rva ||
          (pos >= 1 && (buf[pos - 1] === 0xcc || buf[pos - 1] === 0x90 || buf[pos - 1] === 0xc3))
        ) {
          return candRva;
        }
      }

      // 3. 16-byte aligned function entry preceded by `cc cc` or `90 90`
      if (
        (candRva & 0x0f) === 0 &&
        pos >= 2 &&
        isValidPrologueStartByte(b0) &&
        ((buf[pos - 1] === 0xcc && buf[pos - 2] === 0xcc) ||
          (buf[pos - 1] === 0x90 && buf[pos - 2] === 0x90))
      ) {
        return candRva;
      }
    }
    return 0;
  }

  function findDirectE8Callers(codeSecs, targetRva) {
    const hits = [];
    if (!targetRva) {
      return hits;
    }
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
          const view = new Uint8Array(ab);
          const dv = new DataView(ab);
          const limit = view.length - 5;
          for (let i = 0; i <= limit; i++) {
            if (view[i] !== 0xe8) {
              continue;
            }
            const rel = dv.getInt32(i + 1, true);
            const callRva = sec.rva + offset + i;
            if (((callRva + 5 + rel) >>> 0) === targetRva) {
              if (hits.indexOf(callRva) === -1) {
                hits.push(callRva);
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

  // Locate `set_namae` from the single-call caller (`c_wnd`) of `print_msg`:
  // Within 256 bytes before `call print_msg`, look for `call <tgt>; add esp, 0x18` (e8 rel32 83 c4 18)
  // targeting a sibling method shortly before `print_msg`.
  function discoverSetNamae(codeSecs, printMsgRva) {
    const callSites = findDirectE8Callers(codeSecs, printMsgRva);
    if (callSites.length === 0) {
      return 0;
    }

    const byFunc = new Map();
    for (let i = 0; i < callSites.length; i++) {
      const callRva = callSites[i];
      const fnRva = findFunctionStartX86(codeSecs, callRva, 0x1800);
      if (!fnRva) {
        continue;
      }
      let list = byFunc.get(fnRva);
      if (!list) {
        list = [];
        byFunc.set(fnRva, list);
      }
      list.push(callRva);
    }

    const singleCallers = [];
    const multiCallers = [];
    for (const [fnRva, sites] of byFunc.entries()) {
      if (sites.length === 1) {
        singleCallers.push({ fnRva: fnRva, callRva: sites[0] });
      } else {
        multiCallers.push({ fnRva: fnRva, callRva: sites[0] });
      }
    }

    const ordered = singleCallers.concat(multiCallers);
    for (let idx = 0; idx < ordered.length; idx++) {
      const item = ordered[idx];
      const scanStart = Math.max(item.fnRva, item.callRva - 256);
      const len = item.callRva - scanStart;
      if (len < 8) {
        continue;
      }
      let ab = null;
      try {
        ab = mainBase.add(scanStart).readByteArray(len);
      } catch (_e) {
        ab = null;
      }
      if (!ab) {
        continue;
      }
      const view = new Uint8Array(ab);
      const dv = new DataView(ab);
      for (let pos = view.length - 8; pos >= 0; pos--) {
        if (
          view[pos] === 0xe8 &&
          view[pos + 5] === 0x83 &&
          view[pos + 6] === 0xc4 &&
          view[pos + 7] === 0x18
        ) {
          const rel = dv.getInt32(pos + 1, true);
          const tgtRva = (scanStart + pos + 5 + rel) >>> 0;
          if (
            tgtRva < printMsgRva &&
            printMsgRva - tgtRva <= 0x2000 &&
            isRvaInSections(tgtRva, codeSecs)
          ) {
            return tgtRva;
          }
        }
      }
    }
    return 0;
  }

  function discoverSiglusTargets() {
    const secs = collectSections();
    if (secs.codeSecs.length === 0 || secs.rdataSecs.length === 0) {
      return null;
    }

    const needle = encodeUtf16LeNul(OVERFLOW_ANCHOR_STR);
    let strRvas = findBytesInSections(secs.rdataSecs, needle);
    if (strRvas.length === 0 && secs.dataSecs.length > secs.rdataSecs.length) {
      strRvas = findBytesInSections(secs.dataSecs, needle);
    }
    if (strRvas.length === 0) {
      return null;
    }

    const baseU32 = mainBase.toUInt32() >>> 0;
    const strVas = strRvas.map(function (rva) {
      return (baseU32 + rva) >>> 0;
    });

    const xrefs = findImmediateXrefsInCode(secs.codeSecs, strVas);
    if (xrefs.length === 0) {
      return null;
    }

    let printMsgRva = 0;
    for (let i = 0; i < xrefs.length; i++) {
      const ovFnRva = findFunctionStartX86(secs.codeSecs, xrefs[i], 0x1800);
      if (!ovFnRva) {
        continue;
      }
      const ovCallers = findDirectE8Callers(secs.codeSecs, ovFnRva);
      if (ovCallers.length === 0) {
        continue;
      }
      for (let c = 0; c < ovCallers.length; c++) {
        const candPrint = findFunctionStartX86(secs.codeSecs, ovCallers[c], 0x1000);
        if (!candPrint || candPrint === ovFnRva) {
          continue;
        }
        if (ovCallers.length === 1) {
          printMsgRva = candPrint;
          break;
        }
        const grandCallers = findDirectE8Callers(secs.codeSecs, candPrint);
        if (grandCallers.length >= 1) {
          printMsgRva = candPrint;
          break;
        }
      }
      if (printMsgRva) {
        break;
      }
    }

    if (!printMsgRva) {
      return null;
    }

    const setNamaeRva = discoverSetNamae(secs.codeSecs, printMsgRva);
    return { printMsgRva: printMsgRva, setNamaeRva: setNamaeRva };
  }

  // ---------------------------------------------------------------------------
  // MSVC x86 24-Byte SSO std::wstring Reader & Dialogue Coalescer
  // ---------------------------------------------------------------------------

  function readMsvcStdWStringAt(structPtr) {
    if (!structPtr || structPtr.isNull()) {
      return null;
    }
    try {
      if (structPtr.compare(ptr(0x10000)) < 0) {
        return null;
      }
      const size = structPtr.add(0x10).readU32() >>> 0;
      const cap = structPtr.add(0x14).readU32() >>> 0;
      if (cap < 7 || cap > 0x100000 || size > cap || size > MAX_WSTRING_CHARS) {
        return null;
      }
      if (size === 0) {
        return "";
      }
      const bufPtr = cap < 8 ? structPtr : structPtr.readPointer();
      if (!bufPtr || bufPtr.isNull() || bufPtr.compare(ptr(0x10000)) < 0) {
        return null;
      }
      let str = bufPtr.readUtf16String(size);
      if (typeof str !== "string") {
        return null;
      }
      const nul = str.indexOf("\x00");
      if (nul !== -1) {
        str = str.slice(0, nul);
      }
      return str;
    } catch (_e) {
      return null;
    }
  }

  function flushWindowBuffer(wndKey) {
    const st = pendingMsgByWnd.get(wndKey);
    if (!st) {
      return;
    }
    pendingMsgByWnd.delete(wndKey);
    st.timer = null;

    if (!active || RT._disposed || st.chunks.length === 0) {
      return;
    }

    const fullText = st.chunks.join("\n").trim();
    if (!fullText) {
      return;
    }

    const now = Date.now();
    let speaker = "";
    const namae = pendingNamaeByWnd.get(wndKey);
    if (namae) {
      pendingNamaeByWnd.delete(wndKey);
      if (now - namae.ts <= SPEAKER_TTL_MS && namae.name) {
        speaker = namae.name;
      }
    }

    const dedupKey = speaker + "|" + fullText;
    if (isDuplicateCommit(dedupKey, now)) {
      return;
    }

    RT.emit({
      stream: PRIMARY_STREAM,
      hook: HOOK_NAME,
      label: PRIMARY_LABEL,
      speaker: speaker,
      text: fullText,
      encoding: "utf-16le",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: true,
      priority: 100,
    });
  }

  function queueMessageChunk(wndKey, chunkText) {
    if (!active || RT._disposed || !chunkText) {
      return;
    }
    const trimmed = chunkText.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    if (!trimmed.trim()) {
      return;
    }

    let st = pendingMsgByWnd.get(wndKey);
    if (!st) {
      st = { chunks: [trimmed], timer: null };
      pendingMsgByWnd.set(wndKey, st);
    } else {
      const prev = st.chunks[st.chunks.length - 1];
      if (trimmed !== prev) {
        st.chunks.push(trimmed);
      }
      if (st.timer !== null) {
        clearTimeout(st.timer);
        st.timer = null;
      }
    }

    st.timer = setTimeout(function () {
      flushWindowBuffer(wndKey);
    }, COALESCE_MS);
  }

  // ---------------------------------------------------------------------------
  // Bootstrap Discovery & Hook Installation
  // ---------------------------------------------------------------------------

  const targets = discoverSiglusTargets();
  if (!targets || !targets.printMsgRva) {
    return;
  }

  attachUnique(mainBase.add(targets.printMsgRva), {
    onEnter(_args) {
      this._claimed = false;
      if (!active || RT._disposed) {
        return;
      }
      if (typeof RT.claimInvocation === "function") {
        RT.claimInvocation(this);
        this._claimed = true;
      }
      try {
        const esp = this.context && this.context.esp ? this.context.esp : null;
        if (!esp || esp.isNull()) {
          return;
        }
        const msg = readMsvcStdWStringAt(esp.add(12));
        if (msg !== null && msg.length > 0) {
          const wndKey =
            this.context && this.context.ecx ? this.context.ecx.toString() : "0x0";
          queueMessageChunk(wndKey, msg);
        }
      } catch (_e) {
        // Never disrupt game thread.
      }
    },
    onLeave(_retval) {
      if (this._claimed && typeof RT.releaseInvocation === "function") {
        RT.releaseInvocation(this);
      }
    },
  });

  if (targets.setNamaeRva) {
    attachUnique(mainBase.add(targets.setNamaeRva), {
      onEnter(_args) {
        this._claimed = false;
        if (!active || RT._disposed) {
          return;
        }
        if (typeof RT.claimInvocation === "function") {
          RT.claimInvocation(this);
          this._claimed = true;
        }
        try {
          const esp = this.context && this.context.esp ? this.context.esp : null;
          if (!esp || esp.isNull()) {
            return;
          }
          const wndKey =
            this.context && this.context.ecx ? this.context.ecx.toString() : "0x0";
          const name = readMsvcStdWStringAt(esp.add(4));
          if (name === null) {
            return;
          }
          const cleanName = name.trim();
          if (cleanName.length > 0 && cleanName.length <= 48) {
            pendingNamaeByWnd.set(wndKey, { name: cleanName, ts: Date.now() });
          } else {
            pendingNamaeByWnd.delete(wndKey);
          }
        } catch (_e) {
          // Never disrupt game thread.
        }
      },
      onLeave(_retval) {
        if (this._claimed && typeof RT.releaseInvocation === "function") {
          RT.releaseInvocation(this);
        }
      },
    });
  }
})();
