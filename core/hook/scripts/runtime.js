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
  const claimedAddresses = new Set();
  const cleanupCallbacks = [];
  const keepAliveRefs = [];

  function stripExt(lowerName) {
    return lowerName.replace(MODULE_EXT_RE, "");
  }

  function formatRva(mod, addr) {
    const rvaHex = addr.sub(mod.base).toString(16).replace(/^0x/i, "").toLowerCase();
    return mod.name + "+0x" + (rvaHex || "0");
  }

  function parsePeMetadata(modBase, modSize) {
    try {
      if (!modBase || modBase.isNull() || modBase.readU16() !== 0x5a4d) {
        return null;
      }
      const maxHeaderProbe = modSize && modSize > 0 ? modSize : 0x10000000;
      const peOff = modBase.add(0x3c).readU32();
      if (peOff < 0x40 || peOff + 24 + 96 > maxHeaderProbe) {
        return null;
      }
      const nt = modBase.add(peOff);
      if (nt.readU32() !== 0x00004550) {
        return null;
      }
      const machine = nt.add(4).readU16();
      const numSections = nt.add(6).readU16();
      const optSize = nt.add(20).readU16();
      if (numSections === 0 || numSections > 128 || optSize < 96) {
        return null;
      }
      const opt = nt.add(24);
      const magic = opt.readU16();
      let isX64 = false;
      let numDirs = 0;
      let dataDirOff = 0;
      if (magic === 0x020b && machine === 0x8664 && optSize >= 112) {
        isX64 = true;
        numDirs = opt.add(108).readU32();
        dataDirOff = 112;
      } else if (magic === 0x010b && optSize >= 96) {
        isX64 = false;
        numDirs = opt.add(92).readU32();
        dataDirOff = 96;
      } else {
        return null;
      }

      const hdrImageSize = opt.add(56).readU32();
      const imageSize = Math.max(modSize || 0, hdrImageSize || 0);
      if (imageSize <= 0) {
        return null;
      }

      let pdataRva = 0;
      let pdataSize = 0;
      if (isX64 && numDirs > 3 && optSize >= dataDirOff + 32) {
        const candRva = opt.add(dataDirOff + 24).readU32();
        const candSize = opt.add(dataDirOff + 28).readU32();
        if (candRva > 0 && candSize >= 12 && candRva + candSize <= imageSize) {
          pdataRva = candRva;
          pdataSize = candSize;
        }
      }

      const secBase = opt.add(optSize);
      const sections = [];
      for (let i = 0; i < numSections; i++) {
        const sh = secBase.add(i * 40);
        let secName = "";
        for (let c = 0; c < 8; c++) {
          const ch = sh.add(c).readU8();
          if (ch === 0) {
            break;
          }
          secName += String.fromCharCode(ch);
        }
        const virtualSize = sh.add(8).readU32();
        const rva = sh.add(12).readU32();
        const rawSize = sh.add(16).readU32();
        const characteristics = sh.add(36).readU32();
        const span = Math.max(virtualSize, rawSize);
        if (rva > 0 && span > 0 && rva < imageSize) {
          sections.push({
            name: secName,
            rva: rva,
            virtualSize: virtualSize,
            rawSize: rawSize,
            span: Math.min(span, imageSize - rva),
            characteristics: characteristics,
          });
        }
      }

      return {
        isX64: isX64,
        imageSize: imageSize,
        pdataRva: pdataRva,
        pdataSize: pdataSize,
        sections: sections,
      };
    } catch (_e) {
      return null;
    }
  }

  function resolveX64PdataBeginRvaWithMeta(modBase, meta, targetRva) {
    if (!meta || !meta.isX64 || meta.pdataRva === 0 || meta.pdataSize < 12 || targetRva <= 0) {
      return -1;
    }
    try {
      const pdataBase = modBase.add(meta.pdataRva);
      const count = Math.floor(meta.pdataSize / 12);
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

      let curBegin = hitBegin;
      let curUnwind = hitUnwind;
      for (let hop = 0; hop < 4 && curUnwind > 0; hop++) {
        if ((curUnwind & 1) !== 0) {
          const refRva = curUnwind & ~1;
          if (refRva === 0 || refRva + 12 > meta.imageSize) {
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

        if (curUnwind + 4 > meta.imageSize) {
          break;
        }
        const uw = modBase.add(curUnwind);
        const flags = (uw.readU8() >>> 3) & 0x1f;
        if ((flags & 0x04) === 0) {
          break;
        }
        const countOfCodes = uw.add(2).readU8();
        const alignedCodes = (countOfCodes + 1) & ~1;
        const chainedOff = 4 + alignedCodes * 2;
        if (curUnwind + chainedOff + 12 > meta.imageSize) {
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

  function resolveX64PdataBeginRva(modBase, modSize, targetRva) {
    const meta = parsePeMetadata(modBase, modSize);
    return resolveX64PdataBeginRvaWithMeta(modBase, meta, targetRva);
  }

  function isX64PdataFunctionStart(modBase, modSize, candidateBeginRva, preParsedMeta) {
    const meta = preParsedMeta || parsePeMetadata(modBase, modSize);
    if (!meta || !meta.isX64 || meta.pdataRva === 0 || candidateBeginRva <= 0) {
      return false;
    }
    return resolveX64PdataBeginRvaWithMeta(modBase, meta, candidateBeginRva) === candidateBeginRva;
  }

  function findStaticStringXrefs(mod, anchorStrings) {
    const result = {};
    if (!mod || !mod.base || !Array.isArray(anchorStrings) || anchorStrings.length === 0) {
      return result;
    }
    const encodedAnchors = [];
    for (let i = 0; i < anchorStrings.length; i++) {
      const s = anchorStrings[i];
      if (typeof s !== "string" || s.length === 0) {
        continue;
      }
      result[s] = [];
      const bytes = new Uint8Array(s.length + 1);
      for (let j = 0; j < s.length; j++) {
        bytes[j] = s.charCodeAt(j) & 0xff;
      }
      bytes[s.length] = 0;
      encodedAnchors.push({ text: s, bytes: bytes });
    }
    if (encodedAnchors.length === 0) {
      return result;
    }

    const meta = parsePeMetadata(mod.base, mod.size);
    if (!meta || meta.sections.length === 0) {
      return result;
    }

    // IMAGE_SCN_CNT_CODE (0x20) | IMAGE_SCN_MEM_EXECUTE (0x20000000)
    const codeSecs = [];
    const dataSecs = [];
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      const lower = sec.name.toLowerCase();
      const isExec = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      if (isExec) {
        codeSecs.push(sec);
      }
      if (
        lower.indexOf("rdata") !== -1 ||
        lower === ".data" ||
        (!isExec && lower !== ".pdata" && lower !== ".reloc" && lower !== ".rsrc")
      ) {
        dataSecs.push(sec);
      }
    }
    if (codeSecs.length === 0 || dataSecs.length === 0) {
      return result;
    }

    const CHUNK_SIZE = 256 * 1024;
    const maxAnchorLen = encodedAnchors.reduce(function (m, a) {
      return Math.max(m, a.bytes.length);
    }, 8);
    const DATA_OVERLAP = Math.max(64, maxAnchorLen + 4);
    const rvaToAnchors = new Map();

    for (let sIdx = 0; sIdx < dataSecs.length; sIdx++) {
      const sec = dataSecs[sIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mod.base.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const view = new Uint8Array(ab);
          for (let aIdx = 0; aIdx < encodedAnchors.length; aIdx++) {
            const anc = encodedAnchors[aIdx];
            const needle = anc.bytes;
            const nLen = needle.length;
            const firstByte = needle[0];
            const limit = view.length - nLen;
            for (let pos = 0; pos <= limit; pos++) {
              if (view[pos] !== firstByte) {
                continue;
              }
              // Require string start boundary (start of section or preceded by NUL padding)
              if (offset + pos > 0 && pos > 0 && view[pos - 1] !== 0) {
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
                const strRva = sec.rva + offset + pos;
                let list = rvaToAnchors.get(strRva);
                if (!list) {
                  list = [];
                  rvaToAnchors.set(strRva, list);
                }
                if (list.indexOf(anc.text) === -1) {
                  list.push(anc.text);
                }
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - DATA_OVERLAP;
      }
    }

    if (rvaToAnchors.size === 0) {
      return result;
    }

    const CODE_OVERLAP = 16;
    const seenHits = new Set();
    const baseU32 = !meta.isX64 ? mod.base.toUInt32() >>> 0 : 0;
    const vaToStrRva = new Map();
    if (!meta.isX64) {
      for (const strRva of rvaToAnchors.keys()) {
        vaToStrRva.set((baseU32 + strRva) >>> 0, strRva);
      }
    }

    for (let cIdx = 0; cIdx < codeSecs.length; cIdx++) {
      const sec = codeSecs[cIdx];
      let offset = 0;
      while (offset < sec.span) {
        const readLen = Math.min(CHUNK_SIZE, sec.span - offset);
        let ab = null;
        try {
          ab = mod.base.add(sec.rva + offset).readByteArray(readLen);
        } catch (_e) {
          ab = null;
        }
        if (ab) {
          const view = new Uint8Array(ab);
          if (meta.isX64) {
            const limit = view.length - 7;
            for (let i = 0; i <= limit; i++) {
              const b0 = view[i];
              let dispOff = -1;
              let instrLen = 0;
              if ((b0 & 0xf0) === 0x40 && view[i + 1] === 0x8d && (view[i + 2] & 0xc7) === 0x05) {
                dispOff = i + 3;
                instrLen = 7;
              } else if (b0 === 0x8d && (view[i + 1] & 0xc7) === 0x05) {
                dispOff = i + 2;
                instrLen = 6;
              } else {
                continue;
              }
              const disp =
                view[dispOff] |
                (view[dispOff + 1] << 8) |
                (view[dispOff + 2] << 16) |
                (view[dispOff + 3] << 24);
              const instrRva = sec.rva + offset + i;
              const destRva = instrRva + instrLen + disp;
              const anchors = rvaToAnchors.get(destRva);
              if (!anchors) {
                continue;
              }
              const hitKey = instrRva + ":" + destRva;
              if (seenHits.has(hitKey)) {
                continue;
              }
              seenHits.add(hitKey);
              const funcBeginRva = resolveX64PdataBeginRvaWithMeta(mod.base, meta, instrRva);
              for (let a = 0; a < anchors.length; a++) {
                result[anchors[a]].push({
                  instrRva: instrRva,
                  stringRva: destRva,
                  funcBeginRva: funcBeginRva,
                });
              }
            }
          } else {
            const limit = view.length - 5;
            for (let i = 1; i <= limit; i++) {
              const op = view[i - 1];
              if (op !== 0x68 && (op < 0xb8 || op > 0xbf) && op !== 0xc7) {
                continue;
              }
              const imm =
                (view[i] | (view[i + 1] << 8) | (view[i + 2] << 16) | (view[i + 3] * 0x1000000)) >>>
                0;
              const destRva = vaToStrRva.get(imm);
              if (destRva === undefined) {
                continue;
              }
              const instrRva = sec.rva + offset + i - 1;
              const hitKey = instrRva + ":" + destRva;
              if (seenHits.has(hitKey)) {
                continue;
              }
              seenHits.add(hitKey);
              const anchors = rvaToAnchors.get(destRva);
              for (let a = 0; a < anchors.length; a++) {
                result[anchors[a]].push({
                  instrRva: instrRva,
                  stringRva: destRva,
                  funcBeginRva: -1,
                });
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - CODE_OVERLAP;
      }
    }

    return result;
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
      (state.speaker || "") +
      (state.speakerHex ? "|SH:" + state.speakerHex : "") +
      (state.turn ? "|T:" + JSON.stringify(state.turn) : "");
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
      ...(state.turn ? { turn: state.turn } : {}),
      stream: state.stream,
      hook: hookName,
      label: state.label || hookName + " (" + state.stream + ")",
      speaker: state.speaker || "",
      ...(state.speakerHex ? { speakerHex: state.speakerHex } : {}),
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

    claimAddress(addr) {
      if (!addr || addr.isNull()) {
        return;
      }
      claimedAddresses.add(addr.toString());
    },

    isAddressClaimed(addr) {
      if (!addr || addr.isNull()) {
        return false;
      }
      return claimedAddresses.has(addr.toString());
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
      // A widget snapshot is already framed. Keep it out of stream-level
      // glyph buffering and dedup, including two identical menu labels.
      const source = opts.source;
      if (source && typeof source.object_id === "string" && source.object_id.trim()
          && source.object_id !== "0x0" && Number.isSafeInteger(source.seq) && source.seq > 0
          && Number.isSafeInteger(source.generation) && source.generation > 0) {
        if (source.op === "clear") {
          send({ type: "widget_clear", stream: stream, source: source });
          return;
        }
        if (source.op === "update" && typeof opts.text === "string" && opts.text.length) {
          send({
            type: "text_event", stream: stream, source: source, text: opts.text,
            hook: opts.hook || "Hook", label: opts.label || opts.hook || stream,
            speaker: opts.speaker || "", encoding: opts.encoding || "utf-8",
            auto_select: Boolean(opts.autoSelect || opts.auto_select), priority: opts.priority || 0,
            ...(opts.turn ? { turn: opts.turn } : {}),
          });
          return;
        }
      }
      if (source && source.op === "clear") return;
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

      // An annotated event is a discrete source update, not a character buffer.
      const turn = opts.turn && typeof opts.turn === "object" ? opts.turn : null;
      let state = pendingByStream.get(stream);
      if (state && (turn || state.turn)) {
        if (state.timer !== null) {
          clearTimeout(state.timer);
        }
        flushStream(stream);
        state = null;
      }
      if (!state) {
        state = {
          stream: stream,
          turn: turn,
          hook: opts.hook || "Hook",
          label: opts.label || "",
          speaker: opts.speaker || "",
          speakerHex: typeof opts.speakerHex === "string" ? opts.speakerHex.toLowerCase() : "",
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
        if (typeof opts.speakerHex === "string" && opts.speakerHex.length > 0) {
          state.speakerHex = opts.speakerHex.toLowerCase();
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

    parsePeMetadata: parsePeMetadata,
    resolveX64PdataBeginRva: resolveX64PdataBeginRva,
    isX64PdataFunctionStart: isX64PdataFunctionStart,
    findStaticStringXrefs: findStaticStringXrefs,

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
      claimedAddresses.clear();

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
    applyEngineSymbols(symbols) {
      return typeof HookRuntime.applyEngineSymbols === "function"
        ? HookRuntime.applyEngineSymbols(symbols)
        : 0;
    },
  };
})();
