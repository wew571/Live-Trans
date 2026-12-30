(function () {
  "use strict";

  const RT = globalThis.HookRuntime;
  if (!RT || Process.platform !== "windows") {
    return;
  }

  const PRIMARY_STREAM = "lucasystem:text";
  const SECONDARY_STREAM = "lucasystem:text2";
  const HOOK_NAME = "LucaSystem";
  const PRIMARY_LABEL = "LucaSystem · Lời thoại (lucasystem:text)";
  const SECONDARY_LABEL = "LucaSystem · Ngôn ngữ phụ (lucasystem:text2)";

  const PRIMARY_FLUSH_MS = 10;
  const FRAME_BATCH_MS = 24;
  const FALLBACK_BURST_MS = 32;
  const REDRAW_DEDUP_WINDOW_MS = 1100;
  const MAX_UTF16_CHARS = 2048;
  const CHUNK_SIZE = 256 * 1024;
  const MIN_USER_ADDR = ptr("0x10000");

  const CTEXT_RTTI = ".?AVcText@@";
  const CMSGWIN_RTTI = ".?AVcMessageWin@task@@";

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
  const mainSize = mainExe && typeof mainExe.size === "number" ? mainExe.size : 0;
  const mainEnd = mainBase && mainSize > 0 ? mainBase.add(mainSize) : null;
  if (!mainBase || !mainEnd) {
    return;
  }

  const meta =
    typeof RT.parsePeMetadata === "function"
      ? RT.parsePeMetadata(mainBase, mainSize)
      : null;
  if (!meta || !meta.sections || meta.sections.length === 0) {
    return;
  }

  const isX64 = Boolean(meta.isX64);
  const ptrSize = isX64 ? 8 : 4;

  let active = true;
  let nextTextSeq = 0;

  // Latest UTF-16LE text captured per cText* instance from cText::ParseW.
  const textByObj = new Map();
  // Active rendered cText* tracked per cMessageWin::Render call-site (retKey -> objKey).
  const lastDrawnObjBySite = new Map();
  let primaryDrawSiteKey = "";
  let secondaryDrawSiteKey = "";
  let speakerDrawSiteKey = "";
  let lastSpeakerText = "";
  let lastSpeakerDrawnTs = 0;

  // Short frame-coalescing batch for separating primary Text1, Text2, or nameplate cText.
  let pendingDrawItems = [];
  let pendingDrawTimer = null;

  // Fallback burst collector when cText::Draw is not resolved on legacy builds.
  let fallbackBurst = [];
  let fallbackTimer = null;

  const lastCommittedByStream = new Map();
  const attachedAddrs = new Set();

  RT.registerCleanup(function () {
    active = false;
    if (pendingDrawTimer !== null) {
      clearTimeout(pendingDrawTimer);
      pendingDrawTimer = null;
    }
    if (fallbackTimer !== null) {
      clearTimeout(fallbackTimer);
      fallbackTimer = null;
    }
    pendingDrawItems.length = 0;
    fallbackBurst.length = 0;
    textByObj.clear();
    lastDrawnObjBySite.clear();
    lastCommittedByStream.clear();
    attachedAddrs.clear();
    primaryDrawSiteKey = "";
    secondaryDrawSiteKey = "";
    speakerDrawSiteKey = "";
    lastSpeakerText = "";
    lastSpeakerDrawnTs = 0;
  });

  // ---------------------------------------------------------------------------
  // PE Sections & .pdata Helpers
  // ---------------------------------------------------------------------------

  function classifySections() {
    const codeSecs = [];
    const dataSecs = [];
    for (let i = 0; i < meta.sections.length; i++) {
      const sec = meta.sections[i];
      if (!sec || !sec.span) {
        continue;
      }
      const lower = (sec.name || "").toLowerCase();
      const isExec = (sec.characteristics & 0x20000020) !== 0 || lower === ".text";
      if (isExec && lower !== ".bind") {
        codeSecs.push(sec);
      }
      if (
        lower.indexOf("rdata") !== -1 ||
        lower === ".data" ||
        (!isExec && lower !== ".pdata" && lower !== ".reloc" && lower !== ".rsrc" && lower !== ".bind")
      ) {
        dataSecs.push(sec);
      }
    }
    return { codeSecs: codeSecs, dataSecs: dataSecs };
  }

  function isRvaInSections(rva, secs) {
    if (rva <= 0) {
      return false;
    }
    for (let i = 0; i < secs.length; i++) {
      const sec = secs[i];
      if (rva >= sec.rva && rva < sec.rva + sec.span) {
        return true;
      }
    }
    return false;
  }

  function resolveFuncBeginRva(rva, codeSecs) {
    if (rva <= 0) {
      return -1;
    }
    if (isX64 && typeof RT.resolveX64PdataBeginRva === "function") {
      const begin = RT.resolveX64PdataBeginRva(mainBase, mainSize, rva);
      if (begin > 0) {
        return begin;
      }
    }
    // Fallback backward scan for x86 / unchained code (bounded 8 KB).
    for (let s = 0; s < codeSecs.length; s++) {
      const sec = codeSecs[s];
      if (rva < sec.rva || rva >= sec.rva + sec.span) {
        continue;
      }
      const backLen = Math.min(8192, rva - sec.rva);
      if (backLen < 8) {
        return -1;
      }
      let ab = null;
      try {
        ab = mainBase.add(rva - backLen).readByteArray(backLen);
      } catch (_e) {
        return -1;
      }
      if (!ab) {
        return -1;
      }
      const view = new Uint8Array(ab);
      for (let i = view.length - 3; i >= 1; i--) {
        if (view[i] === 0x55 && view[i + 1] === 0x8b && view[i + 2] === 0xec) {
          const prev = view[i - 1];
          if (prev === 0xcc || prev === 0xc3 || prev === 0x90) {
            return rva - backLen + i;
          }
        }
      }
    }
    return -1;
  }

  function resolveX64FuncEndRva(beginRva) {
    if (!isX64 || meta.pdataRva === 0 || meta.pdataSize < 12 || beginRva <= 0) {
      return -1;
    }
    try {
      const pdataBase = mainBase.add(meta.pdataRva);
      const count = Math.floor(meta.pdataSize / 12);
      let lo = 0;
      let hi = count - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const entry = pdataBase.add(mid * 12);
        const b = entry.readU32();
        const e = entry.add(4).readU32();
        if (beginRva < b) {
          hi = mid - 1;
        } else if (beginRva > b) {
          lo = mid + 1;
        } else {
          return e;
        }
      }
    } catch (_e) {
      return -1;
    }
    return -1;
  }

  function encodeAsciiNull(str) {
    const out = new Uint8Array(str.length + 1);
    for (let i = 0; i < str.length; i++) {
      out[i] = str.charCodeAt(i) & 0xff;
    }
    out[str.length] = 0;
    return out;
  }

  function encodeUtf16LeNull(str) {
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

  function findPatternRvasInSections(secs, needle, alignMask, requirePrevZeroBytes) {
    const hits = [];
    const seen = new Set();
    const nLen = needle.length;
    if (nLen === 0) {
      return hits;
    }
    const firstByte = needle[0];
    const overlap = Math.max(64, nLen + 8);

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
          const startPos = offset > 0 ? requirePrevZeroBytes : 0;
          for (let pos = startPos; pos <= limit; pos++) {
            if (view[pos] !== firstByte) {
              continue;
            }
            const rva = sec.rva + offset + pos;
            if (alignMask && (rva & alignMask) !== 0) {
              continue;
            }
            if (requirePrevZeroBytes > 0 && offset + pos >= requirePrevZeroBytes && pos >= requirePrevZeroBytes) {
              let prevOk = true;
              for (let z = 1; z <= requirePrevZeroBytes; z++) {
                if (view[pos - z] !== 0) {
                  prevOk = false;
                  break;
                }
              }
              if (!prevOk) {
                continue;
              }
            }
            let matched = true;
            for (let k = 1; k < nLen; k++) {
              if (view[pos + k] !== needle[k]) {
                matched = false;
                break;
              }
            }
            if (matched && !seen.has(rva)) {
              seen.add(rva);
              hits.push(rva);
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

  // ---------------------------------------------------------------------------
  // Clean-Room MSVC RTTI Vtable Resolution (x64 & x86)
  // ---------------------------------------------------------------------------

  function readVtableSlots(vtableRva, codeSecs) {
    const slots = [];
    for (let idx = 0; idx < 32; idx++) {
      let fnPtr;
      try {
        fnPtr = mainBase.add(vtableRva + idx * ptrSize).readPointer();
      } catch (_e) {
        break;
      }
      if (fnPtr.compare(mainBase) < 0 || fnPtr.compare(mainEnd) >= 0) {
        break;
      }
      const fnRva = fnPtr.sub(mainBase).toInt32();
      if (!isRvaInSections(fnRva, codeSecs)) {
        break;
      }
      slots.push(fnRva);
    }
    return slots;
  }

  function findMsvcRttiVtable(secs, className) {
    const needle = encodeAsciiNull(className);
    const nameRvas = findPatternRvasInSections(secs.dataSecs, needle, 0, 1);
    if (nameRvas.length === 0) {
      return null;
    }

    const tdOffset = isX64 ? 16 : 8;
    const tdRvaSet = new Set();
    const tdVaSet = new Set();
    const baseU32 = !isX64 ? mainBase.toUInt32() >>> 0 : 0;
    for (let i = 0; i < nameRvas.length; i++) {
      const tdRva = nameRvas[i] - tdOffset;
      if (tdRva > 0) {
        tdRvaSet.add(tdRva);
        if (!isX64) {
          tdVaSet.add((baseU32 + tdRva) >>> 0);
        }
      }
    }

    // 1. Locate CompleteObjectLocator(s) pointing to TypeDescriptor with offset == 0.
    const colPtrs = [];
    const colSeen = new Set();
    const colBytes = isX64 ? 24 : 20;
    for (let sIdx = 0; sIdx < secs.dataSecs.length; sIdx++) {
      const sec = secs.dataSecs[sIdx];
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
          const dv = new DataView(ab);
          const limit = ab.byteLength - colBytes;
          for (let pos = 0; pos <= limit; pos += 4) {
            const sig = dv.getUint32(pos, true);
            const subOff = dv.getUint32(pos + 4, true);
            const cdOff = dv.getUint32(pos + 8, true);
            if (subOff !== 0 || cdOff !== 0) {
              continue;
            }
            const pTd = dv.getUint32(pos + 12, true);
            const colRva = sec.rva + offset + pos;
            if (isX64) {
              if (sig !== 1 || !tdRvaSet.has(pTd)) {
                continue;
              }
              const pSelf = dv.getUint32(pos + 20, true);
              if (pSelf !== colRva) {
                continue;
              }
            } else {
              if (sig !== 0 || !tdVaSet.has(pTd)) {
                continue;
              }
            }
            if (!colSeen.has(colRva)) {
              colSeen.add(colRva);
              colPtrs.push(mainBase.add(colRva));
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - 64;
      }
    }

    if (colPtrs.length === 0) {
      return null;
    }

    // 2. Scan data sections for vtable[-1] == colPtr, followed by valid code vtable[0].
    const colKeySet = new Set();
    const colLoSet = new Set();
    for (let i = 0; i < colPtrs.length; i++) {
      colKeySet.add(colPtrs[i].toString());
      colLoSet.add(colPtrs[i].toUInt32() >>> 0);
    }
    for (let sIdx = 0; sIdx < secs.dataSecs.length; sIdx++) {
      const sec = secs.dataSecs[sIdx];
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
          const dv = new DataView(ab);
          const limit = ab.byteLength - ptrSize * 2;
          for (let pos = 0; pos <= limit; pos += ptrSize) {
            const lo = dv.getUint32(pos, true) >>> 0;
            if (!colLoSet.has(lo)) {
              continue;
            }
            let candidatePtr;
            try {
              candidatePtr = mainBase.add(sec.rva + offset + pos).readPointer();
            } catch (_e) {
              continue;
            }
            if (!colKeySet.has(candidatePtr.toString())) {
              continue;
            }
            const vtRva = sec.rva + offset + pos + ptrSize;
            const slots = readVtableSlots(vtRva, secs.codeSecs);
            if (slots.length > 0) {
              return {
                vtableRva: vtRva,
                vtablePtr: mainBase.add(vtRva),
                slots: slots,
              };
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - 64;
      }
    }
    return null;
  }

  // Group a vtable's own translation-unit slots into a tight code range (ignoring shared base thunks).
  function computeClassCodeRange(vtableInfo, codeSecs) {
    if (!vtableInfo || !vtableInfo.slots || vtableInfo.slots.length === 0) {
      return null;
    }
    const unique = Array.from(new Set(vtableInfo.slots)).sort(function (a, b) {
      return a - b;
    });
    let bestCluster = [];
    for (let i = 0; i < unique.length; i++) {
      const start = unique[i];
      const cluster = [start];
      for (let j = i + 1; j < unique.length; j++) {
        if (unique[j] - start <= 0x20000) {
          cluster.push(unique[j]);
        } else {
          break;
        }
      }
      if (cluster.length > bestCluster.length) {
        bestCluster = cluster;
      }
    }
    if (bestCluster.length === 0) {
      return null;
    }
    const minSlot = bestCluster[0];
    const maxSlot = bestCluster[bestCluster.length - 1];
    let secMin = 0;
    let secMax = mainSize;
    for (let i = 0; i < codeSecs.length; i++) {
      const sec = codeSecs[i];
      if (minSlot >= sec.rva && minSlot < sec.rva + sec.span) {
        secMin = sec.rva;
        secMax = sec.rva + sec.span;
        break;
      }
    }
    return {
      minRva: Math.max(secMin, minSlot - 0x2000),
      maxRva: Math.min(secMax, maxSlot + 0x8000),
    };
  }

  // ---------------------------------------------------------------------------
  // Structural Discovery: cText::ParseW & cText::Draw (Zero AOB)
  // ---------------------------------------------------------------------------

  function scanCodeXrefsToDataRvas(secs, rvaToTag) {
    const hitsByTag = new Map();
    if (rvaToTag.size === 0) {
      return hitsByTag;
    }

    const baseU32 = !isX64 ? mainBase.toUInt32() >>> 0 : 0;
    const vaToTag = new Map();
    if (!isX64) {
      for (const entry of rvaToTag.entries()) {
        vaToTag.set((baseU32 + entry[0]) >>> 0, entry[1]);
      }
    }

    const seen = new Set();
    for (let cIdx = 0; cIdx < secs.codeSecs.length; cIdx++) {
      const sec = secs.codeSecs[cIdx];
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
          if (isX64) {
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
              const tags = rvaToTag.get(destRva);
              if (!tags) {
                continue;
              }
              const key = instrRva + ":" + destRva;
              if (seen.has(key)) {
                continue;
              }
              seen.add(key);
              const fnRva = resolveFuncBeginRva(instrRva, secs.codeSecs);
              for (let t = 0; t < tags.length; t++) {
                let list = hitsByTag.get(tags[t]);
                if (!list) {
                  list = [];
                  hitsByTag.set(tags[t], list);
                }
                list.push({ instrRva: instrRva, funcRva: fnRva });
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
              const tags = vaToTag.get(imm);
              if (!tags) {
                continue;
              }
              const instrRva = sec.rva + offset + i - 1;
              const key = instrRva + ":" + imm;
              if (seen.has(key)) {
                continue;
              }
              seen.add(key);
              const fnRva = resolveFuncBeginRva(instrRva, secs.codeSecs);
              for (let t = 0; t < tags.length; t++) {
                let list = hitsByTag.get(tags[t]);
                if (!list) {
                  list = [];
                  hitsByTag.set(tags[t], list);
                }
                list.push({ instrRva: instrRva, funcRva: fnRva });
              }
            }
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - 16;
      }
    }
    return hitsByTag;
  }

  function findDirectCallers(secs, targetRvaSet, includeJmp) {
    const out = new Map();
    for (const rva of targetRvaSet) {
      out.set(rva, []);
    }
    if (targetRvaSet.size === 0) {
      return out;
    }

    const seen = new Set();
    for (let cIdx = 0; cIdx < secs.codeSecs.length; cIdx++) {
      const sec = secs.codeSecs[cIdx];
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
            const op = view[i];
            if (op !== 0xe8 && !(includeJmp && op === 0xe9)) {
              continue;
            }
            const siteRva = sec.rva + offset + i;
            const rel = dv.getInt32(i + 1, true);
            const dstRva = (siteRva + 5 + rel) >>> 0;
            if (!targetRvaSet.has(dstRva)) {
              continue;
            }
            const hitKey = siteRva + ":" + dstRva;
            if (seen.has(hitKey)) {
              continue;
            }
            seen.add(hitKey);
            const fnRva = resolveFuncBeginRva(siteRva, secs.codeSecs);
            out.get(dstRva).push({ siteRva: siteRva, funcRva: fnRva, op: op });
          }
        }
        if (offset + readLen >= sec.span) {
          break;
        }
        offset += CHUNK_SIZE - 16;
      }
    }
    return out;
  }

  function discoverParseWAndConverters(secs) {
    const anchorSpecs = [
      { tag: "ang(", str: "ang(", weight: 3 },
      { tag: "C[]", str: "C[]", weight: 3 },
      { tag: "$]", str: "$]", weight: 2 },
      { tag: "$d", str: "$d", weight: 1 },
      { tag: "$Cfmt", str: "$C(%d,%d,%d)", weight: 0 },
    ];

    const rvaToTags = new Map();
    for (let i = 0; i < anchorSpecs.length; i++) {
      const spec = anchorSpecs[i];
      const needle = encodeUtf16LeNull(spec.str);
      const rvas = findPatternRvasInSections(secs.dataSecs, needle, 1, 2);
      for (let j = 0; j < rvas.length; j++) {
        let list = rvaToTags.get(rvas[j]);
        if (!list) {
          list = [];
          rvaToTags.set(rvas[j], list);
        }
        if (list.indexOf(spec.tag) === -1) {
          list.push(spec.tag);
        }
      }
    }

    const hitsByTag = scanCodeXrefsToDataRvas(secs, rvaToTags);
    const converterFuncs = new Set();
    const fmtHits = hitsByTag.get("$Cfmt") || [];
    for (let i = 0; i < fmtHits.length; i++) {
      if (fmtHits[i].funcRva > 0) {
        converterFuncs.add(fmtHits[i].funcRva);
      }
    }

    const scoreByFunc = new Map();
    const tagsByFunc = new Map();
    for (let i = 0; i < anchorSpecs.length; i++) {
      const spec = anchorSpecs[i];
      if (spec.weight <= 0) {
        continue;
      }
      const hits = hitsByTag.get(spec.tag) || [];
      for (let j = 0; j < hits.length; j++) {
        const fnRva = hits[j].funcRva;
        if (fnRva <= 0 || converterFuncs.has(fnRva)) {
          continue;
        }
        let set = tagsByFunc.get(fnRva);
        if (!set) {
          set = new Set();
          tagsByFunc.set(fnRva, set);
        }
        if (!set.has(spec.tag)) {
          set.add(spec.tag);
          scoreByFunc.set(fnRva, (scoreByFunc.get(fnRva) || 0) + spec.weight);
        }
      }
    }

    let bestRva = 0;
    let bestScore = 0;
    for (const entry of scoreByFunc.entries()) {
      const fnRva = entry[0];
      const score = entry[1];
      const tagCount = (tagsByFunc.get(fnRva) || new Set()).size;
      if (tagCount >= 2 && score >= 3 && score > bestScore) {
        bestScore = score;
        bestRva = fnRva;
      }
    }

    return {
      parseWRva: bestRva,
      converterFuncs: converterFuncs,
    };
  }

  function discoverCTextDraw(secs, parseWRva, converterFuncs, msgWinRange) {
    if (!parseWRva || !msgWinRange) {
      return 0;
    }

    // Step 1: Callers of cText::ParseW excluding UTF-8/UTF-16 converters -> includes cText::FlushAsync.
    const parseCallersMap = findDirectCallers(secs, new Set([parseWRva]), false);
    const parseCallers = parseCallersMap.get(parseWRva) || [];
    const flushCandidates = new Set();
    for (let i = 0; i < parseCallers.length; i++) {
      const fnRva = parseCallers[i].funcRva;
      if (fnRva > 0 && fnRva !== parseWRva && !converterFuncs.has(fnRva)) {
        // FlushAsync sits in cText's translation unit (within +-0x30000 of ParseW).
        if (Math.abs(fnRva - parseWRva) <= 0x30000) {
          flushCandidates.add(fnRva);
        }
      }
    }
    if (flushCandidates.size === 0) {
      return 0;
    }

    // Step 2: Functions in cText's TU that call FlushAsync -> candidate cText::Draw wrappers.
    const flushCallersMap = findDirectCallers(secs, flushCandidates, false);
    const drawCandidates = new Set();
    for (const hits of flushCallersMap.values()) {
      for (let i = 0; i < hits.length; i++) {
        const fnRva = hits[i].funcRva;
        if (
          fnRva > 0 &&
          fnRva !== parseWRva &&
          !flushCandidates.has(fnRva) &&
          Math.abs(fnRva - parseWRva) <= 0x30000
        ) {
          drawCandidates.add(fnRva);
        }
      }
    }
    if (drawCandidates.size === 0) {
      return 0;
    }

    // Step 3: Intersect with direct callees invoked from cMessageWin's code cluster!
    const drawCallersMap = findDirectCallers(secs, drawCandidates, false);
    let bestDrawRva = 0;
    let bestHitsInMsgWin = 0;
    for (const entry of drawCallersMap.entries()) {
      const candRva = entry[0];
      const callers = entry[1];
      let msgWinHits = 0;
      for (let i = 0; i < callers.length; i++) {
        const site = callers[i].siteRva;
        if (site >= msgWinRange.minRva && site < msgWinRange.maxRva) {
          msgWinHits++;
        }
      }
      if (msgWinHits > 0) {
        // Prefer compact wrapper (cText::Draw) with highest cMessageWin call count.
        const endRva = resolveX64FuncEndRva(candRva);
        const fnSize = endRva > candRva ? endRva - candRva : 0x200;
        const score = msgWinHits * 1000 + (fnSize <= 0x200 ? 100 : 0);
        if (score > bestHitsInMsgWin) {
          bestHitsInMsgWin = score;
          bestDrawRva = candRva;
        }
      }
    }
    return bestDrawRva;
  }

  // ---------------------------------------------------------------------------
  // Text Helpers, Nameplate Pairing, and Emission
  // ---------------------------------------------------------------------------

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

  function claimGdiFallbackApis() {
    if (typeof RT.claimAddress !== "function") {
      return;
    }
    const dlls = ["gdi32.dll", "gdi32full.dll"];
    const apis = [
      "TextOutA",
      "TextOutW",
      "ExtTextOutA",
      "ExtTextOutW",
      "GetGlyphOutlineA",
    ];
    for (let i = 0; i < dlls.length; i++) {
      for (let j = 0; j < apis.length; j++) {
        const addr = RT.findExport(dlls[i], apis[j]);
        if (addr && !addr.isNull()) {
          RT.claimAddress(addr);
        }
      }
    }
  }

  function readUtf16Safe(ptrVal, maxChars) {
    if (!ptrVal || ptrVal.isNull()) {
      return null;
    }
    try {
      if (ptrVal.compare(MIN_USER_ADDR) < 0) {
        return null;
      }
    } catch (_e) {
      return null;
    }
    const limit = maxChars || MAX_UTF16_CHARS;
    try {
      let s = ptrVal.readUtf16String(limit);
      if (typeof s !== "string") {
        return null;
      }
      const nul = s.indexOf("\x00");
      if (nul !== -1) {
        s = s.slice(0, nul);
      }
      return s;
    } catch (_e) {
      return null;
    }
  }

  const PREVIEW_RUBY_RE = /\$\[([^\r\n$]*(?:\$(?!\[|\/|\]|\$)[^\r\n$]*)*)\$\/.*?\$\]/g;
  const PREVIEW_GROUP_RE = /\$\[([^\r\n$]*(?:\$(?!\[|\/|\]|\$)[^\r\n$]*)*)\$\]/g;
  const PREVIEW_TAG_RE =
    /\[\$(?:lang|[CSAeKs])\([^)\r\n]*\)\]|\$lang\([^)\r\n]*\)|\$C\[\]|\$[CSAeKs<>]\([^)\r\n]*\)|\$[AI]\d+|\$[wW]\d*|\$[dnbtTjL?!]|(?<![0-9])%[DkK](?![A-Za-z0-9])/gi;
  const SPEAKER_PUNCT_OR_QUOTE_RE = /[。！？!?\r\n「」『』“”❝❞≪≫"'‘’❛❜]/;

  function previewCleanText(raw) {
    if (!raw) {
      return "";
    }
    return raw
      .replace(PREVIEW_RUBY_RE, "$1")
      .replace(PREVIEW_GROUP_RE, "$1")
      .replace(PREVIEW_TAG_RE, "")
      .replace(/\u00a0/g, " ")
      .trim();
  }

  function looksLikeSpeakerNameplate(raw) {
    const clean = previewCleanText(raw);
    if (!clean || clean.length > 24) {
      return false;
    }
    if (SPEAKER_PUNCT_OR_QUOTE_RE.test(clean)) {
      return false;
    }
    // Full ASCII sentences (>= 3 words) are not speaker nameplates.
    if (/^[A-Za-z0-9 .,'_-]+$/.test(clean)) {
      const words = clean.split(/\s+/).filter(Boolean);
      if (words.length >= 3) {
        return false;
      }
    }
    return true;
  }

  function looksLikeDialogueBody(raw) {
    const clean = previewCleanText(raw);
    if (!clean) {
      return false;
    }
    return clean.length > 24 || SPEAKER_PUNCT_OR_QUOTE_RE.test(clean);
  }

  function emitStream(stream, text, speaker, isPrimary, forceSwitch) {
    if (!active || RT._disposed) {
      return;
    }
    if (!previewCleanText(text)) {
      return;
    }
    const now = Date.now();
    const dedupKey = (speaker || "") + "|" + text;
    const prev = lastCommittedByStream.get(stream);
    if (!forceSwitch && prev && prev.key === dedupKey && now - prev.ts < REDRAW_DEDUP_WINDOW_MS) {
      prev.ts = now;
      return;
    }
    lastCommittedByStream.set(stream, { key: dedupKey, ts: now });

    const payload = {
      stream: stream,
      hook: HOOK_NAME,
      label: isPrimary ? PRIMARY_LABEL : SECONDARY_LABEL,
      text: text,
      encoding: "utf-16le",
      flushMs: PRIMARY_FLUSH_MS,
      autoSelect: isPrimary,
      priority: isPrimary ? 100 : 70,
    };
    if (speaker) {
      payload.speaker = speaker;
    }
    RT.emit(payload);
  }

  function flushPendingDrawBatch() {
    pendingDrawTimer = null;
    if (!active || RT._disposed || pendingDrawItems.length === 0) {
      pendingDrawItems.length = 0;
      return;
    }

    // Deduplicate items by call site (keep latest entry per site in this frame batch).
    const bySite = new Map();
    for (let i = 0; i < pendingDrawItems.length; i++) {
      const item = pendingDrawItems[i];
      bySite.set(item.retKey, item);
    }
    pendingDrawItems.length = 0;

    const items = Array.from(bySite.values());
    if (items.length === 1) {
      const only = items[0];
      if (speakerDrawSiteKey && only.retKey === speakerDrawSiteKey) {
        lastSpeakerText = only.text;
        lastSpeakerDrawnTs = Date.now();
        return;
      }
      const isKnownSecondary =
        Boolean(secondaryDrawSiteKey) &&
        only.retKey === secondaryDrawSiteKey &&
        only.retKey !== primaryDrawSiteKey;
      const isPrimary = !isKnownSecondary;
      if (isPrimary) {
        primaryDrawSiteKey = only.retKey;
      }
      let attachedSpeaker = "";
      if (
        isPrimary &&
        speakerDrawSiteKey &&
        lastSpeakerText &&
        Date.now() - lastSpeakerDrawnTs <= 80 &&
        looksLikeSpeakerNameplate(lastSpeakerText)
      ) {
        attachedSpeaker = lastSpeakerText;
      }
      emitStream(
        isPrimary ? PRIMARY_STREAM : SECONDARY_STREAM,
        only.text,
        attachedSpeaker,
        isPrimary,
        only.switchedObj
      );
      return;
    }

    // Two distinct cMessageWin draw sites fired in the same frame:
    // Case A: Separate speaker nameplate cText + dialogue body cText (ADV games).
    let speakerItem = null;
    let bodyItem = null;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (!speakerItem && looksLikeSpeakerNameplate(it.text)) {
        speakerItem = it;
      } else if (!bodyItem && looksLikeDialogueBody(it.text)) {
        bodyItem = it;
      }
    }
    if (speakerItem && bodyItem && speakerItem !== bodyItem) {
      speakerDrawSiteKey = speakerItem.retKey;
      if (secondaryDrawSiteKey === speakerItem.retKey) {
        secondaryDrawSiteKey = "";
      }
      lastSpeakerText = speakerItem.text;
      lastSpeakerDrawnTs = Date.now();
      primaryDrawSiteKey = bodyItem.retKey;
      emitStream(PRIMARY_STREAM, bodyItem.text, speakerItem.text, true, bodyItem.switchedObj);
      return;
    }

    // Case B: Dual-Language mode (Text1 + Text2 in the same frame).
    // In cMessageWin::Render, Text1 (primary active language) is drawn after Text2 (higher site RVA).
    let primaryIdx = -1;
    if (primaryDrawSiteKey) {
      for (let i = 0; i < items.length; i++) {
        if (items[i].retKey === primaryDrawSiteKey) {
          primaryIdx = i;
          break;
        }
      }
    }
    if (primaryIdx === -1) {
      let maxRva = -1;
      for (let i = 0; i < items.length; i++) {
        if (items[i].retRva >= maxRva) {
          maxRva = items[i].retRva;
          primaryIdx = i;
        }
      }
      primaryDrawSiteKey = items[primaryIdx].retKey;
    }

    const primaryItem = items[primaryIdx];
    emitStream(PRIMARY_STREAM, primaryItem.text, "", true, primaryItem.switchedObj);
    for (let i = 0; i < items.length; i++) {
      if (i === primaryIdx) {
        continue;
      }
      const sec = items[i];
      secondaryDrawSiteKey = sec.retKey;
      if (sec.text !== primaryItem.text) {
        emitStream(SECONDARY_STREAM, sec.text, "", false, sec.switchedObj);
      }
    }
  }

  function queueMsgWinDraw(retKey, retRva, objKey, entry) {
    const prevObj = lastDrawnObjBySite.get(retKey) || "";
    const switchedObj = Boolean(prevObj && prevObj !== objKey);
    lastDrawnObjBySite.set(retKey, objKey);
    entry.emittedSeq = entry.seq;

    pendingDrawItems.push({
      retKey: retKey,
      retRva: retRva,
      objKey: objKey,
      text: entry.text,
      switchedObj: switchedObj,
    });

    if (pendingDrawTimer === null) {
      pendingDrawTimer = setTimeout(flushPendingDrawBatch, FRAME_BATCH_MS);
    }
  }

  function flushFallbackBurst() {
    fallbackTimer = null;
    if (!active || RT._disposed || fallbackBurst.length === 0) {
      fallbackBurst.length = 0;
      return;
    }
    // Without cText::Draw, a multi-language burst writes slots 0..N sequentially;
    // pick the first slot (typically primary/Japanese) so we never spam N languages.
    const chosen = fallbackBurst[0];
    fallbackBurst.length = 0;
    if (chosen && chosen.text) {
      emitStream(PRIMARY_STREAM, chosen.text, "", true, false);
    }
  }

  // ---------------------------------------------------------------------------
  // Installation
  // ---------------------------------------------------------------------------

  const secs = classifySections();
  if (secs.codeSecs.length === 0 || secs.dataSecs.length === 0) {
    return;
  }

  const cTextVtable = findMsvcRttiVtable(secs, CTEXT_RTTI);
  const cMsgWinVtable = findMsvcRttiVtable(secs, CMSGWIN_RTTI);
  const msgWinRange = computeClassCodeRange(cMsgWinVtable, secs.codeSecs);

  const parseInfo = discoverParseWAndConverters(secs);
  if (!parseInfo.parseWRva) {
    return;
  }

  const drawRva = discoverCTextDraw(
    secs,
    parseInfo.parseWRva,
    parseInfo.converterFuncs,
    msgWinRange
  );
  const hasDrawHook = drawRva > 0;
  const hasMsgWinRange = Boolean(msgWinRange && msgWinRange.maxRva > msgWinRange.minRva);
  const cTextVtablePtr = cTextVtable ? cTextVtable.vtablePtr : null;

  const parseWAddr = mainBase.add(parseInfo.parseWRva);
  const parseAttached = attachUnique(parseWAddr, {
    onEnter(args) {
      if (!active || RT._disposed) {
        return;
      }
      const thisPtr = args[0];
      const textPtr = args[1];
      if (!thisPtr || thisPtr.isNull() || !textPtr || textPtr.isNull()) {
        return;
      }
      if (cTextVtablePtr) {
        try {
          if (!thisPtr.readPointer().equals(cTextVtablePtr)) {
            return;
          }
        } catch (_e) {
          return;
        }
      }
      const rawText = readUtf16Safe(textPtr, MAX_UTF16_CHARS);
      if (!rawText || !previewCleanText(rawText)) {
        return;
      }

      const objKey = thisPtr.toString();
      const seq = ++nextTextSeq;
      const entry = {
        text: rawText,
        seq: seq,
        emittedSeq: 0,
        ts: Date.now(),
      };
      textByObj.set(objKey, entry);
      if (textByObj.size > 128) {
        // Bound map size if many transient cText objects are allocated across a long session.
        const oldestKey = textByObj.keys().next().value;
        if (oldestKey !== undefined && oldestKey !== objKey) {
          textByObj.delete(oldestKey);
        }
      }

      if (!hasDrawHook) {
        fallbackBurst.push({ objKey: objKey, text: rawText });
        if (fallbackTimer === null) {
          fallbackTimer = setTimeout(flushFallbackBurst, FALLBACK_BURST_MS);
        }
      }
    },
  });

  if (!parseAttached) {
    return;
  }

  claimGdiFallbackApis();

  if (hasDrawHook) {
    const msgWinStartPtr = hasMsgWinRange ? mainBase.add(msgWinRange.minRva) : null;
    const msgWinEndPtr = hasMsgWinRange ? mainBase.add(msgWinRange.maxRva) : null;
    const drawAddr = mainBase.add(drawRva);

    attachUnique(drawAddr, {
      onEnter(args) {
        if (!active || RT._disposed) {
          return;
        }
        const ret = this.returnAddress;
        if (hasMsgWinRange) {
          if (ret.compare(msgWinStartPtr) < 0 || ret.compare(msgWinEndPtr) >= 0) {
            return;
          }
        }
        const thisPtr = args[0];
        if (!thisPtr || thisPtr.isNull()) {
          return;
        }
        const objKey = thisPtr.toString();
        const entry = textByObj.get(objKey);
        if (!entry) {
          return;
        }
        const retKey = ret.toString();
        if (speakerDrawSiteKey && retKey === speakerDrawSiteKey) {
          lastSpeakerText = entry.text;
          lastSpeakerDrawnTs = Date.now();
        }
        if (entry.emittedSeq === entry.seq && lastDrawnObjBySite.get(retKey) === objKey) {
          return;
        }
        const retRva =
          ret.compare(mainBase) >= 0 && ret.compare(mainEnd) < 0
            ? ret.sub(mainBase).toInt32()
            : 0;
        queueMsgWinDraw(retKey, retRva, objKey, entry);
      },
    });
  }
})();
