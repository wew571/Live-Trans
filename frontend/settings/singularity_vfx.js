(() => {
  const globalScope = typeof window !== 'undefined' ? window : globalThis;

  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const easeOutCubic = k => 1 - (1 - k) ** 3;
  const mulberry32 = seed => () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  function createSingularityVfx(deps) {
    const {
      win, box, slider, trackEl, cosmosWrap, cosmosCanvas, shockwaveEl,
      knob, thumb, bhCanvas, fxCanvas, fxG, buttons,
      getSliderWidth, getDisplay, isDragging, isSingularity, isAnimated,
      reducedMotion, speedScale, now, dpr,
      W, START, SEG, GW, TH,
      BH_PAD = 84, BH_H = 228, BH_TILT = -0.38, BH_SQUASH = 0.48,
    } = deps;

    const NEB_W = 540, NEB_H = 820;
    const rnd = mulberry32(20261123);
    const R = (a, b) => a + (b - a) * rnd();
    const S = () => (typeof speedScale === 'function' ? speedScale() : 1);

    let bhW = W + BH_PAD * 2;
    bhCanvas.width = bhW * dpr;
    bhCanvas.height = BH_H * dpr;
    const bhG = bhCanvas.getContext('2d');
    bhG.scale(dpr, dpr);

    const g = fxG || fxCanvas.getContext('2d');

    // Pre-computed Ice-Violet Spiral Vortex arms & starlight grains (Ref 4 + Ref 6)
    const VORTEX_ARMS = Array.from({ length: 42 }, (_, i) => ({
      baseA: (i / 42) * Math.PI * 2 + R(-0.08, 0.08),
      outerR: R(48, 70),
      twist: R(1.75, 2.65),
      width: R(0.95, 2.35),
      alpha: R(0.32, 0.72),
      speed: R(0.75, 1.35),
      tint: i % 5 === 0 ? 'rose' : i % 3 === 0 ? 'lavender' : 'ice',
    }));
    const VORTEX_GRAINS = Array.from({ length: 56 }, (_, i) => ({
      r: R(12, 64),
      a: (i / 56) * Math.PI * 2 + R(-0.2, 0.2),
      speed: 0.45 + 18 / (R(12, 64) + 6),
      size: R(0.65, 1.45),
      hue: i % 4 === 0 ? '255,196,222' : i % 2 === 0 ? '218,232,255' : '196,174,255',
    }));
    const JET_KNOTS = Array.from({ length: 12 }, (_, i) => ({
      dir: i % 2 === 0 ? -1 : 1,
      seed: (i / 12),
      speed: R(0.45, 0.82),
      size: R(1.4, 2.8),
      spread: R(-1.8, 1.8),
    }));

    // Multi-palette Volumetric Nebula generator (Ref 1, 2, 3) with fresh random positions & colors on every Singularity entry
    const NEBULA_PALETTES = {
      carina_crimson: { deep: '198,28,58', mid: '245,78,92', bright: '255,168,186', dust: '18,3,14', star: '255,212,224', tint: 'rgba(255,112,148,0.62)' },
      celestial_rift: { deep: '34,158,196', mid: '242,164,114', bright: '192,244,255', dust: '12,6,26', star: '220,248,255', tint: 'rgba(98,236,242,0.62)' },
      cosmic_cliffs: { deep: '18,88,202', mid: '26,204,232', bright: '148,250,255', dust: '5,11,28', star: '184,244,255', tint: 'rgba(84,218,255,0.64)' },
      amethyst_gold: { deep: '146,56,228', mid: '92,158,255', bright: '255,216,154', dust: '14,5,24', star: '234,218,255', tint: 'rgba(216,142,255,0.62)' },
    };
    const NEBULA_PALETTE_KEYS = Object.keys(NEBULA_PALETTES);
    let nebulaRollSeq = 0;
    let deepCosmosCanvas = null;
    let nebulaClusters = [];

    function drawDiffractionStar(cg, sx, sy, size, col, cw) {
      for (const wx of [-cw, 0, cw]) {
        const px = sx + wx;
        if (px < -size * 3 || px > cw + size * 3) continue;
        const halo = cg.createRadialGradient(px, sy, 0, px, sy, size * 2.2);
        halo.addColorStop(0, 'rgba(255,255,255,0.95)');
        halo.addColorStop(0.28, `rgba(${col},0.55)`);
        halo.addColorStop(1, `rgba(${col},0)`);
        cg.fillStyle = halo;
        cg.beginPath();
        cg.arc(px, sy, size * 2.2, 0, Math.PI * 2);
        cg.fill();
        cg.fillStyle = 'rgba(255,255,255,0.88)';
        const sp = size * 2.8, w = Math.max(0.55, size * 0.16);
        cg.beginPath();
        cg.moveTo(px - sp, sy); cg.lineTo(px, sy - w); cg.lineTo(px + sp, sy); cg.lineTo(px, sy + w); cg.closePath();
        cg.fill();
        cg.beginPath();
        cg.moveTo(px, sy - sp); cg.lineTo(px + w, sy); cg.lineTo(px, sy + sp); cg.lineTo(px - w, sy); cg.closePath();
        cg.fill();
      }
    }

    function makeDeepCosmos(seed, excludedPalette = null) {
      const cw = NEB_W, ch = NEB_H;
      const nrnd = mulberry32(seed >>> 0);
      const nR = (a, b) => a + (b - a) * nrnd();
      const c = document.createElement('canvas');
      c.width = cw * dpr; c.height = ch * dpr;
      const cg = c.getContext('2d');
      cg.scale(dpr, dpr);
      cg.fillStyle = '#030008';
      cg.fillRect(0, 0, cw, ch);

      const clusterCount = 4 + (nrnd() < 0.55 ? 1 : 0);
      const poolKeys = excludedPalette
        ? NEBULA_PALETTE_KEYS.filter(k => k !== excludedPalette)
        : NEBULA_PALETTE_KEYS.slice();
      const shuffled = poolKeys.slice();
      for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(nrnd() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      const nextClusters = [];
      for (let idx = 0; idx < clusterCount; idx++) {
        const paletteKey = shuffled[idx % shuffled.length];
        const pal = NEBULA_PALETTES[paletteKey];
        const cx = nR(35, cw - 35);
        const cy = ((idx + 0.5) / clusterCount) * ch + nR(-75, 75);
        const clampedY = ((cy % ch) + ch) % ch;
        const baseR = nR(115, 185);
        const ridgeAng = nR(-0.65, 0.65);
        nextClusters.push({ x: cx, y: clampedY, palette: paletteKey, radius: baseR });

        for (let p = 0; p < 20; p++) {
          const along = nR(-baseR * 0.92, baseR * 0.92);
          const perp = nR(-baseR * 0.44, baseR * 0.44);
          const px = cx + Math.cos(ridgeAng) * along - Math.sin(ridgeAng) * perp;
          const py = clampedY + Math.sin(ridgeAng) * along + Math.cos(ridgeAng) * perp;
          const rx = nR(baseR * 0.24, baseR * 0.72);
          const ry = rx * nR(0.45, 0.85);
          const rot = ridgeAng + nR(-0.45, 0.45);
          const col = p < 8 ? pal.deep : p < 16 ? pal.mid : pal.bright;
          const alpha = p < 8 ? nR(0.24, 0.40) : p < 16 ? nR(0.18, 0.34) : nR(0.14, 0.28);
          cg.globalCompositeOperation = p >= 12 ? 'screen' : 'source-over';
          for (const wx of [-cw, 0, cw]) {
            for (const wy of [-ch, 0, ch]) {
              const bx = px + wx, by = py + wy;
              if (bx < -rx || bx > cw + rx || by < -ry || by > ch + ry) continue;
              cg.save();
              cg.translate(bx, by);
              cg.rotate(rot);
              cg.scale(rx, ry);
              const rg = cg.createRadialGradient(0, 0, 0, 0, 0, 1);
              rg.addColorStop(0, `rgba(${col},${alpha.toFixed(3)})`);
              rg.addColorStop(0.55, `rgba(${col},${(alpha * 0.42).toFixed(3)})`);
              rg.addColorStop(1, `rgba(${col},0)`);
              cg.fillStyle = rg;
              cg.beginPath();
              cg.arc(0, 0, 1, 0, Math.PI * 2);
              cg.fill();
              cg.restore();
            }
          }
        }

        cg.globalCompositeOperation = 'screen';
        for (let rIdx = 0; rIdx < 3; rIdx++) {
          const span = baseR * nR(0.85, 1.35);
          const x0 = cx - Math.cos(ridgeAng) * span * 0.5 + nR(-24, 24);
          const y0 = clampedY - Math.sin(ridgeAng) * span * 0.5 + nR(-24, 24);
          const x2 = x0 + Math.cos(ridgeAng) * span;
          const y2 = y0 + Math.sin(ridgeAng) * span;
          const x1 = (x0 + x2) * 0.5 + nR(-38, 38);
          const y1 = (y0 + y2) * 0.5 + nR(-38, 38);
          for (const wx of [-cw, 0, cw]) {
            cg.strokeStyle = `rgba(${pal.bright},${nR(0.14, 0.28).toFixed(3)})`;
            cg.lineWidth = nR(5, 12);
            cg.lineCap = 'round';
            cg.beginPath();
            cg.moveTo(x0 + wx, y0);
            cg.quadraticCurveTo(x1 + wx, y1, x2 + wx, y2);
            cg.stroke();
            cg.strokeStyle = `rgba(255,255,255,${nR(0.10, 0.22).toFixed(3)})`;
            cg.lineWidth = nR(1.2, 2.4);
            cg.stroke();
          }
        }

        cg.globalCompositeOperation = 'source-over';
        for (let dIdx = 0; dIdx < 4; dIdx++) {
          const dx = cx + nR(-baseR * 0.55, baseR * 0.55);
          const dy = clampedY + nR(-baseR * 0.45, baseR * 0.45);
          const drx = nR(22, 52), dry = nR(16, 40);
          for (const wx of [-cw, 0, cw]) {
            cg.save();
            cg.translate(dx + wx, dy);
            cg.rotate(nR(-0.8, 0.8));
            cg.scale(drx, dry);
            const dg = cg.createRadialGradient(0, 0, 0, 0, 0, 1);
            dg.addColorStop(0, `rgba(${pal.dust},0.68)`);
            dg.addColorStop(0.65, `rgba(${pal.dust},0.28)`);
            dg.addColorStop(1, `rgba(${pal.dust},0)`);
            cg.fillStyle = dg;
            cg.beginPath();
            cg.arc(0, 0, 1, 0, Math.PI * 2);
            cg.fill();
            cg.restore();
          }
        }
      }

      cg.globalCompositeOperation = 'source-over';
      for (let i = 0; i < 160; i++) {
        const sx = nR(0, cw), sy = nR(0, ch);
        const sr = nrnd() < 0.14 ? 1.4 : 0.85;
        const sa = nR(0.18, 0.68);
        const sc = i % 3 === 0 ? '255,228,185' : i % 3 === 1 ? '176,232,255' : '226,196,255';
        cg.fillStyle = `rgba(${sc},${sa.toFixed(2)})`;
        cg.fillRect(sx, sy, sr, sr);
      }
      cg.globalCompositeOperation = 'screen';
      for (let sIdx = 0; sIdx < 18; sIdx++) {
        const cl = nextClusters[sIdx % nextClusters.length];
        const pal = NEBULA_PALETTES[cl.palette];
        const sx = ((cl.x + nR(-135, 135)) % cw + cw) % cw;
        const sy = ((cl.y + nR(-135, 135)) % ch + ch) % ch;
        drawDiffractionStar(cg, sx, sy, nR(2.2, 4.6), pal.star, cw);
      }
      cg.globalCompositeOperation = 'source-over';
      return { canvas: c, clusters: nextClusters };
    }

    function nextNebulaSeed() {
      ++nebulaRollSeq;
      return (Date.now() ^ (nebulaRollSeq * 2654435761) ^ Math.floor(Math.random() * 1e9)) >>> 0;
    }

    function regenerateNebula(excludedPalette = null) {
      const built = makeDeepCosmos(nextNebulaSeed(), excludedPalette);
      deepCosmosCanvas = built.canvas;
      nebulaClusters = built.clusters;
      return built;
    }

    function stampNebulaRemnant(winX, winY, paletteKey) {
      if (!deepCosmosCanvas) regenerateNebula();
      const cg = deepCosmosCanvas.getContext('2d');
      if (!cg) return;
      const pal = NEBULA_PALETTES[paletteKey] || NEBULA_PALETTES.carina_crimson;
      const ox = cosmosCursor.nebulaDrift;
      const sx = ((winX + ox) % NEB_W + NEB_W) % NEB_W;
      const sy = ((winY) % NEB_H + NEB_H) % NEB_H;
      cg.save();
      cg.globalCompositeOperation = 'screen';
      for (const wx of [-NEB_W, 0, NEB_W]) {
        const px = sx + wx;
        if (px < -110 || px > NEB_W + 110) continue;
        for (const wy of [-NEB_H, 0, NEB_H]) {
          const py = sy + wy;
          if (py < -110 || py > NEB_H + 110) continue;
          const rg = cg.createRadialGradient(px, py, 2, px, py, 68);
          rg.addColorStop(0, `rgba(${pal.bright},0.55)`);
          rg.addColorStop(0.38, `rgba(${pal.mid},0.32)`);
          rg.addColorStop(0.75, `rgba(${pal.deep},0.16)`);
          rg.addColorStop(1, `rgba(${pal.deep},0)`);
          cg.fillStyle = rg;
          cg.beginPath();
          cg.arc(px, py, 68, 0, Math.PI * 2);
          cg.fill();
          cg.strokeStyle = `rgba(${pal.bright},0.34)`;
          cg.lineWidth = 2.0;
          cg.beginPath();
          cg.arc(px, py, 28, 0, Math.PI * 2);
          cg.stroke();
        }
      }
      cg.restore();
      hyperState.remnantStamps += 1;
    }

    function stampEvolutionNebula(winX, winY, paletteKey) {
      if (!deepCosmosCanvas) regenerateNebula();
      const cg = deepCosmosCanvas.getContext('2d');
      if (!cg) return;
      const pal = NEBULA_PALETTES[paletteKey] || NEBULA_PALETTES.celestial_rift;
      const ox = cosmosCursor.nebulaDrift;
      const sx = ((winX + ox) % NEB_W + NEB_W) % NEB_W;
      const sy = ((winY) % NEB_H + NEB_H) % NEB_H;
      cg.save();
      cg.globalCompositeOperation = 'screen';
      for (const wx of [-NEB_W, 0, NEB_W]) {
        const px = sx + wx;
        if (px < -90 || px > NEB_W + 90) continue;
        for (const wy of [-NEB_H, 0, NEB_H]) {
          const py = sy + wy;
          if (py < -90 || py > NEB_H + 90) continue;
          const rg = cg.createRadialGradient(px, py, 2, px, py, 48);
          rg.addColorStop(0, `rgba(${pal.bright},0.34)`);
          rg.addColorStop(0.45, `rgba(${pal.mid},0.22)`);
          rg.addColorStop(1, `rgba(${pal.deep},0)`);
          cg.fillStyle = rg;
          cg.beginPath();
          cg.arc(px, py, 48, 0, Math.PI * 2);
          cg.fill();
        }
      }
      cg.restore();
    }

    let cosmosW = Math.max(360, win.clientWidth || 482);
    let cosmosH = Math.max(410, win.clientHeight || 720);
    cosmosCanvas.width = cosmosW * dpr; cosmosCanvas.height = cosmosH * dpr;
    const cosG = cosmosCanvas.getContext('2d');
    cosG.scale(dpr, dpr);

    const STARDUST_COUNT = 56, BODY_COUNT = 4, FRAG_POOL_COUNT = 96, WAVE_POOL_COUNT = 4, CURSOR_POOL_COUNT = 32;
    const BODY_TYPES = ['ringed_gas', 'binary_system', 'red_dwarf', 'ice_giant'];
    const BODY_LANES = [
      { xMin: 24, xMax: 62, yMin: 175, yMax: 300 },
      { xMin: -62, xMax: -24, yMin: 185, yMax: 320 },
      { xMin: 24, xMax: 64, yMin: 455, yMax: 625 },
      { xMin: -64, xMax: -24, yMin: 470, yMax: 640 },
    ];
    function spawnStardust(p, scatter = false) {
      const side = Math.floor(rnd() * 4);
      if (scatter) {
        p.x = R(8, cosmosW - 8);
        p.y = R(8, cosmosH - 8);
      } else if (side === 0) { p.x = R(0, cosmosW); p.y = 2; }
      else if (side === 1) { p.x = cosmosW - 2; p.y = R(0, cosmosH); }
      else if (side === 2) { p.x = R(0, cosmosW); p.y = cosmosH - 2; }
      else { p.x = 2; p.y = R(0, cosmosH); }
      p.vx = R(-6, 6);
      p.vy = R(-6, 6);
      p.size = R(0.7, 1.5);
      p.hue = rnd() < 0.38 ? '255,224,158' : rnd() < 0.72 ? '190,162,255' : '236,244,255';
      return p;
    }
    function bodyLaneBounds(lane) {
      const lx0 = lane.xMin < 0 ? cosmosW + lane.xMin : lane.xMin;
      const lx1 = lane.xMax < 0 ? cosmosW + lane.xMax : lane.xMax;
      const yHi = Math.max(180, Math.min(cosmosH - 36, lane.yMax));
      const yLo = Math.min(lane.yMin, Math.max(142, yHi - 40));
      return { lx0, lx1, yLo, yHi };
    }
    const stardustPool = Array.from({ length: STARDUST_COUNT }, () => spawnStardust({ x: 0, y: 0, vx: 0, vy: 0, size: 1, hue: '236,244,255' }, true));
    function placeCelestialBody(b, initial = false) {
      const lane = BODY_LANES[b.idx % BODY_LANES.length];
      const { lx0, lx1, yLo, yHi } = bodyLaneBounds(lane);
      b.x = (lx0 + lx1) * 0.5 + R(-8, 8);
      b.y = clamp(R(yLo, yHi), yLo, yHi);
      b.vx = R(-2.2, 2.2);
      b.vy = R(-3.2, 3.2);
      b.type = BODY_TYPES[b.idx % BODY_TYPES.length];
      b.radius = b.type === 'ringed_gas' ? 8.5 : b.type === 'binary_system' ? 6.8 : 7.4;
      b.hitR = 22;
      b.phaseAngle = R(0, Math.PI * 2);
      b.state = 'idle';
      b.timer = 0;
      b.moonShattered = false;
      b.respawnMs = 0;
      b.fadeIn = initial ? 1 : 0;
      return b;
    }
    const bodiesPool = Array.from({ length: BODY_COUNT }, (_, idx) => placeCelestialBody({ idx }, true));
    const fragmentsPool = Array.from({ length: FRAG_POOL_COUNT }, () => ({
      active: false, bodyIdx: -1, x: 0, y: 0, prevX: 0, prevY: 0, vx: 0, vy: 0, age: 0, maxAge: 1400, size: 1.4, hue: '255,184,96',
    }));
    const localWavesPool = Array.from({ length: WAVE_POOL_COUNT }, () => ({
      active: false, x: 0, y: 0, age: 0, dur: 420, maxR: 185,
    }));
    const cursorPool = Array.from({ length: CURSOR_POOL_COUNT }, () => ({
      active: false, x: 0, y: 0, prevX: 0, prevY: 0, vx: 0, vy: 0, age: 0, size: 1.1, hue: '255,232,175',
    }));
    const cosmosCursor = { x: -999, y: -999, active: false, rangeDragging: false, nebulaDrift: 0 };

    // #1 Event Horizon: Gravitational Lensing around Black Hole & Cursor Proximity
    const LENSED_STARS = Array.from({ length: 28 }, (_, i) => ({
      dx: R(-150, 72),
      dy: R(-74, 138),
      size: R(0.9, 1.8),
      hue: i % 3 === 0 ? '255,232,188' : i % 3 === 1 ? '176,226,255' : '222,186,255',
    }));
    const ehState = { factor: 0, target: 0, lensedArcs: 0, warpedLabels: 0 };

    function clearLabelWarps() {
      if (Array.isArray(buttons)) {
        for (const btn of buttons) {
          if (btn && btn.style) btn.style.transform = '';
        }
      }
      ehState.warpedLabels = 0;
    }

    // #6 Hypernova Easter Egg (rare on red_dwarf / binary_system)
    const HYPERNOVA_CHANCE = 0.22;
    const hyperState = { remnantStamps: 0 };
    const hyperBeamsPool = Array.from({ length: 3 }, () => ({
      active: false, x: 0, y: 0, angle: 0, age: 0, dur: 480, len: 540,
    }));
    const miniBhPool = Array.from({ length: 3 }, () => ({
      active: false, x: 0, y: 0, age: 0, dur: 3400, angle: 0, radius: 12,
    }));

    function spawnHyperBeam(x, y) {
      const slot = hyperBeamsPool.find(h => !h.active) || hyperBeamsPool[0];
      Object.assign(slot, {
        active: true, x, y,
        angle: R(-0.75, 0.75),
        age: 0, dur: 480, len: Math.max(cosmosW, cosmosH) * 1.1,
      });
    }

    function spawnMiniBlackHole(x, y) {
      const slot = miniBhPool.find(m => !m.active) || miniBhPool[0];
      Object.assign(slot, { active: true, x, y, age: 0, dur: 3400, angle: 0, radius: 12 });
    }

    function triggerHypernovaOnBody(b) {
      if (!b) return false;
      b.state = 'hyper_collapse';
      b.timer = 0;
      b.fadeIn = 1;
      return true;
    }

    // #4 Time Reversal (after destroying 4 celestial bodies)
    const TIME_REVERSAL_THRESHOLD = 4;
    const trState = {
      phase: 'off',
      timer: 0,
      destructionCount: 0,
      history: [],
    };
    const rewindFrags = Array.from({ length: 64 }, () => ({
      active: false, startX: 0, startY: 0, ctrlX: 0, ctrlY: 0, targetX: 0, targetY: 0, size: 1.8, hue: '220,235,255', delay: 0,
    }));
    const reverseWaves = Array.from({ length: 6 }, () => ({
      active: false, x: 0, y: 0, maxR: 185, delay: 0,
    }));

    function startTimeReversal() {
      if (trState.phase !== 'off') return;
      if (trState.history.length === 0) {
        for (const b of bodiesPool) {
          trState.history.push({ bodyIdx: b.idx, x: b.x, y: b.y, hue: '226,238,255' });
        }
      }
      trState.phase = 'freeze';
      trState.timer = 0;
      win.dataset.timeReversal = 'active';
      const bhX = singFx.thumbWinX, bhY = singFx.thumbWinY;
      for (const rf of rewindFrags) rf.active = false;
      for (const rw of reverseWaves) rw.active = false;
      const targets = trState.history.slice(-6);
      let fi = 0;
      targets.forEach((h, idx) => {
        if (idx < reverseWaves.length) {
          Object.assign(reverseWaves[idx], { active: true, x: h.x, y: h.y, maxR: 195, delay: idx * 55 });
        }
        const perBody = Math.min(14, Math.floor(rewindFrags.length / Math.max(1, targets.length)));
        for (let k = 0; k < perBody && fi < rewindFrags.length; k++, fi++) {
          const midX = (bhX + h.x) * 0.5 + R(-75, 75);
          const midY = (bhY + h.y) * 0.5 + R(-75, 75);
          Object.assign(rewindFrags[fi], {
            active: true,
            startX: bhX + R(-10, 10), startY: bhY + R(-10, 10),
            ctrlX: midX, ctrlY: midY,
            targetX: h.x + R(-5, 5), targetY: h.y + R(-5, 5),
            size: R(1.2, 2.4), hue: h.hue, delay: (k / perBody) * 160,
          });
        }
      });
    }

    function recordBodyDestruction(b, hue = '255,196,120') {
      if (trState.phase !== 'off') return;
      trState.history.push({ bodyIdx: b.idx, x: b.x, y: b.y, hue });
      if (trState.history.length > 6) trState.history.shift();
      trState.destructionCount += 1;
      if (trState.destructionCount >= TIME_REVERSAL_THRESHOLD) {
        startTimeReversal();
      }
    }

    // #7 Cosmic Evolution: Accelerated Living Stellar Ecosystem + Black Hole Mass Growth
    const evoState = {
      spawnTimer: 550,
      stagesSeen: new Set(),
      protoplanetsSeen: 0,
      nebulaeBorn: 0,
      bhMass: 0,
    };
    const evoPool = Array.from({ length: 5 }, () => ({
      active: false, stage: 'idle', age: 0, x: 0, y: 0, radius: 5,
      palette: 'celestial_rift', impactFlash: 0, impactDone: false,
      planets: [],
    }));

    function feedBlackHole(amount) {
      evoState.bhMass = clamp(evoState.bhMass + amount, 0, 1);
    }

    function spawnEvolutionSite() {
      const slot = evoPool.find(e => !e.active);
      if (!slot) return;
      const leftSide = rnd() < 0.5;
      const x = leftSide ? R(24, Math.max(58, cosmosW * 0.24)) : R(Math.min(cosmosW - 58, cosmosW * 0.76), cosmosW - 24);
      const y = R(150, Math.max(220, cosmosH - 64));
      const palKey = NEBULA_PALETTE_KEYS[Math.floor(rnd() * NEBULA_PALETTE_KEYS.length)];
      const pCount = 1 + (rnd() < 0.65 ? 1 : 0);
      const planets = Array.from({ length: pCount }, (_, pi) => ({
        dist: 11 + pi * 7 + R(0, 3),
        ang: R(0, Math.PI * 2),
        speed: (pi === 0 ? 1.8 : -1.25) + R(-0.25, 0.25),
        size: R(1.3, 2.2),
        col: pi === 0 ? '#a8d8ff' : '#ffd29a',
      }));
      Object.assign(slot, {
        active: true, stage: 'nebula_knot', age: 0, x, y,
        radius: R(4.2, 6.4), palette: palKey, impactFlash: 0, impactDone: false, planets,
      });
      evoState.stagesSeen.add('nebula_knot');
    }

    function updateEvolution(dt) {
      const dtSec = dt / 1000;
      evoState.bhMass = Math.max(0, evoState.bhMass - dtSec * 0.028);
      if (singFx.phase !== 'divine') return;

      evoState.spawnTimer -= dt;
      if (evoState.spawnTimer <= 0) {
        spawnEvolutionSite();
        evoState.spawnTimer = 2400;
      }

      for (const e of evoPool) {
        if (!e.active) continue;
        e.age += dt;
        e.impactFlash = Math.max(0, e.impactFlash - dtSec * 2.4);
        for (const pl of e.planets) {
          pl.ang = (pl.ang + pl.speed * dtSec) % (Math.PI * 2);
        }
        if (e.stage === 'nebula_knot' && e.age >= 2400) {
          e.stage = 'young_star';
          e.age = 0;
          evoState.stagesSeen.add('young_star');
          evoState.protoplanetsSeen += e.planets.length;
        } else if (e.stage === 'young_star' && e.age >= 3400) {
          e.stage = 'aging_star';
          e.age = 0;
          evoState.stagesSeen.add('aging_star');
        } else if (e.stage === 'aging_star') {
          if (!e.impactDone && e.planets.length >= 2 && e.age >= 1300) {
            e.impactDone = true;
            e.impactFlash = 1;
          }
          if (e.age >= 3000) {
            e.stage = 'remnant_burst';
            e.age = 0;
            evoState.stagesSeen.add('remnant_burst');
            stampEvolutionNebula(e.x, e.y, e.palette);
            evoState.nebulaeBorn += 1;
            spawnLocalWave(e.x, e.y, 130);
          }
        } else if (e.stage === 'remnant_burst' && e.age >= 950) {
          e.active = false;
          e.stage = 'idle';
        }
      }
    }

    // 3 Opening Transition Styles (Supernova, Binary Black Hole Merger, False Vacuum Rift)
    const INTRO_STYLES = ['supernova', 'binary_merger', 'false_vacuum'];
    const introState = {
      style: 'supernova',
      last: null,
      forced: null,
      binarySep: 0,
      binaryAngle: 0,
      gravWavesFired: 0,
      riftOpen: 0,
      parallelCanvas: null,
      parallelClusters: null,
      parallelPalette: null,
      adoptedParallel: false,
      faultPts: [],
    };
    const gravWavesPool = Array.from({ length: 4 }, () => ({
      active: false, x: 0, y: 0, age: 0, dur: 520, maxR: 540,
    }));
    const riftSpillStars = Array.from({ length: 28 }, () => ({
      active: false, x: 0, y: 0, vx: 0, vy: 0, size: 1.5, hue: '220,248,255',
    }));

    function rollIntroStyle() {
      let pick = introState.forced;
      introState.forced = null;
      if (!pick || !INTRO_STYLES.includes(pick)) {
        const pool = introState.last ? INTRO_STYLES.filter(s => s !== introState.last) : INTRO_STYLES;
        pick = pool[Math.floor(Math.random() * pool.length)];
      }
      introState.style = pick;
      introState.last = pick;
      win.dataset.singularityIntro = pick;
      introState.binarySep = pick === 'binary_merger' ? 148 : 0;
      introState.binaryAngle = 0;
      introState.gravWavesFired = 0;
      introState.riftOpen = 0;
      introState.adoptedParallel = false;
      for (const gw of gravWavesPool) gw.active = false;
      for (const stStar of riftSpillStars) stStar.active = false;
      if (pick === 'false_vacuum') {
        const prevPal = nebulaClusters[0]?.palette || null;
        const built = makeDeepCosmos(nextNebulaSeed(), prevPal);
        introState.parallelCanvas = built.canvas;
        introState.parallelClusters = built.clusters;
        introState.parallelPalette = built.clusters[0]?.palette || 'cosmic_cliffs';
        const pts = [];
        for (let i = 0; i <= 8; i++) {
          const u = i / 8;
          const jitter = (i === 0 || i === 8) ? 0 : R(-18, 18);
          pts.push([cosmosW * (0.12 + 0.76 * u) + jitter, cosmosH * (0.04 + 0.92 * u) - jitter * 0.5]);
        }
        introState.faultPts = pts;
        const pCol = NEBULA_PALETTES[introState.parallelPalette]?.star || '220,248,255';
        for (let i = 0; i < riftSpillStars.length; i++) {
          const seg = pts[1 + (i % (pts.length - 2))];
          const ang = R(0, Math.PI * 2);
          const spd = R(44, 145);
          Object.assign(riftSpillStars[i], {
            active: true, x: seg[0], y: seg[1],
            vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd,
            size: R(1.1, 2.5), hue: pCol,
          });
        }
      } else {
        introState.parallelCanvas = null;
        introState.parallelClusters = null;
        introState.parallelPalette = null;
        introState.faultPts = [];
      }
    }

    function spawnGravWave(x, y, maxR) {
      const slot = gravWavesPool.find(w => !w.active) || gravWavesPool[0];
      Object.assign(slot, { active: true, x, y, age: 0, dur: 520, maxR });
      introState.gravWavesFired += 1;
    }

    // 6 Randomly-Selected Energy Flow & Cosmic Cataclysm Modes
    const ENERGY_MODES = ['dark_lightning', 'magma_collision', 'glass_rain', 'quasar_surge', 'dimensional_rift', 'vacuum_decay'];
    const modeState = {
      active: 'dark_lightning',
      last: null,
      boltTimer: 0,
      collisionTimer: 0,
      surgeTimer: 0,
      jetEmitTimer: 0,
      surgePulse: 0,
      surgeEvents: 0,
      riftTimer: 0,
      colPair: { active: false, phase: 'idle', ax: 0, ay: 0, bx: 0, by: 0, cx: 0, cy: 0, t: 0, flash: 0 },
    };
    const vacuumState = {
      phase: 'idle',
      timer: 200,
      x: 240,
      y: 340,
      r: 0,
      maxR: 600,
      age: 0,
      expandDur: 500,
      holdDur: 1650,
      reformDur: 380,
      bubbleCount: 0,
      disintegrated: 0,
      decayCanvas: null,
      decayClusters: null,
      decayPalette: null,
    };
    const decayMotes = Array.from({ length: 48 }, () => ({
      active: false, x: 0, y: 0, vx: 0, vy: 0, age: 0, maxAge: 900, size: 1.8, hue: '148,250,255',
    }));
    const lightningPool = Array.from({ length: 5 }, () => ({
      active: false, age: 0, dur: 200, pts: [], branch: [], hue: '164,218,255',
    }));
    const magmaNodes = Array.from({ length: 42 }, () => ({
      active: false, x: 0, y: 0, prevX: 0, prevY: 0, vx: 0, vy: 0, age: 0, maxAge: 1600, size: 2.2, heat: 1,
    }));
    const glassShards = Array.from({ length: 44 }, () => ({
      x: 0, y: 0, vx: 0, vy: 0, rot: 0, spin: 0, size: 4, aspect: 0.45, hue: '158,236,255', glint: 0,
    }));
    const surgeRings = Array.from({ length: 4 }, () => ({
      active: false, x: 0, y: 0, age: 0, dur: 680, maxR: 520,
    }));
    const jetProjectiles = Array.from({ length: 18 }, () => ({
      active: false, dir: -1, dist: 0, speed: 320, age: 0, maxAge: 460, size: 2.2, lateral: 0,
    }));
    const riftsPool = Array.from({ length: 3 }, () => ({
      active: false, x: 0, y: 0, angle: 0, len: 68, age: 0, dur: 960, segs: [], side: [],
    }));
    const riftShards = Array.from({ length: 24 }, () => ({
      active: false, x: 0, y: 0, prevX: 0, prevY: 0, vx: 0, vy: 0, age: 0, size: 1.5, hue: '255,142,202',
    }));

    function spawnGlassShard(sh, scatter = false) {
      if (scatter) {
        sh.x = R(0, cosmosW);
        sh.y = R(0, cosmosH);
      } else if (rnd() < 0.65) {
        sh.x = R(-20, cosmosW * 0.72);
        sh.y = -12;
      } else {
        sh.x = -12;
        sh.y = R(0, cosmosH * 0.85);
      }
      sh.vx = R(46, 118);
      sh.vy = R(62, 132);
      sh.rot = R(0, Math.PI * 2);
      sh.spin = R(-5.5, 5.5);
      sh.size = R(3.2, 7.2);
      sh.aspect = R(0.32, 0.58);
      sh.hue = rnd() < 0.45 ? '156,238,255' : rnd() < 0.78 ? '210,174,255' : '255,176,214';
      sh.glint = 0;
      return sh;
    }

    function resetEnergyPools() {
      for (const b of lightningPool) b.active = false;
      for (const n of magmaNodes) n.active = false;
      for (const r of surgeRings) r.active = false;
      for (const j of jetProjectiles) j.active = false;
      for (const rf of riftsPool) rf.active = false;
      for (const rs of riftShards) rs.active = false;
      for (const dm of decayMotes) dm.active = false;
      modeState.colPair.active = false;
      modeState.colPair.phase = 'idle';
      modeState.colPair.flash = 0;
      modeState.boltTimer = 10;
      modeState.collisionTimer = 320;
      modeState.surgeTimer = 260;
      modeState.jetEmitTimer = 60;
      modeState.surgePulse = 0;
      modeState.surgeEvents = 0;
      modeState.riftTimer = 140;
      vacuumState.phase = 'idle';
      vacuumState.timer = 460;
      vacuumState.r = 0;
      vacuumState.age = 0;
      vacuumState.bubbleCount = 0;
      vacuumState.disintegrated = 0;
      vacuumState.decayCanvas = null;
      vacuumState.decayClusters = null;
      vacuumState.decayPalette = null;
      win.dataset.vacuumPhase = 'idle';
      win.style.setProperty('--decay-tint', '');
      for (const sh of glassShards) spawnGlassShard(sh, true);
      win.style.setProperty('--surge-glow', '0px');
      win.style.setProperty('--surge-alpha', '0');
    }

    function setEnergyMode(mode) {
      if (!ENERGY_MODES.includes(mode)) return;
      modeState.active = mode;
      modeState.last = mode;
      win.dataset.energyMode = mode;
      resetEnergyPools();
    }

    function rollEnergyMode() {
      const pool = modeState.last ? ENERGY_MODES.filter(m => m !== modeState.last) : ENERGY_MODES;
      const pick = pool[Math.floor(Math.random() * pool.length)];
      setEnergyMode(pick);
    }

    function spawnVoidLightning(bhLocalX, cy) {
      const slot = lightningPool.find(b => !b.active) || lightningPool[0];
      const sw = getSliderWidth();
      const startX = BH_PAD + R(16, Math.max(40, sw * 0.42));
      const endX = bhLocalX - R(6, 12);
      const pts = [];
      const steps = 8;
      for (let i = 0; i <= steps; i++) {
        const u = i / steps;
        const px = startX + (endX - startX) * u;
        const spread = Math.sin(u * Math.PI) * 26;
        const py = cy + (i === steps ? R(-4, 4) : R(-spread, spread));
        pts.push([px, py]);
      }
      const mid = pts[3];
      const branch = [mid, [mid[0] + R(14, 34), mid[1] + R(-22, 22)], [mid[0] + R(30, 56), mid[1] + R(-28, 28)]];
      Object.assign(slot, {
        active: true, age: 0, dur: R(210, 290), pts, branch,
        hue: rnd() < 0.55 ? '176,226,255' : '220,148,255',
      });
    }

    function startProtoplanetCollision() {
      const cx = R(cosmosW * 0.16, cosmosW * 0.54);
      const cy = R(Math.max(195, cosmosH * 0.30), Math.min(cosmosH - 95, cosmosH * 0.66));
      const ang = R(-0.6, 0.6);
      const dist = 54;
      Object.assign(modeState.colPair, {
        active: true, phase: 'approach',
        ax: cx - Math.cos(ang) * dist, ay: cy - Math.sin(ang) * dist,
        bx: cx + Math.cos(ang) * dist, by: cy + Math.sin(ang) * dist,
        cx, cy, t: 0, flash: 0,
      });
    }

    function spawnMagmaRiver(cx, cy, bhX, bhY) {
      const dx = bhX - cx, dy = bhY - cy;
      const dist = Math.max(40, Math.hypot(dx, dy));
      const nx = dx / dist, ny = dy / dist;
      let count = 0;
      for (const n of magmaNodes) {
        if (n.active) continue;
        const spread = R(-0.42, 0.42);
        const ca = Math.cos(spread), sa = Math.sin(spread);
        const dirX = nx * ca - ny * sa, dirY = nx * sa + ny * ca;
        const spd = R(42, 118);
        Object.assign(n, {
          active: true,
          x: cx + R(-8, 8), y: cy + R(-8, 8), prevX: cx, prevY: cy,
          vx: dirX * spd - ny * R(38, 92), vy: dirY * spd + nx * R(38, 92),
          age: count * 14, maxAge: R(1350, 1850), size: R(1.8, 3.6), heat: R(0.65, 1),
        });
        if (++count >= 38) break;
      }
      spawnLocalWave(cx, cy, 210);
    }

    function spawnJetProjectiles(count, speedMin, speedMax, sizeMin, sizeMax) {
      let fired = 0;
      for (const jp of jetProjectiles) {
        if (jp.active) continue;
        Object.assign(jp, {
          active: true,
          dir: fired % 2 === 0 ? -1 : 1,
          dist: R(10, 22),
          speed: R(speedMin, speedMax),
          age: 0,
          maxAge: R(420, 620),
          size: R(sizeMin, sizeMax),
          lateral: R(-3.2, 3.2),
        });
        if (++fired >= count) break;
      }
    }

    function triggerQuasarSurge(bhX, bhY) {
      modeState.surgePulse = 1.0;
      modeState.surgeEvents += 1;
      singFx.flare = Math.min(1.8, singFx.flare + 1.15);
      const rSlot = surgeRings.find(r => !r.active) || surgeRings[0];
      Object.assign(rSlot, { active: true, x: bhX, y: bhY, age: 0, dur: 680, maxR: Math.max(460, cosmosH * 0.72) });
      spawnJetProjectiles(8, 220, 340, 2.2, 3.8);
    }

    function spawnDimensionalRift(bhX, bhY) {
      const slot = riftsPool.find(rf => !rf.active) || riftsPool[0];
      const rx = R(58, Math.max(120, cosmosW - 64));
      const ry = R(135, Math.min(cosmosH - 72, Math.max(260, bhY + 340)));
      const ang = Math.atan2(bhY - ry, bhX - rx) + R(-0.9, 0.9);
      const len = R(58, 96);
      const segs = [];
      for (let i = 0; i <= 6; i++) {
        const u = i / 6 - 0.5;
        const j = i === 0 || i === 6 ? 0 : R(-10, 10);
        segs.push([
          rx + Math.cos(ang) * len * u - Math.sin(ang) * j,
          ry + Math.sin(ang) * len * u + Math.cos(ang) * j,
        ]);
      }
      const m = segs[3];
      const side = [m, [m[0] + R(-24, 24), m[1] + R(-24, 24)], [m[0] + R(-36, 36), m[1] + R(-36, 36)]];
      Object.assign(slot, { active: true, x: rx, y: ry, angle: ang, len, age: 0, dur: 980, segs, side });
      let spawned = 0;
      for (const rs of riftShards) {
        if (rs.active) continue;
        Object.assign(rs, {
          active: true,
          x: rx + R(-16, 16), y: ry + R(-16, 16), prevX: rx, prevY: ry,
          vx: R(-28, 28), vy: R(-28, 28), age: 0, size: R(1.2, 2.3),
          hue: rnd() < 0.5 ? '255,112,188' : '188,136,255',
        });
        if (++spawned >= 7) break;
      }
    }

    function updateEnergyMode(dt, bhX, bhY) {
      const dtSec = dt / 1000;
      const mode = modeState.active;
      modeState.surgePulse = Math.max(0, modeState.surgePulse - dtSec * 1.45);
      win.style.setProperty('--surge-glow', `${(modeState.surgePulse * 24).toFixed(1)}px`);
      win.style.setProperty('--surge-alpha', (modeState.surgePulse * 0.42).toFixed(3));

      for (const b of lightningPool) {
        if (!b.active) continue;
        b.age += dt;
        if (b.age >= b.dur) b.active = false;
      }
      if (mode === 'dark_lightning' && singFx.phase === 'divine') {
        modeState.boltTimer -= dt;
        if (modeState.boltTimer <= 0) {
          const bhLocalX = ((START + SEG * getDisplay()) / W * getSliderWidth()) + BH_PAD;
          spawnVoidLightning(bhLocalX, BH_H / 2);
          if (rnd() < 0.45) spawnVoidLightning(bhLocalX, BH_H / 2);
          modeState.boltTimer = R(105, 175);
          singFx.flare = Math.min(1.5, singFx.flare + 0.16);
        }
      }

      const cp = modeState.colPair;
      if (mode === 'magma_collision' && singFx.phase === 'divine') {
        if (!cp.active) {
          modeState.collisionTimer -= dt;
          if (modeState.collisionTimer <= 0) {
            startProtoplanetCollision();
            modeState.collisionTimer = 3100;
          }
        } else if (cp.phase === 'approach') {
          cp.t += dt;
          const k = clamp(cp.t / 320);
          if (k >= 1) {
            cp.phase = 'flash';
            cp.t = 0;
            cp.flash = 1;
            spawnMagmaRiver(cp.cx, cp.cy, bhX, bhY);
          }
        } else if (cp.phase === 'flash') {
          cp.t += dt;
          cp.flash = Math.max(0, 1 - cp.t / 340);
          if (cp.t >= 340) { cp.active = false; cp.phase = 'idle'; }
        }
      }
      for (const n of magmaNodes) {
        if (!n.active) continue;
        n.age += dt;
        n.prevX = n.x; n.prevY = n.y;
        const dx = bhX - n.x, dy = bhY - n.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 13 || n.age >= n.maxAge) {
          n.active = false;
          singFx.flare = Math.min(1.6, singFx.flare + 0.045);
          feedBlackHole(0.014);
          continue;
        }
        const nx = dx / dist, ny = dy / dist;
        const pull = 190 + 78000 / (dist * dist + 280);
        const swirl = 125 * clamp(dist / 220, 0.2, 1);
        n.vx = n.vx * 0.91 + (nx * pull - ny * swirl) * dtSec * 2.5;
        n.vy = n.vy * 0.91 + (ny * pull + nx * swirl) * dtSec * 2.5;
        n.x += n.vx * dtSec;
        n.y += n.vy * dtSec;
      }

      if (mode === 'glass_rain' && (singFx.phase === 'divine' || singFx.phase === 'supernova')) {
        for (const sh of glassShards) {
          const dx = bhX - sh.x, dy = bhY - sh.y;
          const r2 = dx * dx + dy * dy;
          const r = Math.sqrt(r2);
          if (r < 12 || sh.x > cosmosW + 24 || sh.y > cosmosH + 24) {
            spawnGlassShard(sh, false);
            continue;
          }
          const nx = dx / r, ny = dy / r;
          const pull = 36 + 56000 / (r2 + 480);
          sh.vx = sh.vx * 0.97 + (nx * pull - ny * pull * 0.16) * dtSec * 2.8;
          sh.vy = sh.vy * 0.97 + (ny * pull + nx * pull * 0.16) * dtSec * 2.8;
          sh.x += sh.vx * dtSec;
          sh.y += sh.vy * dtSec;
          sh.rot += sh.spin * dtSec;
          sh.glint = Math.max(0, Math.abs(Math.sin(sh.rot * 2)) - 0.84) / 0.16;
        }
      }

      if (mode === 'quasar_surge' && singFx.phase === 'divine') {
        modeState.surgeTimer -= dt;
        if (modeState.surgeTimer <= 0) {
          triggerQuasarSurge(bhX, bhY);
          modeState.surgeTimer = 2200;
        }
        modeState.jetEmitTimer -= dt;
        if (modeState.jetEmitTimer <= 0) {
          spawnJetProjectiles(2, 185, 290, 1.8, 3.0);
          modeState.jetEmitTimer = 135;
        }
      }
      for (const r of surgeRings) {
        if (!r.active) continue;
        r.age += dt;
        if (r.age >= r.dur) r.active = false;
      }
      for (const jp of jetProjectiles) {
        if (!jp.active) continue;
        jp.age += dt;
        jp.dist += jp.speed * dtSec;
        if (jp.age >= jp.maxAge || jp.dist > 118) jp.active = false;
      }

      if (mode === 'dimensional_rift' && singFx.phase === 'divine') {
        modeState.riftTimer -= dt;
        if (modeState.riftTimer <= 0) {
          spawnDimensionalRift(bhX, bhY);
          modeState.riftTimer = R(580, 900);
        }
      }
      for (const rf of riftsPool) {
        if (!rf.active) continue;
        rf.age += dt;
        if (rf.age >= rf.dur) rf.active = false;
      }
      for (const rs of riftShards) {
        if (!rs.active) continue;
        rs.age += dt;
        rs.prevX = rs.x; rs.prevY = rs.y;
        const dx = bhX - rs.x, dy = bhY - rs.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 12 || rs.age >= 1150) { rs.active = false; feedBlackHole(0.016); continue; }
        const nx = dx / dist, ny = dy / dist;
        const pull = 220 + 52000 / (dist * dist + 240);
        rs.vx = rs.vx * 0.90 + (nx * pull - ny * 72) * dtSec * 2.5;
        rs.vy = rs.vy * 0.90 + (ny * pull + nx * 72) * dtSec * 2.5;
        rs.x += rs.vx * dtSec;
        rs.y += rs.vy * dtSec;
      }

      // Vacuum Decay phase-transition bubble (#2)
      if (mode === 'vacuum_decay' && singFx.phase === 'divine') {
        if (vacuumState.phase === 'idle') {
          vacuumState.timer -= dt;
          if (vacuumState.timer <= 0) {
            const curPal = nebulaClusters[0]?.palette || null;
            const built = makeDeepCosmos(nextNebulaSeed(), curPal);
            vacuumState.decayCanvas = built.canvas;
            vacuumState.decayClusters = built.clusters;
            vacuumState.decayPalette = built.clusters[0]?.palette || 'cosmic_cliffs';
            vacuumState.x = R(cosmosW * 0.22, cosmosW * 0.78);
            vacuumState.y = R(Math.max(180, cosmosH * 0.26), Math.min(cosmosH - 120, cosmosH * 0.68));
            vacuumState.maxR = Math.hypot(cosmosW, cosmosH) + 32;
            vacuumState.r = 2;
            vacuumState.age = 0;
            vacuumState.phase = 'expanding';
            vacuumState.bubbleCount += 1;
            singFx.flare = Math.min(1.6, singFx.flare + 0.65);
          }
        } else if (vacuumState.phase === 'expanding') {
          vacuumState.age += dt;
          const ke = clamp(vacuumState.age / vacuumState.expandDur);
          vacuumState.r = vacuumState.maxR * (1 - (1 - ke) ** 3);
          const pCol = NEBULA_PALETTES[vacuumState.decayPalette]?.star || '184,244,255';
          for (const b of bodiesPool) {
            if (b.state === 'idle' && Math.hypot(b.x - vacuumState.x, b.y - vacuumState.y) <= vacuumState.r + 18) {
              b.state = 'cooldown';
              b.respawnMs = 2300;
              vacuumState.disintegrated += 1;
              let emitted = 0;
              for (const dm of decayMotes) {
                if (dm.active) continue;
                const ang = R(0, Math.PI * 2), spd = R(24, 96);
                Object.assign(dm, {
                  active: true, x: b.x, y: b.y,
                  vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd,
                  age: 0, maxAge: R(680, 1050), size: R(1.2, 2.6), hue: pCol,
                });
                if (++emitted >= 12) break;
              }
            }
          }
          if (ke >= 0.35 && win.dataset.vacuumPhase !== 'shifted') {
            win.dataset.vacuumPhase = 'shifted';
            const tint = NEBULA_PALETTES[vacuumState.decayPalette]?.tint || 'rgba(116,255,232,0.62)';
            win.style.setProperty('--decay-tint', tint);
          }
          if (ke >= 1) {
            vacuumState.phase = 'shifted';
            vacuumState.age = 0;
          }
        } else if (vacuumState.phase === 'shifted') {
          vacuumState.age += dt;
          if (vacuumState.age >= vacuumState.holdDur) {
            vacuumState.phase = 'reforming';
            vacuumState.age = 0;
          }
        } else if (vacuumState.phase === 'reforming') {
          vacuumState.age += dt;
          if (vacuumState.age >= vacuumState.reformDur) {
            vacuumState.phase = 'idle';
            vacuumState.timer = 3800;
            vacuumState.r = 0;
            vacuumState.decayCanvas = null;
            vacuumState.decayClusters = null;
            win.dataset.vacuumPhase = 'idle';
            win.style.setProperty('--decay-tint', '');
            for (const b of bodiesPool) {
              if (b.state === 'cooldown') placeCelestialBody(b, false);
            }
          }
        }
      }
      for (const dm of decayMotes) {
        if (!dm.active) continue;
        dm.age += dt;
        dm.x += dm.vx * dtSec;
        dm.y += dm.vy * dtSec;
        dm.vx *= 0.96;
        dm.vy *= 0.96;
        if (dm.age >= dm.maxAge) dm.active = false;
      }

      // Gravitational wave rings from Binary Merger
      for (const gw of gravWavesPool) {
        if (!gw.active) continue;
        gw.age += dt;
        if (gw.age >= gw.dur) gw.active = false;
      }
      if (introState.style === 'false_vacuum' && (singFx.phase === 'supernova' || singFx.phase === 'hitstop')) {
        for (const stStar of riftSpillStars) {
          if (!stStar.active) continue;
          stStar.x += stStar.vx * dtSec;
          stStar.y += stStar.vy * dtSec;
        }
      }
    }

    function isTypingInField() {
      const el = document.activeElement;
      if (!el || !el.tagName) return false;
      if (el.tagName === 'TEXTAREA') return true;
      if (el.tagName === 'INPUT') {
        const tp = String(el.type || '').toLowerCase();
        return tp !== 'checkbox' && tp !== 'radio' && tp !== 'range' && tp !== 'color' && tp !== 'button';
      }
      return false;
    }
    function canTriggerDestruction() {
      return isSingularity() && isAnimated() && singFx.phase === 'divine'
        && !isDragging() && !cosmosCursor.rangeDragging && !isTypingInField();
    }
    function spawnLocalWave(x, y, maxR = 185) {
      const slot = localWavesPool.find(w => !w.active) || localWavesPool[0];
      Object.assign(slot, { active: true, x, y, age: 0, dur: 420, maxR });
      for (const p of stardustPool) {
        const dx = p.x - x, dy = p.y - y;
        const d = Math.hypot(dx, dy);
        if (d > 1 && d < maxR * 0.85) {
          const push = (1 - d / (maxR * 0.85)) * 68;
          p.vx += (dx / d) * push;
          p.vy += (dy / d) * push;
        }
      }
    }
    function spawnFragments(bodyIdx, cx, cy, count, palette) {
      let spawned = 0;
      for (const f of fragmentsPool) {
        if (f.active) continue;
        const ang = (spawned / count) * Math.PI * 2 + R(-0.22, 0.22);
        const spd = R(38, 112);
        Object.assign(f, {
          active: true, bodyIdx, x: cx, y: cy, prevX: cx, prevY: cy,
          vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd,
          age: 0, maxAge: R(1150, 1520), size: R(1.1, 2.2),
          hue: palette[spawned % palette.length],
        });
        if (++spawned >= count) break;
      }
    }
    function spawnCursorMote(cx, cy, bhX, bhY) {
      const slot = cursorPool.find(m => !m.active);
      if (!slot) return;
      const dx = bhX - cx, dy = bhY - cy;
      const dist = Math.max(12, Math.hypot(dx, dy));
      const nx = dx / dist, ny = dy / dist;
      const pullBoost = clamp(1.35 - dist / 240, 0.35, 1.35);
      Object.assign(slot, {
        active: true, x: cx + R(-3, 3), y: cy + R(-3, 3), prevX: cx, prevY: cy,
        vx: (nx * 36 - ny * 26) * pullBoost + R(-8, 8),
        vy: (ny * 36 + nx * 26) * pullBoost + R(-8, 8),
        age: 0, size: R(0.9, 1.7),
        hue: rnd() < 0.55 ? '255,226,162' : '188,148,255',
      });
    }
    function updateCosmos(dt) {
      const dtSec = dt / 1000;
      const bhX = singFx.thumbWinX, bhY = singFx.thumbWinY;

      // #1 Event Horizon lensing proximity update (always responsive in divine)
      if (cosmosCursor.active && singFx.phase === 'divine' && isSingularity() && isAnimated()) {
        const distCursor = Math.hypot(bhX - cosmosCursor.x, bhY - cosmosCursor.y);
        ehState.target = clamp(1 - (distCursor - 24) / 135, 0, 1);
      } else {
        ehState.target = 0;
      }
      ehState.factor += (ehState.target - ehState.factor) * (1 - Math.exp(-dt / 85));
      if (ehState.factor < 0.008 && ehState.target === 0) ehState.factor = 0;

      if (Array.isArray(buttons) && buttons.length >= 7) {
        if (ehState.factor > 0.02 && !reducedMotion() && isSingularity() && singFx.phase === 'divine') {
          let warped = 0;
          const weights = [0, 0, 0, 0, 0.35, 0.68, 1.0];
          for (let i = 4; i < buttons.length; i++) {
            const btn = buttons[i];
            if (!btn || !btn.style) continue;
            const w = (weights[i] || 0) * ehState.factor;
            if (w > 0.04) {
              const dy = (-3.2 * w).toFixed(2);
              const skew = (-3.6 * w).toFixed(2);
              const sc = (1 + 0.035 * w).toFixed(3);
              btn.style.transform = `translateY(${dy}px) skewX(${skew}deg) scale(${sc})`;
              warped += 1;
            } else {
              btn.style.transform = '';
            }
          }
          ehState.warpedLabels = warped;
        } else {
          clearLabelWarps();
        }
      }

      // #4 Time Reversal state machine: freeze (0..240ms) -> rewind (240..1480ms) -> resume (1480..1750ms)
      if (trState.phase !== 'off') {
        trState.timer += dt;
        if (trState.phase === 'freeze') {
          if (trState.timer >= 240) trState.phase = 'rewind';
          return; // All cosmic particles stay completely frozen!
        }
        if (trState.phase === 'rewind') {
          const kRev = clamp((trState.timer - 240) / 1240);
          for (const mb of miniBhPool) {
            if (mb.active) mb.active = false;
          }
          for (const h of trState.history) {
            const b = bodiesPool[h.bodyIdx];
            if (b) {
              b.x = h.x;
              b.y = h.y;
              b.fadeIn = easeOutCubic(kRev);
            }
          }
          if (trState.timer >= 1480) {
            trState.phase = 'resume';
            win.dataset.timeReversal = 'off';
            if (vacuumState.phase !== 'idle') {
              vacuumState.phase = 'idle';
              vacuumState.timer = 1800;
              vacuumState.r = 0;
              vacuumState.decayCanvas = null;
              vacuumState.decayClusters = null;
              win.dataset.vacuumPhase = 'idle';
              win.style.setProperty('--decay-tint', '');
            }
            for (const b of bodiesPool) {
              if (b.state !== 'idle') {
                b.state = 'idle';
                b.timer = 0;
                b.respawnMs = 0;
                b.fadeIn = 1;
              }
            }
            for (const f of fragmentsPool) f.active = false;
            for (const w of localWavesPool) w.active = false;
            for (const rf of rewindFrags) rf.active = false;
            for (const rw of reverseWaves) rw.active = false;
          }
          return;
        }
        if (trState.phase === 'resume') {
          if (trState.timer >= 1750) {
            trState.phase = 'off';
            trState.timer = 0;
            trState.destructionCount = 0;
            trState.history = [];
            win.dataset.timeReversal = 'off';
          }
        }
      }

      cosmosCursor.nebulaDrift = (cosmosCursor.nebulaDrift + dtSec * 3.8) % NEB_W;
      updateEnergyMode(dt, bhX, bhY);
      updateEvolution(dt);

      // Update Hypernova twin beams & temporary Mini Black Holes (#6)
      for (const hb of hyperBeamsPool) {
        if (!hb.active) continue;
        hb.age += dt;
        if (hb.age >= hb.dur) hb.active = false;
      }
      for (const mb of miniBhPool) {
        if (!mb.active) continue;
        mb.age += dt;
        mb.angle = (mb.angle + dtSec * 5.2) % (Math.PI * 2);
        if (mb.age >= mb.dur) {
          mb.active = false;
          spawnLocalWave(mb.x, mb.y, 120);
        }
      }

      for (const p of stardustPool) {
        const dx = bhX - p.x, dy = bhY - p.y;
        const r2 = dx * dx + dy * dy;
        const r = Math.sqrt(r2);
        if (r < 11) {
          spawnStardust(p, false);
          feedBlackHole(0.002);
          continue;
        }
        let ax = 0, ay = 0;
        for (const mb of miniBhPool) {
          if (!mb.active) continue;
          const mdx = mb.x - p.x, mdy = mb.y - p.y;
          const mr2 = mdx * mdx + mdy * mdy;
          const mr = Math.sqrt(mr2);
          if (mr < 9) { spawnStardust(p, false); ax = NaN; break; }
          if (mr < 160) {
            const mGrav = 26000 / (mr2 + 240);
            ax += (mdx / mr * mGrav - mdy / mr * mGrav * 0.45);
            ay += (mdy / mr * mGrav + mdx / mr * mGrav * 0.45);
          }
        }
        if (Number.isNaN(ax)) continue;
        const nx = dx / r, ny = dy / r;
        const grav = 16 + 42000 / (r2 + 520);
        p.vx = p.vx * 0.965 + (nx * grav - ny * grav * 0.22 + ax) * dtSec * 3.4;
        p.vy = p.vy * 0.965 + (ny * grav + nx * grav * 0.22 + ay) * dtSec * 3.4;
        p.x += p.vx * dtSec;
        p.y += p.vy * dtSec;
        if (p.x < -30 || p.x > cosmosW + 30 || p.y < -30 || p.y > cosmosH + 30) spawnStardust(p, false);
      }

      for (const w of localWavesPool) {
        if (!w.active) continue;
        w.age += dt;
        if (w.age >= w.dur) w.active = false;
      }

      for (const b of bodiesPool) {
        b.phaseAngle = (b.phaseAngle + dtSec * 1.15) % (Math.PI * 2);
        if (b.state === 'idle') {
          b.fadeIn = Math.min(1, b.fadeIn + dtSec * 1.1);
          b.x += b.vx * dtSec;
          b.y += b.vy * dtSec;
          const lane = BODY_LANES[b.idx % BODY_LANES.length];
          const { lx0, lx1, yLo, yHi } = bodyLaneBounds(lane);
          if (b.x < lx0) { b.x = lx0; b.vx = Math.abs(b.vx); }
          else if (b.x > lx1) { b.x = lx1; b.vx = -Math.abs(b.vx); }
          if (b.y < yLo) { b.y = yLo; b.vy = Math.abs(b.vy); }
          else if (b.y > yHi) { b.y = yHi; b.vy = -Math.abs(b.vy); }
        } else if (b.state === 'crack') {
          b.timer += dt;
          if (b.timer >= 100) {
            b.state = 'shatter';
            b.moonShattered = false;
            const pal = b.type === 'ice_giant'
              ? ['145,215,255', '188,145,255', '255,236,185']
              : ['255,156,72', '255,224,142', '196,125,255'];
            spawnFragments(b.idx, b.x, b.y, b.type === 'binary_system' ? 16 : 26, pal);
            spawnLocalWave(b.x, b.y, 185);
            recordBodyDestruction(b, pal[0]);
          }
        } else if (b.state === 'hyper_collapse') {
          b.timer += dt;
          if (b.timer >= 240) {
            b.state = 'hyper_burst';
            b.timer = 0;
            const pal = ['255,126,178', '156,232,255', '255,236,176'];
            spawnHyperBeam(b.x, b.y);
            spawnLocalWave(b.x, b.y, 175);
            spawnLocalWave(b.x, b.y, 255);
            spawnLocalWave(b.x, b.y, 335);
            spawnFragments(b.idx, b.x, b.y, 24, pal);
            stampNebulaRemnant(b.x, b.y, b.type === 'red_dwarf' ? 'carina_crimson' : 'amethyst_gold');
            singFx.flare = Math.min(1.8, singFx.flare + 0.9);
            recordBodyDestruction(b, pal[0]);
          }
        } else if (b.state === 'hyper_burst') {
          b.timer += dt;
          if (b.timer >= 480) {
            spawnMiniBlackHole(b.x, b.y);
            b.state = 'cooldown';
            b.respawnMs = 7200;
          }
        } else if (b.state === 'shatter') {
          b.timer += dt;
          if (b.type === 'binary_system' && !b.moonShattered && b.timer >= 190) {
            b.moonShattered = true;
            const mx = b.x + Math.cos(b.phaseAngle) * 14, my = b.y + Math.sin(b.phaseAngle) * 8;
            spawnFragments(b.idx, mx, my, 12, ['255,205,118', '175,132,255', '255,120,66']);
            spawnLocalWave(mx, my, 150);
          }
          if (b.timer >= 400) b.state = 'absorb';
        } else if (b.state === 'absorb') {
          b.timer += dt;
          const remaining = fragmentsPool.some(f => f.active && f.bodyIdx === b.idx);
          if (!remaining) {
            b.state = 'cooldown';
            b.respawnMs = 6400 + (b.idx % 3) * 700;
          }
        } else if (b.state === 'cooldown') {
          b.respawnMs -= dt;
          if (b.respawnMs <= 0) placeCelestialBody(b, false);
        }
      }

      for (const f of fragmentsPool) {
        if (!f.active) continue;
        f.age += dt;
        f.prevX = f.x; f.prevY = f.y;
        const dx = bhX - f.x, dy = bhY - f.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 13 || f.age >= f.maxAge) {
          f.active = false;
          singFx.flare = Math.min(1.4, singFx.flare + 0.055);
          feedBlackHole(0.025);
          continue;
        }
        const nx = dx / dist, ny = dy / dist;
        if (f.age < 150) {
          f.vx *= 0.96;
          f.vy *= 0.96;
        } else {
          const kPull = clamp((f.age - 150) / 850);
          const pull = 160 + 980 * kPull * kPull + 55000 / (dist * dist + 240);
          const swirl = (1 - kPull * 0.72) * 140;
          f.vx = f.vx * 0.90 + (nx * pull - ny * swirl) * dtSec * 2.6;
          f.vy = f.vy * 0.90 + (ny * pull + nx * swirl) * dtSec * 2.6;
        }
        f.x += f.vx * dtSec;
        f.y += f.vy * dtSec;
      }

      for (const m of cursorPool) {
        if (!m.active) continue;
        m.age += dt;
        m.prevX = m.x; m.prevY = m.y;
        const dx = bhX - m.x, dy = bhY - m.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 10 || m.age >= 920) {
          m.active = false;
          continue;
        }
        const nx = dx / dist, ny = dy / dist;
        const pull = 190 + 48000 / (dist * dist + 220);
        m.vx = m.vx * 0.91 + (nx * pull - ny * 85) * dtSec * 2.4;
        m.vy = m.vy * 0.91 + (ny * pull + nx * 85) * dtSec * 2.4;
        m.x += m.vx * dtSec;
        m.y += m.vy * dtSec;
      }
    }

    function renderCosmos() {
      cosG.clearRect(0, 0, cosmosW, cosmosH);
      if (!deepCosmosCanvas) regenerateNebula();
      const bg = deepCosmosCanvas;
      const ox = cosmosCursor.nebulaDrift;
      for (let dy = 0; dy < cosmosH; dy += NEB_H) {
        cosG.drawImage(bg, -ox, dy, NEB_W, NEB_H);
        cosG.drawImage(bg, NEB_W - ox, dy, NEB_W, NEB_H);
      }

      const bhX = singFx.thumbWinX, bhY = singFx.thumbWinY;

      // False Vacuum Parallel Universe Portal Rift (#5) during intro
      if (introState.style === 'false_vacuum' && introState.parallelCanvas && introState.riftOpen > 0.01 && singFx.phase !== 'divine') {
        const pts = introState.faultPts;
        if (pts.length >= 2) {
          const halfW = introState.riftOpen * Math.max(cosmosW, cosmosH) * 0.78;
          const pBg = introState.parallelCanvas;
          cosG.save();
          cosG.beginPath();
          for (let i = 0; i < pts.length; i++) {
            const px = pts[i][0] - halfW * 0.85, py = pts[i][1] + halfW * 0.55;
            if (i === 0) cosG.moveTo(px, py); else cosG.lineTo(px, py);
          }
          for (let i = pts.length - 1; i >= 0; i--) {
            const px = pts[i][0] + halfW * 0.85, py = pts[i][1] - halfW * 0.55;
            cosG.lineTo(px, py);
          }
          cosG.closePath();
          if (typeof cosG.clip === 'function') cosG.clip();
          for (let dy = 0; dy < cosmosH; dy += NEB_H) {
            cosG.drawImage(pBg, -ox, dy, NEB_W, NEB_H);
            cosG.drawImage(pBg, NEB_W - ox, dy, NEB_W, NEB_H);
          }
          cosG.restore();

          // Glowing distorted rift edges + spilling stars from parallel dimension
          cosG.save();
          cosG.lineCap = 'round';
          for (const side of [-1, 1]) {
            cosG.strokeStyle = 'rgba(136,240,255,0.82)';
            cosG.lineWidth = 4.2;
            cosG.beginPath();
            for (let i = 0; i < pts.length; i++) {
              const px = pts[i][0] + side * halfW * 0.85;
              const py = pts[i][1] - side * halfW * 0.55;
              if (i === 0) cosG.moveTo(px, py); else cosG.lineTo(px, py);
            }
            cosG.stroke();
            cosG.strokeStyle = 'rgba(255,244,255,0.95)';
            cosG.lineWidth = 1.6;
            cosG.stroke();
          }
          for (const stStar of riftSpillStars) {
            if (!stStar.active) continue;
            cosG.fillStyle = `rgba(${stStar.hue},0.92)`;
            cosG.beginPath();
            cosG.arc(stStar.x, stStar.y, stStar.size, 0, Math.PI * 2);
            cosG.fill();
          }
          cosG.restore();
        }
      }

      // Vacuum Decay Expanding Phase-Transition Bubble (#2)
      if ((vacuumState.phase === 'expanding' || vacuumState.phase === 'shifted' || vacuumState.phase === 'reforming') && vacuumState.decayCanvas) {
        const dBg = vacuumState.decayCanvas;
        cosG.save();
        if (vacuumState.phase === 'expanding') {
          cosG.beginPath();
          cosG.arc(vacuumState.x, vacuumState.y, Math.max(2, vacuumState.r), 0, Math.PI * 2);
          if (typeof cosG.clip === 'function') cosG.clip();
        } else if (vacuumState.phase === 'reforming') {
          cosG.globalAlpha = clamp(1 - vacuumState.age / vacuumState.reformDur);
        }
        for (let dy = 0; dy < cosmosH; dy += NEB_H) {
          cosG.drawImage(dBg, -ox, dy, NEB_W, NEB_H);
          cosG.drawImage(dBg, NEB_W - ox, dy, NEB_W, NEB_H);
        }
        cosG.restore();

        if (vacuumState.phase === 'expanding') {
          const ke = clamp(vacuumState.age / vacuumState.expandDur);
          cosG.save();
          cosG.strokeStyle = `rgba(116,255,232,${(0.95 * (1 - ke * 0.35)).toFixed(2)})`;
          cosG.lineWidth = 5.5 * (1 - ke * 0.45);
          cosG.beginPath();
          cosG.arc(vacuumState.x, vacuumState.y, Math.max(2, vacuumState.r), 0, Math.PI * 2);
          cosG.stroke();
          cosG.strokeStyle = `rgba(255,112,216,${(0.75 * (1 - ke * 0.35)).toFixed(2)})`;
          cosG.lineWidth = 2.4;
          cosG.beginPath();
          cosG.arc(vacuumState.x, vacuumState.y, Math.max(1, vacuumState.r - 5), 0, Math.PI * 2);
          cosG.stroke();
          cosG.restore();
        }
      }
      for (const dm of decayMotes) {
        if (!dm.active) continue;
        const a = clamp(1 - dm.age / dm.maxAge);
        cosG.fillStyle = `rgba(${dm.hue},${(a * 0.92).toFixed(2)})`;
        cosG.beginPath();
        cosG.arc(dm.x, dm.y, dm.size * (0.4 + 0.6 * a), 0, Math.PI * 2);
        cosG.fill();
      }

      // Binary Black Hole Merger Gravitational Wave Rings (#3)
      for (const gw of gravWavesPool) {
        if (!gw.active) continue;
        const k = clamp(gw.age / gw.dur);
        const rad = 18 + (gw.maxR - 18) * easeOutCubic(k);
        cosG.save();
        cosG.strokeStyle = `rgba(210,192,255,${((1 - k) * 0.72).toFixed(3)})`;
        cosG.lineWidth = 3.8 * (1 - k * 0.65);
        cosG.beginPath();
        cosG.ellipse(gw.x, gw.y, rad, rad * 0.88, singFx.diskAngle * 0.3, 0, Math.PI * 2);
        cosG.stroke();
        cosG.strokeStyle = `rgba(255,236,196,${((1 - k) * 0.52).toFixed(3)})`;
        cosG.lineWidth = 1.4;
        cosG.beginPath();
        cosG.ellipse(gw.x, gw.y, rad * 0.93, rad * 0.82, singFx.diskAngle * 0.3, 0, Math.PI * 2);
        cosG.stroke();
        cosG.restore();
      }

      for (const r of surgeRings) {
        if (!r.active) continue;
        const kr = clamp(r.age / r.dur);
        const rad = 16 + (r.maxR - 16) * easeOutCubic(kr);
        cosG.save();
        cosG.strokeStyle = `rgba(148,220,255,${((1 - kr) * 0.65).toFixed(3)})`;
        cosG.lineWidth = 3.2 * (1 - kr * 0.65);
        cosG.beginPath();
        cosG.arc(r.x, r.y, rad, 0, Math.PI * 2);
        cosG.stroke();
        cosG.strokeStyle = `rgba(194,118,255,${((1 - kr) * 0.48).toFixed(3)})`;
        cosG.lineWidth = 1.6;
        cosG.beginPath();
        cosG.arc(r.x, r.y, rad * 0.92, 0, Math.PI * 2);
        cosG.stroke();
        cosG.restore();
      }

      const cp = modeState.colPair;
      if (cp.active) {
        if (cp.phase === 'approach') {
          const k = clamp(cp.t / 320);
          const ax = cp.ax + (cp.cx - cp.ax) * k, ay = cp.ay + (cp.cy - cp.ay) * k;
          const bx = cp.bx + (cp.cx - cp.bx) * k, by = cp.by + (cp.cy - cp.by) * k;
          for (const [px, py, col] of [[ax, ay, '#ff8e42'], [bx, by, '#ff4d6d']]) {
            const pg = cosG.createRadialGradient(px, py, 1, px, py, 12);
            pg.addColorStop(0, '#fff5d6');
            pg.addColorStop(0.45, col);
            pg.addColorStop(1, 'rgba(255,80,30,0)');
            cosG.fillStyle = pg;
            cosG.beginPath();
            cosG.arc(px, py, 12, 0, Math.PI * 2);
            cosG.fill();
          }
        } else if (cp.flash > 0.01) {
          const fg = cosG.createRadialGradient(cp.cx, cp.cy, 2, cp.cx, cp.cy, 58 * (1.2 - cp.flash * 0.4));
          fg.addColorStop(0, `rgba(255,252,235,${(cp.flash * 0.95).toFixed(2)})`);
          fg.addColorStop(0.35, `rgba(255,156,58,${(cp.flash * 0.72).toFixed(2)})`);
          fg.addColorStop(1, 'rgba(255,58,20,0)');
          cosG.fillStyle = fg;
          cosG.beginPath();
          cosG.arc(cp.cx, cp.cy, 58, 0, Math.PI * 2);
          cosG.fill();
        }
      }
      for (const n of magmaNodes) {
        if (!n.active) continue;
        const dx = n.x - n.prevX, dy = n.y - n.prevY;
        const tx = n.x - dx * 4.2, ty = n.y - dy * 4.2;
        const mg = cosG.createLinearGradient(tx, ty, n.x, n.y);
        mg.addColorStop(0, 'rgba(255,42,0,0)');
        mg.addColorStop(0.55, `rgba(255,126,38,${(0.75 * n.heat).toFixed(2)})`);
        mg.addColorStop(1, 'rgba(255,244,196,0.96)');
        cosG.strokeStyle = mg;
        cosG.lineWidth = n.size;
        cosG.lineCap = 'round';
        cosG.beginPath();
        cosG.moveTo(tx, ty);
        cosG.lineTo(n.x, n.y);
        cosG.stroke();
      }

      if (modeState.active === 'glass_rain') {
        for (const sh of glassShards) {
          cosG.save();
          cosG.translate(sh.x, sh.y);
          cosG.rotate(sh.rot);
          const s = sh.size, a = sh.size * sh.aspect;
          cosG.fillStyle = `rgba(${sh.hue},${(0.28 + sh.glint * 0.62).toFixed(2)})`;
          cosG.strokeStyle = `rgba(240,252,255,${(0.45 + sh.glint * 0.55).toFixed(2)})`;
          cosG.lineWidth = 0.85;
          cosG.beginPath();
          cosG.moveTo(-s, 0);
          cosG.lineTo(0, -a);
          cosG.lineTo(s, a * 0.25);
          cosG.lineTo(-s * 0.25, a);
          cosG.closePath();
          cosG.fill();
          cosG.stroke();
          if (sh.glint > 0.12) {
            const gl = sh.size * (1.2 + sh.glint * 1.4);
            cosG.strokeStyle = `rgba(255,255,255,${(sh.glint * 0.92).toFixed(2)})`;
            cosG.lineWidth = 0.9;
            cosG.beginPath();
            cosG.moveTo(-gl, 0); cosG.lineTo(gl, 0);
            cosG.moveTo(0, -gl); cosG.lineTo(0, gl);
            cosG.stroke();
          }
          cosG.restore();
        }
      }

      for (const rf of riftsPool) {
        if (!rf.active || rf.segs.length < 2) continue;
        const kOpen = rf.age < 180 ? easeOutCubic(rf.age / 180) : clamp(1 - (rf.age - 180) / (rf.dur - 180));
        if (kOpen <= 0.01) continue;
        cosG.save();
        cosG.lineCap = 'round';
        cosG.lineJoin = 'round';
        cosG.strokeStyle = `rgba(182,84,255,${(kOpen * 0.55).toFixed(2)})`;
        cosG.lineWidth = 7.5 * kOpen;
        cosG.beginPath();
        cosG.moveTo(rf.segs[0][0], rf.segs[0][1]);
        for (let i = 1; i < rf.segs.length; i++) cosG.lineTo(rf.segs[i][0], rf.segs[i][1]);
        cosG.stroke();
        cosG.strokeStyle = `rgba(255,104,172,${(kOpen * 0.85).toFixed(2)})`;
        cosG.lineWidth = 3.2 * kOpen;
        cosG.stroke();
        cosG.strokeStyle = `rgba(255,250,255,${(kOpen * 0.96).toFixed(2)})`;
        cosG.lineWidth = 1.25 * kOpen;
        cosG.stroke();
        if (rf.side.length >= 2) {
          cosG.strokeStyle = `rgba(218,162,255,${(kOpen * 0.72).toFixed(2)})`;
          cosG.lineWidth = 1.4 * kOpen;
          cosG.beginPath();
          cosG.moveTo(rf.side[0][0], rf.side[0][1]);
          for (let i = 1; i < rf.side.length; i++) cosG.lineTo(rf.side[i][0], rf.side[i][1]);
          cosG.stroke();
        }
        cosG.restore();
      }
      for (const rs of riftShards) {
        if (!rs.active) continue;
        const tx = rs.x - (rs.x - rs.prevX) * 2.8, ty = rs.y - (rs.y - rs.prevY) * 2.8;
        cosG.strokeStyle = `rgba(${rs.hue},0.85)`;
        cosG.lineWidth = rs.size;
        cosG.beginPath();
        cosG.moveTo(tx, ty);
        cosG.lineTo(rs.x, rs.y);
        cosG.stroke();
      }

      for (const w of localWavesPool) {
        if (!w.active) continue;
        const kw = clamp(w.age / w.dur);
        const r = 8 + (w.maxR - 8) * easeOutCubic(kw);
        cosG.strokeStyle = `rgba(225,196,255,${((1 - kw) * 0.36).toFixed(3)})`;
        cosG.lineWidth = 1.4 * (1 - kw * 0.5);
        cosG.beginPath();
        cosG.arc(w.x, w.y, r, 0, Math.PI * 2);
        cosG.stroke();
      }

      // #7 Cosmic Evolution: Dust Accretion -> Young Star & Protoplanets -> Aging Giant -> Nebula Birth
      for (const e of evoPool) {
        if (!e.active) continue;
        const pal = NEBULA_PALETTES[e.palette] || NEBULA_PALETTES.celestial_rift;
        cosG.save();
        if (e.stage === 'nebula_knot') {
          const k = clamp(e.age / 2400);
          const rad = 26 * (1 - k * 0.65) + 5;
          const kg = cosG.createRadialGradient(e.x, e.y, 1, e.x, e.y, rad);
          kg.addColorStop(0, `rgba(${pal.bright},${(0.18 + 0.55 * k).toFixed(2)})`);
          kg.addColorStop(0.55, `rgba(${pal.mid},${(0.12 + 0.25 * k).toFixed(2)})`);
          kg.addColorStop(1, `rgba(${pal.deep},0)`);
          cosG.fillStyle = kg;
          cosG.beginPath();
          cosG.arc(e.x, e.y, rad, 0, Math.PI * 2);
          cosG.fill();
        } else if (e.stage === 'young_star' || e.stage === 'aging_star') {
          const aging = e.stage === 'aging_star';
          const k = clamp(e.age / (aging ? 3000 : 3400));
          const starR = aging ? e.radius * (1.0 + 0.65 * k) : e.radius * (0.75 + 0.25 * k);
          const halo = cosG.createRadialGradient(e.x, e.y, 1, e.x, e.y, starR * 2.8);
          halo.addColorStop(0, aging ? 'rgba(255,220,165,0.92)' : 'rgba(240,250,255,0.94)');
          halo.addColorStop(0.42, aging ? 'rgba(255,96,68,0.52)' : `rgba(${pal.bright},0.48)`);
          halo.addColorStop(1, 'rgba(140,60,180,0)');
          cosG.fillStyle = halo;
          cosG.beginPath();
          cosG.arc(e.x, e.y, starR * 2.8, 0, Math.PI * 2);
          cosG.fill();
          cosG.fillStyle = aging ? '#ffaa78' : '#eef8ff';
          cosG.beginPath();
          cosG.arc(e.x, e.y, starR * 0.62, 0, Math.PI * 2);
          cosG.fill();
          // Orbiting baby protoplanets
          for (const pl of e.planets) {
            const px = e.x + Math.cos(pl.ang) * pl.dist;
            const py = e.y + Math.sin(pl.ang) * pl.dist * 0.62;
            cosG.fillStyle = pl.col;
            cosG.beginPath();
            cosG.arc(px, py, pl.size, 0, Math.PI * 2);
            cosG.fill();
          }
          if (e.impactFlash > 0.02) {
            cosG.fillStyle = `rgba(255,244,196,${(e.impactFlash * 0.85).toFixed(2)})`;
            cosG.beginPath();
            cosG.arc(e.x + 12, e.y, 12 * e.impactFlash, 0, Math.PI * 2);
            cosG.fill();
          }
        } else if (e.stage === 'remnant_burst') {
          const kb = clamp(e.age / 950);
          const rad = 10 + 46 * easeOutCubic(kb);
          cosG.strokeStyle = `rgba(${pal.bright},${((1 - kb) * 0.65).toFixed(2)})`;
          cosG.lineWidth = 2.6 * (1 - kb * 0.5);
          cosG.beginPath();
          cosG.arc(e.x, e.y, rad, 0, Math.PI * 2);
          cosG.stroke();
        }
        cosG.restore();
      }

      // #1 Event Horizon: Einstein Lensing Arcs & Refractive Halo around Black Hole
      ehState.lensedArcs = 0;
      if (ehState.factor > 0.02 && singFx.phase === 'divine') {
        const f = ehState.factor;
        cosG.save();
        // Refractive gravitational lensing halo
        const lensR = 34 + 34 * f;
        const lg = cosG.createRadialGradient(bhX, bhY, 12, bhX, bhY, lensR);
        lg.addColorStop(0, 'rgba(182,216,255,0)');
        lg.addColorStop(0.58, `rgba(176,222,255,${(0.28 * f).toFixed(3)})`);
        lg.addColorStop(0.82, `rgba(255,218,162,${(0.22 * f).toFixed(3)})`);
        lg.addColorStop(1, 'rgba(164,116,255,0)');
        cosG.fillStyle = lg;
        cosG.beginPath();
        cosG.arc(bhX, bhY, lensR, 0, Math.PI * 2);
        cosG.fill();

        // Background stars stretching into tangential Einstein arcs
        cosG.lineCap = 'round';
        for (const ls of LENSED_STARS) {
          const sx = bhX + ls.dx, sy = bhY + ls.dy;
          const dist = Math.hypot(ls.dx, ls.dy);
          if (dist < 14 || dist > 155) continue;
          const proximity = clamp(1 - (dist - 18) / 137);
          const arcSpan = (0.14 + 0.58 * proximity) * f;
          if (arcSpan < 0.04) continue;
          const ang = Math.atan2(ls.dy, ls.dx);
          const bentR = dist + proximity * 11 * f;
          cosG.strokeStyle = `rgba(${ls.hue},${(0.28 + 0.62 * proximity * f).toFixed(2)})`;
          cosG.lineWidth = ls.size * (0.85 + 0.55 * proximity);
          cosG.beginPath();
          cosG.arc(bhX, bhY, bentR, ang - arcSpan, ang + arcSpan);
          cosG.stroke();
          ehState.lensedArcs += 1;
        }
        cosG.restore();
      }

      // #6 Hypernova Twin Relativistic Beams & Temporary Mini Black Holes
      for (const hb of hyperBeamsPool) {
        if (!hb.active) continue;
        const kh = clamp(hb.age / hb.dur);
        const alpha = (1 - kh) ** 0.8;
        cosG.save();
        cosG.translate(hb.x, hb.y);
        cosG.rotate(hb.angle);
        const bw = (18 * (1 - kh * 0.65));
        const bgBeam = cosG.createLinearGradient(0, -hb.len * 0.5, 0, hb.len * 0.5);
        bgBeam.addColorStop(0, 'rgba(146,196,255,0)');
        bgBeam.addColorStop(0.35, `rgba(146,220,255,${(alpha * 0.72).toFixed(2)})`);
        bgBeam.addColorStop(0.5, `rgba(255,248,255,${(alpha * 0.96).toFixed(2)})`);
        bgBeam.addColorStop(0.65, `rgba(255,118,186,${(alpha * 0.72).toFixed(2)})`);
        bgBeam.addColorStop(1, 'rgba(182,92,255,0)');
        cosG.fillStyle = bgBeam;
        cosG.fillRect(-bw * 0.5, -hb.len * 0.5, bw, hb.len);
        cosG.fillStyle = `rgba(255,255,255,${(alpha * 0.95).toFixed(2)})`;
        cosG.fillRect(-bw * 0.16, -hb.len * 0.5, bw * 0.32, hb.len);
        cosG.restore();
      }
      for (const mb of miniBhPool) {
        if (!mb.active) continue;
        const km = clamp(mb.age / mb.dur);
        const fade = km < 0.12 ? km / 0.12 : km > 0.85 ? (1 - km) / 0.15 : 1;
        cosG.save();
        cosG.globalAlpha = clamp(fade);
        const mg = cosG.createRadialGradient(mb.x, mb.y, 4, mb.x, mb.y, mb.radius * 2.4);
        mg.addColorStop(0, 'rgba(0,0,0,1)');
        mg.addColorStop(0.38, 'rgba(255,228,250,0.92)');
        mg.addColorStop(0.65, 'rgba(156,112,255,0.52)');
        mg.addColorStop(1, 'rgba(92,164,255,0)');
        cosG.fillStyle = mg;
        cosG.beginPath();
        cosG.arc(mb.x, mb.y, mb.radius * 2.4, 0, Math.PI * 2);
        cosG.fill();
        cosG.translate(mb.x, mb.y);
        cosG.rotate(mb.angle);
        cosG.strokeStyle = 'rgba(176,226,255,0.78)';
        cosG.lineWidth = 1.4;
        cosG.beginPath();
        cosG.ellipse(0, 0, mb.radius * 1.9, mb.radius * 0.65, 0, 0, Math.PI * 2);
        cosG.stroke();
        cosG.fillStyle = '#000000';
        cosG.beginPath();
        cosG.arc(0, 0, 5.4, 0, Math.PI * 2);
        cosG.fill();
        cosG.restore();
      }

      // #4 Time Reversal: Rewind Fragments ejecting out of BH & Contracting Reverse Shockwaves
      if (trState.phase === 'rewind') {
        const elapsedRev = trState.timer - 240;
        for (const rw of reverseWaves) {
          if (!rw.active || elapsedRev < rw.delay) continue;
          const kw = clamp((elapsedRev - rw.delay) / 1100);
          const rad = Math.max(4, rw.maxR * (1 - easeOutCubic(kw)));
          cosG.strokeStyle = `rgba(220,242,255,${(0.22 + 0.52 * kw).toFixed(3)})`;
          cosG.lineWidth = 1.6 + kw * 1.4;
          cosG.beginPath();
          cosG.arc(rw.x, rw.y, rad, 0, Math.PI * 2);
          cosG.stroke();
        }
        for (const rf of rewindFrags) {
          if (!rf.active) continue;
          const u = clamp((elapsedRev - rf.delay) / 1020);
          const uPrev = Math.max(0, u - 0.08);
          const bez = (t, a, c, b) => (1 - t) * (1 - t) * a + 2 * (1 - t) * t * c + t * t * b;
          const px = bez(u, rf.startX, rf.ctrlX, rf.targetX);
          const py = bez(u, rf.startY, rf.ctrlY, rf.targetY);
          const tx = bez(uPrev, rf.startX, rf.ctrlX, rf.targetX);
          const ty = bez(uPrev, rf.startY, rf.ctrlY, rf.targetY);
          cosG.strokeStyle = `rgba(${rf.hue},0.88)`;
          cosG.lineWidth = rf.size;
          cosG.beginPath();
          cosG.moveTo(tx, ty);
          cosG.lineTo(px, py);
          cosG.stroke();
        }
      }

      for (const b of bodiesPool) {
        if (b.state !== 'idle' && b.state !== 'crack' && b.state !== 'hyper_collapse' && !(trState.phase === 'rewind' && b.fadeIn > 0.05)) continue;
        const cracking = b.state === 'crack';
        const collapsing = b.state === 'hyper_collapse';
        const ck = cracking ? clamp(b.timer / 100) : collapsing ? clamp(b.timer / 240) : 0;
        const jx = (cracking || collapsing) ? Math.sin(b.timer * (collapsing ? 3.2 : 1.9)) * (collapsing ? 2.8 : 1.6) : 0;
        const jy = (cracking || collapsing) ? Math.cos(b.timer * (collapsing ? 3.7 : 2.3)) * (collapsing ? 2.8 : 1.6) : 0;
        const cx = b.x + jx, cy = b.y + jy;
        if (collapsing) {
          cosG.save();
          for (let ray = 0; ray < 10; ray++) {
            const ang = ray * (Math.PI * 2 / 10) + ck * 2.8;
            const rOut = 34 * (1 - ck * 0.72) + 6;
            cosG.strokeStyle = `rgba(255,224,186,${(0.35 + 0.60 * ck).toFixed(2)})`;
            cosG.lineWidth = 1.3;
            cosG.beginPath();
            cosG.moveTo(cx + Math.cos(ang) * rOut, cy + Math.sin(ang) * rOut);
            cosG.lineTo(cx, cy);
            cosG.stroke();
          }
          cosG.restore();
        }
        cosG.save();
        cosG.globalAlpha = (cracking ? 0.88 : 0.54) * b.fadeIn;

        if (b.type === 'ringed_gas' || b.type === 'ice_giant') {
          const ice = b.type === 'ice_giant';
          cosG.save();
          cosG.translate(cx, cy);
          cosG.rotate(ice ? 0.32 : -0.28);
          cosG.strokeStyle = ice ? 'rgba(145,212,255,0.48)' : 'rgba(235,194,126,0.52)';
          cosG.lineWidth = 1.8;
          cosG.beginPath();
          cosG.ellipse(0, 0, b.radius * 2.05, b.radius * 0.55, 0, Math.PI, Math.PI * 2);
          cosG.stroke();
          cosG.restore();

          const pg = cosG.createRadialGradient(cx - 2, cy - 2, 1, cx, cy, b.radius);
          pg.addColorStop(0, ice ? '#bfe8ff' : '#ffe6b8');
          pg.addColorStop(0.55, ice ? '#4e8cd8' : '#b97b45');
          pg.addColorStop(1, ice ? '#192a56' : '#3a1d3d');
          cosG.fillStyle = pg;
          cosG.beginPath();
          cosG.arc(cx, cy, b.radius, 0, Math.PI * 2);
          cosG.fill();

          cosG.save();
          cosG.translate(cx, cy);
          cosG.rotate(ice ? 0.32 : -0.28);
          cosG.strokeStyle = ice ? 'rgba(182,230,255,0.72)' : 'rgba(255,218,148,0.75)';
          cosG.lineWidth = 2.0;
          cosG.beginPath();
          cosG.ellipse(0, 0, b.radius * 2.05, b.radius * 0.55, 0, 0, Math.PI);
          cosG.stroke();
          cosG.restore();
        } else if (b.type === 'red_dwarf') {
          const halo = cosG.createRadialGradient(cx, cy, 2, cx, cy, b.radius * 2.1);
          halo.addColorStop(0, 'rgba(255,146,84,0.85)');
          halo.addColorStop(0.5, 'rgba(205,62,48,0.36)');
          halo.addColorStop(1, 'rgba(140,32,64,0)');
          cosG.fillStyle = halo;
          cosG.beginPath();
          cosG.arc(cx, cy, b.radius * 2.1, 0, Math.PI * 2);
          cosG.fill();
          cosG.fillStyle = '#ffbfa0';
          cosG.beginPath();
          cosG.arc(cx, cy, b.radius * 0.78, 0, Math.PI * 2);
          cosG.fill();
        } else {
          const sg = cosG.createRadialGradient(cx, cy, 1, cx, cy, b.radius * 1.8);
          sg.addColorStop(0, '#fff3cf');
          sg.addColorStop(0.5, 'rgba(255,190,92,0.58)');
          sg.addColorStop(1, 'rgba(165,102,245,0)');
          cosG.fillStyle = sg;
          cosG.beginPath();
          cosG.arc(cx, cy, b.radius * 1.8, 0, Math.PI * 2);
          cosG.fill();
          const mx = cx + Math.cos(b.phaseAngle) * 14, my = cy + Math.sin(b.phaseAngle) * 8;
          cosG.fillStyle = '#c8b6ff';
          cosG.beginPath();
          cosG.arc(mx, my, 2.6, 0, Math.PI * 2);
          cosG.fill();
        }

        if (cracking) {
          cosG.strokeStyle = `rgba(255,168,76,${(0.55 + 0.45 * ck).toFixed(2)})`;
          cosG.lineWidth = 1.25;
          for (let k = 0; k < 5; k++) {
            const a = k * 1.26 + b.idx;
            cosG.beginPath();
            cosG.moveTo(cx, cy);
            cosG.lineTo(cx + Math.cos(a) * b.radius * 0.6, cy + Math.sin(a) * b.radius * 0.6);
            cosG.lineTo(cx + Math.cos(a + 0.32) * b.radius * 1.25, cy + Math.sin(a + 0.32) * b.radius * 1.25);
            cosG.stroke();
          }
        }
        cosG.restore();
      }

      for (const f of fragmentsPool) {
        if (!f.active) continue;
        const dx = f.x - f.prevX, dy = f.y - f.prevY;
        const stretch = 1.8 + Math.min(4.2, f.age / 260);
        const tx = f.x - dx * stretch, ty = f.y - dy * stretch;
        const fg = cosG.createLinearGradient(tx, ty, f.x, f.y);
        fg.addColorStop(0, `rgba(${f.hue},0)`);
        fg.addColorStop(1, `rgba(${f.hue},0.92)`);
        cosG.strokeStyle = fg;
        cosG.lineWidth = f.size;
        cosG.beginPath();
        cosG.moveTo(tx, ty);
        cosG.lineTo(f.x, f.y);
        cosG.stroke();
      }

      for (const p of stardustPool) {
        const spd = Math.hypot(p.vx, p.vy);
        const len = Math.min(26, 1.2 + spd * 0.11);
        const ux = spd > 0.1 ? p.vx / spd : 0, uy = spd > 0.1 ? p.vy / spd : 0;
        const tx = p.x - ux * len, ty = p.y - uy * len;
        const sg = cosG.createLinearGradient(tx, ty, p.x, p.y);
        sg.addColorStop(0, `rgba(${p.hue},0)`);
        sg.addColorStop(1, `rgba(${p.hue},0.62)`);
        cosG.strokeStyle = sg;
        cosG.lineWidth = p.size;
        cosG.beginPath();
        cosG.moveTo(tx, ty);
        cosG.lineTo(p.x, p.y);
        cosG.stroke();
      }

      if (cosmosCursor.active && singFx.phase === 'divine') {
        const dist = Math.hypot(bhX - cosmosCursor.x, bhY - cosmosCursor.y);
        if (dist > 14 && dist < 215) {
          const boostEh = 1 + ehState.factor * 1.6;
          const alpha = Math.min(0.88, (1 - dist / 215) * 0.28 * boostEh).toFixed(3);
          const midX = (cosmosCursor.x + bhX) * 0.5 - (bhY - cosmosCursor.y) * (0.18 + 0.14 * ehState.factor);
          const midY = (cosmosCursor.y + bhY) * 0.5 + (bhX - cosmosCursor.x) * (0.18 + 0.14 * ehState.factor);
          cosG.strokeStyle = `rgba(245,216,152,${alpha})`;
          cosG.lineWidth = 0.9 + ehState.factor * 1.1;
          cosG.beginPath();
          cosG.moveTo(cosmosCursor.x, cosmosCursor.y);
          cosG.quadraticCurveTo(midX, midY, bhX, bhY);
          cosG.stroke();
        }
      }
      for (const m of cursorPool) {
        if (!m.active) continue;
        const tx = m.x - (m.x - m.prevX) * 2.4, ty = m.y - (m.y - m.prevY) * 2.4;
        const alpha = clamp(1 - m.age / 920) * 0.78;
        cosG.strokeStyle = `rgba(${m.hue},${alpha.toFixed(2)})`;
        cosG.lineWidth = m.size;
        cosG.beginPath();
        cosG.moveTo(tx, ty);
        cosG.lineTo(m.x, m.y);
        cosG.stroke();
      }
    }

    const TRACK_STREAKS = Array.from({ length: 16 }, (_, i) => ({
      seed: (i + 0.35) / 16,
      y: 4 + (i * 7 % 16),
      speed: 0.55 + (i % 5) * 0.14,
      hue: i % 3 === 0 ? '255,222,148' : i % 3 === 1 ? '182,138,255' : '255,248,232',
    }));
    const singFx = {
      seqId: 0, phase: 'off', startedAt: 0, fadeFrom: 0, fadeStart: 0,
      diskAngle: 0, streakT: 0, rippleT: 0.6, flare: 0,
      thumbWinX: 394, thumbWinY: 92, coronaDeg: 0,
    };

    function setSingPhase(phase) {
      singFx.phase = phase;
      win.dataset.singularityPhase = phase;
    }

    function clearInlineStyles() {
      win.style.transform = '';
      win.style.transformOrigin = '';
      trackEl.style.transform = '';
      trackEl.style.transformOrigin = '';
      cosmosWrap.style.clipPath = '';
      shockwaveEl.style.opacity = '0';
      shockwaveEl.style.transform = 'translate(-50%, -50%) scale(0)';
      knob.style.opacity = '';
      thumb.style.background = '';
      thumb.style.boxShadow = '';
      win.style.setProperty('--surge-glow', '0px');
      win.style.setProperty('--surge-alpha', '0');
      win.style.setProperty('--gv-wave', '0px');
      win.style.setProperty('--decay-tint', '');
      win.dataset.vacuumPhase = 'idle';
      win.dataset.timeReversal = 'off';
      introState.riftOpen = 0;
      introState.parallelCanvas = null;
      introState.parallelClusters = null;
      vacuumState.phase = 'idle';
      vacuumState.r = 0;
      vacuumState.decayCanvas = null;
      vacuumState.decayClusters = null;
      ehState.factor = 0;
      ehState.target = 0;
      ehState.lensedArcs = 0;
      clearLabelWarps();
      trState.phase = 'off';
      trState.timer = 0;
      for (const b of bodiesPool) {
        if (b.state === 'crack' || b.state === 'hyper_collapse') { b.state = 'idle'; b.timer = 0; }
      }
      for (const dm of decayMotes) dm.active = false;
      for (const stStar of riftSpillStars) stStar.active = false;
      for (const rf of rewindFrags) rf.active = false;
      for (const rw of reverseWaves) rw.active = false;
      for (const hb of hyperBeamsPool) hb.active = false;
      for (const mb of miniBhPool) mb.active = false;
      for (const gw of gravWavesPool) gw.active = false;
      bhG.clearRect(0, 0, bhW, BH_H);
    }

    function enter(animated, immediateDivine = false) {
      ++singFx.seqId;
      clearInlineStyles();
      if (!animated) {
        cosmosWrap.style.opacity = '0';
        setSingPhase('off');
        return;
      }
      if (!deepCosmosCanvas) regenerateNebula();
      rollIntroStyle();
      if (introState.style !== 'false_vacuum') regenerateNebula();
      rollEnergyMode();
      trState.destructionCount = 0;
      trState.history = [];
      hyperState.remnantStamps = 0;
      cosmosCursor.active = false;
      for (const f of fragmentsPool) f.active = false;
      for (const w of localWavesPool) w.active = false;
      for (const m of cursorPool) m.active = false;
      evoState.spawnTimer = 550;
      evoState.stagesSeen.clear();
      evoState.protoplanetsSeen = 0;
      evoState.nebulaeBorn = 0;
      evoState.bhMass = 0;
      for (const e of evoPool) { e.active = false; e.stage = 'idle'; }
      for (const b of bodiesPool) placeCelestialBody(b, true);
      singFx.startedAt = now();
      singFx.rippleT = 0.25;
      if (immediateDivine) {
        if (introState.style === 'false_vacuum' && introState.parallelCanvas) {
          deepCosmosCanvas = introState.parallelCanvas;
          nebulaClusters = introState.parallelClusters;
          introState.adoptedParallel = true;
        }
        cosmosWrap.style.opacity = '1';
        cosmosWrap.style.clipPath = 'none';
        setSingPhase('divine');
      } else {
        cosmosWrap.style.opacity = '0';
        setSingPhase('implode');
      }
    }

    function exit(animated) {
      ++singFx.seqId;
      const prevOpacity = parseFloat(cosmosWrap.style.opacity || '0') || 0;
      clearInlineStyles();
      if (animated && prevOpacity > 0.02 && singFx.phase !== 'off') {
        singFx.fadeFrom = prevOpacity;
        singFx.fadeStart = now();
        setSingPhase('fadeout');
      } else {
        cosmosWrap.style.opacity = '0';
        setSingPhase('off');
      }
    }

    function drawSingularityTrackFx(fillWidth, phase, kPhase) {
      g.clearRect(0, 0, GW, TH);
      g.fillStyle = '#04010a';
      g.fillRect(0, 0, GW, TH);
      const destX = Math.min(GW - 2, Math.max(24, fillWidth));
      if (phase === 'implode' || phase === 'hitstop') {
        const pull = phase === 'hitstop' ? 1 : easeOutCubic(kPhase);
        const startX = destX * pull * 0.86;
        const grad = g.createLinearGradient(startX, 0, destX, 0);
        grad.addColorStop(0, 'rgba(59,130,246,0)');
        grad.addColorStop(0.35, 'rgba(155,108,255,0.65)');
        grad.addColorStop(0.75, 'rgba(255,148,196,0.92)');
        grad.addColorStop(1, '#ffffff');
        g.fillStyle = grad;
        g.fillRect(startX, 0, Math.max(2, destX - startX), TH);
        return;
      }

      const mode = modeState.active;
      const braidPal = mode === 'magma_collision'
        ? ['rgba(255,96,38,0.68)', 'rgba(255,198,104,0.82)', 'rgba(176,108,255,0.45)']
        : mode === 'dark_lightning'
        ? ['rgba(126,68,255,0.82)', 'rgba(156,226,255,0.88)', 'rgba(235,96,158,0.62)']
        : mode === 'glass_rain'
        ? ['rgba(116,232,255,0.75)', 'rgba(222,232,255,0.85)', 'rgba(255,148,204,0.58)']
        : mode === 'dimensional_rift'
        ? ['rgba(248,88,168,0.78)', 'rgba(176,106,255,0.82)', 'rgba(255,214,148,0.65)']
        : mode === 'vacuum_decay'
        ? ['rgba(96,255,228,0.84)', 'rgba(255,112,216,0.82)', 'rgba(255,244,196,0.72)']
        : ['rgba(116,178,255,0.78)', 'rgba(210,164,255,0.85)', 'rgba(255,152,196,0.68)'];

      const baseGlow = g.createLinearGradient(0, 0, destX, 0);
      baseGlow.addColorStop(0, 'rgba(24,14,52,0.18)');
      baseGlow.addColorStop(0.55, 'rgba(72,42,148,0.34)');
      baseGlow.addColorStop(0.88, 'rgba(182,88,162,0.42)');
      baseGlow.addColorStop(1, 'rgba(0,0,0,0.98)');
      g.fillStyle = baseGlow;
      g.fillRect(0, 0, destX, TH);

      for (let bIdx = 0; bIdx < 3; bIdx++) {
        g.strokeStyle = braidPal[bIdx];
        g.lineWidth = bIdx === 1 ? 2.1 : 1.45;
        g.beginPath();
        for (let step = 0; step <= 32; step++) {
          const u = step / 32;
          const px = u * destX;
          const funnel = 1 - u * u * 0.82;
          const wave = Math.sin(u * 13 - singFx.streakT * (7.5 + bIdx * 1.4) + bIdx * 2.09);
          const py = TH / 2 + wave * 7.8 * funnel;
          if (step === 0) g.moveTo(px, py); else g.lineTo(px, py);
        }
        g.stroke();
      }

      if (mode === 'dark_lightning') {
        g.strokeStyle = '#020006';
        g.lineWidth = 4.2;
        g.beginPath();
        for (let step = 0; step <= 26; step++) {
          const u = step / 26;
          const px = u * destX;
          const py = TH / 2 + Math.sin(u * 10 - singFx.streakT * 9.5) * 4.4 * (1 - u * 0.7);
          if (step === 0) g.moveTo(px, py); else g.lineTo(px, py);
        }
        g.stroke();
      }

      if (mode === 'quasar_surge') {
        for (let i = 0; i < 3; i++) {
          const u = (singFx.streakT * 1.45 + i / 3) % 1;
          const px = (u * u) * destX;
          const rg = g.createRadialGradient(px, TH / 2, 1, px, TH / 2, 16);
          rg.addColorStop(0, 'rgba(235,248,255,0.92)');
          rg.addColorStop(0.5, 'rgba(156,118,255,0.45)');
          rg.addColorStop(1, 'rgba(156,118,255,0)');
          g.fillStyle = rg;
          g.beginPath();
          g.arc(px, TH / 2, 16, 0, Math.PI * 2);
          g.fill();
        }
      }

      for (const s of TRACK_STREAKS) {
        const u = (s.seed + singFx.streakT * s.speed * 1.25) % 1;
        const accel = u * u * u;
        const headX = accel * destX;
        const len = 8 + 52 * u * u;
        const tailX = Math.max(0, headX - len);
        const y = s.y + (TH / 2 - s.y) * (u * u * 0.85);
        const sg = g.createLinearGradient(tailX, y, headX, y);
        sg.addColorStop(0, `rgba(${s.hue},0)`);
        sg.addColorStop(0.65, `rgba(${s.hue},${(0.28 + 0.60 * u).toFixed(2)})`);
        sg.addColorStop(1, `rgba(255,252,255,${(0.45 + 0.55 * (1 - u * 0.25)).toFixed(2)})`);
        g.strokeStyle = sg;
        g.lineWidth = 0.9 + 1.15 * (1 - u * 0.45);
        g.beginPath();
        g.moveTo(tailX, y);
        g.lineTo(headX, y);
        g.stroke();
      }
    }

    function drawHelicalPlasmaJet(x, cy, dir, jetLen, boost) {
      bhG.save();
      bhG.translate(x, cy);
      bhG.rotate(BH_TILT);
      const jg = bhG.createLinearGradient(0, dir * 8, 0, dir * jetLen);
      jg.addColorStop(0, `rgba(245,232,255,${Math.min(1, 0.86 * boost).toFixed(2)})`);
      jg.addColorStop(0.25, `rgba(166,124,255,${Math.min(1, 0.62 * boost).toFixed(2)})`);
      jg.addColorStop(0.65, `rgba(92,164,255,${Math.min(1, 0.34 * boost).toFixed(2)})`);
      jg.addColorStop(1, 'rgba(92,118,255,0)');
      bhG.fillStyle = jg;
      bhG.beginPath();
      bhG.moveTo(-2.6 * boost, dir * 7);
      bhG.lineTo(2.6 * boost, dir * 7);
      bhG.lineTo(7.2 * boost, dir * jetLen);
      bhG.lineTo(-7.2 * boost, dir * jetLen);
      bhG.closePath();
      bhG.fill();

      for (const strand of [0, 1]) {
        const sg = bhG.createLinearGradient(0, dir * 9, 0, dir * jetLen);
        sg.addColorStop(0, `rgba(255,244,255,${Math.min(1, 0.95 * boost).toFixed(2)})`);
        sg.addColorStop(0.45, strand === 0 ? `rgba(182,126,255,${Math.min(1, 0.85 * boost).toFixed(2)})` : `rgba(126,226,255,${Math.min(1, 0.78 * boost).toFixed(2)})`);
        sg.addColorStop(1, 'rgba(130,96,255,0)');
        bhG.strokeStyle = sg;
        bhG.lineWidth = (strand === 0 ? 1.85 : 1.35) * Math.min(1.45, boost);
        bhG.beginPath();
        for (let step = 0; step <= 22; step++) {
          const u = step / 22;
          const dist = 9 + (jetLen - 9) * u;
          const env = (1.6 + 5.6 * u) * (1 - u * 0.25);
          const wave = Math.sin(u * 13.5 - singFx.diskAngle * 4.2 + strand * Math.PI) * env;
          if (step === 0) bhG.moveTo(wave, dir * dist); else bhG.lineTo(wave, dir * dist);
        }
        bhG.stroke();
      }

      for (const kn of JET_KNOTS) {
        if (kn.dir !== dir) continue;
        const u = (kn.seed + singFx.streakT * kn.speed * 1.6) % 1;
        const dist = 10 + (jetLen - 12) * u;
        const kx = kn.spread * (0.4 + u * 1.4);
        const alpha = (1 - u) * 0.88 * Math.min(1.2, boost);
        bhG.fillStyle = `rgba(232,244,255,${alpha.toFixed(2)})`;
        bhG.beginPath();
        bhG.arc(kx, dir * dist, kn.size * (1 - u * 0.45), 0, Math.PI * 2);
        bhG.fill();
      }

      for (const jp of jetProjectiles) {
        if (!jp.active || jp.dir !== dir) continue;
        const k = 1 - jp.age / jp.maxAge;
        bhG.strokeStyle = `rgba(204,244,255,${(k * 0.96).toFixed(2)})`;
        bhG.lineWidth = jp.size;
        bhG.beginPath();
        bhG.moveTo(jp.lateral, dir * Math.max(8, jp.dist - 14));
        bhG.lineTo(jp.lateral, dir * jp.dist);
        bhG.stroke();
      }
      bhG.restore();
    }

    function drawBlackHoleCanvas(rawX, phase, kPhase) {
      bhG.clearRect(0, 0, bhW, BH_H);
      const x = rawX + BH_PAD;
      const cy = BH_H / 2;
      if (phase === 'implode' || phase === 'hitstop') {
        if (introState.style === 'binary_merger') {
          const sep = introState.binarySep;
          const ang = introState.binaryAngle;
          const b1x = x - Math.cos(ang) * sep, b1y = cy - Math.sin(ang) * sep * 0.42;
          const b2x = x + Math.cos(ang) * sep, b2y = cy + Math.sin(ang) * sep * 0.42;
          // Tidal matter bridge stretched between the two inspiraling black holes
          const bridge = bhG.createLinearGradient(b1x, b1y, b2x, b2y);
          bridge.addColorStop(0, 'rgba(134,196,255,0.85)');
          bridge.addColorStop(0.5, 'rgba(255,220,175,0.92)');
          bridge.addColorStop(1, 'rgba(224,118,255,0.85)');
          bhG.strokeStyle = bridge;
          bhG.lineWidth = 2.6;
          bhG.beginPath();
          bhG.moveTo(b1x, b1y);
          bhG.quadraticCurveTo(x, cy - sep * 0.28, b2x, b2y);
          bhG.stroke();
          bhG.beginPath();
          bhG.moveTo(b2x, b2y);
          bhG.quadraticCurveTo(x, cy + sep * 0.28, b1x, b1y);
          bhG.stroke();
          for (const [bx, by, haloCol] of [[b1x, b1y, '118,186,255'], [b2x, b2y, '232,108,218']]) {
            const hg = bhG.createRadialGradient(bx, by, 5, bx, by, 24);
            hg.addColorStop(0, 'rgba(0,0,0,1)');
            hg.addColorStop(0.42, 'rgba(255,244,255,0.95)');
            hg.addColorStop(0.72, `rgba(${haloCol},0.55)`);
            hg.addColorStop(1, `rgba(${haloCol},0)`);
            bhG.fillStyle = hg;
            bhG.beginPath();
            bhG.arc(bx, by, 24, 0, Math.PI * 2);
            bhG.fill();
            bhG.fillStyle = '#000000';
            bhG.beginPath();
            bhG.arc(bx, by, 7.2, 0, Math.PI * 2);
            bhG.fill();
          }
          return;
        }
        const inten = phase === 'hitstop' ? 1 : easeOutCubic(kPhase);
        const halo = bhG.createRadialGradient(x, cy, 1, x, cy, 28 + 18 * inten);
        halo.addColorStop(0, 'rgba(255,255,255,0.98)');
        halo.addColorStop(0.3, 'rgba(195,235,255,0.88)');
        halo.addColorStop(0.65, 'rgba(165,120,255,0.48)');
        halo.addColorStop(1, 'rgba(165,120,255,0)');
        bhG.fillStyle = halo;
        bhG.beginPath();
        bhG.arc(x, cy, 28 + 18 * inten, 0, Math.PI * 2);
        bhG.fill();
        for (let i = 0; i < 8; i++) {
          const ang = i * Math.PI / 4 + kPhase * 2.4;
          const rOuter = (1 - inten * 0.55) * 42 + 12;
          bhG.strokeStyle = `rgba(235,246,255,${(0.35 + 0.55 * inten).toFixed(2)})`;
          bhG.lineWidth = 1.25;
          bhG.beginPath();
          bhG.moveTo(x + Math.cos(ang) * rOuter, cy + Math.sin(ang) * rOuter);
          bhG.lineTo(x + Math.cos(ang) * 5, cy + Math.sin(ang) * 5);
          bhG.stroke();
        }
        return;
      }
      const emerge = phase === 'supernova' ? easeOutCubic(clamp(kPhase * 1.4)) : 1;
      const massScale = 1 + evoState.bhMass * 0.14;
      const boost = 1 + singFx.flare * 0.45 + modeState.surgePulse * 0.72 + evoState.bhMass * 0.55;
      bhG.save();
      bhG.globalAlpha = emerge;

      const bleedAura = bhG.createRadialGradient(x, cy, 10, x, cy, 78 * massScale);
      bleedAura.addColorStop(0, `rgba(242,126,184,${Math.min(0.68, 0.34 * boost).toFixed(2)})`);
      bleedAura.addColorStop(0.32, `rgba(148,134,255,${Math.min(0.58, 0.28 * boost).toFixed(2)})`);
      bleedAura.addColorStop(0.66, 'rgba(64,122,238,0.16)');
      bleedAura.addColorStop(1, 'rgba(32,58,160,0)');
      bhG.fillStyle = bleedAura;
      bhG.beginPath();
      bhG.arc(x, cy, 78 * massScale, 0, Math.PI * 2);
      bhG.fill();

      const rip = singFx.rippleT % 1;
      if (phase === 'divine' && rip < 0.72) {
        const rk = rip / 0.72;
        const rx = 20 + 82 * easeOutCubic(rk), ry = 12 + 44 * easeOutCubic(rk);
        bhG.strokeStyle = `rgba(186,214,255,${((1 - rk) * 0.36).toFixed(3)})`;
        bhG.lineWidth = 1.15;
        bhG.beginPath();
        bhG.ellipse(x, cy, rx, ry, BH_TILT, 0, Math.PI * 2);
        bhG.stroke();
      }

      const jetBreath = 0.88 + 0.12 * Math.sin(singFx.diskAngle * 1.7);
      const jetLen = (96 + modeState.surgePulse * 14) * jetBreath;
      drawHelicalPlasmaJet(x, cy, -1, jetLen, boost);

      bhG.save();
      bhG.translate(x, cy);
      bhG.rotate(BH_TILT);
      bhG.scale(massScale, BH_SQUASH * massScale);

      const diskBase = bhG.createRadialGradient(0, 0, 9, 0, 0, 72);
      diskBase.addColorStop(0, 'rgba(255,212,234,0.88)');
      diskBase.addColorStop(0.18, 'rgba(232,96,148,0.68)');
      diskBase.addColorStop(0.42, 'rgba(218,224,255,0.48)');
      diskBase.addColorStop(0.72, 'rgba(84,142,242,0.22)');
      diskBase.addColorStop(1, 'rgba(42,84,196,0)');
      bhG.fillStyle = diskBase;
      bhG.beginPath();
      bhG.arc(0, 0, 72, 0, Math.PI * 2);
      bhG.fill();

      bhG.lineCap = 'round';
      for (const arm of VORTEX_ARMS) {
        const spin = singFx.diskAngle * arm.speed;
        const rInner = 9.4;
        const rMid = 26;
        const rOuter = arm.outerR;
        bhG.strokeStyle = arm.tint === 'lavender'
          ? `rgba(156,164,255,${(arm.alpha * 0.56).toFixed(2)})`
          : `rgba(98,158,248,${(arm.alpha * 0.62).toFixed(2)})`;
        bhG.lineWidth = arm.width * 1.15;
        bhG.beginPath();
        for (let s = 0; s <= 6; s++) {
          const u = s / 6;
          const r = rOuter + (rMid - rOuter) * u;
          const a = arm.baseA + spin + u * arm.twist * 0.55;
          const px = Math.cos(a) * r, py = Math.sin(a) * r;
          if (s === 0) bhG.moveTo(px, py); else bhG.lineTo(px, py);
        }
        bhG.stroke();

        bhG.strokeStyle = arm.tint === 'rose'
          ? `rgba(246,196,232,${(arm.alpha * 0.85).toFixed(2)})`
          : `rgba(234,240,255,${(arm.alpha * 0.88).toFixed(2)})`;
        bhG.lineWidth = arm.width * 0.92;
        bhG.beginPath();
        for (let s = 0; s <= 5; s++) {
          const u = s / 5;
          const r = rMid + (15.5 - rMid) * u;
          const a = arm.baseA + spin + (0.55 + u * 0.30) * arm.twist;
          const px = Math.cos(a) * r, py = Math.sin(a) * r;
          if (s === 0) bhG.moveTo(px, py); else bhG.lineTo(px, py);
        }
        bhG.stroke();

        bhG.strokeStyle = `rgba(244,98,152,${Math.min(1, arm.alpha * 1.05 * boost).toFixed(2)})`;
        bhG.lineWidth = arm.width * 0.78;
        bhG.beginPath();
        for (let s = 0; s <= 4; s++) {
          const u = s / 4;
          const r = 15.5 + (rInner - 15.5) * u;
          const a = arm.baseA + spin + (0.85 + u * 0.28) * arm.twist;
          const px = Math.cos(a) * r, py = Math.sin(a) * r;
          if (s === 0) bhG.moveTo(px, py); else bhG.lineTo(px, py);
        }
        bhG.stroke();
      }

      for (const gr of VORTEX_GRAINS) {
        const a = gr.a + singFx.diskAngle * gr.speed;
        const gx = Math.cos(a) * gr.r, gy = Math.sin(a) * gr.r;
        bhG.fillStyle = `rgba(${gr.hue},0.78)`;
        bhG.beginPath();
        bhG.arc(gx, gy, gr.size, 0, Math.PI * 2);
        bhG.fill();
      }
      bhG.restore();

      drawHelicalPlasmaJet(x, cy, 1, jetLen, boost);

      const throatRing = bhG.createRadialGradient(x, cy, 7.8, x, cy, 16.5);
      throatRing.addColorStop(0, 'rgba(0,0,0,1)');
      throatRing.addColorStop(0.56, 'rgba(0,0,0,0.98)');
      throatRing.addColorStop(0.68, `rgba(255,228,244,${Math.min(1, 0.95 * boost).toFixed(2)})`);
      throatRing.addColorStop(0.84, 'rgba(235,88,142,0.72)');
      throatRing.addColorStop(1, 'rgba(182,126,255,0)');
      bhG.fillStyle = throatRing;
      bhG.beginPath();
      bhG.arc(x, cy, 16.5, 0, Math.PI * 2);
      bhG.fill();

      bhG.fillStyle = '#000000';
      bhG.beginPath();
      bhG.arc(x, cy, 9.2, 0, Math.PI * 2);
      bhG.fill();

      bhG.strokeStyle = `rgba(255,242,250,${Math.min(1, 0.94 * boost).toFixed(2)})`;
      bhG.lineWidth = 1.2;
      bhG.beginPath();
      bhG.arc(x, cy, 9.7, 0, Math.PI * 2);
      bhG.stroke();

      for (const b of lightningPool) {
        if (!b.active || b.pts.length < 2) continue;
        const k = 1 - b.age / b.dur;
        bhG.save();
        bhG.lineCap = 'round';
        bhG.lineJoin = 'round';
        bhG.strokeStyle = `rgba(116,42,235,${(k * 0.72).toFixed(2)})`;
        bhG.lineWidth = 5.2 * k;
        bhG.beginPath();
        bhG.moveTo(b.pts[0][0], b.pts[0][1]);
        for (let i = 1; i < b.pts.length; i++) bhG.lineTo(b.pts[i][0], b.pts[i][1]);
        bhG.stroke();
        bhG.strokeStyle = `rgba(${b.hue},${(k * 0.96).toFixed(2)})`;
        bhG.lineWidth = 1.65 * k;
        bhG.stroke();
        if (b.branch.length >= 2) {
          bhG.strokeStyle = `rgba(240,248,255,${(k * 0.85).toFixed(2)})`;
          bhG.lineWidth = 1.1 * k;
          bhG.beginPath();
          bhG.moveTo(b.branch[0][0], b.branch[0][1]);
          for (let i = 1; i < b.branch.length; i++) bhG.lineTo(b.branch[i][0], b.branch[i][1]);
          bhG.stroke();
        }
        bhG.restore();
      }
      bhG.restore();
    }

    function update(t, dt) {
      if (singFx.phase === 'fadeout') {
        const kf = clamp((t - singFx.fadeStart) / (220 * S()));
        cosmosWrap.style.opacity = String((singFx.fadeFrom * (1 - kf)).toFixed(3));
        if (kf >= 1) {
          cosmosWrap.style.opacity = '0';
          setSingPhase('off');
          cosG.clearRect(0, 0, cosmosW, cosmosH);
        }
      } else if (isSingularity() && isAnimated()) {
        if (trState.phase === 'rewind') {
          singFx.diskAngle = (singFx.diskAngle - dt * 0.0046 + Math.PI * 2) % (Math.PI * 2);
          singFx.streakT = Math.max(0, singFx.streakT - dt * 0.0011);
        } else if (trState.phase !== 'freeze') {
          singFx.diskAngle = (singFx.diskAngle + dt * (0.0032 * (1 + evoState.bhMass * 0.45))) % (Math.PI * 2);
          singFx.streakT += dt * 0.00085;
          singFx.rippleT = (singFx.rippleT + dt / 2500) % 1;
          singFx.coronaDeg = (singFx.coronaDeg + dt * 0.032) % 360;
          singFx.flare = Math.max(0, singFx.flare - dt * 0.0018);
        }
        if (singFx.phase !== 'divine') {
          const elapsed = (t - singFx.startedAt) / S();
          if (elapsed < 260) {
            if (singFx.phase !== 'implode') setSingPhase('implode');
            const ki = clamp(elapsed / 260);
            if (introState.style === 'binary_merger') {
              introState.binarySep = Math.max(8, 148 * (1 - ki * ki));
              introState.binaryAngle += dt * (0.008 + 0.026 * ki);
            } else if (introState.style === 'false_vacuum') {
              introState.riftOpen = 0.03 + 0.12 * ki;
            }
          } else if (elapsed < 320) {
            if (singFx.phase !== 'hitstop') setSingPhase('hitstop');
            if (introState.style === 'binary_merger') {
              introState.binarySep = 4;
              introState.binaryAngle += dt * 0.036;
            } else if (introState.style === 'false_vacuum') {
              introState.riftOpen = 0.16;
            }
          } else if (elapsed < 720) {
            if (singFx.phase !== 'supernova') {
              setSingPhase('supernova');
              if (introState.style === 'binary_merger') {
                spawnGravWave(singFx.thumbWinX, singFx.thumbWinY, Math.max(cosmosW, cosmosH) * 1.15);
              }
            }
            const ks = clamp((elapsed - 320) / 400);
            if (introState.style === 'binary_merger') {
              introState.binarySep = 0;
              if (introState.gravWavesFired < 2 && ks >= 0.28) {
                spawnGravWave(singFx.thumbWinX, singFx.thumbWinY, Math.max(cosmosW, cosmosH) * 1.1);
              }
              if (introState.gravWavesFired < 3 && ks >= 0.58) {
                spawnGravWave(singFx.thumbWinX, singFx.thumbWinY, Math.max(cosmosW, cosmosH) * 1.05);
              }
              const gvAmp = (Math.abs(Math.sin(ks * Math.PI * 5)) * (1 - ks) * 18 + 2 * (1 - ks)).toFixed(1);
              win.style.setProperty('--gv-wave', `${gvAmp}px`);
            } else if (introState.style === 'false_vacuum') {
              introState.riftOpen = 0.16 + 0.92 * easeOutCubic(ks);
            }
          } else {
            if (introState.style === 'false_vacuum' && !introState.adoptedParallel && introState.parallelCanvas) {
              deepCosmosCanvas = introState.parallelCanvas;
              nebulaClusters = introState.parallelClusters;
              introState.adoptedParallel = true;
            }
            setSingPhase('divine');
            win.style.transform = '';
            win.style.transformOrigin = '';
            trackEl.style.transform = '';
            trackEl.style.transformOrigin = '';
            win.style.setProperty('--gv-wave', '0px');
            cosmosWrap.style.clipPath = 'none';
            cosmosWrap.style.opacity = '1';
            shockwaveEl.style.opacity = '0';
          }
        }
        if (singFx.phase === 'supernova' || singFx.phase === 'divine') updateCosmos(dt);
      }
    }

    function renderActive(x, fillWidth) {
      const wRect = win.getBoundingClientRect(), sRect = slider.getBoundingClientRect();
      singFx.thumbWinX = ((sRect.left || 30) - (wRect.left || 0)) + x;
      singFx.thumbWinY = ((sRect.top || 72) - (wRect.top || 0)) + (sRect.height || 42) * 0.5;
      const elapsed = (now() - singFx.startedAt) / S();
      const noMotion = reducedMotion();
      win.style.setProperty('--corona-angle', `${singFx.coronaDeg.toFixed(1)}deg`);
      const caShift = (1.1 + 0.45 * Math.sin(singFx.diskAngle * 0.7)).toFixed(2);
      win.style.setProperty('--sing-ca', `-${caShift}px 0 9px rgba(155,92,255,.88), ${caShift}px 0 11px rgba(255,202,99,.92), 0 0 18px rgba(255,236,185,.5)`);

      if (singFx.phase === 'implode' || singFx.phase === 'hitstop') {
        const kImp = singFx.phase === 'hitstop' ? 1 : clamp(elapsed / 260);
        const sy = (1 - 0.90 * easeOutCubic(kImp)).toFixed(3);
        trackEl.style.transformOrigin = `${x.toFixed(1)}px center`;
        trackEl.style.transform = `scaleY(${sy})`;
        knob.style.opacity = introState.style === 'binary_merger' ? '0' : '1';
        thumb.style.background = 'radial-gradient(circle, #ffffff 0%, #e4f5ff 45%, #8ec5ff 78%, #ffd27d 100%)';
        thumb.style.boxShadow = '0 0 22px 7px rgba(210,242,255,.95), 0 0 38px 12px rgba(165,126,255,.72)';
        if (singFx.phase === 'implode' && !noMotion) {
          const jx = (Math.sin(elapsed * 1.45) * 2.2).toFixed(2);
          const jy = (Math.cos(elapsed * 1.85) * 1.8).toFixed(2);
          knob.style.transform = `translateX(${(x + Number(jx)).toFixed(2)}px) translateY(${jy}px)`;
        }
        if (!noMotion) {
          win.style.transformOrigin = `${singFx.thumbWinX.toFixed(1)}px ${singFx.thumbWinY.toFixed(1)}px`;
          win.style.transform = `scale(${(1 - 0.013 * easeOutCubic(kImp)).toFixed(4)})`;
        }
        if (introState.style === 'false_vacuum') {
          cosmosWrap.style.opacity = String((0.35 + 0.55 * kImp).toFixed(2));
          renderCosmos();
        }
        drawSingularityTrackFx(fillWidth, singFx.phase, kImp);
        drawBlackHoleCanvas(x, singFx.phase, kImp);
      } else if (singFx.phase === 'supernova') {
        const kSup = clamp((elapsed - 320) / 400);
        const easeSup = 1 - (1 - kSup) ** 4;
        const sy = (0.10 + 0.90 * easeOutCubic(clamp(kSup * 1.8))).toFixed(3);
        trackEl.style.transformOrigin = `${x.toFixed(1)}px center`;
        trackEl.style.transform = `scaleY(${sy})`;
        const maxR = Math.hypot(
          Math.max(singFx.thumbWinX, ((wRect.width || 482) - singFx.thumbWinX)),
          Math.max(singFx.thumbWinY, ((wRect.height || 720) - singFx.thumbWinY)),
        ) + 40;
        const rPx = maxR * easeSup;
        cosmosWrap.style.opacity = '1';
        cosmosWrap.style.clipPath = `circle(${rPx.toFixed(1)}px at ${singFx.thumbWinX.toFixed(1)}px ${singFx.thumbWinY.toFixed(1)}px)`;
        shockwaveEl.style.left = `${singFx.thumbWinX.toFixed(1)}px`;
        shockwaveEl.style.top = `${singFx.thumbWinY.toFixed(1)}px`;
        shockwaveEl.style.opacity = ((1 - kSup) ** 1.35).toFixed(3);
        shockwaveEl.style.transform = `translate(-50%, -50%) scale(${(rPx / 10).toFixed(2)})`;
        if (!noMotion && kSup < 0.94) {
          const decay = Math.exp(-7 * kSup);
          const sx = 6 * decay * Math.cos(28 * kSup), syShake = 4.2 * decay * Math.sin(34 * kSup);
          win.style.transformOrigin = '50% 50%';
          win.style.transform = `translate(${sx.toFixed(2)}px, ${syShake.toFixed(2)}px)`;
        } else {
          win.style.transform = '';
        }
        knob.style.opacity = '0';
        renderCosmos();
        drawSingularityTrackFx(fillWidth, 'supernova', kSup);
        drawBlackHoleCanvas(x, 'supernova', kSup);
      } else {
        knob.style.opacity = '0';
        trackEl.style.transform = '';
        win.style.transform = '';
        cosmosWrap.style.opacity = '1';
        cosmosWrap.style.clipPath = 'none';
        shockwaveEl.style.opacity = '0';
        renderCosmos();
        drawSingularityTrackFx(fillWidth, 'divine', 1);
        drawBlackHoleCanvas(x, 'divine', 1);
      }
    }

    function renderInactive() {
      if (singFx.phase === 'fadeout') renderCosmos();
      bhG.clearRect(0, 0, bhW, BH_H);
    }

    function clearStatic() {
      clearInlineStyles();
      cosmosWrap.style.opacity = '0';
      setSingPhase('off');
    }

    function resizeSlider(sliderWidth) {
      bhW = Math.max(1, sliderWidth || W) + BH_PAD * 2;
      bhCanvas.width = bhW * dpr; bhCanvas.height = BH_H * dpr;
      bhG.scale(dpr, dpr);
    }

    // Event wiring for pointer interaction & window resize
    win.addEventListener('pointerdown', e => {
      const tgt = e.target;
      if (tgt && tgt.tagName === 'INPUT' && String(tgt.type || '').toLowerCase() === 'range') {
        cosmosCursor.rangeDragging = true;
      }
    });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(type =>
      win.addEventListener(type, () => { cosmosCursor.rangeDragging = false; }));
    ['pointerup', 'pointercancel', 'blur'].forEach(type =>
      window.addEventListener(type, () => { cosmosCursor.rangeDragging = false; }));
    win.addEventListener('pointerleave', () => { cosmosCursor.active = false; });
    win.addEventListener('pointermove', e => {
      if (!isSingularity() || !isAnimated()) return;
      const wRect = win.getBoundingClientRect();
      const cx = (e.clientX ?? 0) - (wRect.left || 0);
      const cy = (e.clientY ?? 0) - (wRect.top || 0);
      cosmosCursor.x = cx;
      cosmosCursor.y = cy;
      cosmosCursor.active = true;
      if (singFx.phase === 'divine' && !isDragging() && !cosmosCursor.rangeDragging) {
        const distBh = Math.hypot(singFx.thumbWinX - cx, singFx.thumbWinY - cy);
        if (distBh < 230 || rnd() < 0.45) spawnCursorMote(cx, cy, singFx.thumbWinX, singFx.thumbWinY);
      }
      if (canTriggerDestruction() && trState.phase === 'off') {
        for (const b of bodiesPool) {
          if (b.state === 'idle' && Math.hypot(cx - b.x, cy - b.y) <= b.hitR) {
            if ((b.type === 'red_dwarf' || b.type === 'binary_system') && rnd() < HYPERNOVA_CHANCE) {
              triggerHypernovaOnBody(b);
            } else {
              b.state = 'crack';
              b.timer = 0;
            }
          }
        }
      }
    });
    new ResizeObserver(() => {
      const nw = Math.max(360, win.clientWidth || 482);
      const nh = Math.max(410, win.clientHeight || 720);
      if (nw !== cosmosW || nh !== cosmosH) {
        cosmosW = nw; cosmosH = nh;
        cosmosCanvas.width = cosmosW * dpr; cosmosCanvas.height = cosmosH * dpr;
        cosG.scale(dpr, dpr);
        for (const b of bodiesPool) {
          if (b.state === 'idle') {
            const { lx0, lx1, yLo, yHi } = bodyLaneBounds(BODY_LANES[b.idx % BODY_LANES.length]);
            b.x = clamp(b.x, lx0, lx1);
            b.y = clamp(b.y, yLo, yHi);
          }
        }
      }
    }).observe(win);

    function diag() {
      return {
        phase: singFx.phase,
        introStyle: introState.style,
        introMetrics: {
          binarySep: introState.binarySep,
          gravWaves: gravWavesPool.reduce((n, w) => n + (w.active ? 1 : 0), 0),
          riftOpen: introState.riftOpen,
          parallelPalette: introState.parallelPalette,
        },
        bhX: singFx.thumbWinX,
        bhY: singFx.thumbWinY,
        diskAngle: singFx.diskAngle,
        energyMode: modeState.active,
        nebulaClusters: nebulaClusters.map(c => ({ x: c.x, y: c.y, palette: c.palette, radius: c.radius })),
        modeMetrics: {
          lightningBolts: lightningPool.reduce((n, b) => n + (b.active ? 1 : 0), 0),
          magmaNodes: magmaNodes.reduce((n, m) => n + (m.active ? 1 : 0), 0),
          glassShards: modeState.active === 'glass_rain' ? glassShards.length : 0,
          jetProjectiles: jetProjectiles.reduce((n, j) => n + (j.active ? 1 : 0), 0),
          surgeEvents: modeState.surgeEvents,
          surgePulse: modeState.surgePulse,
          activeRifts: riftsPool.reduce((n, rf) => n + (rf.active ? 1 : 0), 0),
          decayBubbles: vacuumState.bubbleCount,
          decayPhase: vacuumState.phase,
          decayDisintegrated: vacuumState.disintegrated,
          decayCrossfading: vacuumState.phase === 'reforming' && Boolean(vacuumState.decayCanvas && vacuumState.decayCanvas !== deepCosmosCanvas),
        },
        stardustCount: stardustPool.length,
        bodies: bodiesPool.map(b => ({ idx: b.idx, type: b.type, state: b.state, x: b.x, y: b.y, hitR: b.hitR, respawnMs: b.respawnMs })),
        activeFragments: fragmentsPool.reduce((n, f) => n + (f.active ? 1 : 0), 0),
        activeShockwaves: localWavesPool.reduce((n, w) => n + (w.active ? 1 : 0), 0),
        cursorParticles: cursorPool.reduce((n, c) => n + (c.active ? 1 : 0), 0),
        eventHorizon: {
          factor: ehState.factor,
          lensedArcs: ehState.lensedArcs,
          warpedLabels: ehState.warpedLabels,
        },
        hypernova: {
          activeBeams: hyperBeamsPool.reduce((n, h) => n + (h.active ? 1 : 0), 0),
          miniBlackHoles: miniBhPool.reduce((n, m) => n + (m.active ? 1 : 0), 0),
          remnantStamps: hyperState.remnantStamps,
        },
        timeReversal: {
          phase: trState.phase,
          destructionCount: trState.destructionCount,
          rewindFragments: rewindFrags.reduce((n, r) => n + (r.active ? 1 : 0), 0),
          reverseWaves: reverseWaves.reduce((n, r) => n + (r.active ? 1 : 0), 0),
        },
        evolution: {
          activeSites: evoPool.reduce((n, e) => n + (e.active ? 1 : 0), 0),
          stagesSeen: [...evoState.stagesSeen],
          protoplanetsSeen: evoState.protoplanetsSeen,
          nebulaeBorn: evoState.nebulaeBorn,
          bhMass: evoState.bhMass,
          vortexScale: 1 + evoState.bhMass * 0.14,
        },
      };
    }

    function setIntroStyle(style) {
      if (INTRO_STYLES.includes(style)) introState.forced = style;
    }

    function triggerEvent(name, payload) {
      if (!isSingularity() || !isAnimated() || singFx.phase !== 'divine') return false;
      if (name === 'hypernova') {
        const target = typeof payload === 'number'
          ? bodiesPool[payload]
          : bodiesPool.find(b => b.state === 'idle' && (b.type === 'red_dwarf' || b.type === 'binary_system')) || bodiesPool[0];
        if (!target || target.state !== 'idle') return false;
        return triggerHypernovaOnBody(target);
      }
      if (name === 'time_reversal') {
        if (trState.phase !== 'off') return false;
        startTimeReversal();
        return true;
      }
      return false;
    }

    win._setSingularityMode = mode => {
      if (ENERGY_MODES.includes(mode)) setEnergyMode(mode);
    };
    win._setSingularityIntro = setIntroStyle;
    win._triggerSingularityEvent = triggerEvent;
    win._singularityDiag = diag;

    return {
      enter,
      exit,
      clearInlineStyles,
      clearStatic,
      resizeSlider,
      update,
      renderActive,
      renderInactive,
      getPhase: () => singFx.phase,
      setEnergyMode,
      setIntroStyle,
      triggerEvent,
      diag,
    };
  }

  globalScope.createSingularityVfx = createSingularityVfx;
})();
