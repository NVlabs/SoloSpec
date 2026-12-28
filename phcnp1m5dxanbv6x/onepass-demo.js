(() => {
  "use strict";

  const BASE_CYCLE_MS = 10200;
  // Exact state-continuous OnePass sequence:
  //   Case 0 (init):  D enters as ALL 5 masks [m,m,m,m,m] -> accept 1 (reject #2) -> outputs [d3',d4',d5',m,m] (3 carried, 2 masks)
  //   Case 1 (acc 2): D enters with [d1,d2,d3,m,m]        -> accept 2 (reject #3) -> outputs [d4',d5',m,m,m]   (2 carried, 3 masks)
  //   Case 2 (acc 1): D enters with [d1,d2,m,m,m]         -> accept 1 (reject #2) -> outputs [d3',d4',d5',m,m] (3 carried, 2 masks)
  //   Then loops seamlessly: 1 -> 2 -> 1 -> 2 ... (accept 2 -> accept 1 -> accept 2 -> accept 1!)
  const CASES = [
    {
      name: "init", inCarried: 0, acceptCount: 1,
      prevProbs: [0.34, 0.27, 0.19, 0.12, 0.08], prevPicked: 1,
      probs:     [0.54, 0.24, 0.12, 0.06, 0.04], picked: 0,
    },
    {
      name: "acc2", inCarried: 3, acceptCount: 2,
      prevProbs: [0.54, 0.24, 0.12, 0.06, 0.04], prevPicked: 0,
      probs:     [0.32, 0.44, 0.14, 0.06, 0.04], picked: 1,
    },
    {
      name: "acc1", inCarried: 2, acceptCount: 1,
      prevProbs: [0.32, 0.44, 0.14, 0.06, 0.04], prevPicked: 1,
      probs:     [0.54, 0.24, 0.12, 0.06, 0.04], picked: 0,
    },
  ];

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => {
    const p = clamp(t, 0, 1);
    return p * p * (3 - 2 * p);
  };
  const smoother = (t) => {
    const p = clamp(t, 0, 1);
    return p * p * p * (p * (p * 6 - 15) + 10);
  };
  const easeOutBack = (t) => {
    const p = clamp(t, 0, 1);
    const c1 = 1.55;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(p - 1, 3) + c1 * Math.pow(p - 1, 2);
  };

  function mixRgb(c0, c1, f) {
    const t = clamp(f, 0, 1);
    return `rgb(${Math.round(c0[0] + (c1[0] - c0[0]) * t)},${Math.round(c0[1] + (c1[1] - c0[1]) * t)},${Math.round(c0[2] + (c1[2] - c0[2]) * t)})`;
  }

  // ==================== GEOMETRY (viewBox 0 0 820 382) ====================
  const N_TOK = 5;
  const TK = 24;

  const Y_TOP_RAIL = 21;
  const Y_IN = 86;
  const Y_LLM_TOP = 132;
  const Y_LLM_HDR = 158;
  const Y_LLM_BOT = 278;
  const Y_OUT = 326;

  const P_X = 104;
  const V_XS = [146, 176, 206, 236, 266]; // 5 verify slots: N+1 .. +5
  const D_XS = [312, 342, 372, 402, 432]; // 5 draft slots:  N+1 .. +5
  const V_CX = 206;
  const D_CX = 372;
  const DIV_X = 289;
  const LOOP_X = 478;
  const LAYER_YS = [176, 202, 228, 254];

  // Right column (aligned top-to-bottom with left column: y = 20 .. 362!)
  // Top card: VD-Attention Mask (288 x 226)
  const CARD_X = 516;
  const CARD_Y = 20;
  const CARD_W = 288;
  const CARD_H = 226;

  // Bottom card: Next-pass V & D from D' probability (288 x 106)
  const CARD2_X = 516;
  const CARD2_Y = 256;
  const CARD2_W = 288;
  const CARD2_H = 106;

  const M_X = 588;
  const M_Y = 66;
  const M_CELL = 11.8;
  const M_PITCH = 13.6;
  const M_GAP = 5.5;

  const colX = (j) => M_X + M_PITCH * j + (j > 0 ? M_GAP : 0) + (j > 5 ? M_GAP : 0);
  const rowY = (i) => M_Y + M_PITCH * i + (i > 4 ? M_GAP : 0);

  function shapedTravel(raw) {
    const p = clamp(raw, 0, 1);
    if (p < 0.28) return smooth(p / 0.28) * 0.36;
    if (p < 0.74) return lerp(0.36, 0.72, (p - 0.28) / 0.46);
    return lerp(0.72, 1.0, smooth((p - 0.74) / 0.26));
  }

  function tokenTile(cx, cy, size, fill, stroke, label, textColor, opts = {}) {
    const {
      shadow = false,
      highlight = true,
      dash = "",
      scale = 1,
      opacity = 1,
      rx = 5.5,
      fontSize = 9.8,
    } = opts;
    const w = size * scale;
    const x = cx - w / 2;
    const y = cy - w / 2;
    let s = `<g opacity="${opacity.toFixed(3)}">`;
    if (shadow) {
      s += `<rect x="${(x + 0.4).toFixed(1)}" y="${(y + 2.2).toFixed(1)}" width="${w.toFixed(1)}" height="${w.toFixed(1)}" rx="${rx}" fill="#142310" fill-opacity="0.11"/>`;
    }
    s += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${w.toFixed(1)}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="1.15" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
    if (highlight && w > 14) {
      s += `<line x1="${(x + 4).toFixed(1)}" y1="${(y + 1.4).toFixed(1)}" x2="${(x + w - 4).toFixed(1)}" y2="${(y + 1.4).toFixed(1)}" stroke="#ffffff" stroke-opacity="0.45" stroke-width="0.95" stroke-linecap="round"/>`;
    }
    if (label) {
      s += `<text x="${cx.toFixed(1)}" y="${(cy + fontSize * 0.36).toFixed(1)}" font-size="${(fontSize * scale).toFixed(1)}" font-weight="640" fill="${textColor}" text-anchor="middle" font-family="IBM Plex Mono, monospace">${label}</text>`;
    }
    s += `</g>`;
    return s;
  }

  function checkMark(cx, cy, scale = 1) {
    const a = 4.6 * scale;
    return `<path d="M ${(cx - a).toFixed(1)} ${(cy + 0.4 * scale).toFixed(1)} L ${(cx - 1.2 * scale).toFixed(1)} ${(cy + 3.8 * scale).toFixed(1)} L ${(cx + 5.0 * scale).toFixed(1)} ${(cy - 3.6 * scale).toFixed(1)}" fill="none" stroke="#2c6216" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>`;
  }

  function crossMark(cx, cy, scale = 1) {
    const a = 3.8 * scale;
    return `<path d="M ${(cx - a).toFixed(1)} ${(cy - a).toFixed(1)} L ${(cx + a).toFixed(1)} ${(cy + a).toFixed(1)} M ${(cx - a).toFixed(1)} ${(cy + a).toFixed(1)} L ${(cx + a).toFixed(1)} ${(cy - a).toFixed(1)}" fill="none" stroke="#b84a4a" stroke-width="1.8" stroke-linecap="round"/>`;
  }

  // Branch 1 path: shifted+masked D -> soft embed -> top D input
  function sampleLoopD(u) {
    const p = clamp(u, 0, 1);
    if (p < 0.14) return [lerp(446, LOOP_X, smooth(p / 0.14)), Y_OUT];
    if (p < 0.84) return [LOOP_X, lerp(Y_OUT, Y_IN, smooth((p - 0.14) / 0.70))];
    return [lerp(LOOP_X, 452, smooth((p - 0.84) / 0.16)), Y_IN];
  }

  // Branch 2 path: shifted+masked D -> argmax/sample -> top V input
  function sampleLoopV(u) {
    const p = clamp(u, 0, 1);
    const vDropX = 166;
    if (p < 0.10) return [lerp(446, LOOP_X, smooth(p / 0.10)), Y_OUT];
    if (p < 0.54) return [LOOP_X, lerp(Y_OUT, Y_TOP_RAIL, smooth((p - 0.10) / 0.44))];
    if (p < 0.90) return [lerp(LOOP_X, vDropX, smooth((p - 0.54) / 0.36)), Y_TOP_RAIL];
    return [vDropX, lerp(Y_TOP_RAIL, Y_IN - 22, smooth((p - 0.90) / 0.10))];
  }

  // Branch 3 path: bonus token emitted at rejected V[rejectIdx] -> left rail straight up into P!
  function sampleBonusToP(u, rejectIdx) {
    const p = clamp(u, 0, 1);
    const startX = V_XS[rejectIdx];
    const yDip = Y_OUT + 32;
    if (p < 0.14) return [startX, lerp(Y_OUT + 12, yDip, smooth(p / 0.14))];
    if (p < 0.38) return [lerp(startX, P_X, smooth((p - 0.14) / 0.24)), yDip];
    return [P_X, lerp(yDip, Y_IN + 18, smooth((p - 0.38) / 0.62))];
  }

  function renderFrame(svg, t, passCase, hoveredCell) {
    const { inCarried, acceptCount } = passCase;
    const rejectIdx = acceptCount;        // 1 (reject #2) or 2 (reject #3)
    const numKeep = N_TOK - 1 - rejectIdx; // 3 (when acc 1) or 2 (when acc 2)
    const keepStart = rejectIdx + 1;       // 2 (d3'..d5') or 3 (d4'..d5')
    const numMaskOut = N_TOK - numKeep;    // 2 (when acc 1) or 3 (when acc 2)

    const packPulse = smooth(t / 0.08) * (1 - smooth((t - 0.08) / 0.07));
    // Smooth bell pulse when returning caravan lands (rises 0.88..0.94, settles cleanly back to 0 by 0.995!)
    const arrivalPulse = smooth((t - 0.88) / 0.06) * (1 - smooth((t - 0.94) / 0.055));
    const topUpdated = t >= 0.92; // Top capsule updates cleanly under the arrival shimmer so t=0.999 === t=0.000 of next pass!

    const inLLM = t >= 0.10 && t <= 0.54;
    const fusePhase = clamp((t - 0.16) / 0.32, 0, 1);
    const fuseActive = t >= 0.15 && t <= 0.50;
    const fuseEnvelope = fuseActive
      ? smooth(fusePhase / 0.18) * (1 - smooth((fusePhase - 0.82) / 0.18))
      : 0;
    const dEnrichGlobal = smooth((t - 0.22) / 0.26);

    // Phase 3 sub-beats: verify -> discard up to reject -> shift surviving left to #1 -> pad [m] on right
    // Then smoothly fade bottom row & rails out during [0.90..0.985] so t=1.0 -> t=0.0 has ZERO jump!
    const outFadeOut = 1 - smooth((t - 0.90) / 0.085);
    const showOut = t >= 0.50 && outFadeOut > 0.01;
    const verifyPop = clamp((t - 0.50) / 0.09, 0, 1);
    const discardFade = smooth((t - 0.57) / 0.055);
    const shiftT = smooth((t - 0.61) / 0.085);
    const maskPadT = smooth((t - 0.68) / 0.06);

    // Phase 4: Next-pass V (sample) & Next-pass D (top-k mix) highlight + dual feedback loop
    const calcEnv = smooth((t - 0.69) / 0.055) * (1 - smooth((t - 0.92) / 0.07));
    const calcPhase = clamp((t - 0.70) / 0.22, 0, 1);
    const loopActive = t >= 0.76 && t < 0.97;
    const loopPhase = clamp((t - 0.76) / 0.20, 0, 1);

    // Integer 2.0 sweeps per cycle -> 100% C-infinity seamless across t=1.0 -> t=0.0!
    const waveCycle = (t * 2.0) % 1;
    const waveCol = lerp(-1.8, 12.6, waveCycle);
    const waveStrength = fuseActive ? 1.0 : 0.80;
    const railDashOffset = (-t * 64).toFixed(1);

    let s = `<defs>
      <filter id="op-soft-shadow" x="-12%" y="-12%" width="124%" height="132%">
        <feDropShadow dx="0" dy="2.2" stdDeviation="3" flood-color="#172414" flood-opacity="0.065"/>
      </filter>
      <marker id="op-arr-v" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M1 1.3 L6.8 4 L1 6.7 Z" fill="#6f808c"/>
      </marker>
      <marker id="op-arr-d" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M1 1.3 L6.8 4 L1 6.7 Z" fill="#2c6216"/>
      </marker>
      <marker id="op-arr-p" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M1 1.3 L6.8 4 L1 6.7 Z" fill="#9c7e4c"/>
      </marker>
      <linearGradient id="llm-slab-bg" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#f6f8f9"/>
        <stop offset="100%" stop-color="#edf1f3"/>
      </linearGradient>
      <linearGradient id="lora-bay-bg" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#eaf4e2" stop-opacity="0.72"/>
        <stop offset="100%" stop-color="#d7ebc7" stop-opacity="0.88"/>
      </linearGradient>
      <linearGradient id="vd-fuse-grad" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#8b9ca8" stop-opacity="0.22"/>
        <stop offset="35%" stop-color="#6fa246" stop-opacity="0.85"/>
        <stop offset="100%" stop-color="#2c6216" stop-opacity="0.98"/>
      </linearGradient>
      <linearGradient id="trail-v" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#98a7b2" stop-opacity="0"/>
        <stop offset="100%" stop-color="#98a7b2" stop-opacity="0.30"/>
      </linearGradient>
      <linearGradient id="trail-d" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#4e8a24" stop-opacity="0"/>
        <stop offset="100%" stop-color="#2c6216" stop-opacity="0.34"/>
      </linearGradient>
      <linearGradient id="attn-sheen" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#76b900" stop-opacity="0"/>
        <stop offset="45%" stop-color="#88c922" stop-opacity="0.22"/>
        <stop offset="65%" stop-color="#ffffff" stop-opacity="0.30"/>
        <stop offset="100%" stop-color="#76b900" stop-opacity="0"/>
      </linearGradient>
      <linearGradient id="capsule-arrival" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#76b900" stop-opacity="0"/>
        <stop offset="50%" stop-color="#6aa636" stop-opacity="0.24"/>
        <stop offset="100%" stop-color="#76b900" stop-opacity="0"/>
      </linearGradient>
    </defs>`;

    // ==================== 1. TOP: Dual Feedback Rail (Branch 2 -> V), Shared Positions & Packed Input ====================
    const vRailPath = `M ${LOOP_X} ${Y_IN} L ${LOOP_X} ${Y_TOP_RAIL + 6} Q ${LOOP_X} ${Y_TOP_RAIL} ${LOOP_X - 6} ${Y_TOP_RAIL} L 172 ${Y_TOP_RAIL} Q 166 ${Y_TOP_RAIL} 166 ${Y_TOP_RAIL + 6} L 166 ${Y_IN - 24}`;
    s += `<path d="${vRailPath}" fill="none" stroke="#6f808c" stroke-width="${(1.15 + (loopActive ? 0.55 : 0)).toFixed(2)}" stroke-dasharray="4 3" stroke-dashoffset="${loopActive ? (-loopPhase * 56).toFixed(1) : "0"}" marker-end="url(#op-arr-v)" opacity="${(0.45 + (loopActive ? 0.55 : 0)).toFixed(2)}"/>`;
    s += `<rect x="274" y="0.5" width="114" height="13.5" rx="3.5" fill="${loopActive ? "#eef4f8" : "#ffffff"}" stroke="${loopActive ? "#9eb2c0" : "transparent"}" stroke-width="0.8"/>`;
    s += `<text x="331" y="10.2" font-size="8.2" font-weight="620" fill="${loopActive ? "#2f4452" : "#788892"}" text-anchor="middle" font-family="IBM Plex Mono, monospace">sample → next V</text>`;

    // Shared position IDs: N | N+1 +2 +3 +4 +5 | N+1 +2 +3 +4 +5
    s += `<text x="78" y="55" font-size="9.0" fill="#929990" text-anchor="end" font-family="IBM Plex Mono, monospace">pos</text>`;
    s += `<text x="${P_X}" y="55" font-size="9.0" fill="#82745d" text-anchor="middle" font-family="IBM Plex Mono, monospace">N</text>`;
    ["N+1", "+2", "+3", "+4", "+5"].forEach((lbl, i) => {
      const posHi = packPulse > 0.05 ? mixRgb([95, 110, 120], [44, 98, 22], packPulse) : "#5d6c77";
      s += `<text x="${V_XS[i]}" y="55" font-size="8.8" fill="${posHi}" text-anchor="middle" font-family="IBM Plex Mono, monospace">${lbl}</text>`;
      s += `<text x="${D_XS[i]}" y="55" font-size="8.8" fill="#2c6216" font-weight="620" text-anchor="middle" font-family="IBM Plex Mono, monospace">${lbl}</text>`;
    });

    const brAlpha = (0.58 + 0.42 * packPulse).toFixed(2);
    s += `<path d="M ${V_CX} 44 V 35 H ${D_CX} V 44" fill="none" stroke="#4f7e2d" stroke-width="${(1 + 0.35 * packPulse).toFixed(2)}" opacity="${brAlpha}"/>`;
    s += `<rect x="${(V_CX + D_CX) / 2 - 29}" y="28" width="58" height="13" rx="3" fill="${packPulse > 0.2 ? "#eef5e6" : "#ffffff"}"/>`;
    s += `<text x="${(V_CX + D_CX) / 2}" y="37.5" font-size="8.5" font-weight="620" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace">same pos</text>`;

    // Packed input capsule [ P | V1..V5 | D1..D5 (with exact carried drafts + trailing [m] masks!) ]
    s += `<text x="78" y="${Y_IN + 3.5}" font-size="9.6" fill="#6b7268" text-anchor="end">packed input</text>`;
    s += `<rect x="84" y="${Y_IN - 20}" width="368" height="40" rx="8.5" fill="#f7faf4" stroke="${arrivalPulse > 0.15 ? "#76a947" : "#cddcc0"}" stroke-width="${(1.1 + arrivalPulse * 0.5).toFixed(2)}"/>`;

    if (arrivalPulse > 0.04) {
      const shX = lerp(430, 120, clamp(arrivalPulse, 0, 1));
      s += `<clipPath id="cap-clip"><rect x="84" y="${Y_IN - 20}" width="368" height="40" rx="8.5"/></clipPath>`;
      s += `<rect x="${shX.toFixed(1)}" y="${Y_IN - 20}" width="110" height="40" fill="url(#capsule-arrival)" clip-path="url(#cap-clip)"/>`;
    }

    s += `<line x1="125" y1="${Y_IN - 12}" x2="125" y2="${Y_IN + 12}" stroke="#d3dccb" stroke-width="1"/>`;
    s += `<line x1="${DIV_X}" y1="${Y_IN - 12}" x2="${DIV_X}" y2="${Y_IN + 12}" stroke="#d3dccb" stroke-width="1"/>`;

    const ghostAlpha = inLLM ? 0.24 : 1;
    const pFill = arrivalPulse > 0.2 ? "#ebe0cb" : "#f2ece0";
    const pStroke = arrivalPulse > 0.2 ? "#9c7e4c" : "#c7baa2";
    s += tokenTile(P_X, Y_IN, TK, pFill, pStroke, arrivalPulse > 0.35 ? "P+" : "P", "#6e614b");

    const shownCarried = topUpdated ? numKeep : inCarried;
    // Highlight destination V & D group boxes in top packed input as next-pass tokens arrive!
    if (arrivalPulse > 0.04) {
      s += `<rect x="${(V_XS[0] - TK / 2 - 3).toFixed(1)}" y="${(Y_IN - TK / 2 - 3).toFixed(1)}" width="${(V_XS[N_TOK - 1] - V_XS[0] + TK + 6).toFixed(1)}" height="${(TK + 6).toFixed(1)}" rx="7" fill="#dce7ee" fill-opacity="${(arrivalPulse * 0.45).toFixed(2)}" stroke="#607380" stroke-width="1.35" stroke-opacity="${(arrivalPulse * 0.92).toFixed(2)}"/>`;
      s += `<rect x="${(D_XS[0] - TK / 2 - 3).toFixed(1)}" y="${(Y_IN - TK / 2 - 3).toFixed(1)}" width="${(D_XS[N_TOK - 1] - D_XS[0] + TK + 6).toFixed(1)}" height="${(TK + 6).toFixed(1)}" rx="7" fill="#dff0d2" fill-opacity="${(arrivalPulse * 0.55).toFixed(2)}" stroke="#2c6216" stroke-width="1.35" stroke-opacity="${(arrivalPulse * 0.95).toFixed(2)}"/>`;
    }
    V_XS.forEach((x, i) => {
      if (shownCarried > 0 && i >= shownCarried) {
        s += tokenTile(x, Y_IN, TK, "#ffffff", "#93a4b0", "m", "#586a76", { opacity: ghostAlpha, dash: "3 2", fontSize: 9.2 });
      } else {
        const vLbl = shownCarried > 0 ? `v${i + 1}` : "?";
        const vFill = arrivalPulse > 0.2 ? "#dce6ee" : "#e9eef2";
        const vStroke = arrivalPulse > 0.2 ? "#607380" : "#b0bcc5";
        s += tokenTile(x, Y_IN, TK, vFill, vStroke, vLbl, "#3c4d59", { opacity: ghostAlpha, fontSize: 9.0 });
      }
    });
    D_XS.forEach((x, i) => {
      const isMaskSlot = i >= shownCarried;
      if (isMaskSlot) {
        s += tokenTile(x, Y_IN, TK, "#ffffff", "#8eb074", "m", "#466e2c", { opacity: ghostAlpha, dash: "3 2", fontSize: 9.2 });
      } else {
        const dFill = arrivalPulse > 0.2 ? "#2b6215" : "#447e25";
        s += tokenTile(x, Y_IN, TK, dFill, "#285814", `d${i + 1}`, "#ffffff", { opacity: ghostAlpha, fontSize: 8.8 });
      }
    });

    // Vertical entry & exit guide rails
    s += `<line x1="${V_CX}" y1="${Y_IN + 21}" x2="${V_CX}" y2="${Y_LLM_TOP - 4}" stroke="#8c9ba5" stroke-width="1.15" marker-end="url(#op-arr-v)"/>`;
    s += `<line x1="${D_CX}" y1="${Y_IN + 21}" x2="${D_CX}" y2="${Y_LLM_TOP - 4}" stroke="#2c6216" stroke-width="1.15" marker-end="url(#op-arr-d)"/>`;
    s += `<line x1="${V_CX}" y1="${Y_LLM_BOT + 1}" x2="${V_CX}" y2="${Y_OUT - 18}" stroke="#8c9ba5" stroke-width="1.15" marker-end="url(#op-arr-v)"/>`;
    s += `<line x1="${D_CX}" y1="${Y_LLM_BOT + 1}" x2="${D_CX}" y2="${Y_OUT - 18}" stroke="#2c6216" stroke-width="1.15" marker-end="url(#op-arr-d)"/>`;

    // ==================== 2. MIDDLE-LEFT: Multi-Layer Unified LLM Slab (5 V | 5 D) ====================
    s += `<g filter="url(#op-soft-shadow)">
      <rect x="128" y="${Y_LLM_TOP}" width="324" height="${Y_LLM_BOT - Y_LLM_TOP}" rx="10" fill="url(#llm-slab-bg)" stroke="#c6cfd5" stroke-width="1.15"/>
    </g>`;

    const loraGlow = fuseEnvelope;
    s += `<rect x="${DIV_X + 6}" y="${Y_LLM_HDR + 2}" width="152" height="${Y_LLM_BOT - Y_LLM_HDR - 8}" rx="7" fill="url(#lora-bay-bg)" stroke="#72a647" stroke-width="${(0.85 + loraGlow * 0.75).toFixed(2)}" stroke-opacity="${(0.38 + loraGlow * 0.5).toFixed(2)}"/>`;

    // LLM Header Bar
    s += `<line x1="138" y1="${Y_LLM_HDR - 1}" x2="442" y2="${Y_LLM_HDR - 1}" stroke="#d6dde2" stroke-width="0.85"/>`;
    s += `<text x="${DIV_X}" y="${Y_LLM_TOP + 18}" font-size="12" font-weight="680" fill="#181b18" text-anchor="middle">LLM</text>`;

    s += `<rect x="138" y="${Y_LLM_TOP + 6.5}" width="50" height="15.5" rx="4" fill="#e5eaee" stroke="#cbd4da" stroke-width="0.75"/>`;
    s += `<text x="163" y="${Y_LLM_TOP + 17.2}" font-size="8.4" font-weight="580" fill="#54636e" text-anchor="middle" font-family="IBM Plex Mono, monospace">frozen</text>`;

    const loraChipFill = mixRgb([49, 106, 25], [33, 82, 16], loraGlow);
    s += `<rect x="362" y="${Y_LLM_TOP + 6.5}" width="80" height="15.5" rx="4" fill="${loraChipFill}"/>`;
    s += `<text x="402" y="${Y_LLM_TOP + 17.2}" font-size="8.4" font-weight="620" fill="#ffffff" text-anchor="middle" font-family="IBM Plex Mono, monospace">Partial LoRA</text>`;

    s += `<line x1="${DIV_X}" y1="${Y_LLM_HDR + 2}" x2="${DIV_X}" y2="${Y_LLM_BOT - 6}" stroke="#b6c2c9" stroke-width="1" stroke-dasharray="3 3"/>`;

    const meanRaw = clamp((t - 0.11) / 0.40, 0, 1);
    const meanCurY = lerp(Y_IN, Y_OUT, shapedTravel(meanRaw));

    // 4 Transformer Layer Strata + Right-margin LoRA bypass nodes
    s += `<line x1="444" y1="${LAYER_YS[0]}" x2="444" y2="${LAYER_YS[3]}" stroke="#98be78" stroke-width="1.15" stroke-dasharray="2 2" opacity="0.65"/>`;
    LAYER_YS.forEach((ly, li) => {
      const dist = Math.abs(meanCurY - ly);
      const hit = inLLM ? Math.exp(-(dist * dist) / 240) : 0;

      s += `<rect x="134" y="${ly - 8.5}" width="149" height="17" rx="4" fill="#dce3e8" fill-opacity="${(0.18 + hit * 0.42).toFixed(2)}"/>`;
      s += `<rect x="${DIV_X + 10}" y="${ly - 8.5}" width="129" height="17" rx="4" fill="#5d9632" fill-opacity="${(0.06 + hit * 0.20).toFixed(2)}"/>`;
      s += `<text x="137.5" y="${ly + 2.8}" font-size="7.0" font-weight="${hit > 0.4 ? "620" : "480"}" fill="${hit > 0.4 ? "#44545f" : "#96a3ac"}" font-family="IBM Plex Mono, monospace">L${li + 1}</text>`;

      const nodeR = 2.4 + hit * 1.4;
      if (hit > 0.15) {
        s += `<circle cx="444" cy="${ly}" r="${(nodeR + 3).toFixed(1)}" fill="#6aa636" fill-opacity="${(hit * 0.28).toFixed(2)}"/>`;
      }
      s += `<circle cx="444" cy="${ly}" r="${nodeR.toFixed(1)}" fill="${mixRgb([164, 198, 136], [44, 98, 22], hit)}" stroke="#ffffff" stroke-width="0.85"/>`;
    });

    // ==================== 3. ANIMATED 5+5 TOKENS + RIGHTWARD V -> D FUSION ====================
    if (inLLM) {
      const vYs = V_XS.map((_, i) => lerp(Y_IN, Y_OUT, shapedTravel((t - 0.11 - i * 0.008) / 0.39)));
      const dYs = D_XS.map((_, i) => lerp(Y_IN, Y_OUT, shapedTravel((t - 0.11 - i * 0.008) / 0.39)));

      V_XS.forEach((x, i) => {
        const cy = vYs[i];
        const trH = Math.min(20, Math.max(0, cy - Y_IN - 5));
        if (trH > 3) s += `<rect x="${(x - 5.5).toFixed(1)}" y="${(cy - trH - 5).toFixed(1)}" width="11" height="${trH.toFixed(1)}" rx="5" fill="url(#trail-v)"/>`;
      });
      D_XS.forEach((x, i) => {
        const cy = dYs[i];
        const trH = Math.min(22, Math.max(0, cy - Y_IN - 5));
        if (trH > 3) s += `<rect x="${(x - 5.5).toFixed(1)}" y="${(cy - trH - 5).toFixed(1)}" width="11" height="${trH.toFixed(1)}" rx="5" fill="url(#trail-d)"/>`;
      });

      if (fuseEnvelope > 0.01) {
        for (let i = 0; i < N_TOK; i++) {
          const sx = V_XS[i] + 8;
          const sy = vYs[i];
          const ex = D_XS[i] - 8;
          const ey = dYs[i];
          const ctrlX = DIV_X + 2;
          const ctrlY = (sy + ey) * 0.5 - 12 - i * 4.6;

          s += `<path d="M ${sx} ${sy.toFixed(1)} Q ${ctrlX} ${ctrlY.toFixed(1)} ${ex} ${ey.toFixed(1)}" fill="none" stroke="#6ea640" stroke-width="3.2" stroke-linecap="round" opacity="${(fuseEnvelope * 0.11).toFixed(2)}"/>`;
          s += `<path d="M ${sx} ${sy.toFixed(1)} Q ${ctrlX} ${ctrlY.toFixed(1)} ${ex} ${ey.toFixed(1)}" fill="none" stroke="url(#vd-fuse-grad)" stroke-width="1.35" stroke-linecap="round" opacity="${(fuseEnvelope * 0.78).toFixed(2)}"/>`;

          for (let k = 0; k < 2; k++) {
            const rawU = (fusePhase * 1.9 - i * 0.13 + k * 0.5) % 1;
            const u = rawU < 0 ? rawU + 1 : rawU;
            const eU = smooth(u);
            const alpha = fuseEnvelope * Math.sin(eU * Math.PI);
            if (alpha > 0.03) {
              for (let tail = 2; tail >= 0; tail--) {
                const tu = clamp(eU - tail * 0.05, 0, 1);
                const px = (1 - tu) * (1 - tu) * sx + 2 * (1 - tu) * tu * ctrlX + tu * tu * ex;
                const py = (1 - tu) * (1 - tu) * sy + 2 * (1 - tu) * tu * ctrlY + tu * tu * ey;
                const r = (2.8 - tail * 0.7) * (0.85 + 0.25 * Math.sin(eU * Math.PI));
                const col = mixRgb([124, 142, 155], [44, 98, 22], tu);
                s += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${r.toFixed(1)}" fill="${col}" opacity="${(alpha * (1 - tail * 0.30)).toFixed(2)}"/>`;
              }
              const hx = (1 - eU) * (1 - eU) * sx + 2 * (1 - eU) * eU * ctrlX + eU * eU * ex;
              const hy = (1 - eU) * (1 - eU) * sy + 2 * (1 - eU) * eU * ctrlY + eU * eU * ey;
              s += `<circle cx="${hx.toFixed(1)}" cy="${hy.toFixed(1)}" r="1.0" fill="#ffffff" opacity="${(alpha * 0.85).toFixed(2)}"/>`;
            }
          }
        }

        const tagY = meanCurY - 40;
        s += `<rect x="${DIV_X - 19}" y="${tagY.toFixed(1)}" width="38" height="13.5" rx="3.5" fill="#eef6e7" stroke="#b6d19e" stroke-width="0.85" opacity="${(fuseEnvelope * 0.96).toFixed(2)}"/>`;
        s += `<text x="${DIV_X}" y="${(tagY + 9.4).toFixed(1)}" font-size="8.0" font-weight="660" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${(fuseEnvelope * 0.96).toFixed(2)}">V → D</text>`;

        s += `<path d="M 452 ${meanCurY.toFixed(1)} C 482 ${meanCurY.toFixed(1)}, 488 148, ${CARD_X - 2} 148" fill="none" stroke="#6aa636" stroke-width="1.1" stroke-dasharray="3 3" stroke-dashoffset="${railDashOffset}" opacity="${(fuseEnvelope * 0.52).toFixed(2)}"/>`;
        s += `<circle cx="${CARD_X - 2}" cy="148" r="2.4" fill="#2c6216" opacity="${(fuseEnvelope * 0.72).toFixed(2)}"/>`;
      }

      // Descending V tokens (5 frozen tiles; on subsequent passes, trailing slots carry dashed slate [m]!)
      V_XS.forEach((x, i) => {
        if (inCarried > 0 && i >= inCarried) {
          s += tokenTile(x, vYs[i], TK - 1, "#ffffff", "#8d9da8", "m", "#586a76", { shadow: true, dash: "3 2", fontSize: 9.0 });
        } else {
          const vLbl = inCarried > 0 ? `v${i + 1}` : "?";
          s += tokenTile(x, vYs[i], TK - 1, "#ecf0f3", "#8d9da8", vLbl, "#43535f", { shadow: true, fontSize: 9.0 });
        }
      });

      // Descending D tokens: slots >= inCarried ENTER as dashed [m] masks and hydrate into rich emerald d' during V -> D fusion!
      D_XS.forEach((x, idx) => {
        const cy = dYs[idx];
        const startedMask = idx >= inCarried;
        const localEnrich = clamp(dEnrichGlobal * 1.18 - idx * 0.05, 0, 1);
        const rippleCycle = (fusePhase * 1.9 - idx * 0.13) % 1;
        if (fuseEnvelope > 0.05 && rippleCycle > 0.72) {
          const rp = (rippleCycle - 0.72) / 0.28;
          const expand = rp * 5.2;
          s += `<rect x="${(x - TK / 2 - expand).toFixed(1)}" y="${(cy - TK / 2 - expand).toFixed(1)}" width="${(TK + expand * 2).toFixed(1)}" height="${(TK + expand * 2).toFixed(1)}" rx="${(6 + expand * 0.35).toFixed(1)}" fill="none" stroke="#6aa636" stroke-width="1.25" opacity="${((1 - rp) * fuseEnvelope * 0.70).toFixed(2)}"/>`;
        }

        if (startedMask) {
          // Smoothly morphs from dashed white [m] mask -> rich emerald d' as it absorbs V -> D cues!
          const dFill = mixRgb([255, 255, 255], [35, 86, 18], localEnrich);
          const dStroke = mixRgb([142, 176, 116], [23, 60, 11], localEnrich);
          const txtCol = localEnrich > 0.45 ? "#ffffff" : "#466e2c";
          const dLbl = localEnrich > 0.52 ? `d${idx + 1}′` : "m";
          s += tokenTile(x, cy, TK - 1, dFill, dStroke, dLbl, txtCol, {
            shadow: true,
            dash: localEnrich < 0.42 ? "3 2" : "",
            fontSize: localEnrich > 0.52 ? 8.4 : 9.0,
          });
        } else {
          // Carried soft draft refines from sage d_i -> deep emerald d_i'
          const dFill = mixRgb([86, 140, 52], [35, 86, 18], localEnrich);
          const dStroke = mixRgb([50, 98, 26], [23, 60, 11], localEnrich);
          const dLbl = localEnrich > 0.46 ? `d${idx + 1}′` : `d${idx + 1}`;
          s += tokenTile(x, cy, TK - 1, dFill, dStroke, dLbl, "#ffffff", { shadow: true, fontSize: 8.4 });
        }
      });
    }

    // ==================== 4. BOTTOM: Verify (accept 1 or 2, reject next + bonus!) + Shift to #1 + Pad [m] ====================
    s += `<text x="90" y="${Y_OUT + 3.5}" font-size="9.4" fill="#5b6a75" text-anchor="end">verify / shift</text>`;

    // Subtle empty slot guides on BOTH V and D output rows so the stage stays completely calm & zero-jump across passes!
    V_XS.forEach((x) => {
      s += `<rect x="${(x - TK / 2).toFixed(1)}" y="${(Y_OUT - TK / 2).toFixed(1)}" width="${TK}" height="${TK}" rx="5.5" fill="none" stroke="#e3e7ea" stroke-width="0.9" stroke-dasharray="2.5 2.5"/>`;
    });
    D_XS.forEach((x) => {
      s += `<rect x="${(x - TK / 2).toFixed(1)}" y="${(Y_OUT - TK / 2).toFixed(1)}" width="${TK}" height="${TK}" rx="5.5" fill="none" stroke="#dde4d8" stroke-width="0.9" stroke-dasharray="2.5 2.5"/>`;
    });

    // 4a. Left side: Verified V tokens (smoothly appear at t>=0.54 and fade cleanly to 0 before t=1.0 -> ZERO jump!)
    if (showOut) {
      V_XS.forEach((x, i) => {
        const pop = easeOutBack(clamp((verifyPop - i * 0.10) / 0.42, 0, 1));
        const sc = lerp(0.84, 1.0, pop);
        const op = clamp((verifyPop - i * 0.10) / 0.24, 0, 1) * outFadeOut;
        const burst = clamp((verifyPop - i * 0.10) / 0.45, 0, 1);
        if (op < 0.01) return;

        if (i < rejectIdx) {
          if (burst > 0.02 && burst < 0.95) {
            s += `<circle cx="${x}" cy="${Y_OUT}" r="${(12 + burst * 7).toFixed(1)}" fill="none" stroke="#6aa636" stroke-width="1.2" opacity="${((1 - burst) * 0.55 * outFadeOut).toFixed(2)}"/>`;
          }
          s += tokenTile(x, Y_OUT, TK, "#edf3ea", "#9ec08a", "", "", { scale: sc, opacity: op });
          s += `<g opacity="${op.toFixed(2)}">${checkMark(x, Y_OUT, sc)}</g>`;
        } else if (i === rejectIdx) {
          if (burst > 0.02 && burst < 0.95) {
            s += `<circle cx="${x}" cy="${Y_OUT}" r="${(12 + burst * 7).toFixed(1)}" fill="none" stroke="#d48c8c" stroke-width="1.2" opacity="${((1 - burst) * 0.55 * outFadeOut).toFixed(2)}"/>`;
          }
          s += tokenTile(x, Y_OUT, TK, "#fdf2f2", "#d48c8c", "", "", { dash: "3.2 2.2", scale: sc, opacity: op });
          s += `<g opacity="${op.toFixed(2)}">${crossMark(x, Y_OUT, sc)}</g>`;
        } else {
          s += tokenTile(x, Y_OUT, TK, "#f3f5f6", "#cfd6db", "—", "#a4b0b8", { dash: "2.5 2.5", scale: sc, opacity: op * 0.80, highlight: false, fontSize: 9.5 });
        }
      });

      if (verifyPop > 0.4) {
        const lbA = smooth((verifyPop - 0.35) / 0.35) * outFadeOut;
        const okMidX = (V_XS[0] + V_XS[rejectIdx - 1]) / 2;
        s += `<text x="${okMidX}" y="${Y_OUT + 22}" font-size="7.5" font-weight="580" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${lbA.toFixed(2)}">${acceptCount === 1 ? "ok" : `${acceptCount} ok`}</text>`;
        s += `<text x="${V_XS[rejectIdx]}" y="${Y_OUT + 22}" font-size="7.5" font-weight="620" fill="#9c7e4c" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${lbA.toFixed(2)}">✗+bonus</text>`;
        const discMidX = (V_XS[rejectIdx + 1] + V_XS[N_TOK - 1]) / 2;
        s += `<text x="${discMidX}" y="${Y_OUT + 22}" font-size="7.2" fill="#95a1a9" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${(lbA * 0.88).toFixed(2)}">discarded</text>`;
      }
    }

    // Left-side feedback rail: ONLY appears after verification (t >= 0.54) and fades smoothly out before t=1.0!
    const bonusRailAlpha = smooth((t - 0.54) / 0.07) * outFadeOut;
    if (bonusRailAlpha > 0.01) {
      const yDip = Y_OUT + 32;
      const bonusStartX = V_XS[rejectIdx];
      const bonusRailPath = `M ${bonusStartX} ${Y_OUT + 25} L ${bonusStartX} ${yDip - 4} Q ${bonusStartX} ${yDip} ${bonusStartX - 4} ${yDip} L ${P_X + 6} ${yDip} Q ${P_X} ${yDip} ${P_X} ${yDip - 6} L ${P_X} ${Y_IN + 23}`;
      const railOp = bonusRailAlpha * (loopActive ? 0.95 : 0.62);
      s += `<path d="${bonusRailPath}" fill="none" stroke="#9c7e4c" stroke-width="${(1.15 + (loopActive ? 0.35 : 0)).toFixed(2)}" stroke-dasharray="4 3" stroke-dashoffset="${loopActive ? (-loopPhase * 56).toFixed(1) : "0"}" marker-end="url(#op-arr-p)" opacity="${railOp.toFixed(2)}"/>`;
      s += `<text x="${P_X - 10}" y="206" font-size="8.4" font-weight="580" fill="#8b6f40" text-anchor="middle" font-family="IBM Plex Mono, monospace" transform="rotate(-90 ${P_X - 10} 206)" opacity="${(bonusRailAlpha * (loopActive ? 0.98 : 0.72)).toFixed(2)}">accept + bonus → P</text>`;
    }

    if (loopActive) {
      const bu = clamp((loopPhase - 0.02) / 0.84, 0, 1);
      if (bu > 0.01 && bu < 0.99) {
        const alpha = Math.sin(bu * Math.PI);
        const [wx, wy] = sampleBonusToP(bu - 0.035, rejectIdx);
        s += `<circle cx="${wx.toFixed(1)}" cy="${wy.toFixed(1)}" r="3.4" fill="#c9a870" opacity="${(alpha * 0.38).toFixed(2)}"/>`;
        const [bx, by] = sampleBonusToP(bu, rejectIdx);
        s += tokenTile(bx, by, 15, "#f3e7d0", "#9c7e4c", "b", "#6e552c", {
          rx: 4,
          opacity: Math.min(1, alpha * 1.45),
          highlight: false,
          fontSize: 8.2,
        });
      }
    }

    // 4b. Right side: D Output -> Discard up to reject -> Shift surviving LEFT to #1 -> Pad [m] on right!
    if (showOut) {
      const deadAlpha = clamp(verifyPop / 0.35, 0, 1) * (1 - smooth((t - 0.58) / 0.06)) * outFadeOut;
      if (deadAlpha > 0.02) {
        for (let i = 0; i <= rejectIdx; i++) {
          const dropY = Y_OUT + discardFade * 7;
          s += tokenTile(D_XS[i], dropY, TK, "#d9e4d2", "#b7c7ad", `d${i + 1}′`, "#6f8266", { opacity: deadAlpha, dash: "2.5 2", fontSize: 8.3, highlight: false });
        }
      }

      // Surviving drafts glide left to slots 0..numKeep-1 (starting at #1)
      for (let k = 0; k < numKeep; k++) {
        const origIdx = keepStart + k;
        const destIdx = k;
        const curX = lerp(D_XS[origIdx], D_XS[destIdx], shiftT);
        const hopY = Y_OUT - Math.sin(shiftT * Math.PI) * (5 + (origIdx - destIdx) * 0.8);
        const pop = easeOutBack(clamp((verifyPop - origIdx * 0.05) / 0.36, 0, 1));
        const sc = lerp(0.86, 1.0, pop);
        const op = clamp((verifyPop - origIdx * 0.05) / 0.22, 0, 1) * outFadeOut;
        if (op < 0.01) continue;

        if (shiftT > 0.04 && shiftT < 0.96) {
          s += `<line x1="${(curX + 12).toFixed(1)}" y1="${hopY.toFixed(1)}" x2="${(curX + 26).toFixed(1)}" y2="${hopY.toFixed(1)}" stroke="#6aa636" stroke-width="2" stroke-linecap="round" opacity="${(Math.sin(shiftT * Math.PI) * 0.45 * outFadeOut).toFixed(2)}"/>`;
        }
        s += tokenTile(curX, hopY, TK, "#2a6015", "#1c440d", `d${origIdx + 1}′`, "#ffffff", { scale: sc, opacity: op, shadow: true, fontSize: 8.3 });
      }

      // Pad [m] mask tokens on the right for vacated slots [numKeep .. 4]
      if (maskPadT > 0.01) {
        for (let mi = 0; mi < numMaskOut; mi++) {
          const slotIdx = numKeep + mi;
          const p = clamp((maskPadT - mi * (0.34 / Math.max(1, numMaskOut))) / 0.66, 0, 1);
          const op = clamp(p * 1.4, 0, 1) * outFadeOut;
          if (op > 0.01) {
            const ep = easeOutBack(p);
            const mx = D_XS[slotIdx] + (1 - smooth(p)) * 18;
            s += tokenTile(mx, Y_OUT, TK, "#ffffff", "#7ea362", "m", "#3e6924", {
              scale: lerp(0.76, 1.0, ep),
              opacity: op,
              dash: "3 2",
              fontSize: 9.2,
              shadow: p > 0.5,
            });
          }
        }
      }

      const keepLbl = `d${keepStart + 1}′..d5′`;
      if (maskPadT > 0.35) {
        s += `<text x="${D_CX}" y="${Y_OUT + 22}" font-size="7.6" font-weight="600" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${(smooth((maskPadT - 0.3) / 0.5) * outFadeOut).toFixed(2)}">shifted to #1 + ${numMaskOut}×[m]</text>`;
      } else if (shiftT > 0.08) {
        s += `<text x="${D_CX}" y="${Y_OUT + 22}" font-size="7.6" font-weight="600" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${outFadeOut.toFixed(2)}">← shift ${keepLbl} to #1</text>`;
      } else if (verifyPop > 0.4) {
        s += `<text x="${D_CX}" y="${Y_OUT + 22}" font-size="7.5" fill="#6d7c66" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${outFadeOut.toFixed(2)}">keep ${keepLbl} after reject</text>`;
      }
    }

    // ==================== 4c. DUAL RIGHT-SIDE FEEDBACK LOOP (-> D with carried+masks & -> V sampled) ====================
    const dRailPath = `M 446 ${Y_OUT} L ${LOOP_X - 6} ${Y_OUT} Q ${LOOP_X} ${Y_OUT} ${LOOP_X} ${Y_OUT - 6} L ${LOOP_X} ${Y_IN + 6} Q ${LOOP_X} ${Y_IN} ${LOOP_X - 6} ${Y_IN} L 456 ${Y_IN}`;
    s += `<path d="${dRailPath}" fill="none" stroke="#2c6216" stroke-width="${(1.3 + (loopActive ? 0.35 : 0)).toFixed(2)}" stroke-dasharray="4.5 3.5" stroke-dashoffset="${loopActive ? (-loopPhase * 56).toFixed(1) : "0"}" marker-end="url(#op-arr-d)" opacity="${(0.54 + (loopActive ? 0.46 : 0)).toFixed(2)}"/>`;
    s += `<circle cx="${LOOP_X}" cy="${Y_IN}" r="${loopActive ? 3.2 : 2.3}" fill="#2c6216" opacity="${loopActive ? "0.95" : "0.55"}"/>`;
    s += `<text x="${LOOP_X + 10}" y="205" font-size="8.4" font-weight="580" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace" transform="rotate(-90 ${LOOP_X + 10} 205)" opacity="${(0.68 + (loopActive ? 0.32 : 0)).toFixed(2)}">top-k emb mix + [m] → D</text>`;

    if (loopActive) {
      // Branch 1 caravan: carries ALL 5 slots ([d..., m...]) back into next pass's D!
      for (let b = 0; b < N_TOK; b++) {
        const u = clamp((loopPhase - b * 0.062) / 0.68, 0, 1);
        if (u > 0.01 && u < 0.99) {
          const alpha = Math.sin(u * Math.PI);
          const isMask = b >= numKeep;
          const [lx, ly] = sampleLoopD(u);
          if (!isMask) {
            const [wx, wy] = sampleLoopD(u - 0.030);
            s += `<circle cx="${wx.toFixed(1)}" cy="${wy.toFixed(1)}" r="3.1" fill="#6aa636" opacity="${(alpha * 0.32).toFixed(2)}"/>`;
          }
          s += tokenTile(lx, ly, 15, isMask ? "#ffffff" : "#2c6216", isMask ? "#6c9253" : "#1c440d", isMask ? "m" : `d${b + 1}`, isMask ? "#3e6924" : "#ffffff", {
            rx: 3.8,
            opacity: Math.min(1, alpha * 1.4),
            highlight: false,
            dash: isMask ? "2 1.5" : "",
            fontSize: 6.8,
          });
        }
      }

      // Branch 2 caravan: carries sampled surviving tokens + trailing [m] masks -> top V!
      for (let b = 0; b < N_TOK; b++) {
        const u = clamp((loopPhase - 0.05 - b * 0.062) / 0.72, 0, 1);
        if (u > 0.01 && u < 0.99) {
          const alpha = Math.sin(u * Math.PI);
          const isMask = b >= numKeep;
          const [lx, ly] = sampleLoopV(u);
          if (!isMask) {
            const [wx, wy] = sampleLoopV(u - 0.028);
            s += `<circle cx="${wx.toFixed(1)}" cy="${wy.toFixed(1)}" r="3.0" fill="#8fa0ac" opacity="${(alpha * 0.30).toFixed(2)}"/>`;
          }
          s += tokenTile(lx, ly, 15, isMask ? "#ffffff" : "#5a6f7e", isMask ? "#8395a1" : "#3f5361", isMask ? "m" : `v${b + 1}`, isMask ? "#526470" : "#ffffff", {
            rx: 3.8,
            opacity: Math.min(1, alpha * 1.4),
            highlight: false,
            dash: isMask ? "2 1.5" : "",
            fontSize: 6.8,
          });
        }
      }
    }

    // ==================== 5. RIGHT SIDE: Sculptural 10x11 VD-Attention Card + Left-to-Right Wave ====================
    s += `<g filter="url(#op-soft-shadow)">
      <rect x="${CARD_X}" y="${CARD_Y}" width="${CARD_W}" height="${CARD_H}" rx="10" fill="#fafcf9" stroke="#e2e7df" stroke-width="1"/>
    </g>`;

    s += `<text x="${CARD_X + 14}" y="${CARD_Y + 20}" font-size="10.2" font-weight="640" fill="#1b201a">VD-Attention Mask</text>`;
    const dirPulse = 0.56 + 0.44 * Math.sin(waveCycle * Math.PI * 2);
    s += `<rect x="${CARD_X + CARD_W - 76}" y="${CARD_Y + 9.5}" width="62" height="14.5" rx="7" fill="#eef5e6" stroke="#cde0bc" stroke-width="0.75"/>`;
    s += `<text x="${CARD_X + CARD_W - 45}" y="${CARD_Y + 19.3}" font-size="7.5" font-weight="620" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace" opacity="${dirPulse.toFixed(2)}">P → V → D</text>`;

    const pWave = Math.exp(-(0 - waveCol) * (0 - waveCol) / 2.2);
    const vWave = Math.exp(-(3 - waveCol) * (3 - waveCol) / 4.2);
    const dWave = Math.exp(-(8 - waveCol) * (8 - waveCol) / 4.2);

    s += `<text x="${colX(0) + M_CELL / 2}" y="${M_Y - 7}" font-size="8.6" font-weight="640" fill="${mixRgb([138, 125, 102], [92, 76, 48], pWave)}" text-anchor="middle" font-family="IBM Plex Mono, monospace">P</text>`;
    s += `<text x="${colX(3) + M_CELL / 2}" y="${M_Y - 7}" font-size="8.6" font-weight="640" fill="${mixRgb([106, 120, 130], [42, 60, 72], vWave)}" text-anchor="middle" font-family="IBM Plex Mono, monospace">V (5)</text>`;
    s += `<text x="${colX(8) + M_CELL / 2}" y="${M_Y - 7}" font-size="8.6" font-weight="640" fill="${mixRgb([78, 126, 52], [32, 92, 16], dWave)}" text-anchor="middle" font-family="IBM Plex Mono, monospace">D (5)</text>`;

    s += `<text x="${M_X - 10}" y="${rowY(2) + M_CELL * 0.75}" font-size="8.8" font-weight="640" fill="#5b6a75" text-anchor="end" font-family="IBM Plex Mono, monospace">V</text>`;
    s += `<text x="${M_X - 10}" y="${rowY(7) + M_CELL * 0.75}" font-size="8.8" font-weight="640" fill="#2c6216" text-anchor="end" font-family="IBM Plex Mono, monospace">D</text>`;

    for (let i = 0; i < 10; i++) {
      for (let j = 0; j < 11; j++) {
        const bx = colX(j);
        const by = rowY(i);
        const isP = j === 0;
        const isVV = i < 5 && j >= 1 && j <= 5 && j - 1 <= i;
        const isDV = i >= 5 && j >= 1 && j <= 5;
        const isDD = i >= 5 && j >= 6;
        const active = isP || isVV || isDV || isDD;

        const dist = j - (waveCol - i * 0.18);
        const wave = active ? Math.exp(-(dist * dist) / 2.2) * waveStrength : 0;

        let fill = "#eef0ec";
        let kind = "masked";
        if (isP) {
          fill = mixRgb([214, 202, 182], [174, 152, 118], wave * 0.9);
          kind = i < 5 ? "vp" : "dp";
        } else if (isVV) {
          fill = mixRgb([164, 177, 187], [88, 112, 128], wave * 0.95);
          kind = "vv";
        } else if (isDV) {
          fill = mixRgb([138, 178, 114], [48, 134, 22], wave);
          kind = "dv";
        } else if (isDD) {
          fill = mixRgb([48, 102, 24], [108, 180, 36], wave * 0.95);
          kind = "dd";
        }

        const isHov = hoveredCell && hoveredCell.i === i && hoveredCell.j === j;
        const dimOther = hoveredCell && !isHov && hoveredCell.kind !== kind;
        const cellAlpha = dimOther ? 0.52 : 1;

        const liftY = wave * 1.65;
        const pad = wave * 0.58;
        const cx = bx - pad;
        const cy = by - pad - liftY;
        const cw = M_CELL + pad * 2;

        s += `<g opacity="${cellAlpha.toFixed(2)}">`;
        if (active && wave > 0.15) {
          s += `<rect x="${(cx + 0.35).toFixed(1)}" y="${(by + 1.2).toFixed(1)}" width="${cw.toFixed(1)}" height="${cw.toFixed(1)}" rx="2.4" fill="#182b12" fill-opacity="${(wave * 0.15).toFixed(2)}" pointer-events="none"/>`;
        }
        s += `<rect class="vd-cell" data-i="${i}" data-j="${j}" data-kind="${kind}" x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="${cw.toFixed(1)}" height="${cw.toFixed(1)}" rx="2.4" fill="${fill}" stroke="${isHov ? "#161816" : "transparent"}" stroke-width="${isHov ? 1.5 : 0}" style="cursor:pointer"/>`;
        if (active && wave > 0.28) {
          s += `<line x1="${(cx + 2.5).toFixed(1)}" y1="${(cy + 1.2).toFixed(1)}" x2="${(cx + cw - 2.5).toFixed(1)}" y2="${(cy + 1.2).toFixed(1)}" stroke="#ffffff" stroke-opacity="${(wave * 0.50).toFixed(2)}" stroke-width="0.9" stroke-linecap="round" pointer-events="none"/>`;
        } else if (!active) {
          s += `<circle cx="${(bx + M_CELL / 2).toFixed(1)}" cy="${(by + M_CELL / 2).toFixed(1)}" r="0.9" fill="#d3d7d0" pointer-events="none"/>`;
        }
        s += `</g>`;
      }
    }

    const matL = colX(0);
    const matR = colX(10) + M_CELL;
    const dTop = rowY(5) - 2.5;
    const dH = rowY(9) + M_CELL - rowY(5) + 5;
    const sheenX = lerp(matL - 44, matR + 8, waveCycle);
    s += `<clipPath id="vd-d-clip"><rect x="${matL}" y="${dTop}" width="${matR - matL}" height="${dH}" rx="3.5"/></clipPath>`;
    s += `<rect x="${sheenX.toFixed(1)}" y="${dTop}" width="46" height="${dH}" fill="url(#attn-sheen)" clip-path="url(#vd-d-clip)" pointer-events="none"/>`;

    const vdL = colX(1) - 2.8;
    const vdT = rowY(5) - 2.8;
    const vdW = colX(5) + M_CELL - colX(1) + 5.6;
    const vdH = rowY(9) + M_CELL - rowY(5) + 5.6;
    const vdHit = Math.exp(-((3 - waveCol) * (3 - waveCol)) / 4.0);
    if (vdHit > 0.10) {
      s += `<rect x="${(vdL - 2.2).toFixed(1)}" y="${(vdT - 2.2).toFixed(1)}" width="${(vdW + 4.4).toFixed(1)}" height="${(vdH + 4.4).toFixed(1)}" rx="5.5" fill="none" stroke="#6aa636" stroke-width="1.45" opacity="${(vdHit * 0.56).toFixed(2)}" pointer-events="none"/>`;
    }
    s += `<rect x="${vdL.toFixed(1)}" y="${vdT.toFixed(1)}" width="${vdW.toFixed(1)}" height="${vdH.toFixed(1)}" rx="4" fill="none" stroke="#235012" stroke-width="1.5" pointer-events="none"/>`;

    const eqBaseY = rowY(9) + M_CELL + 15;
    for (let j = 0; j < 11; j++) {
      const dist = j - (waveCol - 1.2);
      const w = Math.exp(-(dist * dist) / 2.4) * waveStrength;
      const barH = 2.4 + w * 7.8;
      const bx = colX(j) + M_CELL / 2 - 1.8;
      const col = j === 0
        ? mixRgb([196, 184, 162], [148, 128, 92], w)
        : j <= 5
          ? mixRgb([164, 190, 146], [56, 132, 24], w)
          : mixRgb([140, 174, 118], [44, 98, 22], w);
      s += `<rect x="${bx.toFixed(1)}" y="${(eqBaseY - barH).toFixed(1)}" width="3.6" height="${barH.toFixed(1)}" rx="1.8" fill="${col}"/>`;
    }

    s += `<text x="${CARD_X + CARD_W / 2}" y="${CARD_Y + CARD_H - 9}" font-size="8.2" fill="#6f786c" text-anchor="middle" font-family="IBM Plex Mono, monospace">D sees V · V never sees D</text>`;

    // ==================== 6. BOTTOM-RIGHT CARD: Next-pass V (sample) & D (top-k mix) from D' probability ====================
    // Strictly causal timing: stays steady at previous pass's distribution during Pack + Forward + Verify (t < 0.68).
    // Only AFTER shifted D' output arrives across the bridge (t = 0.67..0.72) do the bars smoothly morph into the new distribution!
    const cGlow = smoother((t - 0.67) / 0.075) * (1 - smoother((t - 0.91) / 0.08));
    const bridgeU = clamp((t - 0.665) / 0.055, 0, 1);

    // Short horizontal bridge from right feedback rail into the Next-pass V & D card
    s += `<path d="M ${LOOP_X + 3} ${Y_OUT} L ${CARD2_X - 3} ${Y_OUT}" fill="none" stroke="#2c6216" stroke-width="${(1.05 + 0.45 * cGlow).toFixed(2)}" stroke-dasharray="3 2.5" stroke-dashoffset="${(-t * 36).toFixed(1)}" marker-end="url(#op-arr-d)" opacity="${(0.34 + 0.66 * cGlow).toFixed(2)}"/>`;
    if (bridgeU > 0.01 && bridgeU < 0.99) {
      const eu = smoother(bridgeU);
      const bx = lerp(LOOP_X + 3, CARD2_X - 4, eu);
      s += `<circle cx="${bx.toFixed(1)}" cy="${Y_OUT}" r="3.1" fill="#2c6216" opacity="${Math.sin(eu * Math.PI).toFixed(2)}"/>`;
    }

    const c2Stroke = mixRgb([226, 231, 223], [108, 166, 56], cGlow);
    s += `<g filter="url(#op-soft-shadow)">
      <rect x="${CARD2_X}" y="${CARD2_Y}" width="${CARD2_W}" height="${CARD2_H}" rx="10" fill="#fafcf9" stroke="${c2Stroke}" stroke-width="${(1.0 + 0.45 * cGlow).toFixed(2)}"/>
    </g>`;

    const c2Op = 0.62 + 0.38 * cGlow;
    s += `<g opacity="${c2Op.toFixed(2)}">`;

    // Card 2 Header — aligned with VD-Attention Mask header above (14px left/right margins)
    s += `<text x="${CARD2_X + 14}" y="${CARD2_Y + 18}" font-size="9.6" font-weight="640" fill="#1b201a">Next-pass V &amp; D</text>`;
    s += `<rect x="${CARD2_X + CARD2_W - 96}" y="${CARD2_Y + 7.5}" width="82" height="15" rx="7.5" fill="${mixRgb([241, 245, 238], [231, 243, 222], cGlow)}" stroke="${mixRgb([221, 230, 214], [174, 206, 152], cGlow)}" stroke-width="0.75"/>`;
    s += `<text x="${CARD2_X + CARD2_W - 55}" y="${CARD2_Y + 17.5}" font-size="7.1" font-weight="600" fill="#3a6125" text-anchor="middle" font-family="IBM Plex Mono, monospace">D′ probability</text>`;

    // Aligned vertical coordinates: two cleanly balanced output rows
    const rowV = CARD2_Y + 44;   // 300
    const rowD = CARD2_Y + 79;   // 335
    const tileX = CARD2_X + 224; // 740
    const lblX = tileX + 16;     // 756

    // ---- Left: Crisp 5-bar D' probability histogram with silky post-arrival morph animation ----
    const prevProbs = passCase.prevProbs;
    const currProbs = passCase.probs;
    const histX0 = CARD2_X + 16; // 532
    const barW = 8.4;
    const barPitch = 11.6;
    const barBaseY = CARD2_Y + 83; // 339
    const maxBarH = 38;

    // Clean baseline under all 5 bars
    const histRight = histX0 + 4 * barPitch + barW;
    s += `<line x1="${histX0 - 2}" y1="${barBaseY + 0.5}" x2="${histRight + 2}" y2="${barBaseY + 0.5}" stroke="#d5dcd1" stroke-width="0.9"/>`;

    // Quintic-eased staggered morph: 0 throughout Pack/Forward/Verify (t <= 0.70), smoothly reaches 1 at t = 0.82
    const barMorphs = currProbs.map((_, bi) => smoother((t - (0.70 + bi * 0.013)) / 0.095));
    const curProbs = currProbs.map((cp, bi) => lerp(prevProbs[bi], cp, barMorphs[bi]));
    const barHeights = curProbs.map((pr) => Math.max(4, (pr / 0.56) * maxBarH));

    // Smoothly slide the sampled-bar selection from prevPicked -> currPicked after the new distribution arrives
    const pickSlide = smoother((t - 0.725) / 0.095);
    const prevIdx = passCase.prevPicked;
    const nextIdx = passCase.picked;

    curProbs.forEach((pr, bi) => {
      const bx = histX0 + bi * barPitch;
      const bh = barHeights[bi];
      const isTopK = bi < 3;

      // Continuous pick weight (0..1) so bar colors cross-fade smoothly with ZERO snap!
      const pickW = (bi === prevIdx ? (1 - pickSlide) : 0) + (bi === nextIdx ? pickSlide : 0);
      const baseRgb = isTopK
        ? [
            Math.round(lerp(124, 44, cGlow * (1 - bi * 0.16))),
            Math.round(lerp(168, 98, cGlow * (1 - bi * 0.16))),
            Math.round(lerp(92, 22, cGlow * (1 - bi * 0.16))),
          ]
        : [220, 225, 220];
      const pickRgb = [
        Math.round(lerp(66, 47, cGlow)),
        Math.round(lerp(96, 75, cGlow)),
        Math.round(lerp(116, 94, cGlow)),
      ];
      const bFill = mixRgb(baseRgb, pickRgb, pickW);

      s += `<rect x="${bx.toFixed(1)}" y="${(barBaseY - bh).toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="2" fill="${bFill}"/>`;

      // Subtle continuous highlight border fading smoothly out of prevPicked and into nextPicked
      if (pickW > 0.04) {
        s += `<rect x="${(bx - 1.5).toFixed(1)}" y="${(barBaseY - bh - 1.5).toFixed(1)}" width="${(barW + 3).toFixed(1)}" height="${(bh + 2.2).toFixed(1)}" rx="2.6" fill="none" stroke="#355064" stroke-width="1.25" opacity="${(pickW * (0.76 + 0.24 * cGlow)).toFixed(2)}"/>`;
      }
    });

    // Smoothly gliding ▼ pointer above the sampled bar
    const prevPickCX = histX0 + prevIdx * barPitch + barW / 2;
    const nextPickCX = histX0 + nextIdx * barPitch + barW / 2;
    const pickBarCX = lerp(prevPickCX, nextPickCX, pickSlide);
    const prevPickTop = barBaseY - barHeights[prevIdx];
    const nextPickTop = barBaseY - barHeights[nextIdx];
    const pickBarTopY = lerp(prevPickTop, nextPickTop, pickSlide) - 3.6;
    const ptrOp = 0.78 + 0.22 * cGlow;
    s += `<path d="M ${(pickBarCX - 2.8).toFixed(1)} ${(pickBarTopY - 3.4).toFixed(1)} L ${(pickBarCX + 2.8).toFixed(1)} ${(pickBarTopY - 3.4).toFixed(1)} L ${pickBarCX.toFixed(1)} ${pickBarTopY.toFixed(1)} Z" fill="#355064" opacity="${ptrOp.toFixed(2)}"/>`;

    // Neat top-k bracket aligned under bars 1..3
    const tkL = histX0;
    const tkR = histX0 + 2 * barPitch + barW;
    s += `<path d="M ${tkL.toFixed(1)} ${barBaseY + 3.2} V ${barBaseY + 6.0} H ${tkR.toFixed(1)} V ${barBaseY + 3.2}" fill="none" stroke="#4f8828" stroke-width="0.95"/>`;
    s += `<text x="${((tkL + tkR) / 2).toFixed(1)}" y="${barBaseY + 13.6}" font-size="6.7" font-weight="620" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace">top-k</text>`;

    // ---- Upper branch: directly from sampled bar top -> smooth aligned horizontal rail at rowV -> v (next V) ----
    const vJoinX = CARD2_X + 104; // 620 — clean horizontal alignment entry
    const vEndX = tileX - 13.5;   // 726.5
    const vStartX = pickBarCX + 3.5;
    const vStartY = pickBarTopY - 2.2;

    const vPath = `M ${vStartX.toFixed(1)} ${vStartY.toFixed(1)} C ${(vStartX + 15).toFixed(1)} ${(rowV - 3).toFixed(1)} ${(vJoinX - 14).toFixed(1)} ${rowV} ${vJoinX} ${rowV} L ${vEndX} ${rowV}`;
    s += `<path d="${vPath}" fill="none" stroke="#466072" stroke-width="${(1.15 + 0.30 * cGlow).toFixed(2)}" stroke-dasharray="3.2 2.2" marker-end="url(#op-arr-v)"/>`;
    s += `<text x="${((vJoinX + vEndX) / 2 - 4).toFixed(1)}" y="${rowV - 6.8}" font-size="7.4" font-weight="640" fill="#355064" text-anchor="middle" font-family="IBM Plex Mono, monospace">sample</text>`;

    // Pulse dot fires AFTER the probability morph settles (t = 0.79..0.90)
    const vFlyU = clamp((t - 0.79) / 0.10, 0, 1);
    if (vFlyU > 0.01 && vFlyU < 0.99) {
      const eu = smoother(vFlyU);
      let fx, fy;
      if (eu < 0.42) {
        const u1 = eu / 0.42;
        const m = 1 - u1;
        const cx1 = vStartX + 15, cy1 = rowV - 3;
        const cx2 = vJoinX - 14, cy2 = rowV;
        fx = m * m * m * vStartX + 3 * m * m * u1 * cx1 + 3 * m * u1 * u1 * cx2 + u1 * u1 * u1 * vJoinX;
        fy = m * m * m * vStartY + 3 * m * m * u1 * cy1 + 3 * m * u1 * u1 * cy2 + u1 * u1 * u1 * rowV;
      } else {
        const u2 = (eu - 0.42) / 0.58;
        fx = lerp(vJoinX, vEndX, u2);
        fy = rowV;
      }
      s += `<circle cx="${fx.toFixed(1)}" cy="${fy.toFixed(1)}" r="2.9" fill="#2f4b5e" opacity="${(Math.sin(eu * Math.PI) * cGlow).toFixed(2)}"/>`;
    }

    const vArrive = smoother((t - 0.855) / 0.045) * (1 - smoother((t - 0.905) / 0.055));
    const vRingP = clamp((t - 0.855) / 0.085, 0, 1);
    if (vRingP > 0.01 && vRingP < 0.99) {
      s += `<circle cx="${tileX}" cy="${rowV}" r="${(9.5 + vRingP * 5.8).toFixed(1)}" fill="none" stroke="#466072" stroke-width="1.1" opacity="${((1 - vRingP) * 0.68 * cGlow).toFixed(2)}"/>`;
    }
    const vFill = mixRgb([233, 238, 242], [216, 230, 239], cGlow);
    s += tokenTile(tileX, rowV, 20, vFill, "#466072", "v", "#2c4150", { scale: 1.0 + vArrive * 0.06, rx: 4.8, fontSize: 8.8, shadow: cGlow > 0.35 });
    s += `<text x="${lblX}" y="${rowV + 2.9}" font-size="7.5" font-weight="640" fill="#3c505d" font-family="IBM Plex Mono, monospace">next V</text>`;

    // ---- Lower branch: 3 harmonically aligned weighted curves from top-k bars -> Σ (centered on rowD) -> d (next D) ----
    const sumX = CARD2_X + 178; // 694
    const sumY = rowD;          // 335
    const fanOriginX = histX0 + 2 * barPitch + barW + 3;

    for (let bi = 0; bi < 3; bi++) {
      const sx = histX0 + bi * barPitch + barW;
      const bh = barHeights[bi];
      const sy = Math.min(barBaseY - 3, barBaseY - bh * 0.56 + bi * 1.4);
      const ex = sumX - 10.2;
      const ey = sumY - 3.6 + bi * 3.6;
      const c1x = Math.max(fanOriginX + 14, sx + 28);
      const c1y = sy;
      const c2x = sumX - 38;
      const c2y = ey;

      s += `<path d="M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)} ${c2x.toFixed(1)} ${c2y.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}" fill="none" stroke="#468522" stroke-width="${(1.45 - bi * 0.25).toFixed(2)}" opacity="${(0.46 + 0.54 * cGlow).toFixed(2)}"/>`;

      // Pulses flow AFTER bars morph (t = 0.77..0.88)
      const mixU = clamp((t - (0.77 + bi * 0.014)) / 0.095, 0, 1);
      if (mixU > 0.01 && mixU < 0.99) {
        const eu = smoother(mixU);
        const m = 1 - eu;
        const mx = m * m * m * sx + 3 * m * m * eu * c1x + 3 * m * eu * eu * c2x + eu * eu * eu * ex;
        const my = m * m * m * sy + 3 * m * m * eu * c1y + 3 * m * eu * eu * c2y + eu * eu * eu * ey;
        s += `<circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="${(2.8 - bi * 0.45).toFixed(1)}" fill="#2c6216" opacity="${(Math.sin(eu * Math.PI) * cGlow).toFixed(2)}"/>`;
      }
    }

    s += `<text x="${CARD2_X + 130}" y="${rowD - 11.8}" font-size="7.1" font-weight="640" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace">top-k emb mix</text>`;

    // Σ circle pulses smoothly right as the 3 weighted pulses arrive (t = 0.83..0.91)
    const sumPulse = smoother((t - 0.83) / 0.04) * (1 - smoother((t - 0.875) / 0.045));
    if (sumPulse > 0.02) {
      s += `<circle cx="${sumX}" cy="${sumY}" r="${(9.0 + sumPulse * 4.5).toFixed(1)}" fill="#76b900" fill-opacity="${(sumPulse * 0.24).toFixed(2)}"/>`;
    }
    s += `<circle cx="${sumX}" cy="${sumY}" r="9.0" fill="${mixRgb([238, 246, 231], [44, 98, 22], sumPulse * 0.85)}" stroke="#2c6216" stroke-width="1.2"/>`;
    s += `<text x="${sumX}" y="${sumY + 3.1}" font-size="9.2" font-weight="700" fill="${mixRgb([44, 98, 22], [255, 255, 255], sumPulse * 0.9)}" text-anchor="middle" font-family="IBM Plex Mono, monospace">Σ</text>`;

    // Straight arrow from Σ into d tile (aligned horizontally on rowD)
    s += `<line x1="${sumX + 9.5}" y1="${rowD}" x2="${tileX - 13.5}" y2="${rowD}" stroke="#2c6216" stroke-width="1.2" marker-end="url(#op-arr-d)"/>`;

    const dArrive = smoother((t - 0.865) / 0.045) * (1 - smoother((t - 0.915) / 0.055));
    const dRingP = clamp((t - 0.865) / 0.085, 0, 1);
    if (dRingP > 0.01 && dRingP < 0.99) {
      s += `<circle cx="${tileX}" cy="${rowD}" r="${(9.5 + dRingP * 5.8).toFixed(1)}" fill="none" stroke="#4c8c24" stroke-width="1.1" opacity="${((1 - dRingP) * 0.68 * cGlow).toFixed(2)}"/>`;
    }
    s += tokenTile(tileX, rowD, 20, mixRgb([66, 124, 34], [34, 84, 16], cGlow), "#1e4a0e", "d", "#ffffff", { scale: 1.0 + dArrive * 0.06, rx: 4.8, fontSize: 8.8, shadow: cGlow > 0.35 });
    s += `<text x="${lblX}" y="${rowD + 2.9}" font-size="7.5" font-weight="640" fill="#2c6216" font-family="IBM Plex Mono, monospace">next D</text>`;

    s += `</g>`;

    svg.innerHTML = s;
  }

  function initDemo() {
    const root = document.querySelector("[data-onepass-demo]");
    if (!root) return;

    const svg = root.querySelector(".sim-svg");
    const playBtn = root.querySelector("[data-sim-play]");
    const speedBtn = root.querySelector("[data-sim-speed]");
    const hoverBar = root.querySelector("[data-sim-hover]");
    const scrubTrack = root.querySelector("[data-sim-scrub]");
    const progressFill = root.querySelector("[data-sim-progress]");
    const phaseBtns = Array.from(root.querySelectorAll("[data-phase]"));
    const caseBtns = Array.from(root.querySelectorAll("[data-case]"));

    const urlSimT = Number(new URLSearchParams(window.location.search).get("simt"));
    const hasPinnedT = Number.isFinite(urlSimT) && new URLSearchParams(window.location.search).has("simt");
    let t = hasPinnedT ? clamp(urlSimT, 0, 0.999) : 0.04; // Start cleanly at Pass 1 (all 5 [m] masks!)
    let caseIdx = 0; // 0 (init all-mask, acc 1) -> 1 (acc 2) -> 2 (acc 1) -> 1 -> 2 ...
    let speed = 1;
    let playing = hasPinnedT ? false : !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let hoveredCell = null;
    let lastNow = 0;
    let rafId = 0;

    const PHASE_T = [0.05, 0.32, 0.66, 0.83];

    function currentCase() {
      return CASES[caseIdx];
    }

    function activePhaseIdx() {
      if (t < 0.10) return 0;
      if (t < 0.50) return 1;
      if (t < 0.72) return 2;
      return 3;
    }

    function updateChrome() {
      const pi = activePhaseIdx();
      const c = currentCase();
      const acc = c.acceptCount;
      const rejPos = acc + 1;
      const numKeep = N_TOK - 1 - acc;
      const numMaskOut = N_TOK - numKeep;
      const keepDesc = `d${acc + 2}′..d5′`;
      const inDesc = c.inCarried === 0
        ? "all 5 [m] masks"
        : `${c.inCarried} carried drafts + ${N_TOK - c.inCarried}×[m]`;

      phaseBtns.forEach((b, i) => b.classList.toggle("is-active", i === pi));
      caseBtns.forEach((b) => b.classList.toggle("is-selected", Number(b.dataset.case) === caseIdx));
      playBtn.textContent = playing ? "Pause" : "Play";
      if (speedBtn) speedBtn.textContent = speed === 1 ? "1×" : "0.5×";
      if (progressFill) progressFill.style.width = `${(t * 100).toFixed(2)}%`;

      if (hoveredCell) {
        const desc = {
          vp: "Verify → Prefix: V attends to cached prefix P with frozen weights.",
          vv: "Verify → Verify: causal attention only, exact base-LLM outputs.",
          dp: "Draft → Prefix: D attends to prefix P through Partial LoRA.",
          dv: "VD-Attention (D → V): D absorbs live hidden states from V in one pass.",
          dd: "Draft → Draft: bidirectional attention across D for parallel drafting.",
          masked: "Masked (V ↛ D): V never sees D, preserving lossless verification.",
        }[hoveredCell.kind];
        hoverBar.innerHTML = `<span class="sim-msg"><span class="sim-dot"></span><span><strong>Rule:</strong> ${desc}</span></span>`;
      } else {
        const msgs = [
          `Pack P, 5 V, and D (${inDesc}) at matching positions N+1..+5.`,
          `V uses frozen weights · D (${inDesc}) traverses Partial LoRA & absorbs V → D.`,
          `Accept ${acc} (✓), reject #${rejPos} (✗ + bonus) · shift ${keepDesc} to #1 & pad ${numMaskOut}×[m].`,
          `From shifted D′ probability: sample → next V · top-k emb mix Σ pᵢEᵢ + ${numMaskOut}×[m] → next D.`,
        ];
        hoverBar.innerHTML = `<span class="sim-msg"><span class="sim-dot"></span><span>${msgs[pi]}</span></span>`;
      }
    }

    function tick(now) {
      if (!playing) return;
      if (lastNow) {
        const nextT = t + ((now - lastNow) * speed) / BASE_CYCLE_MS;
        if (nextT >= 1) {
          t = nextT % 1;
          // Pass 0 (init all-mask, accept 1) -> then loops endlessly 1 (accept 2) <-> 2 (accept 1)!
          caseIdx = caseIdx === 0 ? 1 : caseIdx === 1 ? 2 : 1;
        } else {
          t = nextT;
        }
      }
      lastNow = now;
      renderFrame(svg, t, currentCase(), hoveredCell);
      updateChrome();
      rafId = requestAnimationFrame(tick);
    }

    playBtn.addEventListener("click", () => {
      playing = !playing;
      lastNow = 0;
      updateChrome();
      if (playing) rafId = requestAnimationFrame(tick);
      else cancelAnimationFrame(rafId);
    });

    if (speedBtn) {
      speedBtn.addEventListener("click", () => {
        speed = speed === 1 ? 0.5 : 1;
        updateChrome();
      });
    }

    caseBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        caseIdx = Number(btn.dataset.case);
        t = 0.05;
        lastNow = 0;
        renderFrame(svg, t, currentCase(), hoveredCell);
        updateChrome();
      });
    });

    if (scrubTrack) {
      scrubTrack.addEventListener("click", (e) => {
        const rect = scrubTrack.getBoundingClientRect();
        t = clamp((e.clientX - rect.left) / rect.width, 0, 0.999);
        lastNow = 0;
        renderFrame(svg, t, currentCase(), hoveredCell);
        updateChrome();
      });
    }

    phaseBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        t = PHASE_T[Number(btn.dataset.phase)];
        lastNow = 0;
        renderFrame(svg, t, currentCase(), hoveredCell);
        updateChrome();
      });
    });

    svg.addEventListener("mousemove", (e) => {
      const cell = e.target.closest?.(".vd-cell");
      if (!cell) return;
      const next = { i: Number(cell.dataset.i), j: Number(cell.dataset.j), kind: cell.dataset.kind };
      if (!hoveredCell || hoveredCell.i !== next.i || hoveredCell.j !== next.j) {
        hoveredCell = next;
        renderFrame(svg, t, currentCase(), hoveredCell);
        updateChrome();
      }
    });

    svg.addEventListener("mouseleave", () => {
      if (hoveredCell) {
        hoveredCell = null;
        renderFrame(svg, t, currentCase(), hoveredCell);
        updateChrome();
      }
    });

    renderFrame(svg, t, currentCase(), hoveredCell);
    updateChrome();
    if (playing) rafId = requestAnimationFrame(tick);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initDemo, { once: true });
  else initDemo();
})();
