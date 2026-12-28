(() => {
  "use strict";

  const DATA = window.onePassVDData;
  if (!DATA) return;

  // Paper Morandi sage-to-forest green color ramp (matching Figure/attn_maps.tex)
  function paperGreenColor(val) {
    const t = Math.max(0, Math.min(1, (val - 0.5) / 3.0));
    const stops = [
      [0.00, [247, 248, 245]],
      [0.24, [227, 238, 217]],
      [0.52, [156, 198, 120]],
      [0.78, [72, 136, 36]],
      [1.00, [30, 68, 16]],
    ];
    let a = stops[0];
    let b = stops[stops.length - 1];
    for (let i = 0; i < stops.length - 1; i++) {
      if (t >= stops[i][0] && t <= stops[i + 1][0]) {
        a = stops[i];
        b = stops[i + 1];
        break;
      }
    }
    const f = (t - a[0]) / Math.max(1e-6, b[0] - a[0]);
    const r = Math.round(a[1][0] + (b[1][0] - a[1][0]) * f);
    const g = Math.round(a[1][1] + (b[1][1] - a[1][1]) * f);
    const bl = Math.round(a[1][2] + (b[1][2] - a[1][2]) * f);
    return `rgb(${r},${g},${bl})`;
  }

  function drawExampleHeatmap(canvas, sVal, readoutEl) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(280, rect.width || 310);
    const cssH = 228;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const grid = DATA.heatmaps[String(sVal)];
    const padL = 34;
    const padR = 14;
    const padT = 26;
    const padB = 30;
    const gw = cssW - padL - padR;
    const gh = cssH - padT - padB;
    const cols = 16;
    const rows = 60;
    const cw = gw / cols;
    const ch = gh / rows;

    // Draw 60x16 matrix (Layer 0 at bottom -> Layer 59 at top)
    for (let layer = 0; layer < rows; layer++) {
      const y = padT + (rows - 1 - layer) * ch;
      for (let pos = 0; pos < cols; pos++) {
        ctx.fillStyle = paperGreenColor(grid[layer][pos]);
        ctx.fillRect(padL + pos * cw, y, Math.ceil(cw) + 0.3, Math.ceil(ch) + 0.3);
      }
    }

    // Crisp outer border
    ctx.strokeStyle = "#cfd5cc";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, padT + 0.5, gw - 1, gh - 1);

    // True rejection boundary at x = s (between last accepted s-1 and first rejected s)
    const cutX = padL + sVal * cw;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(cutX, padT);
    ctx.lineTo(cutX, padT + gh);
    ctx.stroke();

    ctx.strokeStyle = "#b84a4a";
    ctx.lineWidth = 1.65;
    ctx.beginPath();
    ctx.moveTo(cutX, padT);
    ctx.lineTo(cutX, padT + gh);
    ctx.stroke();

    // True rejection label pill right at the boundary!
    const lblText = `true rejection (s = ${sVal})`;
    ctx.font = '600 9.5px "IBM Plex Mono", monospace';
    const tw = ctx.measureText(lblText).width;
    const pillW = tw + 12;
    const pillX = Math.max(padL, Math.min(padL + gw - pillW, cutX - pillW * 0.25));
    const pillY = 4;
    ctx.fillStyle = "#fdf2f2";
    ctx.strokeStyle = "#e0a5a5";
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.roundRect(pillX, pillY, pillW, 16, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#a33c3c";
    ctx.textAlign = "left";
    ctx.fillText(lblText, pillX + 6, pillY + 11.2);

    // Peak marker (▼) at last accepted token (s - 1)
    const peakX = padL + (sVal - 0.5) * cw;
    ctx.fillStyle = "#2c6216";
    ctx.beginPath();
    ctx.moveTo(peakX - 4.2, padT - 6.5);
    ctx.lineTo(peakX + 4.2, padT - 6.5);
    ctx.lineTo(peakX, padT - 1);
    ctx.closePath();
    ctx.fill();

    // Axes & ticks
    ctx.fillStyle = "#7c8379";
    ctx.font = '9px "IBM Plex Mono", monospace';
    ctx.textAlign = "right";
    [0, 20, 40, 59].forEach((ly) => {
      const y = padT + (rows - 1 - ly) * ch + ch * 0.5 + 3;
      ctx.fillText(`L${ly}`, padL - 6, y);
    });

    ctx.textAlign = "center";
    [0, 4, 8, 12, 15].forEach((p) => {
      const x = padL + (p + 0.5) * cw;
      ctx.fillText(String(p), x, padT + gh + 13);
    });
    ctx.fillStyle = "#626960";
    ctx.fillText("verify token position", padL + gw / 2, padT + gh + 25);

    const setDefaultReadout = () => {
      if (!readoutEl) return;
      const peakVal = grid[40][sVal - 1].toFixed(2);
      readoutEl.innerHTML = `<span>Peak at <strong>pos ${sVal - 1}</strong> (last accepted, ${peakVal}× at L40)</span><span>True rejection: <strong>pos ${sVal}</strong></span>`;
    };
    setDefaultReadout();

    canvas.onmousemove = (e) => {
      const r = canvas.getBoundingClientRect();
      const mx = e.clientX - r.left;
      const my = e.clientY - r.top;
      const pos = Math.floor((mx - padL) / cw);
      const layer = rows - 1 - Math.floor((my - padT) / ch);
      if (pos >= 0 && pos < cols && layer >= 0 && layer < rows && readoutEl) {
        const val = grid[layer][pos];
        const status = pos < sVal ? "accepted" : pos === sVal ? "first rejection" : "after rejection";
        readoutEl.innerHTML = `<span><strong>L${layer} · pos ${pos}</strong> (${status})</span><span><strong>${val.toFixed(2)}×</strong> uniform</span>`;
      }
    };
    canvas.onmouseleave = setDefaultReadout;
  }

  function initVD() {
    const canvases = Array.from(document.querySelectorAll("[data-vd-example]"));
    if (!canvases.length) return;

    const drawAll = () => {
      canvases.forEach((canvas) => {
        const sVal = Number(canvas.dataset.vdExample);
        const readout = canvas.closest(".panel-box")?.querySelector("[data-vd-readout]");
        drawExampleHeatmap(canvas, sVal, readout);
      });
    };

    drawAll();
    window.addEventListener("resize", drawAll);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initVD, { once: true });
  else initVD();
})();
