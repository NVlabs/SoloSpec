(() => {
  "use strict";

  // Four T=1 tok/s vertical bar charts in a symmetrical 2x2 grid:
  //   3 models on NVIDIA GB300 + Qwen3.8-27B on NVIDIA DGX Spark.
  const BENCH_11 = [
    "HumanEval", "MBPP", "GSM8K", "MATH-500", "GPQA", "IFEval",
    "Qual", "8K", "16K", "32K", "100K", "Mean",
  ];
  const BENCH_11_FULL = [
    "HumanEval", "MBPP", "GSM8K", "MATH-500", "GPQA Diamond", "IFEval",
    "SPEED-Bench Qual", "SPEED-Bench 8K", "SPEED-Bench 16K", "SPEED-Bench 32K", "SPEED-Bench 100K", "Geometric Mean",
  ];
  const BENCH_SPARK_8 = ["HumanEval", "MBPP", "GSM8K", "MATH-500", "GPQA", "Qual", "16K", "32K", "Mean"];
  const BENCH_SPARK_8_FULL = [
    "HumanEval", "MBPP", "GSM8K", "MATH-500", "GPQA Diamond",
    "SPEED-Bench Qual", "SPEED-Bench 16K", "SPEED-Bench 32K", "Geometric Mean",
  ];

  const PANELS = [
    {
      id: "gemma-gb300",
      model: "Gemma-4-31B",
      device: "NVIDIA GB300",
      deviceClass: "is-gb300",
      summary: "708 tok/s · 4.77×",
      labels: BENCH_11,
      fullLabels: BENCH_11_FULL,
      ar: [153, 153, 153, 153, 153, 153, 153, 149, 147, 142, 127, 148],
      series: [
        { name: "DFlash", color: "#c2c8bf", tok: [1131, 769, 800, 865, 542, 290, 420, 385, 345, 337, 274, 500] },
        { name: "OnePass", color: "#2c6216", ours: true, tok: [1211, 878, 974, 985, 704, 428, 593, 740, 721, 686, 338, 708] },
      ],
    },
    {
      id: "qwen38-gb300",
      model: "Qwen3.8-27B",
      device: "NVIDIA GB300",
      deviceClass: "is-gb300",
      summary: "829 tok/s · 4.05×",
      labels: BENCH_11,
      fullLabels: BENCH_11_FULL,
      ar: [212, 211, 212, 211, 210, 211, 211, 205, 201, 195, 174, 205],
      series: [
        { name: "DFlash2", color: "#c2c8bf", tok: [1053, 847, 896, 936, 712, 429, 651, 572, 563, 577, 486, 676] },
        { name: "OnePass", color: "#2c6216", ours: true, tok: [1382, 982, 1155, 1156, 779, 471, 704, 781, 831, 781, 533, 829] },
      ],
    },
    {
      id: "qwen4-gb300",
      model: "Qwen-4-35B-A3B",
      device: "NVIDIA GB300",
      deviceClass: "is-gb300",
      summary: "1,004 tok/s · 2.79×",
      labels: BENCH_11,
      fullLabels: BENCH_11_FULL,
      ar: [365, 367, 365, 366, 364, 365, 363, 353, 351, 350, 342, 359],
      series: [
        { name: "MTP", color: "#dadfd7", tok: [851, 773, 805, 826, 770, 615, 697, 677, 622, 661, 617, 714] },
        { name: "DFlash2", color: "#b1b9ad", tok: [1620, 1109, 1185, 1278, 989, 576, 785, 679, 612, 654, 594, 862] },
        { name: "OnePass", color: "#2c6216", ours: true, tok: [1970, 1114, 1394, 1404, 1064, 691, 876, 850, 772, 784, 732, 1004] },
      ],
    },
    {
      id: "qwen38-spark",
      model: "Qwen3.8-27B",
      device: "NVIDIA DGX Spark",
      deviceClass: "is-spark",
      summary: "59.4 tok/s · 4.92×",
      labels: BENCH_SPARK_8,
      fullLabels: BENCH_SPARK_8_FULL,
      ar: [12.4, 12.4, 12.4, 12.3, 12.3, 12.3, 11.6, 11.0, 12.1],
      series: [
        { name: "DFlash2", color: "#c2c8bf", tok: [79.4, 57.0, 60.7, 65.5, 43.3, 36.7, 30.3, 31.4, 47.8] },
        { name: "OnePass", color: "#2c6216", ours: true, tok: [98.9, 62.4, 75.2, 76.0, 50.1, 43.9, 46.4, 43.2, 59.4] },
      ],
    },
  ];

  function fmtTok(v) {
    if (v >= 1000) return Math.round(v).toLocaleString("en-US");
    if (v >= 100) return Math.round(v).toString();
    return v.toFixed(1);
  }

  function fmtBarTok(v) {
    if (v >= 100) return Math.round(v).toString();
    return v.toFixed(1);
  }

  function niceMax(val) {
    if (val <= 110) return 110;
    if (val <= 1350) return 1400;
    if (val <= 1500) return 1600;
    if (val <= 2100) return 2200;
    return Math.ceil(val / 250) * 250;
  }

  function renderVerticalChart(panel, svg) {
    const W = 360;
    const H = 220;
    const padL = 34;
    const padR = 10;
    const padT = 22;
    const padB = 62;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const n = panel.labels.length;
    const sCount = panel.series.length;
    const maxV = Math.max(...panel.series.flatMap((s) => s.tok));
    const yMax = niceMax(maxV);
    const yOf = (v) => padT + ph * (1 - v / yMax);

    let s = "";

    // Clean horizontal gridlines
    [0, yMax * 0.5, yMax].forEach((tv) => {
      const y = yOf(tv);
      s += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${tv === 0 ? "#cfd5cc" : "#eef0ec"}" stroke-width="${tv === 0 ? 1 : 0.8}"/>`;
      if (tv > 0) {
        s += `<text x="${padL - 5}" y="${(y + 2.8).toFixed(1)}" font-size="7.6" fill="#8b9188" text-anchor="end" font-family="IBM Plex Mono, monospace">${Math.round(tv)}</text>`;
      }
    });
    s += `<text x="${padL - 5}" y="${padT - 8}" font-size="7.2" fill="#8b9188" text-anchor="end" font-family="IBM Plex Mono, monospace">tok/s</text>`;

    const stepX = pw / n;
    const meanIdx = n - 1;

    // Highlight Mean column cleanly
    const mX = padL + meanIdx * stepX;
    s += `<rect x="${(mX + 1.5).toFixed(1)}" y="${padT - 3}" width="${(stepX - 3).toFixed(1)}" height="${ph + 3}" rx="3.5" fill="#f2f7ec"/>`;

    // Dashed horizontal AR baseline + clean unobtrusive pill badge in top-right corner
    const arMean = panel.ar[meanIdx];
    const arY = yOf(arMean);
    s += `<line x1="${padL}" y1="${arY.toFixed(1)}" x2="${W - padR}" y2="${arY.toFixed(1)}" stroke="#8d948a" stroke-width="0.95" stroke-dasharray="3 2.5"/>`;
    s += `<text x="${W - padR}" y="${padT - 8}" font-size="7.2" fill="#777e74" text-anchor="end" font-family="IBM Plex Mono, monospace">--- AR ${fmtTok(arMean)} tok/s</text>`;

    // Vertical grouped bars (centered inside each column!)
    const groupW = Math.min(stepX * 0.74, sCount === 3 ? 20.5 : 17.5);
    const barGap = 1.4;
    const barW = (groupW - barGap * (sCount - 1)) / sCount;

    for (let i = 0; i < n; i++) {
      const gx = padL + i * stepX + (stepX - groupW) / 2;
      const cx = padL + i * stepX + stepX / 2;
      const isMean = i === meanIdx;

      panel.series.forEach((ser, si) => {
        const val = ser.tok[i];
        const bx = gx + si * (barW + barGap);
        const by = yOf(val);
        const bh = Math.max(1.5, padT + ph - by);
        const fill = ser.ours ? "#2c6216" : ser.color;
        s += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="1.6" fill="${fill}">`;
        s += `<title>${panel.fullLabels[i]} · ${ser.name}: ${fmtTok(val)} tok/s (AR: ${fmtTok(panel.ar[i])})</title></rect>`;

        // Show exact OnePass tok/s above EVERY task bar cleanly without overlap
        if (ser.ours) {
          s += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 3.2).toFixed(1)}" font-size="${isMean ? "7.2" : "6.3"}" font-weight="${isMean ? "680" : "580"}" fill="#2c6216" text-anchor="middle" font-family="IBM Plex Mono, monospace">${fmtBarTok(val)}</text>`;
        }
      });

      // Clean angled x-axis label directly centered under column
      const lx = cx + 2;
      const ly = padT + ph + 10;
      s += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" font-size="${isMean ? "8.1" : "7.5"}" font-weight="${isMean ? "660" : "460"}" fill="${isMean ? "#161816" : "#5e655c"}" text-anchor="end" transform="rotate(-38 ${lx.toFixed(1)} ${ly.toFixed(1)})">${panel.labels[i]}</text>`;
    }

    // Crisp grouping bracket marking SPEED-Bench columns (Qual .. 100K on GB300, Qual .. 32K on DGX Spark)
    const sbStart = panel.labels.indexOf("Qual");
    const sbEnd = meanIdx - 1;
    if (sbStart >= 0 && sbEnd >= sbStart) {
      const bx1 = padL + sbStart * stepX + 3;
      const bx2 = padL + (sbEnd + 1) * stepX - 3;
      const by = padT + ph + 45;
      s += `<path d="M ${bx1.toFixed(1)} ${(by - 4).toFixed(1)} V ${by.toFixed(1)} H ${bx2.toFixed(1)} V ${(by - 4).toFixed(1)}" fill="none" stroke="#9aa497" stroke-width="0.9"/>`;
      s += `<text x="${((bx1 + bx2) / 2).toFixed(1)}" y="${(by + 10.5).toFixed(1)}" font-size="7.6" font-weight="600" fill="#465243" text-anchor="middle" font-family="IBM Plex Mono, monospace">SPEED-Bench</text>`;
    }

    svg.innerHTML = s;
  }

  function initResults() {
    const host = document.querySelector("[data-results-grid]");
    if (!host) return;

    host.innerHTML = PANELS.map((p) => {
      const legendHtml = [...p.series].reverse().map((ser) =>
        `<span class="bench-legend-item"><span class="bench-swatch" style="background:${ser.color}"></span>${ser.name}</span>`
      ).join("");
      return `
        <div class="panel-box bench-card">
          <div class="bench-card-top">
            <span class="bench-model-name">${p.model}</span>
            <span class="device-pill ${p.deviceClass}">${p.device}</span>
          </div>
          <div class="bench-card-meta">
            <span class="bench-legend-list">${legendHtml}</span>
            <span class="bench-card-kpi">${p.summary}</span>
          </div>
          <svg class="bench-svg" data-bench-panel="${p.id}" role="img" aria-label="${p.model} on ${p.device} (T=1 tok/s)"></svg>
        </div>`;
    }).join("");

    PANELS.forEach((p) => {
      const svg = host.querySelector(`[data-bench-panel="${p.id}"]`);
      if (svg) renderVerticalChart(p, svg);
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initResults, { once: true });
  else initResults();
})();
