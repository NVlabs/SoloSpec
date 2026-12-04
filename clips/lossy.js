(() => {
  const ink = "#e9f1e2";
  const muted = "#adbaad";
  const green = "#b5ef75";
  const cyan = "#90d8d5";
  const amber = "#f4bb72";
  const rail = "#344137";

  function phase(t, start, end, g) {
    return g.ease(Math.max(0, Math.min(1, (t - start) / (end - start))));
  }

  function rect(x, y, w, h, fill, radius = 3) {
    return '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="' + radius + '" fill="' + fill + '"/>';
  }

  function precision(t, g) {
    let s = g.text(16, 26, "Quantizing the drafter", { size: 20, fill: ink, weight: 650 });
    s += g.text(16, 52, "Example with four weight values", { size: 16, fill: muted });
    const rows = [
      { name: "Draft", bits: 4, format: "4-bit", y: 75, color: green, start: 0.04 },
      { name: "Verify", bits: 8, format: "8-bit", y: 139, color: cyan, start: 0.36 },
    ];
    for (const row of rows) {
      s += g.text(16, row.y + 16, row.name, { size: 18, fill: row.color, weight: 650 });
      s += g.text(16, row.y + 37, row.format, { size: 15, fill: muted });
      for (let value = 0; value < 4; value += 1) {
        const x = 96 + value * (row.bits * 8 + 11);
        const progress = phase(t, row.start + 0.07 * value, row.start + 0.24 + 0.07 * value, g);
        s += g.box(x, row.y, row.bits * 8 + 3, 28, { fill: "#242f27", stroke: "#526155", radius: 4 });
        for (let bit = 0; bit < row.bits; bit += 1) {
          s += rect(x + 3 + bit * 8, row.y + 5, 5, 18, rail, 1);
          const fill = Math.max(0, Math.min(1, progress * row.bits - bit));
          if (fill > 0) s += rect(x + 3 + bit * 8, row.y + 5, 5 * fill, 18, row.color, 1);
        }
      }
    }
    s += g.text(16, 215, "Each cell is one value bit. Scales omitted.", { size: 16, fill: muted });
    return s;
  }

  function sharedRouting(t, g) {
    const perToken = [[0, 1], [1, 3], [3, 5]];
    const shared = [1, 3];
    const experts = ["A", "B", "C", "D", "E", "F"];
    const layouts = [
      { x: 88, label: "Per-token top-K", color: cyan, start: 0.03, choices: perToken },
      { x: 265, label: "Shared top-K", color: green, start: 0.42, choices: perToken.map(() => shared) },
    ];
    let s = g.text(16, 26, "Shared top-K routing", { size: 20, fill: ink, weight: 650 });
    s += g.text(16, 50, "Example with two experts per draft token", { size: 16, fill: muted });

    for (let token = 0; token < perToken.length; token++) {
      s += g.text(16, 123 + token * 24, "Token " + (token + 1), { size: 16, fill: ink });
    }
    s += g.line(16, 188, 423, 188, { stroke: rail, width: 1 });
    s += g.text(16, 213, "Read", { size: 16, fill: muted });

    for (const layout of layouts) {
      const center = layout.x + 72;
      s += g.text(center, 78, layout.label, { size: 17, fill: layout.color, anchor: "middle", weight: 600 });
      const read = new Set();
      experts.forEach((expert, column) => {
        const x = layout.x + 25 * column;
        s += g.text(x + 9, 100, expert, { size: 14, fill: muted, anchor: "middle" });
        layout.choices.forEach((choices, token) => {
          const y = 108 + token * 24;
          s += rect(x, y, 18, 18, rail);
          if (!choices.includes(column)) return;
          const start = layout.start + token * 0.1;
          const fill = phase(t, start, start + 0.19, g);
          if (fill > 0) {
            read.add(expert);
            s += rect(x, y + 18 * (1 - fill), 18, 18 * fill, layout.color);
          }
        });
      });
      s += g.text(center, 213, read.size + (read.size === 1 ? " distinct expert" : " distinct experts"), {
        size: 16, fill: layout.color, weight: 600, anchor: "middle",
      });
    }
    return s;
  }

  function sparseKeys(t, g) {
    let s = g.text(16, 27, "Long-context attention", { size: 20, fill: ink, weight: 650 });
    s += g.text(16, 52, "Example cache tiles", { size: 16, fill: muted });
    const width = 14;
    const gap = 3;
    const startX = 96;
    const count = 19;
    const selected = [0, 4, 9, 13, 16, 17, 18];
    const scoreEnd = phase(t, 0, 0.56, g) * count;
    const readEnd = phase(t, 0.45, 0.94, g) * selected.length;
    s += g.text(16, 91, "Verify", { size: 18, fill: cyan, weight: 650 });
    s += g.text(16, 151, "Draft", { size: 18, fill: green, weight: 650 });
    for (let i = 0; i < count; i += 1) {
      const x = startX + i * (width + gap);
      s += rect(x, 73, width, 23, rail, 2);
      const seen = Math.max(0, Math.min(1, scoreEnd - i));
      if (seen > 0) s += rect(x, 73, width * seen, 23, cyan, 2);
      const rank = selected.indexOf(i);
      s += rect(x, 133, width, 23, rail, 2);
      if (rank < 0) continue;
      const pick = Math.max(0, Math.min(1, readEnd - rank));
      const color = i === 0 ? amber : i >= 16 ? cyan : green;
      if (pick > 0) {
        s += g.line(x + width / 2, 99, x + width / 2, 99 + 31 * pick, { stroke: color, width: 1.5, dash: "3 3", opacity: 0.78 });
        s += rect(x, 133, width, 23, color, 2);
      }
    }
    for (const [x, text, color] of [[16, "Sink", amber], [93, "High score", green], [236, "Recent 2,048 tokens", cyan]]) {
      s += rect(x, 193, 9, 9, color, 2);
      s += g.text(x + 15, 203, text, { size: 16, fill: ink });
    }
    return s;
  }

  function loopDepth(t, g) {
    let s = g.text(16, 27, "Draft with fewer loops", { size: 20, fill: ink, weight: 650 });
    s += g.text(16, 52, "Passes through the same model layers", { size: 16, fill: muted });
    const xs = [103, 209, 315];
    const rows = [
      { name: "Draft", y: 70, loops: 1, color: green, fill: "#304328", start: 0.05 },
      { name: "Verify", y: 138, loops: 3, color: cyan, fill: "#243c3d", start: 0.29 },
    ];
    for (const row of rows) {
      s += g.text(16, row.y + 27, row.name, { size: 18, fill: row.color, weight: 650 });
      for (let i = 0; i < row.loops; i += 1) {
        const start = row.start + i * 0.16;
        const arrival = phase(t, start, start + 0.24, g);
        if (i) {
          s += g.line(xs[i - 1] + 79, row.y + 18, xs[i], row.y + 18, { stroke: rail, width: 2 });
          s += g.line(xs[i - 1] + 79, row.y + 18, xs[i - 1] + 79 + 27 * arrival, row.y + 18, { stroke: row.color, width: 2 });
        }
        s += g.box(xs[i], row.y, 79, 38, { fill: "#242f27", stroke: "#455447", radius: 5 });
        s += '<g opacity="' + arrival + '">' + g.box(xs[i], row.y, 79, 38, { fill: row.fill, stroke: row.color, radius: 5 }) + '</g>';
        s += g.text(xs[i] + 39.5, row.y + 25, "Loop " + (i + 1), { size: 17, fill: ink, anchor: "middle" });
      }
    }
    s += g.text(16, 216, "Verification runs the full loop count.", { size: 16, fill: muted });
    return s;
  }

  const scenes = [precision, sharedRouting, sparseKeys, loopDepth];
  window.soloClips.lossy = {
    steps: [
      {
        title: "Draft with lower-precision weights",
        caption: "On the FP8 Qwen3.8-27B checkpoint, the drafter uses NVFP4 copies of the linear weights and output head, with LoRA folded in. The verifier reads the original FP8 weights.",
      },
      {
        title: "Read fewer experts per draft block",
        caption: "The drafter pools router scores and selects one shared top‑K set for the block. On Nemotron-3.5, every draft token uses the same six of 128 experts per layer, with its own mixing weights.",
      },
      {
        title: "Read selected cache tiles",
        caption: "A verifier pass scores the full cache. The next draft reads a sink tile, high-scoring tiles, and the recent context, about 6K keys in the long-context configuration.",
      },
      {
        title: "Verify at full depth",
        caption: "On Inkling-2-Mini, the drafter runs the 12-layer core once, using the states from the last verifier loop. The verifier runs all three loops to preserve the target’s output distribution.",
      },
    ],
    draw(step, t, g) {
      return scenes[step](t, g);
    },
  };
})();
