(() => {
  "use strict";
  const lime = "#b5ef50",
    cyan = "#93d8cf",
    amber = "#edc694",
    pale = "#e7efe1",
    muted = "#b4bfaf";
  const styles = {
    pending: { fill: "#213934", stroke: "#72a99c", color: cyan },
    verify: { fill: "#362e22", stroke: "#9d8058", color: amber },
    draft: { fill: "#2a3925", stroke: "#709454", color: "#d1efb5" },
    quiet: { fill: "#202720", stroke: "#454e45", color: "#c0c8ba" },
    accepted: { fill: "#b0e658", stroke: lime, color: "#182212" },
  };
  const chip = (g, x, y, w, word, kind, size = 16) =>
    g.chip(x, y, w, word, { ...styles[kind], size, h: 32 });
  const label = (g, x, y, word, opts = {}) =>
    g.text(x, y, word, { size: 16, fill: muted, ...opts });
  const group = (art, opacity) => `<g opacity="${opacity}">${art}</g>`;
  const progress = (g, t, a, b) =>
    g.ease(Math.max(0, Math.min(1, (t - a) / (b - a))));
  function pack(g, t) {
    const headers = [
      ["P · pending", 47, cyan],
      ["V · proposal", 159, amber],
      ["D · redraft", 333, lime],
    ];
    let s = headers
      .map(([txt, x, color]) =>
        label(g, x, 45, txt, { fill: color, anchor: "middle", size: 15 }),
      )
      .join("");
    const tokens = [
      ["sky", "pending", 16, 61],
      ["is", "verify", 88, 48],
      ["clear", "verify", 141, 48],
      ["today", "verify", 194, 50],
      ["D₁", "draft", 259, 49],
      ["D₂", "draft", 314, 49],
      ["D₃", "draft", 369, 49],
    ];
    tokens.forEach(([word, kind, x, width], i) => {
      const slide = progress(g, t, 0.035 * i, 0.45 + 0.035 * i);
      s += chip(
        g,
        x,
        g.lerp(89 + (i % 3) * 6, 61, slide),
        width,
        word,
        kind,
        15,
      );
    });
    s += `<path d="M47 95v30H333V95 M164 95v30 M219 125v27" fill="none" stroke="#8a9d81" stroke-width="1.8"/>`;
    s +=
      g.line(214, 146, 219, 152, { stroke: "#8a9d81", width: 1.8 }) +
      g.line(224, 146, 219, 152, { stroke: "#8a9d81", width: 1.8 });
    s += g.box(68, 155, 304, 53, {
      fill: "#242c24",
      stroke: "#64755c",
      radius: 8,
    });
    s += g.text(220, 188, "One frozen model", {
      size: 22,
      weight: 550,
      fill: pale,
      anchor: "middle",
    });
    return s;
  }
  function parallel(g, t) {
    const startX = 43,
      startY = 59,
      stride = 16,
      sz = 12;
    let s = label(g, 19, 26, "Packed attention mask");
    for (const [name, index, color] of [
      ["P", 0, cyan],
      ["V", 2, amber],
      ["D", 5, lime],
    ]) {
      s += label(g, startX + index * stride + sz / 2, startY - 9, name, {
        fill: color,
        anchor: "middle",
        size: 15,
      });
      s += label(g, startX - 13, startY + index * stride + sz - 1, name, {
        fill: color,
        anchor: "middle",
        size: 15,
      });
    }
    for (let row = 0; row < 7; row++)
      for (let col = 0; col < 7; col++) {
        const draft = row >= 4,
          open = draft || col <= row;
        const color = draft
          ? col === 0
            ? cyan
            : col < 4
              ? "#91a570"
              : lime
          : col === 0
            ? cyan
            : amber;
        const x = startX + col * stride,
          y = startY + row * stride;
        s += g.box(x, y, sz, sz, {
          fill: open ? color : "#303931",
          stroke: "none",
          radius: 1,
        });
      }
    s += g.line(
      startX - 3,
      startY + 4 * stride - 2,
      startX + 7 * stride - 2,
      startY + 4 * stride - 2,
      { stroke: "#6b7a62", width: 1 },
    );
    const packets = progress(g, t, 0.08, 0.85);
    [
      {
        y: 62,
        label: "P + V · verify",
        detail: "Causal · LoRA off",
        color: amber,
      },
      {
        y: 131,
        label: "D · redraft",
        detail: "Bidirectional · LoRA on",
        color: lime,
      },
    ].forEach((lane) => {
      s += label(g, 185, lane.y, lane.label, {
        size: 18,
        fill: lane.color,
        weight: 550,
      });
      s += label(g, 185, lane.y + 23, lane.detail, { size: 16, fill: pale });
      s += g.line(185, lane.y + 35, 408, lane.y + 35, {
        stroke: "#52604d",
        width: 2,
      });
      const x = g.lerp(188, 404, packets);
      for (let n = 0; n < 3; n++)
        s += g.box(x - 5 + n * 4, lane.y + 31, 2.6, 8, {
          fill: lane.color,
          stroke: "none",
          radius: 0.5,
        });
    });
    s += g.line(20, 189, 420, 189, { stroke: "#465043", width: 1 });
    s += label(g, 220, 216, "Both paths run in the same forward pass", {
      anchor: "middle",
      size: 17,
      fill: pale,
    });
    return s;
  }
  function select(g, t) {
    const positions = [135, 232, 329],
      w = 86;
    let s = label(g, 20, 26, "Position");
    ["1", "2", "3"].forEach((v, i) => {
      s += label(g, positions[i] + w / 2, 26, v, {
        size: 15,
        anchor: "middle",
      });
    });
    s += label(g, 20, 67, "Target sample");
    s +=
      chip(g, positions[0], 45, w, "is", "accepted") +
      chip(g, positions[1], 45, w, "blue", "pending");
    s += label(g, positions[2] + w / 2, 67, "—", { anchor: "middle" });
    s += label(g, 20, 117, "Redraft D");
    ["is", "clear", "now"].forEach((v, i) => {
      s += chip(g, positions[i], 95, w, v, i === 2 ? "draft" : "quiet");
    });
    s += g.line(20, 147, 420, 147, { stroke: "#4a5546", width: 1 });
    s += label(g, 20, 172, "Next canvas");
    const p = progress(g, t, 0.1, 0.84),
      sx = positions[1],
      sy = 45,
      dx = 112,
      dy = 181;
    const v = progress(g, t, 0.14, 0.88);
    s += g.box(dx, dy, w, 32, {
      fill: "#202923",
      stroke: "#577367",
      radius: 6,
    });
    s += g.box(309, dy, w, 32, {
      fill: "#212a20",
      stroke: "#5d7452",
      radius: 6,
    });
    s += label(g, 100, dy + 21, "P", { size: 16, fill: cyan, anchor: "end" });
    s += label(g, 299, dy + 21, "V begins", {
      size: 15,
      fill: lime,
      anchor: "end",
    });
    // Copies move down into the next packed input while their source row stays visible.
    if (p > 0)
      s += group(
        chip(g, g.lerp(sx, dx, p), g.lerp(sy, dy, p), w, "blue", "pending"),
        p < 0.08 ? p / 0.08 : 1,
      );
    if (v > 0)
      s += group(
        chip(
          g,
          g.lerp(positions[2], 309, v),
          g.lerp(95, dy, v),
          w,
          "now",
          "draft",
        ),
        v < 0.08 ? v / 0.08 : 1,
      );
    return s;
  }
  window.soloClips.one = {
    steps: [
      {
        title: "Pack the input rows",
        caption:
          "One input holds the pending token P, the current proposal V and the parallel redraft rows D.",
      },
      {
        title: "Verify and draft together",
        caption:
          "P and V verify causally with LoRA off. In this mask, D sees P, V and all D rows with LoRA on.",
      },
      {
        title: "Keep the unused redraft rows",
        caption:
          "After “is” matches, the target’s “blue” becomes the pending token and the remaining D row supplies “now” for the next proposal.",
      },
    ],
    draw(step, t, g) {
      return [pack, parallel, select][step](g, t);
    },
  };
})();
