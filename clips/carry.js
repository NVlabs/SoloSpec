(() => {
  "use strict";
  const cyan = "#93d8cf",
    green = "#b5ef50",
    amber = "#f1ba88";
  const pale = "#e7efe1",
    muted = "#b5c1b0",
    faint = "#485147";
  const words = ["is", "clear", "today"];
  const columns = [110, 211, 312];
  const styles = {
    normal: { fill: "#263226", stroke: "#667f5d", color: pale },
    match: { fill: "#adE256", stroke: green, color: "#182213" },
    miss: { fill: "#3b2f25", stroke: "#a57c58", color: amber },
    pending: { fill: "#223a36", stroke: "#72aa9f", color: cyan },
    seed: { fill: "#233731", stroke: "#76a998", color: cyan },
    ghost: { fill: "#1e241f", stroke: "#414c41", color: "#a2ad9e" },
  };
  const chip = (g, x, y, w, label, kind) =>
    g.chip(x, y, w, label, { ...styles[kind], size: 17, h: 34 });
  const label = (g, x, y, s, extra = {}) =>
    g.text(x, y, s, { size: 16, fill: muted, ...extra });
  const group = (s, opacity) => `<g opacity="${opacity}">${s}</g>`;
  const progress = (g, t, a, b) =>
    g.ease(Math.max(0, Math.min(1, (t - a) / (b - a))));
  function histogram(g, x, y, color = cyan) {
    const heights = [6, 12, 20, 9];
    return heights
      .map((h, i) =>
        g.box(x + i * 8, y + 21 - h, 5, h, {
          fill: color,
          stroke: "none",
          radius: 1,
        }),
      )
      .join("");
  }
  function verify(g, t) {
    let s =
      label(g, 20, 34, "Context") +
      g.text(110, 34, "The sky", { size: 21, fill: pale, weight: 550 });
    s += label(g, 20, 85, "Draft");
    const check = progress(g, t, 0.1, 0.46),
      mismatch = progress(g, t, 0.35, 0.76);
    words.forEach((word, i) => {
      s += chip(
        g,
        columns[i],
        62,
        90,
        word,
        i === 1 && mismatch > 0.5 ? "miss" : "normal",
      );
    });
    s += label(g, 20, 143, "Verifier");
    s += group(
      chip(g, columns[0], 120, 90, "is", "match"),
      0.16 + 0.84 * check,
    );
    s += group(
      chip(g, columns[1], 120, 90, "blue", "pending"),
      0.16 + 0.84 * mismatch,
    );
    s += group(
      g.box(columns[2], 120, 90, 34, {
        fill: "#1e2d28",
        stroke: "#5c8777",
        radius: 6,
      }) + histogram(g, 343, 126),
      0.22 + 0.78 * progress(g, t, 0.55, 0.88),
    );
    s += g.line(20, 176, 420, 176, { stroke: faint, width: 1 });
    s +=
      label(g, 20, 211, "Output") +
      group(
        g.text(110, 211, "The sky is blue", {
          size: 23,
          fill: pale,
          weight: 550,
        }),
        0.2 + 0.8 * mismatch,
      );
    return s;
  }
  function shift(g, t) {
    const move = progress(g, t, 0.1, 0.86);
    let s = label(g, 20, 30, "Verifier positions");
    const x = [31, 165, 299],
      w = 110;
    ["1 · match", "2 · stop", "3 · unused"].forEach((name, i) => {
      s += g.text(x[i] + w / 2, 58, name, {
        size: 15,
        fill: i === 2 ? cyan : muted,
        anchor: "middle",
      });
    });
    s +=
      chip(g, x[0], 68, w, "is", "ghost") +
      chip(g, x[1], 68, w, "blue", "ghost");
    s += g.box(x[2], 68, w, 34, {
      fill: "#203129",
      stroke: "#6d9d86",
      radius: 6,
    });
    s += group(histogram(g, 339, 74), 0.25);
    s += g.line(20, 119, 420, 119, { stroke: faint, width: 1 });
    s += label(g, 417, 146, "Next draft positions", { anchor: "end" });
    x.forEach((cx, i) => {
      s += g.box(cx, 160, w, 34, {
        fill: i === 0 ? "#203129" : "#222821",
        stroke: i === 0 ? "#6d9d86" : faint,
        radius: 6,
      });
      if (i > 0) s += label(g, cx + w / 2, 183, "mask", { anchor: "middle" });
      s += label(g, cx + w / 2, 218, `slot ${i + 1}`, {
        size: 14,
        anchor: "middle",
      });
    });
    s += `<path d="M354 102 C354 145 86 116 86 158" fill="none" stroke="#70a58e" stroke-width="1.7" stroke-dasharray="4 5"/>`;
    const cx = g.lerp(339, 71, move),
      cy = g.lerp(74, 166, move) - 12 * Math.sin(move * Math.PI);
    s += histogram(g, cx, cy);
    return s;
  }
  function blend(g, t) {
    const mix = progress(g, t, 0.04, 0.76),
      ready = progress(g, t, 0.54, 0.92);
    let s =
      label(g, 20, 27, "Top-k candidates") +
      label(g, 267, 27, "Weighted input");
    ["today", "now", "…"].forEach((word, i) => {
      const cy = 53 + 26 * i;
      s += label(g, 20, cy + 5, word, { fill: pale });
      s += g.box(80, cy - 6, [57, 36, 17][i], 10, {
        fill: cyan,
        stroke: "none",
        radius: 2,
      });
      const path = `M148 ${cy} C194 ${cy} 191 77 238 77`;
      s += `<path d="${path}" stroke="#486c5c" stroke-width="1.4" fill="none"/>`;
      const x = g.lerp(148, 237, mix),
        y = g.lerp(cy, 77, mix);
      if (mix < 0.97)
        s += g.box(x - 3, y - 3, 6, 6, {
          fill: cyan,
          stroke: "none",
          radius: 1,
        });
    });
    s += g.box(238, 57, 164, 42, {
      fill: "#253c33",
      stroke: "#79ae99",
      radius: 6,
    });
    s += g.text(320, 84, "Σ weight × E", {
      size: 18,
      fill: cyan,
      anchor: "middle",
      weight: 550,
    });
    s += g.line(20, 126, 420, 126, { stroke: faint, width: 1 });
    s += label(g, 21, 152, "Pending") + label(g, 121, 152, "Next draft inputs");
    s += chip(g, 20, 170, 88, "blue", "pending");
    const slotX = [121, 222, 323];
    ["soft seed", "mask", "mask"].forEach((word, i) => {
      s += group(
        chip(g, slotX[i], 170, 94, word, i === 0 ? "seed" : "ghost"),
        i === 0 ? 0.26 + 0.74 * ready : 1,
      );
    });
    if (ready > 0 && ready < 1) {
      s += g.box(g.lerp(317, 165, ready), g.lerp(101, 173, ready), 7, 7, {
        fill: cyan,
        stroke: "none",
        radius: 2,
      });
    }
    return s;
  }
  window.soloClips.carry = {
    steps: [
      {
        title: "Find the first mismatch",
        caption:
          "The verifier accepts “is” and samples “blue” in place of “clear”. Its third prediction is still available.",
      },
      {
        title: "Shift the unused prediction",
        caption:
          "Two tokens were committed, so the verifier’s third distribution shifts left into the first slot of the next draft.",
      },
      {
        title: "Mix the candidate embeddings",
        caption:
          "The renormalized top-k probabilities weight the candidate embeddings E. Newly exposed slots receive mask tokens.",
      },
    ],
    draw(step, t, g) {
      return [verify, shift, blend][step](g, t);
    },
  };
})();
