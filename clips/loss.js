(() => {
  const green = "#b5ef75";
  const cyan = "#91d9d5";
  const amber = "#f4bd70";
  const ink = "#e9f1e2";
  const muted = "#aebcaf";
  const dim = "#849286";
  const rail = "#354137";
  const bg = "#1b211c";

  // Illustrative two-token vocabulary at position 1:
  // p=(.70,.30), q=(.30,.70), then q=(.50,.50) with p fixed.
  // In this sampled training block positions 1 and 2 were accepted and 3
  // rejected. The EL component uses exactly those three positions.
  const steps = [
    {
      title: "Find the active prefix",
      caption:
        "In this training example, the frozen verifier accepts two draft tokens. The loss also supervises the first rejected token.",
    },
    {
      title: "Measure distribution overlap",
      caption:
        "At position 1, take the smaller probability for each token and add them. This overlap equals 1 − TV.",
    },
    {
      title: "Count surviving prefixes",
      caption:
        "Accepting all three has probability 0.60 × 0.80 × 0.50 = 0.24. The expected draft length is the sum of the three prefix probabilities.",
    },
    {
      title: "Improve the draft",
      caption:
        "Hold the verifier and the active positions fixed. Moving draft probability for A from 0.30 to 0.50 raises the first overlap and every prefix probability.",
    },
  ];

  function rectangle(x, y, w, h, fill, radius = 0) {
    return (
      '<rect x="' +
      x +
      '" y="' +
      y +
      '" width="' +
      w +
      '" height="' +
      h +
      '" rx="' +
      radius +
      '" fill="' +
      fill +
      '"/>'
    );
  }

  function stage(g, t, start, end) {
    return g.ease(Math.max(0, Math.min(1, (t - start) / (end - start))));
  }

  function activePrefix(t, g) {
    const states = ["Accepted", "Accepted", "Rejected", "Ignored"];
    const colors = [green, green, amber, dim];
    const fills = ["#304326", "#304326", "#473927", "#272e29"];
    const blocks = [];
    blocks.push(
      g.text(22, 30, "Sampled training block", {
        size: 18,
        fill: ink,
        weight: 650,
      }),
    );
    for (let i = 0; i < 4; i++) {
      const x = 22 + i * 103;
      const reveal = stage(g, t, i * 0.14, 0.23 + i * 0.14);
      blocks.push(
        g.box(x, 55, 89, 67, { fill: bg, stroke: "#48594b", radius: 7 }),
      );
      blocks.push(
        '<g opacity="' +
          reveal +
          '">' +
          g.box(x, 55, 89, 67, {
            fill: fills[i],
            stroke: colors[i],
            radius: 7,
          }) +
          "</g>",
      );
      blocks.push(
        g.text(x + 44.5, 86, String(i + 1), {
          size: 25,
          fill: i === 3 ? dim : ink,
          anchor: "middle",
          weight: 650,
        }),
      );
      blocks.push(
        '<g opacity="' +
          reveal +
          '">' +
          g.text(x + 44.5, 110, states[i], {
            size: 14.5,
            fill: colors[i],
            anchor: "middle",
          }) +
          "</g>",
      );
    }
    const bracket = stage(g, t, 0.48, 0.92);
    blocks.push(
      g.line(22, 135, 22, 147, { stroke: cyan, width: 2, opacity: bracket }),
    );
    blocks.push(
      g.line(22, 147, 22 + 295 * bracket, 147, { stroke: cyan, width: 2 }),
    );
    blocks.push(
      g.line(317, 135, 317, 147, { stroke: cyan, width: 2, opacity: bracket }),
    );
    blocks.push(
      '<g opacity="' +
        bracket +
        '">' +
        g.text(22, 181, "3 supervised positions", {
          size: 22,
          fill: cyan,
          weight: 600,
        }) +
        "</g>",
    );
    return blocks.join("");
  }

  function overlap(t, g) {
    const blocks = [];
    const reveal = stage(g, t, 0.1, 0.6);
    const highlight = stage(g, t, 0.48, 0.89);
    blocks.push(
      g.text(22, 28, "Position 1", { size: 18, fill: ink, weight: 650 }),
    );
    blocks.push(
      g.text(188, 58, "Token A", { size: 16, fill: muted, anchor: "middle" }),
    );
    blocks.push(
      g.text(339, 58, "Token B", { size: 16, fill: muted, anchor: "middle" }),
    );
    for (const [i, row] of [
      ["Verifier", [0.7, 0.3], cyan],
      ["Drafter", [0.3, 0.7], amber],
    ].entries()) {
      const [name, probs, color] = row;
      const y = 79 + i * 44;
      blocks.push(
        g.text(22, y + 12, name, { size: 17, fill: color, weight: 550 }),
      );
      probs.forEach((prob, token) => {
        const x = 117 + token * 151;
        blocks.push(rectangle(x, y, 86, 14, rail, 3));
        blocks.push(rectangle(x, y, 86 * prob * reveal, 14, color, 3));
        blocks.push(rectangle(x, y, 86 * 0.3 * highlight, 14, green, 3));
        blocks.push(
          g.text(x + 96, y + 13, prob.toFixed(2), { size: 16, fill: ink }),
        );
      });
    }
    blocks.push(g.line(22, 162, 418, 162, { stroke: "#3d4b40", width: 1 }));
    blocks.push(
      '<g opacity="' +
        stage(g, t, 0.52, 0.92) +
        '">' +
        g.text(22, 197, "Overlap = 0.30 + 0.30 = 0.60", {
          size: 21,
          fill: green,
          weight: 600,
        }) +
        "</g>",
    );
    return blocks.join("");
  }

  function survival(step, t, g) {
    const improving = step === 3;
    const update = improving ? stage(g, t, 0.12, 0.91) : 0;
    const alpha = [g.lerp(0.6, 0.8, update), 0.8, 0.5];
    let probability = 1;
    let sum = 0;
    const blocks = [];
    blocks.push(g.text(20, 26, "Overlap", { size: 16, fill: muted }));
    alpha.forEach((a, i) => {
      blocks.push(
        g.chip(91 + i * 111, 6, 99, i + 1 + " · " + a.toFixed(2), {
          fill: i === 0 && improving ? "#334b27" : "#25312a",
          stroke: i === 0 && improving ? green : "#455c4b",
          color: i === 0 && improving ? green : ink,
          size: 16,
          h: 30,
        }),
      );
    });
    alpha.forEach((a, i) => {
      probability *= a;
      const reveal = improving
        ? 1
        : stage(g, t, 0.02 + i * 0.17, 0.34 + i * 0.17);
      const visible = probability * reveal;
      sum += probability;
      const y = 59 + 35 * i;
      blocks.push(
        g.text(20, y + 12, ["Token 1", "First 2", "First 3"][i], {
          size: 16,
          fill: muted,
        }),
      );
      blocks.push(rectangle(92, y, 247, 15, rail, 3));
      blocks.push(rectangle(92, y, 247 * visible, 15, green, 3));
      if (improving) {
        const previous = [0.6, 0.48, 0.24][i];
        blocks.push(
          g.line(92 + 247 * previous, y - 3, 92 + 247 * previous, y + 18, {
            stroke: "#718174",
            width: 1.5,
            dash: "3 2",
          }),
        );
      }
      blocks.push(
        g.text(414, y + 13, probability.toFixed(2), {
          size: 18,
          fill: ink,
          anchor: "end",
          weight: 600,
        }),
      );
    });
    blocks.push(g.line(20, 159, 418, 159, { stroke: "#3d4b40", width: 1 }));
    const showTotal = improving ? 1 : stage(g, t, 0.61, 0.9);
    blocks.push('<g opacity="' + showTotal + '">');
    blocks.push(
      g.text(20, 183, "Expected draft tokens", { size: 16, fill: muted }),
    );
    blocks.push(
      g.text(414, 184, sum.toFixed(2), {
        size: 21,
        fill: green,
        anchor: "end",
        weight: 650,
      }),
    );
    blocks.push(
      g.text(20, 215, "EL loss = 1 − " + sum.toFixed(2) + " / 3", {
        size: 17,
        fill: ink,
      }),
    );
    blocks.push(
      g.text(414, 216, (1 - sum / 3).toFixed(2), {
        size: 21,
        fill: cyan,
        anchor: "end",
        weight: 650,
      }),
    );
    blocks.push("</g>");
    return blocks.join("");
  }

  window.soloClips.loss = {
    steps,
    draw(step, t, g) {
      if (step === 0) return activePrefix(t, g);
      if (step === 1) return overlap(t, g);
      return survival(step, t, g);
    },
  };
})();
