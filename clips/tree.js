(() => {
  const green = "#bcf66b";
  const cyan = "#86dddf";
  const amber = "#f6c37b";
  const muted = "#b5beb2";
  const neutral = { fill: "#283229", stroke: "#5a695a", color: "#eff4ea" };
  const rootStyle = { fill: "#233a3a", stroke: "#649997", color: cyan };
  const matchedStyle = { fill: "#b9ec72", stroke: green, color: "#1c2a12" };
  const clamp = (v) => Math.max(0, Math.min(v, 1));
  const progress = (t, start, duration, g) =>
    g.ease(clamp((t - start) / duration));
  const layer = (opacity, svg) =>
    '<g opacity="' + opacity + '">' + svg + "</g>";
  const dot = (x, y, r, color) =>
    '<circle cx="' +
    x +
    '" cy="' +
    y +
    '" r="' +
    r +
    '" fill="' +
    color +
    '"/>';

  const lists = [
    ["sat", "is", "ran"],
    ["on", "a", "down"],
    ["the", "by", "a"],
  ];

  function parallelCandidates(t, g) {
    let svg = g.chip(13, 12, 104, "Pending · cat", {
      ...rootStyle,
      h: 28,
      size: 15,
    });
    svg += g.text(426, 32, "One draft pass", {
      fill: muted,
      size: 16,
      anchor: "end",
    });
    lists.forEach((words, depth) => {
      const x = 13 + depth * 143;
      svg += g.text(x + 64, 70, "Position " + (depth + 1), {
        anchor: "middle",
        size: 17,
      });
      words.forEach((word, rank) => {
        const y = 83 + rank * 43;
        svg += g.box(x, y, 128, 34, {
          fill: "#1e291f",
          stroke: "#394939",
          radius: 5,
        });
        const s = progress(t, 0.04 + rank * 0.09, 0.55, g);
        const tokenY = g.lerp(41, y, s);
        const tokenX = g.lerp(156, x, s);
        const style =
          rank === 0
            ? { fill: "#30412a", stroke: "#799e54", color: green }
            : neutral;
        svg += layer(
          s,
          g.chip(tokenX, tokenY, 128, word, { ...style, h: 34, size: 19 }),
        );
      });
    });
    return svg;
  }

  function rerank(t, g) {
    const parentX = 11,
      headX = 97,
      childStart = 195,
      childGap = 77;
    let svg = g.text(12, 27, "Parent", { fill: muted, size: 16 });
    svg += g.text(194, 27, "Children ranked by score", {
      fill: muted,
      size: 16,
    });
    svg += g.box(headX, 53, 75, 139, {
      fill: "#3b3224",
      stroke: "#987c55",
      radius: 8,
    });
    svg += g.text(headX + 37, 116, "Tree", {
      anchor: "middle",
      fill: amber,
      size: 17,
      weight: 650,
    });
    svg += g.text(headX + 37, 137, "head", {
      anchor: "middle",
      fill: amber,
      size: 17,
      weight: 650,
    });

    const baseScores = [0.44, 0.29, 0.12];
    const parents = [
      { word: "sat", rank: [0, 2, 1], scores: [0.71, 0.06, 0.14] },
      { word: "is", rank: [2, 0, 1], scores: [0.08, 0.58, 0.21] },
    ];
    parents.forEach((parent, row) => {
      const y = 66 + row * 83;
      const input = progress(t, row * 0.04, 0.32, g);
      const swap = progress(t, 0.25 + row * 0.07, 0.53, g);
      svg += g.line(75, y + 15, headX, y + 15, { stroke: "#6f8071" });
      svg += g.line(headX + 75, y + 15, childStart - 4, y + 15, {
        stroke: "#6f8071",
      });
      svg += g.chip(parentX, y, 64, parent.word, { ...rootStyle, size: 18 });
      if (input > 0 && input < 1)
        svg += dot(g.lerp(75, headX, input), y + 15, 4, cyan);

      lists[1].forEach((word, k) => {
        const rank = parent.rank[k];
        const x = childStart + childGap * g.lerp(k, rank, swap);
        const dy =
          rank === k ? 0 : Math.sign(rank - k) * Math.sin(Math.PI * swap) * 24;
        const tokenY = y + dy;
        const score = g.lerp(baseScores[k], parent.scores[k], swap);
        const first = swap < 0.5 ? k === 0 : rank === 0;
        const style = first
          ? { fill: "#30452c", stroke: "#7caa5b", color: green }
          : neutral;
        svg += g.chip(x, tokenY, 68, word, { ...style, h: 31, size: 18 });
        svg += g.text(x + 34, tokenY + 50, score.toFixed(2), {
          anchor: "middle",
          fill: first ? green : muted,
          size: 15,
        });
      });
    });
    return svg;
  }

  // The illustrative tree and accepted words follow the manuscript's Figure 13.
  // Coordinates are top-left corners. Parents precede children for best-first growth.
  const tree = [
    { word: "cat", x: 12, y: 97, w: 59, parent: -1 },
    { word: "sat", x: 119, y: 61, w: 58, parent: 0 },
    { word: "is", x: 119, y: 147, w: 58, parent: 0 },
    { word: "on", x: 234, y: 38, w: 62, parent: 1 },
    { word: "down", x: 234, y: 96, w: 62, parent: 1 },
    { word: "a", x: 234, y: 152, w: 62, parent: 2 },
    { word: "the", x: 361, y: 38, w: 66, parent: 3 },
    { word: "by", x: 361, y: 96, w: 66, parent: 4 },
  ];
  const sampledPath = [1, 4, 7];
  const height = 31;

  function branches(t, verifying, g) {
    const arrival = tree.map((_, index) =>
      index === 0 || verifying
        ? 1
        : progress(t, 0.025 + (index - 1) * 0.112, 0.18, g),
    );
    const entered = arrival.filter((value) => value >= 0.999).length;
    const walk = sampledPath.map((_, i) =>
      verifying ? progress(t, 0.09 + i * 0.22, 0.2, g) : 0,
    );
    const matched = walk.filter((value) => value >= 0.999).length;
    let svg = g.text(
      13,
      23,
      verifying ? "Verifier samples" : "Best-first expansion",
      { size: 17, weight: 600 },
    );
    svg += g.text(
      426,
      23,
      verifying ? "One verification pass" : entered + " / 8 nodes",
      { anchor: "end", size: 16, fill: verifying ? cyan : amber },
    );

    tree.slice(1).forEach((node, i) => {
      const index = i + 1,
        s = arrival[index],
        parent = tree[node.parent];
      if (s <= 0) return;
      const x0 = parent.x + parent.w,
        y0 = parent.y + height / 2;
      const x1 = node.x,
        y1 = node.y + height / 2;
      svg += g.line(x0, y0, g.lerp(x0, x1, s), g.lerp(y0, y1, s), {
        stroke: verifying ? "#49574a" : "#7d9574",
        width: 2,
      });
      const pathIndex = sampledPath.indexOf(index);
      if (verifying && pathIndex >= 0 && walk[pathIndex] > 0) {
        const f = walk[pathIndex];
        const x = g.lerp(x0, x1, f),
          y = g.lerp(y0, y1, f);
        svg += g.line(x0, y0, x, y, { stroke: green, width: 3 });
        if (f < 1) svg += dot(x, y, 4, cyan);
      }
    });
    tree.forEach((node, index) => {
      const s = arrival[index];
      if (s <= 0) return;
      const parent = index ? tree[node.parent] : node;
      const x = index ? g.lerp(parent.x + parent.w, node.x, s) : node.x;
      const y = g.lerp(parent.y, node.y, s);
      const pathIndex = sampledPath.indexOf(index);
      const selected = pathIndex >= 0 && walk[pathIndex] >= 0.94;
      const style = index === 0 ? rootStyle : selected ? matchedStyle : neutral;
      svg += layer(
        s,
        g.chip(x, y, node.w, node.word, { ...style, h: height, size: 18 }),
      );
    });
    if (verifying) {
      const bonus = progress(t, 0.77, 0.18, g);
      svg += g.text(
        13,
        218,
        matched + (matched === 1 ? " token matched" : " tokens matched"),
        { size: 16, fill: green },
      );
      svg += layer(
        bonus,
        g.chip(g.lerp(264, 252, bonus), 196, 175, "+1 bonus token", {
          fill: "#223b3b",
          stroke: "#649997",
          color: cyan,
          h: 30,
          size: 16,
        }),
      );
    } else {
      svg += g.text(13, 218, "Budget includes the pending root token.", {
        size: 16,
        fill: muted,
      });
    }
    return svg;
  }

  window.soloClips.tree = {
    steps: [
      {
        title: "Draft in parallel",
        caption:
          "One draft pass returns a separate candidate list for each future position.",
      },
      {
        title: "Score children per parent",
        caption:
          "A small learned head re-ranks the same children, favoring “on” after “sat” and “a” after “is”.",
      },
      {
        title: "Grow the candidate tree",
        caption:
          "Best-first expansion spends a fixed node budget on high-scoring paths, optionally hedged with the verifier’s sampling noise.",
      },
      {
        title: "Follow the verifier’s samples",
        caption:
          "The target scores the whole tree in one pass, then commits matching children and one bonus token.",
      },
    ],
    draw(step, t, g) {
      if (step === 0) return parallelCandidates(t, g);
      if (step === 1) return rerank(t, g);
      return branches(t, step === 3, g);
    },
  };
})();
