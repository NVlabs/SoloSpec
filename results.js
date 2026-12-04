(() => {
  // Tables 4–6 and Figure 9. Each method lists RTX PRO 6000, GB300, DGX Spark.
  // Each GPU has [speedup, accepted length] arrays, ordered as
  // mean, Qual (Coding on Spark), 16K, 32K, 128K, GPQA-Diamond, LiveCodeBench.
  // Empty cells represent unpublished measurements. Mean accepted lengths come
  // directly from Figures 1, 6, 9, 15, and section 7 for Inkling on GB300/Spark.
  const performance = {
    "Qwen3.8-27B": {
      "SoloSpec one-pass": [
        [[3.15, 3.1, 3.53, 2.77, 3.26, 2.73, 2.43], [4.4, 3.9, 4.7, 3.9, 5.1, 3.4, 3.0]],
        [[3.51, 3.18, 3.71, 3.16, 4.07, null, null], [null, 3.9, 4.5, 3.9, 5.4, null, null]],
        [[3.65, 5.51, 3.92, 3.2, 3.88], [null, 6.6, 4.7, 3.9, 5.0]],
      ],
      "SoloSpec two-pass": [
        [[3.07, 2.8, 3.36, 2.74, 3.46, 2.45, 2.23], [6.71, 6.0, 7.5, 6.3, 7.1, 5.5, 5.0]],
        [[2.45, 2.34, 2.7, 2.05, 2.78, null, null], [null, 5.5, 7.5, 5.6, 7.2, null, null]],
        [[3.32, 4.49, 3.4, 2.77, 3.89], [null, 10.1, 7.6, 6.2, 7.1]],
      ],
      "DFlash2": [
        [[2.67, 2.72, 2.53, 2.38, 3.11, 2.5, 2.26], [3.92, 3.9, 3.7, 3.5, 4.6, 3.7, 3.3]],
        [[2.88, 2.8, 2.71, 2.61, 3.47, null, null], [null, 3.9, 3.5, 3.3, 4.2, null, null]],
        [[2.9, 4.83, 2.71, 2.55, 3.54], [null, 6.8, 3.8, 3.5, 4.7]],
      ],
      "MTP": [
        [[2.05, 1.97, 2.21, 1.86, 2.19, 1.9, 1.72], [3.8, 3.4, 3.9, 3.4, 4.8, 2.9, 2.4]],
        [[2.33, 1.93, 2.36, 2.17, 2.98, null, null], [null, 3.5, 3.5, 3.1, 4.2, null, null]],
        [[2.21, 3.0, 2.24, 1.9, 2.53], [null, 5.0, 3.8, 3.3, 4.9]],
      ],
      "DSpark": [
        [[1.94, 1.7, 2.08, 1.82, 2.22, 2.0, 1.83], [2.7, 2.4, 2.9, 2.5, 3.1, 2.7, 2.5]],
        [[2.1, 1.8, 2.21, 1.98, 2.48, null, null], [null, 2.4, 2.9, 2.6, 3.2, null, null]],
        [[2.15, 3.06, 2.19, 1.92, 2.35], [null, 4.0, 2.9, 2.5, 3.2]],
      ],
    },
    "Qwen3.6-35B-A3B": {
      "SoloSpec two-pass": [
        [[1.6, 1.6, 1.59, 1.41, 1.82, 1.86, 1.85], [5.6, 5.4, 5.5, 5.0, 6.5, 6.7, 6.7]],
        [[1.36, 1.39, 1.41, 1.24, 1.39, 1.72, 1.7], [null, 5.4, 5.3, 5.0, 6.5, 6.8, 6.6]],
        [[1.52, 2.13, 1.44, 1.37, 1.79], [null, 8.1, 5.5, 4.2, 6.5]],
      ],
      "DFlash": [
        [[1.34, 1.41, 1.33, 1.25, 1.36, 1.75, 1.79], [3.0, 3.1, 2.9, 2.7, 3.1, 4.1, 4.1]],
        [[1.15, 1.2, 1.14, 1.11, 1.15, 1.57, 1.67], [null, 3.1, 2.9, 2.8, 3.3, 4.5, 4.6]],
        [[1.31, 1.88, 1.2, 1.21, 1.55], [null, 5.8, 2.8, 2.8, 3.1]],
      ],
      "MTP": [
        [[1.39, 1.41, 1.41, 1.31, 1.44, 1.6, 1.54], [3.0, 3.0, 2.8, 2.9, 3.5, 3.5, 3.4]],
        [[1.33, 1.22, 1.33, 1.15, 1.65, 1.17, 1.41], [null, 3.4, 3.4, 3.1, 4.4, 4.2, 4.0]],
        [[1.39, 1.65, 1.38, 1.28, 1.53], [null, 3.9, 2.7, 2.8, 3.0]],
      ],
    },
    "Gemma-4-31B": {
      "SoloSpec one-pass": [
        [[2.98, 3.05, 3.32, 2.66, 2.93, 3.71, 4.14], [4.7, 4.5, 5.2, 4.2, 5.0, 5.6, 6.1]],
        [[3.5, 3.47, 3.61, 3.03, 3.96, null, null], [null, 4.9, 5.6, 4.6, 5.7, null, null]],
        [[3.73, 5.37, 4.2, 3.14, 3.93], [null, 6.8, 5.5, 4.2, 5.2]],
      ],
      "SoloSpec two-pass": [
        [[2.82, 2.81, 3.04, 2.47, 2.97, 3.91, 4.29], [7.17, 6.7, 7.5, 6.3, 8.3, 9.3, 10.3]],
        [[3.26, 3.2, 3.45, 2.82, 3.65, 4.29, 4.79], [null, 6.7, 7.5, 6.3, 8.3, 9.2, 10.2]],
        [[2.72, 3.87, 2.89, 2.37, 2.94], [null, 9.0, 6.9, 5.7, 7.1]],
      ],
      "DFlash": [
        [[2.39, 2.5, 2.31, 2.14, 2.63, 3.78, 4.25], [3.19, 3.4, 3.0, 2.8, 3.5, 5.2, 5.8]],
        [[2.63, 2.78, 2.55, 2.32, 2.91, 4.08, 4.54], [null, 3.4, 3.2, 2.9, 3.7, 5.1, 5.7]],
        [[2.39, 4.45, 2.29, 2.12, 2.8], [null, 6.0, 3.1, 2.9, 3.9]],
      ],
      "MTP": [
        [[2.29, 2.4, 2.32, 2.14, 2.31, 3.15, 3.3], [3.6, 3.8, 3.7, 3.2, 3.6, 4.9, 5.2]],
        [[2.71, 2.73, 2.73, 2.37, 3.06, 3.46, 3.66], [null, 3.8, 3.9, 3.4, 4.5, 4.8, 5.1]],
        [[2.47, 3.54, 2.65, 2.26, 2.52], [null, 5.3, 3.7, 3.2, 4.0]],
      ],
    },
    "Gemma-4-26B-A4B": {
      "SoloSpec two-pass": [
        [[1.57, 1.5, 1.66, 1.5, 1.62, 1.84, 2.0], [5.6, 5.4, 6.1, 5.4, 5.7, 6.9, 7.6]],
        [[2.08, 1.96, 2.29, 1.93, 2.17, 2.49, 2.75], [null, 6.0, 6.9, 5.8, 6.6, 7.8, 8.7]],
        [[1.69, 1.89, 1.61, 1.52, 1.96], [null, 7.2, 5.8, 5.2, 5.8]],
      ],
      "DFlash": [
        [[1.14, 1.08, 1.18, 1.06, 1.27, 1.65, 1.82], [2.8, 2.9, 2.8, 2.6, 3.1, 4.5, 5.0]],
        [[1.58, 1.57, 1.6, 1.51, 1.64, 2.55, 2.85], [null, 3.2, 3.0, 2.9, 3.3, 4.8, 5.3]],
        [[1.28, 1.53, 1.19, 1.14, 1.54], [null, 4.5, 2.7, 2.5, 3.0]],
      ],
      "MTP": [
        [[1.1, 1.09, 1.11, 1.06, 1.14, 1.24, 1.3], [3.0, 2.8, 3.5, 2.7, 3.0, 4.1, 4.3]],
        [[1.37, 1.38, 1.43, 1.28, 1.38, 1.64, 1.73], [null, 3.3, 3.5, 3.2, 3.6, 4.1, 4.3]],
        [[1.24, 1.29, 1.21, 1.14, 1.39], [null, 4.4, 2.9, 2.7, 3.0]],
      ],
    },
    "DiffusionGemma-26B-A4B": {
      "SoloSpec two-pass": [
        [[1.81, 1.63, 2.13, 1.59, 1.94, 1.98, 2.24], [6.5, 5.9, 7.8, 5.8, 6.9, 7.5, 8.5]],
        [[2.52, 2.19, 2.76, 2.21, 3.03, 2.92, 3.42], [null, 6.9, 8.4, 6.8, 9.4, 9.4, 10.9]],
        [[1.86, 2.25, 1.92, 1.58, 2.13], [null, 8.7, 7.0, 5.5, 6.3]],
      ],
      "Native diffusion (lossy)": [
        [[1.52, 2.05, 1.79, 1.28, 1.14, 2.28, 2.52], []],
        [[2.76, 3.88, 3.32, 2.42, 1.86, 4.47, 4.93], []],
        [[1.39, 2.79, 1.75, 1.21, 1.28], []],
      ],
    },
    "Nemotron-3.5-Lightning": {
      "SoloSpec two-pass": [
        [[1.31, 1.28, 1.34, 1.27, 1.35, 1.37, 1.31], [4.2, 4.2, 4.4, 4.3, 4.6, 4.5, 4.4]],
        [[1.88, 1.86, 2.03, 1.81, 1.84, 1.98, 1.91], [null, 4.2, 4.9, 4.4, 4.6, 4.5, 4.4]],
        [[1.38, 1.63, 1.26, 1.41, 1.47], [null, 5.5, 4.0, 4.5, 4.6]],
      ],
      "DSpark": [
        [[1.05, 1.1, 0.92, 0.96, 1.23, 1.35, 1.32], [2.8, 2.9, 2.4, 2.5, 3.3, 3.6, 3.6]],
        [[1.3, 1.42, 1.13, 1.23, 1.43, 1.77, 1.76], [null, 2.9, 2.4, 2.6, 3.0, 3.6, 3.6]],
        [[1.13, 1.51, 1.02, 1.06, 1.32], [null, 4.3, 2.1, 2.6, 3.1]],
      ],
    },
    "Inkling-2-Mini": {
      "SoloSpec two-pass": [
        [[2.25, 2.0, 2.22, 2.17, 2.66], [4.56, 4.1, 4.6, 4.4, 5.2]],
        [[1.96], [4.5]],
        [[2.05], [4.6]],
      ],
      "DSpark": [
        [[1.8, 1.51, 1.74, 1.72, 2.32], [3.11, 2.7, 3.1, 3.0, 3.8]],
        [[1.68], [3.2]],
        [[1.61], [3.1]],
      ],
    },
  };
  // Figure 1 and section 4 report full SoloSpec counts where available.
  // Other SoloSpec counts are the served two-pass adapters in Table 10.
  const parameters = {
    "Qwen3.8-27B": { "SoloSpec + LiteTree": 101, DFlash2: 1924, MTP: 425, DSpark: 1359 },
    "Qwen3.6-35B-A3B": { "SoloSpec + LiteTree": 264, DFlash: 386, MTP: 845 },
    "Gemma-4-31B": { "SoloSpec + LiteTree": 369, DFlash: 1536, MTP: 470 },
    "Gemma-4-26B-A4B": { "SoloSpec adapter only": 92, DFlash: 430, MTP: 420 },
    "DiffusionGemma-26B-A4B": { "SoloSpec adapter only": 92 },
    "Nemotron-3.5-Lightning": { "SoloSpec adapter only": 146, DSpark: 968 },
    "Inkling-2-Mini": { "SoloSpec + LiteTree": 173, DSpark: 318 },
  };
  const gpuNames = ["RTX PRO 6000 Blackwell Max-Q", "GB300", "DGX Spark"];
  const precision = {
    "Qwen3.8-27B": ["NVFP4"],
    "Qwen3.6-35B-A3B": ["NVFP4 experts, FP8 attention"],
    "Gemma-4-31B": ["NVFP4", "NVFP4 MLP, BF16 attention"],
    "Gemma-4-26B-A4B": ["NVFP4 experts and MLP, FP8 attention", "NVFP4 experts, FP8 attention and MLP"],
    "DiffusionGemma-26B-A4B": ["NVFP4 experts and MLP, FP8 attention", "NVFP4 experts, FP8 attention and MLP"],
    "Nemotron-3.5-Lightning": ["NVFP4 experts, BF16 attention"],
    "Inkling-2-Mini": ["NVFP4, three verifier loops"],
  };
  const metrics = {
    speed: { title: "Decode speedup over autoregressive decoding", unit: "×", spoken: " times AR", index: 0 },
    acceptance: { title: "Tokens committed per verifier call", unit: "", spoken: " tokens per verifier call", index: 1 },
    size: { title: "Additional drafter parameters", unit: "M", spoken: " million parameters" },
  };

  function element(tag, className, content) {
    const node = document.createElement(tag);
    node.className = className;
    if (content !== undefined) node.textContent = content;
    return node;
  }

  function drawChart(plot, axis, rows, limit, metric) {
    const unit = metrics[metric].unit;
    plot.replaceChildren(...rows.map(([method, value]) => {
      const row = element("div", "ss-results-row");
      if (method.startsWith("SoloSpec")) row.dataset.tone = method === "SoloSpec one-pass" ? "one" : "two";
      const track = element("span", "ss-results-track");
      track.setAttribute("aria-hidden", "true");
      const bar = element("span", "ss-results-bar");
      bar.style.setProperty("--ss-bar-width", 100 * value / limit + "%");
      track.append(bar);
      let display = value.toLocaleString("en-US");
      if (metric === "speed") display = value.toFixed(2);
      if (metric === "acceptance") display = value.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 2 });
      row.append(element("span", "ss-results-method", method), track, element("span", "ss-results-value", display + unit));
      return row;
    }));

    const ticks = element("div", "ss-results-ticks");
    for (let index = 0; index <= 4; index += 1) {
      const amount = index * limit / 4;
      const tick = element("span", "", amount ? amount.toLocaleString("en-US") + unit : "0");
      tick.style.setProperty("--ss-tick", index * 25 + "%");
      ticks.append(tick);
    }
    axis.replaceChildren(ticks);
  }

  function workloadNames(gpu) {
    return ["Geometric mean", gpu === 2 ? "Coding" : "Qual", "16K", "32K", "128K", "GPQA-Diamond", "LiveCodeBench"];
  }

  function precisionFor(target, gpu) {
    return precision[target][gpu] || precision[target][0];
  }

  function measurements(metric, target, gpu, workload) {
    const inkling = target === "Inkling-2-Mini";
    const diffusion = target === "DiffusionGemma-26B-A4B";
    const table = "Table " + (gpu + 4);
    if (metric === "size") {
      const source = inkling ? "Figure 1 and section 7" : "Table 10 and section 4";
      let note = "Counts use the served two-pass LoRA rank. Bars marked “+ LiteTree” include the tree head. External drafters use full checkpoint counts.";
      if (target === "Qwen3.8-27B") note += " The adapter alone has 92M parameters in two-pass and 402M in one-pass.";
      if (target === "Gemma-4-31B") note += " The served adapter alone has 360M parameters in either schedule.";
      if (target === "Qwen3.6-35B-A3B") note += " The served adapter alone has 260M parameters.";
      if (inkling) note += " The served adapter alone has 171M parameters.";
      if ("SoloSpec adapter only" in parameters[target]) note += " The adapter-only count excludes the LiteTree head.";
      if (diffusion) note += " Table 10 lists only the SoloSpec adapter for this target.";
      return [source, note];
    }
    let source = inkling ? "Figure 9 and section 7" : table;
    if (metric === "acceptance" && workload === 0 && gpu === 0) {
      if (inkling) source = "Figures 1 and 9";
      else if (target === "Qwen3.8-27B" || target === "Gemma-4-31B") source = "Figures 1 and 6";
      else source = target === "Qwen3.6-35B-A3B" ? "Figure 6" : "Figure 15";
    }
    const parts = [gpuNames[gpu] + ", " + precisionFor(target, gpu) + ", batch size 1, temperature 1."];
    if (workload === 0) {
      const sets = gpu === 2 && !inkling ? "16K, 32K, and 128K" : "Qual, 16K, 32K, and 128K";
      parts.push("The paper reports a geometric mean across " + sets + ".");
    } else if (workload === 4) {
      parts.push("The 128K set contains 30 agentic coding sessions with 131K–191K input tokens.");
    } else if (workload >= 5) {
      parts.push("Reasoning benchmarks use thinking mode.");
    } else {
      parts.push("SPEED-Bench, thinking off.");
    }
    if (metric === "speed") {
      parts.push(diffusion
        ? "Both speeds use Gemma-4-26B-A4B autoregressive decoding as the reference. The native decoder uses lossy denoising with temperature annealed from 0.8 to 0.4. SoloSpec preserves DiffusionGemma’s own causal distribution."
        : "Speedup uses the same target’s autoregressive decode throughput on this GPU. Timings exclude prefill.");
    } else {
      parts.push("Accepted length includes the token supplied by the verifier.");
      if (diffusion) parts.push("The native diffusion decoder measures tokens per denoising pass. Only SoloSpec has a verifier call.");
      if (target === "Nemotron-3.5-Lightning" && gpu === 0 && workload === 0)
        parts.push("The mean reproduces Figure 15. Its SoloSpec measurements differ from the per-set values in Table 4.");
    }
    if (gpu === 2 && target === "Qwen3.8-27B") parts.push("The one-pass run used an earlier checkpoint.");
    if (gpu === 2 && target === "Gemma-4-31B") parts.push("The two-pass run omitted LiteTree.");
    return [source, parts.join(" ")];
  }

  function initialize(root) {
    const modelSelect = root.querySelector("[data-ss-model]");
    const gpuSelect = root.querySelector("[data-ss-gpu]");
    const workloadSelect = root.querySelector("[data-ss-workload]");
    const plot = root.querySelector("[data-ss-plot]");
    const axis = root.querySelector("[data-ss-axis]");
    const caption = root.querySelector("[data-ss-caption]");
    const selectedMetric = () => root.querySelector('input[name="ss-results-metric"]:checked').value;
    modelSelect.replaceChildren(...Object.keys(performance).map(target => new Option(target, target)));

    function render(announce = true) {
      const metric = selectedMetric();
      const config = metrics[metric];
      const size = metric === "size";
      const gpu = Number(gpuSelect.value);
      const target = modelSelect.value;
      const methods = Object.entries(performance[target]);
      const names = workloadNames(gpu);
      const requested = Number(workloadSelect.value);
      const choices = names.map((label, index) => ({ label, index })).filter(({ index }) =>
        !size && methods.some(([, devices]) => devices[gpu][config.index][index] != null));
      workloadSelect.replaceChildren(...choices.map(({ label, index }) => new Option(label, String(index))));
      const chosen = choices.find(choice => choice.index === requested) || choices.find(choice => choice.index === 0) || choices.find(choice => choice.index === 2) || choices[0];
      const workload = chosen?.index ?? 0;
      workloadSelect.value = String(workload);
      root.querySelector("[data-ss-workload-label]").hidden = size;
      root.querySelector("[data-ss-gpu-label]").hidden = size;
      const rows = size ? Object.entries(parameters[target]) :
        methods.map(([method, devices]) => [method, devices[gpu][config.index][workload]]).filter(([, value]) => value != null);
      const maxValue = Math.max(...rows.map(([, value]) => value));
      const limits = size ? [200, 400, 800, 1000, 2000] : metric === "speed" ? [4, 6, 8] : [8, 12, 16];
      drawChart(plot, axis, rows, limits.find(limit => limit >= maxValue), metric);
      const title = metric === "speed" && target === "DiffusionGemma-26B-A4B" ? "Decode speedup over Gemma-4-26B-A4B AR" : config.title;
      root.querySelector("[data-ss-figure-title]").textContent = title;
      root.querySelector("[data-ss-unit]").textContent = size ? "Millions of parameters" : "";
      const [source, note] = measurements(metric, target, gpu, workload);
      caption.replaceChildren(element("strong", "", source + ". "), document.createTextNode(note));
      if (announce) {
        const values = rows.map(([method, value]) => method + ", " + value + config.spoken);
        const study = size ? "" : " on " + gpuNames[gpu] + ", " + names[workload];
        root.querySelector("[data-ss-status]").textContent = title + " for " + target + study + ". " + values.join(". ") + ".";
      }
    }
    root.querySelectorAll("input, select").forEach(control => control.addEventListener("change", () => render()));
    render(false);
  }
  function mount() {
    document.querySelectorAll("[data-ss-results]").forEach(initialize);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount, { once: true });
  else mount();
})();
