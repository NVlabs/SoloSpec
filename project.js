// Release news, newest first.
window.soloSpecProject = {
  news: [
    {
      date: "2026-12-12",
      displayDate: "December 12, 2026",
      title: "Qwen3.8-27B checkpoint released",
      text: "Run the two-pass SoloSpec checkpoint in PyTorch or serve it with SGLang.",
      links: [
        { label: "Fibonacci demo", href: "https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/docs/PYTORCH.md#reproduce-the-fibonacci-demo" },
        { label: "SGLang quick start", href: "https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/serving/sglang_qwen38/README.md#serve-with-litetree" },
        { label: "Hugging Face model card", href: "https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec" },
      ],
    },
    {
      date: "2026-12-11",
      displayDate: "December 11, 2026",
      title: "Qwen3.8-27B PyTorch training and inference",
      text: "Train a draft adapter on-policy, reload it, and compare its verified tokens with greedy decoding.",
      links: [
        { label: "Training walkthrough", href: "https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/docs/TRAINING.md" },
        { label: "Inference and replay", href: "https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/docs/PYTORCH.md" },
      ],
    },
  ],
};
