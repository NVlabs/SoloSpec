// Release news, newest first.
window.soloSpecProject = {
  news: [
    {
      date: "2026-12-12",
      displayDate: "December 12, 2026",
      title: "Qwen3.8-27B two-pass LiteTree checkpoint",
      text: "The rank-128 LoRA and its learned head run together in the BF16 PyTorch demo and the NVFP4 SGLang server.",
      links: [
        { label: "Checkpoint files", href: "https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/2e1c77c5e46b2553cb15bafde6ea8a33852eb879" },
        { label: "Fibonacci demo", href: "https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/docs/PYTORCH.md#reproduce-the-fibonacci-demo" },
        { label: "SGLang quick start", href: "https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/serving/sglang_qwen38/README.md#serve-with-litetree" },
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
    {
      date: "2026-12-11",
      displayDate: "December 11, 2026",
      title: "First Qwen3.8-27B checkpoint (rank 512)",
      text: "The first checkpoint used a rank-512 LoRA adapter. The source package includes the pinned SGLang and FlashInfer patches, a launcher, and a tested request.",
      links: [
        { label: "Original model card and weights", href: "https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/3bf490d9ffa3299740a0d436d933e90bf1565fd3" },
        { label: "FP8 tutorial", href: "serving/sglang_qwen38/#original-rank-512-setup" },
        { label: "Rank-512 serving source (ZIP)", href: "downloads/SoloSpec-SGLang.zip" },
      ],
    },
  ],
};
