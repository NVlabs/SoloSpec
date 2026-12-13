// Release news, newest first.
window.soloSpecProject = {
  news: [
    {
      date: "2026-12-13",
      displayDate: "December 13, 2026",
      title: "Qwen3.8-27B one-pass checkpoint released",
      text: "The one-pass schedule verifies one block while drafting the next. Download the one-pass adapter and its matching LiteTree head together.",
      links: [
        { label: "One-pass SGLang guide", href: "serving/sglang_qwen38_onepass/#start-the-server" },
        { label: "One-pass checkpoint files", href: "https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/main/one-pass" },
        { label: "Hugging Face model card", href: "https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec" },
      ],
    },
    {
      date: "2026-12-12",
      displayDate: "December 12, 2026",
      title: "Nemotron 3.5 Lightning and DiffusionGemma checkpoints released",
      text: "Run DiffusionGemma with SGLang or Nemotron Lightning with vLLM. Both include PyTorch training and inference examples.",
      links: [
        { label: "Nemotron Lightning model card", href: "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec" },
        { label: "DiffusionGemma model card", href: "https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec" },
        { label: "Serving guides", href: "https://github.com/NVlabs/SoloSpec/blob/main/serving/README.md" },
        { label: "PyTorch training", href: "https://github.com/NVlabs/SoloSpec/blob/main/train/README.md" },
      ],
    },
    {
      date: "2026-12-12",
      displayDate: "December 12, 2026",
      title: "Qwen3.8-27B two-pass checkpoint released",
      text: "Run the two-pass SoloSpec checkpoint in PyTorch or serve it with SGLang.",
      links: [
        { label: "Fibonacci demo", href: "https://github.com/NVlabs/SoloSpec/blob/main/docs/PYTORCH.md#reproduce-the-fibonacci-demo" },
        { label: "SGLang quick start", href: "serving/sglang_qwen38/#serve-qwen38-27b" },
        { label: "Hugging Face model card", href: "https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec" },
      ],
    },
    {
      date: "2026-12-11",
      displayDate: "December 11, 2026",
      title: "Qwen3.8-27B PyTorch training and inference",
      text: "Train a draft adapter on-policy, reload it, and compare its verified tokens with greedy decoding.",
      links: [
        { label: "Training walkthrough", href: "https://github.com/NVlabs/SoloSpec/blob/main/docs/TRAINING.md" },
        { label: "Inference and replay", href: "https://github.com/NVlabs/SoloSpec/blob/main/docs/PYTORCH.md" },
      ],
    },
  ],
};
