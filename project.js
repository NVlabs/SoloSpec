// Release news, newest first.
window.soloSpecProject = {
  news: [
    {
      date: "2026-12-11",
      displayDate: "December 11, 2026",
      title: "Qwen3-8B PyTorch training and inference",
      text: "Train a draft adapter on prompts, then load it and compare speculative decoding with the base model in PyTorch.",
      links: [
        { label: "PyTorch walkthrough", href: "https://nvlabs.github.io/SoloSpec/training/qwen3-8b/" },
        { label: "Download all source (ZIP)", href: "https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.zip" },
      ],
    },
    {
      date: "2026-12-11",
      displayDate: "December 11, 2026",
      title: "Qwen3.8-27B two-pass adapter",
      text: "The rank-512 LoRA adapter is available on Hugging Face. The source package includes the pinned SGLang and FlashInfer patches, a launcher, and a tested request.",
      links: [
        { label: "Model card and weights", href: "https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec" },
        { label: "SGLang tutorial", href: "https://nvlabs.github.io/SoloSpec/serving/sglang_qwen38/" },
        { label: "Download SGLang source (ZIP)", href: "https://nvlabs.github.io/SoloSpec/downloads/SoloSpec-SGLang.zip" },
      ],
    },
  ],
};
