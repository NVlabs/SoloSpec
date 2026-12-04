// Add the HTTPS release URL when each resource is ready. News is newest first.
window.soloSpecProject = {
  resources: {
    paper: {
      label: "Paper",
      detail: "Read the paper",
      pending: "Forthcoming",
      url: "",
    },
    github: {
      label: "GitHub",
      detail: "Project & PyTorch trainer",
      url: "https://github.com/NVlabs/SoloSpec",
    },
    modelopt: {
      label: "NVIDIA Model Optimizer",
      detail: "SoloSpec integration",
      pending: "Integration forthcoming",
      url: "",
    },
    cards: {
      label: "Hugging Face",
      detail: "Model cards",
      pending: "Model cards forthcoming",
      url: "",
    },
    handoff: {
      label: "Agent handoff",
      detail: "Best practices",
      pending: "Guide forthcoming",
      url: "",
    },
  },
  news: [
    {
      date: "2026-12",
      displayDate: "December 2026",
      title: "Qwen3.8-27B is the first planned adapter",
      text: "The PyTorch trainer is in the project repository. The Hugging Face model card and adapter weights are forthcoming.",
    },
  ],
};
