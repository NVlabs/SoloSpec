// Fill in a public HTTPS URL to activate every instance of a resource link.
// Add news newest first. Set released to true only when a checkpoint is public.
window.soloSpecProject = {
  resources: {
    paper: {
      label: "Research paper",
      summary: "The method, experiments, and ablations.",
      url: "",
    },
    github: {
      label: "GitHub project",
      summary: "Project README and release updates.",
      url: "",
    },
    trainer: {
      label: "PyTorch trainer",
      summary: "The training implementation on GitHub.",
      url: "",
    },
    modelopt: {
      label: "NVIDIA Model Optimizer",
      summary: "SoloSpec implementation in ModelOpt.",
      url: "",
    },
    cards: {
      label: "Hugging Face model cards",
      summary: "Adapter weights, configurations, and model cards.",
      url: "",
    },
    handoff: {
      label: "Agent handoff",
      summary: "Best practices for working with SoloSpec adapters.",
      url: "",
    },
  },
  models: [
    {
      name: "Qwen3.8-27B",
      description:
        "A low-rank adapter turns the frozen 27B target into its own block drafter.",
      released: false,
      cardUrl: "",
    },
  ],
  news: [
    {
      date: "2026-12",
      displayDate: "December 2026",
      title: "Qwen3.8-27B is the first planned adapter",
      text: "The release plan includes a PyTorch trainer and an agent handoff with best practices. Public inference integration is TBD.",
    },
  ],
};
