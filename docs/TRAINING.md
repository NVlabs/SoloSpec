# Training

For online, on-policy training in PyTorch, follow the [Qwen3-8B walkthrough](../train/README.md).

For larger models or longer runs, generate continuations with the frozen base model, then train the adapter offline on that corpus. [NVIDIA Model Optimizer recipes](https://github.com/NVIDIA/Model-Optimizer/blob/0da4b4473e8a4ddd68bac783af53cd62e7929053/examples/speculative_decoding/doc/solospec.md#recipes)
