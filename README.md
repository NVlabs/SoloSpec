# SoloSpec

SoloSpec lets a language model draft and verify with the same weights. A LoRA adapter proposes several tokens in parallel. With the adapter disabled, the target verifies the proposal and commits an accepted prefix.

| What you want to run | Start here |
| --- | --- |
| Train a Qwen3-8B adapter on your own prompts | [On-policy PyTorch training](train/README.md#train-an-adapter-on-two-prompts) |
| Generate and compare Qwen3-8B outputs in PyTorch | [Reference inference and validation](train/README.md#decode-and-validate) |
| Serve Qwen3.8-27B on one GB200 GPU | [SGLang setup, launch, and first request](serving/sglang_qwen38/README.md) |
| Download the two-pass draft adapter | [nvidia/Qwen3.8-27B-SoloSpec](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) |
| Follow Model Optimizer integration | [ModelOpt launcher](https://github.com/NVIDIA/Model-Optimizer/tree/main/tools/launcher) · [Training and tree re-scoring PR](https://github.com/NVIDIA/Model-Optimizer/pull/3714) |
| Extend or profile an inference engine | [Best practices](docs/BEST_PRACTICES.md) · [SGLang tuning](docs/SGLANG.md) · [vLLM porting](docs/VLLM.md) |

The published Qwen3.8-27B adapter has 369,098,752 parameters at rank 512. The SGLang guide uses it with the FP8 Qwen3.8-27B target. The paper also evaluates an SVD-compressed rank-128 adapter with a learned LiteTree head. Those measurements refer to that research configuration.

NVIDIA-original source is licensed under MIT. Upstream terms and attributions for the patch files are in [THIRD-PARTY.txt](THIRD-PARTY.txt). The [model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) contains the terms for the adapter weights.
