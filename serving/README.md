# Serving integrations

Choose the engine and the exact model in the table. Each walkthrough identifies its base precision, adapter revision, installation steps and first request. Engine support depends on the model architecture and on how its draft checkpoint was exported.

## SGLang

| Model | Configuration | Run it |
| --- | --- | --- |
| Qwen3.8-27B | NVFP4 target, two-pass LoRA and learned LiteTree head | [Install, launch and verify a request](sglang_qwen38/README.md#serve-with-litetree) · [Model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) |
| Qwen3.8-27B, earlier release | FP8 target, rank-512 LoRA and tree verification | [Original serving setup](sglang_qwen38/README.md#serve-with-the-rank-512-adapter) |

## vLLM

The upstream Nemotron-H work is split across the base SoloSpec worker, draft kernels, and learned-tree verification. The PRs contain different feature sets. Check the model-specific installation instructions before choosing a revision. [Base worker](https://github.com/vllm-project/vllm/pull/71887) · [Draft kernels](https://github.com/vllm-project/vllm/pull/71888) · [Tree head](https://github.com/vllm-project/vllm/pull/71391)

For a new model, capture a reference block before tuning its kernels. [Best practices](../docs/BEST_PRACTICES.md) · [SGLang tuning](../docs/SGLANG.md) · [vLLM tuning](../docs/VLLM.md)
