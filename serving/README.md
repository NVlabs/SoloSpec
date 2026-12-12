# Serving integrations

Choose the engine and the exact model in the table. Each walkthrough identifies its base precision, adapter revision, installation steps and first request. Engine support depends on the model architecture and on how its draft checkpoint was exported.

## PyTorch

| Model | Configuration | Run it |
| --- | --- | --- |
| DiffusionGemma 26B-A4B | BF16 diffusion-trained decoder, causal verification, rank-512 draft adapter | [Install and check greedy and sampled generation](diffusiongemma/README.md#pytorch) · [Model card](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec) |
| Nemotron 3.5 Lightning 30B-A3B | BF16-expanded target, rank-512 draft adapter and matched learned tree | [Run the public pair and check greedy token IDs](nemotron_lightning/README.md#run-the-released-pair) |
| Qwen3.8-27B | BF16 target, rank-128 adapter and learned tree | [Fibonacci replay](../docs/PYTORCH.md#reproduce-the-fibonacci-demo) |

## SGLang

| Model | Configuration | Run it |
| --- | --- | --- |
| DiffusionGemma 26B-A4B | NVFP4 target, rank-512 adapter, linear or 32-node tree verification | [Launch and compare with AR on GB200](diffusiongemma/README.md#sglang-on-gb200) · [Model card](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec) |
| Qwen3.8-27B | NVFP4 target, two-pass LoRA and learned LiteTree head | [Install, launch and verify a request](sglang_qwen38/README.md#serve-with-litetree) · [Model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/2e1c77c5e46b2553cb15bafde6ea8a33852eb879) |
| Qwen3.8-27B, earlier release | FP8 target, rank-512 LoRA and tree verification | [Original serving setup](sglang_qwen38/README.md#serve-with-the-rank-512-adapter) |

## vLLM

| Model | Configuration | Run it |
| --- | --- | --- |
| Nemotron 3.5 Lightning 30B-A3B | NVFP4 target, rank-512 adapter, block-shared expert routing and its matched learned head | [Install, launch and check a request](vllm/nemotron-lightning/README.md) · [Model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec) |

For a new model, capture a reference block before tuning its kernels. [Best practices](../docs/BEST_PRACTICES.md) · [SGLang tuning](../docs/SGLANG.md) · [vLLM tuning](../docs/VLLM.md)
