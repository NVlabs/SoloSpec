# SoloSpec

SoloSpec lets a language model draft and verify with the same weights. A LoRA adapter proposes several tokens in parallel. With the adapter disabled, the target verifies the proposal and commits an accepted prefix.

![Qwen3.8-27B writes a memoized Fibonacci function. Autoregressive decoding streams one token at a time on the left. SoloSpec emits verified blocks in alternating green and blue on the right.](docs/assets/qwen38-fibonacci.gif)

Both columns replay Qwen3.8-27B answering the same prompt on one NVIDIA GB300, at their recorded speeds. Each color on the right marks one verified block. [Reproduce the Fibonacci demo](docs/PYTORCH.md#reproduce-the-fibonacci-demo).

## PyTorch quick start for Qwen3.8-27B

The trainer and decoder default to `Qwen/Qwen3.8-27B`. The decoder loads the published `nvidia/Qwen3.8-27B-SoloSpec` adapter. Install the [PyTorch example dependencies](docs/PYTORCH.md#install), then run these commands from the repository root.

```bash
export PYTHONPATH="$PWD/pytorch"
python -m solospec.decode --prompt "List the integers from one through twelve in ascending order, separated by commas." --max-new-tokens 48 --check
```

To train your own adapter, put one prompt per line in `prompts.txt`. These commands run two on-policy updates and reload the saved adapter for a held-out comparison.

```bash
printf '%s\n' "Explain why the sky is blue in one sentence." "What is 2 plus 3?" > prompts.txt
python -m solospec.train --prompts prompts.txt --steps 2 --rank 4 --block-size 8 --output runs/qwen38-smoke
python -m solospec.decode --adapter runs/qwen38-smoke --prompt "Tell me the next number after seven." --max-new-tokens 12 --check
```

| What you want to run | Start here |
| --- | --- |
| Train and validate a Qwen3.8-27B adapter | [On-policy PyTorch training](docs/TRAINING.md) |
| Generate and replay Qwen3.8-27B outputs | [Interactive PyTorch inference](docs/PYTORCH.md) |
| Serve Qwen3.8-27B on one GB200 GPU | [SGLang setup, launch, and first request](serving/sglang_qwen38/README.md) |
| Download the two-pass draft adapter | [nvidia/Qwen3.8-27B-SoloSpec](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) |
| Train or run the dense Qwen3-8B reference | [Qwen3-8B PyTorch walkthrough](train/README.md) |
| Follow Model Optimizer integration | [ModelOpt launcher](https://github.com/NVIDIA/Model-Optimizer/tree/main/tools/launcher) · [Training and tree re-scoring PR](https://github.com/NVIDIA/Model-Optimizer/pull/3714) |
| Extend or profile an inference engine | [Best practices](docs/BEST_PRACTICES.md) · [SGLang tuning](docs/SGLANG.md) · [vLLM porting](docs/VLLM.md) |

The published Qwen3.8-27B adapter has 369,098,752 parameters at rank 512. The SGLang guide uses it with the FP8 Qwen3.8-27B target. The paper also evaluates an SVD-compressed rank-128 adapter with a learned LiteTree head. Those measurements refer to that research configuration.

NVIDIA-original source is licensed under MIT. Upstream terms and attributions for the patch files are in [THIRD-PARTY.txt](THIRD-PARTY.txt). The [model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) contains the terms for the adapter weights.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
