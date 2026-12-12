# SoloSpec

SoloSpec lets a language model draft and verify with the same weights. A LoRA adapter proposes several tokens in parallel. With the adapter disabled, the target verifies the proposal and commits an accepted prefix.

[![How SoloSpec works. A draft adapter proposes four tokens in parallel, then the base model verifies the block.](docs/assets/how-solospec-works.gif)](https://nvlabs.github.io/SoloSpec/#demo)

## PyTorch quick start for Qwen3.8-27B

The Fibonacci demo compares greedy autoregressive decoding with two-pass SoloSpec on the same BF16 base. The rank-128 adapter proposes candidates, and its LiteTree head scores the branches to verify. Install the [PyTorch dependencies](docs/PYTORCH.md#install), then run from the repository root.

```bash
export PYTHONPATH="$PWD/pytorch"
python -m solospec.litetree_replay --revision 2e1c77c5e46b2553cb15bafde6ea8a33852eb879 --trace fibonacci.html
```

![Qwen3.8-27B generates the same Fibonacci function in both columns. AR emits one token at a time on the left. Each colored block on the right is one SoloSpec verification step.](docs/assets/qwen38-fibonacci.gif)

This PyTorch demo is for visualization. Optimized inference engines run faster. [Reproduce the demo](docs/PYTORCH.md#reproduce-the-fibonacci-demo).

To train your own adapter, put one prompt per line in `prompts.txt`. These commands run two on-policy updates and reload the saved adapter for a held-out comparison.

```bash
printf '%s\n' "Explain why the sky is blue in one sentence." "What is 2 plus 3?" > prompts.txt
python -m solospec.train --prompts prompts.txt --steps 2 --rank 4 --block-size 8 --output runs/qwen38-smoke
python -m solospec.decode --adapter runs/qwen38-smoke --prompt "Tell me the next number after seven." --max-new-tokens 12 --check
```

| What you want to run | Start here |
| --- | --- |
| Train and validate a Qwen3.8-27B adapter | [On-policy PyTorch training](docs/TRAINING.md) |
| Capture verifier targets and update a LiteTree head | [Head training example](docs/LITETREE_TRAINING.md) |
| Generate and replay Qwen3.8-27B outputs | [Interactive PyTorch inference](docs/PYTORCH.md) |
| Serve Qwen3.8-27B on one GB200 GPU | [SGLang setup, launch, and first request](serving/sglang_qwen38/README.md) |
| Download the two-pass draft adapter and matched LiteTree head | [nvidia/Qwen3.8-27B-SoloSpec](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/2e1c77c5e46b2553cb15bafde6ea8a33852eb879) |
| Follow Model Optimizer integration | [SoloSpec trainer in PR #3714](https://github.com/NVIDIA/Model-Optimizer/pull/3714/files#diff-9f4ff100367b4d39b5650b232928aeba09bdac014ec545fb5a51cf7e41250c39) · [Qwen3.8-27B recipe](https://github.com/NVIDIA/Model-Optimizer/blob/48ede4bf382168c04c813d2c851e05ba5de7dd4c/modelopt_recipes/models/Qwen/Qwen3.8-27B/speculative_decoding/solospec.yaml) |
| Extend or profile an inference engine | [Best practices](docs/BEST_PRACTICES.md) · [SGLang tuning](docs/SGLANG.md) · [vLLM porting](docs/VLLM.md) |

NVIDIA-original source is licensed under MIT. Upstream terms and attributions for the patch files are in [THIRD-PARTY.txt](THIRD-PARTY.txt). The [model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) contains the terms for the adapter weights.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
