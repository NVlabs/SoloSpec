# SoloSpec

SoloSpec lets a language model draft and verify with the same weights. A LoRA adapter proposes several tokens in parallel, and the frozen target verifies which tokens to keep. Two-pass SoloSpec runs drafting and verification in sequence. One-pass SoloSpec verifies the current proposal while drafting the next in the same forward pass.

[![How SoloSpec works. A draft adapter proposes four tokens in parallel, then the base model verifies the block.](docs/assets/how-solospec-works.gif)](https://nvlabs.github.io/SoloSpec/#demo)

## Start here

| What you want to run | Start here |
| --- | --- |
| Download a checkpoint | [Hugging Face collection](https://huggingface.co/collections/nvidia/solospec-releases) · [Model zoo](https://nvlabs.github.io/SoloSpec/#zoo) |
| Choose a Qwen3.8-27B checkpoint | [Two-pass (default)](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec#checkpoint) · [One-pass adapter and head](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/f47cc6638fd677064678d5e48528802c78ce1617/one-pass) |
| Serve a model | [Serving integrations by engine and model](serving/README.md) |
| Serve Qwen3.8-27B on SGLang | [Two-pass (default)](serving/sglang_qwen38/README.md) · [One-pass](serving/sglang_qwen38_onepass/README.md) |
| Train or continue a draft adapter | [Training guides by model](train/README.md) |
| Run inference in PyTorch | [PyTorch examples by model](serving/README.md#pytorch) |
| Replay the Fibonacci demo | [Qwen3.8-27B quick start](#pytorch-quick-start-for-qwen38-27b) |
| Extend an engine with a coding agent | [Best practices](docs/BEST_PRACTICES.md) · [SGLang tuning](docs/SGLANG.md) · [vLLM tuning](docs/VLLM.md) |
| Follow NVIDIA Model Optimizer integration | [SoloSpec pull requests](https://github.com/NVIDIA/Model-Optimizer/pulls?q=is%3Apr+author%3Ah-guo18+head%3Ahaoguo%2Fsolospec) |

## PyTorch quick start for Qwen3.8-27B

The Fibonacci demo compares greedy autoregressive decoding with two-pass SoloSpec on the same BF16 base. The adapter proposes candidate tokens, and the LiteTree head selects branches for the base model to verify. Install the [PyTorch dependencies](docs/PYTORCH.md#install), then run from the repository root.

```bash
export PYTHONPATH="$PWD/pytorch"
python -m solospec.litetree_replay --trace fibonacci.html
```

![Qwen3.8-27B generates the same Fibonacci function in both columns. AR emits one token at a time on the left. Each colored block on the right is one SoloSpec verification step.](docs/assets/qwen38-fibonacci.gif)

This PyTorch demo is for visualization. Optimized inference engines run faster. [Reproduce the demo](docs/PYTORCH.md#reproduce-the-fibonacci-demo).

To continue training the released two-pass adapter, put one prompt per line in `prompts.txt`. These commands run an on-policy update, then reload the saved LoRA and check it against greedy decoding on a held-out prompt. The [training guide](docs/TRAINING.md) also covers fresh adapters and the separate step for training the tree scorer.

```bash
printf '%s\n' "Explain why the sky is blue in one sentence." "What is 2 plus 3?" > prompts.txt
python -m solospec.train --prompts prompts.txt --steps 1 \
  --init-adapter nvidia/Qwen3.8-27B-SoloSpec --output runs/qwen38-continued
python -m solospec.decode --adapter runs/qwen38-continued \
  --prompt "Tell me the next number after seven." --max-new-tokens 12 --check
```

NVIDIA-original source is licensed under MIT. Upstream terms and attributions for the patch files are in [THIRD-PARTY.txt](THIRD-PARTY.txt). Each adapter’s Hugging Face model card lists its weight terms.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
