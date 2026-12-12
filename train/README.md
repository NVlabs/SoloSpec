# Training

SoloSpec trains a draft adapter against a frozen verifier. In the on-policy examples below, the current model generates the continuations while it trains. Use the trainer for the target architecture and the matching tokenizer and projections.

| Model | Training entry point | Saved output and validation |
| --- | --- | --- |
| Qwen3.8-27B | [Train a fresh LoRA or continue the released LoRA](../docs/TRAINING.md) | A PEFT adapter. Reload it and compare held-out greedy tokens with the base. Continuation starts a fresh optimizer. |
| Qwen3.8-27B tree head | [Capture verifier targets and fit the head](../docs/LITETREE_TRAINING.md) | A separate head and config. Reload the head and compare its scores on the captured batch. |
| DiffusionGemma 26B-A4B | [Train an attention LoRA on fresh rollouts](../serving/diffusiongemma/README.md#train-a-new-adapter-in-pytorch) | Save a PEFT adapter and check held-out greedy generation on the causal BF16 decoder. |
| Nemotron 3.5 Lightning | [Proposed Model Optimizer trainer, open PR #3838](https://github.com/NVIDIA/Model-Optimizer/pull/3838) | The upstream BF16 training recipe specifies the base and adapter settings. [Recipe at the PR revision](https://github.com/NVIDIA/Model-Optimizer/blob/ee9a276b3caa264ec515781982a2903d4bbe76a5/modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/speculative_decoding/solospec.yaml) |
| Qwen3-8B | [Dense PyTorch example](#qwen3-8b) | A PEFT adapter. The example below compares it with greedy AR. |

The Qwen3.8-27B guide documents the distributed rollouts and checkpoint averaging used for the paper. For Model Optimizer’s training launcher and family-specific recipes, see its [SoloSpec integration](https://github.com/NVIDIA/Model-Optimizer/pulls?q=is%3Apr+author%3Ah-guo18+head%3Ahaoguo%2Fsolospec).

## Qwen3-8B

Train a LoRA adapter on your own prompts, then reload it for two-pass decoding in PyTorch. The adapter learns to propose a block with the frozen Qwen3-8B model. The same model verifies those proposals with LoRA disabled. This walkthrough uses PyTorch, Transformers and PEFT, and runs independently of NVIDIA Model Optimizer and SGLang.

Use the dense Qwen3-8B base for both commands. Its adapter targets the query, key, value and output projections in each attention layer. The separately published Qwen3.8-27B adapter uses a different architecture and requires its matching base. [Qwen3-8B base model](https://huggingface.co/Qwen/Qwen3-8B) · [Qwen3.8-27B serving guide](../serving/sglang_qwen38/README.md)

## Install

Run the commands below from the repository root on a Linux machine with a BF16-capable NVIDIA GPU. Install a CUDA-compatible PyTorch build first. The reference environment used PyTorch 2.9.0 and CUDA 13.0. The first run downloads the roughly 16 GB base weights. To use a local snapshot, pass `model=/path/to/Qwen3-8B` to training and `--model /path/to/Qwen3-8B` to inference.

```bash
python -m pip install 'transformers==5.8.1' 'peft==0.14.0' 'datasets==5.0.1' pyyaml
```

## Train an adapter on two prompts

Create a small JSONL file with one conversation per line. The trainer uses the chat template to format each prompt and generates the continuation on the fly. You can supply your own prompts in the same format.

```bash
cat > prompts.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"Name two colors of the rainbow."}]}
{"messages":[{"role":"user","content":"Explain why snow melts in sunlight."}]}
JSONL

PYTHONPATH=train python -m solospec_train.train train/configs/qwen3_8b_smoke.yaml
```

This example runs two optimizer steps at rank 4. It writes a PEFT adapter to `runs/qwen3_8b_smoke/step_2/` and a loss, gradient norm and acceptance length log to `runs/qwen3_8b_smoke/metrics.jsonl`. It exercises training and reload in a short run. Measured acceptance after two updates depends on the prompt.

At each step, SoloSpec drafts a 32-token block with LoRA enabled and bidirectional attention inside the block. The frozen base verifies the proposal with causal attention. The trainer updates the adapter on the accepted prefix and first disagreement using expected-length and cross-entropy losses. The verifier’s correction and its predictions for later positions seed the next block. [Trainer](solospec_train/train.py) · [Loss functions](solospec_train/loss.py)

## Decode and validate

Use a held-out prompt to test the saved adapter. The following command runs the two-pass decoder and greedy autoregressive decoding on the same frozen weights.

```bash
PYTHONPATH=code python -m solospec_eval_full.evaluator \
  --adapter runs/qwen3_8b_smoke/step_2 \
  --prompt "What is 2 plus 3? Answer with just the number." \
  --max-new-tokens 16 --compare-ar
```

Read `solospec.generated_text` for the answer, `solospec.accepts` for tokens committed in each verifier call, and `matching_content_token_ids` for the comparison. The report includes both token-ID lists. It excludes a terminal EOS from the comparison because the autoregressive report includes that marker and the two-pass report ends immediately before it. The switch reports a mismatch when the generated content differs. Omit `--compare-ar` to run just the SoloSpec decoder, or change `--prompt` to try another question.

The reference uses greedy BF16 inference. The two-pass verifier suppresses the draft mask token, while the plain autoregressive baseline uses its ordinary vocabulary. Block scoring and single-token scoring can also resolve near-tied BF16 logits differently. Use the comparison on prompts that matter to your application. [Decoding loops](../code/solospec_eval_full/arms.py)

## Train a larger adapter

The rank-512 quick-start recipe samples four prompt subsets from Nemotron Post-Training Dataset v2 and runs 300 updates on one GPU. The first run downloads several GB of data. Obtain access to the dataset and authenticate with Hugging Face before using that recipe. The two-prompt example above uses only your local JSONL file. [Dataset](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2)

```bash
PYTHONPATH=train python -m solospec_train.train train/configs/qwen3_8b_quickstart.yaml
```

To decode its output, pass `--adapter runs/qwen3_8b_quickstart/step_300` to the same inference command. The full 30,000-step recipe also samples local Cascade-2 prompt pools. Set the paths under `data` in the full configuration before running it. Both longer recipes keep 16 live prompts per GPU by default. Choose a slot count and context length that fit your GPU, and set `blocks_per_step` to a positive multiple of the slot count times the number of GPUs. The one-GPU smoke configuration uses one slot. [Quick-start configuration](configs/qwen3_8b_quickstart.yaml) · [Full training configuration](configs/qwen3_8b.yaml)

```bash
PYTHONPATH=train torchrun --nproc_per_node 2 -m solospec_train.train train/configs/qwen3_8b.yaml
```

## License

The NVIDIA training and inference source is distributed under MIT. The base model and any separately downloaded training data carry their own terms. [Source license](../LICENSE) · [Third-party notices](../THIRD-PARTY.txt)
