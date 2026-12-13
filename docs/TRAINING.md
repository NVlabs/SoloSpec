# Train a Qwen3.8-27B draft adapter online

Train a two-pass SoloSpec draft adapter on your own prompts with one GPU and the frozen BF16 Qwen3.8-27B model.

## Train a fresh LoRA

Start from the repository root in the [PyTorch inference environment](PYTORCH.md#install). Training uses the same dependencies.

```bash
export PYTHONPATH="$PWD/pytorch"
printf '%s\n' 'Explain why the sky is blue in one sentence.' 'What is 2 plus 3?' > prompts.txt

python -m solospec.train \
  --prompts prompts.txt --steps 2 --rank 4 --block-size 8 \
  --output runs/qwen38-smoke
```

Use a new directory for each adapter. Each step reports loss, accepted draft tokens, and the gradient norm. Training keeps the FP32 LoRA weights on the attention and Gated DeltaNet output projections trainable. The base weights stay frozen. The maximum prompt and generated lengths bound this example's memory use.

## Continue an existing LoRA

Use `--init-adapter` to continue from the released LoRA. The trainer loads its weights, rank and scaling, starts a fresh optimizer and saves the updated adapter to a new directory.

```bash
python -m solospec.train --prompts prompts.txt --steps 1 \
  --init-adapter nvidia/Qwen3.8-27B-SoloSpec --init-adapter-revision 2e1c77c5e46b2553cb15bafde6ea8a33852eb879 --output runs/qwen38-continued
python -m solospec.decode --adapter runs/qwen38-continued \
  --prompt "Tell me the next number after seven." --max-new-tokens 12 --check
```

Pass a local adapter directory or use `--init-adapter-revision` to select a Hub commit. Use the chain decoder above to validate the continued LoRA.

## Train a matching head

The head learns the candidate rankings of a specific LoRA. To train a head for a changed adapter, use draft-tree captures from that adapter. `python -m solospec.litetree_train step` consumes those captures, updates a copy of the head and reloads its saved weights for validation. The [head training guide](LITETREE_TRAINING.md) gives the capture format and commands.

The bundled capture command, default PyTorch inference and SGLang launcher verify the released adapter and head by hash. A custom pair needs a capture and serving integration that loads its own validated weights. Chain inference with `solospec.decode --adapter` works directly with a continued LoRA.

## What one step does

1. Prefill the verified prefix with the adapter disabled. Use its next token to anchor a new block.
2. Enable LoRA and draft the remaining positions together. Full-attention layers see the whole block. Gated DeltaNet layers start from the verified prefix state.
3. Disable LoRA and verify the proposal causally. Keep its longest greedy-matching prefix. The verifier's correction or bonus token anchors the next block.
4. Update LoRA with expected-length and cross-entropy losses on the accepted positions and the first disagreement. Carry the relevant verifier predictions into the next draft.

This walkthrough rebuilds the verified prefix state at each step. Supply more prompts and increase `--steps` to train longer. A two-step adapter exercises the training path and can have low acceptance.

## Reload and validate

The saved adapter records the training base and its resolved Hub revision. Training with a local base records its absolute directory.

Use a held-out prompt. The command reloads the saved PEFT adapter and exits unsuccessfully if the two greedy token-ID sequences differ.

```bash
python -m solospec.decode \
  --adapter runs/qwen38-smoke --prompt "Tell me the next number after seven." \
  --max-new-tokens 12 --check --trace validation.html
```
