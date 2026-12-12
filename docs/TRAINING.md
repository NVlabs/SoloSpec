# Train a Qwen3.8-27B draft adapter online

This single-GPU walkthrough takes plain-text prompts and generates its own continuations during training. It alternates draft and verification on the same BF16 base. The adapter learns from the frozen verifier on the tokens encountered during those rollouts. The default rank of 16 is for experimentation. The published two-pass checkpoint was trained at rank 512.

## Try two optimizer steps

Start from the repository root in the [PyTorch inference environment](PYTORCH.md#install). Training uses the same dependencies.

```bash
export PYTHONPATH="$PWD/pytorch"
printf '%s\n' 'Explain why the sky is blue in one sentence.' 'What is 2 plus 3?' > prompts.txt

python -m solospec.train \
  --prompts prompts.txt --steps 2 --rank 4 --block-size 8 \
  --output runs/qwen38-smoke
```

Use a new directory for each adapter. Each step reports loss, accepted draft tokens, and the gradient norm. Training keeps the FP32 LoRA weights on the attention and Gated DeltaNet output projections trainable. The base weights stay frozen. The maximum prompt and generated lengths bound this example's memory use.

## What one step does

1. Prefill the verified prefix with the adapter disabled. Use its next token to anchor a new block.
2. Enable LoRA and draft the remaining positions together. Full-attention layers see the whole block. Gated DeltaNet layers start from the verified prefix state.
3. Disable LoRA and verify the proposal causally. Keep its longest greedy-matching prefix. The verifier's correction or bonus token anchors the next block.
4. Update LoRA with expected-length and cross-entropy losses on the accepted positions and the first disagreement. Carry the relevant verifier predictions into the next draft.

The reference rebuilds prefix state each step to make recurrent-state rollback explicit. It trades speed for a short implementation. Supply more prompts and increase `--steps` to train longer. A two-step adapter exercises the training path and can have low acceptance.

## Reload and validate

Use a held-out prompt. The command reloads the saved PEFT adapter and exits unsuccessfully if the two greedy token-ID sequences differ.

```bash
python -m solospec.decode \
  --adapter runs/qwen38-smoke --prompt "Tell me the next number after seven." \
  --max-new-tokens 12 --check --trace validation.html
```

On one GB300 with the settings above, the two updates produced finite losses and nonzero LoRA gradients. Reloading the saved adapter on the held-out prompt yielded the same nine greedy token IDs as the base model.
