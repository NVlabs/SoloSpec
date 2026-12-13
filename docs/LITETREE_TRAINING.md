# Fit the tree scorer

Fit a LiteTree scorer for the Qwen3.8-27B two-pass adapter using the frozen verifier’s scores for its candidate tokens.

## Capture one draft tree

Use the PyTorch environment described in [the installation guide](PYTORCH.md#install). From the repository root, download the BF16 base and Qwen3.8-27B SoloSpec checkpoint. The commands reuse an existing Hugging Face cache and verify the adapter and head. Choose new directories for the capture and updated head.

```bash
export PYTHONPATH="$PWD/pytorch"
BASE=$(python -c 'from huggingface_hub import snapshot_download; from solospec import BASE_ID, BASE_REVISION; print(snapshot_download(BASE_ID, revision=BASE_REVISION))')
PAIR=$(python -c 'from solospec import ADAPTER_ID; from solospec.litetree_head import resolve_pair; print(resolve_pair(ADAPTER_ID))')

python -m solospec.litetree_train capture \
  --model-dir "$BASE" --pair-dir "$PAIR" \
  --prompt "Write a Python function that returns the n-th Fibonacci number using memoization, with a short docstring." \
  --out head-capture
```

This records the first 32-node draft tree for the prompt. For each node, the frozen base evaluates its causal prefix and records its top 64 token IDs and log-probabilities. The capture also contains the draft candidates, their log-probabilities, the draft hidden states and the verified tree. The command writes `raw_000.npz` and a request manifest. An existing capture in this format can also be used for the update.

## Update and reload the head

```bash
python -m solospec.litetree_train step \
  --model-dir "$BASE" --head-dir "$PAIR/litetree" \
  --shard head-capture/raw_000.npz --requests head-capture/requests.jsonl \
  --out trained-head
```

The command updates the supplied head with a fresh AdamW optimizer. Its loss weights each node by the verifier probability of reaching it. The base model, its embedding table and the draft adapter stay frozen. It selects up to three blocks marked `TRAIN` in the manifest. Use `--batch` to change that limit. It saves a separate `head.safetensors` and `config.json`, reloads them, and checks that every score matches the updated in-memory model. The accompanying `result.json` records the loss on the selected batch, the gradient norm, the number of changed tensors and both weight hashes.
