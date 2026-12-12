# Train a LiteTree head

A frozen verifier provides the training signal for LiteTree. At each visited tree node, the head scores the drafter's 20 candidate children plus one outcome for every other token. The trainer projects the verifier's top-k 20, top-p 0.95 distribution onto these 21 outcomes. It weights each node's cross-entropy by the verifier probability of reaching that node. The base model, its embedding table and the SoloSpec adapter stay frozen.

## Capture one draft tree

Use the PyTorch environment described in [the installation guide](PYTORCH.md#install). From the repository root, download the BF16 base and matched two-pass checkpoint. The commands reuse an existing Hugging Face cache and verify the adapter and head. Choose new directories for the capture and updated head.

```bash
export PYTHONPATH="$PWD/pytorch"
BASE=$(python -c 'from huggingface_hub import snapshot_download; from solospec import BASE_ID, BASE_REVISION; print(snapshot_download(BASE_ID, revision=BASE_REVISION))')
PAIR=$(python -c 'from solospec import ADAPTER_ID, LITETREE_REVISION; from solospec.litetree_head import resolve_pair; print(resolve_pair(ADAPTER_ID, revision=LITETREE_REVISION))')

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

The command starts from the supplied head weights, creates a fresh AdamW optimizer and takes one warmup step. It selects up to three blocks marked `TRAIN` in the manifest. Use `--batch` to change that limit. It saves a separate `head.safetensors` and `config.json`, reloads them, and checks that every score matches the updated in-memory model. The accompanying `result.json` records the loss on the selected batch, the gradient norm, the number of changed tensors and both weight hashes.

On one GB300, a 32-node capture from the released pair updated all 17 head tensors. The saved head reproduced the updated scores exactly after reload.

## How the reference head was trained

The Qwen3.8-27B two-pass head used short- and long-context captures with 105,089 training blocks. Each block supplied up to 31 draft rows. The trainer used batches of 128, AdamW, gradient clipping at 1.0, and a 500-step warmup followed by cosine decay.

The trainer averaged end-of-epoch weights from epoch two onward. For early stopping, it replayed the proposed trees against logged continuations on a separate split of 8,086 blocks. Replay acceptance length counts the root and the consecutive continuation tokens reachable along one branch. The best head came from epoch five. Two additional held-out splits contained 8,920 and 8,974 blocks. The one-step example above exercises the same training target and weighted loss. Its loss change describes the selected batch.
