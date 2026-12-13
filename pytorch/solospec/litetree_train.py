# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Capture verifier supervision and update a copy of the LiteTree head."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .litetree_targets import node_targets
from .litetree_training_model import TreeHead, node_loss


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def add_step_options(p):
    p.add_argument(
        "--head-dir", type=Path, required=True, help="Directory with head.safetensors and config.json"
    )
    p.add_argument("--model-dir", type=Path, required=True, help="Base model with its frozen embedding")
    p.add_argument("--shard", type=Path, required=True)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="A new directory for the trained copy")
    p.add_argument("--batch", type=int, default=3)


def step(args):
    if args.batch < 1:
        raise ValueError("--batch must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261106)
    config = json.loads((args.head_dir / "config.json").read_text())
    original = args.head_dir / "head.safetensors"
    source_hash = digest(original)
    head = TreeHead(**config).to(device)
    head.load_state_dict(load_file(str(original)), strict=True)
    with args.requests.open() as stream:
        train_ids = {
            str(row["rid"]) for row in map(json.loads, filter(str.strip, stream)) if row["split"] == "TRAIN"
        }
    with np.load(args.shard, allow_pickle=False) as shard:
        names = shard["rids"].astype(str)[shard["rid"]]
        keep = np.isin(names, list(train_ids)) & (shard["d_n"] > 0)
        if "has_h" in shard:
            keep &= shard["has_h"]
        chosen = np.flatnonzero(keep)[: args.batch]
        if not len(chosen):
            raise ValueError("No TRAIN blocks with draft hidden states")
        data = {k: shard[k][chosen] for k in ("d_n", "t_tok", "t_par", "v_ids", "v_lp")}
        data["ids"] = shard["d_ids"][chosen, :, : config["K"]].astype(np.int64)
        data["lp"] = shard["d_lp"][chosen, :, : config["K"]].astype(np.float32)
        data["root"] = shard["committed"][chosen, 0].astype(np.int64)
        hidden = torch.from_numpy(shard["d_h_bf16"][chosen].view(np.int16)).view(torch.bfloat16).to(device)
        padding = np.arange(data["ids"].shape[1])[None, :] >= data["d_n"][:, None]
        data["ids"][padding] = 0
        data["lp"][padding] = -30.0
        data["lp"] = np.where(np.isfinite(data["lp"]), data["lp"], -30.0)
    targets = node_targets(data, target="processed", top_k=20, top_p=0.95)
    embedding, key = load_embedding(args.model_dir, device)
    embedding = embedding.detach()
    inputs = [torch.as_tensor(data[k], device=device) for k in ("ids", "lp", "root")]
    labels = [torch.as_tensor(targets[k], device=device) for k in ("nd_row", "nd_slot", "nd_q", "nd_w")]

    def forward(module):
        return module(*inputs, embedding, hidden)

    def loss(module):
        return node_loss(*forward(module), *labels)

    head.eval()
    with torch.no_grad():
        eval_before = float(loss(head)[0])
    head.train()
    # Start a fresh AdamW state using the original trainer's first warmup multiplier (1/500).
    wide, decay, nodecay = head.param_groups()
    optimizer = torch.optim.AdamW(
        [
            {"params": wide, "lr": 6e-5 / 500, "weight_decay": 0.03},
            {"params": decay, "lr": 3e-4 / 500, "weight_decay": 0.03},
            {"params": nodecay, "lr": 3e-4 / 500, "weight_decay": 0},
        ],
        betas=(0.9, 0.98),
    )
    original_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    train_ce, _, mass = loss(head)
    optimizer.zero_grad(set_to_none=True)
    train_ce.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
    if not torch.isfinite(train_ce) or mass <= 0 or not 0 < grad_norm < float("inf"):
        raise RuntimeError("The batch must yield finite loss and a nonzero finite gradient.")
    optimizer.step()
    weights = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    changed = [k for k in weights if not torch.equal(weights[k], original_state[k])]
    if not changed or embedding.grad is not None:
        raise RuntimeError("Expected an update to the head only.")
    out_head = args.out / "head.safetensors"
    save_file(weights, str(out_head))
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    reloaded = TreeHead(**config).to(device)
    reloaded.load_state_dict(load_file(str(out_head)), strict=True)
    head.eval()
    reloaded.eval()
    with torch.no_grad():
        expected, actual = forward(head), forward(reloaded)
        if not all(torch.equal(a, b) for a, b in zip(expected, actual)):
            raise RuntimeError("Reloaded head returned different scores.")
        eval_after = float(loss(reloaded)[0])
    if digest(original) != source_hash or source_hash == digest(out_head):
        raise RuntimeError("Head file validation failed.")
    record = {
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "job": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__,
        "train_blocks": len(chosen),
        "logged_tree_nodes": int(data["t_tok"].shape[1]) * len(chosen),
        "positive_weight_nodes": int((labels[3] > 0).sum()),
        "weight_sum": mass,
        "train_ce": float(train_ce.detach()),
        "eval_ce_before": eval_before,
        "eval_ce_after": eval_after,
        "grad_norm_before_clipping": grad_norm,
        "changed_tensors": len(changed),
        "head_tensors": len(weights),
        "head_parameters": sum(v.numel() for v in weights.values()),
        "source_head_sha256": source_hash,
        "trained_copy_sha256": digest(out_head),
        "source_file_unchanged": True,
        "strict_reload_logits_equal": True,
        "embedding_key": key,
        "embedding_frozen": True,
        "shard_sha256": digest(args.shard),
    }
    (args.out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def load_embedding(base, device):
    from safetensors import safe_open

    index_path = base / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        choices = [
            key
            for key in weight_map
            if key.endswith("embed_tokens.weight") and "vision" not in key and "audio" not in key
        ]
        if len(choices) != 1:
            raise ValueError(f"Expected one text input embedding, found {choices}")
        key = choices[0]
        weights = base / weight_map[key]
    else:
        weights = base / "model.safetensors"
        with safe_open(weights, framework="pt") as reader:
            choices = [key for key in reader.keys() if key.endswith("embed_tokens.weight")]
        if len(choices) != 1:
            raise ValueError(f"Expected one text input embedding, found {choices}")
        key = choices[0]
    with safe_open(weights, framework="pt") as reader:
        return reader.get_tensor(key).to(device=device, dtype=torch.bfloat16), key


@torch.inference_mode()
def capture(args):
    from .adapters import load_model
    from .litetree_head import load_scorer, resolve_pair
    from .litetree_kernels import build_tree
    from .litetree_replay import _walk
    from .rollout import blocks, encode_prompt, eos_token_ids, split_at_eos

    args.out.mkdir(parents=True, exist_ok=False)
    pair = resolve_pair(str(args.pair_dir))
    model, tokenizer = load_model(str(args.model_dir), str(pair))
    scorer = load_scorer(pair, model.get_input_embeddings().weight)
    prefix = encode_prompt(model, tokenizer, args.prompt)
    taps = []

    def save_hidden(_module, inputs):
        if inputs[0].shape[1] == 32:
            taps.append(inputs[0][0, 1:].detach().contiguous())

    hook = model.get_output_embeddings().register_forward_pre_hook(save_hidden)
    rollout = blocks(model, tokenizer, prefix, 32, 64)
    try:
        block = next(rollout, None)
    finally:
        rollout.close()
        hook.remove()
    if block is None or len(taps) < 2:
        raise ValueError("The prompt did not produce a complete draft and verifier block.")
    # The speculative draft and causal verification are the final two 32-token calls.
    hidden = taps[-2]
    root = block.proposal[0, 0]
    lp, ids = block.draft[0, 1:].float().log_softmax(-1).topk(20)
    scores = scorer.scores(ids, lp, root, hidden)
    tokens, parents, _ = (array.tolist() for array in build_tree(scores, ids, int(root)))
    paths = [[tokens[0]]]
    v_ids, v_lp = [], []
    with model.disable_adapter():
        for node, token in enumerate(tokens):
            if node:
                paths.append([*paths[parents[node]], token])
            seq = torch.cat((prefix, prefix.new_tensor([paths[node]])), dim=1)
            logits = model(input_ids=seq, use_cache=False, logits_to_keep=1).logits[0, -1]
            values, indices = logits.float().log_softmax(-1).topk(64)
            v_ids.append(indices.cpu().numpy())
            v_lp.append(values.cpu().numpy())
    path, _ = _walk(tokens, parents, [int(row[0]) for row in v_ids])
    word_ids, terminal = split_at_eos([tokens[node] for node in path], eos_token_ids(model, tokenizer))
    if terminal is not None:
        word_ids.append(terminal)
    accepted_length = len(word_ids)
    word_ids.extend([-1] * (len(tokens) - accepted_length))
    np.savez_compressed(
        args.out / "raw_000.npz",
        rid=[0],
        rids=["example"],
        step=[0],
        al=[accepted_length],
        d_ids=ids.cpu().numpy()[None],
        d_lp=lp.cpu().numpy()[None],
        d_h_bf16=hidden.cpu().view(torch.uint16).numpy()[None],
        d_n=[ids.shape[0]],
        has_h=[True],
        committed=[word_ids],
        t_tok=[tokens],
        t_par=[parents],
        v_ids=[v_ids],
        v_lp=[v_lp],
    )
    (args.out / "requests.jsonl").write_text(json.dumps({"rid": "example", "split": "TRAIN"}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser(
        "capture", help="Record the first draft tree and frozen verifier distributions for a prompt."
    )
    c.add_argument("--model-dir", required=True, type=Path)
    c.add_argument("--pair-dir", required=True, type=Path)
    c.add_argument("--prompt", required=True)
    c.add_argument("--out", required=True, type=Path)
    add_step_options(sub.add_parser("step", help="Train a copy of the head for one optimizer step."))
    args = parser.parse_args()
    output = args.out.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as work:
        args.out = Path(work) / "result"
        if args.command == "capture":
            capture(args)
        else:
            step(args)
        args.out.rename(output)


if __name__ == "__main__":
    main()
