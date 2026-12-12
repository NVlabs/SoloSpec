# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Train and run the two-pass Nemotron 3.5 Lightning reference on one GPU."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from solospec.loss import ce_loss, el_loss
from solospec.rollout import encode_prompt, eos_token_ids

from base import BASE_ID, BASE_REVISION, load_base, load_tokenizer
from drafter import DraftAdapter, WIDTH, verify_pair, PAIR_HASHES
from head import TreeHead

PAIR_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec"
PAIR_REVISION = "f9c7def3ab037179d21803b6bc9315cfd827008f"


@torch.no_grad()
def prefill(base, prefix):
    response = base(input_ids=prefix, use_cache=False, logits_to_keep=1, output_hidden_states=True)
    if len(response.hidden_states) != len(base.model.layers) + 1:
        raise RuntimeError("The base did not return one verifier prefix state per layer.")
    return response.hidden_states, response.logits[0, -1]


def token_row(prefix, tokens):
    return torch.cat((prefix, prefix.new_tensor([tokens])), dim=1)


@torch.no_grad()
def next_logits(base, prefix):
    return base(input_ids=prefix, use_cache=False, logits_to_keep=1).logits[0, -1]


def topk_carry(logits, mask_id, k):
    v, ids = logits.float().topk(k)
    v = v.masked_fill(ids == mask_id, -torch.inf)
    if not torch.isfinite(v).any():
        return v.new_tensor([1]), ids.new_tensor([mask_id])
    return v.softmax(-1), ids


@torch.inference_mode()
def autoregressive(base, prefix, stops, limit):
    tokens = []
    for _ in range(limit):
        token = int(next_logits(base, prefix).argmax())
        tokens.append(token)
        if token in stops:
            break
        prefix = token_row(prefix, [token])
    return tokens


@torch.inference_mode()
def generate(base, adapter, head, prefix, stops, limit):
    result, receipt, carry = [], [], []
    pending = None
    while len(result) < limit:
        states, last = prefill(base, prefix)
        if pending is None:
            pending = int(last.argmax())
        if pending in stops or len(result) + 1 == limit:
            result.append(pending)
            break
        logits, hidden = adapter(base, states, pending, carry)
        if head is None:
            nodes = [pending, *logits.argmax(-1).tolist()]
            parents = list(range(-1, WIDTH - 1))
        else:
            nodes, parents = head.tree(hidden, logits, pending)
        # Verify each distinct root-to-node prefix through the ordinary, LoRA-free causal model.
        paths, target = [], []
        for node, (token, parent) in enumerate(zip(nodes, parents)):
            path = [] if node == 0 else paths[parent]
            paths.append([*path, token])
            target.append(next_logits(base, token_row(prefix, paths[-1])))
        current = 0
        while True:
            result.append(nodes[current])
            if nodes[current] in stops or len(result) >= limit:
                break
            pending = int(target[current].argmax())
            matched = next((i for i, p in enumerate(parents) if p == current and nodes[i] == pending), None)
            if matched is None:
                break
            current = matched
        receipt.append({"tokens": nodes, "parents": parents, "committed": paths[current],
                        "tree_source": "learned" if head is not None else "chain"})
        if result[-1] in stops or len(result) >= limit:
            break
        prefix = token_row(prefix, paths[current])
        carry = []
        children = {p: i for i, p in reversed(list(enumerate(parents)))}
        while current in children:
            current = children[current]
            carry.append(topk_carry(target[current], adapter.mask_id, adapter.settings["carry_top_k"]))
    return result, receipt


def train(args, base, tokenizer, pair, prompts):
    cfg = json.loads((pair / "solospec_config.json").read_text())
    peft = json.loads((pair / "adapter_config.json").read_text())
    if args.init_adapter:
        adapter = DraftAdapter.from_dir(base, pair)
    else:
        peft.update(r=args.rank, lora_alpha=2 * args.rank)
        adapter = DraftAdapter(base, cfg, peft)
    trainable = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    step, empty, stats = 0, 0, []
    stops = eos_token_ids(base, tokenizer)
    turn = 0
    while step < args.steps:
        prefix = encode_prompt(base, tokenizer, prompts[turn % len(prompts)])
        turn += 1
        pending, carry, generated, initial_step = None, [], 0, step
        while step < args.steps and generated + 1 < args.max_new_tokens:
            states, last = prefill(base, prefix)
            pending = int(last.argmax()) if pending is None else pending
            if pending in stops:
                break
            logits, _ = adapter(base, states, pending, carry)
            proposals = [pending, *logits.detach().argmax(-1).tolist()]
            with torch.no_grad():
                teacher = base(input_ids=token_row(prefix, proposals), use_cache=False, logits_to_keep=WIDTH).logits[0]
                predicted = teacher.argmax(-1).tolist()
            active = 0
            committed = [pending]
            for draft_token, target_token in zip(proposals[1:], predicted):
                if generated + len(committed) >= args.max_new_tokens:
                    break
                active += 1
                if draft_token != target_token:
                    break
                committed.append(draft_token)
                if draft_token in stops:
                    break
            if not active:
                break
            mask = (torch.arange(WIDTH - 1, device=prefix.device) < active).unsqueeze(0)
            el = el_loss(logits[None], teacher[None, :-1], mask)
            ce = ce_loss(logits[None], teacher[None, :-1].argmax(-1), mask, 0.043)
            loss = 2.7 * el + 0.3 * ce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            row = {"step": step, "loss": float(loss.detach()), "grad_norm": float(norm), "active_positions": active}
            stats.append(row)
            print(json.dumps(row), flush=True)
            if committed[-1] in stops:
                break
            generated += len(committed)
            prefix = token_row(prefix, committed)
            pending = predicted[len(committed) - 1]
            carry = [topk_carry(x, adapter.mask_id, cfg["carry_top_k"]) for x in teacher[len(committed):]]
        empty = empty + 1 if step == initial_step else 0
        if empty >= len(prompts):
            raise ValueError("All prompts ended before a trainable draft position.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "adapter"
        adapter.save(out)
        receipt = {"steps": stats, "base": BASE_ID, "revision": BASE_REVISION, "rank": adapter.peft_config["r"],
                   "trainable_parameters": sum(t.numel() for t in trainable), "seed": args.seed}
        (out / "training.json").write_text(json.dumps(receipt, indent=2) + "\n")
        os.rename(out, args.output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    generate_cmd = sub.add_parser("generate", help="Greedy inference with the released learned tree or a trained LoRA.")
    trainer = sub.add_parser("train", help="Train a draft LoRA on fresh greedy rollouts.")
    for p in (generate_cmd, trainer):
        p.add_argument("--model", default=BASE_ID, help="Public NVFP4 target or its local snapshot.")
        p.add_argument("--pair", type=Path, help="Local copy of the public adapter, configuration and head.")
        p.add_argument("--max-new-tokens", type=int, default=32)
    generate_cmd.add_argument("--prompt", required=True)
    generate_cmd.add_argument("--trained-adapter", type=Path, help="Load a locally trained adapter for chain verification.")
    generate_cmd.add_argument("--check", action="store_true", help="Compare every output ID, including EOS, with AR.")
    trainer.add_argument("--prompts", type=Path, required=True, help="Plain text, one prompt per line.")
    trainer.add_argument("--output", type=Path, required=True)
    which = trainer.add_mutually_exclusive_group()
    which.add_argument("--rank", type=int, default=8, help="Rank of a newly initialized LoRA.")
    which.add_argument("--init-adapter", help="Use 'released' or a previously trained local adapter directory.")
    trainer.add_argument("--steps", type=int, default=3)
    trainer.add_argument("--lr", type=float, default=3e-5)
    trainer.add_argument("--seed", type=int, default=1234)
    args = cli.parse_args()
    if args.max_new_tokens < 1 or (args.mode == "train" and
            (args.max_new_tokens < 2 or args.rank < 1 or args.steps < 1 or args.lr <= 0)):
        cli.error("Use positive sizes and learning rate and at least two output tokens for training.")
    training = args.mode == "train"
    if training:
        if args.output.exists():
            cli.error(f"Choose a new output directory. {args.output} already exists.")
        if not args.prompts.is_file():
            cli.error(f"Missing prompt file: {args.prompts}")
        prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not prompts:
            cli.error("The prompt file must contain at least one nonempty line.")

    initial = args.init_adapter if training else args.trained_adapter
    if initial is not None and initial != "released":
        pair = Path(initial)
        for name in ("adapter_config.json", "adapter_model.safetensors", "solospec_config.json"):
            if not (pair / name).is_file():
                cli.error(f"Missing local adapter file: {pair / name}")
        config = json.loads((pair / "adapter_config.json").read_text())
        if config.get("base_model_name_or_path") != BASE_ID or config.get("revision") != BASE_REVISION:
            cli.error("The local adapter names a different target.")
    else:
        use_weights = not training or initial == "released"
        files = list(PAIR_HASHES) if use_weights else ["solospec_config.json", "adapter_config.json"]
        pair = args.pair or Path(snapshot_download(PAIR_ID, revision=PAIR_REVISION, allow_patterns=files))
        verify_pair(pair, files)

    torch.manual_seed(getattr(args, "seed", 1234))
    tokenizer = load_tokenizer(args.model)
    base = load_base(args.model).eval().requires_grad_(False)
    if training:
        train(args, base, tokenizer, pair, prompts)
        return
    adapter = DraftAdapter.from_dir(base, pair)
    head = None if args.trained_adapter else TreeHead(pair, base.get_input_embeddings())
    prefix = encode_prompt(base, tokenizer, args.prompt)
    stops = eos_token_ids(base, tokenizer)
    tokens, rounds = generate(base, adapter, head, prefix, stops, args.max_new_tokens)
    output = {"text": tokenizer.decode(tokens, skip_special_tokens=True), "token_ids": tokens,
              "terminal_id": tokens[-1] if tokens[-1] in stops else None, "rounds": rounds}
    if args.check:
        ar = autoregressive(base, prefix, stops, args.max_new_tokens)
        if ar != tokens:
            raise RuntimeError(f"Greedy IDs differ: SoloSpec {tokens}, AR {ar}")
        output["greedy_ar_match"] = True
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
