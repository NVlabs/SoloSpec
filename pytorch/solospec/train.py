# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Single-prompt-at-a-time, on-policy SoloSpec training for Qwen3.8-27B."""

import argparse
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from . import BASE_ID, model_revision
from .adapters import resolve_adapter
from .loss import ce_loss, el_loss
from .rollout import blocks, encode_prompt, eos_token_ids


def block_losses(block, stop_ids, remaining):
    """CE and expected-length loss through the first rejected token, EOS or output cap."""
    positions = torch.arange(block.proposal.size(1), device=block.proposal.device)
    active = (positions >= 1) & (positions <= block.accepted + 1) & (positions < remaining)
    eos_here = torch.isin(block.proposal, stop_ids)
    active = active.unsqueeze(0) & ((eos_here.cumsum(1) - eos_here.int()) == 0)
    if not active.any():
        return None
    teacher = torch.cat([block.verifier[:, :1], block.verifier[:, :-1]], dim=1)
    return el_loss(block.draft, teacher, active), ce_loss(block.draft, teacher.argmax(-1), active, position_decay=0.043)


def train_cycle(model, tok, prompt, optimizer, args, steps_left):
    prefix = encode_prompt(model, tok, prompt)
    if prefix.size(1) > args.max_prompt_tokens:
        raise ValueError(f"prompt has {prefix.size(1)} tokens, above --max-prompt-tokens")
    generated = 0
    stop_ids = prefix.new_tensor(sorted(eos_token_ids(model, tok)))
    for step, block in enumerate(blocks(model, tok, prefix, args.block_size, args.max_new_tokens), start=1):
        losses = block_losses(block, stop_ids, args.max_new_tokens - generated)
        if losses is None:
            return
        el, ce = losses
        loss = 2.7 * el + 0.3 * ce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        generated += len(block.emitted)
        yield float(loss.detach()), max(0, len(block.emitted) - 1), float(norm)
        if step == steps_left:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=BASE_ID)
    parser.add_argument("--model-revision", help="Hub revision for the base model.")
    parser.add_argument("--prompts", type=Path, required=True, help="UTF-8 file with one plain-text prompt per line.")
    parser.add_argument("--output", type=Path, required=True, help="New PEFT adapter directory.")
    parser.add_argument("--steps", type=int, default=50)
    adapter = parser.add_mutually_exclusive_group()
    adapter.add_argument("--rank", type=int, default=16, help="Rank for a fresh LoRA adapter (default 16).")
    adapter.add_argument("--init-adapter", help="Continue training an existing LoRA from a local directory or Hub ID.")
    parser.add_argument("--init-adapter-revision", help="Hub commit or branch for --init-adapter.")
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if min(args.steps, args.rank, args.max_prompt_tokens) < 1 or min(args.block_size, args.max_new_tokens) < 2 or args.lr <= 0:
        parser.error("use positive steps, rank, prompt limit and learning rate, and at least two block and output tokens")
    if args.init_adapter_revision and not args.init_adapter:
        parser.error("--init-adapter-revision requires --init-adapter")
    if args.output.exists():
        parser.error("--output must name a new directory")
    prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts:
        parser.error("the prompt file is empty")
    torch.manual_seed(args.seed)
    adapter_path = resolve_adapter(args.init_adapter, args.init_adapter_revision) if args.init_adapter else None
    revision = model_revision(args.model, args.model_revision)
    model_path = Path(args.model)
    if model_path.is_dir():
        adapter_base = str(model_path.resolve())
        revision = None
    else:
        adapter_base = args.model
        # Qwen's text-only model drops the top-level commit hash. Resolve it before loading either component.
        base_config = AutoConfig.from_pretrained(args.model, revision=revision)
        revision = getattr(base_config, "_commit_hash", None) or revision
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    base = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa", device_map="cuda")
    if adapter_path is None:
        model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0,
                                                target_modules=["o_proj", "out_proj"], task_type="CAUSAL_LM"))
    else:
        model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=True)
    # PEFT continuation inherits the checkpoint's original base, which can use a different precision.
    adapter_config = model.peft_config["default"]
    adapter_config.base_model_name_or_path = adapter_base
    adapter_config.revision = revision
    # eval() disables stochastic layers. Autograd still updates the trainable LoRA tensors.
    model.eval()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    step = empty = 0
    for prompt in cycle(prompts):
        previous = step
        for loss, accepted, norm in train_cycle(model, tok, prompt, optimizer, args, args.steps - step):
            step += 1
            print(f"step={step} loss={loss:.5f} accepted_draft_tokens={accepted} grad_norm={norm:.5f}", flush=True)
        if step == args.steps:
            break
        empty = empty + 1 if step == previous else 0
        if empty >= len(prompts):
            raise ValueError("no trainable continuation from any prompt; try a different prompt set")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "adapter"
        model.save_pretrained(staged)
        staged.rename(args.output)
    print(f"Saved adapter to {args.output}")


if __name__ == "__main__":
    main()
