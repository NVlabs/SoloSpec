# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Train a draft-only attention LoRA on fresh greedy rollouts from the BF16 DiffusionGemma causal decoder."""
import argparse
import json
import math
import os
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, DynamicCache

from model import ATTENTION_LORA, file_digest
from run_pytorch import load_decoder
from solospec.rollout import blocks, encode_prompt
from solospec.train import block_losses
from solospec_eval_full.arms import gemma_swa_draft_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Google BF16 DiffusionGemma snapshot')
    parser.add_argument('--stock', type=Path, required=True, help='Google Gemma 4 configuration and tokenizer')
    parser.add_argument('--prompts', type=Path, required=True, help='UTF-8 text file, one user prompt per line')
    parser.add_argument('--output', type=Path, required=True, help='New PEFT adapter directory')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--max-prompt-tokens', type=int, default=1024)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    args = parser.parse_args()
    if (min(args.steps, args.rank, args.max_prompt_tokens) < 1 or args.max_new_tokens < 2
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error('Use positive steps, rank, prompt limit and learning rate, and at least two output tokens')
    if args.output.exists():
        parser.error('--output must be a new directory')
    prompts = [line.strip() for line in args.prompts.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not prompts:
        parser.error('The prompt file is empty')
    torch.manual_seed(args.seed)
    os.environ['TWO_PASS_GEMMA_SWA'] = '1'
    tok = AutoTokenizer.from_pretrained(args.stock)
    if tok.convert_tokens_to_ids(['<mask>', '<turn|>']) != [4, 106] or tok.eos_token_id != 1:
        raise ValueError('Expected the Gemma 4 causal tokenizer')
    base = load_decoder(args.model, args.stock)
    base.generation_config.eos_token_id = [1, 106]
    model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0,
                                            target_modules=ATTENTION_LORA, task_type='CAUSAL_LM')).eval()
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if len(trainable) != 230 or any('.lora_A.' not in name and '.lora_B.' not in name for name in trainable):
        raise RuntimeError('Expected only the A/B matrices of 115 decoder attention projections to be trainable')
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr)
    step = empty = 0
    for prompt in cycle(prompts):
        previous = step
        prefix = encode_prompt(model, tok, prompt)
        if prefix.size(1) > args.max_prompt_tokens:
            raise ValueError('Prompt exceeds --max-prompt-tokens')
        stop_ids = prefix.new_tensor([1, 106])
        generated = 0
        for block in blocks(model, tok, prefix, 32, args.max_new_tokens, mask_token='<mask>',
                            draft_mask=gemma_swa_draft_mask, prefix_cache=DynamicCache):
            losses = block_losses(block, stop_ids, args.max_new_tokens - generated)
            if losses is None:
                break
            el, ce = losses
            loss = 2.7 * el + 0.3 * ce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            generated += len(block.emitted)
            step += 1
            print(json.dumps({'step': step, 'el': float(el.detach()), 'ce': float(ce.detach()),
                              'loss': float(loss.detach()), 'grad_norm': float(norm),
                              'accepted_draft_tokens': max(0, len(block.emitted) - 1)}), flush=True)
            if step == args.steps:
                break
        if step == args.steps:
            break
        empty = empty + 1 if step == previous else 0
        if empty == len(prompts):
            raise ValueError('No training positions were generated from the supplied prompts')
    changed = torch.stack([param.detach().ne(0).any() for name, param in trainable.items() if '.lora_B.' in name])
    nonzero_b = int(changed.sum())
    if not nonzero_b:
        raise RuntimeError('Training left every LoRA-B matrix at its zero initialization')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / 'adapter'
        model.save_pretrained(staged, save_embedding_layers=False)
        receipt = {'rank': args.rank, 'steps': step, 'seed': args.seed, 'block_size': 32, 'carry_topk': 8,
                   'trainable_parameters': sum(p.numel() for p in trainable.values()), 'nonzero_lora_b': nonzero_b,
                   'diffusion_config_sha256': file_digest(args.model / 'config.json'),
                   'causal_config_sha256': file_digest(args.stock / 'config.json')}
        for name in ('adapter_model.safetensors', 'adapter_config.json'):
            receipt[name] = file_digest(staged / name)
        (staged / 'training.json').write_text(json.dumps(receipt, indent=2) + '\n')
        staged.rename(args.output)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
