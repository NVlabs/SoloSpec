# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Record the Qwen3.8-27B Fibonacci terminal replay, either sampled or greedy."""

import argparse
from pathlib import Path
import time

import torch

from . import ADAPTER_ID, BASE_ID
from .decode import load_model, save_replay
from .rollout import blocks, encode_prompt, eos_token_ids


PROMPT = "Write a Python function that returns the n-th Fibonacci number using memoization, with a short docstring."


class Sampler:
    """T=1, top-k 20, then top-p 0.95, shared by the AR and verifier paths."""

    def __init__(self, device, seed):
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def distribution(self, logits):
        values, ids = logits.float().topk(min(20, logits.shape[-1]), dim=-1)
        weights = values.softmax(dim=-1)
        weights = weights.masked_fill(weights.cumsum(-1) - weights >= 0.95, 0)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, ids, weights)

    def draw(self, probabilities):
        return torch.multinomial(probabilities, 1, generator=self.generator).squeeze(-1)

    def first(self, logits):
        return int(self.draw(self.distribution(logits)))

    def propose(self, draft):
        q = self.distribution(draft[0, 1:])
        return self.draw(q), q

    def verify(self, verifier, tail, q):
        p = self.distribution(verifier[0])
        indices = tail[:, None]
        px = p[:-1].gather(1, indices).squeeze(1)
        qx = q.gather(1, indices).squeeze(1)
        u = torch.rand(qx.shape, device=qx.device, generator=self.generator)
        accepted = int((u * qx < px).int().cumprod(0).sum())
        if accepted == len(tail):
            return accepted, int(self.draw(p[-1]))
        residual = (p[accepted] - q[accepted]).clamp_min(0)
        return accepted, int(self.draw(residual))


@torch.inference_mode()
def record(model, tokenizer, prompt, limit, seed, *, greedy=False):
    prefix = encode_prompt(model, tokenizer, prompt)
    stop_ids = eos_token_ids(model, tokenizer)
    ar_terminal = None
    spec_stops = []
    ar, spec = [], []

    def start_clock():
        torch.cuda.synchronize(prefix.device)
        return time.perf_counter()

    sampler = None if greedy else Sampler(prefix.device, seed)
    start = start_clock()
    with model.disable_adapter():
        inputs, cache = prefix, None
        for _ in range(limit):
            out = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[0, -1]
            token = int(logits.argmax()) if greedy else sampler.first(logits)
            if token in stop_ids:
                ar_terminal = token
                break
            ar.append({"time": time.perf_counter() - start, "ids": [token]})
            cache = out.past_key_values
            inputs = prefix.new_tensor([[token]])
    torch.cuda.synchronize(prefix.device)
    ar_end = time.perf_counter() - start
    del out, cache

    def first_token(token):
        spec.append({"time": time.perf_counter() - start, "ids": [token], "prefill": True})

    sampler = None if greedy else Sampler(prefix.device, seed)
    start = start_clock()
    shown = 0
    for block in blocks(model, tokenizer, prefix, 32, limit, sampler=sampler,
                        on_first=first_token, on_eos=spec_stops.append):
        # The first token of this block was visible at prefill or as the preceding bonus.
        tail = block.emitted[1:]
        shown += len(block.emitted)
        if len(block.emitted) == 1 + block.accepted and shown < limit and block.bonus not in stop_ids:
            tail = [*tail, block.bonus]
        spec.append({"time": time.perf_counter() - start, "ids": tail})
    torch.cuda.synchronize(prefix.device)
    spec_end = time.perf_counter() - start

    for events in (ar, spec):
        tokens = []
        for event in events:
            tokens.extend(event["ids"])
            event["text"] = tokenizer.decode(tokens, skip_special_tokens=True)
    spec_terminal = next(iter(spec_stops), None)
    run = {"prompt": prompt, "ar": ar, "blocks": spec, "ar_end": ar_end, "spec_end": spec_end,
           "ar_terminal_id": ar_terminal, "verifier_terminal_id": spec_terminal}
    if greedy:
        ar_ids = [token for event in ar for token in event["ids"]]
        spec_ids = [token for event in spec for token in event["ids"]]
        if ar_ids != spec_ids:
            first = next((i for i, (a, b) in enumerate(zip(ar_ids, spec_ids)) if a != b),
                         min(len(ar_ids), len(spec_ids)))
            raise ValueError(f"Greedy outputs differ at output token {first + 1} "
                             f"(AR: {ar_ids[first:first + 1]}, SoloSpec: {spec_ids[first:first + 1]}).")
        if ar_terminal != spec_terminal:
            raise ValueError(f"Greedy stopping IDs differ (AR {ar_terminal}, SoloSpec {spec_terminal}).")
        run["matches"] = True
    else:
        run["sampling"] = {"temperature": 1, "top_k": 20, "top_p": 0.95, "seed": seed}
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=BASE_ID)
    parser.add_argument("--model-revision", help="Hub revision for the base model.")
    parser.add_argument("--adapter", default=ADAPTER_ID)
    parser.add_argument("--adapter-revision", help="Hub revision for the chain adapter.")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--greedy", action="store_true", help="Use argmax and require identical token IDs.")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    model, tokenizer = load_model(args.model, args.adapter, dtype=getattr(torch, args.dtype),
                                  revision=args.model_revision, adapter_revision=args.adapter_revision)
    record(model, tokenizer, "Hello!", 16, args.seed, greedy=args.greedy)
    run = record(model, tokenizer, args.prompt, args.max_new_tokens, args.seed, greedy=args.greedy)
    run["dtype"] = args.dtype
    save_replay(run, args.trace)
    if args.greedy:
        count = sum(len(event["ids"]) for event in run["ar"])
        print(f'{count} identical greedy tokens. AR {run["ar_end"]:.2f}s, '
              f'SoloSpec {run["spec_end"]:.2f}s. Replay: {args.trace}')


if __name__ == "__main__":
    main()
