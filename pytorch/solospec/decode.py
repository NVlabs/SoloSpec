# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Run Qwen3.8-27B with and without its draft adapter and replay the greedy outputs."""

import argparse
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import ADAPTER_ID, BASE_ID, CHAIN_ADAPTER_REVISION, model_revision
from .adapters import resolve_adapter
from .rollout import blocks, encode_prompt, eos_token_ids


@torch.inference_mode()
def capture_runs(model, tokenizer, prompt, max_new_tokens):
    prefix = encode_prompt(model, tokenizer, prompt)
    baseline, speculative = [], []
    stop_ids = eos_token_ids(model, tokenizer)
    ar_terminal = None
    spec_stops = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    with model.disable_adapter():
        inputs, cache = prefix, None
        for _ in range(max_new_tokens):
            output = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
            inputs = output.logits[:, -1].argmax(-1, keepdim=True)
            token = int(inputs.item())
            if token in stop_ids:
                ar_terminal = token
                break
            baseline.append({"time": time.perf_counter() - start, "ids": [token]})
            cache = output.past_key_values
    del output, cache
    torch.cuda.synchronize()
    start = time.perf_counter()
    for block in blocks(model, tokenizer, prefix, width=32, max_new_tokens=max_new_tokens, on_eos=spec_stops.append):
        speculative.append({"time": time.perf_counter() - start, "ids": block.emitted,
                            "proposal": block.proposal[0].tolist(), "next": block.bonus})

    sequences = []
    for events in (baseline, speculative):
        ids = []
        for event in events:
            ids.extend(event["ids"])
            event["text"] = tokenizer.decode(ids, skip_special_tokens=False)
        sequences.append(ids)
    spec_terminal = next(iter(spec_stops), None)
    return {"prompt": prompt, "ar": baseline, "blocks": speculative,
            "matches": sequences[0] == sequences[1] and ar_terminal == spec_terminal,
            "ar_terminal_id": ar_terminal, "verifier_terminal_id": spec_terminal}


def save_replay(run, destination):
    template = Path(__file__).with_name("trace.html").read_text(encoding="utf-8")
    data = json.dumps(run, ensure_ascii=True).replace("<", "\\u003c")
    destination.write_text(template.replace("SOLOSPEC_TRACE_JSON", data), encoding="utf-8")


def load_model(model_id, adapter_id, dtype=torch.bfloat16, *, revision=None, adapter_revision=None):
    revision = model_revision(model_id, revision)
    if adapter_revision is None and adapter_id == ADAPTER_ID:
        adapter_revision = CHAIN_ADAPTER_REVISION
    adapter_path = resolve_adapter(adapter_id, adapter_revision)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype,
                                                attn_implementation="sdpa", device_map="cuda")
    model = PeftModel.from_pretrained(base, str(adapter_path)).eval()
    # Only cast LoRA. Transformers keeps selected base parameters and rotary buffers in FP32.
    for module in model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            module.lora_A.to(dtype=dtype)
            module.lora_B.to(dtype=dtype)
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=BASE_ID)
    parser.add_argument("--model-revision", help="Hub revision for the base model.")
    parser.add_argument("--adapter", default=ADAPTER_ID)
    parser.add_argument("--adapter-revision", help="Hub revision for the chain adapter.")
    parser.add_argument("--prompt", help="Run once. Without a prompt, enter prompts interactively.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--trace", type=Path, help="Write a standalone HTML replay for one --prompt.")
    parser.add_argument("--check", action="store_true", help="Fail on any greedy token-ID difference.")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.trace and args.prompt is None:
        parser.error("--trace requires --prompt")
    model, tokenizer = load_model(args.model, args.adapter, revision=args.model_revision,
                                  adapter_revision=args.adapter_revision)
    while True:
        try:
            prompt = args.prompt if args.prompt is not None else input("Qwen3.8 prompt (empty to quit)> ")
        except EOFError:
            break
        if not prompt.strip():
            if args.prompt is not None:
                parser.error("provide a nonempty prompt")
            break
        run = capture_runs(model, tokenizer, prompt, args.max_new_tokens)
        events = run["blocks"]
        print(events[-1]["text"] if events else "")
        print(f'{sum(len(event["ids"]) for event in events)} tokens in {len(events)} verifier calls. '
              f'Greedy IDs match AR: {run["matches"]}.')
        if args.trace:
            save_replay(run, args.trace)
        if args.check and not run["matches"]:
            raise SystemExit("Greedy output differed. Inspect the trace for the first differing token.")
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
