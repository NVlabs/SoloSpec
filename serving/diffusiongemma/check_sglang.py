# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check token IDs and two-pass block records on an idle DiffusionGemma SGLang server."""
import argparse
import json
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from transformers import AutoTokenizer


def chat_tokens(tokenizer, prompt):
    rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                             tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    return tokenizer.encode(rendered, add_special_tokens=False)


def generate(url, prompt_ids, limit, temperature, seed, stats=None):
    rid = uuid.uuid4().hex
    params = {'temperature': temperature, 'max_new_tokens': limit}
    if temperature:
        params.update(sampling_seed=seed, top_k=20, top_p=0.95)
    payload = {'rid': rid, 'input_ids': prompt_ids, 'sampling_params': params}
    request = Request(url.rstrip('/') + '/generate', json.dumps(payload).encode(),
                      {'Content-Type': 'application/json'})
    offset = stats.stat().st_size if stats and stats.exists() else 0
    with urlopen(request, timeout=600) as response:
        reply = json.load(response)
    ids, info = reply['output_ids'], reply['meta_info']
    if (info['id'] != rid or not isinstance(ids, list) or not ids
            or any(type(token) is not int or token < 0 for token in ids)
            or len(ids) != info['completion_tokens'] or len(ids) > limit):
        raise ValueError('Invalid request ID or output token count in the SGLang response')
    reason = info['finish_reason']['type']
    if reason not in {'stop', 'length'} or (reason == 'length' and len(ids) != limit):
        raise ValueError(f'Unexpected finish reason or token count: {info["finish_reason"]}')
    # Gemma 4's pinned generation_config defines EOS, turn-end and tool-response stops.
    if any(token in {1, 106, 50} for token in ids[:-1]):
        raise ValueError('The server generated tokens after a Gemma terminal token')
    rows = []
    if stats:
        with stats.open('rb') as handle:
            handle.seek(offset)
            rows = [json.loads(line) for line in handle if line.strip()]
    return reply, rows


def check_rounds(records, count, tree, sampled):
    if not records:
        raise ValueError('Missing SoloSpec block records. Check the stats path and use an idle server.')
    committed = []
    for row in records:
        if row['forward_passes'] != 2 or type(row['tokens']) is not int or row['tokens'] <= 0:
            raise ValueError(f'Invalid two-pass block: {row}')
        if ('nodes' in row) != tree:
            raise ValueError('The verification route differs from the requested chain or tree')
        if sampled:
            expected = 'dflash_target_sample_match_tree' if tree else 'full_q_full_exact_rejection'
            if row.get('t1_proposal_law') != expected:
                raise ValueError(f'Unexpected proposal law in block: {row}')
        committed.append(row['tokens'])
    # The scheduler may truncate the last accepted block at EOS or the request limit.
    if not sum(committed[:-1]) < count <= sum(committed):
        raise ValueError(f'{count} output IDs disagree with the recorded block lengths {committed}')
    return committed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:30000')
    parser.add_argument('--ar-url', help='Optional separate frozen-target server for a greedy ID comparison')
    parser.add_argument('--stats', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True, help='Google Gemma 4 causal tokenizer directory')
    parser.add_argument('--prompt', default='Write a Python function that adds two numbers.')
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--temperature', type=float, choices=(0.0, 1.0), default=0.0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--tree', action='store_true', help='Check a server launched with --tree')
    args = parser.parse_args()
    if args.max_new_tokens < 1 or (args.temperature and args.ar_url):
        parser.error('Use a positive token limit. --ar-url applies to greedy decoding.')
    prompt_ids = chat_tokens(AutoTokenizer.from_pretrained(args.tokenizer), args.prompt)
    call_args = (prompt_ids, args.max_new_tokens, args.temperature, args.seed)
    reply, rows = generate(args.url, *call_args, args.stats)
    ids = reply['output_ids']
    blocks = check_rounds(rows, len(ids), args.tree, bool(args.temperature))
    result = {'text': reply['text'], 'output_ids': ids, 'committed_per_round': blocks,
              'forward_passes_per_round': 2, 'finish_reason': reply['meta_info']['finish_reason']}
    if args.temperature:
        repeat, repeat_rows = generate(args.url, *call_args, args.stats)
        check_rounds(repeat_rows, len(repeat['output_ids']), args.tree, True)
        if repeat['output_ids'] != ids or repeat['meta_info']['finish_reason'] != result['finish_reason']:
            raise ValueError('The seeded request produced different tokens on repeat')
        result.update(seeded_repeat_matches=True, proposal_law=rows[0]['t1_proposal_law'])
    if args.ar_url:
        ar, _ = generate(args.ar_url, *call_args)
        if ar['output_ids'] != ids or ar['meta_info']['finish_reason'] != result['finish_reason']:
            raise ValueError(f'Frozen-target greedy IDs {ar["output_ids"]} differ from SoloSpec IDs {ids}')
        result['greedy_matches_ar'] = True
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
