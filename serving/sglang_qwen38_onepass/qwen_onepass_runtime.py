# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Build the next fixed-width verifier tree from a packed verifier/drafter forward."""

import heapq
from pathlib import Path

import torch
from safetensors.torch import load_file

from head import DEPTH, K, MASK_ID, OnePassScorer


def set_draft_attention(mask):
    """Keep the verifier ancestry and install the trained attention pattern for P' and D."""
    full = mask.view(64, -1)
    full[:, :-64].fill_(1)
    tail = full[:, -64:]
    tail[32].zero_()
    tail[32, 32] = 1
    tail[33:, :32] = 1
    tail[33:, 32] = 0
    tail[33:, 33:] = 1


def check_packed_lanes(tokens, positions, verify, draft, duplicate, soft_start, metadata, has_carry):
    """Read the GDN backend's realized lane geometry while it still owns this forward."""
    if (verify, draft, duplicate, soft_start) != (32, 31, 1, 33) or metadata is None:
        raise RuntimeError("Expected two independent 32-position GDN scans with a duplicated pending token.")
    indices = metadata.mamba_cache_indices
    offsets = metadata.query_start_loc.tolist()
    if (offsets != [0, 32, 64] or not torch.equal(indices[:1], indices[1:2])
            or not torch.equal(tokens[:1], tokens[32:33]) or not torch.equal(positions[..., :1], positions[..., 32:33])):
        raise RuntimeError("Verifier and drafter must share their initial prefix state, pending token and root position.")
    return {"gdn_offsets": offsets, "same_prefix_state": True, "same_pending_token_and_position": True,
            "draft_soft_start": soft_start, "has_soft_carry": has_carry}


def check_recurrent_slots(conv, ssm, conv_indices, ssm_indices, checkpoint_indices, conv_scratch, ssm_scratch):
    """Check the two read-only prefix copies and their independent checkpoint storage on layer zero."""
    initial = conv_indices.tolist()
    scratch = checkpoint_indices.tolist()
    if (initial != [0, 1] or ssm_indices.tolist() != initial or scratch != [0, 1]
            or min(conv.shape[0], ssm.shape[0], conv_scratch.shape[0], ssm_scratch.shape[0]) < 2
            or min(conv.stride(0), ssm.stride(0), conv_scratch.stride(0), ssm_scratch.stride(0)) == 0
            or not torch.equal(conv[0], conv[1]) or not torch.equal(ssm[0], ssm[1])):
        raise RuntimeError("Packed verifier and drafter require two equal prefix copies and distinct checkpoint slots.")
    return {"initial_state_slots": initial, "checkpoint_slots": scratch, "private_prefix_copies_equal": True}


def best_first(scores, candidates, live_rows, root):
    """Select children by cumulative log probability, breaking ties by parent insertion order and candidate rank."""
    ids = candidates[:live_rows].tolist()
    values = scores[:live_rows].tolist()
    tokens, parents, depths = [root], [-1], [0]
    queue = []

    def offer(parent, slot, cost):
        level = depths[parent]
        if level < live_rows:
            for rank, log_probability in enumerate(values[level][slot]):
                heapq.heappush(queue, (cost - log_probability, parent, rank))

    offer(0, K, 0.0)
    while queue and len(tokens) <= DEPTH:
        cost, parent, rank = heapq.heappop(queue)
        level = depths[parent]
        tokens.append(ids[level][rank])
        parents.append(parent)
        depths.append(level + 1)
        offer(len(tokens) - 1, rank, cost)
    valid = len(tokens)
    for _ in range(DEPTH + 1 - valid):
        # On an exhausted tape, every MASK child has the same sentinel score.
        # The physical tree fills equal-score children in parent/rank order.
        parent = (len(tokens) - 1) // K
        tokens.append(MASK_ID)
        parents.append(parent)
        depths.append(depths[parent] + 1)
    return tokens, parents, depths, valid


class PackedTree:
    def __init__(self, embedding, pair):
        if embedding.shape != (248320, 5120) or embedding.dtype != torch.bfloat16:
            raise ValueError("The one-pass head requires the target's complete BF16 input embedding on one GPU.")
        state = load_file(str(Path(pair) / "head.safetensors"), device=str(embedding.device))
        self.scorer = OnePassScorer(state, embedding)

    @torch.inference_mode()
    def build(self, draft_logits, draft_hidden, committed, bonus):
        device = draft_logits.device
        if draft_logits.shape[0] != DEPTH or draft_hidden.shape != (DEPTH, 5120):
            raise RuntimeError("Expected 31 live drafter output rows before realigning the next block.")
        count = max(0, DEPTH - committed)
        ids = torch.full((DEPTH, K), MASK_ID, device=device, dtype=torch.long)
        lp = torch.full((DEPTH, K), -60.0, device=device)
        none = torch.full((DEPTH,), -60.0, device=device)
        hidden = torch.zeros_like(draft_hidden)
        if count:
            rows = draft_logits[committed:].float()
            rows[:, MASK_ID] = -torch.inf
            values, indices = torch.topk(rows, K, dim=-1)
            ids[:count] = indices
            lp[:count] = values - rows.logsumexp(dim=-1, keepdim=True)
            none[:count] = (1.0 - lp[:count].exp().sum(dim=-1)).clamp_min(1e-7).log()
            hidden[:count] = draft_hidden[committed:]
        live = torch.arange(DEPTH, device=device) < count
        root = torch.as_tensor(bonus, device=device, dtype=torch.long).reshape(())
        scores = self.scorer.scores(ids, lp, none, hidden, live, root)
        return best_first(scores, ids, count, int(root))
