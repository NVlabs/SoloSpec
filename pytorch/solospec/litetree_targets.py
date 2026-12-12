# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Project frozen verifier probabilities onto a tree of draft candidates."""

import numpy as np


def nslot_for(k):
    return max(9, int(k) + 1)


def node_depths(parents):
    """parents [n, N] (-1 = root / padding; parents precede children) -> depth [n, N] (-1 on padding)."""
    n, N = parents.shape
    dep = np.full((n, N), -1, np.int64)
    dep[:, 0] = 0
    for k in range(1, N):
        p = parents[:, k]
        ok = (p >= 0) & (p < k)
        pd = dep[np.arange(n), np.clip(p, 0, N - 1)]
        dep[:, k] = np.where(ok & (pd >= 0), pd + 1, -1)
    return dep


def _prob_of(v_ids, v_p, toks):
    """v_ids / v_p [m, 64] (probabilities), toks [m, C] -> p [m, C] (0 when absent)."""
    eq = (toks[:, :, None] == v_ids[:, None, :]) & (v_ids[:, None, :] >= 0)
    return (eq * v_p[:, None, :]).sum(-1)


def serving_probs(v_ids, v_lp, target="processed", top_k=20, top_p=0.95):
    """Verifier rows [..., 64] -> probabilities [..., 64] of the distribution S&M samples from.
    Raw uses the full-vocabulary log-probabilities. Argmax is one-hot.
    processed: the serving law, top-k first, renormalised, then the smallest prefix
    whose cumulative probability reaches top_p, renormalised (zero outside the nucleus)."""
    lp = np.where(v_ids >= 0, v_lp, -np.inf).astype(np.float64)
    order = np.argsort(-lp, -1)
    lp_s = np.take_along_axis(lp, order, -1)
    p = np.exp(lp_s)
    if target == "argmax":
        p = np.zeros_like(p)
        p[..., 0] = 1.0
    if target == "processed":
        p[..., top_k:] = 0.0
        p = p / np.clip(p.sum(-1, keepdims=True), 1e-30, None)
        prev = np.cumsum(p, -1) - p  # cumulative mass before each token
        p = np.where(prev < top_p, p, 0.0)
        p = p / np.clip(p.sum(-1, keepdims=True), 1e-30, None)
    out = np.zeros_like(p)
    np.put_along_axis(out, order, p, -1)
    return out


def node_targets(d, target="processed", top_k=20, top_p=0.95, chunk=8192):
    """Per served node: nd_row, nd_slot, nd_q, nd_w (see the module docstring), computed in chunks of steps to bound
    host memory. target: the verifier distribution the labels and path weights use, 'processed' (the serving law,
    default) or 'raw' (T = 1)."""
    n = d["ids"].shape[0]
    parts = [
        _node_targets(
            {
                k: (v[lo : lo + chunk] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v)
                for k, v in d.items()
                if k not in ("H", "h_bits")
            },
            target,
            top_k,
            top_p,
        )
        for lo in range(0, n, chunk)
    ]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _node_targets(d, target, top_k, top_p):
    ids, t_tok, t_par = d["ids"], d["t_tok"], d["t_par"]
    n, D, K = ids.shape
    N = t_tok.shape[1]
    root_slot = nslot_for(K) - 1
    dep = node_depths(t_par)
    ar = np.arange(n)
    v_ids = d["v_ids"]
    v_p = serving_probs(v_ids, d["v_lp"], target, top_k, top_p)
    known = (v_ids >= 0).any(-1) & np.isfinite(d["v_lp"][..., 0])  # the node's verifier row was logged
    pw = np.zeros((n, N), np.float64)
    pw[:, 0] = 1.0
    for k in range(1, N):
        p = np.clip(t_par[:, k], 0, N - 1)
        pk = _prob_of(v_ids[ar, p], v_p[ar, p], t_tok[:, k : k + 1])[:, 0]
        pw[:, k] = np.where((dep[:, k] >= 1) & known[ar, p], pw[ar, p] * pk, 0.0)
    nd_row = np.full((n, N), -1, np.int64)
    nd_slot = np.full((n, N), -1, np.int64)
    nd_q = np.zeros((n, N, K + 1), np.float32)
    nd_w = np.zeros((n, N), np.float32)
    for k in range(N):
        dk = dep[:, k]
        ok = (dk >= 0) & (dk < d["d_n"]) & known[:, k] & (t_tok[:, k] >= 0)  # children row exists, row logged
        if k == 0:
            slot = np.where(ok, root_slot, -1)
        else:
            row = ids[ar, np.clip(dk - 1, 0, D - 1)]
            hit = row == t_tok[:, k : k + 1]
            slot = np.where(ok & hit.any(-1), hit.argmax(-1), -1)
        tgt = slot >= 0
        cand = ids[ar, np.clip(dk, 0, D - 1)]
        q = _prob_of(v_ids[:, k], v_p[:, k], cand)
        qq = np.concatenate([q, np.clip(1.0 - q.sum(-1), 0.0, 1.0)[:, None]], -1)
        nd_row[:, k] = np.where(tgt, dk, -1)
        nd_slot[:, k] = np.where(tgt, slot, -1)
        nd_q[:, k] = np.where(tgt[:, None], qq, 0.0)
        nd_w[:, k] = np.where(tgt, pw[:, k], 0.0)
    return {"nd_row": nd_row, "nd_slot": nd_slot, "nd_q": nd_q, "nd_w": nd_w, "dep": dep}
