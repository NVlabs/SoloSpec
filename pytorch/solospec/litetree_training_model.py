# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Differentiable SoloSpec tree head and probability-weighted loss.

Adapted from the TopHead4 model by Ali Taghibakhshi (NVIDIA). Each row predicts a distribution over
the K candidate children and an extra outcome for all other tokens.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NONE_FLOOR = 1e-6
WIDE = ("Wu", "Wv", "Wh", "w")


def rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def nslot_for(k):
    return max(9, int(k) + 1)


def rank_onehot(a, row, K):
    """a [B, D, M] ids, row [B, D, K] ids -> one-hot [B, D, M, K + 1] of a's rank in row (K = absent)."""
    eq = a[..., :, None] == row[..., None, :]
    has = eq.any(-1)
    r = torch.where(has, eq.float().argmax(-1), torch.full_like(has, K, dtype=torch.long))
    return F.one_hot(r, K + 1).float()


class TreeHead(nn.Module):
    def __init__(
        self, d_embed, depth, K=20, r=512, d_h=None, hid=512, m_h=32, drop=0.5, drop_h=0.1, use_h=True
    ):
        super().__init__()
        self.cfg = dict(
            d_embed=d_embed,
            depth=depth,
            K=K,
            r=r,
            d_h=d_h or d_embed,
            hid=hid,
            m_h=m_h,
            drop=drop,
            drop_h=drop_h,
        )
        self.use_h = bool(use_h)
        if not self.use_h:
            self.cfg["use_h"] = False
        self.D, self.K, self.r = depth, K, r
        self.nslot = nslot_for(K)
        self.root = self.nslot - 1
        self.drop, self.drop_h = drop, drop_h
        NR = K + 1
        D, NS = depth, self.nslot
        self.log_a = nn.Parameter(torch.zeros(D))
        self.bn = nn.Parameter(torch.zeros(D))
        self.T = nn.Parameter(torch.zeros(D, NS, K))
        self.w = nn.Linear(d_embed, 1, bias=False)
        nn.init.zeros_(self.w.weight)
        self.q = nn.Linear(2 * NR, 1, bias=False)
        nn.init.zeros_(self.q.weight)
        n_in = K + K + 1 + D + (NS + 1 + NR) + (m_h if self.use_h else 0)
        self.mlp = nn.Sequential(nn.Linear(n_in, hid), nn.SiLU(), nn.Linear(hid, K + 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.Wv = nn.Linear(d_embed, r, bias=False)
        nn.init.zeros_(self.Wv.weight)
        self.Wu = nn.Linear(d_embed, r, bias=False)
        self.g = nn.Parameter(torch.ones(D, r))
        self.eq = nn.Parameter(torch.zeros(D))
        if self.use_h:
            self.Wh = nn.Linear(self.cfg["d_h"], r, bias=False)
            self.gh = nn.Parameter(torch.ones(D, r))
            self.Wm = nn.Linear(r, m_h, bias=False)
            self.M = nn.Linear(r, r, bias=False)
            nn.init.zeros_(self.M.weight)

    def param_groups(self):
        wide, dec, nod = [], [], []
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            if top in WIDE:
                wide.append(p)
            elif p.dim() >= 2 and top != "T":
                dec.append(p)
            else:
                nod.append(p)
        return wide, dec, nod

    def _lin(self, lin, x):
        if x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return lin(x).float()
        return lin(x.float())

    @staticmethod
    def _ln(x):
        return F.layer_norm(x, (x.shape[-1],))

    def forward(self, ids, lp, root, E, H=None):
        """-> (S [B, D, NS, K], none [B, D, NS])."""
        K, NS, ROOT, D = self.K, self.nslot, self.root, self.D
        B = ids.shape[0]
        dev = lp.device
        lp = lp.float()
        ec = rms(E[ids])  # [B, D, K, d]
        if self.training and self.drop > 0:
            ec = F.dropout(ec, self.drop)
        mass = torch.logsumexp(lp, -1)
        none0 = torch.log(torch.clamp(-torch.expm1(torch.clamp(mass, max=0.0)), min=NONE_FLOOR))
        lp_prev = torch.cat([torch.zeros_like(lp[:, :1]), lp[:, :-1]], 1)
        depth_oh = torch.eye(D, device=dev).expand(B, D, D)
        ctx = torch.cat([lp, lp_prev, none0[..., None], depth_oh], -1)
        pad = torch.full_like(ids[:, :1], -1)
        nxt = torch.cat([ids[:, 1:], pad.expand(B, 1, K)], 1)
        prv = torch.cat([pad.expand(B, 1, K), ids[:, :-1]], 1)
        cf = torch.cat([rank_onehot(ids, nxt, K), rank_onehot(ids, prv, K)], -1)
        if self.use_h:
            hp = self._ln(self._lin(self.Wh, rms(H)))
            if self.training and self.drop_h > 0:
                hp = F.dropout(hp, self.drop_h)
            hm = self.Wm(hp)
        ptok = torch.full((B, D, NS), -1, dtype=ids.dtype, device=dev)
        ptok[:, 0, :] = root[:, None]
        ptok[:, 1:, :K] = ids[:, :-1]
        ptok[:, 1:, ROOT] = root[:, None]
        slot_oh = torch.eye(NS, device=dev).expand(B, D, NS, NS)
        plp = torch.zeros(B, D, NS, device=dev)
        plp[:, 1:, :K] = lp[:, :-1, :]
        p_in_row = rank_onehot(ptok, ids, K)
        parts = [ctx[:, :, None, :].expand(B, D, NS, ctx.shape[-1]), slot_oh, plp[..., None], p_in_row]
        if self.use_h:
            parts.append(hm[:, :, None, :].expand(B, D, NS, hm.shape[-1]))
        feats = torch.cat(parts, -1)
        o = self.mlp(feats)
        bias_c, bias_none, t = o[..., :K], o[..., K], o[..., K + 1]
        temp = torch.exp(self.log_a[None, :, None] + t)
        z = temp[..., None] * lp[:, :, None, :] + bias_c + self.T[None]
        z = z + self._lin(self.w, ec)[..., 0][:, :, None, :] + self.q(cf)[..., 0][:, :, None, :]
        z = z + self.eq[None, :, None, None] * (ptok[..., None] == ids[:, :, None, :]).float()
        v = self._lin(self.Wv, ec)  # [B, D, K, r]
        uc = self._ln(self._lin(self.Wu, ec))
        ur = self._ln(self._lin(self.Wu, rms(E[root])))
        U = ur[:, None, None, :].expand(B, D, NS, ur.shape[-1]).clone()
        U[:, 1:, :K, :] = uc[:, :-1]
        if self.use_h:
            Q = (
                U * self.g[None, :, None, :]
                + U * self.M(hp)[:, :, None, :]
                + (self.gh[None] * hp)[:, :, None, :]
            )
        else:
            Q = U * self.g[None, :, None, :]
        z = z + torch.einsum("bjsr,bjcr->bjsc", Q, v) / math.sqrt(self.r)
        zn = none0[:, :, None] + self.bn[None, :, None] + bias_none
        full = torch.log_softmax(torch.cat([z, zn[..., None]], -1), -1)
        return full[..., :K], full[..., K]


def node_loss(S, none, nd_row, nd_slot, nd_q, nd_w):
    """Path-probability-weighted listwise CE (= KL + const) of S[row, slot, :] + none against the verifier target at
    every served node. -> (weighted CE, weighted KL, total weight)."""
    B = S.shape[0]
    full = torch.cat([S, none[..., None]], -1)
    ok = nd_row >= 0
    j = torch.clamp(nd_row, min=0)
    s = torch.clamp(nd_slot, min=0)
    b = torch.arange(B, device=S.device)[:, None].expand_as(j)
    g = full[b, j, s]
    q = nd_q.float()
    ce = -(q * g).sum(-1)
    ent = torch.where(q > 0, q * torch.log(torch.clamp(q, min=1e-30)), torch.zeros_like(q)).sum(-1)
    w = nd_w.float() * ok.float()
    tw = torch.clamp(w.sum(), min=1e-12)
    return (ce * w).sum() / tw, ((ce + ent) * w).sum() / tw, float(w.sum())
