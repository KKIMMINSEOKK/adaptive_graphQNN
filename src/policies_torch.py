"""Batched torch (GPU) implementation of the shot-allocation policies in policies.py.

Same rules and weights as the numpy engine; a leading batch dimension B holds
independent simulations (here: budget knobs q x measurement repetitions), so
one call replaces B calls of policies.run_policy. Edge lists and static edge
weights come from the numpy NeighborGraph, so both engines share the graph
preprocessing. Computation is in float64 to match the numpy engine.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

import numpy as np
import torch

from .policies import NeighborGraph, Policy

DTYPE = torch.float64


def margin(p: torch.Tensor) -> torch.Tensor:
    top2 = torch.topk(p, 2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


class TorchNeighborGraph:
    def __init__(self, g: NeighborGraph, device: torch.device) -> None:
        self.g, self.dev = g, device
        self.N, self.C = g.N, g.C
        self.pool = torch.as_tensor(g.ctx.pool, device=device)
        self.labels_onehot = torch.as_tensor(g.labels_onehot, dtype=DTYPE, device=device)
        self.y = torch.as_tensor(g.ctx.y, device=device)
        self.stages = torch.as_tensor(g.stages, dtype=DTYPE, device=device)
        self.deg = torch.as_tensor(g.deg, dtype=DTYPE, device=device)
        self._edges: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._static: Dict[Tuple, torch.Tensor] = {}
        self._compat: Dict[Tuple, torch.Tensor] = {}

    def edges(self, hops: int, rewire: float, graph: str = "g"):
        key = (hops, float(rewire), graph)
        if key not in self._edges:
            rows, cols, _ = self.g.edges(hops, rewire, graph)
            self._edges[key] = (torch.as_tensor(rows, device=self.dev), torch.as_tensor(cols, device=self.dev))
        return self._edges[key]

    def static_weight(self, hops: int, scheme: str, rewire: float, graph: str = "g") -> torch.Tensor:
        key = (hops, float(rewire), scheme, graph)
        if key not in self._static:
            w = self.g.static_weight(hops, scheme, rewire, graph)
            self._static[key] = torch.as_tensor(w, dtype=DTYPE, device=self.dev)
        return self._static[key]

    def edge_compat(self, pol: Policy) -> torch.Tensor:
        """Per-edge compatibility matrix (E, C, C') of NeighborGraph.compat."""
        key = (pol.hops, float(pol.rewire), pol.graph)
        if key not in self._compat:
            M = self.g.compat(*key)
            _, cols, _ = self.g.edges(*key)
            et = self.g.edge_types(*key)
            s_lab = (~self.g.ctx.pool[cols]).astype(np.int64)
            self._compat[key] = torch.as_tensor(M[et, s_lab], dtype=DTYPE, device=self.dev)
        return self._compat[key]

    def edge_weights(self, pol: Policy, est: torch.Tensor, stage_of: torch.Tensor):
        rows, cols = self.edges(pol.hops, pol.rewire, pol.graph)
        static, *dyn = pol.weights.split("*")
        pool = self.pool
        B = est.shape[0]
        src = torch.where(pool[None, :, None], est, self.labels_onehot if pol.labels else torch.zeros_like(est))
        valid = pool[cols] | (pol.labels & ~pool[cols])
        w = (self.static_weight(pol.hops, static, pol.rewire, pol.graph) * valid).expand(B, -1)
        for d in dyn:
            if d == "conf":
                w = w * torch.where(pool[cols], margin(src[:, cols]), torch.ones((), dtype=DTYPE, device=self.dev))
            elif d == "shots":
                frac = self.stages[stage_of[:, cols].clamp_min(0)] / self.stages[-1]
                w = w * torch.where(pool[cols], frac, torch.ones((), dtype=DTYPE, device=self.dev))
            elif d == "bhat":
                w = w * torch.sqrt((est[:, rows] * src[:, cols]).clamp_min(0.0)).sum(-1)
            else:
                raise ValueError(f"Unknown dynamic weight: {d}")
        return rows, cols, w, src

    def mix(self, pol: Policy, est: torch.Tensor, stage_of: torch.Tensor, src_vals: torch.Tensor | None = None):
        """Batched NeighborGraph.mix: est (B, N, C) -> Q (B, N, C'), wsum (B, N)."""
        rows, cols, w, src = self.edge_weights(pol, est, stage_of)
        B = est.shape[0]
        vals = src if src_vals is None else src_vals
        wsum = torch.zeros((B, self.N), dtype=DTYPE, device=self.dev).index_add_(1, rows, w)
        Q = torch.zeros((B, self.N, vals.shape[-1]), dtype=DTYPE, device=self.dev)
        Q.index_add_(1, rows, w[..., None] * vals[:, cols])
        has = wsum > 1e-12
        Q = torch.where(has[..., None], Q / (wsum + (1.0 if pol.agg == "shrink" else 0.0)).clamp_min(1e-300)[..., None], Q)
        return Q, wsum

    def compat_loglik(self, pol: Policy, est: torch.Tensor, stage_of: torch.Tensor):
        rows, cols, w, src = self.edge_weights(pol, est, stage_of)
        Me = self.edge_compat(pol)
        B = est.shape[0]
        ll = torch.log(torch.einsum("ecd,bed->bec", Me, src[:, cols]).clamp_min(1e-12))
        wsum = torch.zeros((B, self.N), dtype=DTYPE, device=self.dev).index_add_(1, rows, w)
        L = torch.zeros((B, self.N, self.C), dtype=DTYPE, device=self.dev).index_add_(1, rows, w[..., None] * ll)
        has = wsum > 1e-12
        if pol.agg == "mean":
            L = L / wsum.clamp_min(1e-300)[..., None]
        L = torch.where(has[..., None], L, torch.zeros_like(L))
        return L, has

    def fuse(self, pol: Policy, est: torch.Tensor, stage_of: torch.Tensor) -> torch.Tensor:
        if pol.fuse == "cpoe":
            L, _ = self.compat_loglik(pol, est, stage_of)
            return torch.softmax(torch.log(est.clamp_min(1e-4)) + pol.lam * L, dim=-1)
        if pol.fuse == "lin":
            Q, wsum = self.mix(pol, est, stage_of)
            return torch.where((wsum > 1e-12)[..., None], (1 - pol.lam) * est + pol.lam * Q, est)
        if pol.fuse == "poe":
            src = torch.where(self.pool[None, :, None], est, self.labels_onehot)
            L, _ = self.mix(pol, est, stage_of, src_vals=torch.log(src.clamp_min(1e-4)))
            z = torch.log(est.clamp_min(1e-4)) + pol.lam * L
            return torch.softmax(z, dim=-1)
        return est

    def agreement(self, pol: Policy, est: torch.Tensor, stage_of: torch.Tensor):
        top = est.argmax(-1)
        cls = torch.where(self.pool[None], top, self.y[None])
        votes = torch.nn.functional.one_hot(cls, self.C).to(DTYPE)
        V, wsum = self.mix(pol, est, stage_of, src_vals=votes)
        has = wsum > 1e-12
        a = torch.where(has, V.gather(-1, top[..., None]).squeeze(-1), torch.full_like(wsum, 0.5))
        return a, has

    def evidence(self, pol: Policy, est: torch.Tensor, stage_of: torch.Tensor) -> torch.Tensor:
        Q, wsum = self.mix(pol, est, stage_of)
        top = est.argmax(-1)
        q_top = Q.gather(-1, top[..., None]).squeeze(-1)
        rival = Q.scatter(-1, top[..., None], float("-inf")).max(-1).values
        return torch.where(wsum > 1e-12, q_top - rival, torch.zeros_like(q_top))


def stop_decision(pol: Policy, tg: TorchNeighborGraph, est: torch.Tensor, stage_of: torch.Tensor,
                  delta: torch.Tensor) -> torch.Tensor:
    """Batched policies.stop_decision; delta has shape (B,)."""
    m = margin(est)
    d = delta[:, None]
    r = pol.rule
    if r == "as":
        return m > d
    if r == "degree":
        med = float(np.median(tg.g.deg))
        f = (((med + 1) / (tg.deg + 1)) ** pol.alpha).clamp(0.5, 2.0)
        return m > d * f[None]
    if r in ("agree_scale", "agree_gate", "agree_strict"):
        a, has = tg.agreement(pol, est, stage_of)
        if r == "agree_scale":
            return m > d * torch.exp(-pol.alpha * (2 * a - 1))
        agree = a >= pol.tau - 1e-9  # same tolerance as policies.stop_decision
        if r == "agree_gate":
            return (m > d) | (agree & has & (m > pol.beta * d))
        return ((m > d) & (agree | ~has)) | (m > pol.beta * d)
    if r == "evidence":
        return m + pol.lam * tg.evidence(pol, est, stage_of) > d
    if r == "compat":
        L, _ = tg.compat_loglik(pol, est, stage_of)
        top = est.argmax(-1)
        l_top = L.gather(-1, top[..., None]).squeeze(-1)
        rival = L.scatter(-1, top[..., None], float("-inf")).max(-1).values
        return m + pol.lam * torch.tanh((l_top - rival) / 2) > d
    if r == "compat_own":
        f = tg.fuse(replace(pol, fuse="cpoe"), est, stage_of)
        return (margin(f) > d) & (f.argmax(-1) == est.argmax(-1))
    if r in ("fuse", "fuse_own"):
        f = tg.fuse(pol if r == "fuse" else replace(pol, fuse="lin"), est, stage_of)
        ok = margin(f) > d
        if r == "fuse_own":
            ok = ok & (f.argmax(-1) == est.argmax(-1))
        return ok
    raise ValueError(f"Unknown rule: {r}")


def run_policy_batch(pol: Policy, tg: TorchNeighborGraph, P: torch.Tensor, deltas: torch.Tensor | None):
    """Batched policies.run_policy.

    P: (B, K, N, C) stage estimates; deltas: (B, K-1) or None for fixed policies.
    Returns final probabilities (B, N, C) and stop stage index (B, N), -1 outside the pool.
    """
    B, K, N, C = P.shape
    pool = tg.pool[None].expand(B, N)
    stop = torch.where(pool, -1, -2)

    def gather(stage_of: torch.Tensor) -> torch.Tensor:
        idx = stage_of.clamp_min(0)[:, None, :, None].expand(B, 1, N, C)
        return P.gather(1, idx).squeeze(1)

    if pol.rule == "fixed":
        stop = torch.where(pool, pol.fixed_stage, stop)
    else:
        for k in range(K):
            active = stop == -1
            if k == K - 1:
                stop = torch.where(active, k, stop)
                break
            stage_of = torch.where(stop >= 0, stop, k)
            dec = stop_decision(pol, tg, gather(stage_of), stage_of, deltas[:, k])
            stop = torch.where(active & dec, k, stop)
    stop_out = torch.where(pool, stop, -1)
    est = gather(stop.clamp_min(0))
    final = tg.fuse(pol, est, stop_out) if pol.fuse != "none" else est
    return final, stop_out
