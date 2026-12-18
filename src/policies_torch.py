"""Batched torch (GPU) implementation of the shot-allocation policies in policies.py.

Same rules and weights as the numpy engine; a leading batch dimension B holds
independent simulations (here: budget knobs q x measurement repetitions), so one call
replaces B calls of policies.run_policy. Edge lists, static edge weights and the
compatibility matrix come from the numpy NeighborGraph, so both engines share the graph
preprocessing. Computation is in float64 to match the numpy engine.
"""
from __future__ import annotations

from typing import Dict, Tuple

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
        self._edges: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._static: Dict[Tuple, torch.Tensor] = {}
        self._compat: Dict[Tuple, torch.Tensor] = {}

    def edges(self, pol: Policy):
        key = (pol.graph, bool(pol.rewire))
        if key not in self._edges:
            rows, cols = self.g.edges(*key)
            self._edges[key] = (torch.as_tensor(rows, device=self.dev), torch.as_tensor(cols, device=self.dev))
        return self._edges[key]

    def static_weight(self, pol: Policy) -> torch.Tensor:
        key = (pol.weights, pol.graph, bool(pol.rewire))
        if key not in self._static:
            self._static[key] = torch.as_tensor(self.g.static_weight(*key), dtype=DTYPE, device=self.dev)
        return self._static[key]

    def compat(self, pol: Policy) -> torch.Tensor:
        key = (pol.graph, bool(pol.rewire))
        if key not in self._compat:
            self._compat[key] = torch.as_tensor(self.g.compat(*key), dtype=DTYPE, device=self.dev)
        return self._compat[key]

    def edge_weights(self, pol: Policy, est: torch.Tensor):
        rows, cols = self.edges(pol)
        pool = self.pool
        src = torch.where(pool[None, :, None], est, torch.zeros_like(est))
        w = (self.static_weight(pol) * pool[cols]).expand(est.shape[0], -1)
        return rows, cols, w, src

    def mix(self, pol: Policy, est: torch.Tensor):
        """Batched NeighborGraph.mix: est (B, N, C) -> Q (B, N, C), wsum (B, N)."""
        rows, cols, w, src = self.edge_weights(pol, est)
        B = est.shape[0]
        wsum = torch.zeros((B, self.N), dtype=DTYPE, device=self.dev).index_add_(1, rows, w)
        Q = torch.zeros((B, self.N, self.C), dtype=DTYPE, device=self.dev)
        Q.index_add_(1, rows, w[..., None] * src[:, cols])
        has = wsum > 1e-12
        Q = torch.where(has[..., None], Q / wsum.clamp_min(1e-300)[..., None], Q)
        return Q, wsum

    def evidence(self, pol: Policy, est: torch.Tensor) -> torch.Tensor:
        Q, wsum = self.mix(pol, est)
        top = est.argmax(-1)
        q_top = Q.gather(-1, top[..., None]).squeeze(-1)
        rival = Q.scatter(-1, top[..., None], float("-inf")).max(-1).values
        return torch.where(wsum > 1e-12, q_top - rival, torch.zeros_like(q_top))

    def compat_posterior(self, pol: Policy, est: torch.Tensor) -> torch.Tensor:
        rows, cols, w, src = self.edge_weights(pol, est)
        B = est.shape[0]
        ll = torch.log((src[:, cols] @ self.compat(pol).T).clamp_min(1e-12))
        wsum = torch.zeros((B, self.N), dtype=DTYPE, device=self.dev).index_add_(1, rows, w)
        L = torch.zeros((B, self.N, self.C), dtype=DTYPE, device=self.dev).index_add_(1, rows, w[..., None] * ll)
        has = wsum > 1e-12
        if pol.agg == "mean":
            L = L / wsum.clamp_min(1e-300)[..., None]
        L = torch.where(has[..., None], L, torch.zeros_like(L))
        return torch.softmax(torch.log(est.clamp_min(1e-4)) + pol.lam * L, dim=-1)


def stop_decision(pol: Policy, tg: TorchNeighborGraph, est: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Batched policies.stop_decision; delta has shape (B,)."""
    m = margin(est)
    d = delta[:, None]
    if pol.rule == "as":
        return m > d
    if pol.rule == "evidence":
        return m + pol.lam * tg.evidence(pol, est) > d
    if pol.rule == "compat_own":
        f = tg.compat_posterior(pol, est)
        return (margin(f) > d) & (f.argmax(-1) == est.argmax(-1))
    raise ValueError(f"Rule {pol.rule} has no stopping decision")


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
            dec = stop_decision(pol, tg, gather(stage_of), deltas[:, k])
            stop = torch.where(active & dec, k, stop)
    return gather(stop.clamp_min(0)), torch.where(pool, stop, -1)
