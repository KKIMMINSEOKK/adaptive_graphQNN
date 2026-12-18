"""Shot-allocation policies: the adaptive-shot rule (AS) and neighbor-aware variants.

A policy decides, after each cumulative stage, which still-active nodes stop. All
nodes of the measurement pool (every non-training node) are measured synchronously:
at stage k every active node has k+1 stages of counts, and a stopped node keeps its
estimate from the stage where it stopped. Neighbor-aware rules read the CURRENT
finite-shot estimates of the neighbors, never analytic probabilities. Every rule
predicts with the node's own estimate; neighbors only change when it stops.

Stopping rules (delta = validation-calibrated margin threshold of the current stage,
m = own top-1 minus top-2 probability, top = own argmax):
  fixed      : every node gets the same stage
  as         : m > delta                                   (multiclass AS)
  evidence   : m + lam * s > delta, s = Q[top] - max_{c != top} Q[c],
               Q = weighted mean of the neighbors' current estimates
  compat_own : control that models heterophily with a class-compatibility matrix H
               (estimated on train + val nodes from the neighbors' analytic predictions,
               shrunk towards the class-independent marginal). Neighbor j contributes
               l_j(c) = log sum_c' H[c, c'] p_hat_j(c'); L = weighted mean (agg="mean")
               or sum (agg="sum") of l_j. Stop when the posterior
               f = softmax(log p_hat_i + lam * L) has margin(f) > delta and argmax f == top.

Neighbor sets (Policy.graph):
  "g"                    : 1-hop graph neighbors
  "<space><metric>knn<k>": the k nearest nodes; space "" = PQC input angles of the
                           measured model, "f" = raw node features, "m" = PQC angles of a
                           graph-free MLP + VQC model; metric "" = cosine, "l2", "l1"
  rewire=True            : control, every neighbor replaced by a random node (count kept)

Static neighbor weights (Policy.weights):
  uni : 1 (the method)
  gcn : 1 / sqrt((d_i + 1)(d_j + 1))                          (control)
  rbf : exp(-||theta_i - theta_j||^2 / h^2), h^2 = median squared edge distance (control)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp

from .shot_sim import ShotContext, margin

KAPPA = 10.0  # shrinkage strength of the compatibility estimate (pseudo-observations per class)
RULES = ("fixed", "as", "evidence", "compat_own")


@dataclass(frozen=True)
class Policy:
    rule: str
    weights: str = "uni"
    lam: float = 0.0
    fixed_stage: int = -1
    rewire: bool = False
    agg: str = "mean"       # compat_own aggregation of the neighbor log-likelihoods: mean | sum
    graph: str = "g"        # neighbor set, see the module docstring

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"Unknown rule: {self.rule}")

    @classmethod
    def from_dict(cls, d: Dict) -> "Policy":
        """Policy from a config/policies/*.json entry ("name" is derived and ignored)."""
        known = {f.name for f in fields(cls)}
        extra = set(d) - known - {"name"}
        if extra:
            raise ValueError(f"Unknown policy fields: {sorted(extra)}")
        return cls(**{k: v for k, v in d.items() if k in known})

    @property
    def name(self) -> str:
        if self.rule == "fixed":
            return f"fixed[{self.fixed_stage}]"
        if self.rule == "as":
            return "as"
        base = f"{self.rule}|{self.weights}" + (f"|lam={self.lam:g}" if self.lam else "")
        if self.agg != "mean":
            base += f"+{self.agg}"
        if self.graph != "g":
            base += f"+{self.graph}"
        if self.rewire:
            base += "+rewired"
        return base

    def as_dict(self) -> Dict:
        return {**asdict(self), "name": self.name}


def knn_edges(vecs: np.ndarray, k: int, metric: str = "cos") -> Tuple[np.ndarray, np.ndarray]:
    """Directed edges i <- j for the k nearest nodes j != i.

    metric "cos": largest cosine similarity; "l2" / "l1": smallest Euclidean / L1 distance.
    """
    v = np.asarray(vecs, dtype=np.float64)
    if metric == "cos":
        v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
    N = len(v)
    chunk = 256 if metric == "l1" else 2048
    sq = (v ** 2).sum(1)
    rows, cols = [], []
    for lo in range(0, N, chunk):
        blk = v[lo:lo + chunk]
        if metric == "cos":
            score = blk @ v.T                                   # higher = closer
        elif metric == "l2":
            score = -(sq[lo:lo + chunk, None] - 2.0 * blk @ v.T + sq[None])
        elif metric == "l1":
            score = -np.abs(blk[:, None, :].astype(np.float32) - v[None].astype(np.float32)).sum(-1)
        else:
            raise ValueError(f"Unknown kNN metric: {metric!r}")
        score[np.arange(score.shape[0]), np.arange(lo, lo + score.shape[0])] = -np.inf
        nb = np.argpartition(-score, k, axis=1)[:, :k]
        rows.append(np.repeat(np.arange(lo, lo + score.shape[0]), k))
        cols.append(nb.ravel())
    return np.concatenate(rows), np.concatenate(cols)


class NeighborGraph:
    """Edge lists (i <- j) and static edge weights of the neighbor sets, cached."""

    def __init__(self, ctx: ShotContext, stages: List[int]) -> None:
        self.ctx = ctx
        self.N = len(ctx.y)
        self.C = ctx.n_classes
        self.stages = np.asarray(stages, dtype=np.float64)
        src, dst = ctx.edge_index
        keep = src != dst
        A = sp.coo_matrix((np.ones(int(keep.sum())), (dst[keep], src[keep])), shape=(self.N, self.N)).tocsr()
        A.data[:] = 1.0
        self.A1 = A
        self.deg = np.asarray(A.sum(axis=1)).ravel()
        self._edges: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
        self._static: Dict[Tuple, np.ndarray] = {}
        self._compat: Dict[Tuple, np.ndarray] = {}

    def knn_space(self, space: str) -> np.ndarray:
        """Vectors for kNN neighbor sets: "" PQC angles of the model being measured,
        "f" raw node features, "m" PQC angles of a graph-free MLP encoder (ctx.alt_angles)."""
        if space == "":
            return self.ctx.angles
        if space == "f":
            return self.ctx.x
        if space == "m":
            if self.ctx.alt_angles is None:
                raise ValueError("mknn needs ctx.alt_angles (neighbor_study.mlp_model_dir)")
            return self.ctx.alt_angles
        raise ValueError(f"Unknown kNN space: {space!r}")

    def edges(self, graph: str = "g", rewire: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        key = (graph, bool(rewire))
        if key not in self._edges:
            if rewire:
                # Every node keeps its number of neighbors, but each neighbor is replaced
                # by a random other node (fixed permutation of the edge sources).
                rows, cols = self.edges(graph)
                cols = np.random.default_rng(12346).permutation(cols)
                same = cols == rows
                cols[same] = (cols[same] + 1) % self.N
            elif graph == "g":
                coo = self.A1.tocoo()
                rows, cols = coo.row.astype(np.int64), coo.col.astype(np.int64)
            else:
                space, k = graph.split("knn")
                metric = space[-2:] if space[-2:] in ("l1", "l2") else "cos"
                if metric != "cos":
                    space = space[:-2]
                rows, cols = knn_edges(self.knn_space(space), int(k), metric)
            self._edges[key] = (rows, cols)
        return self._edges[key]

    def static_weight(self, scheme: str, graph: str = "g", rewire: bool = False) -> np.ndarray:
        key = (scheme, graph, bool(rewire))
        if key not in self._static:
            rows, cols = self.edges(graph, rewire)
            if scheme == "uni":
                w = np.ones(len(rows))
            elif scheme == "gcn":
                w = 1.0 / np.sqrt((self.deg[rows] + 1) * (self.deg[cols] + 1))
            elif scheme == "rbf":
                d2 = ((self.ctx.angles[rows] - self.ctx.angles[cols]) ** 2).sum(1)
                h2 = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
                w = np.exp(-d2 / h2)
            else:
                raise ValueError(f"Unknown weight scheme: {scheme}")
            self._static[key] = w
        return self._static[key]

    def compat(self, graph: str = "g", rewire: bool = False) -> np.ndarray:
        """Class-compatibility matrix H[c, c'] = P(measured neighbor's analytic prediction c' |
        own class c), estimated on labeled centers (train + val) and shrunk towards the
        class-independent marginal with strength KAPPA."""
        key = (graph, bool(rewire))
        if key not in self._compat:
            rows, cols = self.edges(graph, rewire)
            ctx = self.ctx
            centers = np.zeros(self.N, dtype=bool)
            centers[ctx.idx["train"]] = True
            centers[ctx.idx["val"]] = True
            sel = centers[rows] & ctx.pool[cols]
            cnt = np.zeros((self.C, self.C))
            np.add.at(cnt, ctx.y[rows[sel]], ctx.p_analytic[cols[sel]])
            marg = cnt.sum(0) + 1.0
            marg /= marg.sum()
            self._compat[key] = (cnt + KAPPA * marg) / (cnt.sum(1, keepdims=True) + KAPPA)
        return self._compat[key]

    def edge_weights(self, pol: Policy, est: np.ndarray):
        """(rows, cols, w, src): edge weights (0 for unmeasured, i.e. training, neighbors)
        and per-node neighbor values (current estimate of measured nodes, else 0)."""
        rows, cols = self.edges(pol.graph, pol.rewire)
        pool = self.ctx.pool
        w = self.static_weight(pol.weights, pol.graph, pol.rewire) * pool[cols]
        src = np.where(pool[:, None], est, 0.0)
        return rows, cols, w, src

    def mix(self, pol: Policy, est: np.ndarray):
        """Weighted mean Q (N, C) of the measured neighbors' estimates and the total
        edge weight per node (0 = no measured neighbor)."""
        rows, cols, w, src = self.edge_weights(pol, est)
        wsum = np.bincount(rows, weights=w, minlength=self.N)
        Q = np.stack([np.bincount(rows, weights=w * src[cols, c], minlength=self.N) for c in range(self.C)], 1)
        has = wsum > 1e-12
        Q[has] /= wsum[has, None]
        return Q, wsum

    def evidence(self, pol: Policy, est: np.ndarray) -> np.ndarray:
        Q, wsum = self.mix(pol, est)
        top = est.argmax(1)
        q_top = Q[np.arange(self.N), top]
        Qr = Q.copy()
        Qr[np.arange(self.N), top] = -np.inf
        s = q_top - Qr.max(axis=1)
        return np.where(wsum > 1e-12, s, 0.0)

    def compat_loglik(self, pol: Policy, est: np.ndarray) -> np.ndarray:
        """L (N, C): aggregated neighbor log-likelihood of each own class (0 without neighbors)."""
        rows, cols, w, src = self.edge_weights(pol, est)
        H = self.compat(pol.graph, pol.rewire)
        ll = np.log(np.clip(src[cols] @ H.T, 1e-12, None))     # (E, C); 0-weight edges stay finite
        wsum = np.bincount(rows, weights=w, minlength=self.N)
        L = np.stack([np.bincount(rows, weights=w * ll[:, c], minlength=self.N) for c in range(self.C)], 1)
        has = wsum > 1e-12
        if pol.agg == "mean":
            L[has] /= wsum[has, None]
        L[~has] = 0.0
        return L

    def compat_posterior(self, pol: Policy, est: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(est, 1e-4, None)) + pol.lam * self.compat_loglik(pol, est)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def stop_decision(pol: Policy, g: NeighborGraph, est: np.ndarray, delta: float) -> np.ndarray:
    m = margin(est)
    if pol.rule == "as":
        return m > delta
    if pol.rule == "evidence":
        return m + pol.lam * g.evidence(pol, est) > delta
    if pol.rule == "compat_own":
        f = g.compat_posterior(pol, est)
        return (margin(f) > delta) & (f.argmax(1) == est.argmax(1))
    raise ValueError(f"Rule {pol.rule} has no stopping decision")


def run_policy(pol: Policy, g: NeighborGraph, P: np.ndarray, deltas: np.ndarray | None):
    """Simulate one policy on one repetition.

    P: (K, N, C) stage estimates. Returns (final probabilities (N, C), stop stage
    index (N,), -1 for nodes outside the pool).
    """
    K, N, _ = P.shape
    pool = g.ctx.pool
    ar = np.arange(N)
    stop = np.where(pool, -1, -2)
    if pol.rule == "fixed":
        stop[pool] = pol.fixed_stage
    else:
        for k in range(K):
            active = stop == -1
            if k == K - 1:
                stop[active] = k
                break
            stage_of = np.where(stop >= 0, stop, k)
            est = P[stage_of, ar]
            stop[active & stop_decision(pol, g, est, float(deltas[k]))] = k
    final = P[np.maximum(stop, 0), ar].astype(np.float64)
    return final, np.where(pool, stop, -1)
