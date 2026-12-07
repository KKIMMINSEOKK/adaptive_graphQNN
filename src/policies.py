"""Shot-allocation policies: repository adaptive-shot and neighbor-aware variants.

A policy decides, after each cumulative stage, which still-active nodes stop.
All nodes in the inference pool are measured synchronously: at stage k every
active node has k+1 stages of counts, stopped nodes keep their final estimate.
Neighbor-aware rules read the CURRENT finite-shot estimates of graph neighbors
(never analytic probabilities); optionally training-node labels act as
unmeasured one-hot neighbors (transductive setting).

Stopping rules (delta = validation-calibrated margin at the current stage, m =
own top-1/top-2 margin, top = own argmax):
  fixed        : every node gets the same stage
  as           : m > delta                                       (repository rule)
  degree       : m > delta * clip(((d_med+1)/(d+1))^alpha, .5, 2) (structure only)
  agree_scale  : m > delta * exp(-alpha * (2a - 1)), a = weighted share of
                 neighbors whose argmax equals top (0.5 if no neighbors)
  agree_gate   : m > delta  or  (a >= tau and m > beta * delta)   (early exit)
  agree_strict : (m > delta and (a >= tau or no neighbors))  or  m > beta * delta
  evidence     : m + lam * s > delta, s = neighbor-mixture margin of top vs best rival
  fuse         : margin(fused) > delta, fused = own estimate combined with neighbors
  fuse_own     : like fuse but also requires argmax(fused) == top; prediction is own
  compat       : m + lam * tanh(s / 2) > delta, s = L(top) - max_{c != top} L(c), the
                 neighbor log-likelihood ratio under a class-compatibility matrix
  compat_own   : margin(softmax(log p_i + lam * L)) > delta and its argmax == top;
                 prediction is own

Class compatibility (heterophily-aware neighbor evidence): M_t[c, c'] = expected
observation c' of a neighbor (edge type t: 1-hop, 2-hop, kNN) of a node of class
c, estimated on labeled centers (train + val) from the neighbors' analytic
predictions (measured neighbors) or labels (training neighbors), shrunk towards
the class-independent observation distribution (strength KAPPA). Neighbor j
contributes l_j(c) = log sum_c' M_t[c, c'] obs_j(c'); L = sum_j w_ij l_j
(agg="sum") or its weighted mean (agg="mean"). Homophily -> M near diagonal
(evidence-like); uninformative neighbors -> L constant over classes -> AS.

Final prediction: own estimate (fuse="none") or a neighbor fusion
  lin : (1 - lam) * p_i + lam * Q_i,  Q_i = weighted mean of neighbor estimates
  poe : softmax(log p_i + lam * sum_j w_ij log p_j)   (product of experts)
  cpoe: softmax(log p_i + lam * L_i)   (compatibility posterior)

Neighbor sets (graph): "g" graph neighbors (hops 1 or 2), "knn<k>" the k nearest
nodes by cosine of PQC input angles, "g+knn<k>" both. Ablations of the kNN space:
"fknn<k>" raw node features, "mknn<k>" PQC angles of a graph-free MLP encoder.
Distance instead of cosine: suffix l2 (Euclidean) or l1 on the space, e.g. "l2knn<k>"
(PQC angles), "fl2knn<k>" (raw features), "ml2knn<k>" (MLP-encoder angles).

Neighbor weights "static[*dynamic...]":
  static : uni | gcn (1/sqrt((d_i+1)(d_j+1))) | feat (cosine of input features)
           | emb (positive cosine of PQC input angles)
           | rbf (exp(-||theta_i - theta_j||^2 / h^2), h^2 = median squared edge distance)
  dynamic: conf (neighbor margin) | shots (neighbor shots / max) | bhat
           (Bhattacharyya similarity between own and neighbor estimates)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp

from .shot_sim import ShotContext, margin


@dataclass(frozen=True)
class Policy:
    rule: str
    weights: str = "uni"
    alpha: float = 0.0
    beta: float = 0.0
    tau: float = 0.0
    lam: float = 0.0
    fuse: str = "none"
    labels: bool = False
    hops: int = 1
    fixed_stage: int = -1
    # control: share of neighbor slots replaced by random nodes (in-degree kept);
    # True == 1.0 (all neighbors), the original rewired control
    rewire: float = 0.0
    agg: str = "mean"       # compat aggregation: mean | sum; evidence: mean | shrink (divide by sum w + 1)
    graph: str = "g"        # neighbor set: g | knn<k> | g+knn<k>

    @property
    def name(self) -> str:
        if self.rule == "fixed":
            base = f"fixed[{self.fixed_stage}]"
        elif self.rule == "as":
            base = "as"
        else:
            parts = [self.rule, self.weights]
            for k in ("alpha", "beta", "tau", "lam"):
                v = getattr(self, k)
                if v:
                    parts.append(f"{k}={v:g}")
            base = "|".join(parts)
        if self.fuse != "none":
            base += f"+{self.fuse}({self.weights},lam={self.lam:g})"
        if self.labels:
            base += "+labels"
        if self.hops > 1:
            base += f"+hops{self.hops}"
        if self.agg != "mean":
            base += f"+{self.agg}"
        if self.graph != "g":
            base += f"+{self.graph}"
        if self.rewire:
            base += "+rewired" if float(self.rewire) >= 1.0 else f"+rewired{float(self.rewire):g}"
        return base

    @property
    def uses_neighbors(self) -> bool:
        return self.rule not in ("fixed", "as", "degree") or self.fuse != "none"

    def as_dict(self) -> Dict:
        return {**asdict(self), "name": self.name}


def _cosine_rows(a: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=1)
    n[n == 0] = 1.0
    return np.einsum("ij,ij->i", a[rows], a[cols]) / (n[rows] * n[cols])


KAPPA = 10.0  # shrinkage strength of the compatibility estimate (pseudo-observations per class)


def knn_edges(vecs: np.ndarray, k: int, metric: str = "cos") -> Tuple[np.ndarray, np.ndarray]:
    """Directed edges i <- j for the k nearest nodes j != i.

    metric "cos": largest cosine similarity; "l2" / "l1": smallest Euclidean / L1
    distance (the PQC output bound TV <= 0.5 * ||dtheta||_1 is in L1 of the angles).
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
    """Edge lists (i <- j) and static edge weights, cached per hop setting."""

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
        self.labels_onehot = np.eye(self.C)[ctx.y]
        self._edges: Dict[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._etype: Dict[Tuple, np.ndarray] = {}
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

    def edge_types(self, hops: int, rewire: float = 0.0, graph: str = "g") -> np.ndarray:
        """Edge type per edge of edges(...): 0 = 1-hop, 1 = 2-hop, 2 = kNN."""
        self.edges(hops, rewire, graph)
        return self._etype[(hops, float(rewire), graph)]

    def edges(self, hops: int, rewire: float = 0.0, graph: str = "g"):
        key = (hops, float(rewire), graph)
        if key not in self._edges and graph != "g" and not rewire:
            parts = []
            if graph.startswith("g+"):
                r, c, h = self.edges(hops, 0.0, "g")
                parts.append((r, c, h, self.edge_types(hops, 0.0, "g")))
            # "<space><metric>knn<k>": space "" (PQC angles) | f | m, metric "" (cosine) | l2 | l1
            space, k = graph.split("+")[-1].split("knn")
            metric = space[-2:] if space[-2:] in ("l1", "l2") else "cos"
            if metric != "cos":
                space = space[:-2]
            r, c = knn_edges(self.knn_space(space), int(k), metric)
            parts.append((r, c, np.ones(len(r)), np.full(len(r), 2)))
            self._edges[key] = tuple(np.concatenate([p[i] for p in parts]) for i in range(3))
            self._etype[key] = np.concatenate([p[3] for p in parts])
        if key not in self._edges and rewire:
            # Every node keeps its number of neighbors, but each neighbor is replaced
            # by a uniformly random other node (fixed permutation of edge sources).
            # A fraction < 1 permutes the sources of a random subset of edge slots.
            rows, cols, hop_w = self.edges(hops, 0.0, graph)
            self._etype[key] = self.edge_types(hops, 0.0, graph)
            if float(rewire) >= 1.0:
                rng = np.random.default_rng(12345 + hops)
                cols = rng.permutation(cols)
            else:
                rng = np.random.default_rng(12345 + hops + int(round(float(rewire) * 1000)))
                sel = np.nonzero(rng.random(len(cols)) < float(rewire))[0]
                cols = cols.copy()
                cols[sel] = cols[sel][rng.permutation(len(sel))]
            same = cols == rows
            cols[same] = (cols[same] + 1) % self.N
            self._edges[key] = (rows, cols, hop_w)
        if key not in self._edges:
            if hops == 1:
                coo = self.A1.tocoo()
                rows, cols, hop_w = coo.row, coo.col, np.ones(coo.nnz)
            else:
                A2 = (self.A1 @ self.A1).tocsr()
                A2.setdiag(0)
                A2 = A2 - A2.multiply(self.A1)
                A2.eliminate_zeros()
                c1, c2 = self.A1.tocoo(), A2.tocoo()
                rows = np.concatenate([c1.row, c2.row])
                cols = np.concatenate([c1.col, c2.col])
                hop_w = np.concatenate([np.ones(c1.nnz), np.full(c2.nnz, 0.5)])
            self._edges[key] = (rows.astype(np.int64), cols.astype(np.int64), hop_w)
            self._etype[key] = (hop_w < 1).astype(np.int64)
        return self._edges[key]

    def static_weight(self, hops: int, scheme: str, rewire: float = 0.0, graph: str = "g") -> np.ndarray:
        key = (hops, float(rewire), scheme, graph)
        if key not in self._static:
            rows, cols, hop_w = self.edges(hops, rewire, graph)
            if scheme == "uni":
                w = np.ones(len(rows))
            elif scheme == "gcn":
                w = 1.0 / np.sqrt((self.deg[rows] + 1) * (self.deg[cols] + 1))
            elif scheme == "feat":
                w = np.clip(_cosine_rows(self.ctx.x, rows, cols), 0.0, None)
            elif scheme.startswith("emb"):  # emb, emb<p>: positive cosine of the PQC angles, ^p sharpens the gate
                w = np.clip(_cosine_rows(self.ctx.angles, rows, cols), 0.0, None) ** float(scheme[3:] or 1)
            elif scheme == "rbf":  # Gaussian kernel of the PQC-angle distance, bandwidth = median edge distance
                d2 = ((self.ctx.angles[rows] - self.ctx.angles[cols]) ** 2).sum(1)
                h2 = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
                w = np.exp(-d2 / h2)
            else:
                raise ValueError(f"Unknown static weight scheme: {scheme}")
            self._static[key] = w * hop_w
        return self._static[key]

    def compat(self, hops: int, rewire: float = 0.0, graph: str = "g") -> np.ndarray:
        """Compatibility matrices M[t, s, c, c'] (t: edge type, s: 0 measured / 1 labeled neighbor)."""
        key = (hops, float(rewire), graph)
        if key not in self._compat:
            rows, cols, _ = self.edges(hops, rewire, graph)
            et = self.edge_types(hops, rewire, graph)
            ctx = self.ctx
            centers = np.zeros(self.N, dtype=bool)
            centers[ctx.idx["train"]] = True
            centers[ctx.idx["val"]] = True
            pool = ctx.pool
            obs = np.where(pool[:, None], ctx.p_analytic, self.labels_onehot)
            M = np.empty((3, 2, self.C, self.C))
            for t in range(3):
                for src in range(2):
                    sel = (et == t) & centers[rows] & (pool[cols] if src == 0 else ~pool[cols])
                    cnt = np.zeros((self.C, self.C))
                    np.add.at(cnt, ctx.y[rows[sel]], obs[cols[sel]])
                    marg = cnt.sum(0) + 1.0
                    marg /= marg.sum()
                    M[t, src] = (cnt + KAPPA * marg) / (cnt.sum(1, keepdims=True) + KAPPA)
            self._compat[key] = M
        return self._compat[key]

    def edge_weights(self, pol: Policy, est: np.ndarray, stage_of: np.ndarray):
        """(rows, cols, w, src): usable edges' weights and per-node source values."""
        rows, cols, _ = self.edges(pol.hops, pol.rewire, pol.graph)
        static, *dyn = pol.weights.split("*")
        w = self.static_weight(pol.hops, static, pol.rewire, pol.graph).copy()
        pool = self.ctx.pool
        src = np.where(pool[:, None], est, self.labels_onehot if pol.labels else 0.0)
        valid = pool[cols] | (pol.labels & ~pool[cols])
        w *= valid
        for d in dyn:
            if d == "conf":
                w *= np.where(pool[cols], margin(src[cols]), 1.0)
            elif d == "shots":
                w *= np.where(pool[cols], self.stages[np.maximum(stage_of[cols], 0)] / self.stages[-1], 1.0)
            elif d == "bhat":
                w *= np.sqrt(np.clip(est[rows] * src[cols], 0.0, None)).sum(axis=1)
            else:
                raise ValueError(f"Unknown dynamic weight: {d}")
        return rows, cols, w, src

    def mix(self, pol: Policy, est: np.ndarray, stage_of: np.ndarray, src_vals: np.ndarray | None = None):
        """Weighted neighbor aggregate of src_vals (default: neighbor estimates).

        Returns (Q, wsum): Q (N, C) and the total edge weight per node (0 = no
        usable neighbor). Measured pool nodes contribute their current estimate;
        training nodes contribute their one-hot label only if pol.labels.
        """
        rows, cols, w, src = self.edge_weights(pol, est, stage_of)
        vals = src if src_vals is None else src_vals
        wsum = np.bincount(rows, weights=w, minlength=self.N)
        Q = np.stack([np.bincount(rows, weights=w * vals[cols, c], minlength=self.N) for c in range(vals.shape[1])], 1)
        has = wsum > 1e-12
        # agg="shrink": a unit pseudo-weight on "no information", so the aggregate
        # fades out when the total (e.g. similarity) weight of the neighbors is small.
        Q[has] /= wsum[has, None] + (1.0 if pol.agg == "shrink" else 0.0)
        return Q, wsum

    def compat_loglik(self, pol: Policy, est: np.ndarray, stage_of: np.ndarray):
        """L (N, C): aggregated neighbor log-likelihood of each own class; has (N,)."""
        rows, cols, w, src = self.edge_weights(pol, est, stage_of)
        M = self.compat(pol.hops, pol.rewire, pol.graph)
        et = self.edge_types(pol.hops, pol.rewire, pol.graph)
        s_lab = (~self.ctx.pool[cols]).astype(np.int64)
        Me = M[et, s_lab]                                      # (E, C, C')
        ll = np.log(np.clip(np.einsum("ecd,ed->ec", Me, src[cols]), 1e-12, None))  # (E, C); 0-weight edges stay finite
        wsum = np.bincount(rows, weights=w, minlength=self.N)
        L = np.stack([np.bincount(rows, weights=w * ll[:, c], minlength=self.N) for c in range(self.C)], 1)
        has = wsum > 1e-12
        if pol.agg == "mean":
            L[has] /= wsum[has, None]
        L[~has] = 0.0
        return L, has

    def fuse(self, pol: Policy, est: np.ndarray, stage_of: np.ndarray) -> np.ndarray:
        if pol.fuse == "cpoe":
            L, _ = self.compat_loglik(pol, est, stage_of)
            z = np.log(np.clip(est, 1e-4, None)) + pol.lam * L
            z -= z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)
        if pol.fuse == "lin":
            Q, wsum = self.mix(pol, est, stage_of)
            out = est.copy()
            has = wsum > 1e-12
            out[has] = (1 - pol.lam) * est[has] + pol.lam * Q[has]
            return out
        if pol.fuse == "poe":
            pool = self.ctx.pool
            logs = np.log(np.clip(np.where(pool[:, None], est, self.labels_onehot), 1e-4, None))
            L, wsum = self.mix(pol, est, stage_of, src_vals=logs)
            z = np.log(np.clip(est, 1e-4, None)) + pol.lam * L
            z -= z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)
        return est

    def agreement(self, pol: Policy, est: np.ndarray, stage_of: np.ndarray):
        top = est.argmax(1)
        pool = self.ctx.pool
        votes_src = np.eye(self.C)[np.where(pool, est.argmax(1), self.ctx.y)]
        V, wsum = self.mix(pol, est, stage_of, src_vals=votes_src)
        has = wsum > 1e-12
        a = np.full(self.N, 0.5)
        a[has] = V[has, top[has]]
        return a, has

    def evidence(self, pol: Policy, est: np.ndarray, stage_of: np.ndarray) -> np.ndarray:
        Q, wsum = self.mix(pol, est, stage_of)
        top = est.argmax(1)
        q_top = Q[np.arange(self.N), top]
        Qr = Q.copy()
        Qr[np.arange(self.N), top] = -np.inf
        s = q_top - Qr.max(axis=1)
        return np.where(wsum > 1e-12, s, 0.0)


def stop_decision(pol: Policy, g: NeighborGraph, est: np.ndarray, stage_of: np.ndarray, delta: float) -> np.ndarray:
    m = margin(est)
    r = pol.rule
    if r == "as":
        return m > delta
    if r == "degree":
        f = np.clip(((np.median(g.deg) + 1) / (g.deg + 1)) ** pol.alpha, 0.5, 2.0)
        return m > delta * f
    if r in ("agree_scale", "agree_gate", "agree_strict"):
        a, has = g.agreement(pol, est, stage_of)
        if r == "agree_scale":
            return m > delta * np.exp(-pol.alpha * (2 * a - 1))
        # Small tolerance: a is a weighted vote share, so tau = 1 ("all neighbors
        # agree") must not depend on floating-point summation order.
        agree = a >= pol.tau - 1e-9
        if r == "agree_gate":
            return (m > delta) | (agree & has & (m > pol.beta * delta))
        return ((m > delta) & (agree | ~has)) | (m > pol.beta * delta)
    if r == "evidence":
        return m + pol.lam * g.evidence(pol, est, stage_of) > delta
    if r == "compat":
        L, _ = g.compat_loglik(pol, est, stage_of)
        top = est.argmax(1)
        ar = np.arange(g.N)
        Lr = L.copy()
        Lr[ar, top] = -np.inf
        s = L[ar, top] - Lr.max(axis=1)
        return m + pol.lam * np.tanh(s / 2) > delta
    if r == "compat_own":
        f = g.fuse(replace(pol, fuse="cpoe"), est, stage_of)
        return (margin(f) > delta) & (f.argmax(1) == est.argmax(1))
    if r in ("fuse", "fuse_own"):
        # fuse_own predicts with its own estimate (pol.fuse == "none") but decides
        # with a linear neighbor fusion.
        f = g.fuse(pol if r == "fuse" else replace(pol, fuse="lin"), est, stage_of)
        ok = margin(f) > delta
        if r == "fuse_own":
            ok &= f.argmax(1) == est.argmax(1)
        return ok
    raise ValueError(f"Unknown rule: {r}")


def run_policy(pol: Policy, g: NeighborGraph, P: np.ndarray, deltas: np.ndarray | None):
    """Simulate one policy on one repetition.

    P: (K, N, C) stage estimates. Returns (final probabilities (N, C), stop
    stage index (N,), -1 for nodes outside the pool).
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
            est = P[np.maximum(stage_of, 0), ar]
            stop[active & stop_decision(pol, g, est, stage_of, float(deltas[k]))] = k
    stage_of = np.maximum(stop, 0)
    est = P[stage_of, ar].astype(np.float64)
    final = g.fuse(pol, est, np.where(pool, stop, -1)) if pol.fuse != "none" else est
    return final, np.where(pool, stop, -1)


def analytic_prediction(pol: Policy, g: NeighborGraph) -> np.ndarray:
    """Prediction of the policy's final rule with exact (infinite-shot) estimates."""
    K = len(g.stages)
    est = g.ctx.p_analytic
    return g.fuse(pol, est, np.full(g.N, K - 1)) if pol.fuse != "none" else est
