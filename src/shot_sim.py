"""Shared finite-shot simulation core for adaptive-shot policies.

Every node in the inference pool (all non-training nodes) is measured in
cumulative stages, e.g. 128 -> 256 -> 512 -> 1024 shots. For a given
measurement repetition the counts of each stage increment are drawn once, so
the class-probability estimate of node i after stage k is a fixed quantity
P[k, i]. A policy only decides at which stage each node stops; all policies
evaluated on the same repetition therefore share the same measurement outcomes
(common random numbers), and differences between policies come from allocation
alone.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from .common import load_dataset, model_dir, split_indices
from .finite_shots import head_probs, joint_probabilities, safe_load, stable_code
from .models import GraphQNN, build_model


@dataclass
class ShotContext:
    dataset: str
    seed: int
    model: GraphQNN
    n_classes: int
    joint: np.ndarray        # (N, 2^k) exact distribution over the measured wires
    p_analytic: np.ndarray   # (N, C)
    y: np.ndarray            # (N,)
    x: np.ndarray            # (N, F) node features (row-normalized)
    angles: np.ndarray       # (N, n_qubits) encoder output fed to the PQC
    edge_index: np.ndarray   # (2, E) directed edges, both directions present
    idx: Dict[str, np.ndarray]
    pool: np.ndarray         # bool (N,): measured nodes = all non-training nodes
    alt_angles: Optional[np.ndarray] = None  # (N, n_qubits) angles of another encoder (kNN-space ablation)


def load_context(cfg: Dict, dataset: str, seed: int, encoder: str = "gcn") -> ShotContext:
    mdir = model_dir(cfg, dataset, encoder, "quantum", seed)
    data, n_classes = load_dataset(cfg, dataset, seed)
    model = build_model(cfg, data.num_features, n_classes, encoder, "quantum", dataset)
    model.load_state_dict(safe_load(os.path.join(mdir, "model.pt")))
    model.eval()
    with torch.no_grad():
        angles = model.angles(data.x, data.edge_index).numpy().astype(np.float64)
    joint = joint_probabilities(model, angles)
    p_an = head_probs(model, joint)

    saved = np.load(os.path.join(mdir, "analytic_outputs.npz"))
    err = float(np.max(np.abs(p_an[saved["test_idx"]] - saved["p_test"])))
    if err > float(cfg["finite_shots"].get("reconstruction_tolerance", 1e-4)):
        raise RuntimeError(f"Joint reconstruction mismatch for {dataset} seed={seed}: {err:.3g}")

    idx = {k: v.numpy() for k, v in split_indices(data).items()}
    pool = np.ones(data.num_nodes, dtype=bool)
    pool[idx["train"]] = False
    return ShotContext(
        dataset=dataset, seed=seed, model=model, n_classes=n_classes, joint=joint, p_analytic=p_an,
        y=data.y.numpy(), x=data.x.numpy().astype(np.float64), angles=angles,
        edge_index=data.edge_index.numpy(), idx=idx, pool=pool,
    )


def stage_estimates(ctx: ShotContext, nodes: np.ndarray, stages: List[int], reps: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Class-probability estimates after each cumulative stage: (reps, K, len(nodes), C)."""
    joint = ctx.joint[nodes]
    inc = np.diff([0] + list(stages))
    out = np.empty((reps, len(stages), len(nodes), ctx.n_classes), dtype=np.float32)
    for r in range(reps):
        counts = np.zeros_like(joint, dtype=np.int64)
        for k, (s, d) in enumerate(zip(stages, inc)):
            counts += rng.multinomial(int(d), joint)
            out[r, k] = head_probs(ctx.model, counts / s)
    return out


def pool_estimates(ctx: ShotContext, stages: List[int], reps: int, base_seed: int) -> np.ndarray:
    """Stage estimates for all N nodes (non-pool rows are filled but never used)."""
    rng = np.random.default_rng(base_seed + stable_code(ctx.dataset) * 100 + ctx.seed)
    return stage_estimates(ctx, np.arange(len(ctx.y)), stages, reps, rng)


def calibration_errors(ctx: ShotContext, stages: List[int], reps: int, base_seed: int) -> np.ndarray:
    """Validation-only stopping-margin error samples, shape (K-1, reps * n_val).

    Multiclass analogue of the source repository: for stage k the error statistic is
    e = 2 * max_c |p_hat_c - p_c|. A node whose estimated top-1/top-2 margin exceeds e
    cannot have a different argmax from the analytic prediction. For C = 2 this
    reduces to the repository rule |p_hat - 0.5| > |p_hat - p|.
    """
    rng = np.random.default_rng(base_seed + stable_code(ctx.dataset, "cal") * 100 + ctx.seed)
    val = ctx.idx["val"]
    P = stage_estimates(ctx, val, stages[:-1], reps, rng)
    err = 2.0 * np.max(np.abs(P - ctx.p_analytic[val][None, None].astype(np.float32)), axis=-1)
    return err.transpose(1, 0, 2).reshape(len(stages) - 1, -1)


def deltas_for(cal_err: np.ndarray, q: float) -> np.ndarray:
    """delta_k(q): q-quantile of the calibration error at each non-final stage.

    q > 1 extends the budget knob past the 0.999 quantile: delta = q * quantile(0.999).
    Neighbor-aware rules can relax the margin by large factors, so they need this
    range to reach the same high budgets as the repository rule.
    """
    if q > 1.0:
        return float(q) * np.quantile(cal_err, 0.999, axis=1)
    return np.quantile(cal_err, q, axis=1)


def margin(p: np.ndarray) -> np.ndarray:
    s = np.sort(p, axis=-1)
    return s[..., -1] - s[..., -2]
