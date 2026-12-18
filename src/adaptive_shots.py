"""Repository-style adaptive-shot inference for GCN + quantum node classifiers.

Multiclass port of AdaptiveShot_HybridQAD_Framework/src/adaptive_shots.py:
* Reuses analytically trained checkpoints; no shot-specific retraining.
* Calibrates stopping margins on VALIDATION nodes only (see
  shot_sim.calibration_errors): delta_k(q) = q-quantile of
  2 * max_c |p_hat_c - p_c| after stage k.
* Acquires cumulative shots 128 -> 256 -> 512 -> 1024 and stops a node early
  when its estimated top-1/top-2 margin exceeds delta_k (each node decides from
  its own measurements only).
* Includes fixed-shot baselines and a budget-shuffled control with the same
  realized shot histogram as the primary adaptive policy, randomized across
  test nodes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .common import DATASETS, jobs, limit_threads, load_config, run_name
from .finite_shots import stable_code
from .policies import NeighborGraph, Policy, run_policy
from .shot_sim import calibration_errors, deltas_for, load_context, pool_estimates


def out_dir(cfg: Dict, dataset: str, encoder: str, seed: int) -> str:
    return os.path.join(str(cfg["adaptive_shots"]["output_dir"]), dataset, run_name(encoder, "quantum"), f"seed_{seed}")


def metrics(y: np.ndarray, p: np.ndarray, p_analytic: np.ndarray, shots: np.ndarray, smax: int) -> Dict[str, float]:
    yh = p.argmax(1)
    avg = float(np.mean(shots)) if len(shots) else 0.0
    return {
        "Accuracy": float(accuracy_score(y, yh)),
        "MacroF1": float(f1_score(y, yh, average="macro")),
        "DecisionDisagreement": float(np.mean(yh != p_analytic.argmax(1))),
        "AverageShots": avg,
        "ShotSavingsVsMax": float(1.0 - avg / smax) if avg > 0 else float("nan"),
    }


def evaluate_one(cfg: Dict, dataset: str, encoder: str, seed: int, overwrite: bool = False) -> None:
    acfg = cfg["adaptive_shots"]
    odir = out_dir(cfg, dataset, encoder, seed)
    csv_path = os.path.join(odir, "realizations.csv")
    tag = f"{dataset} {encoder}+quantum seed={seed}"
    if os.path.exists(csv_path) and not overwrite:
        print(f"[adaptive_shots] Skip existing {tag}")
        return
    os.makedirs(odir, exist_ok=True)

    stages = [int(s) for s in acfg["stages"]]
    smax = max(stages)
    reps = int(acfg["measurement_reps"])
    quantiles = [float(q) for q in acfg["calibration_quantiles"]]
    primary = float(acfg["primary_quantile"])
    base_seed = int(acfg.get("random_seed_base", 73000))

    ctx = load_context(cfg, dataset, seed, encoder)
    g = NeighborGraph(ctx, stages)
    cal_err = calibration_errors(ctx, stages, int(acfg["calibration_reps"]), base_seed + 1)
    margins = {q: deltas_for(cal_err, q) for q in quantiles}
    with open(os.path.join(odir, "calibration_margins.json"), "w", encoding="utf-8") as f:
        json.dump({str(q): {str(s): float(v) for s, v in zip(stages[:-1], d)} for q, d in margins.items()}, f, indent=2)

    P_all = pool_estimates(ctx, stages, reps, base_seed)
    te, yte, pa = ctx.idx["test"], ctx.y[ctx.idx["test"]], ctx.p_analytic[ctx.idx["test"]]
    base = {"Dataset": dataset, "Encoder": encoder, "Classifier": "quantum", "TrainingSeed": seed}
    rows: List[Dict] = []

    def add(policy: str, rep: int, p: np.ndarray, stop: np.ndarray | None, shots: np.ndarray) -> None:
        row = {**base, "Policy": policy, "MeasurementRep": rep, **metrics(yte, p, pa, shots, smax)}
        for k, s in enumerate(stages):
            row[f"FracShots{s}"] = float(np.mean(stop == k)) if stop is not None else 0.0
        rows.append(row)

    add("Analytic", -1, pa, None, np.zeros(0))
    primary_alloc, primary_prob = [], []
    shuffle_rng = np.random.default_rng(base_seed + stable_code(dataset, "shuffle") * 100 + seed)
    for rep in range(reps):
        P = P_all[rep]
        for k, s in enumerate(stages):
            p, stop = run_policy(Policy("fixed", fixed_stage=k), g, P, None)
            add(f"Fixed-{s}", rep, p[te], stop[te], np.full(len(te), s))
        for q in quantiles:
            p, stop = run_policy(Policy("as"), g, P, margins[q])
            add(f"AS-VQC-{int(round(q * 100))}", rep, p[te], stop[te], np.asarray(stages)[stop[te]])
            if abs(q - primary) < 1e-12:
                primary_alloc.append(stop[te].copy())
                primary_prob.append(p[te].copy())
        # Budget-shuffled control: same stop-stage histogram as the primary AS
        # policy on test nodes, randomly reassigned across those nodes.
        shuffled = shuffle_rng.permutation(primary_alloc[-1])
        add(f"Budget-Shuffled-AS{int(round(primary * 100))}", rep, P[shuffled, te].astype(np.float64), shuffled,
            np.asarray(stages)[shuffled])

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(
        os.path.join(odir, "primary_allocations.npz"),
        test_idx=te, y_test=yte, p_analytic=pa, deg_test=g.deg[te],
        stop_stage=np.stack(primary_alloc), p_finite=np.stack(primary_prob),
        stages=np.asarray(stages), primary_quantile=primary,
    )
    summ = {}
    for r in rows:
        summ.setdefault(r["Policy"], []).append((r["Accuracy"], r["AverageShots"]))
    msg = " ".join(f"{k}={np.mean([a for a, _ in v]):.4f}@{np.mean([s for _, s in v]):.0f}" for k, v in summ.items())
    print(f"[adaptive_shots] {tag}: {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/planb_gcn.yaml")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--encoder", choices=["gcn", "sage", "mlp"], default="gcn")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    limit_threads()
    cfg = load_config(args.config)
    if args.all:
        for dataset, encoder, _, seed in jobs(cfg, classifiers=["quantum"]):
            evaluate_one(cfg, dataset, encoder, seed, overwrite=args.overwrite)
    else:
        if None in (args.dataset, args.seed):
            raise SystemExit("Use --all or provide --dataset and --seed")
        evaluate_one(cfg, args.dataset, args.encoder, int(args.seed), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
