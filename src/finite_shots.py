"""Fixed-shot evaluation of analytically trained GNN/MLP + quantum classifiers.

Key properties (mirrors AdaptiveShot_HybridQAD_Framework/src/adaptive_shots.py)
--------------------------------------------------------------------------------
* Reuses the analytic checkpoint; no shot-specific retraining.
* Computes the exact joint Z-basis distribution of the measured readout wires
  and validates it against the saved analytic class probabilities.
* Draws multinomial counts at each fixed shot budget, re-estimates the readout
  features (<Z_i> or basis-state frequencies) from the counts, and feeds them to
  the trained head.
* Saves per-node flip rates (finite-shot argmax != analytic argmax) together
  with node degree and analytic margin, as the starting point for
  neighbor-aware adaptive-shot analysis.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np
import pennylane as qml
import torch
from sklearn.metrics import accuracy_score, f1_score

from .common import DATASETS, jobs, limit_threads, load_config, load_dataset, model_dir, shots_dir
from .models import GraphQNN, apply_ansatz, build_model


def safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def joint_probabilities(model: GraphQNN, angles: np.ndarray) -> np.ndarray:
    """Exact joint Z-basis distribution over the measured readout wires, shape (N, 2^k)."""
    n, L = model.n_qubits, model.n_layers
    wires = list(model.readout.measured_wires)
    weights = model.readout.weights.detach().cpu().numpy().astype(np.float64)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface=None)
    def circuit(a, w):
        apply_ansatz(a, w, n, L)
        return qml.probs(wires=wires)

    joint = np.asarray(circuit(angles, weights), dtype=np.float64).reshape(len(angles), 2 ** len(wires))
    joint = np.clip(joint, 0.0, None)
    return joint / joint.sum(axis=1, keepdims=True)


def head_probs(model: GraphQNN, dist: np.ndarray) -> np.ndarray:
    """Class probabilities from an exact or empirical distribution over measured wires."""
    feats = model.readout.features_from_distribution(dist)
    with torch.no_grad():
        lp = model.head_log_probs(torch.tensor(feats, dtype=torch.float32))
    return torch.exp(lp).numpy().astype(np.float64)


def draw_counts(rng: np.random.Generator, joint: np.ndarray, shots: int) -> np.ndarray:
    return rng.multinomial(int(shots), joint)


def metrics(y: np.ndarray, p: np.ndarray, p_analytic: np.ndarray, shots: float) -> Dict[str, float]:
    yh, ya = p.argmax(1), p_analytic.argmax(1)
    return {
        "Accuracy": float(accuracy_score(y, yh)),
        "MacroF1": float(f1_score(y, yh, average="macro")),
        "NLL": float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)))),
        "DecisionDisagreement": float(np.mean(yh != ya)),
        "ProbabilityTV": float(np.mean(0.5 * np.abs(p - p_analytic).sum(axis=1))),
        "AverageShots": float(shots),
    }


def stable_code(*parts: str) -> int:
    return sum((i + 1) * 131 * ord(c) for i, c in enumerate("/".join(parts))) % 100000


def evaluate_one(cfg: Dict, dataset: str, encoder: str, seed: int, overwrite: bool = False) -> None:
    fcfg = cfg["finite_shots"]
    odir = shots_dir(cfg, dataset, encoder, seed)
    csv_path = os.path.join(odir, "realizations.csv")
    tag = f"{dataset} {encoder}+quantum seed={seed}"
    if os.path.exists(csv_path) and not overwrite:
        print(f"[finite_shots] Skip existing {tag}")
        return

    mdir = model_dir(cfg, dataset, encoder, "quantum", seed)
    weights_path = os.path.join(mdir, "model.pt")
    analytic_path = os.path.join(mdir, "analytic_outputs.npz")
    if not os.path.exists(weights_path) or not os.path.exists(analytic_path):
        raise FileNotFoundError(f"Missing trained model for {tag}; run src.train first")
    os.makedirs(odir, exist_ok=True)

    data, n_classes = load_dataset(cfg, dataset, seed)
    model = build_model(cfg, data.num_features, n_classes, encoder, "quantum", dataset)
    model.load_state_dict(safe_load(weights_path))
    model.eval()
    ad = np.load(analytic_path)

    with torch.no_grad():
        angles_all = model.angles(data.x, data.edge_index).numpy().astype(np.float64)

    joint, p_an, y = {}, {}, {}
    max_err = 0.0
    for part in ("val", "test"):
        joint[part] = joint_probabilities(model, angles_all[ad[f"{part}_idx"]])
        p_an[part], y[part] = np.asarray(ad[f"p_{part}"], np.float64), np.asarray(ad[f"y_{part}"], int)
        p_re = head_probs(model, joint[part])
        max_err = max(max_err, float(np.max(np.abs(p_re - p_an[part]))))
    tol = float(fcfg.get("reconstruction_tolerance", 1e-4))
    if max_err > tol:
        raise RuntimeError(f"Joint-distribution reconstruction failed for {tag}: max_abs={max_err:.6g} > {tol}")
    print(f"[finite_shots] {tag}: reconstruction validated (max_abs={max_err:.3g})")

    shots = [int(s) for s in fcfg["shots"]]
    reps = int(fcfg["measurement_reps"])
    base_seed = int(fcfg.get("random_seed_base", 91000)) + stable_code(dataset, encoder) * 100 + seed
    base = {"Dataset": dataset, "Encoder": encoder, "Classifier": "quantum", "TrainingSeed": seed,
            "ReconstructionMaxAbs": max_err}

    rows: List[Dict] = [{**base, "Policy": "Analytic", "MeasurementRep": -1,
                         **metrics(y["test"], p_an["test"], p_an["test"], 0.0)}]
    ya = p_an["test"].argmax(1)
    flips = np.zeros((len(shots), len(ya)), dtype=np.float64)
    for rep in range(reps):
        for si, s in enumerate(shots):
            rng = np.random.default_rng(base_seed + 100000 * rep + s)
            counts = draw_counts(rng, joint["test"], s)
            ph = head_probs(model, counts / s)
            flips[si] += ph.argmax(1) != ya
            rows.append({**base, "Policy": f"Fixed-{s}", "MeasurementRep": rep,
                         **metrics(y["test"], ph, p_an["test"], float(s))})
    flips /= reps

    fields = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    sorted_p = np.sort(p_an["test"], axis=1)
    np.savez(
        os.path.join(odir, "per_node.npz"),
        test_idx=ad["test_idx"], y_test=y["test"], deg_test=ad["deg_test"],
        p_analytic=p_an["test"], margin=sorted_p[:, -1] - sorted_p[:, -2],
        correct_analytic=(ya == y["test"]),
        shots=np.asarray(shots), flip_rate=flips,
        joint_val=joint["val"], joint_test=joint["test"],
    )
    with open(os.path.join(odir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"reconstruction_max_abs": max_err, "measurement_reps": reps, "shots": shots,
                   "readout": model.readout.mode, "measured_wires": model.readout.measured_wires,
                   "n_outcomes": int(joint["test"].shape[1])}, f, indent=2)
    fixed = {r["Policy"]: [] for r in rows[1:]}
    for r in rows[1:]:
        fixed[r["Policy"]].append(r["Accuracy"])
    summary = " ".join(f"{k}={np.mean(v):.4f}" for k, v in fixed.items())
    print(f"[finite_shots] {tag}: analytic={rows[0]['Accuracy']:.4f} {summary}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/planb_gcn.yaml")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--encoder", choices=["gcn", "sage", "mlp"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    limit_threads()
    cfg = load_config(args.config)
    if args.all:
        if "quantum" not in cfg["runs"]["classifiers"]:
            raise SystemExit("No quantum classifier runs configured")
        for dataset, encoder, _, seed in jobs(cfg, classifiers=["quantum"]):
            evaluate_one(cfg, dataset, encoder, seed, overwrite=args.overwrite)
    else:
        if None in (args.dataset, args.encoder, args.seed):
            raise SystemExit("Use --all or provide --dataset, --encoder and --seed")
        evaluate_one(cfg, args.dataset, args.encoder, int(args.seed), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
