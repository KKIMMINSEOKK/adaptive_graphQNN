"""Aggregate analytic and fixed-shot results across training seeds.

Hierarchy (same as the source repository): measurement repetitions are averaged
within each training seed first, then mean/SD are taken across seeds.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd

from .common import load_config

ANALYTIC_METRICS = ["test_acc_analytic", "test_macro_f1_analytic", "best_val_acc", "best_epoch", "train_time_sec"]
SHOT_METRICS = ["Accuracy", "MacroF1", "NLL", "DecisionDisagreement", "ProbabilityTV"]


def mean_sd(df: pd.DataFrame, keys, metrics) -> pd.DataFrame:
    g = df.groupby(keys, sort=False)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    out.insert(0, "n_seeds", g.size())
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/baseline.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    odir = str(cfg["aggregation"]["output_dir"])
    os.makedirs(odir, exist_ok=True)

    infos = []
    for path in sorted(glob.glob(os.path.join(str(cfg["model"]["output_dir"]), "*", "*", "seed_*", "model_info.json"))):
        with open(path, "r", encoding="utf-8") as f:
            infos.append(json.load(f))
    if not infos:
        raise FileNotFoundError("No model_info.json found; run src.train first")
    analytic = mean_sd(pd.DataFrame(infos), ["dataset", "encoder", "classifier"], ANALYTIC_METRICS)
    analytic.to_csv(os.path.join(odir, "analytic_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    cols = ["dataset", "encoder", "classifier", "n_seeds", "test_acc_analytic_mean", "test_acc_analytic_sd",
            "test_macro_f1_analytic_mean", "best_epoch_mean"]
    print("[aggregate] Analytic test performance (mean/SD over seeds)")
    print(analytic[cols].round(4).to_string(index=False))

    csvs = sorted(glob.glob(os.path.join(str(cfg["finite_shots"]["output_dir"]), "*", "*", "seed_*", "realizations.csv")))
    if not csvs:
        print("[aggregate] No finite-shot realizations found; skipping fixed-shot summary")
    else:
        real = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
        keys = ["Dataset", "Encoder", "Policy", "AverageShots"]
        seed_level = real.groupby(keys + ["TrainingSeed"], sort=False)[SHOT_METRICS].mean().reset_index()
        seed_level.to_csv(os.path.join(odir, "finite_shot_seed_level.csv"), index=False)
        shots = mean_sd(seed_level, keys, SHOT_METRICS)
        shots.to_csv(os.path.join(odir, "finite_shot_summary.csv"), index=False)

        cols = keys + ["n_seeds", "Accuracy_mean", "Accuracy_sd", "DecisionDisagreement_mean", "ProbabilityTV_mean"]
        print("\n[aggregate] Fixed-shot test performance of quantum classifiers (mean/SD over seeds)")
        print(shots[cols].round(4).to_string(index=False))

    acsvs = sorted(glob.glob(os.path.join(str(cfg["adaptive_shots"]["output_dir"]), "*", "*", "seed_*", "realizations.csv")))
    if acsvs:
        real = pd.concat([pd.read_csv(p) for p in acsvs], ignore_index=True)
        keys = ["Dataset", "Encoder", "Policy"]
        metrics = ["Accuracy", "MacroF1", "DecisionDisagreement", "AverageShots"]
        seed_level = real.groupby(keys + ["TrainingSeed"], sort=False)[metrics].mean().reset_index()
        seed_level.to_csv(os.path.join(odir, "adaptive_shot_seed_level.csv"), index=False)
        summ = mean_sd(seed_level, keys, metrics)
        summ.to_csv(os.path.join(odir, "adaptive_shot_summary.csv"), index=False)
        cols = keys + ["n_seeds", "AverageShots_mean", "Accuracy_mean", "Accuracy_sd", "DecisionDisagreement_mean"]
        print("\n[aggregate] Adaptive-shot test performance (mean/SD over seeds)")
        print(summ[cols].round(4).to_string(index=False))
    print(f"\n[aggregate] Summaries written to {odir}")


if __name__ == "__main__":
    main()
