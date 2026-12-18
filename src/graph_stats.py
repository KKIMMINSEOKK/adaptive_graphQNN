"""Graph and prediction statistics that explain neighbor-aware policy gains.

Per dataset (mean over the configured seeds, test nodes):
  edge_h / adj_h  : label homophily of the graph (adjusted for class balance)
  pred_agree      : share of edges between measured nodes whose analytic predictions agree
  own_vs_nb       : analytic prediction == argmax of the measured neighbors' mean prediction
  nb_vote_acc     : accuracy of that neighbor vote
  analytic_acc, mean_margin, isolated_test (no measured neighbor)

Output: <neighbor_study.output_dir>/graph_stats.csv
Usage: python -m src.graph_stats --config config/planb_sage.yaml
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .common import limit_threads, load_config
from .shot_sim import load_context, margin


def stats_one(cfg, dataset: str, seed: int, encoder: str) -> dict:
    ctx = load_context(cfg, dataset, seed, encoder)
    src, dst = ctx.edge_index
    keep = src != dst
    src, dst = src[keep], dst[keep]
    y, C = ctx.y, ctx.n_classes
    edge_h = float(np.mean(y[src] == y[dst]))
    deg = np.bincount(src, minlength=len(y))
    p = np.bincount(y, weights=deg, minlength=C)
    s = float(((p / p.sum()) ** 2).sum())
    yp = ctx.p_analytic.argmax(1)
    pool = ctx.pool
    both = pool[src] & pool[dst]
    Q = np.zeros_like(ctx.p_analytic)
    np.add.at(Q, dst[pool[src]], ctx.p_analytic[src[pool[src]]])
    te = ctx.idx["test"]
    has = Q[te].sum(1) > 0
    return {
        "dataset": dataset, "seed": seed, "edge_h": edge_h, "adj_h": (edge_h - s) / (1 - s),
        "pred_agree": float(np.mean(yp[src][both] == yp[dst][both])),
        "own_vs_nb": float(np.mean(Q[te][has].argmax(1) == yp[te][has])),
        "nb_vote_acc": float(np.mean(Q[te][has].argmax(1) == y[te][has])),
        "analytic_acc": float(np.mean(yp[te] == y[te])),
        "mean_margin": float(margin(ctx.p_analytic[te]).mean()),
        "isolated_test": float(np.mean(~has)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/planb_gcn.yaml")
    args = ap.parse_args()
    limit_threads()
    cfg = load_config(args.config)
    encoder = str(cfg["runs"]["encoders"][0])
    rows = [stats_one(cfg, d, int(s), encoder) for d in cfg["data"]["datasets"] for s in cfg["runs"]["seeds"]]
    df = pd.DataFrame(rows).groupby("dataset", sort=False).mean(numeric_only=True).drop(columns="seed")
    odir = str(cfg["neighbor_study"]["output_dir"])
    os.makedirs(odir, exist_ok=True)
    df.to_csv(os.path.join(odir, "graph_stats.csv"))
    print((df * 100).round(1).to_string())


if __name__ == "__main__":
    main()
