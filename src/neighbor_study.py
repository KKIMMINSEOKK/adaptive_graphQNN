"""Finite-shot experiments of shot-allocation policies and their matched-budget analysis.

run      : simulate a policy list (config/policies/<tag>.json) on one (dataset, seed)
           and write per-repetition rows to <output_dir>/<tag>/<dataset>_seed<seed>.csv
analyze  : build accuracy-vs-shots curves and compare every policy with AS at matched
           average shots; writes gains_{val,test}.csv, summary_{val,test}.csv,
           shots_to_match_test.csv and report_test.csv to <output_dir>/<tag>/

Protocol
--------
* Every policy has the same 1-D budget knob, the calibration quantile q of the
  stopping threshold. Sweeping q traces an accuracy-vs-average-shots curve.
* Policies are compared at matched pool-average shots (the AS budgets at
  BUDGET_QUANTILES) by linear interpolation of their curves; paired over seeds and
  measurement repetitions, which all policies share (common random numbers).
* Fixed-shot policies (every node gets the same stage) are always added.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .common import DATASETS, limit_threads, load_config
from .models import build_model
from .policies import NeighborGraph, Policy, run_policy
from .policies_torch import DTYPE, TorchNeighborGraph, run_policy_batch
from .shot_sim import calibration_errors, deltas_for, load_context, pool_estimates, safe_load

# Budget knob: q <= 1 is the calibration quantile; q > 1 scales the 0.999 quantile.
Q_GRID = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999,
          1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0]
# Comparison budgets = AS pool-average shots at these quantiles (its usual operating points).
BUDGET_QUANTILES = [0.7, 0.8, 0.9, 0.95, 0.99, 0.999]


def family(p: Policy) -> str:
    if p.rule in ("fixed", "as"):
        return p.rule
    return p.rule + ("_" + p.graph if p.graph != "g" else "")


def load_policies(path: str) -> List[Policy]:
    with open(path, encoding="utf-8") as f:
        return [Policy.from_dict(d) for d in json.load(f)]


def simulate_torch(g: NeighborGraph, P_all: np.ndarray, deltas: Dict[float, np.ndarray], q_pols: List[Policy],
                   f_pols: List[Policy], st: np.ndarray, ya: np.ndarray, dataset: str, seed: int,
                   device: torch.device, batch: int) -> List[Dict]:
    """Same rows as the numpy loop in simulate(), computed in batches of
    (q, repetition) pairs with the torch engine (policies_torch)."""
    tg = TorchNeighborGraph(g, device)
    ctx = g.ctx
    reps = P_all.shape[0]
    P_dev = torch.as_tensor(P_all, dtype=DTYPE, device=device)
    st_t = torch.as_tensor(st, dtype=DTYPE, device=device)
    y = torch.as_tensor(ctx.y, device=device)
    ya_t = torch.as_tensor(ya, device=device)
    masks = {k: torch.as_tensor(v, device=device) for k, v in (("val", ctx.idx["val"]), ("test", ctx.idx["test"]))}
    pool = torch.as_tensor(ctx.pool, device=device)
    rows: List[Dict] = []

    def emit(pol: Policy, qs: List[float], rs: List[int], final: torch.Tensor, stop: torch.Tensor) -> None:
        yh = final.argmax(-1)
        shots = st_t[stop.clamp_min(0)]
        cols = {"pool_shots": shots[:, pool].mean(1)}
        for part, ix in masks.items():
            cols[f"{part}_shots"] = shots[:, ix].mean(1)
            cols[f"{part}_acc"] = (yh[:, ix] == y[ix]).to(DTYPE).mean(1)
            cols[f"{part}_dis"] = (yh[:, ix] != ya_t[ix]).to(DTYPE).mean(1)
        cols = {k: v.cpu().numpy() for k, v in cols.items()}
        for i, (q, r) in enumerate(zip(qs, rs)):
            rows.append({"dataset": dataset, "seed": seed, "rep": r, "policy": pol.name, "family": family(pol),
                         "q": q, "pool_shots": float(cols["pool_shots"][i]), "val_shots": float(cols["val_shots"][i]),
                         "test_shots": float(cols["test_shots"][i]), "val_acc": float(cols["val_acc"][i]),
                         "test_acc": float(cols["test_acc"][i]), "val_dis": float(cols["val_dis"][i]),
                         "test_dis": float(cols["test_dis"][i])})

    with torch.no_grad():
        for pol in f_pols:
            for lo in range(0, reps, batch):
                rs = list(range(lo, min(reps, lo + batch)))
                final, stop = run_policy_batch(pol, tg, P_dev[rs], None)
                emit(pol, [float("nan")] * len(rs), rs, final, stop)
        pairs = [(q, r) for q in Q_GRID for r in range(reps)]
        D = torch.as_tensor(np.stack([deltas[q] for q, _ in pairs]), dtype=DTYPE, device=device)
        for pol in q_pols:
            for lo in range(0, len(pairs), batch):
                chunk = pairs[lo:lo + batch]
                rs = [r for _, r in chunk]
                final, stop = run_policy_batch(pol, tg, P_dev[rs], D[lo:lo + len(chunk)])
                emit(pol, [q for q, _ in chunk], rs, final, stop)
    return rows


def mlp_angles(cfg: Dict, dataset: str, seed: int, x: np.ndarray, n_classes: int) -> np.ndarray:
    """PQC angles of the graph-free MLP + VQC model trained with the same settings
    (neighbor_study.mlp_model_dir), for the kNN-space ablation ("mknn" neighbor sets)."""
    path = os.path.join(str(cfg["neighbor_study"]["mlp_model_dir"]), dataset, "mlp_quantum", f"seed_{seed}", "model.pt")
    m = build_model(cfg, x.shape[1], n_classes, "mlp", dataset)
    m.load_state_dict(safe_load(path))
    m.eval()
    with torch.no_grad():
        return m.angles(torch.as_tensor(x, dtype=torch.float32), torch.empty((2, 0), dtype=torch.long)).numpy().astype(np.float64)


def simulate(cfg: Dict, dataset: str, seed: int, pols: List[Policy], out_csv: str) -> None:
    ncfg = cfg["neighbor_study"]
    stages = [int(s) for s in ncfg["stages"]]
    K = len(stages)
    ctx = load_context(cfg, dataset, seed, str(cfg["runs"]["encoders"][0]))
    if any(p.graph.startswith("m") and "knn" in p.graph for p in pols):  # mknn, ml2knn, ml1knn
        ctx.alt_angles = mlp_angles(cfg, dataset, seed, ctx.x, ctx.n_classes)
    g = NeighborGraph(ctx, stages)
    base = int(ncfg["random_seed_base"])
    cal_err = calibration_errors(ctx, stages, int(ncfg["calibration_reps"]), base + 1)
    deltas = {q: deltas_for(cal_err, q) for q in Q_GRID}
    reps = int(ncfg["reps"])
    P_all = pool_estimates(ctx, stages, reps, base)

    val, te, pool = ctx.idx["val"], ctx.idx["test"], ctx.pool
    st = np.asarray(stages)
    ya = ctx.p_analytic.argmax(1)
    rows = []

    def record(pol: Policy, q: float, rep: int, final: np.ndarray, stop: np.ndarray | None) -> None:
        yh = final.argmax(1)
        shots = st[stop] if stop is not None else None
        rows.append({
            "dataset": dataset, "seed": seed, "rep": rep, "policy": pol.name, "family": family(pol), "q": q,
            "pool_shots": float(shots[pool].mean()) if shots is not None else 0.0,
            "val_shots": float(shots[val].mean()) if shots is not None else 0.0,
            "test_shots": float(shots[te].mean()) if shots is not None else 0.0,
            "val_acc": float(np.mean(yh[val] == ctx.y[val])), "test_acc": float(np.mean(yh[te] == ctx.y[te])),
            "val_dis": float(np.mean(yh[val] != ya[val])), "test_dis": float(np.mean(yh[te] != ya[te])),
        })

    q_pols = [p for p in pols if p.rule != "fixed"]
    f_pols = [Policy("fixed", fixed_stage=k) for k in range(K)]
    # rep = -1: analytic (infinite-shot) prediction, the same for every own-prediction rule.
    for pol in dict.fromkeys(q_pols + [Policy("as")]):
        record(pol, float("nan"), -1, ctx.p_analytic, None)
    if str(ncfg.get("engine", "numpy")) == "torch":
        dev = str(ncfg.get("device", "auto"))
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        rows += simulate_torch(g, P_all, deltas, q_pols, f_pols, st, ya, dataset, seed,
                               torch.device(dev), int(ncfg.get("batch", 64)))
    else:
        for rep in range(reps):
            P = P_all[rep]
            for pol in f_pols:
                final, stop = run_policy(pol, g, P, None)
                record(pol, float("nan"), rep, final, stop)
            for pol in q_pols:
                for q in Q_GRID:
                    final, stop = run_policy(pol, g, P, deltas[q])
                    record(pol, q, rep, final, stop)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[neighbor_study] {dataset} seed={seed}: {len(rows)} rows -> {out_csv}")


# ----------------------------------------------------------------------------- analysis

def curves(df: pd.DataFrame) -> pd.DataFrame:
    """Average over repetitions within (dataset, seed, policy, q)."""
    d = df[df.rep >= 0]
    return d.groupby(["dataset", "seed", "policy", "family", "q"], dropna=False)[
        ["pool_shots", "val_acc", "test_acc", "val_dis", "test_dis"]].mean().reset_index()


def interp_at(c: pd.DataFrame, budgets: np.ndarray, metric: str) -> np.ndarray:
    c = c.sort_values("pool_shots")
    x, y = c["pool_shots"].to_numpy(), c[metric].to_numpy()
    out = np.interp(budgets, x, y)
    out[(budgets < x.min() - 1e-9) | (budgets > x.max() + 1e-9)] = np.nan
    return out


def matched_gains(df: pd.DataFrame, budgets: Dict[str, List[float]], split: str) -> pd.DataFrame:
    """Per (dataset, seed, policy, budget): accuracy and fidelity gain over AS at matched shots.
    acc is NaN where the policy's curve does not reach the budget."""
    cv = curves(df)
    cv = cv[cv.q.notna()]
    rows = []
    for (ds, seed), grp in cv.groupby(["dataset", "seed"]):
        B = np.asarray(budgets[ds], dtype=float)
        ref = grp[grp.policy == "as"]
        ref_acc, ref_dis = interp_at(ref, B, f"{split}_acc"), interp_at(ref, B, f"{split}_dis")
        for pol, c in grp.groupby("policy"):
            acc, dis = interp_at(c, B, f"{split}_acc"), interp_at(c, B, f"{split}_dis")
            for b, a, d, ra, rd in zip(B, acc, dis, ref_acc, ref_dis):
                rows.append({"dataset": ds, "seed": seed, "policy": pol, "family": c.family.iloc[0], "budget": b,
                             "acc": a, "gain_acc_vs_as": a - ra, "gain_fid_vs_as": rd - d})
    return pd.DataFrame(rows)


def default_budgets(df: pd.DataFrame) -> Dict[str, List[float]]:
    """AS pool-average shots at BUDGET_QUANTILES, averaged over seeds."""
    cv = curves(df)
    out = {}
    for ds, grp in cv[cv.policy == "as"].groupby("dataset"):
        by_q = grp.groupby("q").pool_shots.mean()
        out[ds] = [float(by_q.loc[q]) for q in BUDGET_QUANTILES]
    return out


def summarize(g: pd.DataFrame) -> pd.DataFrame:
    """Mean gains over budgets and seeds, plus the worst seed's mean accuracy gain.

    coverage = share of (seed, budget) points the policy's curve reaches; gains of
    policies with coverage < 1 are averaged over a different budget set.
    """
    s = g.groupby(["dataset", "policy", "family"]).agg(
        gain_acc=("gain_acc_vs_as", "mean"), gain_fid=("gain_fid_vs_as", "mean"),
        coverage=("acc", lambda v: v.notna().mean())).reset_index()
    per_seed = g.groupby(["dataset", "policy", "seed"]).gain_acc_vs_as.mean().groupby(["dataset", "policy"]).min()
    return s.merge(per_seed.rename("min_seed_gain_acc").reset_index(), on=["dataset", "policy"])


def shots_to_match(df: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """Pool shots each policy needs to reach AS accuracy at AS's operating points.

    Curves are made monotone with a running maximum before inverse interpolation.
    """
    cv = curves(df)
    cv = cv[cv.q.notna()]
    an = df[df.rep < 0].groupby(["dataset", "seed", "policy"])[f"{split}_acc"].mean()
    rows = []
    for (ds, seed), grp in cv.groupby(["dataset", "seed"]):
        # Target = monotone (running-max) AS accuracy at its own budget, so AS needs
        # exactly its own budget and the monotonization bias cancels.
        ref = grp[grp.policy == "as"].sort_values("pool_shots").copy()
        ref["mono"] = np.maximum.accumulate(ref[f"{split}_acc"].to_numpy())
        ref = ref.set_index("q")
        for pol, c in grp.groupby("policy"):
            c = c.sort_values("pool_shots")
            x, y = c.pool_shots.to_numpy(), np.maximum.accumulate(c[f"{split}_acc"].to_numpy())
            for q in BUDGET_QUANTILES:
                target, b_as = ref.loc[q, "mono"], ref.loc[q, "pool_shots"]
                hit = np.nonzero(y >= target - 1e-12)[0]
                if len(hit) == 0:
                    need = np.nan
                else:
                    i = hit[0]
                    need = x[0] if i == 0 else np.interp(target, [y[i - 1], y[i]], [x[i - 1], x[i]])
                ref_an = an.get((ds, seed, "as"), np.nan)
                rows.append({"dataset": ds, "seed": seed, "policy": pol, "family": c.family.iloc[0], "as_q": q,
                             "as_shots": b_as, "shots_needed": need, "shot_saving": 1 - need / b_as,
                             "as_acc": target, "analytic_acc": ref_an})
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, gains: pd.DataFrame, match: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, policy) test report; seed-level values are averaged over budgets first.

    gap_closed   : accuracy gain / (analytic accuracy - AS accuracy)
    shot_saving  : share of AS's budget saved while matching AS accuracy
    rewired_gain : the same rule with random neighbors (policy "<name>+rewired"), if run
    """
    ps = gains.groupby(["dataset", "policy", "seed"])[["gain_acc_vs_as", "gain_fid_vs_as"]].mean()
    out = ps.groupby(["dataset", "policy"]).agg(
        gain_acc=("gain_acc_vs_as", "mean"), gain_acc_sd=("gain_acc_vs_as", "std"),
        seeds_positive=("gain_acc_vs_as", lambda v: int((v > 0).sum())),
        gain_fid=("gain_fid_vs_as", "mean"))
    sav = match.groupby(["dataset", "policy", "seed"]).shot_saving.mean().groupby(["dataset", "policy"])
    out = out.join(sav.mean().rename("shot_saving")).join(sav.min().rename("shot_saving_worst_seed")).reset_index()
    an = df[(df.rep < 0) & (df.policy == "as")].groupby("dataset").test_acc.mean()
    as_acc = gains[gains.policy == "as"].groupby("dataset").acc.mean()
    out["gap_closed"] = out.apply(lambda r: r.gain_acc / (an[r.dataset] - as_acc[r.dataset]), axis=1)
    base = out.set_index(["dataset", "policy"]).gain_acc
    out["rewired_gain"] = [base.get((d, p + "+rewired"), np.nan) for d, p in zip(out.dataset, out.policy)]
    return out.sort_values(["dataset", "gain_acc"], ascending=[True, False])


def analyze(odir: str) -> None:
    df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(odir, "*_seed*.csv")))], ignore_index=True)
    budgets = default_budgets(df)
    print(f"[neighbor_study] budgets (pool-average shots): { {k: [round(b) for b in v] for k, v in budgets.items()} }")
    for split in ("val", "test"):
        g = matched_gains(df, budgets, split)
        g.to_csv(os.path.join(odir, f"gains_{split}.csv"), index=False)
        summarize(g).to_csv(os.path.join(odir, f"summary_{split}.csv"), index=False)
    match = shots_to_match(df, "test")
    match.to_csv(os.path.join(odir, "shots_to_match_test.csv"), index=False)
    rep = report(df, g, match)
    rep.to_csv(os.path.join(odir, "report_test.csv"), index=False)
    show = rep[~rep.policy.str.endswith("+rewired")].copy()
    for c in ("gain_acc", "gain_acc_sd", "gain_fid", "rewired_gain"):
        show[c] = (show[c] * 100).round(2)
    for c in ("shot_saving", "shot_saving_worst_seed", "gap_closed"):
        show[c] = (show[c] * 100).round(1)
    pd.set_option("display.width", 250)
    print("[neighbor_study] TEST report (accuracy in %p vs AS at matched budgets; savings/gap in %)")
    print(show.to_string(index=False))
    print(f"[neighbor_study] wrote gains/summary/report to {odir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--config", default="config/planb_gcn.yaml")
    ap.add_argument("--tag", required=True, help="experiment name: output subdirectory (and default policy list)")
    ap.add_argument("--policies", help="policy list (JSON); default config/policies/<tag>.json")
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    limit_threads()
    cfg = load_config(args.config)
    odir = os.path.join(str(cfg["neighbor_study"]["output_dir"]), args.tag)
    if args.cmd == "run":
        if args.dataset is None or args.seed is None:
            raise SystemExit("run needs --dataset and --seed")
        pols = load_policies(args.policies or os.path.join("config", "policies", f"{args.tag}.json"))
        simulate(cfg, args.dataset, int(args.seed), pols, os.path.join(odir, f"{args.dataset}_seed{args.seed}.csv"))
    else:
        analyze(odir)


if __name__ == "__main__":
    main()
