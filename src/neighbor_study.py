"""Screening and confirmation of neighbor-aware adaptive-shot policies.

run      : simulate a policy grid on one (dataset, seed) and write per-repetition rows
analyze  : build accuracy-vs-budget curves and compare each policy with the
           repository adaptive-shot rule (AS) at matched average shots

Protocol
--------
* Every policy has the same 1-D budget knob, the calibration quantile q of the
  stopping margin. Sweeping q traces an accuracy-vs-average-shots curve.
* Policies are compared at matched pool-average shots by linear interpolation
  of their curves (paired: same seed, same measurement repetitions).
* Fusion policies change the predictor, so they are also compared with the same
  fusion applied post hoc to AS ("as+fuse") and to fixed-shot estimates.
* Screening selects on VALIDATION nodes; confirmation uses fresh measurement
  randomness, all seeds, and reports TEST nodes.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from dataclasses import replace
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .common import DATASETS, limit_threads, load_config
from .finite_shots import safe_load
from .models import build_model
from .policies import NeighborGraph, Policy, analytic_prediction, run_policy
from .policies_torch import DTYPE, TorchNeighborGraph, run_policy_batch
from .shot_sim import calibration_errors, deltas_for, load_context, pool_estimates

# Budget knob: q <= 1 is the calibration quantile; q > 1 scales the 0.999 quantile.
Q_GRID = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999,
          1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0]
# Comparison budgets = AS pool-average shots at these quantiles (its usual operating points).
BUDGET_QUANTILES = [0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
W_ALL = ["uni", "gcn", "feat", "emb", "uni*conf", "gcn*conf", "feat*conf", "emb*conf",
         "uni*shots", "uni*bhat", "feat*bhat", "emb*bhat"]
W_SMALL = ["uni", "feat", "emb", "uni*conf", "emb*conf", "uni*bhat"]


def family(p: Policy) -> str:
    if p.rule in ("fixed", "as"):
        return p.rule + ("+" + p.fuse if p.fuse != "none" else "")
    return (p.rule + ("_" + p.fuse if p.rule == "fuse" else "") + ("_hops2" if p.hops > 1 else "")
            + ("_" + p.graph if p.graph != "g" else ""))


def screening_grid() -> List[Policy]:
    pols: List[Policy] = [Policy("as")] + [Policy("degree", alpha=a) for a in (-1.0, -0.5, 0.5, 1.0)]
    for lab in (False, True):
        pols += [Policy("agree_scale", w, alpha=a, labels=lab)
                 for w, a in itertools.product(W_ALL, (0.25, 0.5, 1.0, 2.0, 3.0, 4.0))]
        pols += [Policy("agree_gate", w, tau=t, beta=b, labels=lab)
                 for w, t, b in itertools.product(W_SMALL, (0.5, 0.75, 1.0), (0.1, 0.25, 0.5))]
        pols += [Policy("agree_strict", w, tau=t, beta=b, labels=lab)
                 for w, t, b in itertools.product(W_SMALL, (0.5, 0.75, 1.0), (1.5, 2.5))]
        pols += [Policy("evidence", w, lam=l, labels=lab)
                 for w, l in itertools.product(W_ALL, (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0))]
        for w, l in itertools.product(W_ALL, (0.1, 0.2, 0.35, 0.5, 0.65, 0.8)):
            pols += [Policy("fuse", w, lam=l, fuse="lin", labels=lab), Policy("as", w, lam=l, fuse="lin", labels=lab)]
        for w, l in itertools.product(W_SMALL, (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)):
            pols += [Policy("fuse", w, lam=l, fuse="poe", labels=lab), Policy("as", w, lam=l, fuse="poe", labels=lab)]
        pols += [Policy("fuse_own", w, lam=l, fuse="none", labels=lab)
                 for w, l in itertools.product(W_SMALL, (0.2, 0.5, 0.8))]
    for w in ("uni", "emb*conf"):
        pols += [Policy("agree_scale", w, alpha=a, hops=2) for a in (0.5, 1.0)]
        pols += [Policy("evidence", w, lam=l, hops=2) for l in (0.5, 1.0)]
        for l in (0.2, 0.35):
            pols += [Policy("fuse", w, lam=l, fuse="lin", hops=2), Policy("as", w, lam=l, fuse="lin", hops=2)]
    return list(dict.fromkeys(pols))


W_COMPACT = ["uni", "gcn", "emb", "uni*conf", "emb*conf", "uni*bhat"]


def compact_grid() -> List[Policy]:
    """~220 configurations covering every family of screening_grid() with
    representative weights and strengths (for large graphs / small CPU budgets)."""
    pols: List[Policy] = [Policy("as")] + [Policy("degree", alpha=a) for a in (-1.0, -0.5, 0.5, 1.0)]
    for lab in (False, True):
        pols += [Policy("agree_scale", w, alpha=a, labels=lab) for w, a in itertools.product(W_COMPACT, (0.5, 1.0, 2.0, 4.0))]
        pols += [Policy("agree_gate", w, tau=t, beta=b, labels=lab)
                 for w, t, b in itertools.product(("uni", "uni*conf", "emb*conf"), (0.5, 0.75), (0.1, 0.25))]
        pols += [Policy("agree_strict", w, tau=t, beta=b, labels=lab)
                 for w, t, b in itertools.product(("uni", "uni*conf", "emb*conf"), (0.5, 0.75), (1.5, 2.5))]
        pols += [Policy("evidence", w, lam=l, labels=lab) for w, l in itertools.product(W_COMPACT, (0.5, 1.0, 2.0, 3.0))]
        for w, l in itertools.product(("uni", "gcn", "uni*bhat"), (0.2, 0.35, 0.5)):
            pols += [Policy("fuse", w, lam=l, fuse="lin", labels=lab), Policy("as", w, lam=l, fuse="lin", labels=lab)]
        for w, l in itertools.product(("emb", "uni*bhat"), (0.5, 1.0)):
            pols += [Policy("fuse", w, lam=l, fuse="poe", labels=lab), Policy("as", w, lam=l, fuse="poe", labels=lab)]
        pols += [Policy("fuse_own", w, lam=l, fuse="none", labels=lab)
                 for w, l in itertools.product(("uni", "uni*bhat", "emb*conf"), (0.5, 0.8))]
    pols += [Policy("agree_scale", "uni", alpha=1.0, hops=2), Policy("evidence", "uni", lam=1.0, hops=2),
             Policy("fuse", "uni", lam=0.35, fuse="lin", hops=2), Policy("as", "uni", lam=0.35, fuse="lin", hops=2)]
    return list(dict.fromkeys(pols))


def planb_grid() -> List[Policy]:
    """Heterophily-aware candidates (compat family, kNN neighbor sets) next to the
    homophily-based references (evidence, fuse_own) and the repository rule."""
    pols: List[Policy] = [Policy("as")]
    for lab in (False, True):
        pols += [Policy("evidence", w, lam=l, labels=lab) for w, l in itertools.product(("uni", "gcn", "uni*conf"), (0.5, 1.0, 2.0, 3.0))]
        pols += [Policy("evidence", "uni", lam=l, labels=lab, hops=2) for l in (0.5, 1.0)]
        pols += [Policy("fuse_own", w, lam=l, labels=lab) for w, l in itertools.product(("uni", "uni*bhat"), (0.5, 0.8))]
        for hops in (1, 2):
            pols += [Policy("compat", w, lam=l, labels=lab, hops=hops, agg=a)
                     for w, l, a in itertools.product(("uni", "gcn", "uni*conf"), (0.5, 1.0, 2.0, 3.0, 4.0), ("mean", "sum"))]
            pols += [Policy("compat_own", w, lam=l, labels=lab, hops=hops, agg=a)
                     for w, l, a in itertools.product(("uni", "uni*conf"), (0.25, 0.5, 1.0, 2.0), ("mean", "sum"))]
        for l, a in itertools.product((0.25, 0.5, 1.0), ("mean", "sum")):
            pols += [Policy("fuse", "uni", lam=l, fuse="cpoe", labels=lab, agg=a),
                     Policy("as", "uni", lam=l, fuse="cpoe", labels=lab, agg=a)]
    for gr in ("knn10", "g+knn10"):
        pols += [Policy("evidence", "uni", lam=l, graph=gr) for l in (1.0, 2.0)]
        pols += [Policy("compat", "uni", lam=l, graph=gr) for l in (1.0, 2.0)]
    return list(dict.fromkeys(pols))


def planb_pilot_grid() -> List[Policy]:
    """Small first look at the planb families (no labels, uniform weights)."""
    pols = [Policy("as"), Policy("evidence", "gcn", lam=2.0), Policy("evidence", "uni", lam=2.0),
            Policy("fuse_own", "uni", lam=0.5)]
    pols += [Policy("compat", "uni", lam=l, hops=h, agg=a)
             for l, h, a in itertools.product((1.0, 2.0, 3.0), (1, 2), ("mean", "sum"))]
    pols += [Policy("compat_own", "uni", lam=l, agg=a) for l, a in itertools.product((0.5, 1.0), ("mean", "sum"))]
    pols += [Policy("evidence", "uni", lam=2.0, graph="knn10"), Policy("compat", "uni", lam=2.0, graph="knn10")]
    return pols


def planb_emb_grid() -> List[Policy]:
    """Similarity-gated evidence: graph (and graph + angle-kNN) neighbors weighted by
    the cosine similarity of their PQC angles to the node's, next to the references."""
    pols = [Policy("as"), Policy("evidence", "gcn", lam=2.0), Policy("evidence", "uni", lam=2.0, graph="knn10"),
            Policy("evidence", "uni", lam=2.0, graph="g+knn10")]
    for w, l, gr, a in itertools.product(("emb", "emb4"), (1.0, 2.0, 3.0), ("g", "g+knn10", "knn10"), ("mean", "shrink")):
        pols.append(Policy("evidence", w, lam=l, graph=gr, agg=a))
    return pols


GRIDS = {"full": screening_grid, "compact": compact_grid, "planb": planb_grid, "planb_pilot": planb_pilot_grid,
         "planb_emb": planb_emb_grid}


def fixed_controls(pols: List[Policy], K: int) -> List[Policy]:
    """Fixed-shot policies (plain and with every fusion used by `pols`)."""
    out = [Policy("fixed", fixed_stage=k) for k in range(K)]
    for p in pols:
        if p.fuse != "none":
            out += [Policy("fixed", p.weights, lam=p.lam, fuse=p.fuse, labels=p.labels, hops=p.hops, fixed_stage=k,
                           agg=p.agg, graph=p.graph) for k in range(K)]
    return list(dict.fromkeys(out))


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
    m = build_model(cfg, x.shape[1], n_classes, "mlp", "quantum", dataset)
    m.load_state_dict(safe_load(path))
    m.eval()
    with torch.no_grad():
        return m.angles(torch.as_tensor(x, dtype=torch.float32), torch.empty((2, 0), dtype=torch.long)).numpy().astype(np.float64)


def simulate(cfg: Dict, dataset: str, seed: int, pols: List[Policy], phase: Dict, out_csv: str) -> None:
    stages = [int(s) for s in cfg["adaptive_shots"]["stages"]]
    K = len(stages)
    ctx = load_context(cfg, dataset, seed, str(cfg["runs"]["encoders"][0]))
    if any(p.graph.split("+")[-1].startswith("m") and "knn" in p.graph for p in pols):  # mknn, ml2knn, ml1knn
        ctx.alt_angles = mlp_angles(cfg, dataset, seed, ctx.x, ctx.n_classes)
    g = NeighborGraph(ctx, stages)
    base = int(phase["random_seed_base"])
    cal_err = calibration_errors(ctx, stages, int(cfg["adaptive_shots"]["calibration_reps"]), base + 1)
    deltas = {q: deltas_for(cal_err, q) for q in Q_GRID}
    reps = int(phase["reps"])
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
    f_pols = fixed_controls(pols, K)
    for pol in dict.fromkeys(q_pols + [Policy("as")]):
        record(pol, float("nan"), -1, analytic_prediction(pol, g), None)
    ncfg = cfg["neighbor_study"]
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
    """Per (dataset, seed, policy): metric gain over AS (and over as+same-fusion) at matched budgets."""
    cv = curves(df)
    cv = cv[cv.q.notna()]
    rows = []
    for (ds, seed), grp in cv.groupby(["dataset", "seed"]):
        B = np.asarray(budgets[ds], dtype=float)
        ref = grp[grp.policy == "as"]
        ref_acc, ref_dis = interp_at(ref, B, f"{split}_acc"), interp_at(ref, B, f"{split}_dis")
        for pol, c in grp.groupby("policy"):
            acc, dis = interp_at(c, B, f"{split}_acc"), interp_at(c, B, f"{split}_dis")
            ctrl_acc = np.full_like(B, np.nan)
            if "+lin(" in pol or "+poe(" in pol:
                ctrl_name = "as" + pol[pol.index("+"):]
                ctrl = grp[grp.policy == ctrl_name]
                if len(ctrl):
                    ctrl_acc = interp_at(ctrl, B, f"{split}_acc")
            for b, a, d, ra, rd, ca in zip(B, acc, dis, ref_acc, ref_dis, ctrl_acc):
                rows.append({"dataset": ds, "seed": seed, "policy": pol, "family": c.family.iloc[0], "budget": b,
                             "acc": a, "gain_acc_vs_as": a - ra, "gain_fid_vs_as": rd - d,
                             "gain_acc_vs_posthoc": a - ca})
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
    policies with coverage < 1 are averaged over a different budget set and must
    not be ranked against fully covered ones.
    """
    s = g.groupby(["dataset", "policy", "family"]).agg(
        gain_acc=("gain_acc_vs_as", "mean"), gain_fid=("gain_fid_vs_as", "mean"),
        gain_vs_posthoc=("gain_acc_vs_posthoc", "mean"), coverage=("acc", lambda v: v.notna().mean())).reset_index()
    per_seed = g.groupby(["dataset", "policy", "seed"]).gain_acc_vs_as.mean().groupby(["dataset", "policy"]).min()
    return s.merge(per_seed.rename("min_seed_gain_acc").reset_index(), on=["dataset", "policy"])


CONTROL_FAMILIES = ("as", "as+lin", "as+poe")


def select_policies(screen_dir: str | List[str], drop_families: List[str]) -> List[Policy]:
    """Best VALIDATION config per (family, uses-labels), fully covered budgets only.

    Families in `drop_families` (config neighbor_study.drop_families, decided from
    the screening results; for Cora/CiteSeer degree and agree_strict) are not
    confirmed. Fusion policies bring their post-hoc AS control. Several screening
    directories (neighbor_study.select_from) are pooled: the mean validation gain
    over all their datasets selects one configuration for every graph.
    """
    dirs = [screen_dir] if isinstance(screen_dir, str) else screen_dir
    v = pd.concat([pd.read_csv(os.path.join(d, "summary_val.csv")).assign(src=d) for d in dirs], ignore_index=True)
    v["dataset"] = v.src + ":" + v.dataset
    v = v[~v.policy.isin(set(v[v.coverage < 1].policy))]
    b = v.groupby(["policy", "family"]).gain_acc.mean().reset_index()
    b = b[~b.family.isin(CONTROL_FAMILIES + tuple(drop_families))]
    b["labels"] = b.policy.str.contains(r"\+labels")
    chosen = set(b.sort_values("gain_acc", ascending=False).groupby(["family", "labels"]).head(1).policy)
    grid = {p.name: p for p in screening_grid() + compact_grid() + planb_grid()}
    pols = [Policy("as")] + [grid[n] for n in sorted(chosen)]
    for p in list(pols):
        if p.fuse != "none":
            pols.append(replace(p, rule="as", alpha=0.0, beta=0.0, tau=0.0))
    # Rewired-neighbor control for every neighbor-aware candidate (homophily check).
    pols += [replace(p, rewire=True) for p in list(pols) if p.uses_neighbors]
    return list(dict.fromkeys(pols))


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

    gap_closed   : accuracy gain / (analytic accuracy - AS accuracy), own-prediction rules
    shot_saving  : share of AS's budget saved while matching AS accuracy
    rewired_gain : the same rule with randomly rewired neighbors (homophily control)
    """
    ps = gains.groupby(["dataset", "policy", "seed"])[["gain_acc_vs_as", "gain_fid_vs_as", "gain_acc_vs_posthoc"]].mean()
    out = ps.groupby(["dataset", "policy"]).agg(
        gain_acc=("gain_acc_vs_as", "mean"), gain_acc_sd=("gain_acc_vs_as", "std"),
        seeds_positive=("gain_acc_vs_as", lambda v: int((v > 0).sum())),
        gain_fid=("gain_fid_vs_as", "mean"), gain_vs_posthoc=("gain_acc_vs_posthoc", "mean"))
    sav = match.groupby(["dataset", "policy", "seed"]).shot_saving.mean().groupby(["dataset", "policy"])
    out = out.join(sav.mean().rename("shot_saving")).join(sav.min().rename("shot_saving_worst_seed")).reset_index()
    an = df[(df.rep < 0) & (df.policy == "as")].groupby("dataset").test_acc.mean()
    as_acc = gains[gains.policy == "as"].groupby("dataset").acc.mean()
    out["gap_closed"] = out.apply(lambda r: r.gain_acc / (an[r.dataset] - as_acc[r.dataset]), axis=1)
    base = out.set_index(["dataset", "policy"]).gain_acc
    out["rewired_gain"] = [base.get((d, p + "+rewired"), np.nan) for d, p in zip(out.dataset, out.policy)]
    return out.sort_values(["dataset", "gain_acc"], ascending=[True, False])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "select", "analyze"])
    ap.add_argument("--config", default="config/planb_gcn.yaml")
    ap.add_argument("--phase", choices=["screen", "final"], default="screen")
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--grid", help="override the screening grid of the phase")
    ap.add_argument("--tag", help="output subdirectory instead of the phase name (e.g. a pilot run)")
    ap.add_argument("--policies", help="policy list (JSON) for the final phase instead of <output_dir>/selected_policies.json")
    args = ap.parse_args()
    limit_threads()
    cfg = load_config(args.config)
    ncfg = cfg["neighbor_study"]
    phase = ncfg[args.phase]
    odir = os.path.join(str(ncfg["output_dir"]), args.tag or args.phase)

    if args.cmd == "select":
        src = ncfg.get("select_from") or os.path.join(str(ncfg["output_dir"]), "screen")
        pols = select_policies(src, list(ncfg.get("drop_families", [])))
        # Fixed references confirmed regardless of screening (e.g. the configuration
        # proposed in an earlier study), with their rewired controls.
        extra = [Policy(**d) for d in ncfg.get("extra_policies", [])]
        pols = list(dict.fromkeys(pols + extra + [replace(p, rewire=True) for p in extra if p.uses_neighbors]))
        path = os.path.join(str(ncfg["output_dir"]), "selected_policies.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump([p.as_dict() for p in pols], f, indent=2)
        print(f"[neighbor_study] selected {len(pols)} policies -> {path}")
        for p in pols:
            print("  ", p.name)
        return

    if args.cmd == "run":
        if args.phase == "screen":
            pols = GRIDS[args.grid or str(phase.get("grid", "full"))]()
        else:
            with open(args.policies or os.path.join(str(ncfg["output_dir"]), "selected_policies.json"), encoding="utf-8") as f:
                pols = [Policy(**{k: v for k, v in d.items() if k != "name"}) for d in json.load(f)]
        simulate(cfg, args.dataset, int(args.seed), pols, phase, os.path.join(odir, f"{args.dataset}_seed{args.seed}.csv"))
        return

    import glob
    df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(odir, "*_seed*.csv")))], ignore_index=True)
    budgets = default_budgets(df)
    print(f"[neighbor_study] budgets (pool-average shots): { {k: [round(b) for b in v] for k, v in budgets.items()} }")
    for split in ("val", "test"):
        g = matched_gains(df, budgets, split)
        g.to_csv(os.path.join(odir, f"gains_{split}.csv"), index=False)
        summarize(g).to_csv(os.path.join(odir, f"summary_{split}.csv"), index=False)
    match = shots_to_match(df, "test")
    match.to_csv(os.path.join(odir, "shots_to_match_test.csv"), index=False)
    if args.phase == "final":
        rep = report(df, g, match)
        rep.to_csv(os.path.join(odir, "report_test.csv"), index=False)
        show = rep[~rep.policy.str.endswith("+rewired")].copy()
        for c in ("gain_acc", "gain_acc_sd", "gain_fid", "gain_vs_posthoc", "rewired_gain"):
            show[c] = (show[c] * 100).round(2)
        for c in ("shot_saving", "shot_saving_worst_seed", "gap_closed"):
            show[c] = (show[c] * 100).round(1)
        pd.set_option("display.width", 250)
        print("[neighbor_study] TEST report (accuracy in %p vs AS at matched budgets; savings/gap in %)")
        print(show.to_string(index=False))
    print(f"[neighbor_study] wrote gains/summary to {odir}")


if __name__ == "__main__":
    main()
