"""Figure for the neighbor-aware adaptive-shot confirmation run.

Top row   : test accuracy vs pool-average shots (mean over seeds) per dataset,
            repository AS vs the best neighbor-aware rules, with fixed-shot
            points and the analytic ceiling for reference.
Bottom row: shots saved while matching AS accuracy at AS's operating points,
            net of AS's own value under the same procedure (mean +- SD over seeds).

Usage: python -m src.plot_neighbor_study [--config config/baseline.yaml]
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_config
from .neighbor_study import curves

# Reference categorical palette (validated, fixed order) + chart ink.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
POLICIES = [  # (policy name, label, color) - color follows the entity in every panel
    ("as", "AS (저장소 방식)", "#2a78d6"),
    ("evidence|gcn|lam=2", "evidence", "#eb6834"),
    ("fuse_own|uni*bhat|lam=0.8", "fuse_own", "#1baf7a"),
    ("agree_scale|uni*conf|alpha=2", "agree_scale", "#eda100"),
    ("agree_gate|emb*conf|beta=0.1|tau=0.75", "agree_gate", "#e87ba4"),
]
# fuse_own's curve coincides with evidence's within ~0.03%p, so the top row shows
# agree_scale instead; fuse_own still appears in the saving bars.
CURVE_POLICIES = [POLICIES[0], POLICIES[1], POLICIES[3]]
TITLES = {"cora": "Cora", "citeseer": "CiteSeer", "actor": "Actor", "amazon_ratings": "Amazon-ratings"}
SLOTS = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def pick_policies(fdir: str, available: set):
    """The Cora/CiteSeer policy set if present, else the best own-prediction policy
    per family from report_test.csv (mean accuracy gain over datasets), up to four."""
    if all(name in available for name, _, _ in POLICIES):
        return POLICIES, CURVE_POLICIES
    rep = pd.read_csv(os.path.join(fdir, "report_test.csv"))
    rep = rep[~rep.policy.str.contains(r"\+rewired|\+lin\(|\+poe\(") & (rep.policy != "as")]
    rep = rep[rep.policy.isin(available)]
    mean = rep.groupby("policy").gain_acc.mean().sort_values(ascending=False)
    chosen, families = [], set()
    for name in mean.index:
        fam = name.split("|")[0]
        if fam not in families:
            chosen.append(name)
            families.add(fam)
        if len(chosen) == len(SLOTS):
            break
    pols = [POLICIES[0]] + [(n, n.split("|")[0], c) for n, c in zip(chosen, SLOTS)]
    return pols, pols[:3]


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/baseline.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fdir = os.path.join(str(cfg["neighbor_study"]["output_dir"]), "final")
    df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(fdir, "*_seed*.csv")))], ignore_index=True)
    match = pd.read_csv(os.path.join(fdir, "shots_to_match_test.csv"))
    cv = curves(df)
    policies, curve_policies = pick_policies(fdir, set(df.policy))
    datasets = [d for d in cfg["data"]["datasets"] if d in set(df.dataset)]

    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "DejaVu Sans"]
    fig, axes = plt.subplots(2, len(datasets), figsize=(6 * len(datasets), 8.6),
                             gridspec_kw={"height_ratios": [1.35, 1]}, squeeze=False)
    fig.patch.set_facecolor(SURFACE)

    for col, ds in enumerate(datasets):
        ax = axes[0, col]
        style_axes(ax)
        d = cv[cv.dataset == ds]
        an = df[(df.dataset == ds) & (df.rep < 0) & (df.policy == "as")].test_acc.mean() * 100
        ax.axhline(an, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(1024, an + 0.08, f"analytic {an:.1f}", color=INK2, fontsize=8.5, ha="right", va="bottom")
        fx = d[d.q.isna() & d.policy.str.match(r"^fixed\[\d\]$")].groupby("policy")[["pool_shots", "test_acc"]].mean()
        ax.plot(fx.pool_shots, fx.test_acc * 100, color=MUTED, linewidth=1.2, marker="s", markersize=5,
                label="고정 shot (128/256/512/1024)", zorder=2)
        for rank, (name, label, color) in enumerate(curve_policies):
            c = d[(d.policy == name) & d.q.notna()].groupby("q")[["pool_shots", "test_acc"]].mean()
            c = c.sort_values("pool_shots")
            ax.plot(c.pool_shots, c.test_acc * 100, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, zorder=3)
            # Direct labels: first neighbor rule above its peak, second below its peak
            # (the peaks can be close), AS mid-curve below the line.
            if name == "as":
                i = int(np.argmin(np.abs(c.pool_shots.to_numpy() - 300)))
                xy, off, ha = (c.pool_shots.iloc[i], c.test_acc.iloc[i] * 100), (8, -10), "left"
            else:
                i = int(np.argmax(c.test_acc.to_numpy()))
                dy = 9 if rank == 1 else -12
                xy, off, ha = (c.pool_shots.iloc[i], c.test_acc.iloc[i] * 100), (0, dy), "center"
            ax.annotate(label, xy, xytext=off, textcoords="offset points", ha=ha, va="center",
                        color=INK, fontsize=9, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks([128, 256, 512, 1024])
        ax.set_xticklabels(["128", "256", "512", "1024"])
        ax.set_xlim(118, 1100)
        lo = fx.test_acc.min() * 100
        ax.set_ylim(lo - 0.4, an + 0.7)
        ax.set_xlabel("노드당 평균 shot 수 (측정 노드 전체 기준, log 축)", color=INK2, fontsize=9.5)
        ax.set_ylabel("test 정확도 (%)", color=INK2, fontsize=9.5)
        ax.set_title(f"{TITLES.get(ds, ds)}: shot 수 대비 정확도", color=INK, fontsize=12, loc="left", pad=10)
        if col == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK2)

        # Bottom: net shot saving at matched AS accuracy.
        ax = axes[1, col]
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        m = match[match.dataset == ds]
        per_seed = m.groupby(["policy", "seed"]).shot_saving.mean().unstack("policy")
        net = per_seed.sub(per_seed["as"], axis=0) * 100
        names = policies[1:]
        y = np.arange(len(names))[::-1]
        means = [net[n].mean() for n, _, _ in names]
        sds = [net[n].std(ddof=1) for n, _, _ in names]
        ax.barh(y, means, height=0.62, color=[c for _, _, c in names], xerr=sds,
                error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3}, zorder=3)
        span = max(max(abs(m) + s for m, s in zip(means, sds)), 1.0)
        for yi, mu, sd in zip(y, means, sds):
            x = mu + sd + 0.03 * span if mu >= 0 else mu - sd - 0.03 * span
            ax.text(x, yi, f"{mu:.0f}%", va="center", ha="left" if mu >= 0 else "right", color=INK, fontsize=9.5)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for _, lab, _ in names], color=INK2, fontsize=9.5)
        ax.set_xlim(min(0.0, min(m - s for m, s in zip(means, sds)) * 1.3), max(0.0, max(m + s for m, s in zip(means, sds))) * 1.25 + 1)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_xlabel("AS와 같은 정확도를 낼 때 아낀 shot (% of AS 예산)", color=INK2, fontsize=9.5)
        ax.set_title(f"{TITLES.get(ds, ds)}: AS 대비 아낀 shot", color=INK, fontsize=12, loc="left", pad=10)

    fig.text(0.01, 0.005,
             "GCN + 8큐빗 PQC, seed 5개 × 측정 반복 20회 평균 (test 노드). 아래: AS의 q=0.7~0.999 운영점 6곳에서 AS 정확도를 맞추는 데 필요한 shot을 "
             "역보간, 같은 계산에서 AS 자신이 얻는 값을 뺀 순 절감률. 오차막대 = seed 간 SD."
             + ("\n위: fuse_own 곡선은 evidence와 거의 겹쳐(차이 ~0.03%p) 생략. evidence 곡선이 ~230 shot에서 시작하는 것은 "
                "이웃과 어긋나는 노드가 기준을 아무리 낮춰도 계속 측정되기 때문." if policies is POLICIES else ""),
             color=MUTED, fontsize=8, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.2, w_pad=2.5)
    # Sibling of the aggregation output, e.g. artifacts/summary -> artifacts/figures.
    odir = os.path.join(os.path.dirname(str(cfg["aggregation"]["output_dir"])), "figures")
    os.makedirs(odir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(odir, f"neighbor_adaptive_shots.{ext}"), dpi=180, facecolor=SURFACE)
    print(f"[plot] saved {odir}/neighbor_adaptive_shots.png/.pdf")


if __name__ == "__main__":
    main()
