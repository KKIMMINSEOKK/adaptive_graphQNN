"""Figure: evidence gain over AS vs homophily (robustness experiments).

Left : x = adjusted label homophily of the graph. GCN + VQC retrained on Cora with
       0-100% of edges rewired, MLP + VQC on the same graphs (one model, only the
       policies' neighbor graph changes), and the four real datasets.
Right: original Cora/CiteSeer models; only the neighbor lists read by the
       policies are rewired (x = rewired share of neighbor slots).

Usage: python -m src.plot_robustness
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .plot_neighbor_study import AXIS, INK, INK2, MUTED, SURFACE, style_axes

EVIDENCE = "evidence|gcn|lam=2"
GCN, MLP, REAL, CORA, CITESEER = "#2a78d6", "#eb6834", "#1baf7a", "#2a78d6", "#eb6834"
REWIRED = ["cora", "cora_rw25", "cora_rw50", "cora_rw75", "cora_rw100"]


def gain(report: str, policy: str) -> pd.DataFrame:
    r = pd.read_csv(report)
    r = r[r.policy == policy].set_index("dataset")
    return r[["gain_acc", "gain_acc_sd", "seeds_positive"]] * [100, 100, 1]


def main() -> None:
    stats = pd.concat([pd.read_csv(p, index_col=0) for p in (
        "artifacts/robustness/cora_rewire/summary/graph_stats.csv",
        "artifacts/heterophily/summary/graph_stats.csv")])
    adj = stats.adj_h.to_dict()
    adj.update({"cora": 0.771, "citeseer": 0.671})  # artifacts/summary has no graph_stats for these

    gcn = pd.concat([gain("artifacts/neighbor_study/final/report_test.csv", EVIDENCE).loc[["cora"]],
                     gain("artifacts/robustness/cora_rewire/neighbor_study/final/report_test.csv", EVIDENCE)])
    mlp = gain("artifacts/robustness/cora_mlp/neighbor_study/final/report_test.csv", EVIDENCE)
    real = pd.concat([gain("artifacts/neighbor_study/final/report_test.csv", EVIDENCE),
                      gain("artifacts/heterophily/neighbor_study/final/report_test.csv", "evidence|uni|lam=2")])

    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0]
    style_axes(ax)
    ax.axhline(0, color=AXIS, linewidth=1)
    for df, color, label in ((gcn, GCN, "GCN + VQC (그래프마다 재학습)"), (mlp, MLP, "MLP + VQC (그래프 미사용, 같은 모델)")):
        x = [adj[d] for d in REWIRED]
        ax.errorbar(x, df.loc[REWIRED, "gain_acc"], yerr=df.loc[REWIRED, "gain_acc_sd"], color=color, linewidth=2,
                    marker="o", markersize=6, markeredgecolor=SURFACE, capsize=3, elinewidth=1, label=label, zorder=3)
    ax.annotate("100% 재연결: GCN이 거의 한 클래스만 예측\n(정확도 30.6%) → 이웃 일치가 정보 없이 높음",
                (adj["cora_rw100"], gcn.loc["cora_rw100", "gain_acc"]), xytext=(18, 52), textcoords="offset points",
                fontsize=8.5, color=INK2, arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    for d, lab in (("cora", "Cora"), ("citeseer", "CiteSeer"), ("amazon_ratings", "Amazon-ratings"), ("actor", "Actor")):
        ax.scatter(adj[d], real.loc[d, "gain_acc"], s=70, marker="D", color=REAL, edgecolor=SURFACE, zorder=4,
                   label="실제 데이터셋 (GCN)" if d == "cora" else None)
        ax.annotate(lab, (adj[d], real.loc[d, "gain_acc"]), xytext=(7, -12 if d == "cora" else 6),
                    textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("그래프의 보정 homophily (재연결 Cora: 원본, 25/50/75/100%)", color=INK2, fontsize=9.5)
    ax.set_ylabel("evidence의 AS 대비 정확도 이득 (%p)", color=INK2, fontsize=9.5)
    ax.set_title("homophily에 따른 evidence 이득", color=INK, fontsize=12, loc="left", pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)

    ax = axes[1]
    style_axes(ax)
    ax.axhline(0, color=AXIS, linewidth=1)
    pr = pd.read_csv("artifacts/robustness/policy_rewire/final/report_test.csv")
    for ds, color, label in (("cora", CORA, "Cora"), ("citeseer", CITESEER, "CiteSeer")):
        xs, ys, es = [], [], []
        for f, suffix in ((0.0, ""), (0.25, "+rewired0.25"), (0.5, "+rewired0.5"), (0.75, "+rewired0.75"), (1.0, "+rewired")):
            row = pr[(pr.dataset == ds) & (pr.policy == EVIDENCE + suffix)].iloc[0]
            xs.append(f * 100); ys.append(row.gain_acc * 100); es.append(row.gain_acc_sd * 100)
        ax.errorbar(xs, ys, yerr=es, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                    capsize=3, elinewidth=1, label=label, zorder=3)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK, fontweight="bold")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlim(-5, 115)
    ax.set_xlabel("정책이 보는 이웃 중 무작위로 바꾼 비율 (%) — 모델은 원래 그래프로 학습", color=INK2, fontsize=9.5)
    ax.set_ylabel("evidence의 AS 대비 정확도 이득 (%p)", color=INK2, fontsize=9.5)
    ax.set_title("이웃 정보만 망가뜨렸을 때", color=INK, fontsize=12, loc="left", pad=10)

    fig.text(0.01, 0.01, "evidence (GCN 정규화 가중치, λ=2; Amazon/Actor는 evidence|uni|λ=2), seed 5개 × 반복 20회, test 노드. "
             "같은 예산(AS의 q=0.7~0.999 운영점)에서 비교. 오차막대 = seed 간 SD.", color=MUTED, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    odir = "artifacts/robustness/figures"
    os.makedirs(odir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(odir, f"evidence_vs_homophily.{ext}"), dpi=180, facecolor=SURFACE)
    print(f"[plot] saved {odir}/evidence_vs_homophily.png/.pdf")


if __name__ == "__main__":
    main()
