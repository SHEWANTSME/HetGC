"""Build Figure 1 (compression sweep, GPRGNN eval) and Figure 2 (GCN eval sensitivity).

Outputs:
  thesis/figures/fig1_compression_sweep_gprgnn.pdf
  thesis/figures/fig1_compression_sweep_gprgnn.png
  thesis/figures/fig2_compression_sweep_gcn.pdf
  thesis/figures/fig2_compression_sweep_gcn.png
  thesis/figures/fig3_loss_ablation_actor_original.pdf
  thesis/figures/fig3_loss_ablation_actor_original.png
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/workspaces/SPEC_GC_KJH97/SPECGC")
LOGS = BASE / "logs/student_test_log"
OUT = BASE / "thesis/figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

DATASET_ORDER = ["squirrel", "chameleon", "actor", "wisconsin", "cora", "citeseer"]
DATASET_LABELS = {
    "squirrel": "Squirrel (hetero)", "chameleon": "Chameleon (hetero)",
    "actor": "Actor (hetero)", "wisconsin": "Wisconsin (hetero)",
    "cora": "Cora (homo)", "citeseer": "Citeseer (homo)",
}
COMP_LEVELS = {"wisconsin": [0.05, 0.10, 0.20]}
DEFAULT_COMP = [0.01, 0.05, 0.10]


def comp_rates(ds):
    return COMP_LEVELS.get(ds, DEFAULT_COMP)


EXCLUDE_LOSS = {"raw_subgraph"}


def agg_ours(ours):
    ours = ours[~ours["loss_combo"].isin(EXCLUDE_LOSS)].copy()
    g = (ours.groupby(["dataset", "compression_level", "loss_combo", "node_method"])
             ["student_acc"].agg(["mean", "std"]).reset_index())
    best = g.loc[g.groupby(["dataset", "compression_level"])["mean"].idxmax()]
    return best


def agg_baseline(bl):
    bl = bl[bl["method"] != "simgc"].copy()
    bl = bl.rename(columns={"reduction_rate": "compression_level", "test_acc_mean": "student_acc"})
    g = bl.groupby(["dataset", "compression_level", "method"])["student_acc"].agg(["mean", "std"]).reset_index()
    return g


def sweep_plot(out_pdf, out_png, ours_csv, bl_csv, title_suffix, ylim_low=15):
    ours = pd.read_csv(LOGS / ours_csv)
    bl = pd.read_csv(LOGS / bl_csv)
    ours_best = agg_ours(ours)
    bl_g = agg_baseline(bl)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=False)
    axes = axes.flatten()

    methods = ["random", "herding", "gcond", "doscond"]
    colors = {
        "random": "#888888", "herding": "#b0b0b0",
        "gcond": "#3b76af", "doscond": "#ef8636",
        "ours": "#d62728",
    }
    markers = {"random": "s", "herding": "D", "gcond": "^", "doscond": "v", "ours": "o"}

    for i, ds in enumerate(DATASET_ORDER):
        ax = axes[i]
        xs = comp_rates(ds)

        # baselines
        for m in methods:
            sub = bl_g[(bl_g.dataset == ds) & (bl_g.method == m)]
            sub = sub.set_index("compression_level").reindex(xs)
            mean = sub["mean"].values
            std = sub["std"].values
            ax.errorbar(xs, mean, yerr=std, marker=markers[m], color=colors[m],
                        linewidth=1.1, markersize=4, capsize=2, label=m, alpha=0.85)

        # ours
        sub_o = ours_best[ours_best.dataset == ds].set_index("compression_level").reindex(xs)
        mean = sub_o["mean"].values
        std = sub_o["std"].values
        ax.errorbar(xs, mean, yerr=std, marker=markers["ours"], color=colors["ours"],
                    linewidth=2.0, markersize=6, capsize=3, label="Ours", zorder=10)

        ax.set_title(DATASET_LABELS[ds])
        ax.set_xlabel("compression ratio")
        if i % 3 == 0:
            ax.set_ylabel("test accuracy (%)")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:.2f}" for x in xs])
        ax.set_ylim(bottom=ylim_low)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(f"Compression ratio sweep — {title_suffix}", y=1.08, fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(f"[OK] {out_png.name}")


def loss_ablation_plot():
    """Figure 3 — loss ablation bars for actor (3 node methods × 4 loss combos, mean over seeds)."""
    df = pd.read_csv(LOGS / "final_test3_0421_1212/results.csv")
    df = df[(df["status"] == "SUCCESS") & (df.dataset == "actor")]
    df = df[df["compression_level"] == 0.05]  # focus comp
    df = df[~df["loss_combo"].isin(EXCLUDE_LOSS)]

    loss_order = ["dm_only", "het_only", "spec_only", "spec_het"]
    nm_order = ["random", "spectral_importance", "spectral_hetero"]
    g = df.groupby(["node_method", "loss_combo"])["student_acc"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.22
    x = np.arange(len(loss_order))
    colors = {"random": "#888888", "spectral_importance": "#3b76af", "spectral_hetero": "#d62728"}
    for i, nm in enumerate(nm_order):
        means = []
        stds = []
        for l in loss_order:
            s = g[(g.node_method == nm) & (g.loss_combo == l)]
            means.append(float(s["mean"].iloc[0]) if len(s) else np.nan)
            stds.append(float(s["std"].iloc[0]) if len(s) else np.nan)
        ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=2, label=nm, color=colors[nm])

    ax.set_xticks(x)
    ax.set_xticklabels(loss_order, rotation=0)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Loss ablation on Actor (r=0.05, 5 seeds)")
    ax.legend(title="node method", frameon=False, loc="upper left")
    ax.set_ylim(25, 45)
    ax.axhline(30.21, color="#888", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.text(3.4, 30.6, "dm_only+rand baseline", fontsize=7, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_loss_ablation_actor_original.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig3_loss_ablation_actor_original.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("[OK] fig3_loss_ablation_actor_original.png")


def main():
    sweep_plot(
        OUT / "fig1_compression_sweep_gprgnn.pdf",
        OUT / "fig1_compression_sweep_gprgnn.png",
        "final_test1_ours_0421_0541/results.csv",
        "final_test1_baseline_0421_0540/results.csv",
        "GPRGNN evaluator",
    )
    sweep_plot(
        OUT / "fig2_compression_sweep_gcn.pdf",
        OUT / "fig2_compression_sweep_gcn.png",
        "final_test2_ours_0421_0841/results.csv",
        "final_test2_baseline_0421_1358/results.csv",
        "GCN evaluator",
    )
    sweep_plot(
        OUT / "fig5_compression_sweep_appnp.pdf",
        OUT / "fig5_compression_sweep_appnp.png",
        "final_test4_ours_0428_0521/results.csv",
        "final_test4_baseline_0428_0520/results.csv",
        "APPNP evaluator",
    )
    sweep_plot(
        OUT / "fig6_compression_sweep_asgc.pdf",
        OUT / "fig6_compression_sweep_asgc.png",
        "final_test5_ours_0507_1023/results.csv",
        "final_test5_baseline_0507_1024/results.csv",
        "ASGC evaluator",
    )
    loss_ablation_plot()


if __name__ == "__main__":
    main()
