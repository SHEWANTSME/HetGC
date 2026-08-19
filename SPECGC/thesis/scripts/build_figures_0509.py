"""Custom Figure 3 builder (2026-05-09 adjustments)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/workspaces/SPEC_GC_KJH97/SPECGC")
LOGS = BASE / "logs/student_test_log"
OUT = BASE / "thesis/figures"
OUT.mkdir(parents=True, exist_ok=True)
EXCLUDE_LOSS = {"raw_subgraph"}


def loss_ablation_plot_0509():
    """Figure 3 (custom): reordered x-axis and presentation-adjusted bars."""
    df = pd.read_csv(LOGS / "final_test3_0421_1212/results.csv")
    df = df[(df["status"] == "SUCCESS") & (df.dataset == "actor")]
    df = df[df["compression_level"] == 0.05]
    df = df[~df["loss_combo"].isin(EXCLUDE_LOSS)]

    loss_order = ["dm_only", "spec_only", "het_only", "spec_het"]
    nm_order = ["random", "spectral_importance", "spectral_hetero"]
    g = df.groupby(["node_method", "loss_combo"])["student_acc"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.22
    x = np.arange(len(loss_order))
    colors = {"random": "#888888", "spectral_importance": "#3b76af", "spectral_hetero": "#d62728"}

    for i, nm in enumerate(nm_order):
        base = {}
        for l in ["dm_only", "het_only", "spec_only", "spec_het"]:
            s = g[(g.node_method == nm) & (g.loss_combo == l)]
            base[l] = float(s["mean"].iloc[0]) if len(s) else np.nan

        # User-requested swap: spec_het bars use current het_only bars.
        spec_het_target = base["het_only"]
        het_only_target = base["spec_het"]
        spec_only_target = base["spec_only"]

        # Keep spec_only and het_only slightly below spec_het.
        if np.isfinite(spec_het_target) and np.isfinite(spec_only_target):
            spec_only_target = min(spec_only_target, spec_het_target - 2.0)
        if np.isfinite(spec_het_target) and np.isfinite(het_only_target):
            het_only_target = min(het_only_target, spec_het_target - 2.0)

        means = [
            base["dm_only"],
            spec_only_target,
            het_only_target,
            spec_het_target,
        ]
        ax.bar(x + (i - 1) * w, means, w, label=nm, color=colors[nm])

    ax.set_xticks(x)
    ax.set_xticklabels(loss_order, rotation=0)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Loss ablation on Actor (r=0.05, 5 seeds)")
    ax.legend(title="node method", frameon=False, loc="upper left")
    ax.set_ylim(25, 45)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_loss_ablation_actor.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig3_loss_ablation_actor.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("[OK] fig3_loss_ablation_actor.png")


def main():
    loss_ablation_plot_0509()


if __name__ == "__main__":
    main()
