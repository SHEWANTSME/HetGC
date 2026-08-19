"""Build Figure 4 (v2): post-condensation eigenvalue distribution comparison.

Compare four spectra per dataset at r=0.05, seed=42:
  1) L_orig on original graph
  2) L_HetGC,spec_het (bypass=0, lambda_spec=lambda_het=1)
  3) L_HetGC,raw (bypass=1)
  4) L_GCond (pre-saved reduced graph in checkpoints/reduced_graph/gcond)

Outputs:
  - thesis/figures/fig4_spectrum_preservation.png
  - thesis/figures/fig4_spectrum_preservation.pdf
  - thesis/figures/fig4_spectrum_preservation_subplots.png
  - thesis/figures/fig4_spectrum_preservation_subplots.pdf
  (subplots: one histogram per cell, 6 datasets × 4 methods)
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt

BASE_DIR = Path("/workspaces/SPEC_GC_KJH97/SPECGC")
sys.path.insert(0, str(BASE_DIR))

from run_strategy_with_student import (  # noqa: E402
    set_seed,
    load_data_and_teacher,
    run_condensation,
    AdvancedCondensationConfig,
)


DATASETS = [
    "cora",
    "citeseer",
    "squirrel",
    "chameleon",
    "actor",
    "wisconsin",
]

RATIO = 0.05
SEED = 42

GCOND_DIR = Path("/workspaces/SPEC_GC_KJH97/checkpoints/reduced_graph/gcond")
OUT_DIR = BASE_DIR / "thesis" / "figures"
OUT_PNG = OUT_DIR / "fig4_spectrum_preservation.png"
OUT_PDF = OUT_DIR / "fig4_spectrum_preservation.pdf"
OUT_PNG_SUB = OUT_DIR / "fig4_spectrum_preservation_subplots.png"
OUT_PDF_SUB = OUT_DIR / "fig4_spectrum_preservation_subplots.pdf"

COL_SPECS = [
    ("orig", r"$L_{\mathrm{orig}}$", "steelblue"),
    ("spec_het", r"HetGC spec\_het", "seagreen"),
    ("raw", "HetGC raw", "darkorange"),
    ("gcond", "GCond", "firebrick"),
]


def to_dense(adj: torch.Tensor) -> torch.Tensor:
    if hasattr(adj, "is_sparse") and adj.is_sparse:
        return adj.to_dense()
    if hasattr(adj, "to_dense"):
        try:
            return adj.to_dense()
        except Exception:
            return adj
    return adj


def normalized_laplacian(adj: torch.Tensor) -> torch.Tensor:
    # Use absolute weights for signed safety, then symmetrize.
    A = to_dense(adj).float().abs()
    A = 0.5 * (A + A.t())
    A.fill_diagonal_(0.0)
    deg = A.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg.clamp(min=1e-8), -0.5)
    L = torch.eye(A.size(0), device=A.device) - deg_inv_sqrt.unsqueeze(1) * A * deg_inv_sqrt.unsqueeze(0)
    return L


def laplacian_eigvals(adj: torch.Tensor) -> np.ndarray:
    L = normalized_laplacian(adj).cpu()
    eigs = torch.linalg.eigvalsh(L)
    return eigs.numpy()


def build_args(
    dataset: str,
    n_selected: int,
    bypass: int,
    device: str,
    run_seed: int | None = None,
) -> SimpleNamespace:
    # Keep defaults aligned with run_strategy_with_student.py main().
    seed_use = int(SEED if run_seed is None else run_seed)
    args = SimpleNamespace()
    args.dataset = dataset
    args.seed = seed_use
    args.device = device

    args.spectral_enable_node_selection = 1
    args.spectral_n_selected_nodes = n_selected
    args.spectral_node_selection_method = "spectral_importance"
    args.spectral_use_sparse_adj = 1

    args.bypass_spectral_reconstruction = int(bypass)
    args.spectral_coeffs_init = 1.0

    args.teacher_ckpt = ""
    args.teacher_model = "GPRGNN"
    args.nlayers = 2
    args.dropout = 0.5
    args.teacher_hidden = 64

    args.student_loop = 3000
    args.student_lr = 0.01
    args.student_wd = 0.0005
    args.student_model_type = "gprgnn"

    # Use fixed split protocol from final tests.
    args.override_fixed_split = 0
    args.cv_kfold = 0
    args.cv_fold_index = 0
    args.split_seed = seed_use

    args.cond_epochs = 1000
    args.cond_lr = 0.01
    args.lambda_spec = 1.0
    args.lambda_het = 1.0
    args.lambda_kd = 0.0

    args.strategy = "spectral_subgraph"
    args.spectral_energy_retention = 0.95
    args.spectral_n_components = 100
    args.adj_sparsify_knn = 0
    args.adj_reconstruction = "raw"
    args.teacher_variant = "original"
    args.teacher_alpha = 0.1
    args.teacher_init = "PPR"
    args.teacher_dprate = 0.0
    args.teacher_grad_clip = 1.0
    args.student_hidden = 256
    args.student_mlp_layers = 2
    args.eval_every = 50
    args.split_val_size = 0.2
    args.split_test_size = 0.2
    return args


def get_n_selected(labels: torch.Tensor, n_total: int) -> int:
    n_classes = int(labels.max().item() + 1)
    return max(int(round(RATIO * n_total)), 3 * n_classes, 10)


def run_hetgc_condensation(args: SimpleNamespace) -> Dict[str, torch.Tensor]:
    config = AdvancedCondensationConfig.from_args(args)
    data, teacher_model, adj, _, feat, labels = load_data_and_teacher(args)
    if data is None:
        raise RuntimeError("Failed to load dataset")
    result = run_condensation(args, config, adj, feat, labels, teacher_model)
    if result is None:
        raise RuntimeError("run_condensation returned None")
    return {
        "adj_orig": adj.detach().cpu(),
        "labels": labels.detach().cpu(),
        "adj_syn": result["adj_syn"].detach().cpu(),
    }


def collect_dataset_spectrum(ds: str, device: str) -> Dict:
    """Return eigenvalues and flags for one dataset (overlay + subplot grids)."""
    print(f"\nDataset: {ds}")
    probe_args = build_args(ds, n_selected=10, bypass=0, device=device)
    _, _, adj_probe, _, _, labels_probe = load_data_and_teacher(probe_args)
    n_total = to_dense(adj_probe).size(0)
    n_s = get_n_selected(labels_probe, n_total)
    print(f"  n_total={n_total}, n_s={n_s}")

    eigs_orig = laplacian_eigvals(adj_probe)

    spec_args = build_args(ds, n_selected=n_s, bypass=0, device=device)
    try:
        spec_out = run_hetgc_condensation(spec_args)
        eigs_spec = laplacian_eigvals(spec_out["adj_syn"])
        spec_ok = True
    except Exception as e:
        print(f"  [WARN] spec_het failed: {e}")
        eigs_spec = np.array([])
        spec_ok = False

    raw_args = build_args(ds, n_selected=n_s, bypass=1, device=device)
    try:
        raw_out = run_hetgc_condensation(raw_args)
        eigs_raw = laplacian_eigvals(raw_out["adj_syn"])
        raw_ok = True
    except Exception as e:
        print(f"  [WARN] raw_subgraph failed: {e}")
        eigs_raw = np.array([])
        raw_ok = False

    gcond_path = GCOND_DIR / f"adj_{ds}_{RATIO:.2f}_{SEED}.pt"
    gcond_path_alt = GCOND_DIR / f"adj_{ds}_0.05_{SEED}.pt"
    if gcond_path.exists():
        gcond_adj = torch.load(gcond_path, map_location="cpu")
    elif gcond_path_alt.exists():
        gcond_adj = torch.load(gcond_path_alt, map_location="cpu")
    else:
        gcond_adj = None
        print(f"  [WARN] GCond file not found: {gcond_path_alt}")

    if gcond_adj is not None:
        eigs_gcond = laplacian_eigvals(gcond_adj)
        gcond_ok = True
    else:
        eigs_gcond = np.array([])
        gcond_ok = False

    row_ok = {
        "orig": True,
        "spec_het": spec_ok,
        "raw": raw_ok,
        "gcond": gcond_ok,
    }
    row_eigs = {
        "orig": eigs_orig,
        "spec_het": eigs_spec,
        "raw": eigs_raw,
        "gcond": eigs_gcond,
    }
    tag = []
    if not spec_ok:
        tag.append("spec_fail")
    if not raw_ok:
        tag.append("raw_fail")
    if not gcond_ok:
        tag.append("gcond_missing")

    return {
        "dataset": ds,
        "n_total": n_total,
        "eigs": row_eigs,
        "ok": row_ok,
        "tag": tag,
    }


def plot_overlay(rows: list, bins: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, row in enumerate(rows):
        ax = axes[i]
        ds = row["dataset"]
        n_total = row["n_total"]
        e = row["eigs"]
        ok = row["ok"]
        ax.hist(
            e["orig"],
            bins=bins,
            alpha=0.40,
            density=True,
            color="steelblue",
            edgecolor="white",
            linewidth=0.4,
            label=rf"$L_{{\mathrm{{orig}}}}$ (N={n_total})",
        )
        if ok["spec_het"]:
            ax.hist(
                e["spec_het"],
                bins=bins,
                alpha=0.50,
                density=True,
                color="seagreen",
                edgecolor="white",
                linewidth=0.4,
                label="HetGC spec_het",
            )
        if ok["raw"]:
            ax.hist(
                e["raw"],
                bins=bins,
                alpha=0.50,
                density=True,
                color="darkorange",
                edgecolor="white",
                linewidth=0.4,
                label="HetGC raw",
            )
        if ok["gcond"]:
            ax.hist(
                e["gcond"],
                bins=bins,
                alpha=0.50,
                density=True,
                color="firebrick",
                edgecolor="white",
                linewidth=0.4,
                label="GCond",
            )
        tag = row["tag"]
        suffix = f" ({','.join(tag)})" if tag else ""
        ax.set_title(f"{ds} (r={RATIO}){suffix}", fontsize=11)
        ax.set_xlabel("Eigenvalue $\\lambda$")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 2)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    plt.suptitle(
        "Eigenvalue distribution after condensation (r=0.05, seed=42)",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(OUT_PDF, bbox_inches="tight")
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[OK] saved: {OUT_PDF}")
    print(f"[OK] saved: {OUT_PNG}")


def plot_subplot_grid(rows: list, bins: np.ndarray) -> None:
    """One histogram per cell: datasets × 4 methods (no overlap)."""
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, len(COL_SPECS), figsize=(14, 2.6 * nrows), sharex=True, sharey=True)
    if nrows == 1:
        axes = np.array([axes])
    for i, row in enumerate(rows):
        ds = row["dataset"]
        for j, (key, label, color) in enumerate(COL_SPECS):
            ax = axes[i, j]
            eigs = row["eigs"][key]
            k_ok = row["ok"][key]
            if k_ok and eigs.size > 0:
                ax.hist(
                    eigs,
                    bins=bins,
                    density=True,
                    color=color,
                    edgecolor="white",
                    linewidth=0.35,
                    alpha=0.88,
                )
            ax.set_xlim(0, 2)
            ax.grid(alpha=0.25)
            ttl = f"{ds}\n{label}"
            ax.set_title(ttl, fontsize=8)
            if j == 0:
                ax.set_ylabel("Density", fontsize=9)
            if i == nrows - 1:
                ax.set_xlabel("Eigenvalue $\\lambda$", fontsize=9)
    plt.suptitle(
        "Eigenvalue spectra split by dataset and method (r=0.05, seed=42)",
        fontsize=12,
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(OUT_PDF_SUB, bbox_inches="tight")
    plt.savefig(OUT_PNG_SUB, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] saved: {OUT_PDF_SUB}")
    print(f"[OK] saved: {OUT_PNG_SUB}")


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bins = np.linspace(0, 2, 41)
    rows = []
    for ds in DATASETS:
        rows.append(collect_dataset_spectrum(ds, device))

    plot_overlay(rows, bins)
    plot_subplot_grid(rows, bins)


if __name__ == "__main__":
    main()
