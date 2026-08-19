"""Build Table: heterophily ratio before/after condensation.

For each dataset at r=0.05, seed=42, compute:
  - h_orig: heterophily ratio on original graph
  - h_hetgc_spec: heterophily ratio on HetGC spec_het condensed graph
  - h_hetgc_raw: heterophily ratio on HetGC raw_subgraph condensed graph
  - h_gcond: heterophily ratio on GCond condensed graph (from saved checkpoints)

Also report diffs vs original.

Outputs:
  - thesis/tables/table4_heterophily_ratio.md
  - thesis/tables/table4_heterophily_ratio.csv
"""

from __future__ import annotations

import csv
import sys
from types import SimpleNamespace
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

BASE_DIR = Path("/workspaces/SPEC_GC_KJH97/SPECGC")
sys.path.insert(0, str(BASE_DIR))

from run_strategy_with_student import (  # noqa: E402
    set_seed,
    load_data_and_teacher,
    run_condensation,
    AdvancedCondensationConfig,
    compute_soft_heterophily,
)


DATASETS = ["cora", "citeseer", "squirrel", "chameleon", "actor", "wisconsin"]
RATIO_STR = "0.05"
RATIO = 0.05
SEED = 42

GCOND_DIR = Path("/workspaces/SPEC_GC_KJH97/checkpoints/reduced_graph/gcond")
OUT_MD = BASE_DIR / "thesis" / "tables" / "table4_heterophily_ratio.md"
OUT_CSV = BASE_DIR / "thesis" / "tables" / "table4_heterophily_ratio.csv"


def to_dense(adj: torch.Tensor) -> torch.Tensor:
    if hasattr(adj, "is_sparse") and adj.is_sparse:
        return adj.to_dense()
    if hasattr(adj, "to_dense"):
        try:
            return adj.to_dense()
        except Exception:
            return adj
    return adj


def heterophily_ratio(adj: torch.Tensor, labels: torch.Tensor) -> float:
    adj_d = to_dense(adj).float()
    lab = labels.long()
    with torch.no_grad():
        h = compute_soft_heterophily(adj_d, lab).item()
    return float(h)


def get_n_selected(labels: torch.Tensor, n_total: int) -> int:
    n_classes = int(labels.max().item() + 1)
    return max(int(round(RATIO * n_total)), 3 * n_classes, 10)


def build_args(dataset: str, n_selected: int, bypass: int, device: str) -> SimpleNamespace:
    # Mirror the settings used in build_spectrum_v2.py for consistency with Figure 4.
    args = SimpleNamespace()
    args.dataset = dataset
    args.seed = SEED
    args.device = device

    args.spectral_enable_node_selection = 1
    args.spectral_n_selected_nodes = n_selected
    args.spectral_node_selection_method = "spectral_importance"
    args.spectral_use_sparse_adj = 1
    args.bypass_spectral_reconstruction = int(bypass)
    args.spectral_coeffs_init = 1.0

    # Teacher skipped when lambda_kd == 0
    args.teacher_ckpt = ""
    args.teacher_model = "GPRGNN"
    args.nlayers = 2
    args.dropout = 0.5
    args.teacher_hidden = 64

    args.student_loop = 3000
    args.student_lr = 0.01
    args.student_wd = 0.0005
    args.student_model_type = "gprgnn"

    args.override_fixed_split = 0
    args.cv_kfold = 0
    args.cv_fold_index = 0
    args.split_seed = 42

    args.cond_epochs = 1000
    args.cond_lr = 0.01
    args.lambda_spec = 1.0
    args.lambda_het = 1.0
    args.lambda_kd = 0.0

    # Fixed hyperparameters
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


def run_hetgc(dataset: str, n_s: int, bypass: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    args = build_args(dataset, n_selected=n_s, bypass=bypass, device=device)
    config = AdvancedCondensationConfig.from_args(args)
    data, teacher_model, adj, _, feat, labels = load_data_and_teacher(args)
    if data is None:
        raise RuntimeError("Failed to load dataset")
    result = run_condensation(args, config, adj, feat, labels, teacher_model)
    if result is None:
        raise RuntimeError("run_condensation returned None")
    return result["adj_syn"].detach().cpu(), result["labels_syn"].detach().cpu()


def load_gcond(dataset: str) -> Tuple[torch.Tensor, torch.Tensor]:
    adj_path = GCOND_DIR / f"adj_{dataset}_{RATIO_STR}_{SEED}.pt"
    if not adj_path.exists():
        adj_path = GCOND_DIR / f"adj_{dataset}_0.05_{SEED}.pt"
    lab_path = GCOND_DIR / f"label_{dataset}_{RATIO_STR}_{SEED}.pt"
    if not lab_path.exists():
        lab_path = GCOND_DIR / f"label_{dataset}_0.05_{SEED}.pt"
    if not adj_path.exists() or not lab_path.exists():
        raise FileNotFoundError(f"GCond files missing for {dataset}: {adj_path.name}, {lab_path.name}")
    adj = torch.load(adj_path, map_location="cpu")
    lab = torch.load(lab_path, map_location="cpu")
    return adj, lab


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)

    rows: Dict[str, Dict[str, float]] = {}

    for ds in DATASETS:
        print(f"\n[{ds}]")
        # Probe to get n_s and original h.
        probe_args = build_args(ds, n_selected=10, bypass=0, device=device)
        _, _, adj, _, _, labels = load_data_and_teacher(probe_args)
        n_total = to_dense(adj).size(0)
        n_s = get_n_selected(labels.detach().cpu(), n_total)
        h_orig = heterophily_ratio(adj.detach().cpu(), labels.detach().cpu())
        print(f"  N={n_total}, n_s={n_s}, h_orig={h_orig:.4f}")

        # HetGC spec_het
        adj_spec, lab_spec = run_hetgc(ds, n_s=n_s, bypass=0, device=device)
        h_spec = heterophily_ratio(adj_spec, lab_spec)
        print(f"  h_hetgc_spec={h_spec:.4f}")

        # HetGC raw
        adj_raw, lab_raw = run_hetgc(ds, n_s=n_s, bypass=1, device=device)
        h_raw = heterophily_ratio(adj_raw, lab_raw)
        print(f"  h_hetgc_raw={h_raw:.4f}")

        # GCond
        adj_gcond, lab_gcond = load_gcond(ds)
        h_gcond = heterophily_ratio(adj_gcond, lab_gcond)
        print(f"  h_gcond={h_gcond:.4f}")

        rows[ds] = {
            "h_orig": h_orig,
            "h_hetgc_spec": h_spec,
            "h_hetgc_raw": h_raw,
            "h_gcond": h_gcond,
            "diff_spec": h_spec - h_orig,
            "diff_raw": h_raw - h_orig,
            "diff_gcond": h_gcond - h_orig,
        }

    # Write CSV
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "h_orig",
                "h_hetgc_spec",
                "h_hetgc_raw",
                "h_gcond",
                "diff_spec",
                "diff_raw",
                "diff_gcond",
            ]
        )
        for ds in DATASETS:
            r = rows[ds]
            writer.writerow(
                [
                    ds,
                    f"{r['h_orig']:.6f}",
                    f"{r['h_hetgc_spec']:.6f}",
                    f"{r['h_hetgc_raw']:.6f}",
                    f"{r['h_gcond']:.6f}",
                    f"{r['diff_spec']:.6f}",
                    f"{r['diff_raw']:.6f}",
                    f"{r['diff_gcond']:.6f}",
                ]
            )

    # Write Markdown table
    md_lines = []
    md_lines.append("# Table 4 — Heterophily Ratio Preservation (r=0.05, seed=42)")
    md_lines.append("")
    md_lines.append("정의: $h(\\mathcal{G}) = \\frac{\\sum_{ij} |A_{ij}|\\,\\mathbf{1}[y_i \\ne y_j]}{\\sum_{ij}|A_{ij}|}$.")
    md_lines.append("각 열은 condensation 후 그래프에서의 heterophily ratio를 보고한다.")
    md_lines.append("")
    md_lines.append("| dataset | $h(\\mathcal{G}_{orig})$ | HetGC spec_het | HetGC raw | GCond | Δ(spec-orig) | Δ(raw-orig) | Δ(GCond-orig) |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds in DATASETS:
        r = rows[ds]
        md_lines.append(
            f"| {ds} | {r['h_orig']:.3f} | {r['h_hetgc_spec']:.3f} | {r['h_hetgc_raw']:.3f} | {r['h_gcond']:.3f} | "
            f"{r['diff_spec']:+.3f} | {r['diff_raw']:+.3f} | {r['diff_gcond']:+.3f} |"
        )
    md_lines.append("")
    md_lines.append("해석 가이드:")
    md_lines.append("- HetGC의 목적은 $h(\\mathcal{G}_{syn})$를 $h(\\mathcal{G}_{orig})$에 가깝게 유지하는 것.")
    md_lines.append("- GCond가 homophily 쪽으로 쏠리는 경향(heterophily ratio 감소)이 나타나면, heterophily 성능 열위와 정합적인 메커니즘 증거로 해석 가능.")

    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\n[OK] wrote: {OUT_CSV}")
    print(f"[OK] wrote: {OUT_MD}")


if __name__ == "__main__":
    main()

