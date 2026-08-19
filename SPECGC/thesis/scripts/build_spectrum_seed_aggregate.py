"""Aggregate spectrum statistics over multiple random seeds (Figure 4 setting).

For each dataset, r=0.05, spectral_importance, and seeds in SEEDS:
  - L_orig is fixed (full graph; independent of split seed for eigenvalues of full adjacency).
  - HetGC spec_het / raw run condensation per seed.
  - GCond loads checkpoints/reduced_graph/gcond/adj_{ds}_0.05_{seed}.pt when present.

Writes:
  - thesis/tables/table_fig4_spectrum_seed_aggregate.csv
  - thesis/tables/table_fig4_spectrum_seed_aggregate.md

Primary metric: 1D Wasserstein distance between eigenvalues of condensed graph Laplacian
and eigenvalues of original Laplacian (lower = closer spectral distribution to full graph).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path("/workspaces/SPEC_GC_KJH97/SPECGC")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "thesis" / "scripts"))

try:
    from scipy.stats import wasserstein_distance as _w1
except ImportError:
    _w1 = None

from run_strategy_with_student import set_seed  # noqa: E402

from build_spectrum_v2 import (  # noqa: E402
    DATASETS,
    RATIO,
    GCOND_DIR,
    build_args,
    get_n_selected,
    laplacian_eigvals,
    load_data_and_teacher,
    run_hetgc_condensation,
    to_dense,
)

TABLE_DIR = BASE_DIR / "thesis" / "tables"
CSV_PATH = TABLE_DIR / "table_fig4_spectrum_seed_aggregate.csv"
MD_PATH = TABLE_DIR / "table_fig4_spectrum_seed_aggregate.md"

# 동일 조건을 여러 시드에서 재현 (final 실험과 동일한 시드 집합).
SEEDS = (42, 100, 200, 300, 400)


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    if _w1 is None:
        raise RuntimeError("scipy is required for Wasserstein distance.")
    return float(_w1(a, b))


def fmt_mean_std(vals: list[float]) -> str:
    arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return "—"
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=0))
    return f"{m:.4f} ± {s:.4f}"


def load_gcond_adj(dataset: str, seed: int) -> torch.Tensor | None:
    p1 = GCOND_DIR / f"adj_{dataset}_{RATIO:.2f}_{seed}.pt"
    p2 = GCOND_DIR / f"adj_{dataset}_0.05_{seed}.pt"
    for p in (p1, p2):
        if p.exists():
            return torch.load(p, map_location="cpu")
    return None


def per_seed_stats(
    dataset: str,
    n_s: int,
    eigs_orig: np.ndarray,
    device: str,
    seed: int,
) -> dict:
    set_seed(int(seed))
    out: dict = {"seed": seed, "w1_spec": None, "w1_raw": None, "w1_gcond": None, "m_spec": None, "m_raw": None, "m_gcond": None}
    # spec_het
    try:
        spec_args = build_args(dataset, n_s, 0, device, run_seed=seed)
        so = run_hetgc_condensation(spec_args)
        e_s = laplacian_eigvals(so["adj_syn"])
        out["w1_spec"] = wasserstein_1d(e_s, eigs_orig)
        out["m_spec"] = float(np.mean(e_s))
    except Exception as e:
        print(f"  [WARN] {dataset} seed={seed} spec_het: {e}")
    # raw
    try:
        raw_args = build_args(dataset, n_s, 1, device, run_seed=seed)
        ro = run_hetgc_condensation(raw_args)
        e_r = laplacian_eigvals(ro["adj_syn"])
        out["w1_raw"] = wasserstein_1d(e_r, eigs_orig)
        out["m_raw"] = float(np.mean(e_r))
    except Exception as e:
        print(f"  [WARN] {dataset} seed={seed} raw: {e}")
    # gcond
    gadj = load_gcond_adj(dataset, seed)
    if gadj is not None:
        try:
            e_g = laplacian_eigvals(gadj)
            out["w1_gcond"] = wasserstein_1d(e_g, eigs_orig)
            out["m_gcond"] = float(np.mean(e_g))
        except Exception as e:
            print(f"  [WARN] {dataset} seed={seed} gcond: {e}")
    else:
        print(f"  [WARN] {dataset} seed={seed} gcond: file missing")
    return out


def main() -> None:
    if _w1 is None:
        raise SystemExit("Please install scipy (wasserstein_distance).")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    rows_csv: list[dict] = []
    md_blocks: list[str] = []

    md_blocks.append("# Table: Figure 4 spectrum — multi-seed summary\n\n")
    md_blocks.append(
        f"**Setting**: $r={RATIO}$, `spectral_importance`, "
        f"seeds $\\{{42,100,200,300,400\\}}$ ($n={len(SEEDS)}$). "
        "**W1**: 1D Wasserstein distance between condensed Laplacian eigenvalues and "
        r"$L_{\mathrm{orig}}$ (lower = closer to full-graph spectrum). "
        r"**$\mathbb{E}[\lambda]$**: mean eigenvalue of each Laplacian."
        "\n\n"
    )

    for ds in DATASETS:
        print(f"\n=== {ds} ===")
        probe = build_args(ds, 10, 0, device, run_seed=42)
        _, _, adj_probe, _, _, labels_probe = load_data_and_teacher(probe)
        n_total = to_dense(adj_probe).size(0)
        n_s = get_n_selected(labels_probe, n_total)
        eigs_orig = laplacian_eigvals(adj_probe)
        mean_orig = float(np.mean(eigs_orig))
        print(f"  n_total={n_total}, n_s={n_s}, mean(L_orig)={mean_orig:.4f}")

        w1_specs: list[float] = []
        w1_raws: list[float] = []
        w1_gconds: list[float] = []
        m_specs: list[float] = []
        m_raws: list[float] = []
        m_gconds: list[float] = []

        for sd in SEEDS:
            st = per_seed_stats(ds, n_s, eigs_orig, device, sd)
            if st["w1_spec"] is not None:
                w1_specs.append(st["w1_spec"])
                m_specs.append(st["m_spec"])
            if st["w1_raw"] is not None:
                w1_raws.append(st["w1_raw"])
                m_raws.append(st["m_raw"])
            if st["w1_gcond"] is not None:
                w1_gconds.append(st["w1_gcond"])
                m_gconds.append(st["m_gcond"])

            rows_csv.append(
                {
                    "dataset": ds,
                    "seed": sd,
                    "n_s": n_s,
                    "mean_lambda_orig": mean_orig,
                    "w1_spec_het": st["w1_spec"],
                    "w1_raw": st["w1_raw"],
                    "w1_gcond": st["w1_gcond"],
                    "mean_lambda_spec": st["m_spec"],
                    "mean_lambda_raw": st["m_raw"],
                    "mean_lambda_gcond": st["m_gcond"],
                }
            )

        md_blocks.append(f"## {ds}\n\n")
        md_blocks.append(
            r"| Metric | $L_{\mathrm{orig}}$ | HetGC spec\_het | HetGC raw | GCond |"
            "\n"
        )
        md_blocks.append("| --- | --- | --- | --- | --- |\n")
        md_blocks.append(
            f"| **W1 to orig** ↓ | 0 | {fmt_mean_std(w1_specs)} | {fmt_mean_std(w1_raws)} | {fmt_mean_std(w1_gconds)} |\n"
        )
        md_blocks.append(
            f"| **$\\mathbb{{E}}[\\lambda]$** | {mean_orig:.4f} | {fmt_mean_std(m_specs)} | {fmt_mean_std(m_raws)} | {fmt_mean_std(m_gconds)} |\n\n"
        )

    # Wide summary table (all datasets in one)
    md_blocks.append("---\n\n## Summary (all datasets)\n\n")
    md_blocks.append("### W1 to $L_{\\mathrm{orig}}$ (mean ± std over seeds)\n\n")
    md_blocks.append("| Dataset | HetGC spec\\_het | HetGC raw | GCond |\n")
    md_blocks.append("| --- | --- | --- | --- |\n")

    # Re-aggregate for summary rows (from rows_csv)
    from collections import defaultdict

    by_ds: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"w1s": [], "w1r": [], "w1g": []})
    for r in rows_csv:
        d = r["dataset"]
        if r["w1_spec_het"] is not None:
            by_ds[d]["w1s"].append(r["w1_spec_het"])
        if r["w1_raw"] is not None:
            by_ds[d]["w1r"].append(r["w1_raw"])
        if r["w1_gcond"] is not None:
            by_ds[d]["w1g"].append(r["w1_gcond"])

    for ds in DATASETS:
        b = by_ds[ds]
        md_blocks.append(
            f"| {ds} | {fmt_mean_std(b['w1s'])} | {fmt_mean_std(b['w1r'])} | {fmt_mean_std(b['w1g'])} |\n"
        )

    MD_PATH.write_text("".join(md_blocks), encoding="utf-8")

    fieldnames = list(rows_csv[0].keys()) if rows_csv else [
        "dataset",
        "seed",
        "n_s",
        "mean_lambda_orig",
        "w1_spec_het",
        "w1_raw",
        "w1_gcond",
        "mean_lambda_spec",
        "mean_lambda_raw",
        "mean_lambda_gcond",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows_csv:
            w.writerow(row)

    print(f"\n[OK] {CSV_PATH}")
    print(f"[OK] {MD_PATH}")


if __name__ == "__main__":
    main()
