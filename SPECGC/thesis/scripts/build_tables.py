"""Build Table 1/3/5/6/7/8/9 (markdown + latex) from final_test CSVs.

Outputs:
  thesis/tables/table1_main_gprgnn.{md,tex}        — GPRGNN main result
  thesis/tables/table3_loss_ablation.{md,tex}      — loss ablation cora/actor
  thesis/tables/table5_gcn_sensitivity.{md,tex}    — GCN evaluator
  thesis/tables/table6_efficiency.{md,tex}         — wall-clock + memory + #params
  thesis/tables/table7_dataset_stats.{md,tex}      — dataset summary
  thesis/tables/table8_appnp_sensitivity.{md,tex}  — APPNP evaluator (§4.6a)
  thesis/tables/table9_asgc_sensitivity.{md,tex}   — ASGC evaluator (§4.6a.4)

The `raw_subgraph` variant is excluded from all aggregations and tables — it is a
bypass-mode baseline whose results are not part of the paper's claims.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/workspaces/SPEC_GC_KJH97/SPECGC")
LOGS = BASE / "logs/student_test_log"
OUT = BASE / "thesis/tables"
OUT.mkdir(parents=True, exist_ok=True)

# Loss combos excluded from all paper-facing aggregations.
EXCLUDE_LOSS = {"raw_subgraph"}


def _filter_ours(df: pd.DataFrame) -> pd.DataFrame:
    """Drop loss combos that should not appear in paper tables."""
    return df[~df["loss_combo"].isin(EXCLUDE_LOSS)].copy()

# --- Dataset metadata (heterophily-first ordering) ---
DATASET_ORDER = ["squirrel", "chameleon", "actor", "wisconsin", "cora", "citeseer"]
DS_TYPE = {
    "squirrel": "hetero", "chameleon": "hetero", "actor": "hetero",
    "wisconsin": "hetero", "cora": "homo", "citeseer": "homo",
}
DS_STATS = {
    "cora":      dict(n=2708,  e=5278,   c=7,   f=1433, hr=0.81, split="Planetoid"),
    "citeseer":  dict(n=3327,  e=4552,   c=6,   f=3703, hr=0.74, split="Planetoid"),
    "squirrel":  dict(n=5201,  e=198493, c=5,   f=2089, hr=0.22, split="geom-gcn"),
    "chameleon": dict(n=2277,  e=31421,  c=5,   f=2325, hr=0.23, split="geom-gcn"),
    "actor":     dict(n=7600,  e=26752,  c=5,   f=932,  hr=0.22, split="geom-gcn"),
    "wisconsin": dict(n=251,   e=466,    c=5,   f=1703, hr=0.19, split="geom-gcn"),
}
# regular comp levels (wisconsin uses a different set)
COMP_LEVELS = {"wisconsin": [0.05, 0.10, 0.20]}
DEFAULT_COMP = [0.01, 0.05, 0.10]


def comp_rates(ds: str) -> list[float]:
    return COMP_LEVELS.get(ds, DEFAULT_COMP)


# --- Small helpers ---

def mean_std(s: pd.Series) -> tuple[float, float]:
    return float(s.mean()), float(s.std(ddof=1))


def fmt_ms(m: float, s: float) -> str:
    return f"{m:.2f} ± {s:.2f}"


def bold_if(text: str, cond: bool, engine: str) -> str:
    if not cond:
        return text
    if engine == "md":
        return f"**{text}**"
    return f"\\textbf{{{text}}}"


# ==============================================================================
# Table 1 — Main Results (GPRGNN eval)
# ==============================================================================

def table1(engine: str = "md") -> str:
    ours = pd.read_csv(LOGS / "final_test1_ours_0421_0541/results.csv")
    ours = _filter_ours(ours)
    bl = pd.read_csv(LOGS / "final_test1_baseline_0421_0540/results.csv")
    bl = bl[bl["method"] != "simgc"].copy()
    bl = bl.rename(columns={"reduction_rate": "compression_level",
                             "test_acc_mean": "student_acc"})

    # group mean across seeds
    ours_g = (
        ours.groupby(
            ["dataset", "compression_level", "loss_combo", "node_method"]
        )["student_acc"].agg(["mean", "std"]).reset_index()
    )
    bl_g = (
        bl.groupby(
            ["dataset", "compression_level", "method"]
        )["student_acc"].agg(["mean", "std"]).reset_index()
    )

    header = [
        "Dataset", "Comp",
        "Random", "Herding", "GCond", "DosCond",
        "Ours (best)", "Δ vs best BL",
    ]

    rows = []
    for ds in DATASET_ORDER:
        for comp in comp_rates(ds):
            # Baselines — pick per-method mean
            ms = {}
            for m in ["random", "herding", "gcond", "doscond"]:
                sub = bl_g[(bl_g.dataset == ds) & (bl_g.compression_level == comp) & (bl_g.method == m)]
                if len(sub) == 0:
                    ms[m] = (np.nan, np.nan)
                else:
                    ms[m] = (float(sub["mean"].iloc[0]), float(sub["std"].iloc[0]))

            # Ours best
            sub_o = ours_g[(ours_g.dataset == ds) & (ours_g.compression_level == comp)]
            if len(sub_o) == 0:
                continue
            best_idx = sub_o["mean"].idxmax()
            best = sub_o.loc[best_idx]
            ours_mean = float(best["mean"]); ours_std = float(best["std"])
            ours_tag = f"{best['loss_combo']}+{best['node_method'][:4]}"

            # gap vs best baseline
            bl_best_val = max(v[0] for v in ms.values() if not np.isnan(v[0]))
            gap = ours_mean - bl_best_val

            def cell(m, s, is_best):
                if np.isnan(m):
                    return "—"
                t = fmt_ms(m, s)
                return bold_if(t, is_best, engine)

            # determine best baseline for bolding
            bl_vals = {k: v[0] for k, v in ms.items()}
            best_bl_key = max(bl_vals, key=lambda k: bl_vals[k])

            cells = [
                f"{ds}",
                f"{comp:.2f}",
                cell(*ms["random"], best_bl_key == "random"),
                cell(*ms["herding"], best_bl_key == "herding"),
                cell(*ms["gcond"], best_bl_key == "gcond"),
                cell(*ms["doscond"], best_bl_key == "doscond"),
                bold_if(f"{ours_mean:.2f} ± {ours_std:.2f} ({ours_tag})", True, engine),
                bold_if(f"+{gap:.2f}" if gap >= 0 else f"{gap:.2f}", gap > 0, engine),
            ]
            rows.append(cells)

    # Render
    if engine == "md":
        out = []
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "|".join(["---"] * len(header)) + "|")
        for r in rows:
            out.append("| " + " | ".join(r) + " |")
        return "\n".join(out)
    else:  # latex (tabular)
        col_spec = "ll" + "c" * (len(header) - 2)
        lines = [
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            " & ".join(header) + " \\\\",
            "\\midrule",
        ]
        prev_ds = None
        for r in rows:
            if prev_ds is not None and r[0] != prev_ds:
                lines.append("\\midrule")
            lines.append(" & ".join(r) + " \\\\")
            prev_ds = r[0]
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines)


# ==============================================================================
# Table 3 — Loss Ablation (cora / actor × 3 node × 5 loss × 3 comp)
# ==============================================================================

def table3(engine: str = "md") -> str:
    df = pd.read_csv(LOGS / "final_test3_0421_1212/results.csv")
    df = df[df["status"] == "SUCCESS"]
    df = _filter_ours(df)
    loss_order = ["dm_only", "het_only", "spec_only", "spec_het"]
    node_order = ["random", "spectral_importance", "spectral_hetero"]
    datasets = ["cora", "actor"]
    comps = [0.01, 0.05, 0.10]

    g = (
        df.groupby(["dataset", "node_method", "loss_combo", "compression_level"])["student_acc"]
        .agg(["mean", "std"]).reset_index()
    )

    def lookup(ds, nm, loss, c):
        s = g[(g.dataset == ds) & (g.node_method == nm) & (g.loss_combo == loss) & (g.compression_level == c)]
        if len(s) == 0:
            return (np.nan, np.nan)
        return float(s["mean"].iloc[0]), float(s["std"].iloc[0])

    # Build one block per dataset, columns = comp levels × 3 node methods
    nm_short = {"random": "rand", "spectral_importance": "spec_imp", "spectral_hetero": "spec_het"}
    header = ["Loss"]
    for nm in node_order:
        for c in comps:
            header.append(f"{nm_short[nm]}/r={c}")

    sections = []
    for ds in datasets:
        rows = []
        # find global best per dataset for bolding
        best_val = -1e9
        for loss in loss_order:
            for nm in node_order:
                for c in comps:
                    m, _ = lookup(ds, nm, loss, c)
                    if not np.isnan(m) and m > best_val:
                        best_val = m

        for loss in loss_order:
            cells = [loss]
            for nm in node_order:
                for c in comps:
                    m, s = lookup(ds, nm, loss, c)
                    if np.isnan(m):
                        cells.append("—")
                    else:
                        is_best = abs(m - best_val) < 1e-6
                        txt = f"{m:.2f}"
                        cells.append(bold_if(txt, is_best, engine))
            rows.append(cells)
        sections.append((ds, rows))

    if engine == "md":
        out = []
        for ds, rows in sections:
            out.append(f"### Loss Ablation — {ds}\n")
            out.append("| " + " | ".join(header) + " |")
            out.append("|" + "|".join(["---"] * len(header)) + "|")
            for r in rows:
                out.append("| " + " | ".join(r) + " |")
            out.append("")
        return "\n".join(out)
    else:
        col_spec = "l" + "c" * (len(header) - 1)
        lines = [f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
                 " & ".join(header) + " \\\\", "\\midrule"]
        for ds, rows in sections:
            lines.append(f"\\multicolumn{{{len(header)}}}{{l}}{{\\textbf{{{ds}}}}} \\\\")
            lines.append("\\midrule")
            for r in rows:
                lines.append(" & ".join(r) + " \\\\")
            lines.append("\\midrule")
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines)


# ==============================================================================
# Table 5 / 8 / 9 — Evaluator-sensitivity tables (shared helper)
# ==============================================================================

def _eval_sensitivity_table(ours_csv: str, bl_csv: str, engine: str = "md") -> str:
    """Shared helper for evaluator-sensitivity tables (Table 5 GCN, Table 8
    APPNP, Table 9 ASGC). Layout: Dataset | Comp | 4 baselines | Ours best |
    Δ vs best BL. raw_subgraph variant is filtered out via `_filter_ours`.
    """
    ours = pd.read_csv(LOGS / ours_csv)
    ours = _filter_ours(ours)
    bl = pd.read_csv(LOGS / bl_csv)
    bl = bl[bl["method"] != "simgc"].copy()
    bl = bl.rename(columns={"reduction_rate": "compression_level",
                             "test_acc_mean": "student_acc"})

    ours_g = (
        ours.groupby(
            ["dataset", "compression_level", "loss_combo", "node_method"]
        )["student_acc"].agg(["mean", "std"]).reset_index()
    )
    bl_g = (
        bl.groupby(
            ["dataset", "compression_level", "method"]
        )["student_acc"].agg(["mean", "std"]).reset_index()
    )

    header = [
        "Dataset", "Comp",
        "Random", "Herding", "GCond", "DosCond",
        "Ours (best)", "Δ vs best BL",
    ]

    rows = []
    for ds in DATASET_ORDER:
        for comp in comp_rates(ds):
            ms = {}
            for m in ["random", "herding", "gcond", "doscond"]:
                sub = bl_g[(bl_g.dataset == ds) & (bl_g.compression_level == comp) & (bl_g.method == m)]
                if len(sub) == 0:
                    ms[m] = (np.nan, np.nan)
                else:
                    ms[m] = (float(sub["mean"].iloc[0]), float(sub["std"].iloc[0]))

            sub_o = ours_g[(ours_g.dataset == ds) & (ours_g.compression_level == comp)]
            if len(sub_o) == 0:
                continue
            best_idx = sub_o["mean"].idxmax()
            best = sub_o.loc[best_idx]
            ours_mean = float(best["mean"]); ours_std = float(best["std"])
            ours_tag = f"{best['loss_combo']}+{best['node_method'][:4]}"
            bl_best_val = max(v[0] for v in ms.values() if not np.isnan(v[0]))
            gap = ours_mean - bl_best_val

            bl_vals = {k: v[0] for k, v in ms.items()}
            best_bl_key = max(bl_vals, key=lambda k: bl_vals[k])
            overall_best_bl = bl_vals[best_bl_key]
            winner_ours = ours_mean > overall_best_bl

            def cell(m, s, is_best):
                if np.isnan(m): return "—"
                t = fmt_ms(m, s)
                return bold_if(t, is_best, engine)

            cells = [
                ds, f"{comp:.2f}",
                cell(*ms["random"], best_bl_key == "random" and not winner_ours),
                cell(*ms["herding"], best_bl_key == "herding" and not winner_ours),
                cell(*ms["gcond"], best_bl_key == "gcond" and not winner_ours),
                cell(*ms["doscond"], best_bl_key == "doscond" and not winner_ours),
                bold_if(f"{ours_mean:.2f} ± {ours_std:.2f} ({ours_tag})", winner_ours, engine),
                bold_if(f"+{gap:.2f}" if gap >= 0 else f"{gap:.2f}", gap > 0, engine),
            ]
            rows.append(cells)

    if engine == "md":
        out = []
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "|".join(["---"] * len(header)) + "|")
        for r in rows:
            out.append("| " + " | ".join(r) + " |")
        return "\n".join(out)
    else:
        col_spec = "ll" + "c" * (len(header) - 2)
        lines = [f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
                 " & ".join(header) + " \\\\", "\\midrule"]
        prev_ds = None
        for r in rows:
            if prev_ds is not None and r[0] != prev_ds:
                lines.append("\\midrule")
            lines.append(" & ".join(r) + " \\\\")
            prev_ds = r[0]
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines)


def table5(engine: str = "md") -> str:
    """Table 5 — GCN evaluator sensitivity."""
    return _eval_sensitivity_table(
        "final_test2_ours_0421_0841/results.csv",
        "final_test2_baseline_0421_1358/results.csv",
        engine,
    )


def table8(engine: str = "md") -> str:
    """Table 8 — APPNP evaluator (4th cross-evaluator robustness, §4.6a)."""
    return _eval_sensitivity_table(
        "final_test4_ours_0428_0521/results.csv",
        "final_test4_baseline_0428_0520/results.csv",
        engine,
    )


def table9(engine: str = "md") -> str:
    """Table 9 — ASGC evaluator (4th cross-evaluator robustness, §4.6a.4)."""
    return _eval_sensitivity_table(
        "final_test5_ours_0507_1023/results.csv",
        "final_test5_baseline_0507_1024/results.csv",
        engine,
    )


# ==============================================================================
# Table 6 — Efficiency (condense_time_sec)
# ==============================================================================

def table6(engine: str = "md") -> str:
    """Efficiency table — HetGC implementation measured directly; baselines via
    GraphSlim. GCond/DosCond/Random fields reflect cache-load cost only (eval-only
    mode), so they are reported in italics with an explanatory caption.
    """
    bl = pd.read_csv(LOGS / "final_test1_baseline_0421_0540/results.csv")
    bl["condense_time_sec"] = pd.to_numeric(bl["condense_time_sec"], errors="coerce")

    # HetGC efficiency CSV (efficiency_c7_*)
    hetgc_dir = sorted([p for p in LOGS.glob("efficiency_c7_*") if p.is_dir()])
    hetgc = pd.read_csv(hetgc_dir[-1] / "results.csv") if hetgc_dir else None
    if hetgc is not None:
        for col in ["condense_time_sec", "student_train_sec", "peak_gpu_mem_mb",
                    "condenser_params"]:
            if col in hetgc.columns:
                hetgc[col] = pd.to_numeric(hetgc[col], errors="coerce")

    def pick_comp(ds):
        return 0.10 if ds == "wisconsin" else 0.05

    header = ["Dataset", "Comp",
              "Random*", "Herding", "GCond*", "DosCond*",
              "**HetGC**", "HetGC mem", "HetGC #params"]
    rows = []
    for ds in DATASET_ORDER:
        c = pick_comp(ds)
        cells = [ds, f"{c:.2f}"]
        sub = bl[(bl.dataset == ds) & (bl.reduction_rate == c)]
        for m in ["random", "herding", "gcond", "doscond"]:
            t = sub[sub.method == m]["condense_time_sec"]
            if len(t) == 0 or t.dropna().empty:
                cells.append("—")
            else:
                med = float(t.median())
                if med < 1.0:
                    cells.append(f"{med*1000:.1f}ms")
                else:
                    cells.append(f"{med:.2f}s")
        # HetGC fields
        if hetgc is not None:
            sub_h = hetgc[(hetgc.dataset == ds) & (hetgc.compression_level == c)]
        else:
            sub_h = pd.DataFrame()
        if len(sub_h):
            ct = float(sub_h["condense_time_sec"].mean())
            mb = float(sub_h["peak_gpu_mem_mb"].mean())
            pc = int(sub_h["condenser_params"].mean())
            cells += [f"**{ct:.2f}s**", f"{mb:.1f}MB", f"{pc:,}"]
        else:
            cells += ["—", "—", "—"]
        rows.append(cells)

    out = []
    if engine == "md":
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "|".join(["---"] * len(header)) + "|")
        for r in rows:
            out.append("| " + " | ".join(r) + " |")
        out.append(
            "\n*Notes*: Columns marked with `*` are GraphSlim eval-only cache-load times "
            "(not real condensation cost). **Herding** is the only baseline that runs "
            "its actual condensation procedure each time, so it is the only baseline "
            "directly comparable to HetGC's wall-clock. HetGC time/memory/#params are "
            "measured via `scripts/efficiency_c7_0505.sh` (3 seeds, mean). See §4.7 for "
            "Big-O comparison with GCond / DosCond and the discussion of the eval-only "
            "limitation."
        )
        return "\n".join(out)
    else:
        col_spec = "ll" + "c" * (len(header) - 2)
        lines = [f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
                 " & ".join(header) + " \\\\", "\\midrule"]
        for r in rows:
            lines.append(" & ".join(r) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines)


# ==============================================================================
# Table 7 — Dataset statistics
# ==============================================================================

def table7(engine: str = "md") -> str:
    header = ["Dataset", "Type", "#Nodes", "#Edges", "#Feat", "#Class", "H(ratio)", "Split"]
    rows = []
    for ds in DATASET_ORDER:
        s = DS_STATS[ds]
        rows.append([
            ds, DS_TYPE[ds],
            f"{s['n']:,}", f"{s['e']:,}", f"{s['f']:,}", str(s['c']),
            f"{s['hr']:.2f}", s['split'],
        ])
    if engine == "md":
        out = ["| " + " | ".join(header) + " |",
               "|" + "|".join(["---"] * len(header)) + "|"]
        for r in rows:
            out.append("| " + " | ".join(r) + " |")
        return "\n".join(out)
    else:
        col_spec = "l" * len(header)
        lines = [f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
                 " & ".join(header) + " \\\\", "\\midrule"]
        for r in rows:
            lines.append(" & ".join(r) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines)


# ==============================================================================
# Driver
# ==============================================================================

def _eval_summary(ours_csv: str, bl_csv: str):
    """Compute per-cell ours_best / bl_best / gap for one (ours, baseline) pair."""
    ours = pd.read_csv(LOGS / ours_csv)
    ours = _filter_ours(ours)
    bl = pd.read_csv(LOGS / bl_csv)
    bl = bl[bl["method"] != "simgc"].copy()
    bl = bl.rename(columns={"reduction_rate": "compression_level",
                             "test_acc_mean": "student_acc"})
    ours_g = ours.groupby(["dataset", "compression_level", "loss_combo", "node_method"])["student_acc"].mean().reset_index()
    bl_g = bl.groupby(["dataset", "compression_level", "method"])["student_acc"].mean().reset_index()
    ours_best = ours_g.groupby(["dataset", "compression_level"])["student_acc"].max().reset_index(name="ours_best")
    bl_best = bl_g.groupby(["dataset", "compression_level"])["student_acc"].max().reset_index(name="bl_best")
    m = ours_best.merge(bl_best, on=["dataset", "compression_level"])
    m["gap"] = m["ours_best"] - m["bl_best"]
    m["win"] = (m["gap"] > 0).astype(int)
    return m


def _section(name: str, m: pd.DataFrame) -> list[str]:
    return [
        f"## {name}",
        f"- Wins: {m['win'].sum()} / {len(m)}",
        f"- Mean gap: {m['gap'].mean():+.2f} pp",
        f"- Median gap: {m['gap'].median():+.2f} pp",
        f"- Max gap: {m['gap'].max():+.2f} pp ({m.loc[m['gap'].idxmax(), 'dataset']} r={m.loc[m['gap'].idxmax(), 'compression_level']})",
        f"- Min gap: {m['gap'].min():+.2f} pp",
        "",
    ]


def summary_stats() -> str:
    """Compute aggregate stats for use in prose across 4 evaluators."""
    m_gpr = _eval_summary("final_test1_ours_0421_0541/results.csv",
                          "final_test1_baseline_0421_0540/results.csv")
    m_gcn = _eval_summary("final_test2_ours_0421_0841/results.csv",
                          "final_test2_baseline_0421_1358/results.csv")
    m_appnp = _eval_summary("final_test4_ours_0428_0521/results.csv",
                            "final_test4_baseline_0428_0520/results.csv")
    m_asgc = _eval_summary("final_test5_ours_0507_1023/results.csv",
                           "final_test5_baseline_0507_1024/results.csv")

    out = ["# Summary statistics for prose\n"]
    out += _section("Table 1 (GPRGNN eval)", m_gpr)
    out += _section("Table 5 (GCN eval)", m_gcn)
    out += _section("Table 8 (APPNP eval)", m_appnp)
    out += _section("Table 9 (ASGC eval)", m_asgc)

    out.append("## Per-dataset cross-evaluator")
    for ds in DATASET_ORDER:
        g1 = m_gpr[m_gpr.dataset == ds]["gap"].mean()
        g2 = m_gcn[m_gcn.dataset == ds]["gap"].mean()
        g3 = m_appnp[m_appnp.dataset == ds]["gap"].mean()
        g4 = m_asgc[m_asgc.dataset == ds]["gap"].mean()
        out.append(
            f"- {ds}: GPRGNN {g1:+.2f}pp | APPNP {g3:+.2f}pp | "
            f"ASGC {g4:+.2f}pp | GCN {g2:+.2f}pp"
        )
    return "\n".join(out)


def main():
    tables = {
        "table1_main_gprgnn": table1,
        "table3_loss_ablation": table3,
        "table5_gcn_sensitivity": table5,
        "table6_efficiency": table6,
        "table7_dataset_stats": table7,
        "table8_appnp_sensitivity": table8,
        "table9_asgc_sensitivity": table9,
    }
    for name, fn in tables.items():
        md = fn("md")
        (OUT / f"{name}.md").write_text(md + "\n")
        tex = fn("latex")
        (OUT / f"{name}.tex").write_text(tex + "\n")
        print(f"[OK] {name}")

    (OUT / "summary_stats.md").write_text(summary_stats() + "\n")
    print("[OK] summary_stats")


if __name__ == "__main__":
    main()
