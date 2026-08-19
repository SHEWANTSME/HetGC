"""
송재욱 교수님 4: spectral_hetero 의 alpha=0.3, beta=0.4 선택 기준을 heatmap 으로.

레이아웃 : row = alpha (low-freq weight), col = beta (cross-class weight)
셀 값    : mean student_acc (%)  (std 표시 X)
강조     : chosen 셀 (alpha=0.3, beta=0.4) 에 빨간 박스

참고 이미지(actor_alpha_beta.png / cora_alpha_beta.png) 의 값을 그대로 사용한다.
(원 CSV ablation_alphabeta_0508_* 결과 중 일부 셀이 누락되어 있어 참고 표 값을 직접 사용)

출력:
- thesis/figures/fig_alphabeta_heatmap.{png,pdf}
- thesis/tables/alphabeta_grid.md
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = "/workspaces/SPEC_GC_KJH97/SPECGC"
OUT_FIG = f"{BASE}/thesis/figures"
OUT_TAB = f"{BASE}/thesis/tables"
CHOSEN = (0.3, 0.4)  # (alpha, beta)

ALPHAS = [0.1, 0.3, 0.5]
BETAS = [0.2, 0.4, 0.6]

DATA = {
    "actor": pd.DataFrame(
        [[38.99, 39.04, 37.99],
         [38.75, 38.83, 38.99],
         [38.65, 38.80, 38.25]],
        index=ALPHAS, columns=BETAS,
    ),
    "cora": pd.DataFrame(
        [[89.30, 89.67, 89.30],
         [89.89, 90.33, 89.74],
         [88.19, 88.49, 89.85]],
        index=ALPHAS, columns=BETAS,
    ),
}


def draw_heatmap(out_png, out_pdf):
    datasets = list(DATA.keys())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.0 * len(datasets), 4.2))
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        mean = DATA[ds]
        vals = mean.values
        im = ax.imshow(vals, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(mean.columns)))
        ax.set_xticklabels([f"{b:g}" for b in mean.columns])
        ax.set_yticks(range(len(mean.index)))
        ax.set_yticklabels([f"{a:g}" for a in mean.index])
        ax.set_xlabel(r"$\beta$ (cross-class weight)")
        ax.set_ylabel(r"$\alpha$ (low-freq weight)")
        rng = np.nanmax(vals) - np.nanmin(vals)
        ax.set_title(f"{ds}  (range {rng:.2f} pp)")

        threshold = np.nanmean(vals)
        for i, a in enumerate(mean.index):
            for j, b in enumerate(mean.columns):
                v = vals[i, j]
                is_chosen = abs(a - CHOSEN[0]) < 1e-6 and abs(b - CHOSEN[1]) < 1e-6
                ax.text(
                    j, i, f"{v:.2f}",
                    ha="center", va="center",
                    color="white" if v < threshold else "black",
                    fontweight="bold" if is_chosen else "normal",
                    fontsize=13 if is_chosen else 11,
                )
                if is_chosen:
                    ax.add_patch(plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1,
                        fill=False, edgecolor="red", lw=2.5,
                    ))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        r"Spectral-Hetero $\alpha/\beta$ sensitivity "
        r"(red box = chosen $\alpha=0.3,\ \beta=0.4$)",
        y=1.02, fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")


def write_markdown(out_path):
    md = ["# Alpha/Beta sensitivity grid (mean student_acc %)\n"]
    for ds, mean in DATA.items():
        md.append(f"\n## {ds}\n")
        md.append("| alpha \\ beta | " + " | ".join(f"{b:g}" for b in mean.columns) + " |")
        md.append("|---|" + "---|" * len(mean.columns))
        for a in mean.index:
            row = " | ".join(f"{mean.loc[a, b]:.2f}" for b in mean.columns)
            md.append(f"| {a:g} | {row} |")
        flat = mean.stack()
        ba, bb = flat.idxmax()
        md.append(f"\n- best cell : alpha={ba:g}, beta={bb:g} -> {flat.max():.2f}%")
        md.append(
            f"- chosen cell (alpha={CHOSEN[0]}, beta={CHOSEN[1]}): "
            f"{mean.loc[CHOSEN[0], CHOSEN[1]]:.2f}%"
        )
    with open(out_path, "w") as f:
        f.write("\n".join(md) + "\n")


def main():
    os.makedirs(OUT_FIG, exist_ok=True)
    os.makedirs(OUT_TAB, exist_ok=True)
    draw_heatmap(
        f"{OUT_FIG}/fig_alphabeta_heatmap.png",
        f"{OUT_FIG}/fig_alphabeta_heatmap.pdf",
    )
    write_markdown(f"{OUT_TAB}/alphabeta_grid.md")
    for p in (
        f"{OUT_FIG}/fig_alphabeta_heatmap.png",
        f"{OUT_TAB}/alphabeta_grid.md",
    ):
        print("saved:", p)


if __name__ == "__main__":
    main()
