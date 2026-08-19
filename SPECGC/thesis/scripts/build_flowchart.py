"""
송재욱 교수님 1: flowchart 가 naive 해서 architecture 가 뭘 하는지 불명확.

기존 4-box 단순 화살표를 stage 별 입력/출력, frozen vs learnable, 3 손실의
gradient target 까지 명시한 dataflow diagram 으로 교체한다.

출력: thesis/figures/fig1_flowchart_v2.{png,pdf}
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = "/workspaces/SPEC_GC_KJH97/SPECGC"
OUT = f"{BASE}/thesis/figures"

C_STAGE = "#e8eef7"
C_FROZEN = "#fde9d9"
C_LEARN = "#dcf0dc"
C_LOSS = "#f5d6d6"
C_IO = "#eeeeee"


def box(ax, x, y, w, h, text, fc, fontsize=8.5, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       fc=fc, ec="#444444", lw=1.0)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold" if bold else "normal", zorder=5)


def arrow(ax, x1, y1, x2, y2, label="", color="#333333", style="-|>", lw=1.4, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                        color=color, lw=lw, linestyle=ls, zorder=3)
    ax.add_patch(a)
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, label, ha="center",
                va="bottom", fontsize=7.5, color=color, style="italic")


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Input
    box(ax, 0.01, 0.46, 0.10, 0.12, r"Input" "\n" r"$G=(A,X,Y)$" "\n" r"ratio $r$", C_IO, bold=True)

    # ---- Stage 1 ----
    box(ax, 0.14, 0.30, 0.21, 0.46, "", C_STAGE)
    ax.text(0.245, 0.725, "Stage 1\nSpectral Node Selection", ha="center", va="center",
            fontsize=9.5, fontweight="bold")
    box(ax, 0.155, 0.585, 0.18, 0.075, r"$L=I-D^{-1/2}AD^{-1/2}$", "white", 8)
    box(ax, 0.155, 0.495, 0.18, 0.075, r"trunc. eig $(U_K,\Lambda_K)$, $\eta{=}0.95$", "white", 8)
    box(ax, 0.155, 0.405, 0.18, 0.075, "score nodes\n(low-freq / spectral-hetero)", "white", 8)
    box(ax, 0.155, 0.315, 0.18, 0.075, r"select $V_s$, $|V_s|{=}n_s$", "white", 8)

    # ---- Stage 2 ----
    box(ax, 0.385, 0.30, 0.21, 0.46, "", C_STAGE)
    ax.text(0.49, 0.725, "Stage 2\nReal Subgraph Extraction", ha="center", va="center",
            fontsize=9.5, fontweight="bold")
    box(ax, 0.40, 0.60, 0.18, 0.07, r"$A_{sub}{=}A[V_s,V_s]$ (real)", "white", 8)
    box(ax, 0.40, 0.515, 0.18, 0.07, r"$X_{sub}, Y_{sub}$", "white", 8)
    box(ax, 0.40, 0.40, 0.18, 0.095,
        "FROZEN targets:\n" r"$L_{sub},\ h(G_{sub})$" "\n" r"$(\mu_{tr},\sigma_{tr}),\ U_K^{(s)}$", C_FROZEN, 7.8)
    box(ax, 0.40, 0.315, 0.18, 0.07, r"$Y_{sub}$ (label, no-grad)", C_IO, 8)

    # ---- Stage 3 ----
    box(ax, 0.645, 0.10, 0.235, 0.66, "", C_STAGE)
    ax.text(0.7625, 0.725, "Stage 3\nHeterophily-aware Loss Opt.", ha="center", va="center",
            fontsize=9.5, fontweight="bold")
    box(ax, 0.66, 0.605, 0.205, 0.075, r"learnable: $\tilde X{\leftarrow}X_{sub}$, $c{\leftarrow}\mathbf{1}$", C_LEARN, 8)
    box(ax, 0.66, 0.515, 0.205, 0.075, r"$\tilde A=U_K^{(s)}\mathrm{diag}(\sigma(c))U_K^{(s)\top}$", "white", 8)
    # losses
    box(ax, 0.655, 0.30, 0.066, 0.10, r"$\mathcal{L}_{dm}$" "\n(feat moment)", C_LOSS, 7.8)
    box(ax, 0.729, 0.30, 0.066, 0.10, r"$\mathcal{L}_{spec}$" "\n" r"$\mathrm{Tr}(L^k)$", C_LOSS, 7.8)
    box(ax, 0.803, 0.30, 0.066, 0.10, r"$\mathcal{L}_{het}$" "\n" r"$h(G)$", C_LOSS, 7.8)
    # gradient targets
    box(ax, 0.66, 0.155, 0.095, 0.08, r"grad $\to \tilde X$", C_LEARN, 8)
    box(ax, 0.77, 0.155, 0.095, 0.08, r"grad $\to c$", C_LEARN, 8)
    arrow(ax, 0.688, 0.30, 0.705, 0.235, color="#1a7a1a", lw=1.2)            # L_dm -> X~
    arrow(ax, 0.762, 0.30, 0.80, 0.235, color="#b03030", lw=1.2)            # L_spec -> c
    arrow(ax, 0.836, 0.30, 0.83, 0.235, color="#b03030", lw=1.2)           # L_het -> c

    # Output
    box(ax, 0.905, 0.40, 0.085, 0.16,
        r"Output" "\n" r"$G'{=}(\tilde A^{*},$" "\n" r"$\tilde X^{*},Y_{sub})$" "\n\n" "GPRGNN\nstudent", C_IO, 8, bold=True)

    # ---- inter-stage arrows ----
    arrow(ax, 0.11, 0.52, 0.14, 0.52)
    arrow(ax, 0.35, 0.52, 0.385, 0.52, label=r"$V_s, U_K$")
    arrow(ax, 0.595, 0.52, 0.645, 0.52, label="frozen targets")
    arrow(ax, 0.88, 0.46, 0.905, 0.46, label=r"$\tilde A^{*},\tilde X^{*}$")

    # legend
    lx, ly = 0.02, 0.06
    for i, (c, t) in enumerate([(C_FROZEN, "frozen target (no grad)"),
                                (C_LEARN, "learnable / gradient"),
                                (C_LOSS, "loss term")]):
        box(ax, lx + i * 0.22, ly, 0.03, 0.04, "", c)
        ax.text(lx + i * 0.22 + 0.045, ly + 0.02, t, ha="left", va="center", fontsize=8)
    ax.text(0.66, 0.02, r"gradient decoupling: $\mathcal{L}_{dm}\!\to\!\tilde X$ (data space),"
            r"  $\mathcal{L}_{spec},\mathcal{L}_{het}\!\to\! c$ (spectral space)",
            ha="left", va="center", fontsize=8, style="italic")

    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_flowchart_v2.png", dpi=160, bbox_inches="tight")
    fig.savefig(f"{OUT}/fig1_flowchart_v2.pdf", bbox_inches="tight")
    print("saved:", f"{OUT}/fig1_flowchart_v2.png")


if __name__ == "__main__":
    main()
