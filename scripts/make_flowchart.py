"""Generate crisp MVI-Lab styled Methodology Flowchart diagram (paper/figures/methodology_flowchart.png)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]

TEAL = "#028090"
DARK_TEAL = "#016070"
BLUE = "#2471A3"
TINT = "#E8F4F6"
INK = "#1C2833"


def _step_box(ax: plt.Axes, x: float, y: float, w: float, h: float, step: str, title: str, desc: str, fc: str = TINT, ec: str = TEAL) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=1.7, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + 0.025, y + h * 0.72, step, ha="left", va="center", fontsize=8.5, fontweight="bold",
            color="white", bbox=dict(boxstyle="round,pad=0.22", fc=ec, ec="none"), zorder=3)
    ax.text(x + 0.145, y + h * 0.72, title, ha="left", va="center", fontsize=9.8, fontweight="bold", color=DARK_TEAL, zorder=3)
    ax.text(x + 0.025, y + h * 0.30, desc, ha="left", va="center", fontsize=8.2, color=INK, linespacing=1.25, zorder=3)


def main() -> None:
    fig, ax = plt.subplots(figsize=(6.8, 7.2), dpi=220)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.965, "Methodology Flowchart (CS1503 Problem 11)", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color=DARK_TEAL)

    steps = [
        ("STEP 1", "Data & Stream Preparation",
         "CIFAR-10-C (15 corruptions x 10 cycles), CIFAR-100-C (K=100),\nCCC severity schedule, & Dirichlet alpha=0.5 imbalanced streams", TINT, TEAL),
        ("STEP 2", "Preprocessing & Replay Buffer",
         "uint8 NHWC -> float32 NCHW + channel normalisation; batched 2-view\n[x_t, flip(x_t)] & per-class low-entropy replay buffer B", "#EFF6FF", BLUE),
        ("STEP 3", "Model & Dynamical Analysis Setup",
         "Linear-softmax theory (bias flow b_dot, basin g_c, Hessian alpha_J)\n+ ResNet-18 (frozen Conv backbone, trainable BN gamma/beta)", TINT, TEAL),
        ("STEP 4", "StaBLE-TTA v2 Adaptation",
         "0.5 L_rel(x_t) + 0.5 L_ent(x_mem) - lam H(p_bar_mem) + gamma ||d_BN||^2\n1-step Adam (lr=3e-3), EMA teacher (alpha=0.75), reset T_max=150", "#F0FDF4", "#16A34A"),
        ("STEP 5", "Honest Pre-Update Evaluation",
         "Online pre-update accuracy, H(p_bar) EMA collapse check, Lanczos\ncurvature, Hungarian confusion & factorial diagnostics (124 tests)", "#FEF3C7", "#D97706"),
    ]

    ys = [0.77, 0.60, 0.43, 0.26, 0.09]
    h = 0.125
    for idx, ((st, title, desc, fc, ec), y) in enumerate(zip(steps, ys)):
        _step_box(ax, 0.04, y, 0.92, h, st, title, desc, fc, ec)
        if idx < len(steps) - 1:
            arr = FancyArrowPatch(
                (0.50, y - 0.012), (0.50, ys[idx + 1] + h + 0.014),
                arrowstyle="-|>,head_length=5.5,head_width=3.5",
                color=TEAL, linewidth=1.8, zorder=4,
            )
            ax.add_patch(arr)

    out = REPO / "paper" / "figures" / "methodology_flowchart.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved flowchart:", out)


if __name__ == "__main__":
    main()
