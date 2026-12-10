"""Generate clean, publication-grade architecture diagrams for StaBLE-TTA v2 (PPT + Report)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_col: str = "#111827",
    body_col: str = "#374151",
    title_fs: float = 9.5,
    body_fs: float = 8.0,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(patch)
    cx = x + w * 0.5
    if body:
        ax.text(cx, y + h * 0.72, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col, zorder=3)
        ax.text(cx, y + h * 0.34, body, ha="center", va="center", fontsize=body_fs, color=body_col, linespacing=1.28, zorder=3)
    else:
        ax.text(cx, y + h * 0.5, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col, zorder=3)


def _arrow(ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float], label: str = "", rad: float = 0.0, col: str = "#374151", lx: float = 0.0, ly: float = 0.0) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=col,
        linewidth=1.45,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + lx
        my = 0.5 * (p1[1] + p2[1]) + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.6, color=col, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=5)


def make_architecture_figure(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=220)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Header banner
    ax.text(0.5, 0.96, "StaBLE-TTA v2 System Architecture: Honest Pre-Update Inference + Stabilised Continual Adaptation",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.922, "Prevents both Marginal Collapse (H(p_bar) -> 0) and Balanced-Marginal Drift across Continual & Imbalanced Streams",
            ha="center", va="center", fontsize=9.0, color="#475569")

    # Background stage containers
    stage1 = FancyBboxPatch((0.02, 0.54), 0.96, 0.35, boxstyle="round,pad=0.01,rounding_size=0.02",
                            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, linestyle="--", zorder=1)
    stage2 = FancyBboxPatch((0.02, 0.04), 0.96, 0.38, boxstyle="round,pad=0.01,rounding_size=0.02",
                            facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.2, linestyle="--", zorder=1)
    ax.add_patch(stage1)
    ax.add_patch(stage2)
    ax.text(0.035, 0.87, "STAGE 1: Honest Pre-Update Prediction (No Leakage)", fontsize=8.8, fontweight="bold", color="#0369A1")
    ax.text(0.035, 0.398, "STAGE 2: Label-Free Stabilised Adaptation & Safeguards", fontsize=8.8, fontweight="bold", color="#15803D")

    # Stage 1 nodes (y=0.60, h=0.23)
    _box(ax, 0.04, 0.60, 0.16, 0.23, "Test Batch x_t", "Unlabelled continual\nstream (bs=200)\nBalanced / Skewed / CCC", "#E0F2FE", "#0284C7", title_col="#0C4A6E")
    _box(ax, 0.25, 0.60, 0.20, 0.23, "2-View Flip Batching", "Concat [x_t, flip(x_t)]\nin 1 GPU forward pass\n(Invariant augmentation)", "#EFF6FF", "#2563EB", title_col="#1E3A8A")
    _box(ax, 0.50, 0.60, 0.23, 0.23, "ResNet-18 + EMA BN", "Frozen Conv Backbone\nTrainable BN (gamma, beta)\nEMA teacher theta_EMA", "#EEF2FF", "#4F46E5", title_col="#312E81")
    _box(ax, 0.78, 0.60, 0.18, 0.23, "Output Pred y_hat_t", "p_bar = 0.5(p_raw + p_flip)\nHonest online metrics\n& Drift/Reset check", "#ECFDF5", "#059669", title_col="#065F46")

    _arrow(ax, (0.215, 0.715), (0.235, 0.715))
    _arrow(ax, (0.465, 0.715), (0.485, 0.715))
    _arrow(ax, (0.745, 0.715), (0.765, 0.715))

    # Stage 2 nodes (y=0.09, h=0.25) with clean gaps between boxes
    _box(ax, 0.04, 0.09, 0.17, 0.25, "Balanced Replay Buffer", "Per-class slots (K x m)\nLowest-entropy images\nw/ aging penalty\nStops imbalanced skew", "#FEF3C7", "#D97706", title_col="#78350F", body_fs=7.5)
    _box(ax, 0.29, 0.09, 0.23, 0.25, "Reliability Gate + IM", "w_i = exp(-(H_i - e_0)) 1[H_i < e_0]\n0.5 L_ent(x_t) + 0.5 L_ent(x_mem)\n- lam * H(p_bar(x_mem))", "#FFE4E6", "#E11D48", title_col="#881337", body_fs=7.5)
    _box(ax, 0.58, 0.09, 0.17, 0.25, "Source Trust Region", "+ gamma ||theta_BN - theta_0||^2\nBounds drift w/o clean\nFisher passes (gamma=0.03)", "#F3E8FF", "#9333EA", title_col="#581C87", body_fs=7.5)
    _box(ax, 0.80, 0.09, 0.16, 0.25, "Adam + EMA & Reset", "1-step Adam (lr=3e-3)\nEMA update (alpha=0.75)\nHorizon reset T_max=150", "#DCFCE7", "#16A34A", title_col="#14532D", body_fs=7.5)

    # Inter-stage & intra-stage arrows (clean corridor at y ~ 0.48)
    _arrow(ax, (0.87, 0.585), (0.125, 0.355), label="confident (x_t, y_hat_t, H_t)", rad=0.06, col="#B45309", lx=0.02, ly=0.028)
    _arrow(ax, (0.12, 0.585), (0.37, 0.355), label="x_t", rad=0.06, col="#374151", lx=-0.02, ly=0.02)
    _arrow(ax, (0.225, 0.215), (0.275, 0.215), label="x_mem", ly=0.05)
    _arrow(ax, (0.535, 0.215), (0.565, 0.215))
    _arrow(ax, (0.765, 0.215), (0.785, 0.215))
    _arrow(ax, (0.88, 0.355), (0.615, 0.585), label="theta_EMA -> batch t+1", rad=0.11, col="#15803D", lx=0.08, ly=0.01)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved architecture diagram:", out_path)


if __name__ == "__main__":
    make_architecture_figure(REPO / "paper" / "figures" / "architecture_stable_tta.png")
    make_architecture_figure(REPO / "results" / "stream_tent" / "paper_figures" / "F0_architecture.png")
