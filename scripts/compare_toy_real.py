"""Phase 5 toy-vs-real comparison (reads saved CSVs only; no GPU needed).

Compares three aspects from PHASE5_PLAN.md Section 4:
  (a) Collapse trajectory: normalized marginal entropy H(p_bar) / log K and top_frac
      in real-network CIFAR-10-C streams (TENT Adam, TENT SGD, TENT+IM lam=1) vs
      the toy linear-softmax model trajectories (below vs above basin boundary delta*).
  (b) Critical marginal-entropy weight lam_c: toy population lam_c vs the real-network
      range tested so far (lam >= 0.1 gives 0/3 collapses; lam in {0.01, 0.03} pending).
  (c) Local stability step-size scale eta*: toy population eta* = 2 / alpha_J vs
      measured ResNet-18 BN-parameter Lanczos eta*_GD = 2 / lambda_max (qualitative
      only: different parameterisations and sample/model scales).

Usage:
  python scripts/compare_toy_real.py
  python scripts/compare_toy_real.py --out results/stream_tent/toy_vs_real
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#56B4E9"]
INK, MUTED = "#222222", "#777777"


def style(ax: plt.Axes) -> None:
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def load_real_trajectories(exp_dir: Path, methods: list[str], n_classes: int = 10) -> dict[str, pd.DataFrame]:
    """Load per-step trajectories aggregated across seeds for each available method."""
    log_k = math.log(n_classes)
    out: dict[str, pd.DataFrame] = {}
    for m in methods:
        mdir = exp_dir / m
        if not mdir.exists():
            continue
        files = sorted(mdir.glob("*_seed*/metrics.csv"))
        if not files:
            continue
        dfs = []
        for f in files:
            df = pd.read_csv(f, usecols=["step", "H_bar_ema", "top_frac", "online_err"])
            df["H_bar_norm"] = df["H_bar_ema"] / log_k
            df["seed_file"] = f.parent.name
            dfs.append(df)
        merged = pd.concat(dfs, ignore_index=True)
        agg = (
            merged.groupby("step")
            .agg(
                H_bar_norm_mean=("H_bar_norm", "mean"),
                H_bar_norm_std=("H_bar_norm", lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0),
                top_frac_mean=("top_frac", "mean"),
                top_frac_std=("top_frac", lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0),
                err_mean=("online_err", "mean"),
                n_seeds=("seed_file", "nunique"),
            )
            .reset_index()
        )
        agg["progress"] = agg["step"] / max(1, int(agg["step"].max()))
        out[m] = agg
    return out


def load_toy_trajectories(toy_basin_dir: Path, n_classes: int = 5) -> pd.DataFrame:
    df = pd.read_csv(toy_basin_dir / "trajectories.csv")
    df["H_bar_norm"] = df["H_bar"] / math.log(n_classes)
    df["progress"] = df["step"] / df.groupby("ratio")["step"].transform("max").clip(lower=1)
    return df


def summarize_comparison(
    toy_traj: pd.DataFrame,
    real_traj: dict[str, pd.DataFrame],
    pop_df: pd.DataFrame,
    curv_df: pd.DataFrame,
) -> dict:
    """Build structured quantitative comparison dictionary."""
    toy_summary = {}
    for ratio, g in toy_traj.groupby("ratio"):
        g = g.sort_values("step")
        toy_summary[f"ratio_{ratio:g}"] = {
            "H_bar_norm_start": float(g["H_bar_norm"].iloc[0]),
            "H_bar_norm_end": float(g["H_bar_norm"].iloc[-1]),
            "top_frac_start": float(g["top_frac"].iloc[0]),
            "top_frac_end": float(g["top_frac"].iloc[-1]),
            "b_gap_end": float(g["b_gap"].iloc[-1]),
        }

    real_summary = {}
    for m, g in real_traj.items():
        g = g.sort_values("step")
        real_summary[m] = {
            "n_seeds": int(g["n_seeds"].iloc[0]),
            "H_bar_norm_start": float(g["H_bar_norm_mean"].iloc[0]),
            "H_bar_norm_end": float(g["H_bar_norm_mean"].iloc[-1]),
            "top_frac_start": float(g["top_frac_mean"].iloc[0]),
            "top_frac_end": float(g["top_frac_mean"].iloc[-1]),
            "max_top_frac_mean_curve": float(g["top_frac_mean"].max()),
        }

    pop0 = pop_df[pop_df["lam"] == 0.0].groupby("sep", as_index=False)[["alpha_L", "s", "lam_critical"]].mean()
    pop1 = pop_df[pop_df["lam"] == 1.0].groupby("sep", as_index=False)[["alpha_J", "eta_star_pop"]].mean()

    curv_summary = {}
    for lam, g in curv_df.groupby("lam"):
        curv_summary[f"lam_{lam:g}"] = {
            "n_segments": int(len(g)),
            "lam_max_min": float(g["lam_max"].min()),
            "lam_max_median": float(g["lam_max"].median()),
            "lam_max_max": float(g["lam_max"].max()),
            "eta_star_gd_min": float(g["eta_star_gd"].min()),
            "eta_star_gd_median": float(g["eta_star_gd"].median()),
            "eta_star_gd_max": float(g["eta_star_gd"].max()),
        }

    return {
        "toy_trajectories": toy_summary,
        "real_trajectories": real_summary,
        "toy_lam_critical_by_sep": pop0.to_dict(orient="records"),
        "toy_eta_star_lam1_by_sep": pop1.to_dict(orient="records"),
        "real_lanczos_curvature": curv_summary,
        "notes": {
            "H_bar_normalization": "Toy uses K=5 (log 5 = 1.6094); CIFAR-10-C uses K=10 (log 10 = 2.3026).",
            "eta_star_scale": "Toy eta* is for bias-only full-batch GD (K=5); real eta*_GD is for ~10k BN params on batch=200.",
            "lam_c_status": "Real-network lam >= 0.1 gives 0/3 collapses; lam in {0.01, 0.03} pending stream_lambda_threshold.yaml.",
        },
    }


def make_figure(
    toy_traj: pd.DataFrame,
    real_traj: dict[str, pd.DataFrame],
    pop_df: pd.DataFrame,
    curv_df: pd.DataFrame,
    out_png: Path,
) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=150)

    # Panel A: Normalized marginal entropy H(p_bar) / log K
    ax = axs[0]
    real_styles = {
        "tent": ("Real: TENT (Adam)", C[3], "-"),
        "tent_sgd": ("Real: TENT (SGD)", C[2], "-"),
        "tent_im_lam1": ("Real: TENT+IM (lam=1, Adam)", C[1], "-"),
    }
    for m, (label, col, ls) in real_styles.items():
        if m not in real_traj:
            continue
        g = real_traj[m]
        ax.plot(g["progress"], g["H_bar_norm_mean"], color=col, lw=1.8, ls=ls, label=label)
        if g["n_seeds"].iloc[0] > 1:
            lo = np.clip(g["H_bar_norm_mean"] - g["H_bar_norm_std"], 0.0, 1.05)
            hi = np.clip(g["H_bar_norm_mean"] + g["H_bar_norm_std"], 0.0, 1.05)
            ax.fill_between(g["progress"], lo, hi, color=col, alpha=0.14, lw=0)

    toy_styles = {
        0.9: ("Toy: delta0 = 0.9 x delta* (recovers)", C[0], "--"),
        1.1: ("Toy: delta0 = 1.1 x delta* (collapses)", C[4], "--"),
        1.5: ("Toy: delta0 = 1.5 x delta* (collapses)", C[5], ":"),
    }
    for r, (label, col, ls) in toy_styles.items():
        g = toy_traj[np.isclose(toy_traj["ratio"], r)]
        if len(g):
            ax.plot(g["progress"], g["H_bar_norm"], color=col, lw=1.5, ls=ls, label=label)

    ax.axhline(0.1, color=MUTED, lw=0.8, ls=":")
    ax.set(
        xlabel="Normalized trajectory progress (step / max_step)",
        ylabel="H(p_bar) / log K",
        title="(a) Marginal entropy collapse vs. recovery",
        ylim=(-0.03, 1.06),
    )
    style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    # Panel B: Top-class fraction trajectory
    ax = axs[1]
    for m, (label, col, ls) in real_styles.items():
        if m not in real_traj:
            continue
        g = real_traj[m]
        ax.plot(g["progress"], g["top_frac_mean"], color=col, lw=1.8, ls=ls, label=label)
        if g["n_seeds"].iloc[0] > 1:
            lo = np.clip(g["top_frac_mean"] - g["top_frac_std"], 0.0, 1.02)
            hi = np.clip(g["top_frac_mean"] + g["top_frac_std"], 0.0, 1.02)
            ax.fill_between(g["progress"], lo, hi, color=col, alpha=0.14, lw=0)
    for r, (label, col, ls) in toy_styles.items():
        g = toy_traj[np.isclose(toy_traj["ratio"], r)]
        if len(g):
            ax.plot(g["progress"], g["top_frac"], color=col, lw=1.5, ls=ls, label=label)

    ax.axhline(0.9, color=MUTED, lw=0.8, ls=":")
    ax.set(
        xlabel="Normalized trajectory progress (step / max_step)",
        ylabel="Top predicted-class fraction",
        title="(b) Rich-get-richer takeoff (real vs. toy)",
        ylim=(0.05, 1.03),
    )
    style(ax)

    # Panel C: Stability step-size limit eta* (different parameterisations: qualitative scale contrast)
    ax = axs[2]
    pop1 = pop_df[pop_df["lam"] == 1.0].groupby("sep", as_index=False)["eta_star_pop"].mean()
    ax.plot(pop1["sep"], pop1["eta_star_pop"], "-o", color=C[0], lw=1.6, ms=4, label="Toy bias-only (lam=1, pop)")

    c1 = curv_df[np.isclose(curv_df["lam"], 1.0)]
    if len(c1):
        eta_min = float(c1["eta_star_gd"].min())
        eta_med = float(c1["eta_star_gd"].median())
        eta_max = float(c1["eta_star_gd"].max())
        ax.axhspan(eta_min, eta_max, color=C[3], alpha=0.18, label=f"ResNet-18 BN range [{eta_min:.2f}, {eta_max:.2f}]")
        ax.axhline(eta_med, color=C[3], lw=1.5, ls="--", label=f"ResNet-18 BN median ({eta_med:.2f})")

    ax.set_yscale("log")
    ax.set(
        xlabel="Toy class separation (sep)",
        ylabel="Local GD stability limit eta* = 2 / lambda_max",
        title="(c) Curvature / eta* scale (distinct parameterisations)",
    )
    style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.suptitle(
        "Qualitative Toy-vs-Real Comparison (Toy K=5 bias-only GD vs. ResNet-18 CIFAR-10-C severity 5)",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy-basin", default="results/toy_basin/489889f9")
    ap.add_argument("--toy-stability", default="results/toy_stability/5dd255d1")
    ap.add_argument("--exp-dir", default="results/stream_tent")
    ap.add_argument("--curvature", default="results/curvature/curv_lanczos/curvature.csv")
    ap.add_argument("--out", default="results/stream_tent/toy_vs_real")
    a = ap.parse_args()

    toy_traj = load_toy_trajectories(Path(a.toy_basin))
    real_traj = load_real_trajectories(Path(a.exp_dir), ["tent", "tent_sgd", "tent_im_lam1", "tent_im_sgd_lam1"])
    pop_df = pd.read_csv(Path(a.toy_stability) / "population.csv")
    curv_df = pd.read_csv(a.curvature)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_comparison(toy_traj, real_traj, pop_df, curv_df)
    (out_dir / "toy_vs_real_summary.json").write_text(json.dumps(summary, indent=2))
    make_figure(toy_traj, real_traj, pop_df, curv_df, out_dir / "toy_vs_real.png")

    print("Saved:", out_dir / "toy_vs_real.png")
    print("Saved:", out_dir / "toy_vs_real_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
