"""Generate publication-ready figures F1-F5 from saved CSVs in results/stream_tent/ (no GPU needed).

Figures (matching PHASE5_PLAN.md Section 5):
  F1_error_per_cycle.png  : Online error across 10 cycles (Source, BN-adapt, TENT, TENT+IM, RDumb T=250/1000, TENT+IM+T250)
  F2_failure_modes.png    : Two failure modes side-by-side: marginal collapse (H(p_bar), top_frac) vs balanced-marginal degradation (online_err)
  F3_dose_response.png    : SGD+IM dose-response across c = eta / eta*_min (per cycle and gradient-flow time eta x steps)
  F4_reset_sweep.png      : Reset period sweep T in {100, 150, 250, 350, 500, 1000, 2000} + T=350 s-profile vs BN-adapt
  F5_factorial.png        : 2x2 factorial (lam in {0, 1} x T in {250, 1000}) showing interaction effect

(F6 is produced by scripts/compare_toy_real.py.)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#56B4E9", "#444444"]
INK, MUTED = "#222222", "#777777"


def style(ax: plt.Axes) -> None:
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def fig_f1_error_per_cycle(cyc: pd.DataFrame, agg: pd.DataFrame, out_dir: Path, baselines_dir: Path | None = None) -> None:
    specs = [
        ("source", "Source", "#777777", ":"),
        ("bn_adapt", "BN-adapt", "#444444", "--"),
        ("tent", "TENT (Adam)", C[3], "-"),
        ("tent_im_lam1", "TENT+IM (lam=1)", C[2], "-"),
        ("rdumb_T1000", "RDumb-style (T=1000)", C[4], "-."),
        ("rdumb_T250", "RDumb-style (T=250)", C[0], "-"),
        ("tent_im_lam1_T250", "TENT+IM + Reset (lam=1, T=250)", C[1], "-"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    for m, label, col, ls in specs:
        g = cyc[cyc["method"] == m].sort_values("cycle")
        if g.empty:
            arow = agg[agg["method"] == m]
            if not arow.empty:
                ax.axhline(float(arow.iloc[0]["overall_err_mean"]), color=col, lw=1.7, ls=ls, label=f"{label} (mean)")
            continue
        ax.plot(g["cycle"], g["err_mean"], color=col, lw=1.9, ls=ls, marker="o", ms=3.5, label=label)
        if g["err_std"].notna().any():
            sd = g["err_std"].fillna(0.0)
            ax.fill_between(g["cycle"], np.clip(g["err_mean"] - sd, 0, 1), np.clip(g["err_mean"] + sd, 0, 1),
                            color=col, alpha=0.14, lw=0)

    if baselines_dir is not None and baselines_dir.exists():
        import json
        b_specs = [
            ("eata", "EATA (seed 0)", "#56B4E9", "--"),
            ("sar", "SAR (seed 0)", "#8C564B", "--"),
            ("rotta", "RoTTA (seed 0)", "#332288", "-."),
            ("cotta", "CoTTA (seed 0)", "#AA4499", ":"),
            ("stable_tta", "StaBLE-TTA [Ours, seed 0]", "#117733", "-"),
        ]
        for bm, label, col, ls in b_specs:
            sfiles = sorted((baselines_dir / bm).glob("*_seed*/summary.json"))
            if not sfiles:
                continue
            series = [json.loads(sf.read_text())["err_by_cycle"] for sf in sfiles if "err_by_cycle" in json.loads(sf.read_text())]
            if not series:
                continue
            n = min(len(x) for x in series)
            arr = np.mean([x[:n] for x in series], axis=0)
            ax.plot(np.arange(n), arr, color=col, lw=1.6, ls=ls, marker="^", ms=3.5, label=label)

    ax.set(xlabel="Cycle (each = 15 corruptions x 50 batches)", ylabel="Mean online error",
           title="F1: Error over 10 cycles on CIFAR-10-C (severity 5)", ylim=(0.15, 0.92))
    style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "F1_error_per_cycle.png")
    plt.close(fig)


def fig_f2_failure_modes(exp_dir: Path, out_dir: Path) -> None:
    methods = [
        ("tent", "TENT (marginal collapse)", C[3], "-"),
        ("tent_im_lam1", "TENT+IM Adam (degrades, balanced)", C[2], "-"),
        ("tent_im_sgd_lam1", "TENT+IM SGD c=0.5 (degrades, balanced)", C[4], "--"),
        ("tent_im_lam1_T250", "TENT+IM + Reset T=250 (stable)", C[1], "-"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.2), dpi=150)
    for m, label, col, ls in methods:
        files = sorted((exp_dir / m).glob("*_seed*/metrics.csv"))
        if not files:
            continue
        dfs = [pd.read_csv(f, usecols=["step", "online_err", "H_bar_ema", "top_frac"]) for f in files]
        merged = pd.concat(dfs, ignore_index=True).groupby("step", as_index=False).mean(numeric_only=True)
        # smooth online_err with trailing 150-step window for readability
        err_roll = merged["online_err"].rolling(150, min_periods=20).mean()
        axs[0].plot(merged["step"], merged["H_bar_ema"], color=col, lw=1.7, ls=ls, label=label)
        axs[1].plot(merged["step"], merged["top_frac"], color=col, lw=1.7, ls=ls, label=label)
        axs[2].plot(merged["step"], err_roll, color=col, lw=1.7, ls=ls, label=label)

    axs[0].axhline(np.log(10), color=MUTED, lw=0.8, ls=":")
    axs[0].set(xlabel="Step", ylabel="H(p_bar) EMA [nats]", title="(a) Marginal entropy")
    axs[1].axhline(0.9, color=MUTED, lw=0.8, ls=":")
    axs[1].set(xlabel="Step", ylabel="Top predicted-class fraction", title="(b) Collapse indicator", ylim=(0.05, 1.03))
    axs[2].set(xlabel="Step", ylabel="Trailing 150-step online error", title="(c) Error degradation")
    for a in axs:
        style(a)
    axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle("F2: Separating Marginal Collapse from Balanced-Marginal Degradation", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out_dir / "F2_failure_modes.png")
    plt.close(fig)


def fig_f3_dose_response(cyc: pd.DataFrame, agg: pd.DataFrame, out_dir: Path) -> None:
    arms = [
        ("tent_im_sgd_lam1", "c=0.5 (eta=0.1429)", 0.1429, C[0]),
        ("tent_im_sgd_lam1_c0p9", "c=0.9 (eta=0.2571)", 0.2571, C[5]),
        ("tent_im_sgd_lam1_c1p1", "c=1.1 (eta=0.3143)", 0.3143, C[2]),
        ("tent_im_sgd_lam1_c2p0", "c=2.0 (eta=0.5714)", 0.5714, C[3]),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=150)
    for m, label, lr, col in arms:
        g = cyc[cyc["method"] == m].sort_values("cycle")
        if g.empty:
            continue
        axs[0].plot(g["cycle"], g["err_mean"], "-o", color=col, lw=1.8, ms=4, label=label)
        t_mid = lr * 750.0 * (g["cycle"].to_numpy() + 0.5)
        axs[1].plot(t_mid, g["err_mean"], "-o", color=col, lw=1.8, ms=4, label=label)

    for ref, name in [("bn_adapt", "BN-adapt"), ("source", "Source")]:
        row = agg[agg["method"] == ref]
        if not row.empty:
            v = float(row.iloc[0]["overall_err_mean"])
            for a in axs:
                a.axhline(v, color=MUTED, lw=1.0, ls="--")
                a.text(a.get_xlim()[1], v, f" {name}", va="bottom", ha="right", fontsize=8, color=MUTED)

    axs[0].set(xlabel="Cycle index", ylabel="Mean online error", title="(a) Error vs. cycle")
    axs[1].set(xlabel="Gradient-flow time (eta x steps)", ylabel="Mean online error", title="(b) Error vs. eta x steps")
    for a in axs:
        style(a)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("F3: SGD + IM (lam=1) Dose-Response Around Source-Weight eta*_min = 0.2857", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out_dir / "F3_dose_response.png")
    plt.close(fig)


def fig_f4_reset_sweep(agg: pd.DataFrame, sprof: pd.DataFrame, out_dir: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=150)
    t_methods = [
        (100, "rdumb_T100"),
        (150, "rdumb_T150"),
        (250, "rdumb_T250"),
        (350, "rdumb_T350"),
        (500, "rdumb_T500"),
        (1000, "rdumb_T1000"),
        (2000, "rdumb_T2000"),
    ]
    xs, ys, es = [], [], []
    for t_val, m in t_methods:
        row = agg[agg["method"] == m]
        if not row.empty:
            xs.append(t_val)
            ys.append(float(row.iloc[0]["overall_err_mean"]))
            es.append(0.0 if pd.isna(row.iloc[0]["overall_err_std"]) else float(row.iloc[0]["overall_err_std"]))
    axs[0].errorbar(xs, ys, yerr=es, fmt="-o", color=C[0], lw=1.8, ms=5, capsize=3, label="RDumb-style (lam=0)")

    for t_val, m in [(250, "tent_im_lam1_T250"), (1000, "tent_im_lam1_T1000")]:
        row = agg[agg["method"] == m]
        if not row.empty:
            axs[0].scatter([t_val], [float(row.iloc[0]["overall_err_mean"])], color=C[1], s=55, zorder=4,
                           label="TENT+IM + Reset (lam=1)" if t_val == 250 else None)

    bn = agg[agg["method"] == "bn_adapt"]
    if not bn.empty:
        axs[0].axhline(float(bn.iloc[0]["overall_err_mean"]), color=MUTED, lw=1.0, ls="--", label="BN-adapt")

    axs[0].set(xscale="log", xlabel="Reset period T (steps, log scale)", ylabel="Overall online error",
               title="(a) Overall error vs. reset period T")
    style(axs[0])
    axs[0].legend(frameon=False, fontsize=8)

    if not sprof.empty:
        g = sprof[sprof["method"] == "rdumb_T350"].sort_values("bin_start")
        axs[1].plot(g["bin_start"], g["mean_diff"], "-o", color=C[0], lw=1.8, ms=4, label="rdumb_T350 - BN-adapt")
        axs[1].axhline(0.0, color=INK, lw=0.9, ls="--")
        axs[1].set(xlabel="Steps since reset (bin start, width 25)", ylabel="Mean excess error vs. BN-adapt",
                   title="(b) Identifiable reset-horizon profile (T=350)")
        style(axs[1])
        axs[1].legend(frameon=False, fontsize=8)

    fig.suptitle("F4: Periodic Reset Horizon and Error vs. Steps Since Reset", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out_dir / "F4_reset_sweep.png")
    plt.close(fig)


def fig_f5_factorial(agg: pd.DataFrame, out_dir: Path) -> None:
    cells = {
        (0, 250): "rdumb_T250",
        (0, 1000): "rdumb_T1000",
        (1, 250): "tent_im_lam1_T250",
        (1, 1000): "tent_im_lam1_T1000",
    }
    fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=150)
    for lam, col, label in [(0, C[3], "lam = 0 (plain entropy)"), (1, C[1], "lam = 1 (info-max)")]:
        ts, errs, stds = [], [], []
        for t_val in (250, 1000):
            row = agg[agg["method"] == cells[(lam, t_val)]]
            if not row.empty:
                ts.append(t_val)
                errs.append(float(row.iloc[0]["overall_err_mean"]))
                stds.append(0.0 if pd.isna(row.iloc[0]["overall_err_std"]) else float(row.iloc[0]["overall_err_std"]))
        ax.errorbar([0, 1][:len(ts)], errs, yerr=stds, fmt="-o", color=col, lw=2.0, ms=6, capsize=4, label=label)

    bn = agg[agg["method"] == "bn_adapt"]
    if not bn.empty:
        ax.axhline(float(bn.iloc[0]["overall_err_mean"]), color=MUTED, lw=1.0, ls="--", label="BN-adapt")

    ax.set_xticks([0, 1], ["T = 250", "T = 1000"])
    ax.set(xlabel="Reset period T", ylabel="Overall online error (3 seeds)",
           title="F5: 2x2 Factorial Interaction (Marginal Term x Reset Period)")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "F5_factorial.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="results/stream_tent")
    ap.add_argument("--baselines-dir", default="results/baselines_cifar10c")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    exp_dir = Path(a.exp_dir)
    out_dir = Path(a.out) if a.out else (exp_dir / "paper_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    agg = pd.read_csv(exp_dir / "aggregate.csv")
    cyc = pd.read_csv(exp_dir / "aggregate_per_cycle.csv")
    sprof_path = exp_dir / "error_vs_steps_since_reset.csv"
    sprof = pd.read_csv(sprof_path) if sprof_path.exists() else pd.DataFrame()

    fig_f1_error_per_cycle(cyc, agg, out_dir, Path(a.baselines_dir) if a.baselines_dir else None)
    fig_f2_failure_modes(exp_dir, out_dir)
    fig_f3_dose_response(cyc, agg, out_dir)
    fig_f4_reset_sweep(agg, sprof, out_dir)
    fig_f5_factorial(agg, out_dir)
    print("Saved F1-F5 figures in:", out_dir)


if __name__ == "__main__":
    main()
