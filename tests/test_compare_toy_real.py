"""Unit tests for scripts/compare_toy_real.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_toy_real as ctr  # noqa: E402


def test_load_and_summarize_toy_real(tmp_path: Path) -> None:
    toy_dir = tmp_path / "toy_basin"
    toy_dir.mkdir()
    pd.DataFrame(
        [
            {"ratio": 0.9, "delta": 6.4, "step": 0, "H_bar": math.log(5) * 0.9, "mean_H": 0.2, "top_frac": 0.4, "acc": 0.8, "b_gap": 6.4},
            {"ratio": 0.9, "delta": 6.4, "step": 100, "H_bar": math.log(5) * 1.0, "mean_H": 0.15, "top_frac": 0.2, "acc": 0.95, "b_gap": 0.2},
            {"ratio": 1.1, "delta": 7.8, "step": 0, "H_bar": math.log(5) * 0.8, "mean_H": 0.2, "top_frac": 0.5, "acc": 0.7, "b_gap": 7.8},
            {"ratio": 1.1, "delta": 7.8, "step": 100, "H_bar": 0.001, "mean_H": 0.001, "top_frac": 1.0, "acc": 0.2, "b_gap": 24.0},
        ]
    ).to_csv(toy_dir / "trajectories.csv", index=False)

    exp_dir = tmp_path / "exp"
    for m, h_end, tf_end in [("tent", 0.2, 0.95), ("tent_im_lam1", math.log(10), 0.13)]:
        rdir = exp_dir / m / "hash_seed0"
        rdir.mkdir(parents=True)
        pd.DataFrame(
            [
                {"step": 0, "H_bar_ema": math.log(10), "top_frac": 0.12, "online_err": 0.30},
                {"step": 10, "H_bar_ema": h_end, "top_frac": tf_end, "online_err": 0.50},
            ]
        ).to_csv(rdir / "metrics.csv", index=False)

    pop_df = pd.DataFrame(
        [
            {"sep": 1.0, "lam": 0.0, "alpha_L": -0.1, "s": 0.16, "lam_critical": 0.78, "alpha_J": -0.1, "eta_star_pop": float("nan")},
            {"sep": 1.0, "lam": 1.0, "alpha_L": -0.1, "s": 0.16, "lam_critical": 0.78, "alpha_J": 0.03, "eta_star_pop": 66.7},
        ]
    )
    curv_df = pd.DataFrame(
        [
            {"corruption": "gaussian_noise", "lam": 0.0, "lam_max": 5.0, "eta_star_gd": 0.4},
            {"corruption": "gaussian_noise", "lam": 1.0, "lam_max": 4.0, "eta_star_gd": 0.5},
        ]
    )

    toy_traj = ctr.load_toy_trajectories(toy_dir)
    real_traj = ctr.load_real_trajectories(exp_dir, ["tent", "tent_im_lam1", "missing_method"])
    assert set(real_traj.keys()) == {"tent", "tent_im_lam1"}
    summary = ctr.summarize_comparison(toy_traj, real_traj, pop_df, curv_df)
    assert summary["real_trajectories"]["tent"]["top_frac_end"] == 0.95
    assert summary["real_trajectories"]["tent_im_lam1"]["H_bar_norm_end"] == 1.0
    assert summary["real_lanczos_curvature"]["lam_1"]["eta_star_gd_min"] == 0.5
    out_png = tmp_path / "toy_vs_real.png"
    ctr.make_figure(toy_traj, real_traj, pop_df, curv_df, out_png)
    assert out_png.exists() and out_png.stat().st_size > 0
