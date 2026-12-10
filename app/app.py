"""Interactive Live Project Demonstration App (Streamlit).

Run with:
    .\\.venv\\Scripts\\python.exe -m streamlit run app/app.py
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
import streamlit as st
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.data.cifar10c import CORRUPTIONS_15, load_corruption
from src.data.tensors import to_tensor
from src.metrics.collapse import batch_metrics
from src.models.loader import load_source_model
from src.theory.dynamics import bias_flow_from_logp
from src.theory.toy_model import MixtureSpec, bayes_init, entropy_stats, make_mixture
from src.tta import build_method

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

st.set_page_config(page_title="TTA Entropy Collapse & StaBLE-TTA Demo", layout="wide")
st.title("When Does Entropy Minimisation Collapse? — Live Demo & StaBLE-TTA")
st.caption("CS1503 Problem 11 · Dynamical Analysis + Stable Continual Test-Time Adaptation")


@st.cache_resource
def load_model_cached():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = REPO / "checkpoints" / "resnet18_cifar10_seed0.pt"
    if not ckpt.exists():
        return None, dev
    model, _ = load_source_model({"source": "checkpoint", "checkpoint": str(ckpt), "num_classes": 10}, dev)
    return model, dev


tab1, tab2, tab3 = st.tabs([
    "1. Live Corruption Adaptation Demo",
    "2. Dynamical Theory Simulator (Toy Model)",
    "3. Benchmark Tables & Paper Figures",
])

with tab1:
    st.subheader("Live Continual Adaptation on CIFAR-10-C")
    model, dev = load_model_cached()
    c10_root = REPO / "data_cache" / "CIFAR-10-C"
    if model is None or not c10_root.exists():
        missing = []
        if model is None:
            missing.append("`checkpoints/resnet18_cifar10_seed0.pt` (run `python scripts/train_source.py --dataset cifar10`)")
        if not c10_root.exists():
            missing.append("`data_cache/CIFAR-10-C/` (run `python scripts/download_cifar10c.py`)")
        st.warning(
            "Live CIFAR-10-C adaptation requires local weights and data (excluded from git by `.gitignore`):\n- "
            + "\n- ".join(missing)
            + "\n\n**Tab 2 (Dynamical Theory Simulator)** works immediately with zero downloads."
        )
    else:
        colA, colB, colC = st.columns(3)
        corruption = colA.selectbox("Corruption", list(CORRUPTIONS_15), index=0)
        severity = colB.slider("Severity", 1, 5, 5)
        n_batches = colC.slider("Batches to stream (bs=200)", 5, 50, 20)

        if st.button("Run Live Comparison (Source vs. TENT vs. TENT+IM vs. StaBLE-TTA)", type="primary"):
            x_all, y_all = load_corruption(c10_root, corruption, severity)
            methods_cfg = {
                "Source": ("source", {}),
                "BN-adapt": ("bn_adapt", {}),
                "TENT (lam=0)": ("tent", {"kind": "tent", "optimizer": "adam", "lr": 1e-3, "lam": 0.0}),
                "TENT+IM (lam=1)": ("tent", {"kind": "tent", "optimizer": "adam", "lr": 1e-3, "lam": 1.0}),
                "StaBLE-TTA (Ours)": ("stable_tta", {"kind": "stable_tta", "optimizer": "adam", "lr": 3e-3, "lam": 1.0, "anchor_gamma": 0.03, "max_steps_between_resets": 150, "use_flip": True, "use_reliable": True, "ema_alpha": 0.75, "mem_per_class": 4, "im_on_mem": True}),
            }
            runners = {label: build_method(k, copy.deepcopy(model), cfg) for label, (k, cfg) in methods_cfg.items()}
            records = []
            sample_preds = {}
            prog = st.progress(0)
            for b in range(n_batches):
                xb_np = x_all[b * 200:(b + 1) * 200]
                yb_np = y_all[b * 200:(b + 1) * 200]
                xb = to_tensor(xb_np, dev, "nchw")
                for label, m in runners.items():
                    logits = m(xb).float().cpu().numpy()
                    met, _ = batch_metrics(logits, yb_np)
                    records.append({
                        "batch": b,
                        "method": label,
                        "accuracy": 1.0 - met["online_err"],
                        "H_bar": met["H_bar_batch"],
                        "top_frac": met["top_frac"],
                    })
                    if b == n_batches - 1:
                        sample_preds[label] = logits.argmax(1)[:6]
                prog.progress((b + 1) / n_batches)

            df = pd.DataFrame(records)
            summary = df.groupby("method", as_index=False)[["accuracy", "H_bar", "top_frac"]].mean()
            summary["accuracy"] = (summary["accuracy"] * 100).round(2)
            summary = summary.rename(columns={"accuracy": "Mean Accuracy (%)", "H_bar": "Mean H(p_bar)", "top_frac": "Mean Top-Class Share"})
            st.dataframe(summary.sort_values("Mean Accuracy (%)", ascending=False), use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            c1.line_chart(df.pivot(index="batch", columns="method", values="accuracy"))
            c1.caption("Online Accuracy over Streaming Batches")
            c2.line_chart(df.pivot(index="batch", columns="method", values="H_bar"))
            c2.caption("Marginal Entropy H(p_bar) [Collapse -> 0]")

            st.markdown("**Final Batch Sample Predictions (6 corrupted images):**")
            img_cols = st.columns(6)
            last_x = x_all[(n_batches - 1) * 200:(n_batches - 1) * 200 + 6]
            last_y = y_all[(n_batches - 1) * 200:(n_batches - 1) * 200 + 6]
            for i in range(6):
                img_cols[i].image(last_x[i], use_container_width=True)
                img_cols[i].caption(
                    f"True: **{CLASSES[last_y[i]]}**\n"
                    f"Src: {CLASSES[sample_preds['Source'][i]]}\n"
                    f"StaBLE: **{CLASSES[sample_preds['StaBLE-TTA (Ours)'][i]]}**"
                )

with tab2:
    st.subheader("Linear-Softmax Bias-Flow Simulator (K=5 Gaussian Mixture)")
    s1, s2, s3, s4 = st.columns(4)
    sep = s1.slider("Class Separation (sep)", 1.0, 5.0, 3.0, 0.5)
    delta = s2.slider("Initial Class-0 Bias (delta)", 0.0, 30.0, 9.0, 0.5)
    lam = s3.slider("Diversity Weight (lambda)", 0.0, 2.0, 0.0, 0.1)
    eta = s4.slider("GD Step Size (eta)", 0.2, 10.0, 2.0, 0.2)

    mix = make_mixture(MixtureSpec(K=5, d=10, n_per_class=100, sep=sep, sigma=1.0), np.random.default_rng(0))
    W, b = bayes_init(mix.means, 1.0)
    b = b.copy()
    b[0] += delta
    z0 = mix.X @ W.T
    traj = []
    for step in range(401):
        logp = log_softmax(z0 + b, axis=1)
        if step % 10 == 0:
            stats = entropy_stats(logp, mix.y)
            traj.append({"step": step, **stats})
        b = b + eta * bias_flow_from_logp(logp, lam)
    tdf = pd.DataFrame(traj)
    col_l, col_r = st.columns(2)
    col_l.line_chart(tdf.set_index("step")[["H_bar"]])
    col_l.caption(f"Marginal Entropy H(p_bar) [log 5 = {math.log(5):.2f}; collapse < {0.1*math.log(5):.2f}]")
    col_r.line_chart(tdf.set_index("step")[["top_frac", "acc"]])
    col_r.caption("Top-Class Share (top_frac) & Accuracy")

with tab3:
    st.subheader("Full Benchmark Results & Paper Figures (F1–F6)")
    agg_path = REPO / "results" / "stream_tent" / "aggregate.csv"
    if agg_path.exists():
        st.markdown("**CIFAR-10-C (10 cycles, severity 5) Summary Table:**")
        agg = pd.read_csv(agg_path)[["method", "n_runs", "overall_err_mean", "err_last_cycle_mean", "n_collapsed"]]
        agg["overall_acc_%"] = ((1.0 - agg["overall_err_mean"]) * 100).round(2)
        st.dataframe(agg.sort_values("overall_err_mean"), use_container_width=True, hide_index=True)

    bdir = REPO / "results" / "baselines_cifar10c"
    if bdir.exists():
        brows = []
        for sf in sorted(bdir.glob("*/*_seed*/summary.json")):
            j = json.loads(sf.read_text())
            brows.append({
                "method": j["method"],
                "overall_err": round(j["overall_err"], 4),
                "overall_acc_%": round((1.0 - j["overall_err"]) * 100, 2),
                "last_cycle_err": round(j["err_last_cycle"], 4),
                "collapsed": j["collapsed"],
            })
        if brows:
            st.markdown("**New Baselines + StaBLE-TTA (Ours) on CIFAR-10-C:**")
            st.dataframe(pd.DataFrame(brows).sort_values("overall_err"), use_container_width=True, hide_index=True)

    arch_p = REPO / "paper" / "figures" / "architecture_stable_tta.png"
    if arch_p.exists():
        st.image(str(arch_p), caption="StaBLE-TTA v2 System Architecture", use_container_width=True)
    fdir = REPO / "results" / "stream_tent" / "paper_figures"
    for fname in ["F1_error_per_cycle.png", "F2_failure_modes.png", "F3_dose_response.png", "F4_reset_sweep.png", "F5_factorial.png"]:
        p = fdir / fname
        if p.exists():
            st.image(str(p), caption=fname, use_container_width=True)
    f6 = REPO / "results" / "stream_tent" / "toy_vs_real" / "toy_vs_real.png"
    if f6.exists():
        st.image(str(f6), caption="F6: Toy-vs-Real Comparison", use_container_width=True)
    if not agg_path.exists() and not bdir.exists():
        st.info("No local `results/` benchmark outputs found yet. Run `python scripts/run_stream.py` and `python scripts/make_paper_figures.py` to populate live tables and F1–F6 charts.")
