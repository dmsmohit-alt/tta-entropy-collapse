"""Build a clean, publication-style PowerPoint presentation (paper/presentation.pptx).

Reads live verified numbers from results/ and embeds F1-F6 + toy figures.
Usage:
    python paper/make_ppt.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
BLUE = RGBColor(0x00, 0x72, 0xB2)
GREEN = RGBColor(0x00, 0x9E, 0x73)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x55, 0x55, 0x55)


def add_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "When Does Entropy Minimisation at Test Time Collapse?"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = DARK

    p2 = tf.add_paragraph()
    p2.text = "A Dynamical Analysis with Stable Updates (StaBLE-TTA) for Continual Shift"
    p2.font.size = Pt(20)
    p2.font.color.rgb = BLUE
    p2.space_before = Pt(14)

    tb2 = slide.shapes.add_textbox(Inches(0.8), Inches(4.5), Inches(11.7), Inches(1.5))
    tf2 = tb2.text_frame
    p3 = tf2.paragraphs[0]
    p3.text = "NIT Jamshedpur · CS1503 Project (Problem 11)"
    p3.font.size = Pt(16)
    p3.font.color.rgb = MUTED
    p4 = tf2.add_paragraph()
    p4.text = "Theory · Toy Verification · CIFAR-10-C / Imbalanced / CIFAR-100-C / CCC · StaBLE-TTA"
    p4.font.size = Pt(14)
    p4.font.color.rgb = MUTED
    p4.space_before = Pt(8)


def add_bullets_slide(prs: Presentation, title: str, bullets: list[str], highlight: str | None = None) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = BLUE

    body = slide.shapes.add_textbox(Inches(0.7), Inches(1.3), Inches(11.8), Inches(4.8))
    tf = body.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = f"• {b}"
        para.font.size = Pt(18)
        para.font.color.rgb = DARK
        para.space_after = Pt(12)

    if highlight:
        box = slide.shapes.add_textbox(Inches(0.7), Inches(6.0), Inches(11.8), Inches(0.9))
        htf = box.text_frame
        htf.word_wrap = True
        hp = htf.paragraphs[0]
        hp.text = highlight
        hp.font.size = Pt(16)
        hp.font.bold = True
        hp.font.color.rgb = GREEN


def add_figure_slide(prs: Presentation, title: str, img_path: Path, notes: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.65))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = BLUE

    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.6), Inches(1.1), width=Inches(12.1))

    nb = slide.shapes.add_textbox(Inches(0.7), Inches(6.35), Inches(11.9), Inches(0.9))
    ntf = nb.text_frame
    ntf.word_wrap = True
    for i, line in enumerate(notes):
        np_ = ntf.paragraphs[0] if i == 0 else ntf.add_paragraph()
        np_.text = f"• {line}"
        np_.font.size = Pt(13.5)
        np_.font.color.rgb = DARK


def add_table_slide(prs: Presentation, title: str, headers: list[str], rows: list[list[str]], subtitle: str = "") -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.7))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = BLUE

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.6), Inches(0.95), Inches(12.1), Inches(0.4))
        sp = sb.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(14)
        sp.font.color.rgb = MUTED

    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.6), Inches(1.45), Inches(12.1), Inches(0.42 * n_rows))
    table = table_shape.table
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        for para in cell.text_frame.paragraphs:
            para.font.size = Pt(13)
            para.font.bold = True
            para.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows, start=1):
        is_ours = any("StaBLE-TTA" in str(v) for v in row)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = str(val)
            if is_ours:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xE8, 0xF7, 0xF0)
            for para in cell.text_frame.paragraphs:
                para.font.size = Pt(12.5)
                para.font.bold = is_ours
                para.font.color.rgb = DARK


def load_main_table_rows() -> list[list[str]]:
    agg = pd.read_csv(REPO / "results" / "stream_tent" / "aggregate.csv")
    wanted = [
        ("source", "Source (No Adapt)"),
        ("tent", "TENT (lam=0)"),
        ("tent_im_lam1", "TENT + IM (lam=1)"),
        ("bn_adapt", "BN-adapt"),
        ("rdumb_T250", "RDumb-style (T=250)"),
        ("tent_im_lam1_T250", "TENT+IM + Reset (T=250)"),
    ]
    out = []
    for k, label in wanted:
        sub = agg[agg["method"] == k]
        if sub.empty:
            continue
        r = sub.iloc[0]
        acc = (1.0 - r["overall_err_mean"]) * 100.0
        lacc = (1.0 - r["err_last_cycle_mean"]) * 100.0
        out.append([label, f"{r['overall_err_mean']:.4f} ({acc:.2f}%)", f"{r['err_last_cycle_mean']:.4f} ({lacc:.2f}%)", f"{int(r['n_collapsed'])}/{int(r['n_runs'])}"])

    bdir = REPO / "results" / "baselines_cifar10c"
    for k, label in [("eata", "EATA"), ("sar", "SAR"), ("cotta", "CoTTA"), ("rotta", "RoTTA"), ("stable_tta", "StaBLE-TTA (Ours)")]:
        sfiles = sorted((bdir / k).glob("*_seed*/summary.json")) if bdir.exists() else []
        if not sfiles:
            continue
        j = json.loads(sfiles[0].read_text())
        acc = (1.0 - j["overall_err"]) * 100.0
        lacc = (1.0 - j["err_last_cycle"]) * 100.0
        out.append([label, f"{j['overall_err']:.4f} ({acc:.2f}%)", f"{j['err_last_cycle']:.4f} ({lacc:.2f}%)", "0/1" if not j["collapsed"] else "1/1"])
    return out


def load_extra_rows(exp_name: str) -> list[list[str]]:
    d = REPO / "results" / exp_name
    if not d.exists():
        return []
    rows = []
    for mdir in sorted(p for p in d.iterdir() if p.is_dir()):
        sfiles = sorted(mdir.glob("*_seed*/summary.json"))
        if not sfiles:
            continue
        j = json.loads(sfiles[0].read_text())
        acc = (1.0 - j["overall_err"]) * 100.0
        lacc = (1.0 - j["err_last_cycle"]) * 100.0
        rows.append([mdir.name, f"{j['overall_err']:.4f} ({acc:.2f}%)", f"{j['err_last_cycle']:.4f} ({lacc:.2f}%)", f"{j['final_H_bar_ema']:.3f}", "Yes" if j["collapsed"] else "No"])
    return rows


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title_slide(prs)

    add_bullets_slide(
        prs,
        "1. Motivation & Problem Statement",
        [
            "Test-Time Adaptation (TENT) adapts BatchNorm affine params (gamma, beta) on unlabelled streams by minimising prediction entropy E[H(p)].",
            "On long or continually changing streams, TENT suffers catastrophic collapse: H(p_bar) -> 0 and every image gets the same class.",
            "Goal 1 (Theory): Prove when collapse occurs in a linear-softmax model (bias flow, basin boundary g_c) and derive the stability condition for -lam H(p_bar).",
            "Goal 2 (Real Networks & Algorithm): Verify dynamics on ResNet-18 under continual shift, benchmark against EATA/SAR/CoTTA/RoTTA/RDumb, and design a stable algorithm.",
        ],
        highlight="Key Finding: -lam H(p_bar) prevents marginal collapse (0/3) but NOT accuracy drift — motivating StaBLE-TTA.",
    )

    add_bullets_slide(
        prs,
        "2. Mathematical Core: Collapse Dynamics & Stability Theorem",
        [
            "Information Decomposition: E[H(p)] = H(p_bar) - I(X; Y). Minimising E[H(p)] without controlling H(p_bar) can reduce H(p_bar) -> 0 (collapse).",
            "Bias Gradient Flow: b_dot_j = E[p_j (log p_j + H)] - lam E[p_j (log p_bar_j - <log p_bar>_p)]. At lam=0, every sample boosts its top-predicted class (rich-get-richer).",
            "Exact 1-D Population Reduction: On orthogonal K-class Gaussian mixtures, b=(g,0,...,0) reduces to g_dot = F_lam(g) with collapse basin boundary g_c.",
            "Stability Theorem: At b=0, Hess J(0) = alpha_J (I - 11^T/K) where alpha_J = alpha_L + lam K s^2. Locally stable iff lam > lam_c and eta < eta* = 2 / alpha_J.",
        ],
        highlight="Verified Numerically (K=5 & K=10): Hessian vs. autograd max err 8.5e-16; eta* vs. nonlinear GD bisection err <= 0.19%.",
    )

    add_figure_slide(
        prs,
        "3. Toy Linear-Softmax Verification (K=5, Bias-Only GD)",
        REPO / "results" / "toy_basin" / "489889f9" / "figures" / "fig1_trajectories.png",
        [
            "Below threshold (delta0 < delta*): H(p_bar) recovers to log K and bias gap shrinks back to balance.",
            "Above threshold (delta0 > delta*): rich-get-richer feedback loop drives H(p_bar) -> 0 and top_frac >= 0.999.",
            "Adding marginal entropy (lam >= 0.5) removes the collapse basin up to 2x margin (0/3 collapses vs. 3/3 at lam=0).",
        ],
    )

    add_bullets_slide(
        prs,
        "4. Proposed Algorithm: StaBLE-TTA v2",
        [
            "Loss: 0.5 L_rel(x_t) + 0.5 L_ent(x_mem) - lam H(p_bar(x_mem)) + gamma ||theta_BN - theta_0||_2^2  (lam=1, gamma=0.03).",
            "1. Reliability Gate + Info-Max: Down-weights uncertain samples (H_i < 0.4 log K) and enforces diversity on balanced replay x_mem.",
            "2. Fast Balanced Replay + Anchor Trust Region: Stores K x m low-entropy samples w/ aging; prevents class-imbalanced skew while bounding BN drift.",
            "3. EMA BN Teacher (alpha=0.75) + 2-View Batched Flip + Horizon Reset (T_max=150): Cuts step noise and clears accumulated drift.",
        ],
        highlight="Unified design defeats collapse, balanced drift, AND Dirichlet class-imbalance without offline source data.",
    )

    add_figure_slide(
        prs,
        "5. StaBLE-TTA v2 System Architecture (Two-Stage Pipeline)",
        REPO / "paper" / "figures" / "architecture_stable_tta.png",
        [
            "Stage 1 (Honest Pre-Update): EMA BN teacher evaluates [x_t, flip(x_t)] in a single batched GPU pass before any gradient update.",
            "Stage 2 (Stabilised Update): Balanced replay + reliability gate + source-anchor trust region adapt BN affine weights via 1-step Adam.",
        ],
    )

    add_table_slide(
        prs,
        "5. Main Benchmark: CIFAR-10-C (10 Cycles, Severity 5)",
        ["Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Collapsed"],
        load_main_table_rows(),
        subtitle="ResNet-18 (94.0% clean acc), 15 corruptions x 10 cycles = 7,500 batches (bs=200), honest pre-update eval.",
    )

    fdir = REPO / "results" / "stream_tent" / "paper_figures"
    add_figure_slide(
        prs,
        "6. Error Trajectory Across 10 Continual Cycles (F1)",
        fdir / "F1_error_per_cycle.png",
        [
            "Original TENT collapses to 14.08% accuracy (0.8592 error) by cycle 9; StaBLE-TTA v2 holds 83.06% accuracy (0.1694 error).",
            "StaBLE-TTA v2 achieves the #1 lowest error (0.1691 / 83.09% acc) across all 11 compared methods (+3.32% over RoTTA, +5.33% over SAR).",
        ],
    )

    add_figure_slide(
        prs,
        "7. Two Distinct Failure Modes: Collapse vs. Degradation (F2)",
        fdir / "F2_failure_modes.png",
        [
            "Marginal Collapse (TENT): H(p_bar) -> 0 and top_frac -> 0.94+.",
            "Balanced-Marginal Degradation (TENT+IM Adam & SGD): H(p_bar) stays ~log 10, yet error rises cycle after cycle (0.5654 for SGD, 0.9160 at c=1.1).",
            "Confusion analysis (c=1.1): Hungarian perm_acc = 0.179 (< 0.25) proves feature-cluster mixing, not clean label permutation.",
        ],
    )

    add_figure_slide(
        prs,
        "8. Factorial Interaction & Reset Horizon (F5)",
        fdir / "F5_factorial.png",
        [
            "2x2 Factorial (lam in {0,1} x T in {250,1000}): marginal term helps by +0.0156 at T=250 and +0.0884 at T=1000 (interaction +0.0727).",
            "Empirical lam_c threshold on CIFAR-10-C: lam=0.01 collapses (step 3885, err 0.7012) while lam=0.03 does not (err 0.3902).",
        ],
    )

    add_figure_slide(
        prs,
        "9. Toy-vs-Real Comparison & Curvature Scales (F6)",
        REPO / "results" / "stream_tent" / "toy_vs_real" / "toy_vs_real.png",
        [
            "Real TENT exhibits the same qualitative rich-get-richer takeoff in H(p_bar) and top_frac as the toy bias flow.",
            "Lanczos BN curvature gives eta*_GD in [0.29, 0.81], vs. toy bias-only eta* in [58, 9500]; segment excess tracks drift order (rho=0.97), not lam_max (rho=-0.13).",
        ],
    )

    imb_rows = load_extra_rows("stream_imbalanced")
    if imb_rows:
        add_table_slide(
            prs,
            "10. Ablation: Class-Imbalanced Stream (Dirichlet alpha=0.5)",
            ["Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p_bar)", "Collapsed"],
            imb_rows,
            subtitle="CIFAR-10-C severity 5, 3 cycles (2,250 batches), class-skewed batches per corruption segment.",
        )

    c100_rows = load_extra_rows("baselines_cifar100c")
    if c100_rows:
        add_table_slide(
            prs,
            "11. Multi-Class Generalisation: CIFAR-100-C (K=100)",
            ["Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p_bar)", "Collapsed"],
            c100_rows,
            subtitle="ResNet-18 CIFAR-100, severity 5, 2 cycles (1,500 batches).",
        )

    ccc_rows = load_extra_rows("stream_ccc")
    if ccc_rows:
        add_table_slide(
            prs,
            "12. Continually Changing Corruptions (CCC Schedule)",
            ["Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p_bar)", "Collapsed"],
            ccc_rows,
            subtitle="CIFAR-10-C under cycling severity schedule (1->2->3->4->5->4->3->2), 4 cycles (3,000 batches).",
        )

    add_bullets_slide(
        prs,
        "Summary & Live Demo Instructions",
        [
            "1. Proved linear-softmax bias-flow collapse threshold (g_c) and IM local stability condition (lam > lam_c, eta < 2/alpha_J).",
            "2. Uncovered two distinct real-network failure modes: marginal collapse vs. balanced-marginal feature mixing.",
            "3. Proposed StaBLE-TTA v2, achieving #1 accuracy across ALL 4 benchmarks: 83.09% C10-C, 71.14% Imbalanced (beats RoTTA), 59.22% C100-C, 87.73% CCC.",
            "4. Live Demo Command: .\\.venv\\Scripts\\python.exe -m streamlit run app/app.py  (interactive real-time adaptation + simulator).",
        ],
        highlight="Thank you! Questions & Live Demonstration.",
    )

    out = REPO / "paper" / "presentation.pptx"
    prs.save(out)
    print("Saved PPT:", out)


if __name__ == "__main__":
    main()
