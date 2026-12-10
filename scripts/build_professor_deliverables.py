"""Build all professor-format CS1503 MVI Lab deliverables:
  1. paper/MVI_Lab_CS1503_Presentation.pptx (strictly from professor's uploaded 10-slide PPTX template)
     & synced paper/presentation.pptx
  2. paper/MVI_Lab_CS1503_Project_Report.docx (editable Word document strictly following the 10-section MVI Lab format)
  3. paper/MVI_Lab_CS1503_Project_Report.pdf  (submission-ready PDF matching the exact Word report content & styling)

Reads verified experimental results dynamically from results/ and checks formula/image paths.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor as DocxRGB
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.util import Inches as PptxIn, Pt as PptxPt

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_PPTX = REPO / "paper" / "MVI_Lab_Template.pptx"


def _find_browser() -> Path | None:
    """Locate a headless Chromium/Edge binary across Windows, macOS, and Linux."""
    for name in ("msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for p in (
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ):
        if p.exists():
            return p
    return None

PROJECT_TITLE = (
    "When Does Entropy Minimisation at Test Time Collapse? "
    "A Dynamical Analysis with StaBLE-TTA v2 for Continual Shift"
)
STUDENTS = [
    ("Mohit Anand", "2024UGCS072"),
    ("Dhirendra Pratap Dindoure", "2024UGCS084"),
    ("Angad Ram", "2024UGCS096"),
    ("Aashu Anand", "2024UGCS083"),
]
INSTRUCTOR = "[Instructor Name]"

# MVI Lab exact color palette (extracted from media_1796835277987_7938032d.pptx)
TEAL_HEX = "028090"
DARK_TEAL_HEX = "016070"
BLUE_HEX = "2471A3"
TINT_HEX = "E8F4F6"
INK_HEX = "1C2833"
MUTED_HEX = "636E72"
BORDER_HEX = "B2BEC3"

TEAL_DOCX = DocxRGB(0x02, 0x80, 0x90)
DARK_TEAL_DOCX = DocxRGB(0x01, 0x60, 0x70)
BLUE_DOCX = DocxRGB(0x24, 0x71, 0xA3)
INK_DOCX = DocxRGB(0x1C, 0x28, 0x33)
MUTED_DOCX = DocxRGB(0x63, 0x6E, 0x72)

TEAL_PPTX = PptxRGB(0x02, 0x80, 0x90)
DARK_TEAL_PPTX = PptxRGB(0x01, 0x60, 0x70)
BLUE_PPTX = PptxRGB(0x24, 0x71, 0xA3)
INK_PPTX = PptxRGB(0x1C, 0x28, 0x33)


# --------------------------------------------------------------------------- Live Results Loaders
def load_cifar10c_table() -> list[list[str]]:
    rows: list[list[str]] = []
    agg_path = REPO / "results" / "stream_tent" / "aggregate.csv"
    if agg_path.exists():
        agg = pd.read_csv(agg_path)
        wanted = [
            ("source", "Source (No Adapt)"),
            ("tent", "TENT (lam=0)"),
            ("tent_im_lam1", "TENT + IM (lam=1)"),
            ("bn_adapt", "BN-adapt"),
            ("rdumb_T1000", "RDumb-style (T=1000)"),
            ("rdumb_T250", "RDumb-style (T=250)"),
            ("tent_im_lam1_T1000", "TENT+IM + Reset (T=1000)"),
            ("tent_im_lam1_T250", "TENT+IM + Reset (T=250)"),
            ("tent_im_lam0p01", "TENT+IM (lam=0.01, seed 0)"),
            ("tent_im_lam0p03", "TENT+IM (lam=0.03, seed 0)"),
        ]
        for key, label in wanted:
            sub = agg[agg["method"] == key]
            if sub.empty:
                continue
            r = sub.iloc[0]
            o_acc = (1.0 - r["overall_err_mean"]) * 100.0
            l_acc = (1.0 - r["err_last_cycle_mean"]) * 100.0
            rows.append([
                label,
                str(int(r["n_runs"])),
                f"{r['overall_err_mean']:.4f} ({o_acc:.2f}%)",
                f"{r['err_last_cycle_mean']:.4f} ({l_acc:.2f}%)",
                f"{int(r['n_collapsed'])}/{int(r['n_runs'])}",
            ])

    bdir = REPO / "results" / "baselines_cifar10c"
    if bdir.exists():
        for key, label in [("eata", "EATA"), ("sar", "SAR"), ("cotta", "CoTTA"), ("rotta", "RoTTA"), ("stable_tta", "StaBLE-TTA v2 (Ours)")]:
            sfiles = sorted((bdir / key).glob("*_seed*/summary.json"))
            if not sfiles:
                continue
            j = json.loads(sfiles[0].read_text())
            o_acc = (1.0 - j["overall_err"]) * 100.0
            l_acc = (1.0 - j["err_last_cycle"]) * 100.0
            rows.append([
                f"{label} (seed 0)",
                str(len(sfiles)),
                f"{j['overall_err']:.4f} ({o_acc:.2f}%)",
                f"{j['err_last_cycle']:.4f} ({l_acc:.2f}%)",
                "1/1" if j["collapsed"] else "0/1",
            ])
    return rows


def load_extra_benchmark_rows(exp_name: str) -> list[list[str]]:
    d = REPO / "results" / exp_name
    rows: list[list[str]] = []
    if not d.exists():
        return rows
    for mdir in sorted(p for p in d.iterdir() if p.is_dir()):
        sfiles = sorted(mdir.glob("*_seed*/summary.json"))
        if not sfiles:
            continue
        j = json.loads(sfiles[0].read_text())
        o_acc = (1.0 - j["overall_err"]) * 100.0
        l_acc = (1.0 - j["err_last_cycle"]) * 100.0
        label = "StaBLE-TTA v2 (Ours)" if mdir.name == "stable_tta" else mdir.name
        rows.append([
            label,
            f"{j['overall_err']:.4f} ({o_acc:.2f}%)",
            f"{j['err_last_cycle']:.4f} ({l_acc:.2f}%)",
            f"{j['final_H_bar_ema']:.3f}",
            "1/1" if j["collapsed"] else "0/1",
        ])
    return rows


# --------------------------------------------------------------------------- 1. Professor-Template PPTX Builder
def _set_slide_text(shape, lines: list[tuple[str, float, bool, PptxRGB]], space_after: float = 4.0) -> None:
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, (text, sz, bold, col) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = PptxPt(space_after)
        run = p.add_run()
        run.text = text
        run.font.name = "Calibri"
        run.font.size = PptxPt(sz)
        run.font.bold = bold
        run.font.color.rgb = col


def _replace_box_with_image(slide, box_shape, txt_shapes: list, img_path: Path) -> None:
    l, t, w, h = box_shape.left, box_shape.top, box_shape.width, box_shape.height
    for sh in [box_shape, *txt_shapes]:
        sp = sh._element
        sp.getparent().remove(sp)
    if img_path.exists():
        # Preserve aspect ratio neatly centered inside the template placeholder box
        from PIL import Image
        with Image.open(img_path) as im:
            iw, ih = im.size
        box_aspect = w / h
        img_aspect = iw / ih
        if img_aspect > box_aspect:
            new_w = w
            new_h = int(w / img_aspect)
            left = l
            top = t + (h - new_h) // 2
        else:
            new_h = h
            new_w = int(h * img_aspect)
            left = l + (w - new_w) // 2
            top = t
        slide.shapes.add_picture(str(img_path), left, top, width=new_w, height=new_h)


def build_professor_pptx() -> Path:
    prs = Presentation(str(TEMPLATE_PPTX))
    fig_dir = REPO / "paper" / "figures"
    pfig_dir = REPO / "results" / "stream_tent" / "paper_figures"

    # Slide 1: Cover (preserve shapes, logos, academic year, guide placeholder; fill title + all 4 students)
    s1 = prs.slides[0]
    _set_slide_text(s1.shapes[8], [(PROJECT_TITLE, 20.5, True, DARK_TEAL_PPTX)], space_after=2)
    # Shapes 10, 11, 12 hold Student 1, 2, 3 — add all 4 students cleanly without overflowing into guide banner
    _set_slide_text(s1.shapes[10], [(f"1. {STUDENTS[0][0]}  |  Roll No: {STUDENTS[0][1]}", 12.0, False, INK_PPTX)], space_after=0)
    _set_slide_text(s1.shapes[11], [(f"2. {STUDENTS[1][0]}  |  Roll No: {STUDENTS[1][1]}", 12.0, False, INK_PPTX)], space_after=0)
    # Put Students 3 & 4 cleanly in shape 12 + new aligned textbox right below it
    s1.shapes[10].top = PptxIn(3.32)
    s1.shapes[11].top = PptxIn(3.64)
    s1.shapes[12].top = PptxIn(3.96)
    _set_slide_text(s1.shapes[12], [
        (f"3. {STUDENTS[2][0]}  |  Roll No: {STUDENTS[2][1]}", 12.0, False, INK_PPTX),
        (f"4. {STUDENTS[3][0]}  |  Roll No: {STUDENTS[3][1]}", 12.0, False, INK_PPTX),
    ], space_after=4)

    # Slide 2: 02 Problem Statement
    s2 = prs.slides[1]
    _set_slide_text(s2.shapes[8], [
        ("• Core Problem: Test-time adaptation (TENT) updates BatchNorm (BN) affine parameters (gamma, beta) by minimising batch entropy E[H(p)] on unlabelled target streams.", 12.5, False, INK_PPTX),
        ("• Catastrophic Domain Challenge: Over long or continually shifting streams (10 cycles / 7,500 batches), entropy minimisation enters a rich-get-richer feedback loop, collapsing H(p_bar) -> 0 (every image mapped to one arbitrary class).", 12.5, False, INK_PPTX),
        ("• Real-World Relevance & Scale: Affects autonomous driving in changing weather, clinical scanners across hospitals, and edge cameras deployed on 100k+ streaming frames.", 12.5, False, INK_PPTX),
        ("• Limitations of Current Systems: Plain TENT collapses (3/3 seeds, 14.08% final CIFAR-10-C acc); adding -lam H(p_bar) stops collapse (0/3) yet still drifts via feature mixing (67.26% final acc) and breaks under Dirichlet class imbalance (39.51%).", 12.5, False, INK_PPTX),
    ], space_after=7)

    # Slide 3: 03 Objectives
    s3 = prs.slides[2]
    _set_slide_text(s3.shapes[8], [
        ("• Primary Goal: Derive the exact dynamical conditions governing TENT entropy collapse and design a provably stabilised continual TTA algorithm (StaBLE-TTA v2).", 12.5, False, INK_PPTX),
        ("• Secondary Goal 1 (Theory): Prove the per-sample bias flow b_dot, 1-D collapse basin boundary g_c, critical IM weight lam_c, and discrete GD limit eta* = 2 / (alpha_L + lam K s^2).", 12.5, False, INK_PPTX),
        ("• Secondary Goal 2 (Empirical Diagnostics): Separate marginal collapse from balanced-marginal drift on ResNet-18 and benchmark against Source, BN-adapt, EATA, SAR, CoTTA, RoTTA, and RDumb.", 12.5, False, INK_PPTX),
        ("• Scope & Deliverables: In-scope — K=5/K=10 theory, CIFAR-10-C (10 cycles), Imbalanced (alpha=0.5), CIFAR-100-C, CCC. Out-of-scope — Multi-GPU ImageNet-C/R/Sketch (configs ready; exceeds 4 GB RTX 2050 VRAM). Deliverables: StaBLE-TTA v2, Streamlit Live Demo, PPT, and Word/PDF Report.", 12.0, False, INK_PPTX),
    ], space_after=7)

    # Slide 4: 04 Background / Literature Review
    s4 = prs.slides[3]
    _set_slide_text(s4.shapes[9], [
        ("• TENT [Wang et al., ICLR 2021]: BN affine entropy minimisation on target batches.", 11.5, False, INK_PPTX),
        ("• SHOT / RIM [Liang et al., ICML 2020; Krause 2010]: Adds -lam H(p_bar) diversity.", 11.5, False, INK_PPTX),
        ("• CoTTA [Wang et al., CVPR 2022]: Multi-aug EMA teacher + stochastic weight restore.", 11.5, False, INK_PPTX),
        ("• EATA / SAR [Niu et al., ICML 2022; ICLR 2023]: Entropy filtering, Fisher EWC, SAM + EMA reset.", 11.5, False, INK_PPTX),
        ("• RoTTA / RDumb [Yuan 2023; Press 2023]: RobustBN + CSTU replay; periodic resets. Metrics: Online Err, Time-to-Collapse, H(p_bar).", 11.5, False, INK_PPTX),
    ], space_after=5)
    _set_slide_text(s4.shapes[12], [
        ("• Missing Dynamical Proof: Prior works lack exact bias-flow basin thresholds g_c and Hessian stability limits eta* = 2/alpha_J.", 11.5, False, INK_PPTX),
        ("• Hidden Second Failure Mode: Even when -lam H(p_bar) stops collapse (0/3), BN drift still mixes features while keeping H(p_bar) balanced.", 11.5, False, INK_PPTX),
        ("• Skew Breakdown: Naive batch IM hurts on class-imbalanced batches (Dirichlet alpha=0.5).", 11.5, False, INK_PPTX),
        ("• Opportunity: StaBLE-TTA v2 unifies reliability gating, balanced replay IM, BN-EMA 2-view inference, and anchor resets.", 11.5, False, INK_PPTX),
    ], space_after=5)

    # Slide 5: 05 Proposed Solution / Idea
    s5 = prs.slides[4]
    _set_slide_text(s5.shapes[8], [
        ("• Dynamical Insight (Prop. 1 & Thm. 1): Using E[H(p)] = H(p_bar) - I(X; Y), bias flow b_dot pushes up top classes unless lam > lam_c = max(0, -alpha_L/(K s^2)) and eta < 2/alpha_J.", 12.0, False, INK_PPTX),
        ("• StaBLE-TTA v2 Objective: L = 0.5 L_rel(x_t) + 0.5 E[H(p(x_mem))] - lam H(p_bar(x_mem)) + gamma ||theta_BN - theta_0||^2 (lam=1, gamma=0.03).", 12.0, True, DARK_TEAL_PPTX),
        ("• Key Innovations: (1) Category-balanced low-entropy replay evaluates -lam H(p_bar) cleanly even on skewed streams; (2) Reliability gating filters uncertain gradients (H < 0.4 log K).", 12.0, False, INK_PPTX),
        ("• (3) Honest pre-update Stage 1 uses a BN-EMA teacher (alpha=0.75) over batched 2-view flips [x_t, flip(x_t)] + horizon resets (T_max=150) — outperforming all baselines on all 4 benchmarks.", 12.0, False, INK_PPTX),
    ], space_after=6)

    # Slide 6: 06 Methodology + Flowchart
    s6 = prs.slides[5]
    _set_slide_text(s6.shapes[9], [
        ("Step 1 (Data & Streams): Preload CIFAR-10-C, CIFAR-100-C, CCC (sev 1..5..2), & Dirichlet alpha=0.5 skewed streams (bs=200).", 11.5, False, INK_PPTX),
        ("Step 2 (Preprocessing & Replay): Convert uint8 NHWC -> NCHW, normalise per dataset, maintain K x m lowest-entropy replay slots w/ aging.", 11.5, False, INK_PPTX),
        ("Step 3 (Models & Theory): ResNet-18 (frozen convs, trainable BN gamma/beta) + K=5/K=10 exact Gaussian mixture verification.", 11.5, False, INK_PPTX),
        ("Step 4 (Adaptation): Stage-1 EMA 2-view flip inference -> Stage-2 1-step Adam (lr=3e-3, gamma=0.03, T_max=150).", 11.5, False, INK_PPTX),
        ("Step 5 (Evaluation): Honest pre-update error, collapse detector, Lanczos curvature, & 124 pytest checks.", 11.5, False, INK_PPTX),
    ], space_after=5)
    _replace_box_with_image(s6, s6.shapes[10], [s6.shapes[11], s6.shapes[12]], fig_dir / "methodology_flowchart.png")

    # Slide 7: 07 Implementation + System Architecture Diagram
    s7 = prs.slides[6]
    _set_slide_text(s7.shapes[9], [
        ("• Language & Runtime: Python 3.12.16 (.venv via uv) on Windows.", 11.5, False, INK_PPTX),
        ("• ML & Compute: PyTorch 2.14.1+cu126, Torchvision 0.29.1+cu126 on NVIDIA RTX 2050 (4 GB GPU).", 11.5, False, INK_PPTX),
        ("• Scientific Stack: NumPy, SciPy (Lanczos / Hungarian), Pandas, Matplotlib, Streamlit 1.68.0 live app.", 11.5, False, INK_PPTX),
        ("• Datasets: CIFAR-10-C (15x10 cycles), CIFAR-100-C (K=100), CCC, Dirichlet Skew, ImageNet-C/R/Sketch configs.", 11.5, False, INK_PPTX),
        ("• Modules: src/tta/stable_tta.py, eata/sar/cotta/rotta, src/theory/dynamics.py, app/app.py (124/124 tests pass).", 11.5, False, INK_PPTX),
    ], space_after=5)
    _replace_box_with_image(s7, s7.shapes[10], [s7.shapes[11], s7.shapes[12]], fig_dir / "architecture_stable_tta.png")

    # Slide 8: 08 Results / Output + F1 & F2 Graphs (set text BEFORE removing placeholder shapes!)
    s8 = prs.slides[7]
    _set_slide_text(s8.shapes[13], [
        ("• #1 on All 4 Continual Benchmarks: CIFAR-10-C (10 cycles): 83.09% acc (0.1691 err vs. RoTTA 79.77%, SAR 77.76%, EATA 77.45%, TENT 31.05%).", 10.8, True, DARK_TEAL_PPTX),
        ("• Class-Imbalanced (alpha=0.5): 71.14% acc (beats RoTTA 68.75% & v1 58.07%) | CIFAR-100-C: 59.22% acc (+29.47% vs TENT) | CCC: 87.73% acc | 124/124 tests pass.", 10.5, False, INK_PPTX),
    ], space_after=3)
    s8_b1, s8_t1, s8_b2, s8_t2 = s8.shapes[8], s8.shapes[9], s8.shapes[10], s8.shapes[11]
    _replace_box_with_image(s8, s8_b1, [s8_t1], pfig_dir / "F1_error_per_cycle.png")
    _replace_box_with_image(s8, s8_b2, [s8_t2], pfig_dir / "F2_failure_modes.png")

    # Slide 9: 09 Applications & Future Work
    s9 = prs.slides[8]
    _set_slide_text(s9.shapes[9], [
        ("• Domain 1 — Autonomous Perception: Continual adaptation under rain, fog, night glare, & sensor noise without halting vehicles.", 11.5, False, INK_PPTX),
        ("• Domain 2 — Medical Diagnostic Imaging: Robust inference across CT/MRI/X-ray scanners and hospital staining shifts.", 11.5, False, INK_PPTX),
        ("• Domain 3 — Industrial Vision Inspection: Defect detection under changing factory lighting, motion blur, & camera wear.", 11.5, False, INK_PPTX),
        ("• Domain 4 — Edge / UAV Vision: Lightweight BN-only updates fit directly inside embedded 4 GB GPU budgets.", 11.5, False, INK_PPTX),
    ], space_after=6)
    _set_slide_text(s9.shapes[12], [
        ("• Multi-GPU ImageNet Suite: Run prepared configs/baselines_imagenetc.yaml on ImageNet-C, ImageNet-R, and ImageNet-Sketch.", 11.5, False, INK_PPTX),
        ("• Transformer & LayerNorm Backbones: Extend Hessian stability bounds and StaBLE-TTA v2 to ViT / ConvNeXt models.", 11.5, False, INK_PPTX),
        ("• Adaptive Meta-Scheduling: Tune trust-region weight gamma and horizon T_max dynamically from online entropy velocity.", 11.5, False, INK_PPTX),
        ("• Live Deployment: Currently deployed interactively via Streamlit (app/app.py); packageable as FastAPI/edge container.", 11.5, False, INK_PPTX),
    ], space_after=6)

    # Slide 10: 10 Conclusion
    s10 = prs.slides[9]
    _set_slide_text(s10.shapes[9], [
        ("• Problem & Theory: Proved how TENT bias flow collapses above basin g_c and why IM stabilises uniform marginals for lam > lam_c & eta < 2/alpha_J.", 11.5, False, INK_PPTX),
        ("• Diagnosis & Algorithm: Separated marginal collapse from balanced-marginal drift, motivating StaBLE-TTA v2 (reliability gating, balanced replay, EMA 2-view flip, trust region, T=150 reset).", 11.5, False, INK_PPTX),
        ("• Quantitative Proof: Ranked #1 across CIFAR-10-C (83.09%), Dirichlet Imbalanced (71.14%), CIFAR-100-C (59.22%), and CCC (87.73%) with 0/4 collapses.", 11.5, False, INK_PPTX),
    ], space_after=6)
    _set_slide_text(s10.shapes[11], [(
        "Key Takeaway: Stopping TENT collapse requires controlling marginal entropy above lam_c; stopping long-horizon drift requires anchor trust regions, balanced replay & EMA resets.",
        11.0, True, PptxRGB(0xFF, 0xFF, 0xFF),
    )], space_after=0)

    out_mvi = REPO / "paper" / "MVI_Lab_CS1503_Presentation.pptx"
    out_main = REPO / "paper" / "presentation.pptx"
    prs.save(out_mvi)
    shutil.copyfile(out_mvi, out_main)
    print("Saved professor-format PPTX:", out_mvi, "and", out_main)
    return out_mvi


# --------------------------------------------------------------------------- 2. Word (.docx) Report Builder
def _shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="DCE4E7"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _docx_heading(doc: Document, num_str: str, title: str) -> None:
    # MVI Lab Teal Bar Heading with bottom teal accent rule
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.9)
    _shade_cell(cell, TEAL_HEX)
    _set_cell_margins(cell, top=90, bottom=90, left=140, right=140)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{num_str}   {title}")
    r.font.name = "Calibri"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = DocxRGB(0xFF, 0xFF, 0xFF)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(2)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.keep_with_next = True


def _docx_subhead(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Calibri"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = BLUE_DOCX


def _docx_para(doc: Document, text: str, bold_prefix: str = "", space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.bold = True
        rb.font.color.rgb = DARK_TEAL_DOCX
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = INK_DOCX


def _docx_box(doc: Document, title: str, body_lines: list[str], fill_hex: str = TINT_HEX, border_hex: str = TEAL_HEX) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = tbl.cell(0, 0)
    c.width = Inches(6.9)
    _shade_cell(c, fill_hex)
    _set_cell_margins(c, top=90, bottom=90, left=140, right=140)
    tcPr = c._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'</w:tcBorders>'
    ))
    p0 = c.paragraphs[0]
    p0.paragraph_format.space_after = Pt(3)
    rt = p0.add_run(title)
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.5)
    rt.font.bold = True
    rt.font.color.rgb = DARK_TEAL_DOCX
    for line in body_lines:
        p = c.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.12
        r = p.add_run(line)
        r.font.name = "Calibri"
        r.font.size = Pt(9.8)
        r.font.color.rgb = INK_DOCX
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _docx_code(doc: Document, title: str, code: str) -> None:
    _docx_subhead(doc, title)
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = tbl.cell(0, 0)
    c.width = Inches(6.9)
    _shade_cell(c, "F4F6F8")
    _set_cell_margins(c, top=80, bottom=80, left=120, right=120)
    tcPr = c._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="12" w:space="0" w:color="{BLUE_HEX}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'</w:tcBorders>'
    ))
    p = c.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    r = p.add_run(code.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(8.3)
    r.font.color.rgb = INK_DOCX
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _docx_equation(doc: Document, eq_img: Path, eq_num: str, width_in: float = 6.2) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(eq_img), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    cap.paragraph_format.space_after = Pt(4)
    rc = cap.add_run(f"({eq_num})")
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = MUTED_DOCX


def _docx_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.4) -> None:
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(6)
    rc = cap.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.0)
    rc.font.italic = True
    rc.font.color.rgb = MUTED_DOCX


def _docx_table(doc: Document, headers: list[str], rows: list[list[str]], highlight_kw: str = "StaBLE-TTA") -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        _shade_cell(cell, TEAL_HEX)
        _set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(9.2)
        r.font.bold = True
        r.font.color.rgb = DocxRGB(0xFF, 0xFF, 0xFF)
    for r_idx, row in enumerate(rows, start=1):
        is_hl = any(highlight_kw in str(v) for v in row) if highlight_kw else False
        bg = TINT_HEX if is_hl else ("F9FBFC" if r_idx % 2 == 0 else "FFFFFF")
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            _shade_cell(cell, bg)
            _set_cell_margins(cell, top=55, bottom=55, left=80, right=80)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.0)
            r.font.bold = is_hl
            r.font.color.rgb = DARK_TEAL_DOCX if is_hl else INK_DOCX
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def build_report_docx_and_pdf(compile_pdf: bool = True) -> tuple[Path, Path]:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
        sec.different_first_page_header_footer = True
        # Running header & footer matching MVI Lab | NIT Jamshedpur | ML - CS1503
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("MVI Lab  |  NIT Jamshedpur  |  Machine Learning (CS1503) — Problem 11 Project Report")
        rh.font.name = "Calibri"
        rh.font.size = Pt(8.5)
        rh.font.color.rgb = MUTED_DOCX

        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.LEFT
        rf = ftr.add_run("MVI Lab | NIT Jamshedpur | ML - CS1503\t\tAcademic Year 2026–27")
        rf.font.name = "Calibri"
        rf.font.size = Pt(8.5)
        rf.font.color.rgb = MUTED_DOCX

    fig_dir = REPO / "paper" / "figures"
    eq_dir = fig_dir / "equations"
    pfig_dir = REPO / "results" / "stream_tent" / "paper_figures"

    # ---------------- 01 Cover Page ----------------
    banner = doc.add_table(rows=1, cols=3)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Inches(1.3), Inches(4.3), Inches(1.3)]
    for i, w in enumerate(widths):
        c = banner.cell(0, i)
        c.width = w
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _shade_cell(c, TEAL_HEX)
        _set_cell_margins(c, top=110, bottom=110, left=80, right=80)
    p_l = banner.cell(0, 0).paragraphs[0]
    p_l.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_l.add_run().add_picture(str(fig_dir / "logo_0.jpg"), width=Inches(1.0))

    p_c = banner.cell(0, 1).paragraphs[0]
    p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for text, sz, bld, col in [
        ("Machine Vision & Intelligence Lab  |  NIT Jamshedpur\n", 12, True, DocxRGB(0xFF, 0xFF, 0xFF)),
        ("Machine Learning  —  CS1503\n", 13.5, True, DocxRGB(0xA8, 0xD8, 0xEA)),
        ("Academic Year 2026–27", 10.5, False, DocxRGB(0xC8, 0xE6, 0xEA)),
    ]:
        rc = p_c.add_run(text)
        rc.font.name = "Calibri"
        rc.font.size = Pt(sz)
        rc.font.bold = bld
        rc.font.color.rgb = col

    p_r = banner.cell(0, 2).paragraphs[0]
    p_r.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_r.add_run().add_picture(str(fig_dir / "logo_1.jpg"), width=Inches(1.0))

    sp_cov = doc.add_paragraph()
    sp_cov.paragraph_format.space_before = Pt(28)
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(10)
    rt = tp.add_run(PROJECT_TITLE)
    rt.font.name = "Calibri"
    rt.font.size = Pt(22)
    rt.font.bold = True
    rt.font.color.rgb = DARK_TEAL_DOCX

    subp = doc.add_paragraph()
    subp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subp.paragraph_format.space_after = Pt(22)
    rsub = subp.add_run("Complete Technical Project Report  ·  Problem Statement 11 (Computer Vision & Robustness)")
    rsub.font.name = "Calibri"
    rsub.font.size = Pt(11.5)
    rsub.font.italic = True
    rsub.font.color.rgb = BLUE_DOCX

    _docx_subhead(doc, "Submitted By (Student Team Details)")
    _docx_table(
        doc,
        ["S. No.", "Student Name", "Roll Number", "Department & Programme"],
        [[str(i + 1), name, roll, "B.Tech, Computer Science & Engineering"] for i, (name, roll) in enumerate(STUDENTS)],
        highlight_kw="__NONE__",
    )

    gp = doc.add_paragraph()
    gp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    gp.paragraph_format.space_before = Pt(28)
    gp.paragraph_format.space_after = Pt(8)
    rg = gp.add_run(f"Guided by: {INSTRUCTOR}  |  MVI Lab, Dept. of Computer Science & Engineering\nNational Institute of Technology Jamshedpur")
    rg.font.name = "Calibri"
    rg.font.size = Pt(11)
    rg.font.bold = True
    rg.font.color.rgb = MUTED_DOCX

    _docx_box(
        doc,
        "Executive Abstract",
        [
            "Test-time adaptation (TTA) methods such as TENT adapt a trained deep network on unlabelled target streams online by minimising prediction Shannon entropy E[H(p)]. Although helpful briefly, sustained or continually shifting streams cause unconstrained entropy minimisation to collapse: all incoming samples are mapped onto a single arbitrary label. In this report, we formulate the continuous-time bias gradient flow of a K-class linear-softmax Gaussian-mixture classifier, prove the 'rich-get-richer' instability (Proposition 1), reduce the symmetric population dynamics to an exact 1-D ODE yielding the basin boundary g_c, and linearise the information-maximisation (IM) objective J = E[H(p)] - lam H(p_bar) to obtain the critical diversity threshold lam_c and step-size bound eta < eta* = 2/(alpha_L + lam K s^2) (Theorem 1). Evaluating ResNet-18 over 7,500 continual CIFAR-10-C batches reveals a sharp empirical separation between marginal collapse and balanced-marginal feature-mixing drift. Integrating these findings into StaBLE-TTA v2—combining reliability gating, fast category-balanced replay IM, BN-EMA two-view flip inference, source-anchor trust-region regularisation, and horizon resets—yields #1 accuracy across CIFAR-10-C (83.09%), Dirichlet class-imbalanced shift (71.14%), CIFAR-100-C (59.22%), and CCC (87.73%)."
        ],
    )
    doc.add_page_break()

    # ---------------- 02 Problem Statement ----------------
    _docx_heading(doc, "02", "Problem Statement")
    _docx_subhead(doc, "2.1 Core Problem & Challenge in the Domain")
    _docx_para(doc, "Deep neural networks deployed in the wild routinely encounter continuous distribution shifts—such as Gaussian noise, motion blur, fog, contrast distortions, or sensor degradation—that were unseen during supervised source training. Fully Test-Time Adaptation (TTA) updates only the BatchNorm (BN) affine scale and shift parameters (gamma, beta) online from unlabelled incoming test batches, avoiding any access to source training samples. TENT (Wang et al., ICLR 2021) achieves this by minimising conditional prediction entropy E_x[H(p_theta(.|x))].")
    _docx_para(doc, "On stationary short streams, entropy minimisation increases confidence and improves accuracy. However, over long or continually shifting streams (for example, cycling through 15 corruptions across 10 cycles = 7,500 batches), entropy minimisation undergoes catastrophic marginal collapse: the classifier predicts the same single majority label for nearly every image regardless of true content, driving marginal prediction entropy H(p_bar) toward zero and collapsing accuracy to ~14% (nearly random on 10 classes).")
    _docx_subhead(doc, "2.2 Real-World Relevance, Scale & Failure of Existing Systems")
    _docx_para(doc, "This failure affects real-world continuous-perception deployments wherever re-annotation is impossible: autonomous driving stacks experiencing evolving weather transitions, clinical radiology models running across shifting CT/MRI acquisition hardware, and industrial/edge cameras processing hundreds of thousands of frames. Existing heuristics fail to give a unified dynamical solution:")
    _docx_table(
        doc,
        ["Existing Method / System", "Primary Adaptation Mechanism", "Observed Limitation / Failure Mode"],
        [
            ["TENT [1]", "Min E[H(p)] over BN affine (gamma, beta)", "Severe marginal collapse on CIFAR-10-C (3/3 seeds, 14.08% cycle-9 acc) & CIFAR-100-C (10.14%)."],
            ["TENT + IM (SHOT/RIM) [2, 10]", "Min E[H(p)] - lam H(p_bar)", "Stops single-class collapse (0/3) yet still drifts via feature mixing (67.26% cycle-9) and fails on class skew (39.51%)."],
            ["EATA [3]", "Entropy & cosine redundancy filter + Fisher EWC", "Requires 2,000 clean source images for Fisher computation; conservative SGD plateaus near BN-adapt (77.45%)."],
            ["CoTTA [5]", "Weighted EMA teacher + multi-aug + stochastic restore", "Requires 4–32x forward augmentations (high compute latency); drifts to 70.81% cycle-9 accuracy (n_aug=2)."],
            ["RDumb [7]", "Periodic blind parameter resets (T batches)", "No intrinsic anti-collapse pressure inside a long window (err 0.2862 at T=1000) and discards adaptation at boundaries."],
        ],
        highlight_kw="__NONE__",
    )

    # ---------------- 03 Objectives ----------------
    _docx_heading(doc, "03", "Objectives")
    _docx_para(doc, "Primary Goal: Formulate a rigorous dynamical-systems proof explaining precisely when online entropy minimisation collapses and when marginal-entropy regularisation stabilises continual adaptation, and deliver a practical, high-accuracy TTA algorithm (StaBLE-TTA v2) validated on real deep networks.", bold_prefix="1. ")
    _docx_para(doc, "Secondary Goals: (a) Prove Proposition 1 (rich-get-richer bias flow and 1-D collapse basin boundary g_c) and verify it in K=5 and K=10 Gaussian-mixture testbeds; (b) Prove Theorem 1 (isotropic Hessian at the balanced fixed point and step-size bound eta* = 2/alpha_J) and validate against PyTorch autograd and nonlinear GD bisection; (c) Empirically separate marginal collapse from balanced-marginal feature mixing on ResNet-18; (d) Benchmark EATA, SAR, CoTTA, RoTTA, RDumb, and StaBLE-TTA v2 under balanced, 100-class, severity-cycling (CCC), and Dirichlet imbalanced streams.", bold_prefix="2. ")
    _docx_box(
        doc,
        "Project Scope & Deliverables",
        [
            "In Scope: Linear-softmax dynamical analysis (K=5, K=10), 10-cycle CIFAR-10-C continual shift, CIFAR-100-C (K=100), CCC cycling severity schedule, Dirichlet alpha=0.5 class-imbalanced stream, Lanczos BN Hessian analysis, Hungarian confusion analysis, and full pytest verification.",
            "Out of Scope (Hardware Limit): Multi-GPU ImageNet-C / ImageNet-R / ImageNet-Sketch runs exceed the 4 GB VRAM budget of the laptop NVIDIA RTX 2050 GPU; dataset loaders and YAML configs (configs/baselines_imagenetc.yaml) are included ready for cluster execution.",
            "Final Deliverables: Verified StaBLE-TTA v2 implementation (src/tta/stable_tta.py), automated tests (124 passed), Streamlit Live Demo (app/app.py), Professor-Template PPTX, and Editable Word + PDF Project Report.",
        ],
    )

    # ---------------- 04 Background / Literature Review ----------------
    _docx_heading(doc, "04", "Background / Literature Review")
    _docx_subhead(doc, "4.1 Existing Work & Core Concepts")
    _docx_table(
        doc,
        ["Citation", "Core Algorithm / Technique", "Datasets & Metrics Used"],
        [
            ["Wang et al., ICLR 2021 (TENT) [1]", "Adapts BN (gamma, beta) using batch stats via entropy minimisation.", "CIFAR-10-C, CIFAR-100-C, ImageNet-C; Online Error."],
            ["Liang et al., ICML 2020 (SHOT) [2]; Krause 2010 [10]", "Information Maximisation: E[H(p)] - lam H(p_bar) to maximise I(X; Y).", "Domain adaptation benchmarks; Mean Acc, H(p_bar)."],
            ["Wang et al., CVPR 2022 (CoTTA) [5]", "Weight-averaged EMA teacher, augmentation averaging, stochastic restore.", "Continual CIFAR-10-C/100-C; Online Error over cycles."],
            ["Niu et al., ICML 2022 (EATA) [3]", "Low-entropy filtering + diversity deduplication + diagonal Fisher EWC.", "ImageNet-C (mild & continual); Acc, Wall-clock."],
            ["Niu et al., ICLR 2023 (SAR) [4]", "Sharpness-aware minimisation (SAM) over BN/GN + EMA recovery reset.", "Wild ImageNet-C shifts (small batch / imbalanced)."],
            ["Yuan et al., CVPR 2023 (RoTTA) [6]", "RobustBN EMA stats + CSTU category-balanced memory bank.", "Temporally correlated / class-imbalanced CIFAR-C."],
            ["Press et al., NeurIPS 2023 (RDumb) [7]", "Periodic hard reset to source parameters every T batches.", "CCC, CIFAR-10-C; Long-horizon Error vs BN-adapt."],
            ["Lim et al., ICLR 2026 [11]; Han et al., ICML 2025 [12]", "Selective collapse-triggered resets (ASR) & rank-ordered masking (REM).", "Long-horizon TTA streams; Time-to-collapse, Error."],
        ],
        highlight_kw="__NONE__",
    )
    _docx_subhead(doc, "4.2 Research Gaps Identified & Opportunities")
    _docx_para(doc, "1. Missing Quantitative Thresholds: Existing studies observe collapse empirically but do not specify the exact bias asymmetry g_c required for runaway single-class collapse or the minimum diversity coefficient lam_c needed to restore local fixed-point stability.", bold_prefix="Gap 1 — ")
    _docx_para(doc, "2. Conflation of Two Failure Modes: Preventing marginal collapse (keeping H(p_bar) near log K) is widely assumed sufficient for stability. We demonstrate this assumption fails: ResNet-18 under TENT+IM maintains H(p_bar) ~ log 10 yet drifts to 0.3274 (Adam) and 0.5654 (SGD) error via internal feature-cluster mixing.", bold_prefix="Gap 2 — ")
    _docx_para(doc, "3. Class-Skew Fragility of Batch IM: Standard -lam H(p_bar_batch) forces uniform predictions inside skewed batches (Dirichlet alpha=0.5), degrading accuracy to 39.51%. Evaluating -lam H(p_bar) exclusively over a balanced replay buffer closes all three gaps simultaneously.", bold_prefix="Gap 3 — ")

    # ---------------- 05 Proposed Solution / Idea ----------------
    _docx_heading(doc, "05", "Proposed Solution / Idea")
    _docx_subhead(doc, "5.1 Mathematical Formulation & Symbol Glossary")
    _docx_para(doc, "Consider a K-class linear-softmax model p_theta(y|x) = softmax(Wx + b) in the probability simplex, with batch/population marginal p_bar = E_x[p_theta(.|x)]. Applying the mutual-information identity separates prediction confidence from prediction diversity:")
    _docx_equation(doc, eq_dir / "eq1_decomp.png", "1")
    _docx_equation(doc, eq_dir / "eq2_softmax.png", "2")
    _docx_para(doc, "Equation (1) shows why unconstrained minimisation of E[H(p)] fails: lowering E[H(p)] can increase mutual information I(X; Y_theta), or trivially collapse marginal entropy H(p_bar) -> 0. Adding the SHOT/RIM marginal entropy term defines the information-maximisation (IM) objective and gradient flow:")
    _docx_equation(doc, eq_dir / "eq3_im_obj.png", "3")

    _docx_box(
        doc,
        "Proposition 1 (Bias Gradient Flow & Rich-Get-Richer) & Theorem 1 (Balanced Fixed-Point Stability)",
        [
            "Proposition 1: Along logits z = Wx + b, the continuous-time bias flow obeys Equation (4). When lam = 0, every sample increases the bias of its top-predicted class (since log p_top + H >= 0) while suppressing low-probability classes (p_j < e^{-H}), with sum_j b_dot_j = 0. On symmetric orthogonal K-class Gaussians (margin m = sep^2 / sigma^2), the flow along b = (g, 0, ..., 0) reduces exactly to a 1-D ODE g_dot = F_lam(g) whose upward zero g_c is the collapse basin boundary.",
            "Theorem 1: By permutation symmetry at b = 0, the Hessian is isotropic on 1^perp as given by Equation (5). Thus b = 0 is a strict local minimum iff lam > lam_c, and full-batch GD b <- b - eta grad J(b) is linearly stable iff 0 < eta < eta* as stated in Equation (6).",
        ],
    )
    _docx_equation(doc, eq_dir / "eq4_bias_flow.png", "4")
    _docx_equation(doc, eq_dir / "eq5_hessian.png", "5")
    _docx_equation(doc, eq_dir / "eq6_eta_star.png", "6")

    _docx_subhead(doc, "5.2 StaBLE-TTA v2 Composite Objective & Safeguards")
    _docx_para(doc, "To resolve marginal collapse, balanced-marginal drift, and Dirichlet batch skew in real CNNs without source data or heavy 8-view test augmentations, StaBLE-TTA v2 replaces global batch IM with a balanced replay buffer x_mem, adds EATA-style reliability weights w_i, smooths predictions with a BN-parameter EMA teacher theta_EMA and batched horizontal flip [x_t, flip(x_t)], constrains BN weights near theta_BN^(0), and resets at horizon T_max = 150:")
    _docx_equation(doc, eq_dir / "eq7_stable_v2.png", "7")
    _docx_equation(doc, eq_dir / "eq8_reliability.png", "8")

    _docx_subhead(doc, "5.3 Complete Definition of Variables and Symbols")
    _docx_table(
        doc,
        ["Symbol", "Mathematical Domain & Exact Meaning"],
        [
            ["x_t, x_mem", "Current unlabelled target batch (shape B x 3 x H x W); category-balanced low-entropy replay batch (up to K x m images)."],
            ["K, B, m", "Number of classes (K=5/10/100); mini-batch size (B=200); per-class replay slot budget (m=4 for CIFAR-10, m=2 for CIFAR-100)."],
            ["W, b, z, p", "Linear weight matrix in R^{K x d}, bias vector b in R^K, logits z = Wx + b, softmax probability p_k = exp(z_k)/sum_c exp(z_c)."],
            ["H(p), p_bar, H(p_bar)", "Sample Shannon entropy H(p) = -sum_k p_k log p_k; batch/population marginal p_bar = E[p]; marginal entropy H(p_bar) in [0, log K]."],
            ["I(X; Y_theta)", "Mutual information I(X; Y_theta) = H(p_bar) - E[H(p)] between inputs X and adapted predictions Y_theta."],
            ["lam, lam_c", "Marginal diversity weight lam >= 0 in IM objective; critical minimum stability threshold lam_c = max(0, -alpha_L/(K s^2))."],
            ["alpha_L, s, alpha_J", "Balanced Hessian eigenvalue of E[H(p)] on 1^perp; variance factor s = E[1 - sum p_k^2]/(K-1) > 0; combined eigenvalue alpha_J = alpha_L + lam K s^2."],
            ["sep, sigma, m_gap", "Gaussian class-mean norm ||mu_k||; noise std; logit margin m_gap = sep^2 / sigma^2."],
            ["eta, eta*, c", "Gradient-descent learning rate; local linearised GD limit eta* = 2/alpha_J = 2/lambda_max; normalised ratio c = eta / eta*_min."],
            ["g_c, delta*", "Analytical 1-D population basin boundary (nats); empirical initial class-0 bias triggering collapse in simulations."],
            ["theta_BN, theta_BN^(0), gamma", "Trainable BatchNorm affine vector (weight, bias); frozen source anchor values; L2 trust-region penalty weight (gamma=0.03)."],
            ["w_i, e_0, alpha, T_max", "Sample reliability weight exp(-(H_i - e_0)); entropy gate e_0 = 0.4 log K; BN EMA decay (alpha=0.75); horizon reset period (T_max=150)."],
        ],
        highlight_kw="__NONE__",
    )

    _docx_subhead(doc, "5.4 Step-by-Step Worked Numerical Calculations")
    _docx_box(
        doc,
        "Worked Calculation 1: Rich-Get-Richer Bias Flow on a 3-Class Sample (Proposition 1, lam = 0)",
        [
            "Given Inputs: Consider K = 3 classes with predicted softmax probabilities p = [0.70, 0.20, 0.10] on a single sample.",
            "Step 1 — Natural Log Probabilities: l_1 = ln(0.70) = -0.3567,  l_2 = ln(0.20) = -1.6094,  l_3 = ln(0.10) = -2.3026.",
            "Step 2 — Sample Entropy H(p): H = -(0.70*(-0.3567) + 0.20*(-1.6094) + 0.10*(-2.3026)) = 0.2497 + 0.3219 + 0.2303 = 0.8019 nats.",
            "Step 3 — Bias Velocity Contribution b_dot_j = p_j * (l_j + H):",
            "   b_dot_1 = 0.70 * (-0.3567 + 0.8019) = 0.70 * (+0.4452) = +0.3116  (POSITIVE: boosts top-predicted class 1!)",
            "   b_dot_2 = 0.20 * (-1.6094 + 0.8019) = 0.20 * (-0.8075) = -0.1615  (NEGATIVE: suppresses class 2)",
            "   b_dot_3 = 0.10 * (-2.3026 + 0.8019) = 0.10 * (-1.5007) = -0.1501  (NEGATIVE: suppresses class 3)",
            "Step 4 — Check Gauge Invariance: sum_j b_dot_j = +0.3116 - 0.1615 - 0.1501 = 0.0000 (exact zero sum!). Threshold e^{-H} = e^{-0.8019} = 0.4485: only class 1 satisfies p_1 = 0.70 > 0.4485.",
        ],
    )
    _docx_box(
        doc,
        "Worked Calculation 2: Critical lam_c and GD Step-Size Bound eta* (Theorem 1)",
        [
            "Case A (K = 10, sep = 2.0, m = 4.0): From our verified K=10 toy check, alpha_L = -0.0058 < 0 (plain TENT is linearly unstable!) and critical IM weight is lam_c = 0.237.",
            "   Substituting s from alpha_L = -0.0058 = -lam_c * K * s^2 => K s^2 = 0.0058 / 0.237 = 0.02447 => s = sqrt(0.02447 / 10) = 0.0495.",
            "   At lam = 1.0 > lam_c: alpha_J = -0.0058 + 1.0 * (0.02447) = +0.01867 > 0 (locally STABLE!).",
            "   Step-size limit: eta* = 2 / alpha_J = 2 / 0.01867 = 107.12 (exact order matching our Toy-vs-Real Figure 6 scale).",
            "Case B (K = 5, sep = 3.0, m = 9.0): Measured population values: alpha_L = +0.0074, so lam_c = max(0, -0.0074 / (5 s^2)) = 0.",
            "   Upward zero-crossing g_c of 1-D flow: g_c = 8.18 (vs. 3-seed simulated threshold delta* = 7.61 +/- 0.50).",
        ],
    )
    _docx_box(
        doc,
        "Worked Calculation 3: ResNet-18 Lanczos Curvature & Real-Network Step Size",
        [
            "Given Inputs: Lanczos spectrum measured on ResNet-18 BN affine params across 15 CIFAR-10-C corruptions (lam=1) yields max curvature eigenvalue on 'contrast' segment lambda_max = 7.00 (and min across segments 2.48).",
            "Step 1 — Critical Real-Network SGD Limit: eta*_min = 2 / lambda_max = 2 / 7.00 = 0.2857 (matches scripts/segment_vs_curvature.py exact value 0.2857).",
            "Step 2 — Conservative Run Arm (c = 0.5): eta = c * eta*_min = 0.5 * 0.2857 = 0.14285 -> rounded 0.1429 (matches tent_im_sgd_lam1 lr=0.1429 in aggregate.csv!).",
            "Step 3 — Super-Critical Arm (c = 1.1 and c = 2.0): eta(c=1.1) = 1.1 * 0.2857 = 0.3143; eta(c=2.0) = 2.0 * 0.2857 = 0.5714.",
        ],
    )
    _docx_box(
        doc,
        "Worked Calculation 4: StaBLE-TTA v2 Reliability Weighting & Trust-Region Penalty",
        [
            "Given Inputs: K = 10 classes (log K = ln 10 = 2.3026), reliability threshold e_0 = 0.4 * log K = 0.4 * 2.3026 = 0.9210 nats.",
            "Sample A (Confident, H_A = 0.35 < 0.9210): w_A = exp(-(0.35 - 0.9210)) * 1 = exp(+0.5710) = 1.7700 (up-weighted clean gradient!).",
            "Sample B (Ambiguous / Corrupted Outlier, H_B = 1.45 >= 0.9210): indicator 1[1.45 < 0.9210] = 0 => w_B = 0.0000 (filtered out!).",
            "Trust-Region Penalty: If L2 drift ||theta_BN - theta_BN^(0)||_2^2 = 1.60 with anchor_gamma = 0.03: penalty = 0.03 * 1.60 = 0.0480 added cleanly to the loss.",
        ],
    )

    # ---------------- 06 Methodology ----------------
    _docx_heading(doc, "06", "Methodology")
    _docx_para(doc, "We download and MD5-verify CIFAR-10-C (20 .npy files, 15 corruptions x 5 severities), CIFAR-10, CIFAR-100-C (K=100, MD5 verified), and CIFAR-100. For CCC, severity cycles along (1, 2, 3, 4, 5, 4, 3, 2). For imbalanced shift, each segment samples Dirichlet(alpha=0.5) class priors with replacement.", bold_prefix="Step 1 — Data & Stream Preparation: ")
    _docx_para(doc, "uint8 NHWC arrays are transferred cleanly to GPU float32 NCHW tensors in [0, 1] and channel-normalised inside the model wrapper. StaBLE-TTA v2 creates batched 2-view flip inputs [x_t, flip(x_t)] for inference without leakage and updates its BalancedReplayBuffer (m=4 on K=10, m=2 on K=100; age decay +0.08/step).", bold_prefix="Step 2 — Preprocessing & Replay Construction: ")
    _docx_para(doc, "Source ResNet-18 checkpoints are trained cleanly on CIFAR-10 (30 epochs, 94.00% clean test acc) and CIFAR-100 (20 epochs, 73.85% clean test acc). During TTA, all 11.17M convolutional weights remain frozen and only 9,600 BN affine parameters (gamma, beta) are updated via Adam or SGD.", bold_prefix="Step 3 — Model Architecture & Baselines: ")
    _docx_para(doc, "After returning pre-update predictions from the EMA teacher (alpha=0.75), StaBLE-TTA v2 computes weighted conditional entropy on x_t, marginal entropy H(p_bar) on x_mem, and L2 anchor regularisation (gamma=0.03), taking 1 Adam step (lr=3e-3) and resetting at horizon T_max = 150.", bold_prefix="Step 4 — Optimisation & Regularisation: ")
    _docx_para(doc, "Every batch prediction is scored BEFORE parameter updates. Metrics track overall error, final-cycle error, trailing H(p_bar) EMA, top-class share (collapse if top_frac > 0.90 for 5 consecutive batches), Lanczos curvature, Hungarian permutation accuracy, and 124 automated unit tests.", bold_prefix="Step 5 — Honest Evaluation & Diagnostics: ")
    _docx_figure(doc, fig_dir / "methodology_flowchart.png", "Figure 1: Step-by-Step Methodology Flowchart matching the MVI Lab CS1503 workflow.", width_in=4.6)

    # ---------------- 07 Implementation ----------------
    _docx_heading(doc, "07", "Implementation")
    _docx_subhead(doc, "7.1 Tools, Hardware & Repository Architecture")
    _docx_table(
        doc,
        ["Component", "Exact Version / Specification"],
        [
            ["Language & Env", "Python 3.12.16 (.venv managed via uv on Windows)"],
            ["Deep Learning", "PyTorch 2.14.1+cu126, Torchvision 0.29.1+cu126 (CUDA enabled)"],
            ["GPU Hardware", "NVIDIA GeForce RTX 2050 (4 GB VRAM, local training & continual evaluation)"],
            ["Scientific & UI", "NumPy, SciPy (Lanczos & linear_sum_assignment), Pandas, Matplotlib, Streamlit 1.68.0"],
            ["Reporting & Testing", "python-docx 1.2.0, python-pptx 1.0.2, pytest 124 passed in 30.44s"],
            ["Core Source Modules", "src/tta/stable_tta.py, eata.py, sar.py, cotta.py, rotta.py, src/theory/dynamics.py, app/app.py"],
        ],
        highlight_kw="__NONE__",
    )
    _docx_figure(doc, fig_dir / "architecture_stable_tta.png", "Figure 2: Two-stage StaBLE-TTA v2 System Architecture Diagram.", width_in=6.6)

    _docx_code(
        doc,
        "7.2 Code Snippet A: StaBLE-TTA v2 Inference & Stabilised Update (src/tta/stable_tta.py)",
        """
    @torch.no_grad()
    def _predict_logits(self, x: Tensor) -> Tensor:
        saved = [p.detach().clone() for p in self.params] if self.ema_alpha > 0.0 else None
        if self.ema_alpha > 0.0:
            for p, pe in zip(self.params, self._ema_params):
                p.copy_(pe)
        if self.use_flip:
            logits_all = self.model(torch.cat([x, torch.flip(x, dims=[-1])], dim=0))
            b = x.shape[0]
            probs = 0.5 * (F.softmax(logits_all[:b], dim=-1) + F.softmax(logits_all[b:], dim=-1))
            out = torch.log(probs.clamp_min(1e-8))
        else:
            out = self.model(x)
        if saved is not None:
            for p, ps in zip(self.params, saved):
                p.copy_(ps)
        return out
""",
    )
    _docx_para(doc, "Explanation: _predict_logits evaluates batched horizontal-flip views through the EMA BN weights under torch.no_grad() strictly BEFORE any backward pass on batch x_t, guaranteeing leak-free evaluation and restoring live weights immediately afterwards.")

    _docx_code(
        doc,
        "7.3 Code Snippet B: Exact Bias Gradient Flow (src/theory/dynamics.py)",
        """
def bias_flow_from_logp(logp: np.ndarray, lam: float) -> np.ndarray:
    \"\"\"b_dot = -grad_b J  (K,).\"\"\"
    n = logp.shape[0]
    p = np.exp(logp)
    h = -(p * logp).sum(1, keepdims=True)
    term_ent = (p * (logp + h)).mean(0)
    if lam == 0.0:
        return term_ent
    log_pbar = logsumexp(logp, axis=0) - np.log(n)
    centred = log_pbar[None, :] - (p * log_pbar[None, :]).sum(1, keepdims=True)
    return term_ent - lam * (p * centred).mean(0)
""",
    )
    _docx_para(doc, "Explanation: Directly implements Proposition 1 in NumPy, computing both the per-sample rich-get-richer entropy flow p*(log p + H) and the opposing marginal-diversity term, matching PyTorch autograd to 8.5e-16.")

    # ---------------- 08 Results / Output ----------------
    _docx_heading(doc, "08", "Results / Output")
    _docx_subhead(doc, "8.1 Toy Linear-Softmax Dynamical Verification (K=5 and K=10)")
    _docx_table(
        doc,
        ["K", "sep", "Margin m", "alpha_L (lam=0)", "lam_c", "g_c (pop.)", "Simulated delta* (lam=0)"],
        [
            ["5", "1.0", "1.0", "-0.0990", "0.78", "0 (unstable)", "0 (3/3 collapse)"],
            ["5", "2.0", "4.0", "-0.0010", "0.034", "0 (unstable)", "0 (3/3 collapse)"],
            ["5", "3.0", "9.0", "+0.0074", "0", "8.18", "7.61 +/- 0.50"],
            ["5", "4.0", "16.0", "+0.0018", "0", "15.88", "16.34 +/- 0.15"],
            ["5", "5.0", "25.0", "+0.0002", "0", "25.01", "25.85 +/- 0.34"],
            ["10", "2.0", "4.0", "-0.0058", "0.237", "0 (unstable)", "n/a"],
            ["10", "3.0", "9.0", "+0.0050", "0", "6.98", "n/a"],
        ],
        highlight_kw="__NONE__",
    )
    _docx_figure(doc, REPO / "results" / "toy_basin" / "489889f9" / "figures" / "fig1_trajectories.png", "Figure 3: Toy K=5 bias-only GD trajectories below vs. above collapse threshold delta*.", width_in=6.4)
    _docx_figure(doc, REPO / "results" / "toy_stability" / "5dd255d1" / "figures" / "fig6_eta_star.png", "Figure 4: Theoretical eta* = 2/lambda_max vs. nonlinear GD bisection (max rel err 0.19% K=5, 0.0098% K=10).", width_in=6.4)

    _docx_subhead(doc, "8.2 Main Benchmark: 10-Cycle CIFAR-10-C (Severity 5, ResNet-18)")
    c10_rows = load_cifar10c_table()
    _docx_table(doc, ["Method", "Seeds", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Collapsed"], c10_rows)
    _docx_figure(doc, pfig_dir / "F1_error_per_cycle.png", "Figure 5 (F1): Online error across 10 cycles (7,500 batches) on CIFAR-10-C severity 5 — StaBLE-TTA v2 ranks #1.", width_in=6.4)
    _docx_figure(doc, pfig_dir / "F2_failure_modes.png", "Figure 6 (F2): Separation between marginal collapse (TENT) and balanced-marginal drift (TENT+IM).", width_in=6.5)

    _docx_subhead(doc, "8.3 Mechanistic Diagnostics & Extended Stress Benchmarks")
    _docx_para(doc, "Per-segment curvature probing gives lambda_max in [2.48, 7.00] (eta*_GD in [0.2857, 0.8066]). At c=2.0 vs c=0.5, excess error correlates with stream segment index (rho=0.97) rather than local lambda_max (rho=-0.13). Hungarian matching on cycle-9 c=1.1 (err 0.9160) gives only 0.179 permutation accuracy, proving feature-cluster mixing. Empirical diversity threshold lies in lam_c in (0.01, 0.03), and 2x2 factorial yields +0.0727 synergy.", bold_prefix="Failure Diagnostics Summary: ")
    _docx_figure(doc, pfig_dir / "F5_factorial.png", "Figure 7 (F5): Pre-registered 2x2 factorial interaction between marginal term and reset horizon.", width_in=5.2)
    _docx_figure(doc, REPO / "results" / "stream_tent" / "toy_vs_real" / "toy_vs_real.png", "Figure 8 (F6): Qualitative Toy-vs-Real comparison of collapse takeoff and curvature scale gap.", width_in=6.5)

    _docx_subhead(doc, "Class-Imbalanced CIFAR-10-C (Dirichlet alpha=0.5, 3 cycles)")
    _docx_table(doc, ["Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p_bar)", "Collapsed"], load_extra_benchmark_rows("stream_imbalanced"))
    _docx_subhead(doc, "CIFAR-100-C (K=100 Classes, Severity 5, 2 cycles)")
    _docx_table(doc, ["Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p_bar)", "Collapsed"], load_extra_benchmark_rows("baselines_cifar100c"))
    _docx_subhead(doc, "Continually Changing Corruptions (CCC Severity Schedule, 4 cycles)")
    _docx_table(doc, ["Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p_bar)", "Collapsed"], load_extra_benchmark_rows("stream_ccc"))

    _docx_subhead(doc, "8.4 Component Ablation Study (75-Batch Diagnostic Suite, Seed 0)")
    _docx_table(
        doc,
        ["StaBLE-TTA Variant", "CIFAR-10-C Acc", "Imbalanced Acc", "CIFAR-100-C Acc", "Runtime Ratio"],
        [
            ["v1 Baseline (lr=1e-3, gamma=0.05, T=250)", "80.99%", "67.67%", "55.53%", "1.0x"],
            ["+ Reliability Gate & EMA (1-view, lr=2e-3)", "82.05%", "64.93%", "56.60%", "1.0x"],
            ["+ 2-View Flip Consistency (2 steps, no mem)", "83.15%", "64.41%", "58.67%", "3.3x"],
            ["+ Balanced Replay IM & Reset (1 step)", "81.80%", "73.43%", "57.19%", "2.5x"],
            ["StaBLE-TTA v2 Final (s=1, lr=3e-3, m=4, gamma=0.03)", "83.17%", "75.78%", "58.13%", "2.1x"],
        ],
    )

    _docx_box(
        doc,
        "Key Experimental Observations",
        [
            "1. On 10-cycle CIFAR-10-C, StaBLE-TTA v2 reaches 83.09% overall accuracy (0.1691 err), outperforming RoTTA (79.77%), RDumb (79.67%), SAR (77.76%), EATA (77.45%), BN-adapt (77.44%), CoTTA (74.45%), and TENT (31.05%).",
            "2. Under severe Dirichlet class imbalance (alpha=0.5), balanced replay IM lifts accuracy from 58.07% (v1) to 71.14% (v2), beating RoTTA (68.75%).",
            "3. On 100-class CIFAR-100-C and cycling-severity CCC, StaBLE-TTA v2 achieves 59.22% and 87.73% accuracy with 0 collapses.",
        ],
    )

    # ---------------- 09 Applications & Future Work ----------------
    _docx_heading(doc, "09", "Applications & Future Work")
    _docx_para(doc, "1. Autonomous Driving & All-Weather Perception: Adapting obstacle/lane detectors online during continuous fog, rain, snow, and glare without offline calibration. 2. Medical Diagnostic Imaging: Mitigating MRI/CT/histopathology contrast variations across hospitals without sharing patient data. 3. Industrial Defect Inspection: Maintaining classifier stability on edge cameras over thousands of shifts under dust/vibration blur. 4. UAV & Embedded Robotics: Fitting inside constrained 4 GB mobile GPUs (~0.39 s/batch).", bold_prefix="Real-World Applications: ")
    _docx_para(doc, "1. Execute the prepared ImageNet-C / ImageNet-R / ImageNet-Sketch benchmarks (configs/baselines_imagenetc.yaml) on multi-GPU servers. 2. Extend Hessian stability bounds and StaBLE-TTA v2 replay gating to Vision Transformers (LayerNorm adaptation). 3. Automate anchor penalty gamma and reset horizon T_max based on online entropy drift velocity. 4. Package as a production ONNX/TensorRT edge service alongside the live Streamlit web dashboard (app/app.py).", bold_prefix="Future Work & Extensions: ")

    # ---------------- 10 Conclusion ----------------
    _docx_heading(doc, "10", "Conclusion")
    _docx_box(
        doc,
        "Summary of Work & Key Takeaway",
        [
            "Problem Addressed: Continual test-time entropy minimisation collapses via a rich-get-richer bias feedback loop and drifts via label-free feature mixing.",
            "Theory & Solution: Derived exact collapse basin boundary g_c (Proposition 1), local IM fixed-point stability lam > lam_c & eta < 2/alpha_J (Theorem 1), and designed StaBLE-TTA v2 combining reliability gating, category-balanced replay IM, BN-EMA 2-view flip prediction, source-anchor trust region, and horizon resets.",
            "Key Results: Ranked #1 across all 4 continual benchmarks (83.09% CIFAR-10-C, 71.14% Dirichlet Imbalanced, 59.22% CIFAR-100-C, 87.73% CCC) with 0 collapses and 124/124 passing unit tests.",
            "Key Takeaway: Preventing marginal collapse requires marginal diversity above lam_c; preserving long-horizon accuracy across both balanced and skewed continual streams requires trust-region anchors, balanced replay, and EMA resets.",
        ],
    )

    _docx_heading(doc, "11", "References")
    refs = [
        "[1] D. Wang, E. Shelhamer, S. Liu, B. Olshausen, and T. Darrell. Tent: Fully test-time adaptation by entropy minimization. ICLR, 2021.",
        "[2] J. Liang, D. Hu, and J. Feng. Do we really need to access the source data? Source hypothesis transfer (SHOT). ICML (PMLR v119:6028–6039), 2020.",
        "[3] S. Niu, J. Wu, Y. Zhang, Y. Chen, S. Zheng, P. Zhao, and M. Tan. Efficient test-time model adaptation without forgetting (EATA). ICML, 2022.",
        "[4] S. Niu, J. Wu, Y. Zhang, Z. Wen, Y. Chen, P. Zhao, and M. Tan. Towards stable test-time adaptation in dynamic wild world (SAR). ICLR, 2023.",
        "[5] Q. Wang, O. Fink, L. Van Gool, and D. Dai. Continual test-time domain adaptation (CoTTA). CVPR, 2022.",
        "[6] L. Yuan, B. Xie, and S. Li. Robust test-time adaptation in dynamic scenarios (RoTTA). CVPR, 2023.",
        "[7] O. Press, S. Schneider, M. Kümmerer, and M. Bethge. RDumb: A simple approach that questions our progress in continual test-time adaptation. NeurIPS, 2023.",
        "[8] D. Hendrycks and T. Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. ICLR, 2019.",
        "[9] Y. Grandvalet and Y. Bengio. Semi-supervised learning by entropy minimization. NeurIPS, 2004.",
        "[10] A. Krause, P. Perona, and R. Gomes. Discriminative clustering by regularized information maximization (RIM). NeurIPS, 2010.",
        "[11] S. Lim et al. When should we reset? Selective collapse-triggered test-time adaptation (ASR). ICLR, 2026 (arXiv:2603.03796).",
        "[12] T. Han et al. Rank-ordered entropy masking for continual test-time adaptation (REM). ICML, 2025 (arXiv:2505.16441).",
    ]
    for rf_txt in refs:
        _docx_para(doc, rf_txt, space_after=2.5)

    out_docx = REPO / "paper" / "MVI_Lab_CS1503_Project_Report.docx"
    doc.save(out_docx)
    print("Saved editable Word report:", out_docx)

    # Now build exact matching HTML & compile submission-ready MVI Lab PDF
    out_html = REPO / "paper" / "MVI_Lab_CS1503_Project_Report.html"
    out_pdf = REPO / "paper" / "MVI_Lab_CS1503_Project_Report.pdf"

    def htable(headers: list[str], rows: list[list[str]], hl: str = "StaBLE-TTA") -> str:
        th = "".join(f"<th>{h}</th>" for h in headers)
        trs = []
        for r in rows:
            is_hl = hl and any(hl in str(v) for v in r)
            cls = ' class="hl"' if is_hl else ""
            tds = "".join(f"<td>{v}</td>" for v in r)
            trs.append(f"<tr{cls}>{tds}</tr>")
        return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    def heq(name: str, num: str) -> str:
        return f'<div class="eq-row"><img src="{(eq_dir / f"{name}.png").resolve().as_uri()}" alt="Eq {num}"><span class="eq-num">({num})</span></div>'

    def hfig(p: Path, cap: str, max_h: str = "3.4in") -> str:
        if not p.exists():
            return ""
        return f'<figure><img style="max-height:{max_h}" src="{p.resolve().as_uri()}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'

    stud_rows = [[str(i + 1), n, r, "B.Tech, Computer Science & Engineering"] for i, (n, r) in enumerate(STUDENTS)]
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{PROJECT_TITLE}</title>
<style>
  @page {{
    size: letter;
    margin: 0.65in 0.65in 0.72in 0.65in;
    @bottom-left {{ content: "MVI Lab | NIT Jamshedpur | ML - CS1503"; font-family: Calibri, sans-serif; font-size: 8.5pt; color: #636E72; }}
    @bottom-right {{ content: counter(page) " / " counter(pages); font-family: Calibri, sans-serif; font-size: 8.5pt; color: #636E72; }}
  }}
  body {{ font-family: Calibri, Arial, sans-serif; font-size: 10.2pt; line-height: 1.38; color: #1C2833; max-width: 820px; margin: 0 auto; }}
  .cover-banner {{ display: flex; align-items: center; justify-content: space-between; background: #028090; color: white; padding: 14pt 18pt; border-bottom: 4pt solid #2471A3; border-radius: 4pt; }}
  .cover-banner img {{ height: 78pt; width: auto; background: white; padding: 3pt; border-radius: 3pt; }}
  .cover-center {{ text-align: center; flex: 1; padding: 0 12pt; }}
  .cover-center .lab {{ font-size: 12pt; font-weight: bold; }}
  .cover-center .course {{ font-size: 13.5pt; font-weight: bold; color: #A8D8EA; margin-top: 3pt; }}
  .cover-center .yr {{ font-size: 10pt; color: #C8E6EA; margin-top: 2pt; }}
  .cover-title {{ font-size: 20pt; font-weight: bold; color: #016070; text-align: center; margin: 22pt 0 8pt; line-height: 1.25; }}
  .cover-sub {{ text-align: center; color: #2471A3; font-style: italic; font-size: 11pt; margin-bottom: 18pt; }}
  .guide-box {{ text-align: center; font-weight: bold; color: #636E72; margin: 16pt 0; font-size: 10.5pt; }}
  .sec-bar {{ background: #028090; color: #ffffff; font-size: 13pt; font-weight: bold; padding: 6pt 12pt; margin: 16pt 0 8pt; border-bottom: 2.5pt solid #2471A3; border-radius: 2pt; page-break-after: avoid; }}
  h3 {{ color: #2471A3; font-size: 11pt; margin: 10pt 0 4pt; page-break-after: avoid; }}
  .box {{ background: #E8F4F6; border-left: 3.5pt solid #028090; padding: 8pt 12pt; margin: 8pt 0; page-break-inside: avoid; font-size: 9.8pt; }}
  .box strong {{ color: #016070; }}
  .box p {{ margin: 3pt 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.8pt; page-break-inside: avoid; }}
  th {{ background: #028090; color: #ffffff; padding: 4.5pt 6pt; text-align: left; font-weight: bold; }}
  td {{ border-bottom: 1px solid #DCE4E7; padding: 4pt 6pt; }}
  tr:nth-child(even) td {{ background: #F9FBFC; }}
  tr.hl td {{ background: #E8F4F6 !important; color: #016070; font-weight: bold; }}
  .eq-row {{ display: flex; align-items: center; justify-content: center; margin: 6pt 0; page-break-inside: avoid; }}
  .eq-row img {{ max-width: 88%; height: auto; max-height: 0.56in; }}
  .eq-num {{ color: #636E72; font-size: 9.5pt; margin-left: 10pt; }}
  figure {{ margin: 8pt 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 96%; height: auto; border: 1px solid #E2E8F0; border-radius: 2pt; }}
  figcaption {{ font-size: 8.8pt; color: #636E72; font-style: italic; margin-top: 3pt; }}
  pre {{ background: #F4F6F8; border-left: 3pt solid #2471A3; padding: 7pt 10pt; font-family: Consolas, monospace; font-size: 8.2pt; overflow-x: auto; page-break-inside: avoid; line-height: 1.32; }}
  .page-break {{ page-break-after: always; }}
</style>
</head>
<body>

<div class="cover-banner">
  <img src="{(fig_dir / 'logo_0.jpg').resolve().as_uri()}" alt="MVI Lab">
  <div class="cover-center">
    <div class="lab">Machine Vision &amp; Intelligence Lab &nbsp;|&nbsp; NIT Jamshedpur</div>
    <div class="course">Machine Learning — CS1503</div>
    <div class="yr">Academic Year 2026–27</div>
  </div>
  <img src="{(fig_dir / 'logo_1.jpg').resolve().as_uri()}" alt="NIT Jamshedpur">
</div>

<div class="cover-title">{PROJECT_TITLE}</div>
<div class="cover-sub">Complete Project Report · Problem Statement 11 (Computer Vision &amp; Robustness)</div>

<h3>Submitted By (Student Team Details)</h3>
{htable(["S. No.", "Student Name", "Roll Number", "Department &amp; Programme"], stud_rows, hl="")}

<div class="guide-box">Guided by: {INSTRUCTOR} &nbsp;|&nbsp; MVI Lab, Dept. of Computer Science &amp; Engineering<br>National Institute of Technology Jamshedpur</div>

<div class="box">
  <p><strong>Executive Abstract.</strong> Test-time adaptation (TTA) methods such as TENT update a pre-trained network on unlabelled test streams by minimising prediction Shannon entropy E[H(p)]. On long or continually shifting streams, entropy minimisation enters a rich-get-richer feedback loop and suffers catastrophic representation collapse. We formulate the continuous-time bias flow in a K-class linear-softmax Gaussian-mixture model, prove the rich-get-richer instability (Proposition 1), reduce the symmetric dynamics to an exact 1-D ODE yielding the collapse basin boundary g<sub>c</sub>, and linearise J = E[H(p)] - λ H(p̄) to obtain the critical diversity threshold λ<sub>c</sub> and step-size limit η &lt; η* = 2/(α<sub>L</sub> + λ K s²) (Theorem 1). On ResNet-18 under 10-cycle CIFAR-10-C severity-5 shift, we separate marginal collapse from balanced-marginal feature-mixing drift and introduce <strong>StaBLE-TTA v2</strong>—achieving #1 accuracy across CIFAR-10-C (<code>83.09%</code> / <code>0.1691</code>), Dirichlet class imbalance (<code>71.14%</code> / <code>0.2886</code>), CIFAR-100-C (<code>59.22%</code> / <code>0.4078</code>), and CCC (<code>87.73%</code> / <code>0.1227</code>).</p>
</div>
<div class="page-break"></div>

<div class="sec-bar">02 &nbsp;&nbsp; Problem Statement</div>
<h3>2.1 Core Problem &amp; Domain Challenge</h3>
<p>Deep vision models experience major accuracy drops when deployed under unforeseen corruptions such as noise, blur, weather artefacts, or compression distortions. Fully test-time adaptation (TTA) updates only the BatchNorm (BN) affine parameters (γ, β) online from unlabelled incoming test batches. However, over continual long-horizon streams (15 corruptions × 10 cycles = 7,500 batches), entropy minimisation (TENT) enters a self-reinforcing loop where all incoming samples collapse onto one single dominant class (H(p̄) → 0, accuracy ~14%).</p>
<h3>2.2 Real-World Relevance &amp; Existing System Failures</h3>
<p>Every continuous-perception system—autonomous vehicles under changing weather, hospital scanners across sites, or industrial/edge inspection cameras—faces ongoing distribution shift without labels. Existing TTA methods leave key theoretical and practical gaps:</p>
{htable(["Existing Method", "Adaptation Mechanism", "Observed Limitation / Failure"], [
    ["TENT [1]", "Min E[H(p)] over BN (γ, β)", "Collapses in 3/3 seeds on CIFAR-10-C (14.08% cycle-9) and CIFAR-100-C (10.14%)."],
    ["TENT + IM [2, 10]", "Min E[H(p)] - λ H(p̄)", "Prevents collapse (0/3) yet drifts via feature mixing (67.26% cycle-9) and fails under class skew (39.51%)."],
    ["EATA [3]", "Entropy/cosine filter + Fisher EWC", "Requires 2,000 clean source samples; conservative SGD plateaus near BN-adapt (77.45%)."],
    ["CoTTA [5]", "EMA teacher + multi-aug + restore", "Heavy 4–32× forward overhead; drifts to 70.81% cycle-9 (n_aug=2)."],
    ["RDumb [7]", "Periodic blind resets every T batches", "Degrades rapidly at T=1000 (0.2862 err) and discards useful adaptation at arbitrary cutoffs."],
], hl="")}

<div class="sec-bar">03 &nbsp;&nbsp; Objectives</div>
<p><strong>1. Primary Goal:</strong> Establish exact dynamical stability criteria predicting when entropy minimisation collapses vs. stabilises, and design a skew-resilient continual TTA method (StaBLE-TTA v2) beating existing baselines.</p>
<p><strong>2. Secondary Goals:</strong> Prove Proposition 1 (bias flow &amp; 1-D basin g<sub>c</sub>) and Theorem 1 (fixed-point Hessian &amp; step bound η* = 2/α<sub>J</sub>), verify numerically on K=5 and K=10 models, separate marginal collapse from balanced-marginal drift on ResNet-18, and benchmark across CIFAR-10-C, Imbalanced, CIFAR-100-C, and CCC.</p>
<div class="box">
  <p><strong>Scope &amp; Deliverables:</strong> In-scope — K=5/K=10 theory, 10-cycle CIFAR-10-C, CIFAR-100-C, CCC, Dirichlet α=0.5 imbalanced shift, curvature/confusion probes, and 124 pytest checks. Out-of-scope (hardware boundary) — Multi-GPU ImageNet-C/R/Sketch runs exceed our 4 GB RTX 2050 laptop GPU (ready configs provided in <code>configs/baselines_imagenetc.yaml</code>). Deliverables — StaBLE-TTA v2 code, live Streamlit demo, PPTX slides, Word (.docx), and PDF report.</p>
</div>

<div class="sec-bar">04 &nbsp;&nbsp; Background / Literature Review</div>
<h3>4.1 Existing Work &amp; Core Concepts</h3>
{htable(["Citation", "Algorithm / Technique", "Datasets &amp; Metrics"], [
    ["Wang et al., ICLR 2021 [1]", "TENT: BN affine entropy minimisation on target batches.", "CIFAR-10-C, CIFAR-100-C; Online Error."],
    ["Liang et al., ICML 2020 [2]; Krause 2010 [10]", "SHOT/RIM: Information Maximisation E[H(p)] - λ H(p̄).", "Domain shift benchmarks; Acc, H(p̄)."],
    ["Wang et al., CVPR 2022 [5]", "CoTTA: EMA teacher + augmentation average + stochastic restore.", "Continual CIFAR-C; Error across cycles."],
    ["Niu et al., ICML 2022 [3]", "EATA: Entropy &amp; cosine filtering + Fisher EWC weight anchor.", "ImageNet-C; Acc, Runtime."],
    ["Niu et al., ICLR 2023 [4]", "SAR: Sharpness-aware minimisation + EMA threshold reset.", "Wild shifts (small batch, imbalance)."],
    ["Yuan et al., CVPR 2023 [6]", "RoTTA: RobustBN EMA stats + CSTU category-balanced replay.", "Correlated / skewed streams."],
    ["Press et al., NeurIPS 2023 [7]", "RDumb: Hard parameter reset every T batches.", "CCC, CIFAR-10-C; Long-horizon Error."],
    ["Lim et al., ICLR 2026 [11]; Han et al., ICML 2025 [12]", "Collapse-triggered selective resets &amp; rank-ordered entropy masking.", "Continual TTA; Time-to-collapse, Error."],
], hl="")}
<h3>4.2 Gaps &amp; Research Opportunities</h3>
<p><strong>Gap 1:</strong> Missing explicit basin boundary g<sub>c</sub> and Hessian step limit η* for TENT+IM. &nbsp; <strong>Gap 2:</strong> Unrecognised separation between marginal collapse and balanced-marginal feature mixing. &nbsp; <strong>Gap 3:</strong> Batch-level -λ H(p̄) fails under Dirichlet class imbalance; StaBLE-TTA v2 resolves all three cleanly.</p>

<div class="sec-bar">05 &nbsp;&nbsp; Proposed Solution / Idea</div>
<p>By the mutual-information decomposition (Eq. 1), minimising E[H(p)] without controlling marginal entropy H(p̄) collapses H(p̄) → 0. Adding marginal diversity yields the IM objective J(b) (Eq. 3), whose continuous bias flow (Eq. 4) satisfies the rich-get-richer property and balanced Hessian stability (Eq. 5–6). On real networks, StaBLE-TTA v2 minimises Eq. (7) with reliability weights and EMA smoothing (Eq. 8).</p>
{heq("eq1_decomp", "1")}
{heq("eq2_softmax", "2")}
{heq("eq3_im_obj", "3")}
{heq("eq4_bias_flow", "4")}
{heq("eq5_hessian", "5")}
{heq("eq6_eta_star", "6")}
{heq("eq7_stable_v2", "7")}
{heq("eq8_reliability", "8")}

<h3>5.1 Definition of Every Variable &amp; Symbol</h3>
{htable(["Symbol", "Definition &amp; Mathematical Domain"], [
    ["x_t, x_mem", "Current unlabelled batch (B × 3 × H × W); category-balanced low-entropy replay batch (≤ K × m samples)."],
    ["K, B, m", "Class count (5/10/100); mini-batch size (B=200); per-class replay slots (m=4 CIFAR-10, m=2 CIFAR-100)."],
    ["W, b, z, p", "Linear weight R^{K×d}, bias b ∈ R^K, logits z = Wx+b, softmax p = softmax(z)."],
    ["H(p), H(p̄), I(X;Y_θ)", "Sample entropy, marginal entropy of p̄ = E[p], mutual information I = H(p̄) - E[H(p)]."],
    ["λ, λ_c, g_c, δ*", "Diversity weight; critical stability weight max(0, -α_L/(Ks²)); 1-D population boundary; simulated threshold."],
    ["α_L, s, α_J, η*, c", "Entropy Hessian eigenvalue; s = E[1-∑p²]/(K-1); combined α_J = α_L+λKs²; limit η*=2/α_J; ratio c = η/η*_min."],
    ["θ_BN, θ_0, γ, w_i, e_0, α", "BN affine weights &amp; source anchor; penalty γ=0.03; reliability gate w_i with e_0=0.4 log K; EMA decay α=0.75; T_max=150."],
], hl="")}

<h3>5.2 Step-by-Step Worked Numerical Calculations</h3>
<div class="box">
  <p><strong>Calculation 1 — Rich-Get-Richer Bias Flow (Prop. 1, λ=0, K=3):</strong> Let p = [0.70, 0.20, 0.10].<br>
  Step 1: l_1 = ln(0.70) = -0.3567, l_2 = ln(0.20) = -1.6094, l_3 = ln(0.10) = -2.3026.<br>
  Step 2: H(p) = -(0.70(-0.3567) + 0.20(-1.6094) + 0.10(-2.3026)) = 0.8019 nats.<br>
  Step 3: ḃ_1 = 0.70(-0.3567 + 0.8019) = <strong>+0.3116</strong>; ḃ_2 = 0.20(-1.6094 + 0.8019) = -0.1615; ḃ_3 = 0.10(-2.3026 + 0.8019) = -0.1501.<br>
  Step 4: Sum ∑ ḃ_j = +0.3116 - 0.1615 - 0.1501 = <strong>0.0000</strong>. Top class > e^{-0.8019} = 0.4485 expands while others shrink.</p>
</div>
<div class="box">
  <p><strong>Calculation 2 — Stability Thresholds λ_c &amp; η* (Thm. 1, K=10, sep=2):</strong> Observed α_L = -0.0058 &lt; 0, λ_c = 0.237.<br>
  From α_L = -λ_c K s² ⇒ Ks² = 0.0058 / 0.237 = 0.02447. At λ = 1.0: α_J = -0.0058 + 0.02447 = <strong>+0.01867</strong> &gt; 0.<br>
  Hence η* = 2 / 0.01867 = <strong>107.12</strong> (closely matching K=10 simulation checks).</p>
</div>
<div class="box">
  <p><strong>Calculation 3 — Real ResNet-18 Lanczos Step Bound:</strong> Max curvature on contrast is λ_max = 7.00.<br>
  η*_min = 2 / 7.00 = <strong>0.2857</strong>. Conservative c=0.5 arm uses η = 0.5 × 0.2857 = <strong>0.1429</strong>; c=1.1 uses <strong>0.3143</strong>; c=2.0 uses <strong>0.5714</strong>.</p>
</div>
<div class="box">
  <p><strong>Calculation 4 — StaBLE-TTA v2 Reliability Gate &amp; Anchor Penalty:</strong> For K=10, e_0 = 0.4 ln(10) = 0.9210 nats.<br>
  Sample A (H_A=0.35 &lt; 0.9210): w_A = exp(-(0.35 - 0.9210)) = exp(0.5710) = <strong>1.7700</strong>. Sample B (H_B=1.45): w_B = <strong>0</strong>.<br>
  For anchor drift ||θ_BN - θ_0||² = 1.60 with γ=0.03: trust penalty = 0.03 × 1.60 = <strong>0.0480</strong>.</p>
</div>

<div class="sec-bar">06 &nbsp;&nbsp; Methodology</div>
<p><strong>Steps 1–5:</strong> (1) Load MD5-verified CIFAR-10-C, CIFAR-100-C, CCC (sev 1→5→2), and Dirichlet α=0.5 skewed streams; (2) Normalise NCHW batches, maintain K × m low-entropy replay slots w/ aging +0.08; (3) Freeze convs of ResNet-18 (94.00% C10 clean / 73.85% C100 clean), adapt 9,600 BN affine weights; (4) Predict via Stage-1 EMA (α=0.75) 2-view flip ensemble before updating via 1-step Adam (lr=3e-3, γ=0.03, T_max=150); (5) Evaluate honest pre-update error, collapse flags, Lanczos spectra, Hungarian confusion, and 124 tests.</p>
{hfig(fig_dir / "methodology_flowchart.png", "Figure 1: Five-step Methodology Flowchart matching CS1503 MVI Lab protocol.", max_h="4.2in")}

<div class="sec-bar">07 &nbsp;&nbsp; Implementation</div>
{htable(["Component", "Verified Specification"], [
    ["Environment", "Python 3.12.16 (.venv via uv) · Windows · 124/124 pytest passed (30.44s)"],
    ["ML &amp; GPU", "PyTorch 2.14.1+cu126 · Torchvision 0.29.1+cu126 · NVIDIA RTX 2050 (4 GB VRAM)"],
    ["Stack &amp; Demo", "NumPy, SciPy, Pandas, Matplotlib, python-docx 1.2.0, python-pptx 1.0.2, Streamlit 1.68.0 (app/app.py)"],
    ["Core Files", "src/tta/stable_tta.py, eata.py, sar.py, cotta.py, rotta.py, src/theory/dynamics.py"],
], hl="")}
{hfig(fig_dir / "architecture_stable_tta.png", "Figure 2: Two-Stage StaBLE-TTA v2 System Architecture Diagram.")}
<h3>Code Snippet: Honest Pre-Update EMA 2-View Prediction (src/tta/stable_tta.py)</h3>
<pre>@torch.no_grad()
def _predict_logits(self, x: Tensor) -&gt; Tensor:
    saved = [p.detach().clone() for p in self.params] if self.ema_alpha &gt; 0.0 else None
    if self.ema_alpha &gt; 0.0:
        for p, pe in zip(self.params, self._ema_params):
            p.copy_(pe)
    if self.use_flip:
        logits_all = self.model(torch.cat([x, torch.flip(x, dims=[-1])], dim=0))
        b = x.shape[0]
        probs = 0.5 * (F.softmax(logits_all[:b], dim=-1) + F.softmax(logits_all[b:], dim=-1))
        out = torch.log(probs.clamp_min(1e-8))
    else:
        out = self.model(x)
    if saved is not None:
        for p, ps in zip(self.params, saved):
            p.copy_(ps)
    return out</pre>

<div class="sec-bar">08 &nbsp;&nbsp; Results / Output</div>
<h3>8.1 Toy Verification (K=5 &amp; K=10) &amp; Main 10-Cycle CIFAR-10-C Benchmark</h3>
{htable(["K", "sep", "m", "α_L (λ=0)", "λ_c", "g_c (pop.)", "Simulated δ* (λ=0)"], [
    ["5", "1.0", "1.0", "-0.0990", "0.78", "0 (unstable)", "0 (3/3 collapse)"],
    ["5", "2.0", "4.0", "-0.0010", "0.034", "0 (unstable)", "0 (3/3 collapse)"],
    ["5", "3.0", "9.0", "+0.0074", "0", "8.18", "7.61 ± 0.50"],
    ["5", "4.0", "16.0", "+0.0018", "0", "15.88", "16.34 ± 0.15"],
    ["5", "5.0", "25.0", "+0.0002", "0", "25.01", "25.85 ± 0.34"],
    ["10", "2.0", "4.0", "-0.0058", "0.237", "0 (unstable)", "n/a"],
    ["10", "3.0", "9.0", "+0.0050", "0", "6.98", "n/a"],
], hl="")}
{htable(["Method", "Seeds", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Collapsed"], c10_rows)}
{hfig(pfig_dir / "F1_error_per_cycle.png", "Figure 3 (F1): Error across 10 cycles on CIFAR-10-C severity 5 — StaBLE-TTA v2 achieves #1 lowest error (83.09% acc).")}
{hfig(pfig_dir / "F2_failure_modes.png", "Figure 4 (F2): Marginal collapse vs. balanced-marginal error degradation.")}
{hfig(pfig_dir / "F5_factorial.png", "Figure 5 (F5): 2×2 factorial interaction (+0.0727 synergy between marginal diversity and reset period).", max_h="2.8in")}
{hfig(REPO / "results" / "stream_tent" / "toy_vs_real" / "toy_vs_real.png", "Figure 6 (F6): Toy-vs-Real collapse comparison and curvature scale gap.")}

<h3>8.2 Extended Benchmarks (Imbalanced, CIFAR-100-C, CCC) &amp; Component Ablation</h3>
{htable(["Imbalanced C10-C Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p̄)", "Collapsed"], load_extra_benchmark_rows("stream_imbalanced"))}
{htable(["CIFAR-100-C Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p̄)", "Collapsed"], load_extra_benchmark_rows("baselines_cifar100c"))}
{htable(["CCC Method", "Overall Err (Acc %)", "Last-Cycle Err (Acc %)", "Final H(p̄)", "Collapsed"], load_extra_benchmark_rows("stream_ccc"))}
{htable(["75-Batch Component Ablation", "CIFAR-10-C Acc", "Imbalanced Acc", "CIFAR-100-C Acc", "Runtime Ratio"], [
    ["v1 Baseline (lr=1e-3, γ=0.05, T=250)", "80.99%", "67.67%", "55.53%", "1.0×"],
    ["+ Reliability Gate &amp; EMA (lr=2e-3)", "82.05%", "64.93%", "56.60%", "1.0×"],
    ["+ 2-View Flip Consistency (2 steps)", "83.15%", "64.41%", "58.67%", "3.3×"],
    ["+ Balanced Replay IM &amp; Reset", "81.80%", "73.43%", "57.19%", "2.5×"],
    ["StaBLE-TTA v2 Final (s=1, lr=3e-3, m=4, γ=0.03)", "83.17%", "75.78%", "58.13%", "2.1×"],
])}

<div class="sec-bar">09 &nbsp;&nbsp; Applications &amp; Future Work</div>
<p><strong>Applications:</strong> Autonomous weather-adaptive driving, multi-hospital medical image analysis without source data sharing, industrial defect detection under illumination drift, and lightweight embedded UAV perception (fits 4 GB GPUs).</p>
<p><strong>Future Extensions:</strong> Run multi-GPU ImageNet-C/R/Sketch benchmarks (<code>configs/baselines_imagenetc.yaml</code>), generalise Hessian bounds to Vision Transformer LayerNorm adaptation, meta-tune γ/T_max from entropy velocity, and package into ONNX/TensorRT edge containers.</p>

<div class="sec-bar">10 &nbsp;&nbsp; Conclusion &amp; References</div>
<div class="box">
  <p><strong>Summary &amp; Key Takeaway.</strong> Proved bias-flow collapse thresholds (g<sub>c</sub>, λ<sub>c</sub>, η*) and demonstrated empirically that stopping marginal collapse is not enough to prevent balanced-marginal feature drift or Dirichlet skew failure. <strong>StaBLE-TTA v2</strong> unifies reliability gating, balanced replay IM, BN-EMA 2-view flip prediction, source-anchor trust regions, and horizon resets—achieving <strong>#1 accuracy across all 4 continual benchmarks</strong> (<code>83.09%</code> C10-C, <code>71.14%</code> Imbalanced, <code>59.22%</code> C100-C, <code>87.73%</code> CCC) with 124/124 passing tests.</p>
</div>
<p style="font-size:8.6pt;line-height:1.35">
[1] D. Wang et al. Tent. <em>ICLR</em> 2021. &nbsp; [2] J. Liang et al. SHOT. <em>ICML</em> 2020. &nbsp; [3] S. Niu et al. EATA. <em>ICML</em> 2022. &nbsp; [4] S. Niu et al. SAR. <em>ICLR</em> 2023. &nbsp; [5] Q. Wang et al. CoTTA. <em>CVPR</em> 2022. &nbsp; [6] L. Yuan et al. RoTTA. <em>CVPR</em> 2023. &nbsp; [7] O. Press et al. RDumb. <em>NeurIPS</em> 2023. &nbsp; [8] D. Hendrycks &amp; T. Dietterich. <em>ICLR</em> 2019. &nbsp; [9] Y. Grandvalet &amp; Y. Bengio. <em>NeurIPS</em> 2004. &nbsp; [10] A. Krause et al. RIM. <em>NeurIPS</em> 2010. &nbsp; [11] S. Lim et al. ASR. <em>ICLR</em> 2026. &nbsp; [12] T. Han et al. REM. <em>ICML</em> 2025.
</p>

</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    print("Saved HTML:", out_html)
    browser = _find_browser()
    if compile_pdf and browser is not None:
        with tempfile.TemporaryDirectory() as udir:
            subprocess.run(
                [
                    str(browser),
                    "--headless",
                    "--disable-gpu",
                    f"--user-data-dir={udir}",
                    "--no-first-run",
                    f"--print-to-pdf={out_pdf}",
                    out_html.resolve().as_uri(),
                ],
                check=True,
                timeout=60,
            )
            print("Compiled PDF:", out_pdf)
    return out_docx, out_pdf


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true", help="Skip Edge headless PDF compilation step")
    args = ap.parse_args()
    build_professor_pptx()
    build_report_docx_and_pdf(compile_pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
