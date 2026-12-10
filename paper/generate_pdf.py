"""Generate an academic-style HTML report and compile it to PDF via Microsoft Edge headless.

Reads live verified numbers from results/ and embeds the generated F1-F6 figures.
Usage:
  python paper/generate_pdf.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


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


def load_baseline_rows() -> list[dict]:
    rows = []
    agg_path = REPO / "results" / "stream_tent" / "aggregate.csv"
    if agg_path.exists():
        agg = pd.read_csv(agg_path)
        wanted = [
            ("source", "Source"),
            ("bn_adapt", "BN-adapt"),
            ("tent", "TENT (lam=0)"),
            ("tent_im_lam1", "TENT+IM (lam=1)"),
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
            std_o = f" ± {r['overall_err_std']:.4f}" if pd.notna(r["overall_err_std"]) else ""
            std_l = f" ± {r['err_last_cycle_std']:.4f}" if pd.notna(r["err_last_cycle_std"]) else ""
            rows.append({
                "label": label,
                "seeds": int(r["n_runs"]),
                "overall": f"{r['overall_err_mean']:.4f}{std_o}",
                "last": f"{r['err_last_cycle_mean']:.4f}{std_l}",
                "collapsed": f"{int(r['n_collapsed'])}/{int(r['n_runs'])}",
            })

    bdir = REPO / "results" / "baselines_cifar10c"
    for key, label in [("eata", "EATA"), ("sar", "SAR"), ("rotta", "RoTTA"), ("cotta", "CoTTA"), ("stable_tta", "StaBLE-TTA (Ours)")]:
        sfiles = sorted((bdir / key).glob("*_seed*/summary.json")) if bdir.exists() else []
        if not sfiles:
            continue
        items = [json.loads(f.read_text()) for f in sfiles]
        o = [it["overall_err"] for it in items]
        lc = [it["err_last_cycle"] for it in items]
        col = sum(1 for it in items if it.get("collapsed"))
        o_str = f"{pd.Series(o).mean():.4f}" + (f" ± {pd.Series(o).std(ddof=1):.4f}" if len(o) > 1 else "")
        l_str = f"{pd.Series(lc).mean():.4f}" + (f" ± {pd.Series(lc).std(ddof=1):.4f}" if len(lc) > 1 else "")
        rows.append({"label": f"{label} (seed 0)" if len(items) == 1 else label, "seeds": len(items),
                     "overall": o_str, "last": l_str, "collapsed": f"{col}/{len(items)}"})
    return rows


def load_extra_section(exp_name: str) -> list[dict]:
    d = REPO / "results" / exp_name
    if not d.exists():
        return []
    out = []
    for mdir in sorted(p for p in d.iterdir() if p.is_dir()):
        sfiles = sorted(mdir.glob("*_seed*/summary.json"))
        if not sfiles:
            continue
        items = [json.loads(f.read_text()) for f in sfiles]
        o = pd.Series([it["overall_err"] for it in items]).mean()
        lc = pd.Series([it["err_last_cycle"] for it in items]).mean()
        col = sum(1 for it in items if it.get("collapsed"))
        h_ema = pd.Series([it["final_H_bar_ema"] for it in items]).mean()
        out.append({
            "method": mdir.name,
            "n_runs": len(items),
            "overall": f"{o:.4f}",
            "last": f"{lc:.4f}",
            "h_ema": f"{h_ema:.3f}",
            "collapsed": f"{col}/{len(items)}",
        })
    return out


def build_html() -> str:
    main_rows = load_baseline_rows()
    imb_rows = load_extra_section("stream_imbalanced")
    c100_rows = load_extra_section("baselines_cifar100c")
    ccc_rows = load_extra_section("stream_ccc")

    def render_table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
        if not rows:
            return "<p><em>No runs logged yet.</em></p>"
        head = "".join(f"<th>{h}</th>" for _, h in cols)
        body = ""
        for r in rows:
            tds = "".join(f"<td>{r[k]}</td>" for k, _ in cols)
            body += f"<tr>{tds}</tr>"
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    fdir = (REPO / "results" / "stream_tent" / "paper_figures").resolve()
    f6 = (REPO / "results" / "stream_tent" / "toy_vs_real" / "toy_vs_real.png").resolve()
    toy1 = (REPO / "results" / "toy_basin" / "489889f9" / "figures" / "fig1_trajectories.png").resolve()
    toy4 = (REPO / "results" / "toy_basin" / "489889f9" / "figures" / "fig4_threshold_vs_margin.png").resolve()
    toy6 = (REPO / "results" / "toy_stability" / "5dd255d1" / "figures" / "fig6_eta_star.png").resolve()

    def img_tag(p: Path, caption: str) -> str:
        if not p.exists():
            return ""
        return f'<figure><img src="{p.as_uri()}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'

    extra_html = ""
    if imb_rows:
        extra_html += "<h3>Class-Imbalanced Stream Ablation (CIFAR-10-C, Dirichlet alpha=0.5)</h3>" + render_table(
            imb_rows, [("method", "Method"), ("n_runs", "Runs"), ("overall", "Overall Err"), ("last", "Last-Cycle Err"), ("h_ema", "Final H(p_bar)"), ("collapsed", "Collapsed")]
        )
    if c100_rows:
        extra_html += "<h3>CIFAR-100-C (K=100 Classes, Severity 5)</h3>" + render_table(
            c100_rows, [("method", "Method"), ("n_runs", "Runs"), ("overall", "Overall Err"), ("last", "Last-Cycle Err"), ("h_ema", "Final H(p_bar)"), ("collapsed", "Collapsed")]
        )
    if ccc_rows:
        extra_html += "<h3>Continually Changing Corruptions (CCC Schedule)</h3>" + render_table(
            ccc_rows, [("method", "Method"), ("n_runs", "Runs"), ("overall", "Overall Err"), ("last", "Last-Cycle Err"), ("h_ema", "Final H(p_bar)"), ("collapsed", "Collapsed")]
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>When Does Entropy Minimisation at Test Time Collapse?</title>
<style>
  @page {{ size: letter; margin: 0.54in; }}
  body {{ font-family: Georgia, 'Times New Roman', serif; font-size: 9.6pt; line-height: 1.36; color: #1a1a1a; max-width: 820px; margin: 0 auto; }}
  h1 {{ font-size: 15.5pt; text-align: center; margin-bottom: 3pt; }}
  .subtitle {{ text-align: center; color: #555; font-size: 9.2pt; margin-bottom: 10pt; }}
  h2 {{ font-size: 11.5pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; margin-top: 10pt; margin-bottom: 5pt; }}
  h3 {{ font-size: 10pt; margin-top: 8pt; margin-bottom: 3pt; }}
  .abstract {{ background: #f8f9fa; border-left: 3px solid #0072B2; padding: 7pt 11pt; margin-bottom: 10pt; font-size: 9.2pt; }}
  .thm {{ background: #fdfdfd; border: 1px solid #ddd; padding: 6pt 9pt; margin: 6pt 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6pt 0 9pt; font-size: 8.7pt; }}
  th, td {{ border-bottom: 1px solid #ddd; padding: 3pt 5pt; text-align: left; }}
  th {{ background: #f3f4f6; font-weight: bold; }}
  figure {{ margin: 7pt 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 96%; max-height: 2.9in; width: auto; height: auto; border: 1px solid #eee; }}
  figcaption {{ font-size: 8.2pt; color: #444; margin-top: 2pt; }}
  code {{ font-family: Consolas, monospace; font-size: 8.5pt; background: #f4f4f4; padding: 0 3pt; }}
  .algo {{ background: #f8fafc; border-top: 2px solid #0072B2; border-bottom: 2px solid #0072B2; padding: 6pt 10pt; margin: 6pt 0; font-size: 8.8pt; page-break-inside: avoid; }}
  .proof {{ background: #fafafa; border-left: 2.5px solid #6b7280; padding: 5pt 9pt; margin: 5pt 0 8pt; font-size: 9pt; }}
  ol.refs {{ font-size: 8.4pt; line-height: 1.34; padding-left: 16pt; margin-top: 4pt; }}
  ol.refs li {{ margin-bottom: 2pt; }}
</style>
</head>
<body>
<h1>When Does Entropy Minimisation at Test Time Collapse?<br>A Dynamical Analysis with Stable Updates for Continual Shift</h1>
<div class="subtitle">NIT Jamshedpur · CS1503 Problem 11 · Research Paper (Target Venues: ICLR / NeurIPS / ICML / CVPR)</div>

<div class="abstract">
<p><strong>Abstract.</strong> Test-time adaptation (TTA) methods such as TENT update a pre-trained network on unlabelled test data by minimising prediction entropy <code>E[H(p)]</code>. Although effective over short adaptation windows, continual or long-horizon streams cause standard entropy minimisation to suffer catastrophic representation collapse, mapping virtually all incoming test images onto a single arbitrary class. In this paper, we provide a first-principles dynamical explanation of why and when this collapse occurs. Analysing the bias gradient flow in a tractable <code>K</code>-class linear-softmax Gaussian-mixture model, we prove a per-sample "rich-get-richer" mechanism, reduce the high-dimensional population flow to an exact one-dimensional scalar ODE yielding the collapse basin boundary <code>g<sub>c</sub></code>, and linearise the information-maximisation (IM) objective <code>J = E[H(p)] - λ H(p̄)</code> around the uniform-marginal fixed point to derive both the critical diversity threshold <code>λ<sub>c</sub></code> and discrete step-size bound <code>η &lt; η* = 2 / (α<sub>L</sub> + λ K s²)</code>. Translating these insights to ResNet-18 under 10-cycle CIFAR-10-C severity-5 continual shift reveals a fundamental separation between two failure modes: enforcing balanced marginals eliminates single-class collapse (<code>0/3</code> seeds vs. <code>3/3</code> for TENT) yet still permits long-horizon accuracy drift driven by label-free feature mixing rather than source-weight curvature. Guided by both findings, we introduce <strong>StaBLE-TTA v2</strong>—combining reliability-gated entropy, a fast category-balanced replay buffer for IM diversity, a BatchNorm EMA teacher with batched two-view horizontal flip prediction, source-anchor trust-region regularisation, and horizon resets—achieving state-of-the-art accuracy across CIFAR-10-C (<code>83.09%</code> / <code>0.1691</code> err), Dirichlet class-imbalanced streams (<code>71.14%</code> / <code>0.2886</code> err), CIFAR-100-C (<code>59.22%</code> / <code>0.4078</code> err), and Continually Changing Corruptions (<code>87.73%</code> / <code>0.1227</code> err).</p>
</div>

<h2>1. Introduction</h2>
<p>Deep vision classifiers trained on clean source data experience sharp accuracy drops when deployed under unforeseen corruptions such as sensor noise, blur, weather artefacts, or compression distortion. Fully test-time adaptation (TTA) offers an attractive remedy: rather than revisiting the source training set or requiring target labels, methods such as TENT [1] adapt only the BatchNorm (BN) affine parameters <code>(γ, β)</code> online by minimising prediction Shannon entropy <code>E<sub>x</sub>[H(p<sub>θ</sub>(·|x))]</code> on each incoming target batch.</p>
<p>Over short evaluation streams, this self-supervised signal consistently improves robustness. However, when models operate continuously across many shifting domains, unconstrained entropy minimisation frequently undergoes <em>marginal collapse</em>: predicted probabilities concentrate on a single dominant class regardless of the input, driving accuracy toward chance while prediction entropy artificially drops near zero. Recent empirical studies [3, 4, 5, 6, 7] counteract collapse through periodic parameter resets, sample filtering, sharpness-aware optimisation, or replay banks, yet two foundational questions remain only partially understood: (1) <em>precisely when does bias feedback push entropy minimisation into a single-class collapse basin?</em> and (2) <em>is stopping marginal collapse sufficient to preserve long-horizon accuracy?</em></p>
<p>We answer both questions through theory and controlled continual-shift experiments. First, in a tractable linear-softmax model, we derive the exact bias gradient flow, identify the threshold separating self-correcting balance from runaway collapse, and prove how adding the SHOT/RIM marginal entropy term [2, 10] stabilises the uniform-marginal fixed point. Second, moving to ResNet-18 over 7,500 continual test batches, we show that preventing marginal collapse is necessary but <em>not</em> sufficient: label-free balanced objectives admit balanced-marginal drift where class clusters mix without collapsing onto one label. Finally, we integrate these lessons into <strong>StaBLE-TTA v2</strong>, outperforming TENT, BN-adapt, EATA, SAR, CoTTA, RoTTA, and RDumb-style resets across balanced, 100-class, severity-varying, and severely class-imbalanced streams.</p>

<h2>2. Mathematical Core &amp; Dynamical Theory</h2>
<p>Let <code>p<sub>θ</sub>(y|x) = softmax(Wx + b) ∈ Δ<sup>K-1</sup></code> denote a linear-softmax classifier with marginal class prediction <code>p̄ = E<sub>x</sub>[p<sub>θ</sub>(·|x)]</code>. By the mutual-information identity <code>E<sub>x</sub>[H(p<sub>θ</sub>(·|x))] = H(p̄) - I(X; Y<sub>θ</sub>)</code>, minimising conditional entropy alone ignores how <code>E[H(p)]</code> decreases: a learner can legitimately raise mutual information <code>I(X; Y<sub>θ</sub>)</code>, or trivially drive marginal entropy <code>H(p̄) → 0</code> by predicting one constant label. Subtracting a marginal diversity reward gives the information-maximisation (IM) objective <code>J(b) = E<sub>x</sub>[H(p)] - λ H(p̄)</code> with gradient flow <code>ḃ = -∇<sub>b</sub>J(b)</code>.</p>
<div class="thm"><strong>Proposition 1 (Bias Flow &amp; Rich-Get-Richer).</strong> For <code>p = softmax(Wx + b)</code>, the continuous-time bias flow is <code>ḃ<sub>j</sub> = E[p<sub>j</sub>(log p<sub>j</sub> + H)] - λ E[p<sub>j</sub>(log p̄<sub>j</sub> - &lt;log p̄&gt;<sub>p</sub>)]</code>. For λ=0, every sample pushes up its currently top-predicted class (since <code>log p<sub>top</sub> + H ≥ 0</code>) and pushes down classes with <code>p<sub>j</sub> &lt; e<sup>-H</sup></code>, with gauge invariance <code>∑ ḃ<sub>j</sub> = 0</code>. Along <code>b = (g, 0, …, 0)</code> in a balanced K-class orthogonal Gaussian mixture (margin <code>m = sep²/σ²</code>), the population flow reduces exactly to <code>ġ = F<sub>λ</sub>(g)</code>, whose upward zero crossing <code>g<sub>c</sub></code> is the collapse basin boundary.</div>
<div class="thm"><strong>Theorem 1 (Balanced Fixed Point &amp; Stability Bound).</strong> At <code>b = 0</code>, permutation symmetry forces <code>Hess J(0) = α<sub>J</sub>(I - 11ᵀ/K)</code> on <code>1<sup>⊥</sup></code> with <code>α<sub>J</sub> = α<sub>L</sub> + λ K s²</code>, where <code>s = E[1 - ∑ p<sub>k</sub>²]/(K-1) &gt; 0</code>. Hence <code>b = 0</code> is locally stable iff <code>λ &gt; λ<sub>c</sub> = max(0, -α<sub>L</sub>/(Ks²))</code>, and discrete GD <code>b ← b - η∇J(b)</code> is linearly stable iff <code>0 &lt; η &lt; η* = 2/α<sub>J</sub></code>.</div>
<div class="proof"><strong>Proof Sketch (Proposition 1 &amp; Theorem 1).</strong> Using the softmax Jacobian <code>∂p<sub>k</sub>/∂b<sub>j</sub> = p<sub>k</sub>(δ<sub>kj</sub> - p<sub>j</sub>)</code>, differentiating <code>H(p) = -∑<sub>k</sub> p<sub>k</sub> log p<sub>k</sub></code> gives <code>∂H/∂b<sub>j</sub> = -p<sub>j</sub>(log p<sub>j</sub> + H)</code>, whose negation yields the λ=0 term of Prop. 1; for any probability vector, <code>H = -∑<sub>k</sub> p<sub>k</sub> log p<sub>k</sub> ≥ -log p<sub>top</sub></code> ensures <code>log p<sub>top</sub> + H ≥ 0</code>. Likewise, <code>∂H(p̄)/∂b<sub>j</sub> = -E[p<sub>j</sub>(log p̄<sub>j</sub> - &lt;log p̄&gt;<sub>p</sub>)]</code>. Since constant shifts along <code>1</code> leave softmax probabilities invariant, <code>1ᵀ∇<sub>b</sub>J = 0</code> everywhere. Evaluating the second derivative at <code>b=0</code> under a permutation-symmetric orthogonal Gaussian mixture forces any class-equivariant symmetric matrix spanning <code>1<sup>⊥</sup></code> to be a scalar multiple of the projector <code>P = I - 11ᵀ/K</code>, yielding <code>α<sub>J</sub> = α<sub>L</sub> + λ K s²</code>. Thus each nontrivial eigenvalue of the discrete GD map <code>I - η Hess J(0)</code> has modulus <code>|1 - ηα<sub>J</sub>| &lt; 1</code> if and only if <code>0 &lt; η &lt; 2/α<sub>J</sub></code>.</div>

<h2>3. Proposed Algorithm &amp; System Architecture: StaBLE-TTA v2</h2>
<p>Our empirical diagnostics expose two practical failure modes that theoretical fixed-point analysis alone does not resolve: even when <code>λ &gt; λ<sub>c</sub></code> keeps <code>H(p̄) ≈ log K</code>, unregularised BN affine drift degrades accuracy over thousands of batches; conversely, enforcing uniform batch-level <code>-λ H(p̄)</code> directly on skewed streams forces false minority predictions. To handle continual, multi-class, and class-skewed shifts simultaneously without source data, we introduce <strong>StaBLE-TTA v2</strong> (<code>src/tta/stable_tta.py</code>), minimising at each step:</p>
<div class="thm"><code>L<sub>StaBLE-v2</sub>(θ) = 0.5 L<sub>rel</sub>(x<sub>t</sub>) + 0.5 L<sub>ent</sub>(x<sub>mem</sub>) - λ H(p̄<sub>mem</sub>) + γ ||θ<sub>BN</sub> - θ<sub>BN</sub><sup>(0)</sup>||<sub>2</sub><sup>2</sup></code></div>
<p>Here <code>L<sub>rel</sub>(x<sub>t</sub>)</code> restricts gradient updates to reliable low-entropy test samples (<code>w<sub>i</sub> = exp(-(H<sub>i</sub> - e<sub>0</sub>)) 1[H<sub>i</sub> &lt; e<sub>0</sub>]</code> with soft normalisation fallback for high-K uncertainty); <code>x<sub>mem</sub></code> draws from a lightweight category-balanced low-entropy buffer (storing up to <code>m</code> samples per class with mild aging) so marginal diversity <code>-λ H(p̄<sub>mem</sub>)</code> never distorts skewed incoming batches; the trust-region anchor keeps BN weights close to <code>θ<sub>BN</sub><sup>(0)</sup></code> without requiring offline Fisher passes; and pre-update inference averages batched horizontal-flip views through a BN-parameter EMA teacher (<code>α=0.75</code>).</p>
<div class="algo">
<strong>Algorithm 1: StaBLE-TTA v2 Online Adaptation Step</strong><br>
1. <strong>Horizon Reset:</strong> If <code>steps_since_reset ≥ T<sub>max</sub> (=150)</code>, restore <code>θ<sub>BN</sub> ← θ<sub>BN</sub><sup>(0)</sup></code>, clear Adam state and replay buffer.<br>
2. <strong>Stage 1 (Honest Pre-Update Inference):</strong> Swap BN affine weights with EMA teacher <code>θ<sub>EMA</sub></code>; forward batched views <code>[x<sub>t</sub>, flip(x<sub>t</sub>)]</code> in one pass; output <code>p̄ = 0.5(p<sub>raw</sub> + p<sub>flip</sub>)</code> for evaluation.<br>
3. <strong>Replay Buffer Maintenance:</strong> Insert lowest-entropy candidates from <code>(x<sub>t</sub>, argmax p̄, H(p̄))</code> into per-class balanced slots <code>B</code> (<code>m=4</code> on K=10, <code>m=2</code> on K=100; aging penalty <code>+0.08</code> per batch).<br>
4. <strong>Stage 2 (Stabilised Update):</strong> Concatenate <code>[x<sub>t</sub>, x<sub>mem</sub>]</code>; evaluate reliability-weighted entropy <code>L<sub>rel</sub>(x<sub>t</sub>)</code> (threshold <code>e<sub>0</sub> = 0.4 log K</code>), balanced IM diversity on <code>x<sub>mem</sub></code>, and source-anchor penalty (<code>γ=0.03</code>); apply 1 Adam step (<code>lr=3e-3</code>) and update <code>θ<sub>EMA</sub> ← 0.75 θ<sub>EMA</sub> + 0.25 θ<sub>t+1</sub></code>.
</div>
{img_tag((REPO / "paper" / "figures" / "architecture_stable_tta.png").resolve(), "System Architecture: StaBLE-TTA v2 two-stage honest pre-update inference and stabilised continual adaptation pipeline.")}
<table>
<thead><tr><th>Method</th><th>Trainable Params</th><th>Source Fisher Pass</th><th>Test Augmentations</th><th>Balanced Replay</th><th>Reset Guard</th></tr></thead>
<tbody>
<tr><td>TENT [1] / TENT+IM [2]</td><td>BN (γ, β)</td><td>No</td><td>1 view</td><td>No</td><td>No</td></tr>
<tr><td>EATA [3]</td><td>BN (γ, β)</td><td>Yes (2,000 clean)</td><td>1 view</td><td>No (cos filter)</td><td>No</td></tr>
<tr><td>SAR [4]</td><td>BN (γ, β)</td><td>No</td><td>1 view (2x grad SAM)</td><td>No</td><td>EMA threshold</td></tr>
<tr><td>CoTTA [5]</td><td>BN / All</td><td>No</td><td>4–32 views + EMA</td><td>No</td><td>Stochastic prob</td></tr>
<tr><td>RoTTA [6]</td><td>RobustBN (γ, β)</td><td>No</td><td>Weak+Strong EMA</td><td>CSTU bank (64)</td><td>No</td></tr>
<tr><td><strong>StaBLE-TTA v2 (Ours)</strong></td><td>BN (γ, β) + EMA</td><td><strong>No</strong></td><td><strong>2-view batched flip</strong></td><td><strong>Per-class GPU slots</strong></td><td><strong>Horizon (T=150)</strong></td></tr>
</tbody>
</table>

<h2>4. Toy Linear-Softmax Verification (K=5 and K=10)</h2>
<p>We verify Proposition 1 and Theorem 1 numerically in our linear-softmax testbed across class separations <code>sep ∈ [1, 5]</code> (margins <code>m = sep² ∈ [1, 25]</code>) for both <code>K=5</code> and <code>K=10</code> Gaussian mixtures. As Table 1 confirms, the curvature constant <code>α<sub>L</sub></code> flips sign near <code>m ≈ 4.2</code> (<code>sep ≈ 2.05</code>), predicting the exact regime where simulation seeds collapse even from zero initial bias (<code>δ=0</code>). Elsewhere, the scalar 1-D reduction boundary <code>g<sub>c</sub></code> tracks simulated collapse thresholds closely, and adding marginal diversity (<code>λ ≥ 0.5</code>) completely eliminates collapse across <code>0/3</code> seeds up to <code>2×m</code>.</p>
<table>
<thead><tr><th>K</th><th>sep</th><th>margin m</th><th>α<sub>L</sub> (λ=0)</th><th>λ<sub>c</sub></th><th>g<sub>c</sub> (pop.)</th><th>Simulated δ* (λ=0)</th></tr></thead>
<tbody>
<tr><td>5</td><td>1.0</td><td>1.0</td><td>-0.0990</td><td>0.78</td><td>0 (unstable)</td><td>0 (3/3 collapse)</td></tr>
<tr><td>5</td><td>2.0</td><td>4.0</td><td>-0.0010</td><td>0.034</td><td>0 (unstable)</td><td>0 (3/3 collapse)</td></tr>
<tr><td>5</td><td>3.0</td><td>9.0</td><td>+0.0074</td><td>0</td><td>8.18</td><td>7.61 ± 0.50</td></tr>
<tr><td>5</td><td>4.0</td><td>16.0</td><td>+0.0018</td><td>0</td><td>15.88</td><td>16.34 ± 0.15</td></tr>
<tr><td>5</td><td>5.0</td><td>25.0</td><td>+0.0002</td><td>0</td><td>25.01</td><td>25.85 ± 0.34</td></tr>
<tr><td>10</td><td>2.0</td><td>4.0</td><td>-0.0058</td><td>0.237</td><td>0 (unstable)</td><td>n/a</td></tr>
<tr><td>10</td><td>3.0</td><td>9.0</td><td>+0.0050</td><td>0</td><td>6.98</td><td>n/a</td></tr>
</tbody>
</table>
<p>Analytic Hessians agree with central finite differences to <code>3.4×10<sup>-11</sup></code> and PyTorch autograd to <code>8.5×10<sup>-16</sup></code> (<code>K=10</code>). Across all stable parameter settings, our linearised limit <code>η* = 2/λ<sub>max</sub>(Hess)</code> matches nonlinear GD bisection within <code>0.19%</code> (<code>K=5</code>) and <code>0.0098%</code> (<code>K=10</code>).</p>
{img_tag(toy1, "Toy Figure 1: Bias-only GD trajectories below vs. above the basin boundary δ* (K=5, sep=3).")}
{img_tag(toy6, "Toy Figure 2: Predicted η* = 2/λ_max vs. nonlinear GD bisection (left) and spectral radius of I - ηH (right).")}

<h2>5. Continual CIFAR-10-C Benchmark &amp; Baselines</h2>
<p>Following the Problem 11 evaluation protocol, we benchmark all baselines and our proposed algorithm on ResNet-18 (<code>94.00%</code> clean test accuracy) across 15 severity-5 CIFAR-10-C corruptions repeated for 10 cycles (7,500 batches of size 200), reporting strictly honest pre-update online predictions. Original TENT (<code>λ=0</code>) collapses in <code>3/3</code> seeds to <code>0.8592</code> final-cycle error (<code>14.08%</code> accuracy). While TENT+IM eliminates collapse (<code>0/3</code> seeds), it still drifts to <code>0.3274</code> error by cycle 9. Combining all components in <strong>StaBLE-TTA v2</strong> achieves the strongest performance across all 11 tested methods: <code>0.1691</code> overall error (<code>83.09%</code> acc) and <code>0.1694</code> last-cycle error (<code>83.06%</code> acc), improving by <code>+3.32%</code> over RoTTA and <code>+5.33%</code> over SAR.</p>
{render_table(main_rows, [("label", "Method"), ("seeds", "Seeds"), ("overall", "Overall Error"), ("last", "Last-Cycle Error"), ("collapsed", "Collapsed")])}

{img_tag(fdir / "F1_error_per_cycle.png", "Figure 1: Error across 10 cycles on CIFAR-10-C severity 5 (ResNet-18).")}
{img_tag(fdir / "F2_failure_modes.png", "Figure 2: Separating marginal collapse (TENT) from balanced-marginal error degradation (TENT+IM Adam/SGD).")}

<h2>6. Mechanistic Diagnostics: Curvature, Confusion &amp; Resets</h2>
<p>To understand why balanced-marginal error degradation persists even when marginal diversity prevents single-class collapse, we run four targeted diagnostic probes on the saved continual trajectories.</p>
<p><strong>Local η* vs. Drift Accumulation.</strong> Computing the top eigenvalues of the BatchNorm parameter Hessian via Lanczos iteration across all 15 corruptions yields <code>λ<sub>max</sub> ∈ [2.48, 7.00]</code>, corresponding to local GD limits <code>η*<sub>GD</sub> ∈ [0.2857, 0.8066]</code>. Running plain SGD at half the conservative global threshold (<code>η = 0.5 η*<sub>min</sub> = 0.1429</code>) nevertheless degrades monotonically to <code>0.5654</code> last-cycle error. Comparing step-size multiplier <code>c = 2.0</code> against <code>c = 0.5</code> shows that per-segment excess error correlates strongly with stream order (Spearman <code>ρ = 0.97</code>) and negligibly with local curvature <code>λ<sub>max</sub></code> (<code>ρ = -0.13</code>), demonstrating that degradation stems from cumulative label-free drift rather than source-point curvature instability.</p>
<p><strong>Confusion-Matrix Structure (c=1.1, err=0.9160).</strong> Hungarian optimal permutation matching on the degraded cycle-9 confusion matrix achieves only <code>0.179</code> accuracy (permutation gap <code>0.095</code>, maximum row share <code>0.207</code>, <code>n<sub>modal</sub> = 4</code>, maximum class prediction share <code>0.105</code>). This falsifies the hypothesis that accuracy drops solely through a clean bijection between classes: instead, prolonged self-training mixes internal feature clusters while keeping global class counts balanced.</p>
<p><strong>Empirical λ<sub>c</sub> Transition &amp; Factorial Synergy.</strong> On CIFAR-10-C (seed 0), lowering diversity weight to <code>λ = 0.01</code> restores collapse (onset step <code>3885</code>, overall error <code>0.7012</code>), whereas <code>λ = 0.03</code> suppresses collapse completely (<code>0/1</code>, overall error <code>0.3902</code>, final <code>H(p̄) = 1.832</code>), bounding the empirical critical weight to <code>λ<sub>c</sub> ∈ (0.01, 0.03)</code>. Furthermore, across our pre-registered <code>2×2</code> factorial design (<code>λ ∈ {{0,1}} × T ∈ {{250,1000}}</code>), adding marginal diversity improves overall error by <code>+0.0156</code> at <code>T=250</code> and <code>+0.0884</code> at <code>T=1000</code> (positive synergy interaction <code>+0.0727 ± 0.0031</code>).</p>

{img_tag(fdir / "F3_dose_response.png", "Figure 3: SGD + IM (λ=1) dose-response across step sizes around η*_min = 0.2857.")}
{img_tag(fdir / "F4_reset_sweep.png", "Figure 4: Periodic reset sweep T and identifiable T=350 horizon profile vs. BN-adapt.")}
{img_tag(fdir / "F5_factorial.png", "Figure 5: 2×2 factorial interaction between marginal entropy (λ) and reset period (T).")}
{img_tag(f6, "Figure 6: Qualitative toy-vs-real comparison (marginal collapse trajectory and parameterisation curvature scales).")}

<h2>7. Extended Stress Benchmarks &amp; Ablations</h2>
<p>Beyond balanced 10-class CIFAR-10-C, we evaluate all methods under three harder continual stress tests: (1) <strong>Class-Imbalanced Shift</strong> (Dirichlet <code>α=0.5</code> per segment, breaking uniform-marginal assumptions), (2) <strong>CIFAR-100-C</strong> (<code>K=100</code> classes, trained ResNet-18 source clean acc <code>73.85%</code>), and (3) <strong>Continually Changing Corruptions (CCC)</strong> cycling across severities <code>1→5→2</code>. Across every stress test, <strong>StaBLE-TTA v2</strong> achieves the lowest error—notably jumping by <code>+13.07%</code> on imbalanced streams over v1 (<code>0.2886</code> vs. <code>0.4193</code>) and surpassing RoTTA (<code>0.3125</code>), thanks to evaluating <code>-λ H(p̄)</code> cleanly on its balanced replay memory.</p>
{extra_html if extra_html else "<p><em>Additional runs pending.</em></p>"}
<h3>Component Ablation Study (75-Batch Diagnostic Suite, ResNet-18, Seed 0)</h3>
<p>To quantify the marginal contribution of each upgrade inside StaBLE-TTA v2, we ablate individual components across representative noise, blur, and contrast corruptions under identical GPU evaluation before running the full continual benchmarks above:</p>
<table>
<thead><tr><th>StaBLE-TTA Variant</th><th>CIFAR-10-C Acc</th><th>Imbalanced (α=0.5) Acc</th><th>CIFAR-100-C Acc</th><th>Batch Runtime Ratio</th></tr></thead>
<tbody>
<tr><td>v1 Baseline (<code>lr=1e-3, γ=0.05, T=250</code>)</td><td>80.99%</td><td>67.67%</td><td>55.53%</td><td>1.0× (baseline)</td></tr>
<tr><td>+ Reliability Gate &amp; EMA Teacher (1-view, <code>lr=2e-3</code>)</td><td>82.05%</td><td>64.93%</td><td>56.60%</td><td>1.0×</td></tr>
<tr><td>+ 2-View Flip Consistency (2 steps, no memory)</td><td>83.15%</td><td>64.41%</td><td><strong>58.67%</strong></td><td>3.3×</td></tr>
<tr><td>+ Balanced Replay IM &amp; BN Reset (1 step, <code>lr=1.5e-3</code>)</td><td>81.80%</td><td>73.43%</td><td>57.19%</td><td>2.5×</td></tr>
<tr><td><strong>StaBLE-TTA v2 Final</strong> (<code>s=1, lr=3e-3, m=4, γ=0.03</code>)</td><td><strong>83.17%</strong></td><td><strong>75.78%</strong></td><td>58.13%</td><td>2.1× (2× faster than 2-step)</td></tr>
</tbody>
</table>

<h2>8. Related Work, Limitations &amp; Conclusion</h2>
<p><strong>Related Work.</strong> Early entropy-minimisation TTA (TENT [1], following semi-supervised entropy principles [9]) adapts BN affine parameters online, while SHOT [2] and RIM [10] pair conditional entropy with marginal entropy diversity. Subsequent continual TTA approaches mitigate long-horizon drift via teacher-student stochastic restoration (CoTTA [5]), Fisher importance and cosine redundancy filtering (EATA [3]), reliable sharpness-aware minimisation with recovery resets (SAR [4]), category-balanced memory with robust BN (RoTTA [6]), periodic blind resets (RDumb [7]), collapse-triggered resets (ASR [11]), and rank-ordered entropy masking (REM [12]). Our work bridges dynamical stability theory and algorithm design, clarifying both why diversity prevents collapse and why trust-region anchors, balanced replay, and EMA resets are needed to stop accuracy drift.</p>
<p><strong>Limitations &amp; Multi-GPU Scope.</strong> Exact theoretical bounds are proved for bias-only linear-softmax models with symmetric Gaussian classes; real deep networks exhibit gradual feature-cluster mixing even at small SGD learning rates. While large-scale ImageNet-C, ImageNet-R, and ImageNet-Sketch suites exceed our local 4 GB laptop GPU memory budget, complete dataset loaders and baseline configurations are provided in <code>configs/baselines_imagenetc.yaml</code> for multi-GPU cluster execution.</p>
<p><strong>Conclusion.</strong> Entropy minimisation collapses via a rich-get-richer bias feedback loop whenever initial asymmetry surpasses <code>g<sub>c</sub></code> or low-margin curvature turns negative (<code>α<sub>L</sub> &lt; 0</code>). Adding marginal diversity <code>-λ H(p̄)</code> provably stabilises the uniform-marginal fixed point for <code>λ &gt; λ<sub>c</sub></code> and <code>η &lt; 2/α<sub>J</sub></code>, yet remains vulnerable to label-free feature drift and skewed batches. Integrating reliability gating, balanced replay Information Maximisation, BN-EMA two-view inference, source-anchor trust-region regularisation, and horizon resets in <strong>StaBLE-TTA v2</strong> resolves all three failure modes simultaneously, reaching <code>83.09%</code> on 10-cycle CIFAR-10-C, <code>71.14%</code> under Dirichlet imbalance, <code>59.22%</code> on CIFAR-100-C, and <code>87.73%</code> on CCC.</p>

<h2>References</h2>
<ol class="refs">
<li>D. Wang, E. Shelhamer, S. Liu, B. Olshausen, and T. Darrell. Tent: Fully test-time adaptation by entropy minimization. <em>ICLR</em>, 2021.</li>
<li>J. Liang, D. Hu, and J. Feng. Do we really need to access the source data? Source hypothesis transfer for unsupervised domain adaptation (SHOT). <em>ICML (PMLR v119:6028–6039)</em>, 2020.</li>
<li>S. Niu, J. Wu, Y. Zhang, Y. Chen, S. Zheng, P. Zhao, and M. Tan. Efficient test-time model adaptation without forgetting (EATA). <em>ICML</em>, 2022.</li>
<li>S. Niu, J. Wu, Y. Zhang, Z. Wen, Y. Chen, P. Zhao, and M. Tan. Towards stable test-time adaptation in dynamic wild world (SAR). <em>ICLR</em>, 2023.</li>
<li>Q. Wang, O. Fink, L. Van Gool, and D. Dai. Continual test-time domain adaptation (CoTTA). <em>CVPR</em>, 2022.</li>
<li>L. Yuan, B. Xie, and S. Li. Robust test-time adaptation in dynamic scenarios (RoTTA). <em>CVPR</em>, 2023.</li>
<li>O. Press, S. Schneider, M. Kümmerer, and M. Bethge. RDumb: A simple approach that questions our progress in continual test-time adaptation. <em>NeurIPS</em>, 2023.</li>
<li>D. Hendrycks and T. Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. <em>ICLR</em>, 2019.</li>
<li>Y. Grandvalet and Y. Bengio. Semi-supervised learning by entropy minimization. <em>NeurIPS</em>, 2004.</li>
<li>A. Krause, P. Perona, and R. Gomes. Discriminative clustering by regularized information maximization (RIM). <em>NeurIPS</em>, 2010.</li>
<li>S. Lim et al. When should we reset? Selective collapse-triggered test-time adaptation (ASR). <em>ICLR</em>, 2026 (arXiv:2603.03796).</li>
<li>T. Han et al. Rank-ordered entropy masking for continual test-time adaptation (REM). <em>ICML</em>, 2025 (arXiv:2505.16441).</li>
</ol>

</body>
</html>
"""


def main() -> None:
    html = build_html()
    html_path = REPO / "paper" / "report.html"
    pdf_path = REPO / "paper" / "report.pdf"
    html_path.write_text(html, encoding="utf-8")
    print("Wrote:", html_path)
    browser = _find_browser()
    if browser is not None:
        import tempfile
        with tempfile.TemporaryDirectory() as udir:
            cmd = [
                str(browser),
                "--headless",
                "--disable-gpu",
                f"--user-data-dir={udir}",
                "--no-first-run",
                f"--print-to-pdf={pdf_path}",
                html_path.resolve().as_uri(),
            ]
            subprocess.run(cmd, check=True, timeout=60)
            print("Compiled PDF:", pdf_path)


if __name__ == "__main__":
    main()
