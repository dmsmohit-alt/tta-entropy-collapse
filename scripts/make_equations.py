"""Render clean high-DPI mathematical equations via Matplotlib MathText for Word (.docx) & PDF."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]

EQUATIONS = {
    "eq1_decomp": r"$\mathbb{E}_{x}[H(p_{\theta}(\cdot|x))] \;=\; H(\bar{p}) \;-\; I(X; Y_{\theta}), \qquad \bar{p} = \mathbb{E}_{x}[p_{\theta}(\cdot|x)]$",
    "eq2_softmax": r"$p_{k}(x) \;=\; \frac{\exp(z_k)}{\sum_{c=1}^{K}\exp(z_c)}, \qquad z = Wx + b, \qquad H(p) \;=\; -\sum_{k=1}^{K} p_k \log p_k$",
    "eq3_im_obj": r"$J(b) \;=\; \mathbb{E}_{x}[H(p_{\theta}(\cdot|x))] \;-\; \lambda\, H(\bar{p}), \qquad \dot{b} \;=\; -\nabla_{b} J(b)$",
    "eq4_bias_flow": r"$\dot{b}_j \;=\; \mathbb{E}_{x}\left[p_j(\ell_j + H)\right] \;-\; \lambda\,\mathbb{E}_{x}\left[p_j(\log \bar{p}_j - \langle \log \bar{p} \rangle_{p})\right], \qquad \ell_j = \log p_j$",
    "eq5_hessian": r"$\nabla_b^2 J(0) \;=\; \alpha_J \left(I - \frac{1}{K}\mathbf{1}\mathbf{1}^{\top}\right), \qquad \alpha_J \;=\; \alpha_L + \lambda K s^2, \qquad s = \frac{1}{K-1}\mathbb{E}\left[1 - \sum_{k=1}^{K} p_k^2\right]$",
    "eq6_eta_star": r"$\lambda > \lambda_c \;:=\; \max\left(0,\, \frac{-\alpha_L}{K s^2}\right), \qquad 0 < \eta < \eta^{\star} \;:=\; \frac{2}{\alpha_J} \;=\; \frac{2}{\alpha_L + \lambda K s^2}$",
    "eq7_stable_v2": r"$\mathcal{L}_{\mathrm{StaBLE-v2}}(\theta) \;=\; \frac{1}{2}\mathcal{L}_{\mathrm{rel}}(x_t) \;+\; \frac{1}{2}\mathbb{E}_{x_{\mathrm{mem}}}[H(p_\theta)] \;-\; \lambda\, H(\bar{p}_{\mathrm{mem}}) \;+\; \gamma\,\|\theta_{\mathrm{BN}} - \theta_{\mathrm{BN}}^{(0)}\|_2^2$",
    "eq8_reliability": r"$w_i \;=\; \exp\left(-(H(p_i) - e_0)\right)\cdot \mathbf{1}[H(p_i) < e_0], \qquad e_0 = 0.4 \log K, \qquad \theta_{\mathrm{EMA}}^{(t+1)} = \alpha\theta_{\mathrm{EMA}}^{(t)} + (1-\alpha)\theta^{(t+1)}$",
}


def main() -> None:
    out_dir = REPO / "paper" / "figures" / "equations"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "cm"
    for name, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(9.5, 0.72), dpi=280)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.axis("off")
        ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=12.5, color="#1C2833")
        fig.savefig(out_dir / f"{name}.png", transparent=True, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
    print(f"Rendered {len(EQUATIONS)} equation PNGs in {out_dir}")


if __name__ == "__main__":
    main()
