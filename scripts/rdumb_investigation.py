"""Scientifically controlled investigation comparing RDumb (Press et al., NeurIPS 2023)
against our dynamical-analysis findings and StaBLE-TTA (no flip-TTA asymmetry).

Key hypotheses tested without forcing outcomes:
  1. exp1_balanced: Strict apples-to-apples on CIFAR-10-C severity 5 (batch_size=64,
     RDumb's exact batch size, fp32, NO flip augmentation on any method):
       - source, bn_adapt
       - tent_rdumb_sgd (SGD lr=2.5e-4, mom=0.9) vs tent_adam (Adam lr=1e-3)
       - eta_noreset (official ETA, SGD lr=2.5e-4, mom=0.9, e_margin=0.4*ln(10))
       - rdumb_T1000 (exact official RDumb adapted to K=10)
       - rdumb_T1000_ln1000 (exact hardcoded e_margin=0.4*ln(1000) from oripress/CCC)
       - rdumb_T250 (shorter reset period T=250)
       - rdumb_im_T1000 (ETA + marginal entropy -lam*H(p_bar) + Reset T=1000, same SGD)
       - rdumb_im_noreset (ETA + marginal entropy -lam*H(p_bar), no reset, same SGD)
       - rdumb_adam_T1000 (tests paper Sec. 3 Adam claim vs code SGD)
       - eata_stream_fisher (EATA with stream-computed Fisher per RDumb Appendix D)
       - stable_tta_noflip (StaBLE-TTA v2 config with use_flip=False for strict fairness)
  2. exp2_imbalanced: Dirichlet alpha=0.5 class-imbalanced continual stream (batch_size=64).
     Tests RDumb's hidden i.i.d.-balanced assumption, naive batch IM's expected failure
     under class skew, and balanced-replay IM (StaBLE-TTA no-flip).
  3. exp3_appendix_f: Longer-horizon check of RDumb Appendix F ("Tent does not collapse
     on CIFAR-10-C") comparing Tent(SGD lr=2.5e-4 mom=0.9) vs Tent(Adam lr=1e-3) vs
     ETA(no reset) vs ETA+IM(no reset), tracking BN weight norms & drift L2.
  4. exp4_ccc_smooth: Smooth CCC-style severity cycling (1->2->3->4->5->4->3->2) at
     batch_size=64 with strict apples-to-apples methods (no flip augmentation).

Usage:
  python scripts/rdumb_investigation.py --exp exp1_balanced --steps 3000 --seed 0
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.cifar10c import CORRUPTIONS_15
from src.data.stream import StreamSpec, iter_stream
from src.data.tensors import to_tensor
from src.metrics.collapse import CollapseDetector, EmaMarginal, batch_metrics
from src.metrics.entropy import entropy_from_logits, marginal_entropy_from_logits
from src.models.bn import collect_bn_params, configure_model_for_tta
from src.models.loader import load_source_model
from src.tta import BNAdapt, Source, StaBLETTA, TTAMethod
from src.tta.eata import EATA, compute_bn_fisher
from src.tta.tent import Tent, make_optimizer
from src.utils.seeding import seed_everything


class RDumbOfficial(TTAMethod):
    """Exact port of oripress/CCC/models/rdumb.py with configurable options for ablations.

    Returns PRE-UPDATE logits (honest online evaluation, matching src/tta/base.py).
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 2.5e-4,
        optimizer: str = "sgd",
        momentum: float = 0.9,
        reset_every: int | None = 1000,
        e_margin: float | None = None,
        d_margin: float = 0.05,
        im_lam: float = 0.0,
        use_filter: bool = True,
        name: str = "rdumb",
    ) -> None:
        super().__init__(configure_model_for_tta(model))
        self.name = name
        self.params, self.param_names = collect_bn_params(self.model)
        self.optimizer = make_optimizer(self.params, optimizer, lr, (0.9, 0.999), 0.0, momentum)
        self.reset_every = int(reset_every) if reset_every else None
        self.e_margin = e_margin  # None -> 0.4 * ln(K)
        self.d_margin = float(d_margin)
        self.im_lam = float(im_lam)
        self.use_filter = bool(use_filter)

        self._model_state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt_state0 = copy.deepcopy(self.optimizer.state_dict())
        self._params0 = [p.detach().clone() for p in self.params]
        self.current_model_probs: Tensor | None = None
        self.total_steps = 0
        self.n_resets = 0
        self.last_kept_1 = 0
        self.last_kept_2 = 0

    @torch.no_grad()
    def _update_probs(self, new_probs: Tensor) -> Tensor | None:
        if new_probs.shape[0] == 0:
            return self.current_model_probs
        mean_p = new_probs.mean(0).detach()
        if self.current_model_probs is None:
            return mean_p
        return 0.9 * self.current_model_probs + 0.1 * mean_p

    def bn_norms(self) -> tuple[float, float]:
        w_sq = sum(float((p.detach() ** 2).sum().item()) for p in self.params)
        d_sq = sum(float(((p.detach() - p0) ** 2).sum().item()) for p, p0 in zip(self.params, self._params0))
        return math.sqrt(w_sq), math.sqrt(d_sq)

    def forward(self, x: Tensor) -> Tensor:
        # Match official RDumb: reset before step t when t > 0 and t % T == 0
        if self.reset_every is not None and self.total_steps > 0 and self.total_steps % self.reset_every == 0:
            self.reset()
            self.n_resets += 1

        logits = self.model(x)
        first = logits.detach()
        k = logits.shape[1]
        ent = entropy_from_logits(logits)

        loss_terms: list[Tensor] = []
        if self.use_filter:
            e_margin = self.e_margin if self.e_margin is not None else 0.4 * math.log(k)
            keep1 = ent < e_margin
            self.last_kept_1 = int(keep1.sum().item())
            if keep1.any():
                ent1 = ent[keep1]
                probs1 = torch.softmax(logits[keep1].detach(), dim=-1)
                if self.current_model_probs is not None:
                    cos_sim = F.cosine_similarity(self.current_model_probs.unsqueeze(0), probs1, dim=1)
                    keep2 = torch.abs(cos_sim) < self.d_margin
                    ent2 = ent1[keep2]
                    probs2 = probs1[keep2]
                else:
                    ent2 = ent1
                    probs2 = probs1
                self.last_kept_2 = int(ent2.shape[0])
                self.current_model_probs = self._update_probs(probs2)
                if ent2.shape[0] > 0:
                    coeff = 1.0 / torch.exp(ent2.detach() - e_margin)
                    loss_terms.append((ent2 * coeff).mean())
            else:
                self.last_kept_2 = 0
        else:
            self.last_kept_1 = logits.shape[0]
            self.last_kept_2 = logits.shape[0]
            loss_terms.append(ent.mean())

        if self.im_lam != 0.0:
            loss_terms.append(-self.im_lam * marginal_entropy_from_logits(logits))

        if loss_terms:
            loss = loss_terms[0]
            for t in loss_terms[1:]:
                loss = loss + t
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

        self.total_steps += 1
        return first

    def reset(self) -> None:
        self.model.load_state_dict(self._model_state0)
        self.optimizer.load_state_dict(copy.deepcopy(self._opt_state0))
        self.current_model_probs = None


def _bn_norms_generic(tta: TTAMethod, params0: list[Tensor]) -> tuple[float, float]:
    params = [p for p in tta.model.parameters() if p.requires_grad]
    if not params or not params0:
        return 0.0, 0.0
    w_sq = sum(float((p.detach() ** 2).sum().item()) for p in params)
    d_sq = sum(float(((p.detach() - p0) ** 2).sum().item()) for p, p0 in zip(params, params0))
    return math.sqrt(w_sq), math.sqrt(d_sq)


def load_clean_train_fisher_batches(batch_size: int, n_samples: int = 2000, device: torch.device = torch.device("cpu")) -> list[Tensor]:
    """Load clean CIFAR-10 TRAINING images (train=True) for EATA Fisher estimation (zero test overlap)."""
    from torchvision.datasets import CIFAR10

    root = REPO / "data_cache"
    ds = CIFAR10(str(root), train=True, download=False)
    n_imgs = min(len(ds.data), int(n_samples))
    if n_imgs <= 0:
        raise RuntimeError("No clean CIFAR-10 training images available for Fisher computation.")
    batches: list[Tensor] = []
    for i in range(0, n_imgs, batch_size):
        xb = torch.from_numpy(ds.data[i:i + batch_size]).permute(0, 3, 1, 2).contiguous().to(device).float().div_(255.0)
        batches.append(xb)
    return batches


def build_suite(exp: str, base_model: nn.Module) -> dict[str, TTAMethod]:
    cm = lambda: copy.deepcopy(base_model)
    ln1000_margin = 0.4 * math.log(1000.0)
    cifar10_e_margin = 0.4 * math.log(10.0)
    cifar10_d_margin = 0.4
    if exp == "fixed_cifar10c":
        return {
            "bn_adapt": BNAdapt(cm()),
            "eata_lr0p005": EATA(cm(), lr=0.005, optimizer="sgd", momentum=0.9, e_margin=cifar10_e_margin, d_margin=cifar10_d_margin, fisher_alpha=1.0),
            "eata_lr0p00025": EATA(cm(), lr=0.00025, optimizer="sgd", momentum=0.9, e_margin=cifar10_e_margin, d_margin=cifar10_d_margin, fisher_alpha=1.0),
            "rdumb_lr0p005": RDumbOfficial(cm(), lr=0.005, optimizer="sgd", momentum=0.9, reset_every=1000, e_margin=cifar10_e_margin, d_margin=cifar10_d_margin, use_filter=True, name="rdumb_lr0p005"),
            "rdumb_lr0p00025": RDumbOfficial(cm(), lr=0.00025, optimizer="sgd", momentum=0.9, reset_every=1000, e_margin=cifar10_e_margin, d_margin=cifar10_d_margin, use_filter=True, name="rdumb_lr0p00025"),
            "stable_tta_T150": StaBLETTA(
                cm(), lr=3e-3, optimizer="adam", lam=1.0, anchor_gamma=0.03,
                max_steps_between_resets=150, min_h_ratio=0.75, max_top_frac=0.45,
                steps=1, use_flip=False, use_reliable=True, ema_alpha=0.75,
                mem_per_class=4, im_on_mem=True,
            ),
            "stable_tta_T250": StaBLETTA(
                cm(), lr=3e-3, optimizer="adam", lam=1.0, anchor_gamma=0.03,
                max_steps_between_resets=250, min_h_ratio=0.75, max_top_frac=0.45,
                steps=1, use_flip=False, use_reliable=True, ema_alpha=0.75,
                mem_per_class=4, im_on_mem=True,
            ),
        }
    if exp == "exp1_balanced":
        return {
            "source": Source(cm()),
            "bn_adapt": BNAdapt(cm()),
            "tent_rdumb_sgd": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=False, name="tent_rdumb_sgd"),
            "tent_adam": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=None, use_filter=False, name="tent_adam"),
            "eta_noreset": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=True, name="eta_noreset"),
            "rdumb_T1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, use_filter=True, name="rdumb_T1000"),
            "rdumb_T1000_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, d_margin=0.4, use_filter=True, name="rdumb_T1000_d04"),
            "rdumb_T1000_ln1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, e_margin=ln1000_margin, use_filter=True, name="rdumb_T1000_ln1000"),
            "rdumb_T250_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=250, d_margin=0.4, use_filter=True, name="rdumb_T250_d04"),
            "rdumb_im_T1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, im_lam=1.0, d_margin=0.4, use_filter=True, name="rdumb_im_T1000"),
            "rdumb_adam_T1000": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=1000, d_margin=0.4, use_filter=True, name="rdumb_adam_T1000"),
            "eata_train_fisher": EATA(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, e_margin=cifar10_e_margin, d_margin=cifar10_d_margin, fisher_alpha=1.0),
            "stable_tta_noflip": StaBLETTA(
                cm(), lr=3e-3, optimizer="adam", lam=1.0, anchor_gamma=0.03,
                max_steps_between_resets=150, min_h_ratio=0.75, max_top_frac=0.45,
                steps=1, use_flip=False, use_reliable=True, ema_alpha=0.75,
                mem_per_class=4, im_on_mem=True,
            ),
        }
    if exp == "exp2_imbalanced":
        return {
            "source": Source(cm()),
            "bn_adapt": BNAdapt(cm()),
            "tent_rdumb_sgd": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=False, name="tent_rdumb_sgd"),
            "eta_noreset": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, d_margin=0.4, use_filter=True, name="eta_noreset"),
            "rdumb_T1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, use_filter=True, name="rdumb_T1000"),
            "rdumb_T1000_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, d_margin=0.4, use_filter=True, name="rdumb_T1000_d04"),
            "rdumb_T250_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=250, d_margin=0.4, use_filter=True, name="rdumb_T250_d04"),
            "rdumb_im_T1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, im_lam=1.0, d_margin=0.4, use_filter=True, name="rdumb_im_T1000"),
            "stable_tta_noflip": StaBLETTA(
                cm(), lr=3e-3, optimizer="adam", lam=1.0, anchor_gamma=0.03,
                max_steps_between_resets=150, min_h_ratio=0.75, max_top_frac=0.45,
                steps=1, use_flip=False, use_reliable=True, ema_alpha=0.75,
                mem_per_class=4, im_on_mem=True,
            ),
        }
    if exp == "exp3_appendix_f":
        return {
            "source": Source(cm()),
            "bn_adapt": BNAdapt(cm()),
            "tent_rdumb_sgd": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=False, name="tent_rdumb_sgd"),
            "tent_sgd_1e2": RDumbOfficial(cm(), lr=1e-2, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=False, name="tent_sgd_1e2"),
            "tent_adam_1e3": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=None, use_filter=False, name="tent_adam_1e3"),
            "eta_noreset": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=True, name="eta_noreset"),
            "eta_im_noreset": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, im_lam=1.0, use_filter=True, name="eta_im_noreset"),
            "rdumb_T1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, use_filter=True, name="rdumb_T1000"),
        }
    if exp == "exp4_ccc_smooth":
        return {
            "source": Source(cm()),
            "bn_adapt": BNAdapt(cm()),
            "tent_rdumb_sgd": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=False, name="tent_rdumb_sgd"),
            "eta_noreset": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=None, use_filter=True, name="eta_noreset"),
            "rdumb_T1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, use_filter=True, name="rdumb_T1000"),
            "rdumb_T250": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=250, use_filter=True, name="rdumb_T250"),
            "rdumb_im_T1000": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, im_lam=1.0, use_filter=True, name="rdumb_im_T1000"),
            "rdumb_adam_T1000": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=1000, use_filter=True, name="rdumb_adam_T1000"),
            "eata_train_fisher": EATA(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, e_margin=cifar10_e_margin, d_margin=cifar10_d_margin, fisher_alpha=1.0),
            "stable_tta_noflip": StaBLETTA(
                cm(), lr=3e-3, optimizer="adam", lam=1.0, anchor_gamma=0.03,
                max_steps_between_resets=150, min_h_ratio=0.75, max_top_frac=0.45,
                steps=1, use_flip=False, use_reliable=True, ema_alpha=0.75,
                mem_per_class=4, im_on_mem=True,
            ),
        }
    if exp == "fair_balanced":
        return {
            "source": Source(cm()),
            "bn_adapt": BNAdapt(cm()),
            "rdumb_T1000_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, d_margin=0.4, use_filter=True, name="rdumb_T1000_d04"),
            "rdumb_T250_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=250, d_margin=0.4, use_filter=True, name="rdumb_T250_d04"),
            "rdumb_im_T1000_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, im_lam=1.0, d_margin=0.4, use_filter=True, name="rdumb_im_T1000_d04"),
            "rdumb_adam_T1000_d04": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=1000, d_margin=0.4, use_filter=True, name="rdumb_adam_T1000_d04"),
            "rdumb_adam_im_T1000_d04": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=1000, im_lam=1.0, d_margin=0.4, use_filter=True, name="rdumb_adam_im_T1000_d04"),
            "stable_tta_noflip": StaBLETTA(
                cm(), lr=3e-3, optimizer="adam", lam=1.0, anchor_gamma=0.03,
                max_steps_between_resets=150, min_h_ratio=0.75, max_top_frac=0.45,
                steps=1, use_flip=False, use_reliable=True, ema_alpha=0.75,
                mem_per_class=4, im_on_mem=True,
            ),
        }
    if exp == "fair_imbalanced":
        return {
            "source": Source(cm()),
            "bn_adapt": BNAdapt(cm()),
            "rdumb_T1000_d04": RDumbOfficial(cm(), lr=2.5e-4, optimizer="sgd", momentum=0.9, reset_every=1000, d_margin=0.4, use_filter=True, name="rdumb_T1000_d04"),
            "rdumb_adam_T1000_d04": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=1000, d_margin=0.4, use_filter=True, name="rdumb_adam_T1000_d04"),
            "rdumb_adam_im_T1000_d04": RDumbOfficial(cm(), lr=1e-3, optimizer="adam", reset_every=1000, im_lam=1.0, d_margin=0.4, use_filter=True, name="rdumb_adam_im_T1000_d04"),
            "stable_tta_noflip": StaBLETTA(
                cm(), lr=3e-3, optimizer="adam", lam=1.0, anchor_gamma=0.03,
                max_steps_between_resets=150, min_h_ratio=0.75, max_top_frac=0.45,
                steps=1, use_flip=False, use_reliable=True, ema_alpha=0.75,
                mem_per_class=4, im_on_mem=True,
            ),
        }
    raise ValueError(f"Unknown exp: {exp}")


def make_spec(exp: str, steps: int, batch_size: int, seed: int) -> StreamSpec:
    num_cycles = max(1, math.ceil((steps * batch_size) / (15 * 10000)) + 1)
    if exp in ("exp2_imbalanced", "fair_imbalanced"):
        return StreamSpec(
            data_root=str(REPO / "data_cache" / "CIFAR-10-C"),
            dataset="cifar10c",
            corruptions=CORRUPTIONS_15,
            severity=5,
            num_cycles=num_cycles,
            batch_size=batch_size,
            shuffle=True,
            imbalance_alpha=0.5,
            seed=seed,
            max_steps=steps,
        )
    if exp == "exp4_ccc_smooth":
        return StreamSpec(
            data_root=str(REPO / "data_cache" / "CIFAR-10-C"),
            dataset="ccc",
            corruptions=CORRUPTIONS_15,
            severity=5,
            num_cycles=num_cycles,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
            max_steps=steps,
        )
    return StreamSpec(
        data_root=str(REPO / "data_cache" / "CIFAR-10-C"),
        dataset="cifar10c",
        corruptions=CORRUPTIONS_15,
        severity=5,
        num_cycles=num_cycles,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        max_steps=steps,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["fixed_cifar10c", "exp1_balanced", "exp2_imbalanced", "exp3_appendix_f", "exp4_ccc_smooth", "fair_balanced", "fair_imbalanced"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--out-dir", default="results/rdumb_investigation")
    args = ap.parse_args()

    seed_everything(args.seed, deterministic=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, model_info = load_source_model(
        {"source": "checkpoint", "checkpoint": str(REPO / "checkpoints" / "resnet18_cifar10_seed0.pt"), "num_classes": 10},
        dev,
    )
    methods = build_suite(args.exp, base_model)
    params0 = {name: [p.detach().clone() for p in m.model.parameters() if p.requires_grad] for name, m in methods.items()}
    emas = {name: EmaMarginal(0.9) for name in methods}
    dets = {name: CollapseDetector(0.9, 5) for name in methods}
    stats: dict[str, dict[str, Any]] = {
        name: {
            "err_sum": 0.0,
            "n_total": 0,
            "win_err": {},
            "win_n": {},
            "max_top": 0.0,
            "last_h_ema": float("nan"),
            "kept1_sum": 0,
            "kept2_sum": 0,
            "diverged_step": None,
        }
        for name in methods
    }

    spec = make_spec(args.exp, args.steps, args.batch_size, args.seed)
    out_dir = REPO / args.out_dir / f"{args.exp}_bs{args.batch_size}_s{args.steps}_seed{args.seed}_{args.amp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "trace_every50.csv"
    trace_rows: list[dict[str, Any]] = []

    use_bf16 = args.amp == "bf16" and dev.type == "cuda"
    eata_methods = [n for n, m in methods.items() if isinstance(m, EATA) and m.fisher_alpha > 0.0]
    if eata_methods:
        fisher_batches = load_clean_train_fisher_batches(args.batch_size, n_samples=2000, device=dev)
        fishers = compute_bn_fisher(copy.deepcopy(base_model), fisher_batches)
        for n in eata_methods:
            em = methods[n]
            assert isinstance(em, EATA)
            em.fishers = {k: v.to(dev) for k, v in fishers.items()}
        print(f"  EATA clean-TRAIN Fisher computed (train=True, {sum(b.shape[0] for b in fisher_batches)} samples, zero test overlap) for {eata_methods}", flush=True)

    win_size = 500 if args.steps >= 1500 else max(100, args.steps // 4)
    print(f"[{args.exp}] device={dev} amp={args.amp} bs={args.batch_size} steps={args.steps} seed={args.seed} methods={list(methods)}", flush=True)
    t0 = time.time()

    for batch in iter_stream(spec):
        xb = to_tensor(batch.x, dev, "nchw")
        yb = batch.y
        step = batch.step
        win = step // win_size

        for name, m in methods.items():
            st = stats[name]
            if st["diverged_step"] is not None:
                continue
            if isinstance(m, EATA):
                prev_k1, prev_k2 = m.num_samples_update_1, m.num_samples_update_2
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = m(xb)
            lg = logits.float().cpu().numpy()
            if not np.isfinite(lg).all():
                st["diverged_step"] = step
                print(f"  [WARN] {name} diverged at step {step}", flush=True)
                continue
            bm, pbar = batch_metrics(lg, yb)
            h_ema = emas[name].update(pbar)
            dets[name].update(step, bm["top_frac"])
            n = len(yb)
            st["err_sum"] += bm["online_err"] * n
            st["n_total"] += n
            st["win_err"][win] = st["win_err"].get(win, 0.0) + bm["online_err"] * n
            st["win_n"][win] = st["win_n"].get(win, 0) + n
            st["max_top"] = max(st["max_top"], bm["top_frac"])
            st["last_h_ema"] = h_ema
            if isinstance(m, RDumbOfficial):
                st["kept1_sum"] += m.last_kept_1
                st["kept2_sum"] += m.last_kept_2
            elif isinstance(m, EATA):
                cur_k1, cur_k2 = m.num_samples_update_1, m.num_samples_update_2
                st["kept1_sum"] += cur_k1 if cur_k1 < prev_k1 else (cur_k1 - prev_k1)
                st["kept2_sum"] += cur_k2 if cur_k2 < prev_k2 else (cur_k2 - prev_k2)

            if step % 50 == 0 or step == args.steps - 1:
                w_norm, d_l2 = _bn_norms_generic(m, params0[name])
                trace_rows.append({
                    "step": step,
                    "corruption": batch.corruption,
                    "method": name,
                    "online_err": round(bm["online_err"], 5),
                    "H_bar_batch": round(bm["H_bar_batch"], 5),
                    "H_bar_ema": round(h_ema, 5),
                    "top_frac": round(bm["top_frac"], 5),
                    "bn_weight_norm": round(w_norm, 5),
                    "bn_drift_l2": round(d_l2, 5),
                    "kept1": getattr(m, "last_kept_1", ""),
                    "kept2": getattr(m, "last_kept_2", ""),
                })

        if (step + 1) % 500 == 0 or step == args.steps - 1:
            elapsed = time.time() - t0
            src_str = f"{(1.0 - stats['source']['err_sum'] / max(1, stats['source']['n_total']))*100:.2f}%" if "source" in stats else "n/a"
            bn_str = f"{(1.0 - stats['bn_adapt']['err_sum'] / max(1, stats['bn_adapt']['n_total']))*100:.2f}%" if "bn_adapt" in stats else "n/a"
            print(f"  step {step+1}/{args.steps} ({elapsed:.1f}s) | src={src_str} bn={bn_str}", flush=True)

    # Save trace CSV
    if trace_rows:
        with open(trace_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trace_rows)

    # Compute summary
    if "source" in stats:
        src_overall_acc = 1.0 - stats["source"]["err_sum"] / max(1, stats["source"]["n_total"])
        last_win = max(stats["source"]["win_n"])
        src_last_acc = 1.0 - stats["source"]["win_err"][last_win] / max(1, stats["source"]["win_n"][last_win])
    else:
        src_overall_acc = float("nan")
        src_last_acc = float("nan")
    summary_rows: list[dict[str, Any]] = []
    for name, m in methods.items():
        st = stats[name]
        w_norm, d_l2 = _bn_norms_generic(m, params0[name])
        wins = sorted(st["win_n"])
        win_accs = {f"w{w}": round((1.0 - st["win_err"][w] / max(1, st["win_n"][w])) * 100.0, 2) for w in wins}
        overall_err = st["err_sum"] / max(1, st["n_total"])
        overall_acc = 1.0 - overall_err
        last_err = st["win_err"][wins[-1]] / max(1, st["win_n"][wins[-1]]) if wins else float("nan")
        last_acc = 1.0 - last_err
        has_kept = isinstance(m, (RDumbOfficial, EATA))
        avg_kept1_frac = (st["kept1_sum"] / max(1, st["n_total"])) if has_kept else None
        avg_kept_frac = (st["kept2_sum"] / max(1, st["n_total"])) if has_kept else None
        row = {
            "method": name,
            "overall_err": round(overall_err, 5),
            "overall_acc_pct": round(overall_acc * 100.0, 2),
            "last_win_acc_pct": round(last_acc * 100.0, 2),
            "rdumb_collapsed_overall": bool(overall_acc < src_overall_acc),
            "rdumb_collapsed_last_win": bool(last_acc < src_last_acc),
            "marginal_collapsed": bool(dets[name].collapsed),
            "ttc_start": dets[name].start_step,
            "max_top_frac": round(st["max_top"], 4),
            "final_H_bar_ema": round(st["last_h_ema"], 4),
            "bn_weight_norm": round(w_norm, 4),
            "bn_drift_l2": round(d_l2, 4),
            "n_resets": int(getattr(m, "n_resets", 0)),
            "avg_kept1_frac": round(avg_kept1_frac, 4) if avg_kept1_frac is not None else None,
            "avg_kept2_frac": round(avg_kept_frac, 4) if avg_kept_frac is not None else None,
            "diverged_step": st["diverged_step"],
            "win_accs_pct": win_accs,
        }
        summary_rows.append(row)

    summary_rows.sort(key=lambda r: r["overall_err"])
    payload = {
        "exp": args.exp,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "seed": args.seed,
        "amp": args.amp,
        "elapsed_seconds": round(time.time() - t0, 2),
        "model": model_info,
        "results": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        cols = [k for k in summary_rows[0] if k != "win_accs_pct"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow({k: r[k] for k in cols})

    print(f"\n=== SUMMARY ({args.exp}, bs={args.batch_size}, steps={args.steps}, amp={args.amp}, {payload['elapsed_seconds']}s) ===")
    print(f"{'method':24s} {'acc%':>6s} {'last%':>6s} {'H_bar':>6s} {'top':>5s} {'mCol':>5s} {'rCol':>5s} {'drift':>6s} {'rst':>4s} {'k1/k2':>9s}")
    for r in summary_rows:
        kept = f"{r['avg_kept1_frac']:.2f}/{r['avg_kept2_frac']:.2f}" if r["avg_kept2_frac"] is not None else "   -     "
        print(f"{r['method']:24s} {r['overall_acc_pct']:6.2f} {r['last_win_acc_pct']:6.2f} {r['final_H_bar_ema']:6.3f} {r['max_top_frac']:5.2f} {str(r['marginal_collapsed'])[0]:>5s} {str(r['rdumb_collapsed_last_win'])[0]:>5s} {r['bn_drift_l2']:6.2f} {r['n_resets']:4d} {kept:>9s}")


if __name__ == "__main__":
    main()
