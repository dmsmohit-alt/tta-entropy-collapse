"""CoTTA: Continual Test-Time Domain Adaptation (Wang et al., CVPR 2022).

Key mechanisms:
  1. Weight-averaged EMA teacher producing pseudo-labels (confidence-gated multi-view augmentation).
  2. Symmetric/cross-entropy distillation between teacher and student logits.
  3. Stochastic restoration: randomly reset each adapted weight element back to the source anchor
     with probability `rst_prob` to prevent long-term forgetting/drift.

Supports both BN-only adaptation (default `adapt_all=False`, matching TENT/EATA parameter budget)
and full-network adaptation (`adapt_all=True`, matching the original CoTTA paper).
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.bn import collect_bn_params, configure_model_for_tta
from src.tta.base import TTAMethod
from src.tta.tent import make_optimizer


def _tta_augment(x: Tensor) -> Tensor:
    """Lightweight differentiable-free test-time augmentation (random flip + small jitter/crop)."""
    out = x
    if torch.rand(1, device=x.device).item() < 0.5:
        out = out.flip(-1)
    noise = torch.randn_like(out) * 0.02
    return (out + noise).clamp(0.0, 1.0)


def _symmetric_ce(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    p_t = torch.softmax(teacher_logits, dim=-1)
    log_p_s = torch.log_softmax(student_logits, dim=-1)
    return -(p_t * log_p_s).sum(dim=-1).mean()


class CoTTA(TTAMethod):
    name = "cotta"

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        optimizer: str = "adam",
        momentum: float = 0.9,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        mt_alpha: float = 0.999,
        rst_prob: float = 0.01,
        ap_thresh: float = 0.92,
        n_aug: int = 8,
        adapt_all: bool = False,
        steps: int = 1,
    ) -> None:
        if adapt_all:
            model.train()
            model.requires_grad_(True)
            for m in model.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
            super().__init__(model)
            self.params = [p for p in self.model.parameters() if p.requires_grad]
            self.param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        else:
            super().__init__(configure_model_for_tta(model))
            self.params, self.param_names = collect_bn_params(self.model)

        self.optimizer = make_optimizer(self.params, optimizer, lr, tuple(betas), weight_decay, momentum)
        self.mt_alpha = float(mt_alpha)
        self.rst_prob = float(rst_prob)
        self.ap_thresh = float(ap_thresh)
        self.n_aug = int(n_aug)
        self.steps = int(steps)

        self._model_state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt_state0 = copy.deepcopy(self.optimizer.state_dict())
        self.anchor_params = {n: p.detach().clone() for n, p in zip(self.param_names, self.params)}
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.requires_grad_(False)

    @torch.no_grad()
    def _teacher_logits(self, x: Tensor, student_logits: Tensor) -> Tensor:
        teacher_std = self.ema_model(x)
        anchor_conf = torch.softmax(student_logits, dim=-1).max(dim=-1).values.mean().item()
        if anchor_conf >= self.ap_thresh or self.n_aug <= 1:
            return teacher_std
        aug_probs = torch.softmax(teacher_std, dim=-1)
        for _ in range(self.n_aug - 1):
            aug_probs = aug_probs + torch.softmax(self.ema_model(_tta_augment(x)), dim=-1)
        aug_probs = (aug_probs / float(self.n_aug)).clamp_min(1e-8)
        return torch.log(aug_probs)

    @torch.no_grad()
    def _update_ema_and_restore(self) -> None:
        a = self.mt_alpha
        for ema_p, stu_p in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_p.data.mul_(a).add_(stu_p.data, alpha=1.0 - a)
        if self.rst_prob > 0.0:
            for n, p in zip(self.param_names, self.params):
                mask = torch.rand_like(p.data) < self.rst_prob
                if mask.any():
                    p.data = torch.where(mask, self.anchor_params[n], p.data)

    def forward(self, x: Tensor) -> Tensor:
        """Adapt on `x` with CoTTA distillation + stochastic restore; return pre-update logits."""
        first: Tensor | None = None
        for _ in range(self.steps):
            student_logits = self.model(x)
            if first is None:
                first = student_logits.detach()
            teacher_logits = self._teacher_logits(x, student_logits.detach())
            loss = _symmetric_ce(student_logits, teacher_logits)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self._update_ema_and_restore()
        assert first is not None
        return first

    def reset(self) -> None:
        self.model.load_state_dict(self._model_state0)
        self.ema_model.load_state_dict(self._model_state0)
        self.optimizer.load_state_dict(copy.deepcopy(self._opt_state0))
