"""SAR: Towards Stable Test-Time Adaptation in Dynamic Wild World (Niu et al., ICLR 2023).

Key mechanisms:
  1. Reliable sample filtering: keep samples with H(p) < margin_e0 (default 0.4 * ln K).
  2. Sharpness-Aware Minimization (SAM): two-step update within L2 perturbation radius `rho`
     to steer parameters toward flat entropy minima.
  3. Recovery / model reset: track an EMA of reliable batch entropy; when it drops below
     `reset_constant_ema` (collapse risk), restore initial weights, optimizer, and EMA.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import Tensor, nn

from src.metrics.entropy import entropy_from_logits
from src.models.bn import collect_bn_params, configure_model_for_tta
from src.tta.base import TTAMethod
from src.tta.tent import make_optimizer


class SAR(TTAMethod):
    name = "sar"

    def __init__(
        self,
        model: nn.Module,
        lr: float = 2.5e-4,
        optimizer: str = "sgd",
        momentum: float = 0.9,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        rho: float = 0.05,
        margin_e0: float | None = None,
        reset_constant_ema: float = 0.2,
        steps: int = 1,
    ) -> None:
        super().__init__(configure_model_for_tta(model))
        self.params, self.param_names = collect_bn_params(self.model)
        self.base_optimizer = make_optimizer(self.params, optimizer, lr, tuple(betas), weight_decay, momentum)
        self.rho = float(rho)
        self.margin_e0 = margin_e0
        self.reset_constant_ema = float(reset_constant_ema)
        self.steps = int(steps)

        self._model_state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt_state0 = copy.deepcopy(self.base_optimizer.state_dict())
        self.ema: float | None = None
        self.n_auto_resets = 0

    def _update_ema(self, value: float) -> float:
        if self.ema is None:
            self.ema = value
        else:
            self.ema = 0.9 * self.ema + 0.1 * value
        return self.ema

    def _sam_step(self, x: Tensor, logits: Tensor) -> bool:
        """Perform one reliable-filtered SAM update. Returns True if weights updated."""
        k = logits.shape[1]
        e0 = self.margin_e0 if self.margin_e0 is not None else 0.4 * math.log(k)
        ent = entropy_from_logits(logits)
        keep = ent < e0
        if not keep.any():
            return False

        self.base_optimizer.zero_grad(set_to_none=True)
        loss1 = ent[keep].mean()
        loss1.backward()

        grad_sq = sum((p.grad.detach() ** 2).sum() for p in self.params if p.grad is not None)
        grad_norm = torch.sqrt(grad_sq) + 1e-12
        scale = self.rho / grad_norm
        eps_list: list[Tensor | None] = []
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    eps_list.append(None)
                else:
                    eps = p.grad.detach() * scale
                    p.add_(eps)
                    eps_list.append(eps)

        self.base_optimizer.zero_grad(set_to_none=True)
        logits2 = self.model(x)
        ent2 = entropy_from_logits(logits2)
        keep2 = ent2 < e0
        loss2_val: float | None = None
        if keep2.any():
            loss2 = ent2[keep2].mean()
            loss2.backward()
            loss2_val = float(loss2.detach().item())

        with torch.no_grad():
            for p, eps in zip(self.params, eps_list):
                if eps is not None:
                    p.sub_(eps)

        if loss2_val is not None:
            self.base_optimizer.step()
            ema_val = self._update_ema(loss2_val)
            if ema_val < self.reset_constant_ema:
                self.reset()
                self.n_auto_resets += 1
            return True
        return False

    def forward(self, x: Tensor) -> Tensor:
        """Adapt on `x` using reliable SAM and return pre-update logits."""
        first: Tensor | None = None
        for _ in range(self.steps):
            logits = self.model(x)
            if first is None:
                first = logits.detach()
            self._sam_step(x, logits)
        assert first is not None
        return first

    def reset(self) -> None:
        self.model.load_state_dict(self._model_state0)
        self.base_optimizer.load_state_dict(copy.deepcopy(self._opt_state0))
        self.ema = None
