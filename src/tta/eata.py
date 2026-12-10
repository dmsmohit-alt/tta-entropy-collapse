"""EATA: Efficient Test-Time Model Adaptation without Forgetting (Niu et al., ICML 2022).

Key mechanisms:
  1. Sample selection by low entropy: keep samples with H(p) < e_margin (default 0.4 * ln K).
  2. Redundancy filtering: keep samples whose predicted probability vector has cosine similarity
     < d_margin against a running moving average of previously selected predictions.
  3. Entropy-aware weighting: weight selected samples by exp(-(H(p) - e_margin)) = exp(e_margin - H(p)).
  4. Optional Fisher-weighted EWC anchor loss sum_i F_i (theta_i - theta0_i)^2 toward source weights.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.metrics.entropy import entropy_from_logits
from src.models.bn import collect_bn_params, configure_model_for_tta
from src.tta.base import TTAMethod
from src.tta.tent import make_optimizer


@torch.no_grad()
def _update_prob_ema(probs_ema: Tensor | None, new_probs: Tensor, decay: float = 0.9) -> Tensor:
    mean_p = new_probs.mean(dim=0)
    if probs_ema is None:
        return mean_p.detach()
    return (decay * probs_ema + (1.0 - decay) * mean_p).detach()


def compute_bn_fisher(
    model: nn.Module,
    batches: list[Tensor],
    use_pred_labels: bool = True,
) -> dict[str, Tensor]:
    """Estimate diagonal Fisher information on BN affine parameters over reference batches."""
    was_training = model.training
    configure_model_for_tta(model)
    params, names = collect_bn_params(model)
    fishers: dict[str, Tensor] = {n: torch.zeros_like(p) for n, p in zip(names, params)}
    if not batches:
        model.train(was_training)
        return fishers
    for x in batches:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        targets = logits.argmax(dim=1) if use_pred_labels else logits.argmax(dim=1)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        for n, p in zip(names, params):
            if p.grad is not None:
                fishers[n] += p.grad.detach() ** 2
    for n in fishers:
        fishers[n] /= float(len(batches))
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return fishers


class EATA(TTAMethod):
    name = "eata"

    def __init__(
        self,
        model: nn.Module,
        lr: float = 2.5e-4,
        optimizer: str = "sgd",
        momentum: float = 0.9,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        e_margin: float | None = None,
        d_margin: float = 0.05,
        fisher_alpha: float = 2000.0,
        fishers: dict[str, Tensor] | None = None,
        steps: int = 1,
    ) -> None:
        super().__init__(configure_model_for_tta(model))
        self.params, self.param_names = collect_bn_params(self.model)
        self.optimizer = make_optimizer(self.params, optimizer, lr, tuple(betas), weight_decay, momentum)
        self.e_margin = e_margin
        self.d_margin = float(d_margin)
        self.fisher_alpha = float(fisher_alpha)
        self.steps = int(steps)

        self._model_state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt_state0 = copy.deepcopy(self.optimizer.state_dict())
        self._anchor_params = {n: p.detach().clone() for n, p in zip(self.param_names, self.params)}
        self.fishers: dict[str, Tensor] = (
            {k: v.detach().clone().to(self.params[0].device) for k, v in fishers.items()} if fishers else {}
        )
        self.current_model_probs: Tensor | None = None
        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0

    def _loss_and_filter(self, logits: Tensor) -> tuple[Tensor | None, Tensor | None]:
        k = logits.shape[1]
        e_margin = self.e_margin if self.e_margin is not None else 0.4 * math.log(k)
        ent = entropy_from_logits(logits)
        keep_ent = ent < e_margin
        if not keep_ent.any():
            return None, None

        ent_1 = ent[keep_ent]
        probs_1 = torch.softmax(logits[keep_ent], dim=-1)
        self.num_samples_update_1 += int(keep_ent.sum().item())

        if self.current_model_probs is not None:
            cos_sim = F.cosine_similarity(self.current_model_probs.unsqueeze(0), probs_1, dim=1)
            keep_div = torch.abs(cos_sim) < self.d_margin
            if not keep_div.any():
                return None, None
            ent_2 = ent_1[keep_div]
            probs_2 = probs_1[keep_div]
        else:
            ent_2 = ent_1
            probs_2 = probs_1

        self.num_samples_update_2 += int(ent_2.shape[0])
        coeff = 1.0 / torch.exp(ent_2.detach() - e_margin)
        loss = (ent_2 * coeff).mean()
        if self.fishers and self.fisher_alpha > 0.0:
            ewc = logits.new_tensor(0.0)
            for n, p in zip(self.param_names, self.params):
                if n in self.fishers:
                    ewc = ewc + (self.fishers[n] * (p - self._anchor_params[n]) ** 2).sum()
            loss = loss + self.fisher_alpha * ewc
        return loss, probs_2

    def forward(self, x: Tensor) -> Tensor:
        """Adapt on `x` using EATA filtering and return pre-update logits."""
        first: Tensor | None = None
        for _ in range(self.steps):
            logits = self.model(x)
            if first is None:
                first = logits.detach()
            loss, probs_sel = self._loss_and_filter(logits)
            if loss is not None and probs_sel is not None:
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                self.current_model_probs = _update_prob_ema(self.current_model_probs, probs_sel)
        assert first is not None
        return first

    def reset(self) -> None:
        self.model.load_state_dict(self._model_state0)
        self.optimizer.load_state_dict(copy.deepcopy(self._opt_state0))
        self.current_model_probs = None
        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0
