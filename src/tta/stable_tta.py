"""StaBLE-TTA: Stabilised Balanced-Entropy Test-Time Adaptation.

Designed directly from our dynamical analysis of entropy minimisation collapse and
continual domain-shift benchmarks:
  1. Reliability-Weighted Information-Maximisation loss: down-weights noisy high-entropy
     predictions (`e0 = 0.4 * log K`, soft softmax fallback) while enforcing marginal entropy
     diversity (`-lam * H(p_bar)`) with `lam > lam_c` so the uniform manifold remains locally
     attractive (`alpha_J = alpha_L + lam * K * s^2 > 0`).
  2. Balanced Low-Entropy Replay Buffer (`BalancedReplayBuffer`): maintains up to `mem_per_class`
     lowest-entropy recent samples per class (with gentle aging). When enabled (`im_on_mem=True`),
     marginal diversity is evaluated on the category-balanced buffer rather than skewed raw
     batches, preventing distortion under severe class imbalance (e.g. Dirichlet alpha=0.5).
  3. BN Anchor Trust-Region regularisation (`anchor_gamma * ||theta_BN - theta_BN^(0)||_2^2`) +
     BN-parameter EMA teacher (`ema_alpha`) to damp step noise without duplicating the backbone.
  4. Optional 2-view horizontal-flip prediction ensemble (`use_flip=True`) batched in one pass,
     plus drift- & horizon-aware resets.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.metrics.entropy import entropy_from_logits, info_max_loss, marginal_entropy_from_logits
from src.models.bn import collect_bn_params, configure_model_for_tta
from src.tta.base import TTAMethod
from src.tta.tent import make_optimizer


class BalancedReplayBuffer:
    """Category-balanced low-entropy replay buffer with age-decay priority."""

    def __init__(self, per_class: int = 4, age_penalty: float = 0.08) -> None:
        self.per_class = int(per_class)
        self.age_penalty = float(age_penalty)
        self.slots: dict[int, tuple[Tensor, Tensor]] = {}

    def clear(self) -> None:
        self.slots.clear()

    @torch.no_grad()
    def update(self, x: Tensor, preds: Tensor, entropies: Tensor) -> None:
        if self.per_class <= 0:
            return
        for c in preds.unique().tolist():
            mask = preds == c
            xc = x[mask]
            ec = entropies[mask]
            if xc.shape[0] > self.per_class:
                idx = torch.topk(ec, k=self.per_class, largest=False).indices
                xc, ec = xc[idx], ec[idx]
            if c in self.slots:
                old_x, old_e = self.slots[c]
                all_x = torch.cat([old_x, xc], dim=0)
                all_e = torch.cat([old_e + self.age_penalty, ec], dim=0)
                if all_x.shape[0] > self.per_class:
                    keep = torch.topk(all_e, k=self.per_class, largest=False).indices
                    all_x, all_e = all_x[keep], all_e[keep]
                self.slots[c] = (all_x, all_e)
            else:
                self.slots[c] = (xc.detach(), ec.detach())

    def sample(self) -> Tensor | None:
        if not self.slots:
            return None
        return torch.cat([v[0] for v in self.slots.values()], dim=0)


class StaBLETTA(TTAMethod):
    name = "stable_tta"

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        optimizer: str = "adam",
        momentum: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        lam: float = 1.0,
        anchor_gamma: float = 0.05,
        max_steps_between_resets: int = 250,
        min_h_ratio: float = 0.75,
        max_top_frac: float = 0.45,
        steps: int = 1,
        use_flip: bool = False,
        use_reliable: bool = False,
        ema_alpha: float = 0.0,
        mem_per_class: int = 0,
        im_on_mem: bool = False,
        e_margin_ratio: float = 0.4,
    ) -> None:
        super().__init__(configure_model_for_tta(model))
        self.params, self.param_names = collect_bn_params(self.model)
        self.optimizer = make_optimizer(self.params, optimizer, lr, tuple(betas), weight_decay, momentum)
        self.lam = float(lam)
        self.anchor_gamma = float(anchor_gamma)
        self.max_steps_between_resets = int(max_steps_between_resets)
        self.min_h_ratio = float(min_h_ratio)
        self.max_top_frac = float(max_top_frac)
        self.steps = int(steps)
        self.use_flip = bool(use_flip)
        self.use_reliable = bool(use_reliable)
        self.ema_alpha = float(ema_alpha)
        self.mem_per_class = int(mem_per_class)
        self.im_on_mem = bool(im_on_mem)
        self.e_margin_ratio = float(e_margin_ratio)

        self._model_state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt_state0 = copy.deepcopy(self.optimizer.state_dict())
        self._anchor_params = [p.detach().clone() for p in self.params]
        self._ema_params = [p.detach().clone() for p in self.params]
        self.mem = BalancedReplayBuffer(per_class=self.mem_per_class) if self.mem_per_class > 0 else None
        self.steps_since_reset = 0
        self.n_resets = 0
        self.n_adaptive_resets = 0

    def _should_reset(self, logits: Tensor) -> bool:
        if self.max_steps_between_resets > 0 and self.steps_since_reset >= self.max_steps_between_resets:
            return True
        if self.mem is not None:
            return False
        k = logits.shape[1]
        h_bar = float(marginal_entropy_from_logits(logits).item())
        if h_bar < self.min_h_ratio * math.log(max(2, k)):
            self.n_adaptive_resets += 1
            return True
        top_frac = float(logits.argmax(dim=-1).bincount(minlength=k).max().item() / max(1, logits.shape[0]))
        if top_frac > self.max_top_frac:
            self.n_adaptive_resets += 1
            return True
        return False

    @torch.no_grad()
    def _predict_logits(self, x: Tensor) -> Tensor:
        saved: list[Tensor] | None = None
        if self.ema_alpha > 0.0:
            saved = [p.detach().clone() for p in self.params]
            for p, pe in zip(self.params, self._ema_params):
                p.copy_(pe)
        if self.use_flip:
            xf = torch.flip(x, dims=[-1])
            logits_all = self.model(torch.cat([x, xf], dim=0))
            b = x.shape[0]
            probs = 0.5 * (F.softmax(logits_all[:b], dim=-1) + F.softmax(logits_all[b:], dim=-1))
            out = torch.log(probs.clamp_min(1e-8))
        else:
            out = self.model(x)
        if saved is not None:
            for p, ps in zip(self.params, saved):
                p.copy_(ps)
        return out

    def _reliable_entropy_loss(self, logits: Tensor) -> Tensor:
        ent = entropy_from_logits(logits)
        if not self.use_reliable:
            return ent.mean()
        e0 = self.e_margin_ratio * math.log(max(2, logits.shape[1]))
        w = torch.exp(-(ent.detach() - e0)) * (ent.detach() < e0).float()
        if w.sum() < 1e-6:
            w = F.softmax(-ent.detach(), dim=0) * logits.shape[0]
        return (w * ent).sum() / w.sum().clamp_min(1e-6)

    def forward(self, x: Tensor) -> Tensor:
        """Return pre-update logits, check reset conditions, and perform StaBLE-TTA updates."""
        if self.steps_since_reset > 0 and self.max_steps_between_resets > 0:
            if self.steps_since_reset >= self.max_steps_between_resets:
                self.reset()
                self.n_resets += 1

        first = self._predict_logits(x)
        if self.steps_since_reset > 0 and self._should_reset(first):
            self.reset()
            self.n_resets += 1
            first = self._predict_logits(x)

        mem_x: Tensor | None = None
        if self.mem is not None:
            with torch.no_grad():
                self.mem.update(x, first.argmax(dim=-1), entropy_from_logits(first))
            mem_x = self.mem.sample()

        b = x.shape[0]
        k = first.shape[1]
        for _ in range(self.steps):
            if self.im_on_mem and mem_x is not None and mem_x.shape[0] >= k:
                both = self.model(torch.cat([x, mem_x], dim=0))
                logits, mem_logits = both[:b], both[b:]
                loss_ent = self._reliable_entropy_loss(logits)
                mem_ent = entropy_from_logits(mem_logits).mean()
                h_bar_mem = marginal_entropy_from_logits(mem_logits)
                loss = 0.5 * loss_ent + 0.5 * mem_ent - self.lam * h_bar_mem
            else:
                logits = self.model(x)
                if self.use_reliable:
                    loss = self._reliable_entropy_loss(logits) - self.lam * marginal_entropy_from_logits(logits)
                else:
                    loss = info_max_loss(logits, lam=self.lam)

            if self.anchor_gamma > 0.0:
                anchor_pen = logits.new_tensor(0.0)
                for p, p0 in zip(self.params, self._anchor_params):
                    anchor_pen = anchor_pen + ((p - p0) ** 2).sum()
                loss = loss + self.anchor_gamma * anchor_pen

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            if self.ema_alpha > 0.0:
                with torch.no_grad():
                    for pe, p in zip(self._ema_params, self.params):
                        pe.mul_(self.ema_alpha).add_(p.detach(), alpha=1.0 - self.ema_alpha)

        self.steps_since_reset += 1
        return first

    def reset(self) -> None:
        self.model.load_state_dict(self._model_state0)
        self.optimizer.load_state_dict(copy.deepcopy(self._opt_state0))
        self._ema_params = [p.detach().clone() for p in self.params]
        if self.mem is not None:
            self.mem.clear()
        self.steps_since_reset = 0
