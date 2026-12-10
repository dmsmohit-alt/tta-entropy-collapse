"""RoTTA: Robust Test-Time Adaptation against Correlated / Continual Streams (Yuan et al., CVPR 2023).

Key mechanisms:
  1. Robust BatchNorm (RBN): replaces standard batch-stat BN with momentum-updated running stats
     (`nu`, default 0.05) blended smoothly across batches so correlated/small batches do not destabilize BN.
  2. Category-balanced memory bank (CSTU): bounded capacity `capacity` storing (image, pseudo_label,
     uncertainty, age) with per-class balancing and timeliness/uncertainty-aware replacement.
  3. Timeliness-weighted teacher-student adaptation: student updates on balanced samples drawn from the
     memory bank using an EMA teacher, avoiding single-class feedback loops.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

from src.metrics.entropy import entropy_from_logits
from src.models.bn import collect_bn_params
from src.tta.base import TTAMethod
from src.tta.tent import make_optimizer


class RobustBN2d(nn.Module):
    """Drop-in BN2d wrapper updating running mean/var smoothly with momentum `nu`."""

    def __init__(self, bn: nn.BatchNorm2d, nu: float = 0.05) -> None:
        super().__init__()
        self.num_features = bn.num_features
        self.eps = bn.eps
        self.nu = float(nu)
        self.weight = bn.weight
        self.bias = bn.bias
        self.register_buffer(
            "running_mean",
            bn.running_mean.detach().clone() if bn.running_mean is not None else torch.zeros(bn.num_features),
        )
        self.register_buffer(
            "running_var",
            bn.running_var.detach().clone() if bn.running_var is not None else torch.ones(bn.num_features),
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            b_mean = x.mean(dim=(0, 2, 3))
            b_var = x.var(dim=(0, 2, 3), unbiased=False)
            self.running_mean = (1.0 - self.nu) * self.running_mean + self.nu * b_mean.detach()
            self.running_var = (1.0 - self.nu) * self.running_var + self.nu * b_var.detach()
            mean = (1.0 - self.nu) * self.running_mean.detach() + self.nu * b_mean
            var = (1.0 - self.nu) * self.running_var.detach() + self.nu * b_var
        else:
            mean, var = self.running_mean, self.running_var
        w = self.weight.view(1, -1, 1, 1) if self.weight is not None else 1.0
        b = self.bias.view(1, -1, 1, 1) if self.bias is not None else 0.0
        return ((x - mean.view(1, -1, 1, 1)) / torch.sqrt(var.view(1, -1, 1, 1) + self.eps)) * w + b


def _replace_bn_with_robust_bn(module: nn.Module, nu: float) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, RobustBN2d(child, nu=nu))
        else:
            _replace_bn_with_robust_bn(child, nu)


def _collect_robust_bn_params(model: nn.Module) -> tuple[list[Tensor], list[str]]:
    params: list[Tensor] = []
    names: list[str] = []
    for mod_name, m in model.named_modules():
        if isinstance(m, (RobustBN2d, _BatchNorm)):
            for p_name, p in m.named_parameters(recurse=False):
                if p_name in ("weight", "bias"):
                    p.requires_grad_(True)
                    params.append(p)
                    names.append(f"{mod_name}.{p_name}")
    if not params:
        return collect_bn_params(model)
    return params, names


class CategoryBalancedMemory:
    """CSTU-style category-balanced memory bank storing CPU image tensors for low VRAM overhead."""

    def __init__(self, capacity: int = 64, num_classes: int = 10, lambda_t: float = 1.0, lambda_u: float = 1.0) -> None:
        self.capacity = int(capacity)
        self.num_classes = int(num_classes)
        self.lambda_t = float(lambda_t)
        self.lambda_u = float(lambda_u)
        self.data: list[tuple[Tensor, int, float, int]] = []  # (img_cpu, label, uncertainty, age)

    def _heuristic_score(self, age: int, uncertainty: float) -> float:
        norm_u = uncertainty / max(1e-6, math.log(max(2, self.num_classes)))
        norm_t = 1.0 / (1.0 + math.exp(-age / max(1.0, float(self.capacity))))
        return self.lambda_t * norm_t + self.lambda_u * norm_u

    def add_batch(self, x: Tensor, labels: Tensor, uncertainties: Tensor) -> None:
        self.data = [(img, lbl, unc, age + 1) for img, lbl, unc, age in self.data]
        for i in range(x.shape[0]):
            item = (x[i].detach().cpu(), int(labels[i].item()), float(uncertainties[i].item()), 0)
            if len(self.data) < self.capacity:
                self.data.append(item)
                continue
            counts: dict[int, int] = {}
            for _, lbl, _, _ in self.data:
                counts[lbl] = counts.get(lbl, 0) + 1
            max_cnt = max(counts.values())
            majority_classes = {c for c, cnt in counts.items() if cnt == max_cnt}
            candidates = [idx for idx, (_, lbl, _, _) in enumerate(self.data) if lbl in majority_classes]
            evict_idx = max(candidates, key=lambda idx: self._heuristic_score(self.data[idx][3], self.data[idx][2]))
            self.data[evict_idx] = item

    def get_batch(self, device: torch.device) -> tuple[Tensor, Tensor] | None:
        if not self.data:
            return None
        imgs = torch.stack([item[0] for item in self.data], dim=0).to(device)
        ages = torch.tensor([item[3] for item in self.data], device=device, dtype=torch.float32)
        weights = 1.0 / (1.0 + torch.exp(ages / max(1.0, float(self.capacity))))
        weights = weights / weights.mean().clamp_min(1e-8)
        return imgs, weights


class RoTTA(TTAMethod):
    name = "rotta"

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        optimizer: str = "adam",
        momentum: float = 0.9,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        nu: float = 0.05,
        alpha: float = 0.999,
        capacity: int = 64,
        update_frequency: int = 1,
        steps: int = 1,
    ) -> None:
        model.train()
        model.requires_grad_(False)
        _replace_bn_with_robust_bn(model, nu=nu)
        super().__init__(model)
        self.params, self.param_names = _collect_robust_bn_params(self.model)
        self.optimizer = make_optimizer(self.params, optimizer, lr, tuple(betas), weight_decay, momentum)
        self.alpha = float(alpha)
        self.capacity = int(capacity)
        self.update_frequency = int(update_frequency)
        self.steps = int(steps)

        self._model_state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt_state0 = copy.deepcopy(self.optimizer.state_dict())
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.requires_grad_(False)
        self.memory: CategoryBalancedMemory | None = None
        self._step_count = 0

    @torch.no_grad()
    def _update_ema(self) -> None:
        a = self.alpha
        for ema_p, stu_p in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_p.data.mul_(a).add_(stu_p.data, alpha=1.0 - a)

    def forward(self, x: Tensor) -> Tensor:
        """Predict pre-update logits with EMA teacher, update memory bank, and adapt student."""
        with torch.no_grad():
            ema_logits = self.ema_model(x)
            if self.memory is None:
                self.memory = CategoryBalancedMemory(capacity=self.capacity, num_classes=ema_logits.shape[1])
            labels = ema_logits.argmax(dim=-1)
            unc = entropy_from_logits(ema_logits)
            self.memory.add_batch(x, labels, unc)

        self._step_count += 1
        if self._step_count % max(1, self.update_frequency) == 0:
            mem_batch = self.memory.get_batch(x.device)
            if mem_batch is not None:
                mem_x, weights = mem_batch
                for _ in range(self.steps):
                    with torch.no_grad():
                        t_probs = torch.softmax(self.ema_model(mem_x), dim=-1)
                    s_log_probs = torch.log_softmax(self.model(mem_x), dim=-1)
                    loss = (-(t_probs * s_log_probs).sum(dim=-1) * weights).mean()
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()
                    self._update_ema()

        return ema_logits.detach()

    def reset(self) -> None:
        self.model.load_state_dict(self._model_state0)
        self.ema_model.load_state_dict(self._model_state0)
        self.optimizer.load_state_dict(copy.deepcopy(self._opt_state0))
        self.memory = None
        self._step_count = 0
