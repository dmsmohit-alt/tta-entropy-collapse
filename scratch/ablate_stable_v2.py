"""Fast cached GPU ablation of StaBLE-TTA v2 mechanisms across C10-C, Imbalanced C10-C, and C100-C."""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.cifar10c import CORRUPTIONS_15
from src.data.stream import StreamSpec, iter_stream
from src.data.tensors import to_tensor
from src.metrics.entropy import entropy_from_logits, marginal_entropy_from_logits
from src.models.bn import collect_bn_params, configure_model_for_tta
from src.models.loader import load_source_model
from src.tta.tent import make_optimizer
from src.utils.seeding import seed_everything


class AdaptiveBN2d(nn.Module):
    def __init__(self, bn: nn.BatchNorm2d, nu: float = 0.5) -> None:
        super().__init__()
        self.num_features = bn.num_features
        self.eps = bn.eps
        self.nu = float(nu)
        self.weight = bn.weight
        self.bias = bn.bias
        rm = bn.running_mean.detach().clone() if bn.running_mean is not None else torch.zeros(bn.num_features)
        rv = bn.running_var.detach().clone() if bn.running_var is not None else torch.ones(bn.num_features)
        self.register_buffer("running_mean", rm)
        self.register_buffer("running_var", rv)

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


def replace_bn(mod: nn.Module, nu: float) -> None:
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(mod, name, AdaptiveBN2d(child, nu=nu))
        else:
            replace_bn(child, nu)


def collect_adaptive_bn_params(model: nn.Module) -> list[Tensor]:
    params: list[Tensor] = []
    for m in model.modules():
        if isinstance(m, (AdaptiveBN2d, nn.BatchNorm2d)):
            for p_name, p in m.named_parameters(recurse=False):
                if p_name in ("weight", "bias"):
                    p.requires_grad_(True)
                    params.append(p)
    return params


class FastBalancedBuffer:
    """O(1)-per-class balanced tensor replay buffer keeping lowest-entropy recent samples."""

    def __init__(self, num_classes: int, per_class: int = 8) -> None:
        self.num_classes = num_classes
        self.per_class = per_class
        self.slots: dict[int, tuple[Tensor, Tensor]] = {}  # c -> (imgs, ents) on GPU

    @torch.no_grad()
    def update(self, x: Tensor, preds: Tensor, ent: Tensor) -> None:
        # Take up to `per_class` best per class present in batch, keep bounded ring/lowest-ent mix
        for c in preds.unique().tolist():
            mask = preds == c
            xc = x[mask]
            ec = ent[mask]
            if xc.shape[0] > self.per_class:
                idx = torch.topk(ec, k=self.per_class, largest=False).indices
                xc, ec = xc[idx], ec[idx]
            if c in self.slots:
                old_x, old_e = self.slots[c]
                all_x = torch.cat([old_x, xc], dim=0)
                # Slightly decay priority of older samples so stale corruptions age out
                all_e = torch.cat([old_e + 0.08, ec], dim=0)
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


class StaBLEv2(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        num_classes: int = 10,
        lr: float = 1e-3,
        lam: float = 1.0,
        anchor_gamma: float = 0.05,
        reset_every: int = 250,
        steps: int = 1,
        use_flip: bool = False,
        use_reliable: bool = False,
        ema_alpha: float = 0.0,
        bn_nu: float = 1.0,
        mem_per_class: int = 0,
        flip_cons_w: float = 0.0,
        im_on_mem: bool = False,
    ) -> None:
        super().__init__()
        m = copy.deepcopy(model)
        if bn_nu < 1.0:
            m.train()
            m.requires_grad_(False)
            replace_bn(m, nu=bn_nu)
            self.params = collect_adaptive_bn_params(m)
        else:
            m = configure_model_for_tta(m)
            self.params, _ = collect_bn_params(m)
        self.model = m
        self.num_classes = num_classes
        self.lr = lr
        self.lam = lam
        self.anchor_gamma = anchor_gamma
        self.reset_every = reset_every
        self.steps = steps
        self.use_flip = use_flip
        self.use_reliable = use_reliable
        self.ema_alpha = ema_alpha
        self.flip_cons_w = flip_cons_w
        self.im_on_mem = im_on_mem

        self.optimizer = make_optimizer(self.params, "adam", lr, (0.9, 0.999), 0.0, 0.0)
        self._state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt0 = copy.deepcopy(self.optimizer.state_dict())
        self._anchor = [p.detach().clone() for p in self.params]
        self._ema_params = [p.detach().clone() for p in self.params]
        self.mem = FastBalancedBuffer(num_classes=num_classes, per_class=mem_per_class) if mem_per_class > 0 else None
        self.steps_since_reset = 0

    def reset(self) -> None:
        self.model.load_state_dict(self._state0)
        self.optimizer.load_state_dict(copy.deepcopy(self._opt0))
        self._ema_params = [p.detach().clone() for p in self.params]
        self.steps_since_reset = 0

    def _predict(self, x: Tensor) -> Tensor:
        saved = None
        if self.ema_alpha > 0.0:
            saved = [p.detach().clone() for p in self.params]
            with torch.no_grad():
                for p, pe in zip(self.params, self._ema_params):
                    p.copy_(pe)
        with torch.no_grad():
            logits = self.model(x)
            if self.use_flip:
                logits_f = self.model(torch.flip(x, dims=[-1]))
                p = 0.5 * (F.softmax(logits, dim=-1) + F.softmax(logits_f, dim=-1))
                logits = torch.log(p.clamp_min(1e-8))
        if saved is not None:
            with torch.no_grad():
                for p, ps in zip(self.params, saved):
                    p.copy_(ps)
        return logits

    def forward(self, x: Tensor) -> Tensor:
        if self.reset_every > 0 and self.steps_since_reset >= self.reset_every:
            self.reset()

        first = self._predict(x)
        h_bar_cur = float(marginal_entropy_from_logits(first).item())
        if self.steps_since_reset > 0 and self.mem is None and h_bar_cur < 0.75 * math.log(max(2, self.num_classes)):
            self.reset()
            first = self._predict(x)

        mem_x = None
        if self.mem is not None:
            with torch.no_grad():
                ent_f = entropy_from_logits(first)
                pl = first.argmax(dim=-1)
                self.mem.update(x, pl, ent_f)
            mem_x = self.mem.sample()

        for _ in range(self.steps):
            logits = self.model(x)
            ent = entropy_from_logits(logits)
            if self.use_reliable:
                e0 = 0.4 * math.log(max(2, self.num_classes))
                w = torch.exp(-(ent.detach() - e0)) * (ent.detach() < e0).float()
                if w.sum() < 1e-6:
                    w = F.softmax(-ent.detach(), dim=0) * logits.shape[0]
                loss_ent = (w * ent).sum() / w.sum().clamp_min(1e-6)
            else:
                loss_ent = ent.mean()

            if self.im_on_mem and mem_x is not None and mem_x.shape[0] >= self.num_classes:
                mem_logits = self.model(mem_x)
                mem_ent = entropy_from_logits(mem_logits).mean()
                h_bar_mem = marginal_entropy_from_logits(mem_logits)
                loss = 0.5 * loss_ent + 0.5 * mem_ent - self.lam * h_bar_mem
            else:
                h_bar = marginal_entropy_from_logits(logits)
                loss = loss_ent - self.lam * h_bar

            if self.use_flip and self.flip_cons_w > 0.0:
                logits_f = self.model(torch.flip(x, dims=[-1]))
                p1 = F.softmax(logits, dim=-1)
                p2 = F.softmax(logits_f, dim=-1)
                sym_kl = 0.5 * (
                    F.kl_div(F.log_softmax(logits, dim=-1), p2.detach(), reduction="batchmean")
                    + F.kl_div(F.log_softmax(logits_f, dim=-1), p1.detach(), reduction="batchmean")
                )
                loss = loss + self.flip_cons_w * sym_kl

            if self.anchor_gamma > 0.0:
                pen = logits.new_tensor(0.0)
                for p, p0 in zip(self.params, self._anchor):
                    pen = pen + ((p - p0) ** 2).sum()
                loss = loss + self.anchor_gamma * pen

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            if self.ema_alpha > 0.0:
                with torch.no_grad():
                    for pe, p in zip(self._ema_params, self.params):
                        pe.mul_(self.ema_alpha).add_(p.detach(), alpha=1.0 - self.ema_alpha)

        self.steps_since_reset += 1
        return first


def preload_trimmed(spec: StreamSpec, max_per_seg: int = 25) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    counts: dict[str, int] = {}
    for b in iter_stream(spec):
        n = counts.get(b.corruption, 0)
        if n < max_per_seg:
            out.append((b.x.copy(), b.y.copy()))
            counts[b.corruption] = n + 1
    return out


def eval_cached(model_base, stream, num_classes: int, dev: torch.device, **kw) -> float:
    m = StaBLEv2(copy.deepcopy(model_base), num_classes=num_classes, **kw).to(dev)
    errs = 0
    total = 0
    for x_np, y_np in stream:
        xb = to_tensor(x_np, dev, "nchw")
        logits = m(xb).cpu().numpy()
        errs += int((logits.argmax(1) != y_np).sum())
        total += len(y_np)
    return 1.0 - errs / total


def main() -> None:
    seed_everything(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m10, _ = load_source_model({"source": "checkpoint", "checkpoint": "checkpoints/resnet18_cifar10_seed0.pt", "num_classes": 10}, dev)
    m100, _ = load_source_model({"source": "checkpoint", "checkpoint": "checkpoints/resnet18_cifar100_seed0.pt", "num_classes": 100}, dev)

    corrs3 = ("gaussian_noise", "defocus_blur", "contrast")
    print(f"Device: {dev} | Preloading trimmed cached streams (75 batches each)...", flush=True)
    c10 = preload_trimmed(StreamSpec(dataset="cifar10c", data_root="data_cache/CIFAR-10-C", corruptions=corrs3, batch_size=200, severity=5, num_cycles=1, shuffle=True, seed=0), 25)
    c10_imb = preload_trimmed(StreamSpec(dataset="cifar10c", data_root="data_cache/CIFAR-10-C", corruptions=corrs3, batch_size=200, severity=5, num_cycles=1, shuffle=True, imbalance_alpha=0.5, seed=0), 25)
    c100 = preload_trimmed(StreamSpec(dataset="cifar100c", data_root="data_cache/CIFAR-100-C", corruptions=corrs3, batch_size=200, severity=5, num_cycles=1, shuffle=True, seed=0), 25)
    print(f"Preloaded {len(c10)}+{len(c10_imb)}+{len(c100)} batches.", flush=True)

    configs = [
        ("v1_baseline", dict(lr=1e-3, lam=1.0, anchor_gamma=0.05, reset_every=250, steps=1)),
        ("noflip_rel_ema_lr2e3", dict(lr=2e-3, lam=1.0, anchor_gamma=0.05, reset_every=150, steps=1, use_flip=False, use_reliable=True, ema_alpha=0.8)),
        ("flip_rel_ema_lr15e3", dict(lr=1.5e-3, lam=1.0, anchor_gamma=0.05, reset_every=150, steps=1, use_flip=True, use_reliable=True, ema_alpha=0.8, flip_cons_w=0.5)),
        ("flip_rel_ema_steps2", dict(lr=1.5e-3, lam=1.0, anchor_gamma=0.05, reset_every=150, steps=2, use_flip=True, use_reliable=True, ema_alpha=0.85, flip_cons_w=0.5)),
        ("flip_rel_ema_mem_bn1", dict(lr=1.5e-3, lam=1.0, anchor_gamma=0.05, reset_every=150, steps=1, use_flip=True, use_reliable=True, ema_alpha=0.8, bn_nu=1.0, mem_per_class=8, im_on_mem=True, flip_cons_w=0.5)),
        ("flip_rel_ema_mem_bn06", dict(lr=1.5e-3, lam=1.0, anchor_gamma=0.05, reset_every=150, steps=1, use_flip=True, use_reliable=True, ema_alpha=0.8, bn_nu=0.6, mem_per_class=8, im_on_mem=True, flip_cons_w=0.5)),
    ]

    for name, kw in configs:
        t0 = time.time()
        a10 = eval_cached(m10, c10, 10, dev, **kw)
        a10_imb = eval_cached(m10, c10_imb, 10, dev, **kw)
        kw100 = dict(kw)
        if kw100.get("mem_per_class", 0) > 0:
            kw100["mem_per_class"] = 2
        a100 = eval_cached(m100, c100, 100, dev, **kw100)
        print(f"RESULT {name:24s} | C10-C={a10*100:5.2f}% | Imb={a10_imb*100:5.2f}% | C100-C={a100*100:5.2f}% | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
