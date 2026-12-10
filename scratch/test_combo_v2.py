"""Compare fast batched combo vs flip-consistency combo on 75-batch C10-C, Imbalanced, C100-C."""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from scratch.ablate_stable_v2 import FastBalancedBuffer, eval_cached, preload_trimmed
from src.data.cifar10c import CORRUPTIONS_15
from src.data.stream import StreamSpec
from src.data.tensors import to_tensor
from src.metrics.entropy import entropy_from_logits, marginal_entropy_from_logits
from src.models.bn import collect_bn_params, configure_model_for_tta
from src.models.loader import load_source_model
from src.tta.tent import make_optimizer
from src.utils.seeding import seed_everything


class StaBLECombo(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        num_classes: int = 10,
        lr: float = 1.5e-3,
        lam: float = 1.0,
        anchor_gamma: float = 0.05,
        reset_every: int = 150,
        steps: int = 2,
        ema_alpha: float = 0.85,
        mem_per_class: int = 8,
        flip_cons_w: float = 0.0,
    ) -> None:
        super().__init__()
        self.model = configure_model_for_tta(model)
        self.params, _ = collect_bn_params(self.model)
        self.num_classes = num_classes
        self.lam = lam
        self.anchor_gamma = anchor_gamma
        self.reset_every = reset_every
        self.steps = steps
        self.ema_alpha = ema_alpha
        self.flip_cons_w = flip_cons_w
        self.optimizer = make_optimizer(self.params, "adam", lr, (0.9, 0.999), 0.0, 0.0)
        self._state0 = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._opt0 = copy.deepcopy(self.optimizer.state_dict())
        self._anchor = [p.detach().clone() for p in self.params]
        self._ema_params = [p.detach().clone() for p in self.params]
        self.mem = FastBalancedBuffer(num_classes=num_classes, per_class=mem_per_class)
        self.steps_since_reset = 0

    def reset(self) -> None:
        self.model.load_state_dict(self._state0)
        self.optimizer.load_state_dict(copy.deepcopy(self._opt0))
        self._ema_params = [p.detach().clone() for p in self.params]
        self.steps_since_reset = 0

    @torch.no_grad()
    def _predict(self, x: Tensor) -> Tensor:
        saved = [p.detach().clone() for p in self.params]
        for p, pe in zip(self.params, self._ema_params):
            p.copy_(pe)
        xf = torch.flip(x, dims=[-1])
        logits_all = self.model(torch.cat([x, xf], dim=0))
        b = x.shape[0]
        p = 0.5 * (F.softmax(logits_all[:b], dim=-1) + F.softmax(logits_all[b:], dim=-1))
        for p_cur, ps in zip(self.params, saved):
            p_cur.copy_(ps)
        return torch.log(p.clamp_min(1e-8))

    def forward(self, x: Tensor) -> Tensor:
        if self.reset_every > 0 and self.steps_since_reset >= self.reset_every:
            self.reset()
        first = self._predict(x)
        with torch.no_grad():
            self.mem.update(x, first.argmax(dim=-1), entropy_from_logits(first))
        mem_x = self.mem.sample()
        b = x.shape[0]
        e0 = 0.4 * math.log(max(2, self.num_classes))

        for _ in range(self.steps):
            if mem_x is not None and mem_x.shape[0] >= self.num_classes:
                both = self.model(torch.cat([x, mem_x], dim=0))
                logits, mem_logits = both[:b], both[b:]
                ent = entropy_from_logits(logits)
                w = torch.exp(-(ent.detach() - e0)) * (ent.detach() < e0).float()
                if w.sum() < 1e-6:
                    w = F.softmax(-ent.detach(), dim=0) * b
                loss_ent = (w * ent).sum() / w.sum().clamp_min(1e-6)
                mem_ent = entropy_from_logits(mem_logits).mean()
                h_bar_mem = marginal_entropy_from_logits(mem_logits)
                loss = 0.5 * loss_ent + 0.5 * mem_ent - self.lam * h_bar_mem
            else:
                logits = self.model(x)
                ent = entropy_from_logits(logits)
                w = torch.exp(-(ent.detach() - e0)) * (ent.detach() < e0).float()
                if w.sum() < 1e-6:
                    w = F.softmax(-ent.detach(), dim=0) * b
                loss = (w * ent).sum() / w.sum().clamp_min(1e-6) - self.lam * marginal_entropy_from_logits(logits)

            if self.flip_cons_w > 0.0:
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
            with torch.no_grad():
                for pe, p in zip(self._ema_params, self.params):
                    pe.mul_(self.ema_alpha).add_(p.detach(), alpha=1.0 - self.ema_alpha)

        self.steps_since_reset += 1
        return first


def run_one(m_base, stream, num_classes, dev, **kw) -> float:
    m = StaBLECombo(copy.deepcopy(m_base), num_classes=num_classes, **kw).to(dev)
    errs, tot = 0, 0
    for x_np, y_np in stream:
        logits = m(to_tensor(x_np, dev, "nchw")).cpu().numpy()
        errs += int((logits.argmax(1) != y_np).sum())
        tot += len(y_np)
    return 1.0 - errs / tot


def main() -> None:
    seed_everything(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m10, _ = load_source_model({"source": "checkpoint", "checkpoint": "checkpoints/resnet18_cifar10_seed0.pt", "num_classes": 10}, dev)
    m100, _ = load_source_model({"source": "checkpoint", "checkpoint": "checkpoints/resnet18_cifar100_seed0.pt", "num_classes": 100}, dev)
    corrs3 = ("gaussian_noise", "defocus_blur", "contrast")
    c10 = preload_trimmed(StreamSpec(dataset="cifar10c", data_root="data_cache/CIFAR-10-C", corruptions=corrs3, batch_size=200, severity=5, num_cycles=1, shuffle=True, seed=0), 25)
    c10_imb = preload_trimmed(StreamSpec(dataset="cifar10c", data_root="data_cache/CIFAR-10-C", corruptions=corrs3, batch_size=200, severity=5, num_cycles=1, shuffle=True, imbalance_alpha=0.5, seed=0), 25)
    c100 = preload_trimmed(StreamSpec(dataset="cifar100c", data_root="data_cache/CIFAR-100-C", corruptions=corrs3, batch_size=200, severity=5, num_cycles=1, shuffle=True, seed=0), 25)

    for name, kw in [
        ("combo_batched_no_flipcons_s2", dict(steps=2, flip_cons_w=0.0, mem_per_class=8, lr=1.5e-3)),
        ("combo_batched_flipcons_s2", dict(steps=2, flip_cons_w=0.5, mem_per_class=8, lr=1.5e-3)),
        ("combo_batched_no_flipcons_s1", dict(steps=1, flip_cons_w=0.0, mem_per_class=8, lr=2.0e-3)),
    ]:
        t0 = time.time()
        a10 = run_one(m10, c10, 10, dev, **kw)
        a_imb = run_one(m10, c10_imb, 10, dev, **kw)
        kw100 = dict(kw, mem_per_class=2)
        a100 = run_one(m100, c100, 100, dev, **kw100)
        print(f"RESULT {name:28s} | C10={a10*100:5.2f}% | Imb={a_imb*100:5.2f}% | C100={a100*100:5.2f}% | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
