from functools import partial

from src.metrics.entropy import info_max_loss
from src.tta.base import TTAMethod
from src.tta.cotta import CoTTA
from src.tta.eata import EATA
from src.tta.reset import PeriodicReset
from src.tta.rotta import RoTTA
from src.tta.sar import SAR
from src.tta.source import BNAdapt, Source
from src.tta.stable_tta import StaBLETTA
from src.tta.tent import Tent

__all__ = [
    "TTAMethod",
    "Source",
    "BNAdapt",
    "Tent",
    "EATA",
    "SAR",
    "CoTTA",
    "RoTTA",
    "StaBLETTA",
    "PeriodicReset",
    "build_method",
]


def _maybe_wrap_reset(method: TTAMethod, tta_cfg: dict) -> TTAMethod:
    period = tta_cfg.get("reset_every")
    return PeriodicReset(method, int(period), int(tta_cfg.get("reset_offset", 0))) if period else method


def build_method(name: str, model, tta_cfg: dict):
    """Factory used by scripts/run_stream.py. `tta_cfg` is the resolved `tta.<name>` section (may be empty).

    `name` is just a label (it names the results folder); the algorithm is `tta_cfg["kind"]`, default = `name`.
    Supported kinds:
      - "source", "bn_adapt"
      - "tent"  : lam, reset_every, reset_offset, optimizer, lr, betas, momentum, weight_decay, steps
      - "eata"  : optimizer, lr, momentum, betas, weight_decay, e_margin, d_margin, fisher_alpha, steps
      - "sar"   : optimizer, lr, momentum, betas, weight_decay, rho, margin_e0, reset_constant_ema, steps
      - "cotta" : optimizer, lr, momentum, betas, weight_decay, mt_alpha, rst_prob, ap_thresh, n_aug, adapt_all, steps
      - "rotta" : optimizer, lr, momentum, betas, weight_decay, nu, alpha, capacity, update_frequency, steps
    """
    kind = tta_cfg.get("kind", name)
    if kind == "source":
        return Source(model)
    if kind == "bn_adapt":
        return BNAdapt(model)
    if kind == "tent":
        optimizer = str(tta_cfg.get("optimizer", "adam"))
        lr = tta_cfg.get("lr", 1e-3 if optimizer == "adam" else None)
        if lr is None:
            raise ValueError(f"tta.{name}.lr is not set. For the SGD arm choose lr < 2/lambda_max from "
                             "scripts/measure_curvature.py and pass it explicitly (override tta.<name>.lr=...).")
        lam = float(tta_cfg.get("lam", 0.0))
        method = Tent(model, lr=float(lr), betas=tuple(tta_cfg.get("betas", (0.9, 0.999))),
                      weight_decay=float(tta_cfg.get("weight_decay", 0.0)), steps=int(tta_cfg.get("steps", 1)),
                      optimizer=optimizer, momentum=float(tta_cfg.get("momentum", 0.0)),
                      loss_fn=partial(info_max_loss, lam=lam) if lam != 0.0 else None)  # lam=0 -> exactly Phase 3's TENT
        return _maybe_wrap_reset(method, tta_cfg)
    if kind == "eata":
        optimizer = str(tta_cfg.get("optimizer", "sgd"))
        lr = float(tta_cfg.get("lr", 2.5e-4 if optimizer == "sgd" else 1e-3))
        method = EATA(
            model,
            lr=lr,
            optimizer=optimizer,
            momentum=float(tta_cfg.get("momentum", 0.9)),
            betas=tuple(tta_cfg.get("betas", (0.9, 0.999))),
            weight_decay=float(tta_cfg.get("weight_decay", 0.0)),
            e_margin=tta_cfg.get("e_margin"),
            d_margin=float(tta_cfg.get("d_margin", 0.05)),
            fisher_alpha=float(tta_cfg.get("fisher_alpha", 2000.0)),
            steps=int(tta_cfg.get("steps", 1)),
        )
        return _maybe_wrap_reset(method, tta_cfg)
    if kind == "sar":
        optimizer = str(tta_cfg.get("optimizer", "sgd"))
        lr = float(tta_cfg.get("lr", 2.5e-4 if optimizer == "sgd" else 1e-3))
        method = SAR(
            model,
            lr=lr,
            optimizer=optimizer,
            momentum=float(tta_cfg.get("momentum", 0.9)),
            betas=tuple(tta_cfg.get("betas", (0.9, 0.999))),
            weight_decay=float(tta_cfg.get("weight_decay", 0.0)),
            rho=float(tta_cfg.get("rho", 0.05)),
            margin_e0=tta_cfg.get("margin_e0"),
            reset_constant_ema=float(tta_cfg.get("reset_constant_ema", 0.2)),
            steps=int(tta_cfg.get("steps", 1)),
        )
        return _maybe_wrap_reset(method, tta_cfg)
    if kind == "cotta":
        optimizer = str(tta_cfg.get("optimizer", "adam"))
        lr = float(tta_cfg.get("lr", 1e-3))
        method = CoTTA(
            model,
            lr=lr,
            optimizer=optimizer,
            momentum=float(tta_cfg.get("momentum", 0.9)),
            betas=tuple(tta_cfg.get("betas", (0.9, 0.999))),
            weight_decay=float(tta_cfg.get("weight_decay", 0.0)),
            mt_alpha=float(tta_cfg.get("mt_alpha", 0.999)),
            rst_prob=float(tta_cfg.get("rst_prob", 0.01)),
            ap_thresh=float(tta_cfg.get("ap_thresh", 0.92)),
            n_aug=int(tta_cfg.get("n_aug", 8)),
            adapt_all=bool(tta_cfg.get("adapt_all", False)),
            steps=int(tta_cfg.get("steps", 1)),
        )
        return _maybe_wrap_reset(method, tta_cfg)
    if kind == "rotta":
        optimizer = str(tta_cfg.get("optimizer", "adam"))
        lr = float(tta_cfg.get("lr", 1e-3))
        method = RoTTA(
            model,
            lr=lr,
            optimizer=optimizer,
            momentum=float(tta_cfg.get("momentum", 0.9)),
            betas=tuple(tta_cfg.get("betas", (0.9, 0.999))),
            weight_decay=float(tta_cfg.get("weight_decay", 0.0)),
            nu=float(tta_cfg.get("nu", 0.05)),
            alpha=float(tta_cfg.get("alpha", 0.999)),
            capacity=int(tta_cfg.get("capacity", 64)),
            update_frequency=int(tta_cfg.get("update_frequency", 1)),
            steps=int(tta_cfg.get("steps", 1)),
        )
        return _maybe_wrap_reset(method, tta_cfg)
    if kind == "stable_tta":
        optimizer = str(tta_cfg.get("optimizer", "adam"))
        lr = float(tta_cfg.get("lr", 1e-3))
        method = StaBLETTA(
            model,
            lr=lr,
            optimizer=optimizer,
            momentum=float(tta_cfg.get("momentum", 0.0)),
            betas=tuple(tta_cfg.get("betas", (0.9, 0.999))),
            weight_decay=float(tta_cfg.get("weight_decay", 0.0)),
            lam=float(tta_cfg.get("lam", 1.0)),
            anchor_gamma=float(tta_cfg.get("anchor_gamma", 0.05)),
            max_steps_between_resets=int(tta_cfg.get("max_steps_between_resets", 250)),
            min_h_ratio=float(tta_cfg.get("min_h_ratio", 0.75)),
            max_top_frac=float(tta_cfg.get("max_top_frac", 0.45)),
            steps=int(tta_cfg.get("steps", 1)),
            use_flip=bool(tta_cfg.get("use_flip", False)),
            use_reliable=bool(tta_cfg.get("use_reliable", False)),
            ema_alpha=float(tta_cfg.get("ema_alpha", 0.0)),
            mem_per_class=int(tta_cfg.get("mem_per_class", 0)),
            im_on_mem=bool(tta_cfg.get("im_on_mem", False)),
            e_margin_ratio=float(tta_cfg.get("e_margin_ratio", 0.4)),
        )
        return _maybe_wrap_reset(method, tta_cfg)
    raise ValueError(f"Unknown method kind {kind!r} (have: source, bn_adapt, tent, eata, sar, cotta, rotta, stable_tta)")
