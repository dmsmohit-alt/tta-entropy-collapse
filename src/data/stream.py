"""Continual-shift stream builder: corruptions concatenated in sequence, repeated for many cycles.

One cycle = the chosen corruptions one after another (each: all 10k test images at one severity,
in batches). `num_cycles` repeats the whole sequence to make long streams, which is where
entropy-minimisation collapse is expected to show up.

Design decisions (comments are for the learning notes):
- Images inside a (cycle, corruption) segment are shuffled with a generator seeded by (seed, cycle,
  corruption index): different seeds give different batches, so "mean +/- std over seeds" is meaningful;
  the same seed always gives the identical stream (reproducible and identical across methods).
- `drop_last`: the incomplete final batch of a segment is dropped (10000 // batch_size full batches),
  because BatchNorm statistics from a tiny batch are noisy. With batch_size=200 nothing is dropped.
- Yields uint8 NHWC numpy; conversion to float tensors happens in the runner (this module needs no torch).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from src.data.cifar10c import CORRUPTIONS_15, N_PER_SEVERITY
from src.data.corruptions import load_dataset_segment


@dataclass(frozen=True)
class StreamSpec:
    data_root: str
    corruptions: tuple[str, ...] = CORRUPTIONS_15
    severity: int = 5
    num_cycles: int = 1
    batch_size: int = 200
    shuffle: bool = True
    seed: int = 0
    max_steps: int | None = None
    n_per_severity: int = N_PER_SEVERITY   # only tests change this
    dataset: str = "cifar10c"              # cifar10c | cifar100c | imagenetc | imagenetr | imagenetsketch | ccc
    image_size: int = 224                  # used for ImageNet-scale datasets
    imbalance_alpha: float | None = None   # Dirichlet alpha for class-imbalanced stream ablation (None = balanced)
    ccc_severities: tuple[int, ...] = (1, 2, 3, 4, 5, 4, 3, 2)  # severity schedule when dataset == "ccc"


@dataclass
class Batch:
    step: int            # global batch index, 0-based, across all cycles
    cycle: int
    corruption_idx: int  # position inside the cycle
    corruption: str
    x: np.ndarray        # uint8 (B, H, W, 3)
    y: np.ndarray        # int64 (B,)


def batches_per_segment(spec: StreamSpec) -> int:
    return spec.n_per_severity // spec.batch_size


def steps_per_cycle(spec: StreamSpec) -> int:
    return len(spec.corruptions) * batches_per_segment(spec)


def total_steps(spec: StreamSpec) -> int:
    full = spec.num_cycles * steps_per_cycle(spec)
    return full if spec.max_steps is None else min(full, spec.max_steps)


def _segment_order(y: np.ndarray, rng: np.random.Generator, shuffle: bool, imbalance_alpha: float | None) -> np.ndarray:
    n = len(y)
    if imbalance_alpha is None:
        return rng.permutation(n) if shuffle else np.arange(n)
    if imbalance_alpha <= 0.0:
        raise ValueError(f"imbalance_alpha must be > 0, got {imbalance_alpha}")
    classes = np.unique(y)
    priors = rng.dirichlet(np.full(len(classes), imbalance_alpha, dtype=np.float64))
    weights = np.zeros(n, dtype=np.float64)
    for cls, p in zip(classes, priors):
        mask = y == cls
        weights[mask] = p / max(1, int(mask.sum()))
    weights /= weights.sum()
    return rng.choice(n, size=n, replace=True, p=weights)


def iter_stream(spec: StreamSpec) -> Iterator[Batch]:
    """Yield the stream batch by batch (deterministic given the spec)."""
    if spec.batch_size <= 0 or batches_per_segment(spec) == 0:
        raise ValueError(f"batch_size={spec.batch_size} must be in 1..{spec.n_per_severity}")
    step = 0
    is_ccc = spec.dataset.lower().replace("-", "").replace("_", "") == "ccc"
    for cycle in range(spec.num_cycles):
        for ci, name in enumerate(spec.corruptions):
            sev = spec.ccc_severities[(cycle * len(spec.corruptions) + ci) % len(spec.ccc_severities)] if is_ccc else spec.severity
            x, y = load_dataset_segment(
                spec.dataset,
                spec.data_root,
                name,
                sev,
                n_per_severity=spec.n_per_severity,
                image_size=spec.image_size,
            )
            n_seg = len(y)
            n_batches = n_seg // spec.batch_size
            rng = np.random.default_rng([spec.seed, cycle, ci])
            order = _segment_order(y, rng, spec.shuffle, spec.imbalance_alpha)
            for b in range(n_batches):
                if spec.max_steps is not None and step >= spec.max_steps:
                    return
                idx = np.sort(order[b * spec.batch_size:(b + 1) * spec.batch_size])  # batch is a set: sort is harmless
                yield Batch(step, cycle, ci, name, x[idx], y[idx])
                step += 1


def spec_from_cfg(cfg: dict[str, Any], seed: int) -> StreamSpec:
    """Build a StreamSpec from the resolved config (`stream.*`, `data.root`)."""
    s = cfg["stream"]
    d = cfg["data"]
    names = tuple(s["corruptions"]) if s.get("corruptions") else CORRUPTIONS_15[: int(s["num_corruptions"])]
    return StreamSpec(
        data_root=d["root"], corruptions=names, severity=int(s["severity"]),
        num_cycles=int(s["num_cycles"]), batch_size=int(s["batch_size"]),
        shuffle=bool(s.get("shuffle", True)), seed=int(seed),
        max_steps=None if s.get("max_steps") is None else int(s["max_steps"]),
        dataset=str(d.get("dataset", "cifar10c")),
        image_size=int(d.get("image_size", 224)),
        imbalance_alpha=None if s.get("imbalance_alpha") is None else float(s["imbalance_alpha"]),
        ccc_severities=tuple(int(v) for v in s.get("ccc_severities", (1, 2, 3, 4, 5, 4, 3, 2))),
    )
