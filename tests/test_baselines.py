"""Tests for EATA, SAR, CoTTA, RoTTA baselines and factory registration (CPU, tiny network)."""
from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from src.tta import CoTTA, EATA, PeriodicReset, RoTTA, SAR, StaBLETTA, build_method  # noqa: E402
from src.tta.eata import compute_bn_fisher  # noqa: E402


def _tiny(seed: int = 0, num_classes: int = 5) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, num_classes),
    ).eval()


def _batch(seed: int = 1, n: int = 16) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, 8, 8, generator=g)


def _snapshot(m: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


@pytest.mark.parametrize("kind", ["eata", "sar", "cotta", "rotta"])
def test_baseline_returns_pre_update_logits_and_resets(kind: str) -> None:
    m = _tiny()
    cfg = {"kind": kind}
    if kind == "eata":
        cfg.update({"e_margin": 10.0, "d_margin": 0.99})  # ensure sample selection fires on random logits
    elif kind == "sar":
        cfg.update({"margin_e0": 10.0, "reset_constant_ema": 0.0})
    elif kind == "cotta":
        cfg.update({"n_aug": 2, "ap_thresh": 0.99})
    elif kind == "rotta":
        cfg.update({"capacity": 16, "update_frequency": 1})

    tta = build_method(kind, copy.deepcopy(m), cfg)
    x = _batch(seed=2)

    # First call must match pre-update forward pass
    with torch.no_grad():
        ref_model = tta.ema_model if kind == "rotta" else tta.model
        expected = copy.deepcopy(ref_model)(x)
    out = tta(x)
    assert out.shape == (16, 5)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, expected, atol=1e-5)

    # A second call with a new batch should run cleanly and reset restores source parameters
    tta(_batch(seed=3))
    snap0 = copy.deepcopy(tta._model_state0)
    tta.reset()
    after = _snapshot(tta.model)
    for k in snap0:
        assert torch.allclose(snap0[k], after[k], atol=1e-6)


def test_eata_with_fisher_regularisation() -> None:
    m = _tiny()
    fishers = compute_bn_fisher(copy.deepcopy(m), [_batch(seed=10), _batch(seed=11)])
    assert len(fishers) == 4
    eata = EATA(m, lr=1e-2, optimizer="sgd", e_margin=10.0, d_margin=0.99, fisher_alpha=100.0, fishers=fishers)
    out = eata(_batch(seed=12))
    assert out.shape == (16, 5) and torch.isfinite(out).all()
    assert eata.num_samples_update_1 > 0


def test_sar_auto_reset_when_entropy_below_threshold() -> None:
    m = _tiny()
    # Set huge reset_constant_ema so auto-reset triggers immediately after first SAM step
    sar = SAR(m, lr=1e-2, optimizer="sgd", margin_e0=10.0, reset_constant_ema=10.0)
    sar(_batch(seed=5))
    assert sar.n_auto_resets == 1
    assert sar.ema is None


def test_cotta_stochastic_restore_and_adapt_all_option() -> None:
    m = _tiny()
    cotta_bn = CoTTA(copy.deepcopy(m), n_aug=2, adapt_all=False)
    cotta_all = CoTTA(copy.deepcopy(m), n_aug=2, adapt_all=True)
    assert cotta_all.n_adapted_params > cotta_bn.n_adapted_params
    out = cotta_bn(_batch(seed=7))
    assert out.shape == (16, 5) and torch.isfinite(out).all()


def test_rotta_memory_capacity_bounded() -> None:
    m = _tiny()
    rotta = RoTTA(m, capacity=10, update_frequency=1)
    for s in range(4):
        out = rotta(_batch(seed=20 + s, n=8))
        assert out.shape == (8, 5) and torch.isfinite(out).all()
    assert rotta.memory is not None and len(rotta.memory.data) == 10


def test_periodic_reset_wraps_new_baselines() -> None:
    m = _tiny()
    wrapped = build_method("eata_T2", m, {"kind": "eata", "reset_every": 2, "e_margin": 10.0})
    assert isinstance(wrapped, PeriodicReset)
    for s in range(3):
        wrapped(_batch(seed=30 + s))
    assert wrapped.n_resets == 1


def test_stable_tta_pre_update_anchor_and_horizon_reset() -> None:
    m = _tiny()
    st = build_method(
        "stable_tta",
        copy.deepcopy(m),
        {"kind": "stable_tta", "max_steps_between_resets": 2, "anchor_gamma": 0.1, "min_h_ratio": 0.0, "max_top_frac": 1.01},
    )
    assert isinstance(st, StaBLETTA)
    x = _batch(seed=40)
    with torch.no_grad():
        expected = copy.deepcopy(st.model)(x)
    out = st(x)
    assert torch.allclose(out, expected, atol=1e-5)
    st(_batch(seed=41))
    assert st.steps_since_reset == 2
    st(_batch(seed=42))  # hits max_steps_between_resets=2 -> resets before updating
    assert st.n_resets >= 1
    assert st.steps_since_reset == 1

    # Verify adaptive reset fires on skewed random predictions when max_top_frac is tight
    st_adapt = build_method("stable_tta", copy.deepcopy(m), {"kind": "stable_tta", "max_steps_between_resets": 100, "max_top_frac": 0.25})
    st_adapt(_batch(seed=40))
    st_adapt(_batch(seed=41))
    assert st_adapt.n_adaptive_resets >= 1


def test_stable_tta_v2_replay_ema_flip_and_reliable() -> None:
    m = _tiny(num_classes=5)
    st = build_method(
        "stable_tta",
        copy.deepcopy(m),
        {
            "kind": "stable_tta",
            "lr": 3e-3,
            "anchor_gamma": 0.03,
            "max_steps_between_resets": 4,
            "use_flip": True,
            "use_reliable": True,
            "ema_alpha": 0.75,
            "mem_per_class": 2,
            "im_on_mem": True,
        },
    )
    assert isinstance(st, StaBLETTA)
    for s in range(3):
        out = st(_batch(seed=50 + s, n=12))
        assert out.shape == (12, 5) and torch.isfinite(out).all()
    assert st.mem is not None and st.mem.sample() is not None
    st.reset()
    assert len(st.mem.slots) == 0
