"""scripts/analyze_confusion.cycle_stats on matrices whose answer is known."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_confusion import cycle_stats  # noqa: E402


def test_identity_is_perfect() -> None:
    s = cycle_stats(np.eye(10) * 100)
    assert s["acc"] == 1.0 and s["perm_acc"] == 1.0 and s["gap"] == 0.0 and s["n_modal"] == 10 and s["top5_off"] == 0.0


def test_cyclic_shift_is_wrong_but_structured() -> None:
    cm = np.roll(np.eye(10) * 100, 1, axis=1)             # class i always predicted as i+1
    s = cycle_stats(cm)
    assert s["acc"] == 0.0 and s["perm_acc"] == 1.0 and s["gap"] == 1.0 and s["n_modal"] == 10 and s["row_max"] == 1.0
    assert abs(s["max_pred"] - 0.1) < 1e-12


def test_uniform_confusion_has_no_structure() -> None:
    s = cycle_stats(np.ones((10, 10)) * 50)
    assert abs(s["acc"] - 0.1) < 1e-12 and abs(s["perm_acc"] - 0.1) < 1e-12 and abs(s["row_max"] - 0.1) < 1e-12


def test_error_concentration_and_pairs() -> None:
    cm = np.eye(10) * 90
    cm[3, 5] = 10                                          # cat -> dog is the only error
    s = cycle_stats(cm)
    assert s["top5_off"] == 1.0 and s["top_pairs"][0][:2] == ("cat", "dog") and abs(s["acc"] - 900 / 910) < 1e-12 and s["gap"] == 0.0
