"""Tests for multi-dataset corruption loaders, imbalanced streams, and model loader extensions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.corruptions import load_dataset_segment
from src.data.stream import StreamSpec, iter_stream

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from src.models.loader import NormalizedWrapper, load_source_model  # noqa: E402
from src.models.resnet_cifar import ResNet18CIFAR  # noqa: E402


def _make_fake_cifar_c(root: Path, n_per_sev: int = 40, num_classes: int = 10) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    labels = np.tile(np.arange(num_classes, dtype=np.int64), n_per_sev // num_classes + 1)[:n_per_sev]
    np.save(root / "labels.npy", np.tile(labels, 5))
    for name in ("gaussian_noise", "shot_noise"):
        arr = rng.integers(0, 255, size=(5 * n_per_sev, 32, 32, 3), dtype=np.uint8)
        np.save(root / f"{name}.npy", arr)


def _make_fake_imagefolder(folder: Path, n_classes: int = 3, per_class: int = 2, size: int = 64) -> None:
    for c in range(n_classes):
        cdir = folder / f"cls_{c:03d}"
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = np.full((size, size, 3), (c * 50 + i * 10) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"img_{i}.png")


def test_cifar100c_and_ccc_loaders(tmp_path: Path) -> None:
    c100 = tmp_path / "CIFAR-100-C"
    _make_fake_cifar_c(c100, n_per_sev=100, num_classes=100)
    x, y = load_dataset_segment("cifar100c", c100, "gaussian_noise", severity=3, n_per_severity=100)
    assert x.shape == (100, 32, 32, 3) and x.dtype == np.uint8
    assert set(y.tolist()) == set(range(100))

    # CCC mode on .npy layout cycles severities deterministically
    spec = StreamSpec(
        data_root=str(c100),
        corruptions=("gaussian_noise", "shot_noise"),
        num_cycles=2,
        batch_size=50,
        n_per_severity=100,
        dataset="ccc",
        ccc_severities=(1, 3, 5),
    )
    batches = list(iter_stream(spec))
    assert len(batches) == 8
    assert batches[0].x.shape == (50, 32, 32, 3)


def test_imagenetc_and_imagenetr_loaders(tmp_path: Path) -> None:
    inc = tmp_path / "ImageNet-C"
    _make_fake_imagefolder(inc / "gaussian_noise" / "5", n_classes=4, per_class=2, size=48)
    x, y = load_dataset_segment("imagenetc", inc, "gaussian_noise", severity=5, image_size=32)
    assert x.shape == (8, 32, 32, 3) and x.dtype == np.uint8
    assert y.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]

    inr = tmp_path / "ImageNet-R"
    _make_fake_imagefolder(inr, n_classes=3, per_class=3, size=48)
    xr, yr = load_dataset_segment("imagenetr", inr, "ignored", severity=1, image_size=32)
    assert xr.shape == (9, 32, 32, 3)
    assert yr.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_imbalanced_stream_skews_class_counts(tmp_path: Path) -> None:
    c10 = tmp_path / "CIFAR-10-C"
    _make_fake_cifar_c(c10, n_per_sev=200, num_classes=10)
    spec = StreamSpec(
        data_root=str(c10),
        corruptions=("gaussian_noise",),
        severity=5,
        num_cycles=1,
        batch_size=200,
        n_per_severity=200,
        imbalance_alpha=0.1,
        seed=42,
    )
    b = next(iter_stream(spec))
    counts = np.bincount(b.y, minlength=10)
    # Under small Dirichlet alpha=0.1, max class share should be heavily skewed (> 0.25 vs balanced 0.10)
    assert counts.max() / len(b.y) > 0.25


def test_resnet18_100_classes_and_torchvision_unpretrained(tmp_path: Path) -> None:
    m100 = ResNet18CIFAR(num_classes=100)
    ckpt = tmp_path / "r18_100.pt"
    torch.save({"model": m100.state_dict(), "test_acc": 0.72}, ckpt)
    loaded, info = load_source_model({"source": "checkpoint", "checkpoint": str(ckpt), "num_classes": 100},
                                      torch.device("cpu"))
    assert info["num_classes"] == 100
    assert loaded(torch.rand(2, 3, 32, 32)).shape == (2, 100)

    tv_model, tv_info = load_source_model({"source": "torchvision", "name": "resnet18", "pretrained": False},
                                          torch.device("cpu"))
    assert isinstance(tv_model, NormalizedWrapper)
    assert tv_info["name"] == "resnet18" and tv_info["pretrained"] is False
    assert tv_model(torch.rand(2, 3, 64, 64)).shape == (2, 1000)
