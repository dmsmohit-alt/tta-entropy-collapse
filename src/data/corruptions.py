"""Multi-dataset corruption & continual-shift loaders (CIFAR-10-C, CIFAR-100-C, ImageNet-C/R/Sketch, CCC).

All segment loaders return `(x, y)` with:
  - `x`: contiguous `uint8` NHWC numpy array `(N, H, W, 3)`
  - `y`: `int64` numpy array `(N,)`

This keeps the streaming runner (`scripts/run_stream.py`) and `to_tensor` layout handling identical across datasets.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.cifar10c import CORRUPTIONS_15, N_PER_SEVERITY, N_SEVERITIES, load_corruption

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jpeg"}


def load_cifar_c(
    root: str | Path,
    name: str,
    severity: int,
    n_per_severity: int = N_PER_SEVERITY,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one corruption and severity from CIFAR-10-C or CIFAR-100-C (identical .npy layout)."""
    return load_corruption(root, name, severity, n_per_severity=n_per_severity)


def _load_image_rgb_nhwc(path: Path, size: int = 224, resize_short: int = 256) -> np.ndarray:
    """Load an image file, resize short side to `resize_short` (or `size` if equal), center-crop to `size`x`size`."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w != size or h != size:
            if resize_short > size:
                if w < h:
                    nw, nh = resize_short, int(round(h * resize_short / w))
                else:
                    nh, nw = resize_short, int(round(w * resize_short / h))
                im = im.resize((nw, nh), Image.BILINEAR)
            else:
                im = im.resize((size, size), Image.BILINEAR)
            w, h = im.size
            left = max(0, (w - size) // 2)
            top = max(0, (h - size) // 2)
            im = im.crop((left, top, left + size, top + size))
        return np.asarray(im, dtype=np.uint8)


def load_imagefolder(
    folder: str | Path,
    image_size: int = 224,
    max_images: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a class-subdivided image directory `<folder>/<class_name>/*` into uint8 NHWC + int64 labels."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"ImageFolder directory not found: {root}")
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {root}")

    images: list[np.ndarray] = []
    labels: list[int] = []
    resize_short = 256 if image_size == 224 else image_size
    for cls_idx, cls_dir in enumerate(class_dirs):
        files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for fp in files:
            images.append(_load_image_rgb_nhwc(fp, size=image_size, resize_short=resize_short))
            labels.append(cls_idx)
            if max_images is not None and len(images) >= max_images:
                return np.ascontiguousarray(np.stack(images, axis=0)), np.asarray(labels, dtype=np.int64)
    if not images:
        raise ValueError(f"No image files found under {root}")
    return np.ascontiguousarray(np.stack(images, axis=0)), np.asarray(labels, dtype=np.int64)


def load_imagenetc(
    root: str | Path,
    corruption: str,
    severity: int,
    image_size: int = 224,
    max_images: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ImageNet-C `<root>/<corruption>/<severity>/<synset>/*.JPEG`."""
    if not 1 <= severity <= N_SEVERITIES:
        raise ValueError(f"severity must be in 1..{N_SEVERITIES}, got {severity}")
    seg_dir = Path(root) / corruption / str(severity)
    return load_imagefolder(seg_dir, image_size=image_size, max_images=max_images)


def load_dataset_segment(
    dataset: str,
    root: str | Path,
    corruption: str,
    severity: int,
    n_per_severity: int = N_PER_SEVERITY,
    image_size: int = 224,
    max_images: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch segment loading by `dataset` in {cifar10c, cifar100c, imagenetc, imagenetr, imagenetsketch, ccc}."""
    ds = dataset.lower().replace("-", "").replace("_", "")
    if ds in ("cifar10c", "cifar100c"):
        return load_cifar_c(root, corruption, severity, n_per_severity=n_per_severity)
    if ds == "imagenetc":
        return load_imagenetc(root, corruption, severity, image_size=image_size, max_images=max_images)
    if ds in ("imagenetr", "imagenetsketch"):
        return load_imagefolder(root, image_size=image_size, max_images=max_images)
    if ds == "ccc":
        root_p = Path(root)
        # Support either ImageNet-C/CCC folder layout `<root>/<corruption>/<severity>/<class>` or CIFAR-C `.npy` layout
        if (root_p / f"{corruption}.npy").exists():
            return load_cifar_c(root_p, corruption, severity, n_per_severity=n_per_severity)
        seg_dir = root_p / corruption / str(severity)
        if seg_dir.exists():
            return load_imagefolder(seg_dir, image_size=image_size, max_images=max_images)
        return load_imagefolder(root_p / corruption, image_size=image_size, max_images=max_images)
    raise ValueError(
        f"Unsupported dataset {dataset!r}. Expected one of: cifar10c, cifar100c, imagenetc, imagenetr, imagenetsketch, ccc."
    )


__all__ = [
    "CORRUPTIONS_15",
    "N_PER_SEVERITY",
    "N_SEVERITIES",
    "load_cifar_c",
    "load_imagefolder",
    "load_imagenetc",
    "load_dataset_segment",
]
