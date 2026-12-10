"""Load the source (pre-trained) model.

Sources:
  checkpoint : our own standard-trained CIFAR ResNet-18 (scripts/train_source.py).
  robustbench: a model from the RobustBench zoo (cifar10, cifar100, or imagenet).
  torchvision: a pretrained torchvision model (e.g. resnet50, resnet18, vit_b_16) wrapped with
               internal ImageNet normalization so all models take [0, 1] NCHW float input.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.models.resnet_cifar import Normalize, ResNet18CIFAR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NormalizedWrapper(nn.Module):
    """Wrap any classifier expecting ImageNet-normalized inputs so it accepts [0, 1] NCHW tensors."""

    def __init__(self, model: nn.Module, mean: tuple[float, ...] = IMAGENET_MEAN, std: tuple[float, ...] = IMAGENET_STD) -> None:
        super().__init__()
        self.normalize = Normalize(mean=mean, std=std)
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(self.normalize(x))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_model(model_cfg: dict[str, Any], device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Return (model in eval mode on `device`, info dict for the run summary)."""
    source = model_cfg["source"]
    if source == "checkpoint":
        path = Path(model_cfg["checkpoint"])
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train it with scripts/train_source.py or set model.source=robustbench.")
        num_classes = int(model_cfg.get("num_classes", 10))
        model = ResNet18CIFAR(num_classes=num_classes)
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(blob["model"] if "model" in blob else blob)
        info = {"source": "checkpoint", "arch": "ResNet18CIFAR", "num_classes": num_classes,
                "path": str(path), "sha256": file_sha256(path),
                "clean_test_acc_at_training": blob.get("test_acc") if isinstance(blob, dict) else None}
    elif source == "robustbench":
        from robustbench.utils import load_model  # lazy: optional dependency

        dataset = str(model_cfg.get("dataset", "cifar10"))
        threat = str(model_cfg.get("threat_model", "corruptions"))
        model = load_model(model_name=model_cfg["name"], model_dir=model_cfg.get("models_dir", "models"),
                           dataset=dataset, threat_model=threat)
        info = {"source": "robustbench", "name": model_cfg["name"], "dataset": dataset, "threat_model": threat}
    elif source == "torchvision":
        import torchvision.models as tvm

        arch = str(model_cfg.get("name") or "resnet50")
        pretrained = bool(model_cfg.get("pretrained", True))
        if not hasattr(tvm, arch):
            raise ValueError(f"Unknown torchvision model {arch!r}")
        weights = "DEFAULT" if pretrained else None
        raw = getattr(tvm, arch)(weights=weights)
        model = NormalizedWrapper(raw)
        info = {"source": "torchvision", "name": arch, "pretrained": pretrained}
    else:
        raise ValueError(f"model.source must be 'checkpoint', 'robustbench', or 'torchvision', got {source!r}")
    return model.to(device).eval(), info
