"""Portable checkpoint and TorchScript export helpers."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import torch

from .models import EmbeddingModel, build_model


def save_checkpoint(path: str | Path, model, optimizer, epoch: int, metrics: Dict, metadata: Dict) -> None:
    """Save a self-describing checkpoint while retaining common state-dict key names."""

    state = model.state_dict()
    payload = {
        "format_version": 1,
        "epoch": int(epoch),
        "model_state_dict": state,
        "state_dict": state,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "metrics": metrics,
        "metadata": metadata,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Build and load a model from a self-describing unified checkpoint."""

    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or "metadata" not in checkpoint:
        raise ValueError(
            "Checkpoint lacks unified metadata. Convert a legacy weight with convert_legacy_checkpoint.py first."
        )
    metadata = checkpoint["metadata"]
    model = build_model(
        backbone=metadata["backbone"],
        num_classes=int(metadata["num_classes"]),
        feature_dim=int(metadata["feature_dim"]),
        pretrained=False,
        dropout=float(metadata.get("dropout", 0.2)),
    )
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    model.load_state_dict(state, strict=True)
    return model, checkpoint


def export_torchscript(model, destination: str | Path, image_height: int = 256, image_width: int = 128) -> Path:
    """Export an embedding-only TorchScript model for tracking frameworks."""

    wrapper = EmbeddingModel(copy.deepcopy(model).cpu().eval())
    example = torch.zeros(2, 3, image_height, image_width)
    traced = torch.jit.trace(wrapper, example, strict=True)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(destination))
    return destination
