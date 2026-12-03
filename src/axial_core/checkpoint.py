"""Versioned inference bundles with weights, architecture, scaler and JSON metadata."""

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from .config import AxialConfig
from .model import AxialReconstructor
from .scaling import FeatureStandardizer


def save_checkpoint(path, model, *, scaler=None, metadata=None, overwrite=False):
    """Save atomically; existing bundles require explicit overwrite=True.

    Metadata should record feature/entity identity mappings and time units/origin.
    This is an inference bundle, not an optimizer/RNG training-resume snapshot.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    metadata = json.loads(json.dumps(metadata or {}, allow_nan=False))
    payload = {
        "format_version": 1,
        "config": asdict(model.config),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        "scaler": None if scaler is None else scaler.state_dict(),
        "metadata": metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def load_checkpoint(path, *, device="cpu"):
    """Load with restricted weights-only deserialization; return model, scaler, metadata."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format version")
    dtype_name = payload.get("dtype")
    if dtype_name not in {"float32", "float64", "float16", "bfloat16"}:
        raise ValueError("unsupported checkpoint dtype")
    model = AxialReconstructor(AxialConfig(**payload["config"])).to(
        dtype=getattr(torch, dtype_name)
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    scaler = (
        None
        if payload["scaler"] is None
        else FeatureStandardizer.from_state_dict(payload["scaler"])
    )
    return model, scaler, payload["metadata"]
