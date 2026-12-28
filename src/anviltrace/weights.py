"""Checked deserialization for trained AnvilTrace networks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from safetensors.torch import load

from .model import AnvilTrace

LIMIT = 4 * 1024 * 1024


def restore(raw: bytes, transport: bool = True) -> AnvilTrace:
    """Construct a frozen float32 evaluation model from trusted safetensors."""
    if not isinstance(raw, bytes) or not 8 < len(raw) <= LIMIT:
        raise ValueError("invalid parameter archive size")
    with torch.random.fork_rng(devices=[]):
        model = AnvilTrace(transport=transport)
    state = load(raw)
    schema = model.state_dict()
    if set(state) != set(schema):
        raise ValueError("unexpected parameter names")
    for key, v in state.items():
        if v.shape != schema[key].shape or v.dtype != schema[key].dtype:
            raise ValueError(f"wrong parameter layout for {key}")
        if not torch.isfinite(v).all() or (key.endswith("running_var") and (v < 0).any()):
            raise ValueError(f"invalid model value in {key}")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(memory_format=torch.channels_last)


def load_model(
    path: str | Path, *, sha256: str | None = None, transport: bool = True
) -> AnvilTrace:
    """Load local weights. If provided, check the pinned digest before parsing."""
    with Path(path).open("rb") as f:
        raw = f.read(LIMIT + 1)
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("model checksum mismatch")
    return restore(raw, transport)
