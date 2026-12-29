"""Offline forecasts, bounded file readers and cell-level probability queries."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .arrival import arrival, first_mass
from .catalog import BY_DIGEST, PRIMARY
from .formats import CUTS, HISTORY, SIDE, STEPS, TILE, check_input, pool
from .spells import count_pmf, streak_cdf
from .weights import LIMIT, restore

POOLED = (HISTORY, 2, SIDE, SIDE)
NATIVE = (HISTORY, SIDE * TILE, SIDE * TILE)
NBYTES = int(np.prod(POOLED))
MAX_FILE = int(np.prod(NATIVE)) + 4096


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def asset(name):
    return files("anviltrace").joinpath("assets").joinpath(name)


def manifest():
    return json.loads(asset("manifest.json").read_bytes())


def example():
    """The first issue of validation event S770190, without subsequent scans."""
    raw = asset("S770190.avh").read_bytes()
    if digest(raw) != manifest()["history_sha256"]:
        raise ValueError("example checksum mismatch")
    return decode(raw)


def prepare(history):
    x = np.asarray(history)
    if x.shape == NATIVE:
        x = pool(x)
    return check_input(x)


def decode(raw):
    if len(raw) != NBYTES:
        raise ValueError(f"expected {NBYTES} bytes of pooled history")
    return check_input(np.frombuffer(raw, np.uint8).reshape(POOLED).copy())


def read_history(path):
    """Read exactly 13 scans in a uint8 NPY file (v1 or v2) or headerless AVH."""
    fn = Path(path)
    with fn.open("rb") as f:
        data = f.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError("history file is too large")
    if fn.suffix.lower() == ".avh":
        return decode(data)
    if fn.suffix.lower() != ".npy":
        raise ValueError("history must be an .avh or .npy file")
    buf = io.BytesIO(data)
    # Parse and validate the complete layout before constructing a view.
    try:
        version = np.lib.format.read_magic(buf)
        readers = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }
        if version not in readers:
            raise ValueError("expected NPY v1 or v2")
        shape, fortran, dtype = readers[version](buf, max_header_size=4096)
    except (ValueError, EOFError, TypeError, SyntaxError, RecursionError, OverflowError) as e:
        raise ValueError("malformed NPY header") from e
    if shape not in (POOLED, NATIVE) or dtype != np.uint8:
        raise ValueError(f"expected uint8 {POOLED} or {NATIVE}")
    if len(data) - buf.tell() != int(np.prod(shape)):
        raise ValueError("truncated or trailing NPY data")
    view = np.frombuffer(data, dtype=np.uint8, offset=buf.tell())
    return prepare(view.reshape(shape, order="F" if fortran else "C").copy())


@dataclass(frozen=True)
class Prediction:
    """CPU float32 output. Coordinates are zero-based, from the upper left."""

    point: Tensor
    cdf: Tensor
    keep: Tensor
    offset: Tensor
    weights: Tensor
    model_sha256: str
    input_sha256: str

    @property
    def name(self):
        """Study identity based on the archive bytes, independent of the file name."""
        profile = BY_DIGEST.get(self.model_sha256)
        return profile.name if profile is not None else "custom"

    def arrays(self):
        """Plain arrays suitable for np.savez. No pickled object arrays."""
        return {
            "level": np.asarray(CUTS, dtype=np.uint8),
            "minutes": np.arange(5, 5 * STEPS + 1, 5, dtype=np.uint8),
            "model_sha256": np.array(self.model_sha256),
            "input_sha256": np.array(self.input_sha256),
            **{
                key: getattr(self, key).numpy()
                for key in ("point", "cdf", "keep", "offset", "weights")
            },
        }

    def cell(self, x: int, y: int, level: int = 133, *, length: int = 3):
        """Return interpretable exact queries for one cell and encoded threshold."""
        if not all(type(c) is int and 0 <= c < SIDE for c in (x, y)):
            raise ValueError(f"x and y must be integers in [0,{SIDE - 1}]")
        if type(level) is not int or level not in CUTS:
            raise ValueError(f"choose one encoded level in {CUTS}")
        k = CUTS.index(level)
        p = self.point[None, :, k : k + 1, y, x].double()
        r = self.keep[None, :, y, x].double()
        f = arrival(p, r)
        freq = count_pmf(p, r)[0, :, 0]
        streak = streak_cdf(p, r, length)
        mass = first_mass(f)[0, :, 0]
        return {
            "cell": [x, y],
            "level": level,
            "length": length,
            "minutes": list(range(5, 5 * STEPS + 1, 5)),
            "point": p[0, :, 0].tolist(),
            "by": f[0, :, 0].tolist(),
            "first": mass[:-1].tolist(),
            "none": mass[-1].item(),
            "retention": r[0].tolist(),
            "count": freq.tolist(),
            "expected_hits": p.sum().item(),
            "run_by": streak[0, :, 0].tolist(),
        }


class Predictor:
    """Reuse a verified model for multiple histories. No downloads or background services."""

    def __init__(self, *, device="cpu", weights=None, sha256=None, kernel="torch"):
        if weights is None:
            raw = asset("main-4357.safetensors").read_bytes()
            if digest(raw) != manifest()["sha256"]:
                raise ValueError("bundled model checksum mismatch")
        else:
            with Path(weights).open("rb") as f:
                raw = f.read(LIMIT + 1)
        self.sha256 = digest(raw)
        if sha256 is not None and self.sha256 != sha256:
            raise ValueError("model checksum mismatch")
        self.device = torch.device(device)
        if kernel not in ("torch", "cuda") or (kernel == "cuda" and self.device.type != "cuda"):
            raise ValueError("select torch, or cuda on a CUDA device")
        self.kernel = kernel
        profile = BY_DIGEST.get(self.sha256)
        if weights is None and (profile is None or profile.name != PRIMARY):
            raise ValueError("primary weights differ from study catalog")
        self.name = profile.name if profile else "custom"
        self.retention = profile.retention if profile else None
        self.model = restore(raw, transport=profile.transport if profile else True).to(self.device)

    @torch.inference_mode()
    def __call__(self, history):
        values = prepare(history).copy(order="C")
        x = torch.from_numpy(values).unsqueeze(0).to(self.device)
        r = self.model(x, backend=self.kernel)
        if self.retention is not None:
            # The instant ablation has no gradient to the rank head. Use the
            # validation-selected constant for both the grid and cell queries.
            keep = torch.full_like(r.keep, self.retention)
            cdf = arrival(r.point, keep, backend=self.kernel, validate=False)
            r = r._replace(keep=keep, cdf=cdf)
        tensors = {
            key: getattr(r, key)[0].contiguous().cpu()
            for key in ("point", "cdf", "keep", "offset", "weights")
        }
        if not all(torch.isfinite(t).all() for t in tensors.values()):
            raise ValueError("nonfinite model output")
        return Prediction(**tensors, model_sha256=self.sha256, input_sha256=digest(values))
