"""Optional, history-conditioned peak fits for the released main-4357 model.

This module is for retrospective experiments. The original Predictor is unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from . import conditioning, peak
from .arrival import Backend, first_mass
from .catalog import PRIMARY, PROFILES
from .formats import CUTS, SIDE, STEPS
from .predict import Prediction, asset, digest, prepare

Method = Literal["context", "global"]
PROFILE_SHA256 = "bac82d62c37d5112694d3b228add5f40fdbc9bee80d5bd0b8d25abd46f1e9c0e"


def _profile(method, model_sha256):
    if method not in ("context", "global"):
        raise ValueError("select a context or global peak fit")
    raw = asset("peak.json").read_bytes()
    if digest(raw) != PROFILE_SHA256:
        raise ValueError("peak profile checksum mismatch")
    data = json.loads(raw)
    if (
        data["format"] != 1
        or data["network_sha256"] != model_sha256
        or model_sha256 != PROFILES[PRIMARY].sha256
        or data["features"] != list(conditioning.NAMES)
    ):
        raise ValueError("peak fits require the original main-4357 model and history features")
    return torch.tensor(data["coefficients"][method], dtype=torch.float64), data["fit_sha256"]


def _roundoff(raw, clean):
    # Bound numerical repair in the consumer interface. Keep the underlying
    # probability engine and the frozen study's outputs intact.
    if not torch.allclose(raw, clean, rtol=0, atol=5e-12):
        raise ValueError("incoherent adjusted probabilities")
    return clean


def _pmf(raw):
    x = raw.clamp_min(0)
    return _roundoff(raw, x / x.sum(1, keepdim=True))


def _export(law):
    """Suppress only floating point noise at probability and ordering boundaries."""
    point = law.point.clamp(0, 1).cummin(2).values
    cdf = law.cdf.clamp(0, 1).cummin(2).values
    cdf[:, 0] = point[:, 0]
    cdf = torch.maximum(cdf, point).cummax(1).values
    return peak.Reweighted(_roundoff(law.point, point), _roundoff(law.cdf, cdf), _pmf(law.peak))


@dataclass(frozen=True)
class Adjusted:
    """A weighted path law derived from a matching prediction and its history.

    Use `cell` for inexpensive queries. `arrays` computes full fields on demand.
    The raw rank retention is no longer the transition law after weighting.
    """

    base: Prediction
    method: Method
    weight: Tensor
    fit_sha256: str

    def _inputs(self, x, y):
        if not all(type(c) is int and 0 <= c < SIDE for c in (x, y)):
            raise ValueError(f"x and y must be integers in [0,{SIDE - 1}]")
        return (
            self.base.point[None, :, :, y, x],
            self.base.keep[None, :, y, x],
            self.weight[None, :, y, x],
        )

    @torch.inference_mode()
    def cell(self, x: int, y: int, level: int = 133, *, length: int = 3):
        """Evaluate all queries using the complete hour, including the chosen run."""
        if type(level) is not int or level not in CUTS:
            raise ValueError(f"choose one encoded level in {CUTS}")
        if type(length) is not int or not 1 <= length <= STEPS:
            raise ValueError("choose a run length from 1 through 12")
        k = CUTS.index(level)
        inputs = self._inputs(x, y)
        law = _export(peak.reweight(*inputs))
        count = _pmf(peak.count_pmf(*inputs))[0, :, k]
        raw = peak.streak_cdf(*inputs, length)[0, :, k]
        run = _roundoff(raw, torch.minimum(raw.clamp_min(0).cummax(0).values, law.cdf[0, :, k]))
        point = law.point[0, :, k]
        mass = first_mass(law.cdf)[0, :, k]
        return {
            "cell": [x, y],
            "level": level,
            "length": length,
            "minutes": list(range(5, 5 * STEPS + 1, 5)),
            "point": point.tolist(),
            "by": law.cdf[0, :, k].tolist(),
            "first": mass[:-1].tolist(),
            "none": mass[-1].item(),
            "count": count.tolist(),
            "expected_hits": point.sum().item(),
            "run_by": run.tolist(),
            "peak_pmf": law.peak[0].tolist(),
            "path_weight": inputs[2][0].tolist(),
            "peak_fit": self.method,
            "fit_sha256": self.fit_sha256,
        }

    @torch.inference_mode()
    def sample_cell(
        self, x: int, y: int, n: int, *, generator: torch.Generator | None = None
    ) -> Tensor:
        """Draw n complete categorical paths at one cell. Returns [n,12] on CPU."""
        return peak.sample_cell(*self._inputs(x, y), n, generator=generator)[0]

    @torch.inference_mode()
    def arrays(self, *, device="cpu", backend: Backend = "torch"):
        """Plain arrays, including the base process and weights needed for replay."""
        target = torch.device(device)
        if backend == "cuda" and target.type != "cuda":
            raise ValueError("the CUDA backend requires a CUDA device")
        law = peak.reweight(
            self.base.point[None].to(target),
            self.base.keep[None].to(target),
            self.weight[None].to(target),
            backend=backend,
        )
        law = _export(law)
        return {
            "level": np.asarray(CUTS, dtype=np.uint8),
            "minutes": np.arange(5, 5 * STEPS + 1, 5, dtype=np.uint8),
            "model_sha256": np.array(self.base.model_sha256),
            "input_sha256": np.array(self.base.input_sha256),
            "fit_sha256": np.array(self.fit_sha256),
            "peak_fit": np.array(self.method),
            "base_point": self.base.point.numpy().copy(),
            "base_keep": self.base.keep.numpy().copy(),
            "path_weight": self.weight.numpy().copy(),
            "peak_pmf": law.peak[0].cpu().numpy(),
            "point": law.point[0].cpu().numpy(),
            "cdf": law.cdf[0].cpu().numpy(),
        }


@torch.inference_mode()
def apply(forecast: Prediction, history, *, method: Method) -> Adjusted:
    """Reweight an existing main forecast. The original observed history is required.

    Native or pooled scans are accepted. No network inference is repeated.
    Coefficients come from the locked 2018 development fit.
    """
    if not isinstance(forecast, Prediction):
        raise ValueError("peak fits require a single main-4357 prediction")
    coefficients, fit_sha256 = _profile(method, forecast.model_sha256)
    frames = prepare(history).copy(order="C")
    if digest(frames) != forecast.input_sha256:
        raise ValueError("history differs from the forecast input")
    design = conditioning.context(torch.from_numpy(frames)[None])
    weight = conditioning.weights(design, coefficients)[0].contiguous()
    return Adjusted(forecast, method, weight, fit_sha256)
