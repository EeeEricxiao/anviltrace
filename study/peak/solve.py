"""Deterministic, blockwise second-order fit for the peak log-loss contrast."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from anviltrace.conditioning import bounded

TOLERANCE = 1e-10
RIDGE = (1e-6, 1e-5, 1e-4, 1e-3)


@dataclass(frozen=True)
class Block:
    x: Tensor
    q: Tensor
    y: Tensor

    def __post_init__(self):
        if (
            self.x.ndim != 2
            or not len(self.x)
            or not self.x.shape[1]
            or self.q.ndim != 2
            or self.q.shape[0] != len(self.x)
            or self.q.shape[1] < 2
            or self.y.shape != (len(self.x),)
            or self.x.dtype != torch.float64
            or self.q.dtype != torch.float64
            or self.y.dtype != torch.long
            or self.x.device != self.q.device
            or self.x.device != self.y.device
        ):
            raise ValueError("expected float64 designs and masses with int64 labels")
        invalid = (
            ~torch.isfinite(self.x).all()
            | (self.x[:, 0] != 1).any()
            | ~torch.isfinite(self.q).all()
            | (self.q < 0).any()
            | ((self.q.sum(1) - 1).abs() > 1e-11).any()
            | (self.y < 0).any()
            | (self.y >= self.q.shape[1]).any()
        )
        if invalid.item():
            raise ValueError("invalid intercept, peak PMF or labels")

    def facts(self):
        supported = self.q.gather(1, self.y[:, None])
        return len(self.x), int((supported == 0).sum())


def curvature(x, prob):
    """Sum (x xᵀ) ⊗ (diag(p) − p pᵀ), with no per-observation parameter square."""
    n, d = x.shape
    k = prob.shape[1]
    if d == 1:
        # x is the validated column of ones.
        return torch.diag(prob.sum(0)) - prob.T @ prob
    xx = x[:, :, None] * x[:, None, :]
    cov = -prob[:, :, None] * prob[:, None, :]
    cov.diagonal(dim1=1, dim2=2).add_(prob)
    grid = xx.view(n, d * d).T @ cov.view(n, k * k)
    return grid.view(d, d, k, k).transpose(1, 2).reshape(d * k, d * k)


def objective(blocks, beta, ridge, *, derivatives=True):
    """Penalized log normalizer minus the observed category's tilt."""
    value = beta.new_zeros(())
    n = 0
    d, k = beta.shape
    if derivatives:
        g = torch.zeros_like(beta)
        h = beta.new_zeros(d * k, d * k)
    for part in blocks:
        x = part.x[:, :d]
        z = x @ beta
        scores = part.q.log() + z
        normal = torch.logsumexp(scores, 1, keepdim=True)
        value += (normal - z.gather(1, part.y[:, None])).sum()
        if derivatives:
            probability = (scores - normal).exp()
            h += curvature(x, probability)
            # One label per row, so no write collisions even on GPU.
            probability.scatter_(1, part.y[:, None], probability.gather(1, part.y[:, None]) - 1)
            g += x.T @ probability
        n += len(x)
    value = value / n + (ridge / 2) * beta.square().sum()
    if not derivatives:
        return value
    h.div_(n).diagonal().add_(ridge)
    return value, g / n + ridge * beta, h


def fit(blocks, features, ridge):
    if (
        not blocks
        or not math.isfinite(ridge)
        or ridge <= 0
        or type(features) is not int
        or not 1 <= features <= blocks[0].x.shape[1]
        or len({(v.q.shape[1], v.x.shape[1], v.x.device) for v in blocks}) != 1
    ):
        raise ValueError("invalid ridge, feature count or block collection")
    beta = blocks[0].x.new_zeros(features, blocks[0].q.shape[1])
    steps = []
    for _ in range(50):
        f, g, h = objective(blocks, beta, ridge)
        loss = float(f)
        residual = float(g.abs().max())
        if not math.isfinite(loss) or not math.isfinite(residual):
            raise RuntimeError("nonfinite Newton iterate")
        steps.append({"loss": loss, "gradient_max": residual})
        if residual <= TOLERANCE:
            return beta, steps
        # Only the small dense system is transferred to the CPU. Keep the full
        # seven-column parameterization. The ridge makes its Hessian positive definite.
        mat = h.cpu().numpy()
        vec = g.cpu().numpy().ravel()
        delta = np.linalg.solve((mat + mat.T) * 0.5, vec)
        predicted = float(vec @ delta)
        if predicted <= 0:
            raise RuntimeError("no Newton descent direction")
        direction = torch.as_tensor(delta, device=g.device).view_as(beta)
        for attempt in range(30):
            scale = 0.5**attempt
            candidate = beta - scale * direction
            updated = float(objective(blocks, candidate, ridge, derivatives=False))
            if updated <= loss - 1e-4 * scale * predicted + 1e-15:
                steps[-1]["step"] = scale
                beta = candidate
                break
        else:
            raise RuntimeError("line search failed")
    raise RuntimeError("peak fit failed to converge")


def rank_score(blocks, beta):
    """Clip-weighted score for equal-sized clips, plus the number of bounded cells."""
    value = beta.new_zeros(())
    clipped = beta.new_zeros((), dtype=torch.long)
    cuts = torch.arange(1, beta.shape[1], device=beta.device)
    n = 0
    for part in blocks:
        w, hit = bounded(part.x[:, : len(beta)] @ beta)
        mass = part.q * w
        tail = mass[:, 1:].flip(1).cumsum(1).flip(1) / mass.sum(1, keepdim=True)
        truth = part.y[:, None] >= cuts
        value += (tail - truth.double()).square().sum()
        clipped += hit.sum()
        n += len(part.x)
    return {"peak_brier": float(value) / (n * len(cuts)), "limited": int(clipped), "cells": n}


def choose(candidates):
    if {v["ridge"] for v in candidates} != set(RIDGE) or len(candidates) != len(RIDGE):
        raise ValueError("incomplete penalty grid")
    if not all(math.isfinite(v["select"]["peak_brier"]) for v in candidates):
        raise ValueError("nonfinite validation scores")
    return min(candidates, key=lambda v: (v["select"]["peak_brier"], -v["ridge"]))["ridge"]
