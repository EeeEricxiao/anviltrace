"""First-passage probabilities under persistent and independently refreshed ranks.

At each lead the same uniform rank generates all ordered exceedance events for
one cell. A transition keeps the rank with probability r, otherwise redrawing
it uniformly. Cells need not be independent. Only one-cell laws are returned.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

Backend = Literal["torch", "cuda"]


def _layout(p: Tensor, keep: Tensor, validate: bool):
    if p.ndim < 3 or min(p.shape) == 0 or not p.is_floating_point():
        raise ValueError("expected nonempty floating [batch, lead, threshold, ...] probabilities")
    if keep.shape != (p.shape[0], p.shape[1] - 1, *p.shape[3:]):
        raise ValueError("retention must have shape [batch, lead-1, ...] with no threshold axis")
    if keep.device != p.device or keep.dtype != p.dtype:
        raise ValueError("device and dtype must agree")
    if validate:
        for a in (p, keep):
            if not ((a >= 0) & (a <= 1)).all():
                raise ValueError("expected probabilities in [0,1]")
        if (p[:, :, 1:] > p[:, :, :-1]).any():
            raise ValueError("exceedance probabilities must decrease with threshold")


def _reference(p, keep):
    # maxima[s] is the largest p since a last refresh at s. Assign ties to
    # the earliest lead, including on flat forecasts, in both implementations.
    maxima = []
    hits = []
    for t in range(p.shape[1]):
        now = p[:, t]
        maxima = [torch.where(prev >= now, prev, now) for prev in maxima]
        maxima.append(now)
        v = maxima[0]
        for s in range(1, t + 1):
            a = hits[s - 1]
            redraw = a + (1 - a) * maxima[s]
            v = torch.lerp(redraw, v, keep[:, s - 1].unsqueeze(1))
        hits.append(v)
    return torch.stack(hits, dim=1)


def arrival(
    p: Tensor, keep: Tensor, *, backend: Backend = "torch", validate: bool = True
) -> Tensor:
    """Probability of one or more exceedances from the first lead through each lead.

    `p` has shape [batch, lead, threshold, *space]. For each transition,
    `keep` has shape [batch, lead-1, *space]. Both are conditional on the
    entire observed history and fixed before the first simulated future step.

    The current observation is excluded. Slice the two inputs consistently to
    start a later window. The returned tensor has the same shape as p.
    The optional CUDA backend specializes 12 leads at 6 thresholds in float32.
    Pass validate=False for trusted model outputs to avoid device sync.
    """
    _layout(p, keep, validate)
    if backend == "torch":
        return _reference(p, keep)
    if backend != "cuda":
        raise ValueError("unknown arrival backend")
    if not p.is_cuda or p.dtype != torch.float32 or p.shape[1:3] != (12, 6):
        raise ValueError(
            "the CUDA kernel expects float32 CUDA probabilities with 12 leads and 6 levels"
        )
    from ._device import FirstHit

    return FirstHit.apply(p.contiguous(), keep.contiguous())


def first_mass(cdf: Tensor) -> Tensor:
    """Mass at each future step, followed by the probability of no hit.

    Running maximum only removes roundoff-scale inversions in a valid arrival
    CDF. One extra category represents no crossing within the forecast window.
    """
    if cdf.ndim < 2 or cdf.shape[1] == 0 or not cdf.is_floating_point():
        raise ValueError("expected floating CDF with at least one lead")
    tol = 16 * torch.finfo(cdf.dtype).eps
    if not ((cdf >= -tol) & (cdf <= 1 + tol)).all() or (cdf.diff(dim=1) < -tol).any():
        raise ValueError("invalid first-crossing distribution")
    fixed = cdf.cummax(dim=1).values.clamp(0, 1)
    return torch.cat((fixed[:, :1], fixed.diff(dim=1), 1 - fixed[:, -1:]), dim=1)


def count_moments(p: Tensor, keep: Tensor) -> tuple[Tensor, Tensor]:
    """Mean and variance of the number of hits over the specified leads."""
    _layout(p, keep, True)
    mean = p.sum(dim=1)
    var = (p * (1 - p)).sum(dim=1)
    for i in range(p.shape[1] - 1):
        shared = keep[:, i:].cumprod(dim=1).unsqueeze(2)
        a = p[:, i : i + 1]
        b = p[:, i + 1 :]
        var = var + 2 * (shared * (torch.minimum(a, b) - a * b)).sum(dim=1)
    return mean, var


def sample_cell(
    p: Tensor, keep: Tensor, n: int, *, generator: torch.Generator | None = None
) -> Tensor:
    """Draw category paths [batch, draw, lead] for selected individual cells.

    p is [batch, lead, threshold]. Each returned integer is the number of
    thresholds reached in a scan. The batch dimension indexes separate cells,
    not a model of a joint spatial field.
    """
    _layout(p, keep, True)
    if p.ndim != 3 or type(n) is not int or n <= 0:
        raise ValueError("expected selected cells and a positive sample count")

    def uniform():
        return torch.rand((len(p), n), dtype=p.dtype, device=p.device, generator=generator)

    u = uniform()
    paths = []
    for t in range(p.shape[1]):
        if t:
            u = torch.where(uniform() < keep[:, t - 1, None], u, uniform())
        paths.append((u.unsqueeze(-1) < p[:, None, t]).sum(dim=-1))
    return torch.stack(paths, dim=-1)
