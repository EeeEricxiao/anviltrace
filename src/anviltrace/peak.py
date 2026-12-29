"""Reweight a cell's complete rank path by the largest category it visits.

The reference backend partitions the unit interval at *all* forecast cutoffs.
Conditional on a band, the emitted category is deterministic at each step.
A backward pass accounts for later peaks even in earlier queries. Calculations
use float64. Cells are queried separately and have no joint spatial law.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from .arrival import Backend, _layout, arrival


class Reweighted(NamedTuple):
    point: Tensor
    cdf: Tensor
    peak: Tensor


def _tail(mass):
    return mass[..., 1:].flip(-1).cumsum(-1).flip(-1)


def peak_pmf(p: Tensor, keep: Tensor, *, validate: bool = True) -> Tensor:
    """Base-law probabilities of maximum category 0..K, shape [B,K+1,*space].

    For callers interested only in the terminal event, apply the positive
    weights to this PMF and renormalize along dimension 1. See `reweight`
    for other events under the same change of measure.
    """
    _layout(p, keep, validate)
    reached = arrival(p.double(), keep.double(), validate=False)[:, -1]
    one = torch.ones_like(reached[:, :1])
    extended = torch.cat((one, reached, 1 - one), dim=1)
    return (extended[:, :-1] - extended[:, 1:]).clamp_min(0)


def _inputs(p, keep, weight):
    _layout(p, keep, True)
    if (
        weight.shape != (p.shape[0], p.shape[2] + 1, *p.shape[3:])
        or weight.device != p.device
        or not weight.is_floating_point()
    ):
        raise ValueError("expected floating peak weights [batch, threshold+1, ...] on input device")
    if not (torch.isfinite(weight) & (weight > 0)).all():
        raise ValueError("peak weights must be finite and strictly positive")
    weight = weight.double()
    weight = weight / weight.amax(dim=1, keepdim=True)
    if (weight < torch.finfo(torch.float64).tiny).any():
        raise ValueError("peak weights exceed float64 dynamic range")
    return p.double(), keep.double(), weight


class _Bands:
    """One band transition kernel and the expected future weight given each state."""

    def __init__(self, p, keep, weight):
        values = p.flatten(1).sort(stable=True).values
        one = torch.ones_like(values[:, :1])
        edges = torch.cat((1 - one, values, one), dim=1)
        self.width = edges.diff(dim=1).unsqueeze(-1)
        # Strict comparison at the left endpoint works even with adjacent floats.
        self.level = torch.arange(p.shape[2] + 1, device=p.device)[None, None]
        self.category = (edges[:, None, :-1, None] < p[:, :, None]).sum(-1)
        self.keep = keep
        self.initial = self.width * (self.level == 0)
        value = weight[:, None].expand_as(self.initial)
        self.suffix = [value]
        for t in range(keep.shape[1], 0, -1):
            nxt = torch.maximum(self.level, self.category[:, t, :, None])
            after = value.gather(2, nxt)
            fresh = (self.width * after).sum(1, keepdim=True)
            r = keep[:, t - 1, None, None]
            value = r * after + (1 - r) * fresh
            self.suffix.append(value)
        self.suffix.reverse()
        # At lead zero the emitted category is already known for each band.
        self.z = (self.width * value.gather(2, self.category[:, 0, :, None])).sum((1, 2))

    def advance(self, state, t):
        # Axes are cell, band, maximum, followed by optional path state.
        dims = (1,) * (state.ndim - 3)
        if t:
            fresh = state.sum(1, keepdim=True) * self.width.view(*self.width.shape, *dims)
            r = self.keep[:, t - 1].view(-1, 1, 1, *dims)
            state = r * state + (1 - r) * fresh
        new = self.category[:, t].view(*state.shape[:2], 1, *dims)
        axis = self.level.view(1, 1, -1, *dims)
        # Collapse all previous maxima up to the current category into that bin.
        return torch.where(axis == new, state.cumsum(2), state * (axis > new))

    def forecast(self):
        state = self.initial
        point = []
        cdf = []
        for t, value in enumerate(self.suffix):
            state = self.advance(state, t)
            joint = state * value
            hits = self.category[:, t, :, None] >= self.level[..., 1:]
            point.append((joint.sum(2, keepdim=True) * hits).sum(1))
            cdf.append(_tail(joint.sum(1)))
        denom = self.z[:, None, None]
        return Reweighted(
            torch.stack(point, dim=1) / denom,
            torch.stack(cdf, dim=1) / denom,
            joint.sum(1) / self.z[:, None],
        )

    def spells(self, length):
        # The last axes track the queried threshold and the running counter.
        state = self.initial[..., None, None]
        finished = []
        for t, value in enumerate(self.suffix):
            state = self.advance(state, t)
            hit = (self.category[:, t, :, None] >= self.level[..., 1:])[:, :, None]
            if length is None:
                pad = torch.zeros_like(state[..., :1])
                state = torch.where(
                    hit[..., None],
                    torch.cat((pad, state), dim=-1),
                    torch.cat((state, pad), dim=-1),
                )
            else:
                reset = state.sum(-1, keepdim=True) * (~hit[..., None])
                if state.shape[-1] == length:
                    crossed = state[..., -1] * hit * value[..., None]
                    finished.append(crossed.sum((1, 2)))
                    state = state[..., :-1]
                else:
                    finished.append(torch.zeros_like(hit[:, 0, 0], dtype=state.dtype))
                state = torch.cat((reset, state * hit[..., None]), dim=-1)
        if length is None:
            count = (state * self.suffix[-1][..., None, None]).sum((1, 2))
            return count.transpose(1, 2) / self.z[:, None, None]
        return torch.stack(finished, 1).cumsum(1) / self.z[:, None, None]


def reweight(p: Tensor, keep: Tensor, weight: Tensor, *, backend: Backend = "torch") -> Reweighted:
    """Point, by-time and peak probabilities under a full-window change of measure.

    `p` has shape [B,T,K,*space]. `keep` is [B,T-1,*space]. Positive weights
    [B,K+1,*space] act on the largest category over all T leads. A category
    counts the number of levels reached. The returned point and by-time arrays
    have the shape of p. The terminal PMF has the shape of weight. All outputs
    use float64. Slicing the inputs changes the definition of the peak.
    The optional CUDA backend is for 12-step, six-threshold inference. Its
    cap differences require a weight ratio at most 4096 for numerical stability.
    """
    p, keep, weight = _inputs(p, keep, weight)
    if backend == "cuda":
        return _basis(p, keep).project(weight)
    if backend != "torch":
        raise ValueError("unknown reweighting backend")
    b, t, k, *space = p.shape
    cells = p.movedim((1, 2), (-2, -1)).reshape(-1, t, k)
    retain = keep.movedim(1, -1).reshape(len(cells), t - 1)
    w = weight.movedim(1, -1).reshape(-1, k + 1)
    # Limit the temporary [cell, lead*level+1, level+1] suffix arrays.
    chunk = max(1, 2**22 // (t * (t * k + 1) * (k + 1)))
    rows = [
        _Bands(cells[i : i + chunk], retain[i : i + chunk], w[i : i + chunk]).forecast()
        for i in range(0, len(cells), chunk)
    ]
    point, cdf, peak = (torch.cat(group) for group in zip(*rows, strict=True))
    return Reweighted(
        point.view(b, *space, t, k).movedim((-2, -1), (1, 2)),
        cdf.view(b, *space, t, k).movedim((-2, -1), (1, 2)),
        peak.view(b, *space, k + 1).movedim(-1, 1),
    )


def _selected(p, keep, weight):
    if p.ndim != 3:
        raise ValueError("select cells as [batch, lead, threshold] first")
    return _Bands(*_inputs(p, keep, weight))


def count_pmf(p: Tensor, keep: Tensor, weight: Tensor) -> Tensor:
    """Probabilities of 0..T hits [B,T+1,K] for selected cells [B,T,K]."""
    return _selected(p, keep, weight).spells(None)


def streak_cdf(p: Tensor, keep: Tensor, weight: Tensor, length: int) -> Tensor:
    """By-time probability of a run of at least `length` hits for selected cells."""
    if p.ndim != 3 or type(length) is not int or not 1 <= length <= p.shape[1]:
        raise ValueError("expected selected cells and a run length in 1..number of leads")
    return _selected(p, keep, weight).spells(length)


class _Basis(NamedTuple):
    joint: Tensor
    prior: Tensor

    def project(self, weight):
        if torch.is_grad_enabled() and weight.requires_grad:
            raise ValueError("use the tensor backend for differentiation")
        if (weight < 1 / 4096).any():
            raise ValueError("use the tensor backend for peak weight ratios above 4096")
        # A is either a hit at t or its first occurrence at t. At level k
        # the joint event A and M <= m is empty for m <= k. Summation by
        # parts leaves exactly K-k terms, including the unrestricted last one.
        tail = weight[:, 1:]
        delta = torch.cat((tail[:, :-1] - tail[:, 1:], tail[:, -1:]), 1)
        factors = delta.unsqueeze(0).unsqueeze(2)
        sections = self.joint.split((6, 5, 4, 3, 2, 1), dim=3)
        mass = torch.stack(
            [(joint * factors[:, :, :, k:]).sum(3) for k, joint in enumerate(sections)], dim=3
        )
        target = self.prior * weight
        normal = target.sum(1, keepdim=True)
        point, first = (mass / normal[:, None]).clamp_min(0).unbind()
        return Reweighted(point.clamp_max(1), first.cumsum(1).clamp_max(1), target / normal)


def _basis(p, keep):
    from ._nvrtc import launch

    if not p.is_cuda or p.shape[1:3] != (12, 6) or p.dtype != torch.float64:
        raise ValueError("the peak kernel expects 12 leads and 6 levels on CUDA")
    if torch.is_grad_enabled() and (p.requires_grad or keep.requires_grad):
        raise ValueError("use the tensor backend for differentiation")
    _layout(p, keep, False)
    b, t, _, *space = p.shape
    sites = math.prod(space)
    jobs = b * 21 * sites
    if t * jobs >= 2**31:
        raise ValueError("peak grid exceeds CUDA indexing limits")
    joint = p.new_empty(2, b, t, 21, *space)
    buffers = (p.contiguous(), keep.contiguous(), joint[0], joint[1])
    launch("peak.cu", "peak_grid", buffers, [sites, jobs], jobs, lanes=32)
    return _Basis(joint, peak_pmf(p, keep, validate=False))


def compare_weights(
    p: Tensor, keep: Tensor, *weights: Tensor, backend: Backend = "torch"
) -> tuple[Reweighted, ...]:
    """Evaluate several changes of measure on one forecast. CUDA reuses all cap queries."""
    if not weights:
        raise ValueError("supply at least one set of peak weights")
    if backend != "cuda":
        return tuple(reweight(p, keep, w, backend=backend) for w in weights)
    p, keep, first = _inputs(p, keep, weights[0])
    scaled = (first, *(_inputs(p, keep, w)[2] for w in weights[1:]))
    basis = _basis(p, keep)
    return tuple(basis.project(w) for w in scaled)


def path_probability(p: Tensor, keep: Tensor, weight: Tensor, categories: Tensor) -> Tensor:
    """Exact probability [B] of one specified category path [B,T] per selected cell.

    Categories are integers in 0..K. Missing support gives exactly zero.
    """
    bands = _selected(p, keep, weight)
    if (
        categories.shape != p.shape[:2]
        or categories.device != p.device
        or categories.dtype not in (torch.int32, torch.int64)
        or ((categories < 0) | (categories > p.shape[2])).any()
    ):
        raise ValueError("expected integer paths [batch, lead] in 0..thresholds")
    width = bands.width[..., 0]
    mass = width
    for t in range(p.shape[1]):
        if t:
            r = bands.keep[:, t - 1, None]
            mass = r * mass + (1 - r) * width * mass.sum(1, keepdim=True)
        mass = mass * (bands.category[:, t] == categories[:, t, None])
    maximum = categories.amax(1, keepdim=True).long()
    terminal = bands.suffix[-1][:, 0].gather(1, maximum)
    return mass.sum(1) * terminal[:, 0] / bands.z


@torch.no_grad()
def sample_cell(
    p: Tensor, keep: Tensor, weight: Tensor, n: int, *, generator: torch.Generator | None = None
) -> Tensor:
    """Sample [B,n,T] category paths using the exact suffix-weighted transitions.

    Draws use a posterior probability of retaining the previous rank and a
    posterior distribution over new bands on refresh. No rejection loop is
    needed. As in `arrival.sample_cell` the batch identifies separate cells.
    """
    if type(n) is not int or n <= 0:
        raise ValueError("expected a positive sample count")
    bands = _selected(p, keep, weight)
    batch = len(p)

    def uniform():
        return torch.rand((batch, n), dtype=torch.float64, device=p.device, generator=generator)

    maximum = torch.zeros(batch, n, dtype=torch.long, device=p.device)
    band = torch.zeros_like(maximum)
    path = []
    for t, value in enumerate(bands.suffix):
        category = bands.category[:, t]
        possible = torch.maximum(bands.level, category[..., None])
        future = value.gather(2, possible)
        # For each old maximum, integrate the continuation weight over
        # the new rank. Use one random number per draw, across all maxima.
        cdf = (bands.width * future).transpose(1, 2).cumsum(2)
        fresh = cdf[:, :, -1]
        targets = uniform()[:, None].expand(-1, cdf.shape[1], -1).contiguous()
        choices = torch.searchsorted((cdf / fresh[..., None]).contiguous(), targets, right=True)
        redraw = choices.gather(1, maximum[:, None]).squeeze(1)
        if t:
            r = bands.keep[:, t - 1, None]
            same = future.flatten(1).gather(1, band * future.shape[2] + maximum)
            kept = r * same
            prob = kept / (kept + (1 - r) * fresh.gather(1, maximum))
            band = torch.where(uniform() < prob, band, redraw)
        else:
            band = redraw
        observed = category.gather(1, band)
        maximum = torch.maximum(maximum, observed)
        path.append(observed)
    return torch.stack(path, dim=2)
