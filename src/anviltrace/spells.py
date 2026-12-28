"""Exact discrete hit-count and consecutive-run laws for selected cells."""

from __future__ import annotations

import torch
from torch import Tensor

from .arrival import _layout


def _bands(p: Tensor, keep: Tensor):
    _layout(p, keep, True)
    if p.ndim != 3:
        raise ValueError("select cells as [batch, lead, threshold] first")
    cuts = p.transpose(1, 2)
    values = cuts.sort(dim=-1, stable=True).values
    ones = torch.ones_like(values[..., :1])
    edges = torch.cat((1 - ones, values, ones), dim=-1)
    return edges[..., :-1], edges.diff(dim=-1)


def _transition(state, width, keep):
    # Given a refresh, redistribute each state across rank intervals by width.
    fresh = state.sum(dim=-2, keepdim=True) * width.unsqueeze(-1)
    r = keep[:, None, None, None]
    return (1 - r) * fresh + r * state


def count_pmf(p: Tensor, keep: Tensor) -> Tensor:
    """Return [batch, lead+1, threshold] probabilities for exactly 0..T hits.

    p is [batch, lead, threshold], keep is [batch, lead-1]. This is for
    individual cell queries. The distribution counts sampled hits, with or
    without gaps. It is independent of any interpolation between scans.
    """
    low, width = _bands(p, keep)
    state = width.unsqueeze(-1)
    zero = torch.zeros_like(state)
    for t in range(p.shape[1]):
        if t:
            state = _transition(state, width, keep[:, t - 1])
        hit = low < p[:, t, :, None]
        state = torch.where(
            hit.unsqueeze(-1), torch.cat((zero, state), dim=-1), torch.cat((state, zero), dim=-1)
        )
    return state.sum(dim=-2).transpose(1, 2)


def streak_cdf(p: Tensor, keep: Tensor, length: int) -> Tensor:
    """Chance of having completed a run of at least `length` consecutive hits.

    Accepts [batch, lead, threshold] marginals and [batch, lead-1] retention.
    Output has the shape of p. The run must be wholly inside this window.
    """
    low, width = _bands(p, keep)
    if type(length) is not int or not 1 <= length <= p.shape[1]:
        raise ValueError("run length must be in 1..number of leads")
    state = width.unsqueeze(-1)
    complete = []
    for t in range(p.shape[1]):
        if t:
            state = _transition(state, width, keep[:, t - 1])
        hit = low < p[:, t, :, None]
        zero = state.sum(dim=-1, keepdim=True)
        if state.shape[-1] == length:
            complete.append((state[..., -1] * hit).sum(dim=-1))
            state = state[..., :-1]
        else:
            complete.append(torch.zeros_like(p[:, t]))
        # A miss puts all still-unsuccessful paths at run length zero.
        state = torch.cat((zero * (~hit).unsqueeze(-1), state * hit.unsqueeze(-1)), dim=-1)
    return torch.stack(complete, dim=1).cumsum(dim=1)
