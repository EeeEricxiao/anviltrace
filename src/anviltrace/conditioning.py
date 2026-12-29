"""History-only inputs to the two peak adjustments in the follow-up study."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .formats import FEATURES, HISTORY, SIDE

NAMES = (
    "intercept",
    "local_peak",
    "local_mean",
    "local_peak_history",
    "current_extent_133",
    "current_extent_181",
    "history_extent_219",
    "extent_change_133",
)
MAX_LOG_SPAN = 6.0


def context(history: Tensor) -> Tensor:
    """Transform pooled [B,13,2,96,96] histories into [B,96,96,8] covariates.

    The field counts include each cell at most once, even for the history
    statistic. Differences use the newest minus the oldest observed scan.
    """
    if (
        history.ndim != 5
        or history.shape[1:] != (HISTORY, FEATURES, SIDE, SIDE)
        or not len(history)
        or history.dtype != torch.uint8
    ):
        raise ValueError("expected pooled uint8 [B,13,2,96,96] histories")
    past = history[:, :, 0]
    if ((past == 255) | (past < history[:, :, 1])).any():
        raise ValueError("inconsistent or missing history")
    current = past[:, -1]
    high = past.amax(1)

    def extent(mask):
        n = mask.sum(dim=(1, 2), keepdim=True)
        return (torch.log1p(n.double()) / math.log1p(SIDE * SIDE)).expand_as(current)

    active = extent(current >= 133)
    return torch.stack(
        (
            torch.ones_like(active),
            current.double() / 254,
            history[:, -1, 1].double() / 254,
            high.double() / 254,
            active,
            extent(current >= 181),
            extent(high >= 219),
            active - extent(past[:, 0] >= 133),
        ),
        dim=-1,
    )


def bounded(logits: Tensor) -> tuple[Tensor, Tensor]:
    """Return positive relative weights and a mask of cells with any clipped logit."""
    shift = logits - logits.amax(-1, keepdim=True)
    limited = shift.clamp_min(-MAX_LOG_SPAN)
    return limited.exp(), (shift < -MAX_LOG_SPAN).any(-1)


def weights(design: Tensor, coefficients: Tensor) -> Tensor:
    """Apply [1,7] or [8,7] coefficients to `context` output. Return [B,7,96,96]."""
    if (
        design.ndim != 4
        or design.shape[1:] != (SIDE, SIDE, len(NAMES))
        or coefficients.shape not in {(1, 7), (len(NAMES), 7)}
        or not design.is_floating_point()
        or not coefficients.is_floating_point()
        or design.device != coefficients.device
    ):
        raise ValueError("expected covariates and [1,7] or [8,7] coefficients on one device")
    if not (torch.isfinite(coefficients).all() & torch.isfinite(design).all()):
        raise ValueError("nonfinite peak adjustment inputs")
    z = design[..., : len(coefficients)].double() @ coefficients.double()
    return bounded(z)[0].movedim(-1, 1)
