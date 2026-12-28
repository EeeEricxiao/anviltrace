"""Array conventions shared by the public forecast API and training pipeline."""

from __future__ import annotations

import numpy as np

SIDE = 96
TILE = 4
FEATURES = 2
FRAMES = 49
HISTORY = 13
STEPS = 12
CUTS = (16, 74, 133, 160, 181, 219)
ORIGINS = (12, 24, 36)


def pool(values: np.ndarray) -> np.ndarray:
    """Pool each 4 km square into its peak and half-up rounded mean.

    One frame is sufficient. No time alignment, imputation, local normalization
    or filtering over time takes place here.
    """
    x = np.asarray(values)
    if (
        x.dtype != np.uint8
        or x.ndim != 3
        or x.shape[1:] != (SIDE * TILE, SIDE * TILE)
        or not len(x)
    ):
        raise ValueError("expected one or more 384 x 384 uint8 VIL scans")
    if x.max() == 255:
        raise ValueError("VIL code 255 marks missing data")
    y = x.reshape(len(x), SIDE, TILE, SIDE, TILE)
    peak = y.max(axis=(2, 4))
    mean = (y.sum(axis=(2, 4), dtype=np.uint16) + 8) // 16
    return np.stack((peak, mean.astype(np.uint8)), axis=1)


def check_input(x):
    values = np.asarray(x)
    if values.dtype != np.uint8 or values.shape != (HISTORY, FEATURES, SIDE, SIDE):
        raise ValueError("expected [13,2,96,96] pooled uint8 history")
    if values.max() == 255 or (values[:, 0] < values[:, 1]).any():
        raise ValueError("missing code or inconsistent peak and mean")
    return values


def split_case(event, origin):
    """Select one time origin by its zero-based last observed frame."""
    if event.dtype != np.uint8 or event.shape != (FRAMES, FEATURES, SIDE, SIDE):
        raise ValueError("unexpected event")
    if type(origin) is not int or not HISTORY - 1 <= origin < FRAMES - STEPS:
        raise ValueError("expected integer origin in 12..36")
    return event[origin + 1 - HISTORY : origin + 1], event[origin + 1 : origin + 1 + STEPS, 0]
