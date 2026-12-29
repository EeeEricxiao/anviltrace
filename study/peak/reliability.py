"""Exact full-population bin sums for the terminal occurrence probabilities."""

from __future__ import annotations

import csv
import io

import numpy as np

from .scores import CUTS, METHODS

EDGES = np.array(
    [
        0,
        0.00001,
        0.00005,
        0.0001,
        0.0002,
        0.0005,
        0.001,
        0.002,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.98,
        0.99,
        0.995,
        0.998,
        0.999,
        1,
    ]
)
BINS = len(EDGES) - 1
SHAPE = (len(METHODS), len(CUTS), BINS, 4)
HEADER = ("method", "level", "left", "right", "cells", "observed", "probability_sum", "brier_sum")


def histogram(p, y):
    """For one method, input arrays are [issue, threshold, y, x]."""
    if p.shape != y.shape or p.ndim != 4 or p.shape[1] != len(CUTS):
        raise ValueError("wrong reliability shape")
    # Internal boundaries belong to the bin on the right. One is included.
    index = np.searchsorted(EDGES[1:-1], p, side="right")
    index += np.arange(len(CUTS))[None, :, None, None] * BINS
    entries = tuple(
        np.bincount(index.ravel(), weights=v, minlength=len(CUTS) * BINS)
        for v in (None, y.ravel(), p.ravel(), ((p - y) ** 2).ravel())
    )
    return np.stack(entries, axis=1).reshape(SHAPE[1:])


def keys():
    for method in METHODS:
        for k in CUTS:
            for j in range(BINS):
                yield method, str(k), str(float(EDGES[j])), str(float(EDGES[j + 1]))


def encode(values):
    if values.shape != SHAPE:
        raise ValueError("wrong reliability table")
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(HEADER)
    for key, (n, y, p, b) in zip(keys(), values.reshape(-1, 4), strict=True):
        w.writerow((*key, int(n), int(y), format(p, ".17g"), format(b, ".17g")))
    return f.getvalue().encode("ascii")


def verify(raw, summary):
    records = csv.reader(io.StringIO(raw.decode("ascii")))
    if tuple(next(records, ())) != HEADER:
        raise ValueError("invalid reliability header")
    values = np.empty(SHAPE)
    for goal, key, row in zip(values.reshape(-1, 4), keys(), records, strict=True):
        if tuple(row[:4]) != key:
            raise ValueError("wrong reliability key")
        goal[:] = row[4:]
    n, y, p, b = values.transpose(3, 0, 1, 2)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (np.floor(n) != n).any()
        or (np.floor(y) != y).any()
    ):
        raise ValueError("invalid reliability values")
    if (
        (y > n).any()
        or (b > n).any()
        or (p < n * EDGES[:-1] - 1e-7).any()
        or (p > n * EDGES[1:] + 1e-7).any()
    ):
        raise ValueError("out-of-bin reliability values")
    if (b + 1e-7 < (p - y) ** 2 / np.maximum(n, 1)).any() or (
        b > np.minimum(p + y, 2 * n - p - y) + 1e-7
    ).any():
        raise ValueError("incompatible bin sums")
    scale = summary["cells"]
    if not (n.sum(2) == scale).all():
        raise ValueError("wrong reliability count")
    for i, method in enumerate(METHODS):
        m = summary["methods"][method]
        for value, expected in ((y, summary["observed"]), (p, m["predicted"]), (b, m["brier"])):
            np.testing.assert_allclose(value[i].sum(1) / scale, expected, rtol=1e-11, atol=1e-14)
    return values
