"""NumPy-only audit of ordered issues, paired changes and time-block uncertainty."""

from __future__ import annotations

import csv
import io
import json
from datetime import timedelta

import numpy as np

from study.compare import DRAWS, GAPS, ORIGINS, RANDOM, blocks, quantiles, resample

from .cohort import digest

CUTS = (16, 74, 133, 160, 181, 219)
CELLS = 96 * 96
METHODS = ("raw", "global", "context")
PAIRS = (("context", "raw"), ("global", "raw"), ("context", "global"))
FORECAST = tuple(f"forecast-{k}" for k in CUTS)
BRIER = tuple(f"brier-{k}" for k in CUTS)
TOTALS = ("point", "by", "first")
FIELDS = (*TOTALS, "limited", *FORECAST, *BRIER)
NAMES = (
    "unsupported",
    *(f"observed-{k}" for k in CUTS),
    *(f"{name}/{field}" for name in METHODS for field in FIELDS),
)
HEADER = ("tag", "origin", "issue_utc", *NAMES)
OUTCOMES = ("peak", *TOTALS, *BRIER)


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def identity(c, t):
    return (c.tag, str(t), (c.entry.start + timedelta(minutes=t * 5)).isoformat())


def valid(values):
    if values.ndim != 3 or not len(values) or values.shape[1:] != (len(ORIGINS), len(NAMES)):
        raise ValueError("incomplete cases")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("nonfinite or negative scores")
    data = dict(zip(NAMES, values.transpose(2, 0, 1), strict=True))
    for field, key in data.items():
        if field.startswith("observed-") or field == "unsupported" or field.endswith("/limited"):
            if (key > CELLS).any() or (np.floor(key) != key).any():
                raise ValueError("invalid cell count")
        elif (key > (2 if field.endswith("/first") else 1) + 1e-12).any():
            raise ValueError("score out of range")
    if data["raw/limited"].any():
        raise ValueError("reference cannot include clipping")
    y = values[:, :, 1 : 1 + len(CUTS)] / CELLS
    if (np.diff(y, axis=2) > 0).any():
        raise ValueError("non-nested observations")
    for name in METHODS:
        pred = np.stack([data[name + "/" + k] for k in FORECAST], -1)
        loss = np.stack([data[name + "/" + k] for k in BRIER], -1)
        if (np.diff(pred, axis=2) > 1e-12).any():
            raise ValueError("non-nested predictions")
        if (loss < (pred - y) ** 2 - 1e-12).any() or (
            loss > np.minimum(pred + y, 2 - pred - y) + 1e-12
        ).any():
            raise ValueError("incompatible rates and losses")


def cases(clips, values):
    valid(values)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(HEADER)
    for clip, row in zip(clips, values, strict=True):
        for t, data in zip(ORIGINS, row, strict=True):
            w.writerow((*identity(clip, t), *(format(v, ".17g") for v in data)))
    return f.getvalue().encode("ascii")


def read_cases(clips, raw):
    rows = csv.reader(io.StringIO(raw.decode("ascii")))
    if tuple(next(rows, ())) != HEADER:
        raise ValueError("unexpected case header")
    values = np.empty((len(clips), len(ORIGINS), len(NAMES)))
    for i, c in enumerate(clips):
        for j, t in enumerate(ORIGINS):
            row = next(rows, ())
            if len(row) != len(HEADER) or tuple(row[:3]) != identity(c, t):
                raise ValueError("wrong issue time or case order")
            values[i, j] = row[3:]
    if next(rows, None) is not None:
        raise ValueError("extra case row")
    valid(values)
    return values


def summarize_average(data):
    means = dict(zip(NAMES, data.mean(0).tolist(), strict=True))
    observed = [means[f"observed-{k}"] / CELLS for k in CUTS]
    result = {}
    for name in METHODS:
        m = {field: means[f"{name}/{field}"] for field in FIELDS}
        forecasts = [m[key] for key in FORECAST]
        losses = [m[key] for key in BRIER]
        result[name] = {
            **{key: m[key] for key in TOTALS},
            "peak": float(np.mean(losses)),
            "brier": losses,
            "predicted": forecasts,
            "ratio": [a / b if b > 0 else None for a, b in zip(forecasts, observed, strict=True)],
            "limited": round(m["limited"] * len(data) * len(ORIGINS)),
        }
    return {
        "methods": result,
        "observed": observed,
        "unsupported": round(means["unsupported"] * len(data) * len(ORIGINS)),
    }


def loss_cube(data):
    fields = {key: data[:, i] for i, key in enumerate(NAMES)}
    result = []
    for name in METHODS:
        scores = np.column_stack([fields[f"{name}/{k}"] for k in (*TOTALS, *BRIER)])
        result.append(np.column_stack([scores[:, -len(CUTS) :].mean(1), scores]))
    return np.stack(result, axis=1)


def compare(clips, data, gap):
    labels = blocks([c.entry for c in clips], gap)
    size = np.bincount(labels)
    cube = loss_cube(data)
    totals = np.zeros((len(size), len(METHODS), len(OUTCOMES)))
    np.add.at(totals, labels, cube)
    center = cube.mean(0)
    draws = resample(labels) @ totals.reshape(len(size), -1)
    draws = draws.reshape(DRAWS, *center.shape)
    dropped = (totals.sum(0) - totals) / (len(clips) - size)[:, None, None]
    rare = data[:, NAMES.index("observed-219")] > 0
    output = {
        "blocks": len(size),
        "largest_block": int(size.max()),
        "blocks_with_219": len(np.unique(labels[rare])),
    }
    for candidate, reference in PAIRS:
        a, b = map(METHODS.index, (candidate, reference))
        rows = {}
        for i, key in enumerate(OUTCOMES):
            difference = center[b, i] - center[a, i]
            change = draws[:, b, i] - draws[:, a, i]
            leave = dropped[:, b, i] - dropped[:, a, i]
            delta = cube[:, b, i] - cube[:, a, i]
            rows[key] = {
                "improvement": float(difference),
                "improvement_ci": quantiles(change),
                "skill_pct": float(100 * difference / center[b, i]) if center[b, i] > 0 else None,
                "skill_ci_pct": quantiles(100 * change / draws[:, b, i])
                if (draws[:, b, i] > 0).all()
                else None,
                "omit_one_block": [float(leave.min()), float(leave.max())],
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "losses": int((delta < 0).sum()),
            }
        output[f"{candidate}-vs-{reference}"] = rows
    return output


def summarize(clips, raw):
    values = read_cases(clips, raw)
    data = values.mean(1)
    if len({c.split for c in clips}) != 1:
        raise ValueError("summarize each split separately")
    return {
        "cases_sha256": digest(raw),
        "split": clips[0].split,
        "clips": len(clips),
        "issues": len(clips) * len(ORIGINS),
        "centers": len({c.center for c in clips}),
        "cells": len(clips) * len(ORIGINS) * CELLS,
        "clips_with_219": int((data[:, NAMES.index("observed-219")] > 0).sum()),
        "draws": DRAWS,
        "seed": RANDOM,
        "levels": list(CUTS),
        "gaps": {str(h): compare(clips, data, h) for h in GAPS},
        **summarize_average(data),
    }
