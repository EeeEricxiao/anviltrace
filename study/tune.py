"""Fit a common rank-retention constant by validation Brier score."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from anviltrace import panel, source
from anviltrace.arrival import arrival
from anviltrace.formats import CUTS, ORIGINS, STEPS

from . import plan, runtime


def sweep(point, target, grid, backend):
    """Returns [grid,threshold] totals over cases, space and time."""
    b, t, _, h, w = point.shape
    keep = point.new_empty(b, t - 1, h, w)
    values = []
    for rate in grid:
        f = arrival(point, keep.fill_(rate), backend=backend, validate=False)
        e = (f - target).square()
        values.append(e.sum(dim=(0, 1, 3, 4), dtype=torch.float64))
    return torch.stack(values)


def decision(scores, grid=plan.GRID):
    x = np.asarray(scores)
    if x.shape != (len(grid), len(CUTS)) or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("invalid validation scores")
    i = int(x.mean(axis=1).argmin())
    return {
        "rate": grid[i],
        "mean": x.mean(axis=1).tolist(),
        "by_level": x.tolist(),
    }


@torch.inference_mode()
def fit_one(values, model, device, batch, grid=plan.GRID):
    backend = runtime.backend(device)
    totals = torch.zeros((len(grid), len(CUTS)), device=device, dtype=torch.float64)
    for _, _, x, future in runtime.blocks(values, device, batch):
        _, y = runtime.indicators(future)
        z = model(x, backend=backend)
        totals += sweep(z.point, y, grid, backend)
    denom = len(values) * len(ORIGINS) * STEPS * values.shape[-2] * values.shape[-1]
    return decision(totals.cpu().numpy() / denom, grid)


def fit(root, folder, output, device, batch):
    events, values = panel.load(root, "validation")
    if len(events) != 635:
        raise ValueError("incomplete validation panel")
    models = {}
    for name in plan.CALIBRATE:
        sha = source.digest(runtime.path(folder, name).read_bytes())
        model = runtime.network(folder, name, device, sha)
        scores = fit_one(values, model, device, batch)
        models[name] = {"sha256": sha, **scores}
        print(name, scores["rate"], min(scores["mean"]), flush=True)
    info = {
        "validation_sha256": source.digest(values),
        "grid": plan.GRID,
        "models": models,
    }
    source.write(output, plan.encode(info))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    fit(a.root, a.folder, a.output, runtime.configure(a.cpu), a.batch)


if __name__ == "__main__":
    main()
