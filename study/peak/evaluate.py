"""Score the frozen models. Inputs are verified per clip and paired at issue time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anviltrace import conditioning, peak, source
from anviltrace.arrival import arrival
from anviltrace.formats import CUTS, ORIGINS
from study import runtime
from study.metrics import time_brier

from . import fit, obtain, reliability, scores
from .cohort import EXPECTED, RECORDS, SPLITS, digest

BATCH = 8
CHECK_TOLERANCE = 1e-10


def coefficients(path, device):
    record = json.loads(path.read_bytes())
    if record["network_sha256"] != fit.NETWORK or record["features"] != list(conditioning.NAMES):
        raise ValueError("different calibration profile")
    return tuple(
        torch.tensor(
            record["adjustments"][name]["final"]["coefficients"], device=device, dtype=torch.float64
        )
        for name in scores.METHODS[1:]
    )


def verify_law(out, tails):
    point, by, mass = out
    first = torch.cat((by[:, :1], by.diff(dim=1)), 1)
    defects = [
        -point.amin(),
        point.amax() - 1,
        -by.amin(),
        by.amax() - 1,
        -mass.amin(),
        (mass.sum(1) - 1).abs().amax(),
        by.diff(dim=2).amax(),
        point.diff(dim=2).amax(),
        (by[:, -1] - tails).abs().amax(),
        (point - by).amax(),
        -first.amin(),
        (first - point).amax(),
        (point[:, 0] - by[:, 0]).abs().amax(),
    ]
    return torch.stack(defects).amax()


def summarize_issue(out, limited, truth, by):
    p = out.peak[:, 1:].flip(1).cumsum(1).flip(1)
    diff = out.cdf - by
    entries = (
        (out.point - truth).square().mean((1, 2, 3, 4))[:, None],
        diff.square().mean((1, 2, 3, 4))[:, None],
        time_brier(diff)[:, None],
        limited.sum((1, 2))[:, None],
        p.mean((2, 3)),
        (p - by[:, -1]).square().mean((2, 3)),
    )
    return torch.cat(entries, 1), p, verify_law(out, p)


def predictions(forecast, design, params, backend):
    p, r = forecast.point.double(), forecast.keep.double()
    raw = peak.Reweighted(p, arrival(p, r), peak.peak_pmf(p, r, validate=False))
    weights = []
    clipped = [torch.zeros_like(design[..., 0], dtype=torch.bool)]
    for coef in params:
        w, mask = conditioning.bounded(design[..., : len(coef)] @ coef)
        weights.append(w.movedim(-1, 1))
        clipped.append(mask)
    others = peak.compare_weights(p, r, *weights, backend=backend)
    return (raw, *others), clipped


def batch(forecast, history, future, params, backend):
    # All three distributions are complete before labels are constructed.
    outputs, masks = predictions(forecast, conditioning.context(history), params, backend)
    truth, by = runtime.indicators(future)
    y = by[:, -1]
    category = y.sum(1, keepdim=True).long()
    supported = outputs[0].peak.gather(1, category) > 0
    columns = [(~supported).sum((2, 3)), y.sum((2, 3))]
    checks = []
    terminal = []
    for out, mask in zip(outputs, masks, strict=True):
        values, p, defect = summarize_issue(out, mask, truth, by)
        columns.append(values)
        terminal.append(p)
        checks.append(defect)
    error = float(torch.stack(checks).amax())
    if not np.isfinite(error) or error > CHECK_TOLERANCE:
        raise ValueError(f"probability identity failed at {error}")
    scores_np = torch.cat(columns, 1).cpu().numpy()
    observed = y.cpu().numpy()
    stats = np.stack([reliability.histogram(p.cpu().numpy(), observed) for p in terminal])
    return scores_np, stats, error


@torch.inference_mode()
def evaluate(root, split, device, params):
    clips, values = obtain.load(root, split)
    if len(clips) != EXPECTED[split] or scores.CUTS != CUTS:
        raise ValueError("different panel or levels")
    backend = runtime.backend(device)
    base = fit.model(device)
    matrix = np.full((len(clips), len(ORIGINS), len(scores.NAMES)), np.nan)
    stats = np.zeros(reliability.SHAPE)
    max_error = 0.0
    for t, sl, history, future in runtime.blocks(values, device, BATCH):
        raw = base(history, backend=backend)
        records, hist, error = batch(raw, history, future, params, backend)
        matrix[sl, ORIGINS.index(t)] = records
        stats += hist
        max_error = max(max_error, error)
        if sl.start % 256 == 0:
            print(split, t, sl.start, "clips completed in this origin before batch", flush=True)
    return clips, matrix, stats, max_error


def store(folder, split, result, device, lock_sha):
    clips, matrix, stats, max_error = result
    cases = scores.cases(clips, matrix)
    report = scores.summarize(clips, cases)
    table = reliability.encode(stats)
    reliability.verify(table, report)
    metadata = {
        "freeze_sha256": lock_sha,
        "panel_sha256": digest((RECORDS / (split + ".csv")).read_bytes()),
        "cases_sha256": digest(cases),
        "reliability_sha256": digest(table),
        "backend": runtime.backend(device),
        "batch": BATCH,
        "max_error": max_error,
    }
    source.write(folder / "cases.csv", cases)
    source.write(folder / "reliability.csv", table)
    source.write(folder / "summary.json", scores.encode(report))
    source.write(folder / "run.json", scores.encode(metadata))
    print(split, "peak", report["gaps"]["8"]["context-vs-raw"]["peak"], flush=True)


def main():
    from . import lock

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=SPLITS[2:])
    p.add_argument("output", type=Path)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    lock_sha = lock.check()
    device = runtime.configure(args.cpu)
    params = coefficients(RECORDS / "fit.json", device)
    result = evaluate(args.root, args.split, device, params)
    store(args.output / args.split, args.split, result, device, lock_sha)


if __name__ == "__main__":
    main()
