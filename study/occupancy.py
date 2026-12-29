"""Score supplementary count and consecutive-run questions on the frozen forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from anviltrace import panel, source
from anviltrace.duration import count_grid, streak_grid
from anviltrace.formats import CUTS, ORIGINS

from . import freeze, metrics, plan, runtime
from .occupancy_audit import LENGTHS, METHODS, QUERIES, TASKS, tables


def outcomes(hit):
    """Actual scan count and longest completed run in a future-only window."""
    count = hit.sum(dim=1)
    streak = torch.zeros_like(count)
    longest = torch.zeros_like(count)
    for step in hit.unbind(dim=1):
        streak = (1 + streak) * step
        longest = torch.maximum(longest, streak)
    truth = torch.stack([count >= j for j in range(1, 13)] + [longest >= j for j in LENGTHS], dim=1)
    return count, truth.float()


def predict(point, keep, backend):
    pmf = count_grid(point, keep, backend=backend, validate=False)
    # Sum from the upper tail, avoiding loss of precision in rare events.
    tail = pmf[:, 12]
    thresholds = [tail]
    for j in range(11, 0, -1):
        tail = pmf[:, j] + tail
        thresholds.append(tail)
    heads = torch.stack(thresholds[::-1], dim=1)
    runs = torch.stack(
        [streak_grid(point, keep, j, backend=backend, validate=False)[:, -1] for j in LENGTHS],
        dim=1,
    )
    probabilities = torch.cat((heads, runs), dim=1)
    discrepancy = torch.stack(
        [
            (pmf.sum(dim=1) - 1).abs().amax(),
            (heads.sum(dim=1) - point.sum(dim=1)).abs().amax(),
            (runs - heads[:, [j - 1 for j in LENGTHS]]).amax(),
            runs.diff(dim=1).amax(),
            -pmf.amin(),
            -probabilities.amin(),
            probabilities.amax() - 1,
            probabilities.diff(dim=2).amax(),
        ]
    )
    if not (discrepancy <= 2e-5).all():
        raise ValueError(f"duration probability invariants failed {discrepancy.tolist()}")
    return pmf, probabilities


def score(pmf, probabilities, count, truth):
    categories = torch.arange(13, device=count.device).reshape(1, -1, 1, 1, 1)
    label = (count[:, None] == categories).float()
    err = (probabilities - truth).square()
    rps = err[:, :12].mean((1, 2, 3, 4), dtype=torch.float64)
    brier = (pmf - label).square().sum(dim=1, dtype=torch.float64).mean((1, 2, 3))
    run = err[:, 12:].mean((2, 3, 4), dtype=torch.float64)
    issues = torch.column_stack((rps, brier, run))
    totals = torch.stack(
        [t.sum((0, 3, 4), dtype=torch.float64) for t in (truth, probabilities, err)], dim=-1
    )
    return issues, totals


def encode(events, losses, summaries):
    n = len(events) * len(ORIGINS) * 96**2

    def records():
        for i, e in enumerate(events):
            for j, t in enumerate(ORIGINS):
                yield [
                    e.tag,
                    e.shard,
                    e.index,
                    t,
                    e.clock(t).isoformat(),
                    *(metrics.precise(x) for x in losses[i, j].ravel()),
                ]

    def surface():
        for m, name in enumerate(METHODS):
            for a, (kind, cut) in enumerate(QUERIES):
                for k, level in enumerate(CUTS):
                    h, p, b = summaries[m, a, k]
                    yield [
                        name,
                        kind,
                        cut,
                        level,
                        n,
                        int(h),
                        metrics.precise(p),
                        metrics.precise(b),
                    ]

    keys = [f"{task}/{name}" for name in METHODS for task in TASKS]
    cases = metrics.table(["id", "shard", "index", "origin", "issue_utc", *keys], records())
    grid = metrics.table(
        ["method", "kind", "cutoff", "level", "n", "hits", "probability_sum", "loss_sum"], surface()
    )
    averages = dict(zip(keys, losses.mean((0, 1)).ravel().tolist(), strict=True))
    return {"issues.csv": cases, "thresholds.csv": grid}, averages


@torch.inference_mode()
def evaluate(events, values, model, rate, device, batch):
    backend = runtime.backend(device)
    result = np.full((len(events), 3, len(METHODS), len(TASKS)), np.nan)
    summary = np.zeros((len(METHODS), len(QUERIES), len(CUTS), 3))
    for step, (origin, sl, x, y) in enumerate(runtime.blocks(values, device, batch)):
        count, truth = outcomes(runtime.indicators(y)[0])
        forecast = model(x, backend=backend)
        rates = [forecast.keep, *(torch.full_like(forecast.keep, r) for r in (rate, 0.0, 1.0))]
        for m, keep in enumerate(rates):
            pmf, p = predict(forecast.point, keep, backend)
            issues, total = score(pmf, p, count, truth)
            result[sl, ORIGINS.index(origin), m] = issues.cpu().numpy()
            summary[m] += total.cpu().numpy()
        if (step + 1) % 25 == 0:
            print(origin, sl.stop, "of", len(events), flush=True)
    if not np.all((result >= 0) & (result <= 2 + 1e-6)):
        raise ValueError("incomplete or invalid issue scores")
    return encode(events, result, summary)


def measure(root, split, output, device, batch):
    lock = freeze.check()
    base = freeze.RECORDS
    fit = plan.read(base / "fit.json")
    main = plan.read(base / split / "summary.json")
    if main["fit_sha256"] != freeze.digest(base / "fit.json"):
        raise ValueError("mismatched study")
    model = runtime.network(
        freeze.ROOT / "src" / "anviltrace" / "assets",
        plan.PRIMARY,
        device,
        fit["weights"][plan.PRIMARY],
    )
    events, values = panel.load(root, split)
    if source.digest(values) != main["pooled_sha256"]:
        raise ValueError("pooled data differ from primary evaluation")
    rate = fit["retention"][plan.PRIMARY]
    files, means = evaluate(events, values, model, rate, device, batch)
    report = {
        "split": split,
        "events": len(events),
        "freeze": lock,
        "primary_summary": freeze.digest(base / split / "summary.json"),
        "weights": fit["weights"][plan.PRIMARY],
        "retention": rate,
        "batch": batch,
        "backend": runtime.backend(device),
        "averages": means,
        "files": {k: source.digest(v) for k, v in files.items()},
    }
    # Generate paired intervals from the same rounded issue scores readers get.
    for name, raw in files.items():
        source.write(output / name, raw)
    source.write(output / "summary.json", plan.encode(report))
    rows = tables(base, split, output)
    source.write(output / "comparison.csv", rows)
    for key, value in means.items():
        print(key, metrics.precise(value))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("validation", "test", "transfer"))
    p.add_argument("output", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch", type=int, default=12)
    a = p.parse_args()
    measure(a.root, a.split, a.output, runtime.configure(a.cpu), a.batch)


if __name__ == "__main__":
    main()
