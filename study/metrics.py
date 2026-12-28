"""Streaming scores. Save matched issue-level losses as well as surface totals."""

from __future__ import annotations

import csv
import io

import numpy as np
import torch

from anviltrace import source
from anviltrace.formats import CUTS, ORIGINS, STEPS

from .plan import PRIMARY

T, K = STEPS, len(CUTS)
PROBES = (0, 5, 11)
EDGES = np.asarray(
    [
        0,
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
    ],
    dtype=np.float32,
)
BINS = len(EDGES) - 1
RELIABILITY = {PRIMARY, "mixture", "calibrated", "constant-4357", "independent", "shared"}


def table(header, rows):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return f.getvalue().encode("ascii")


def precise(x):
    if not np.isfinite(x):
        raise ValueError("nonfinite summary")
    return f"{x:.12g}"


def histogram(probs, truth):
    """Joint counts and sums in fixed bins for each (lead, level). No subsampling."""
    selected = probs[:, PROBES].contiguous()
    y = truth[:, PROBES].contiguous()
    # Compute indices with the same float32 edges in the GPU and CPU paths.
    boundary = torch.as_tensor(EDGES[1:-1], device=probs.device)
    index = torch.bucketize(selected, boundary, right=True, out_int32=True)
    width = len(PROBES) * K
    offset = torch.arange(width, dtype=torch.int32, device=probs.device)
    index += offset.view(1, len(PROBES), K, 1, 1) * BINS
    address = index.cpu().numpy().ravel()
    counts = np.bincount(address, minlength=width * BINS)
    positives = np.bincount(address, weights=y.cpu().numpy().ravel(), minlength=width * BINS)
    total = np.bincount(address, weights=selected.cpu().numpy().ravel(), minlength=width * BINS)
    return np.stack((counts, positives, total), axis=-1).reshape(len(PROBES), K, BINS, 3)


def time_brier(error):
    """Multiclass Brier score over first-hit time including the no-hit class.

    The CDF errors determine all 13 probability errors by first differences
    and one final sign reversal. Sum, do not average, over the 13 classes.
    """
    acc = error[:, :1].square().sum(dim=(1, 2, 3, 4), dtype=torch.float64)
    acc += error.diff(dim=1).square().sum(dim=(1, 2, 3, 4), dtype=torch.float64)
    acc += error[:, -1:].square().sum(dim=(1, 2, 3, 4), dtype=torch.float64)
    return acc / (error.shape[2] * error.shape[3] * error.shape[4])


def spatial_sum(x):
    return x.sum(dim=(-2, -1), dtype=torch.float64)


class Measures:
    """Expect one call per origin and consecutive slice of inventory rows."""

    def __init__(self, events, *, reliability=RELIABILITY):
        self.events = list(events)
        self.reliability = reliability
        self.cells = 0
        self.case = {}
        self.full = {}
        self.below = {}
        self.calibration = {}
        self.layout = (len(events), len(ORIGINS))
        self.size = np.zeros((T, K), dtype=np.float64)
        self.hits = {k: np.zeros((T, K, 2), dtype=np.float64) for k in ("point", "first")}
        self.seen = np.zeros(self.layout, dtype=bool)
        if not self.events or len({e.tag for e in events}) != len(events):
            raise ValueError("missing or repeated record keys")

    def begin(self, origin, sl, current, point, first):
        b, t, k, h, w = point.shape
        if (
            self.cells not in (0, h * w)
            or (t, k) != (T, K)
            or first.shape != point.shape
            or current.shape != (b, 1, k, h, w)
        ):
            raise ValueError("verification layout mismatch")
        self.cells = h * w
        self.index = (sl, ORIGINS.index(origin))
        block = self.seen[self.index]
        if block.size != b or block.any():
            raise ValueError("repeated or misaligned cases")
        self.seen[self.index] = True
        self.target = {"point": point, "first": first}
        self.inactive = 1.0 - current
        self.size += spatial_sum(self.inactive).sum(0).cpu().numpy()
        for key, y in self.target.items():
            self.hits[key][:, :, 0] += spatial_sum(y).sum(0).cpu().numpy()
            self.hits[key][:, :, 1] += spatial_sum(y * self.inactive).sum(0).cpu().numpy()

    def record(self, key, vector):
        if key not in self.case:
            self.case[key] = np.full(self.layout, np.nan)
        if np.isfinite(self.case[key][self.index]).any():
            raise ValueError("duplicate forecast key")
        self.case[key][self.index] = vector.detach().cpu().numpy()

    def score(self, name, task, value):
        target = self.target[task]
        pred = value.expand_as(target)
        key = f"{task}/{name}"
        if key not in self.full:
            self.full[key] = np.zeros((T, K), dtype=np.float64)
            self.below[key] = np.zeros((T, K), dtype=np.float64)
        tol = 2e-6
        valid = (pred.amin() >= -tol) & (pred.amax() <= 1 + tol)
        valid &= pred.diff(dim=2).amax() <= tol
        if task == "first":
            valid &= pred.diff(dim=1).amin() >= -tol
        if not valid:
            raise ValueError(f"invalid probabilities or ordering for {key}")
        error = pred - target
        if task == "first":
            self.record(f"time/{name}", time_brier(error))
        err = error.square()
        full = spatial_sum(err)
        self.record(key, full.mean((1, 2)) / self.cells)
        self.full[key] += full.sum(0).cpu().numpy()
        self.below[key] += spatial_sum(err * self.inactive).sum(0).cpu().numpy()
        if name in self.reliability:
            bins = histogram(pred, target)
            self.calibration.setdefault(key, np.zeros_like(bins))[:] += bins

    def check(self):
        if not self.seen.all() or not self.case:
            raise ValueError("missing forecasts")
        for key, values in self.case.items():
            maximum = 2 if key.startswith("time/") else 1
            if (
                not np.isfinite(values).all()
                or np.any(values < 0)
                or np.any(values > maximum + 1e-6)
            ):
                raise ValueError(f"invalid losses for {key}")
            if key in self.full:
                avg = self.full[key].mean() / (self.seen.size * self.cells)
                np.testing.assert_allclose(avg, values.mean(), rtol=1e-10)
        for key, hist in self.calibration.items():
            total = hist.sum(axis=2)
            expected = self.hits[key.split("/")[0]][list(PROBES), :, 0]
            np.testing.assert_array_equal(
                total[:, :, 0], np.full_like(expected, self.seen.size * self.cells)
            )
            np.testing.assert_array_equal(total[:, :, 1], expected)
            n, hits, forecast = hist.transpose(3, 0, 1, 2)
            if (
                (hits > n).any()
                or (forecast < n * (EDGES[:-1] - 1e-6)).any()
                or (forecast > n * (EDGES[1:] + 1e-6)).any()
            ):
                raise ValueError("outside calibration bin")

    def cases(self):
        keys = sorted(self.case)

        def rows():
            for i, e in enumerate(self.events):
                for j, t in enumerate(ORIGINS):
                    yield (
                        e.tag,
                        e.shard,
                        e.index,
                        t,
                        e.clock(t).isoformat(),
                        *(precise(self.case[key][i, j]) for key in keys),
                    )

        return table(["id", "shard", "index", "origin", "issue_utc", *keys], rows())

    def surfaces(self):
        def rows():
            for key in sorted(self.full):
                task, name = key.split("/")
                for t in range(T):
                    for k, cut in enumerate(CUTS):
                        h, new = self.hits[task][t, k]
                        yield (
                            task,
                            name,
                            (t + 1) * 5,
                            cut,
                            self.seen.size * self.cells,
                            int(h),
                            precise(self.full[key][t, k]),
                            int(self.size[t, k]),
                            int(new),
                            precise(self.below[key][t, k]),
                        )

        return table(
            [
                "task",
                "method",
                "lead",
                "level",
                "n",
                "hits",
                "loss_sum",
                "below_n",
                "below_hits",
                "below_loss_sum",
            ],
            rows(),
        )

    def reliability_bins(self):
        def rows():
            for key in sorted(self.calibration):
                task, name = key.split("/")
                for i, t in enumerate(PROBES):
                    for k, cut in enumerate(CUTS):
                        for j, (count, hits, forecast) in enumerate(self.calibration[key][i, k]):
                            yield (
                                task,
                                name,
                                (t + 1) * 5,
                                cut,
                                j,
                                str(EDGES[j]),
                                str(EDGES[j + 1]),
                                int(count),
                                int(hits),
                                precise(forecast),
                            )

        return table(
            [
                "task",
                "method",
                "lead",
                "level",
                "bin",
                "lower",
                "upper",
                "n",
                "hits",
                "forecast_sum",
            ],
            rows(),
        )

    def save(self, folder):
        self.check()
        files = {
            "cases.csv": self.cases(),
            "surfaces.csv": self.surfaces(),
            "reliability.csv": self.reliability_bins(),
        }
        for name, raw in files.items():
            source.write(folder / name, raw)
        return {name: source.digest(raw) for name, raw in files.items()}
