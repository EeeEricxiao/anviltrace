"""Dense inverse advection, hard forecasts and a calibrated frequency control."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from anviltrace import panel, source
from anviltrace.formats import CUTS, HISTORY, ORIGINS, SIDE, STEPS, split_case

# Keep the official thresholds as bin edges, then add resolution in between.
EDGES = (4, 16, 32, 48, 60, 74, 90, 106, 120, 133, 148, 160, 170, 181, 200, 219)
ORDINAL = np.searchsorted(CUTS, np.arange(256), side="right").astype(np.int32)
BIN = np.searchsorted(EDGES, np.arange(256), side="right").astype(np.int32)
LEVELS = len(CUTS) + 1
GROUPS = len(EDGES) + 2  # includes a separate outside category
OFFSET = GROUPS * GROUPS * LEVELS
SHAPE = (2, STEPS, GROUPS, GROUPS, LEVELS, LEVELS)
HEADER = b"AVF1"
RANGE = np.arange(STEPS, dtype=np.int32)[:, None, None] * OFFSET


def single_thread():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


@dataclass(frozen=True)
class Advection:
    lag: int = 2
    smooth: float = 1.25
    speed: float = 3.5

    def __post_init__(self):
        if not 1 <= self.lag < HISTORY or not 0 < self.smooth <= 8 or not 0 < self.speed <= 12:
            raise ValueError("invalid flow parameters")


def positions(x):
    axis = np.arange(x, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis), axis=2)


def velocities(history, policy):
    """Backward DIS flow, smoothed and limited in cells per scan."""

    def image(t):
        peak, mean = history[t]
        value = cv2.addWeighted(peak, 0.5, mean, 0.5, 0)
        return cv2.GaussianBlur(value, (5, 5), 0.7)

    alg = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = alg.calc(image(-1), image(-1 - policy.lag), None)
    f = cv2.GaussianBlur(f, (0, 0), policy.smooth) / policy.lag
    norm = np.sqrt(np.square(f).sum(axis=2, keepdims=True))
    return f / np.maximum(1, norm / policy.speed)


def advect(last, flow):
    """Follow the stationary field back in time. Never feed a warped image back."""
    if (
        last.shape != (SIDE, SIDE)
        or flow.shape != (SIDE, SIDE, 2)
        or last.dtype != np.uint8
        or flow.dtype != np.float32
        or not np.isfinite(flow).all()
    ):
        raise ValueError("invalid advection input")
    xy = positions(SIDE)
    traces = np.empty((STEPS, SIDE, SIDE), np.uint8)
    broad = np.empty_like(traces)
    valid = np.empty(traces.shape, bool)
    for t in range(STEPS):
        xy += cv2.remap(flow, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = (
            (xy[:, :, 0] >= 0)
            & (xy[:, :, 0] <= SIDE - 1)
            & (xy[:, :, 1] >= 0)
            & (xy[:, :, 1] <= SIDE - 1)
        )
        region = cv2.GaussianBlur(last, (0, 0), 0.65 + 0.18 * (t + 1))
        for src, out in ((last, traces), (region, broad)):
            out[t] = cv2.remap(src, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            out[t, ~inside] = 0
        valid[t] = inside
    return traces, broad, valid


def keys(trace, broad, inside, last):
    """Build a point and a path key, both from information available at issue time."""
    current = ORDINAL[last]

    def encode(x, y, valid):
        a = np.where(valid, BIN[x], GROUPS - 1)
        b = np.where(valid, BIN[y], GROUPS - 1)
        return RANGE + (a * GROUPS + b) * LEVELS + current

    point = encode(trace, broad, inside)
    path = encode(
        np.maximum.accumulate(trace), np.maximum.accumulate(broad), np.logical_or.accumulate(inside)
    )
    return point, path


def update(counts, indices, truth):
    y = ORDINAL[truth]
    for axis, label in enumerate((y, np.maximum.accumulate(y))):
        address = (indices[axis] * LEVELS + label).ravel()
        tally = np.bincount(address, minlength=counts[axis].size)
        counts[axis] += tally.reshape(counts[axis].shape)


def fit(values, policy=Advection(), log_every=100):
    counts = np.zeros(SHAPE, np.int64)
    for i, clip in enumerate(values):
        for origin in ORIGINS:
            past, truth = split_case(clip, origin)
            field = velocities(past, policy)
            last = past[-1, 0]
            update(counts, keys(*advect(last, field), last), truth)
        if log_every and (i + 1) % log_every == 0:
            print(i + 1, "events", flush=True)
    expected = len(values) * len(ORIGINS) * SIDE * SIDE
    if not np.all(counts.sum(axis=(2, 3, 4, 5)) == expected):
        raise ValueError("case count mismatch")
    return counts


def pack(counts):
    if (
        counts.shape != SHAPE
        or counts.dtype.kind not in "iu"
        or counts.max() >= 2**32
        or counts.min() < 0
    ):
        raise ValueError("invalid count table")
    return HEADER + counts.astype("<u4").tobytes()


def unpack(raw):
    if len(raw) != 4 + 4 * np.prod(SHAPE) or raw[:4] != HEADER:
        raise ValueError("invalid calibrated control")
    return np.frombuffer(raw, dtype="<u4", offset=4).reshape(SHAPE).astype(np.int64)


def probabilities(counts):
    if counts.shape != SHAPE or counts.min() < 0:
        raise ValueError("invalid frequency shape")

    # Shrink towards all current categories in the same trajectory bin, then
    # towards a lead-specific global distribution. Both priors have weight 128.
    def shrink(x, prior):
        return (x + 128 * prior) / (x.sum(axis=-1, keepdims=True) + 128)

    marginal = counts.sum(axis=(2, 3, 4), keepdims=True).astype(np.float64) + 0.5
    climate = marginal / marginal.sum(axis=-1, keepdims=True)
    neighborhood = shrink(counts.sum(axis=4, keepdims=True), climate)
    leaf = shrink(counts, neighborhood)

    def tail(q):
        return np.cumsum(q[..., 1:][..., ::-1], axis=-1)[..., ::-1].astype(np.float32)

    return tail(leaf).reshape(2, -1, 6), tail(climate).reshape(2, STEPS, 6, 1, 1)


def rearrange(point, path):
    """Order each CDF over time and bound each new mass by its lead probability."""
    sorted_path = np.sort(path, axis=0)
    out = np.empty_like(path)
    prev = np.zeros_like(path[0])
    for t in range(STEPS):
        upper = np.minimum(1.0, prev + point[t])
        lower = np.maximum(prev, point[t])
        out[t] = np.clip(sorted_path[t], lower, upper)
        prev = out[t]
    return out


def hard(values):
    return (values[:, None] >= np.asarray(CUTS, dtype=np.uint8)[None, :, None, None]).astype(
        np.float32
    )


class Control:
    def __init__(self, counts, policy=Advection()):
        self.prob, self.climate = probabilities(counts)
        self.policy = policy

    def __call__(self, past):
        last = past[-1, 0]
        f = velocities(past, self.policy)
        trace, broad, active = advect(last, f)
        a, b = keys(trace, broad, active, last)
        point = self.prob[0, a].transpose(0, 3, 1, 2)
        path = self.prob[1, b].transpose(0, 3, 1, 2)
        return trace, point, rearrange(point, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--shards", type=int, nargs="+", choices=range(1, 5))
    args = p.parse_args()
    single_thread()
    events, values = panel.load(args.root, "train", shards=args.shards)
    result = pack(fit(values))
    source.write(args.output, result)
    print(len(events), len(result), source.digest(result))


if __name__ == "__main__":
    main()
