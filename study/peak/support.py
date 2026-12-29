"""Post hoc diagnostic for the observed zero-support event. Never alters a forecast.

The audit enumerates all 2**11 refresh masks in NumPy. Capturing a new witness
also requires the matching radar cache, PyTorch and the original network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import cohort, lock, scores

PANEL = "sep"
TAG = "R19092802137894-4-1473"
ORIGIN = 12
X, Y = 0, 40


def never(below, keep):
    """Integrate a no-hit path as the product of run minima on each mask."""
    p, r = np.asarray(below, dtype=np.float64), np.asarray(keep, dtype=np.float64)
    if p.ndim != 1 or not 1 <= len(p) <= 12 or r.shape != (len(p) - 1,):
        raise ValueError("expected 1 to 12 probabilities and one fewer retention")
    if not all(((v >= 0) & (v <= 1)).all() for v in (p, r)):
        raise ValueError("expected probabilities")
    masks = np.arange(1 << len(r))
    terms = np.ones(len(masks))
    width = np.full_like(terms, p[0])
    for t, rate in enumerate(r, 1):
        draw = (masks & (1 << (t - 1))) != 0
        terms *= np.where(draw, (1 - rate) * width, rate)
        width = np.where(draw, p[t], np.minimum(width, p[t]))
    return float(terms @ width)


def inspect(record, raw, clips, frozen):
    rows = scores.read_cases(clips, raw)
    index = next(i for i, c in enumerate(clips) if c.tag == TAG)
    fields = record["fields"]
    if (
        record["freeze_sha256"] != frozen
        or record["cases_sha256"] != cohort.digest(raw)
        or (record["tag"], record["origin"], record["cell"]) != (TAG, ORIGIN, [X, Y])
        or rows[:, :, 0].sum() != 1
        or rows[index, 0, 0] != 1
        or set(fields) != {"cuda", "cpu"}
    ):
        raise ValueError("support diagnostic has different inputs")
    output = {}
    for device, item in fields.items():
        # Network softmax and spatial mixture produce seven float32 probabilities.
        # The released exceedance probabilities use reverse cumulative sums.
        category = np.asarray(item["category"], dtype=np.float64)
        tail = np.asarray(item["tail16"], dtype=np.float64)
        truth = np.asarray(item["truth"])
        if (
            category.shape != (12, 7)
            or tail.shape != (12,)
            or truth.shape != (12,)
            or not ((category >= 0) & (category <= 1)).all()
            or not np.allclose(category.sum(1), 1, atol=5e-7, rtol=0)
            or not np.allclose(category[:, 1:].sum(1), tail, atol=5e-7, rtol=0)
            or not np.array_equal(category.astype(np.float32), category)
            or tail[0] != 1
            or truth.dtype.kind not in "iu"
            or truth.min() < 0
            or truth.max() != 11
            or item["observed_mass"] != 0
        ):
            raise ValueError("unexpected support witness")
        low = category[:, 0] / category.sum(1)
        p = never(1 - tail, item["keep"])
        q = never(low, item["keep"])
        if p != 0 or not 0 < q <= low[0] or np.float32(1 - low[0]) != 1:
            raise ValueError("saturation not reproduced")
        output[device] = {"at_5_below": float(low[0]), "as_scored": p, "category_check": q}
    if fields["cuda"]["truth"] != fields["cpu"]["truth"]:
        raise ValueError("different observations for one cell")
    return output


def capture(root, folder):
    import torch

    from anviltrace import peak
    from study import runtime

    from . import evaluate, fit, obtain

    frozen = lock.check()
    clips, values = obtain.load(root, PANEL)
    raw = (folder / PANEL / "cases.csv").read_bytes()
    index = next(i for i, c in enumerate(clips) if c.tag == TAG)
    start = index // evaluate.BATCH * evaluate.BATCH
    b = index - start
    batch = values[start : start + evaluate.BATCH]
    record = {
        "tag": TAG,
        "origin": ORIGIN,
        "cell": [X, Y],
        "cases_sha256": cohort.digest(raw),
        "freeze_sha256": frozen,
        "fields": {},
    }
    with torch.inference_mode():
        for name in ("cuda", "cpu"):
            device = runtime.configure(name == "cpu")
            model = fit.model(device)
            t, _, past, future = next(runtime.blocks(batch, device, evaluate.BATCH))
            if t != ORIGIN:
                raise ValueError("unexpected issue")
            out = model(past, backend=runtime.backend(device))
            mass = peak.peak_pmf(out.point.double(), out.keep.double())
            record["fields"][name] = {
                "category": out.category[b, :, :, Y, X].tolist(),
                "tail16": out.point[b, :, 0, Y, X].tolist(),
                "keep": out.keep[b, :, Y, X].tolist(),
                "truth": future[b, :, Y, X].tolist(),
                "observed_mass": float(mass[b, 0, Y, X]),
            }
    inspect(record, raw, clips, frozen)
    return record


def check():
    base = cohort.RECORDS
    return inspect(
        json.loads((base / "support.json").read_bytes()),
        (base / PANEL / "cases.csv").read_bytes(),
        [c for c in cohort.inventory() if c.split == PANEL],
        lock.check(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--results", type=Path, default=cohort.RECORDS)
    args = p.parse_args()
    if args.data is None and args.output is None:
        print(json.dumps(check(), indent=2))
        return
    if args.data is None or args.output is None:
        p.error("capture needs both --data and --output")
    from anviltrace.source import write

    write(args.output, scores.encode(capture(args.data, args.results)))


if __name__ == "__main__":
    main()
