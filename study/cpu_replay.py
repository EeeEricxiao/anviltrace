"""Replay the primary comparison from raw scans using the public CPU predictor.

Rebuild the targets with strided tile reductions and score each issue in
NumPy. This runner shares weights, raw-record decoding and the optical flow
baseline with the experiment, but imports no GPU evaluation or metric code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch

from anviltrace import source
from anviltrace.predict import Predictor

from . import flow, freeze

CUTS = np.array([16, 74, 133, 160, 181, 219], np.uint8)[None, :, None, None]
SIZES = {"validation": 635, "test": 1050, "transfer": 1466}


def rebuild(scans):
    """An independent version of the 4 by 4 maximum and half-up mean."""
    if scans.dtype != np.uint8 or scans.shape != (49, 384, 384) or scans.max() == 255:
        raise ValueError("invalid raw sequence")
    result = np.zeros((49, 2, 96, 96), np.uint8)
    total = np.full((49, 96, 96), 8, np.uint16)
    for y in range(4):
        for x in range(4):
            patch = scans[:, y::4, x::4]
            np.maximum(result[:, 0], patch, out=result[:, 0])
            total += patch
    result[:, 1] = total >> 4
    return result


def verify(point, cdf, hits):
    """First-hit time via the realized class, including the thirteenth category."""
    if point.shape != hits.shape or cdf.shape != hits.shape or hits.dtype != np.bool_:
        raise ValueError("inconsistent score shapes")
    point = np.asarray(point, dtype=np.float64)
    cdf = np.asarray(cdf, dtype=np.float64)
    by = np.logical_or.accumulate(hits, axis=0)
    # Subtract the one-hot outcome directly from a mass vector.
    mass = np.empty((len(cdf) + 1, *cdf.shape[1:]), np.float64)
    mass[0] = cdf[0]
    np.subtract(cdf[1:], cdf[:-1], out=mass[1:-1])
    mass[-1] = 1 - cdf[-1]
    if mass.min() < -2e-6 or point.min() < -2e-6 or point.max() > 1 + 2e-6:
        raise ValueError("invalid first-hit law or point probabilities")
    index = np.where(by[-1], hits.argmax(axis=0), len(cdf))
    matrix = mass.reshape(len(cdf) + 1, -1)
    matrix[index.ravel(), np.arange(index.size)] -= 1
    return {
        "point": float(np.square(point - hits).mean()),
        "first": float(np.square(cdf - by).mean()),
        "time": float(np.square(matrix).sum() / index.size),
    }


def table(path):
    with path.open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def cases(records, name):
    events = table(records / ("transfer.csv" if name == "transfer" else "events.csv"))
    scores = table(records / name / "cases.csv")
    events = [e for e in events if e["split"] == name]
    if len(events) != SIZES[name] or len(scores) != 3 * len(events):
        raise ValueError("incomplete issue set")
    for i, e in enumerate(events):
        shard, index = int(e["shard"]), int(e["index"])
        tag = e["id"] + (f"-{index:04d}" if shard == 7 else "")
        first = datetime.fromisoformat(e["first_utc"])
        issues = scores[3 * i : 3 * i + 3]
        for j, r in enumerate(issues):
            origin = 12 * (j + 1)
            if (int(r["shard"]), int(r["index"]), r["id"], int(r["origin"]), r["issue_utc"]) != (
                shard,
                index,
                tag,
                origin,
                (first + timedelta(minutes=5 * origin)).isoformat(),
            ):
                raise ValueError(f"unexpected issue identity for {tag}")
        yield source.ALL[shard - 1], index, issues


def replay(root, split):
    lock = freeze.check()
    records = freeze.RECORDS
    folder = records / split
    meta = json.loads((folder / "summary.json").read_bytes())
    csv_hash = freeze.digest(folder / "cases.csv")
    if csv_hash != meta["files"]["cases.csv"]:
        raise ValueError("issue score file changed")
    predictor = Predictor()
    if predictor.sha256 != json.loads(freeze.LOCK.read_bytes())["weights"]["main-4357"]:
        raise ValueError("wrong model in installed package")
    flow.single_thread()
    control = flow.Control(flow.unpack((records / "flow.bin").read_bytes()))
    pooled = hashlib.sha256()
    values = {}
    for i, (shard, index, issues) in enumerate(cases(records, split)):
        raw = source.decode(source.record(root, shard, index))
        sequence = rebuild(raw)
        pooled.update(sequence)
        for row in issues:
            t = int(row["origin"])
            # The package receives only native pixels through the issue time.
            pred = predictor(raw[t - 12 : t + 1])
            history = sequence[t - 12 : t + 1]
            if pred.input_sha256 != hashlib.sha256(history).hexdigest():
                raise ValueError("public predictor preprocessed a different history")
            _, point, cdf = control(history)
            hits = sequence[t + 1 : t + 13, 0, None] >= CUTS
            for name, p, f in (
                ("main-4357", pred.point.numpy(), pred.cdf.numpy()),
                ("calibrated", point, cdf),
            ):
                for task, v in verify(p, f, hits).items():
                    key = task + "/" + name
                    expected = float(row[key])
                    diff = abs(v - expected)
                    if not np.isfinite(diff) or diff > 1e-6:
                        raise ValueError(f"{row['id']} at {t} {key} expected {expected}, got {v}")
                    values.setdefault(key, []).append((v, diff))
        if (i + 1) % 100 == 0:
            print(split, i + 1, flush=True)
    if pooled.hexdigest() != meta["pooled_sha256"]:
        raise ValueError("independently pooled bytes differ")
    checks = {}
    for key, samples in values.items():
        avg = float(np.mean([r[0] for r in samples]))
        checks[key] = {
            "mean": avg,
            "mean_difference": avg - meta["averages"][key],
            "max_abs_issue_difference": float(max(r[1] for r in samples)),
        }
    return {
        "split": split,
        "issues": 3 * SIZES[split],
        "source": "native uint8",
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "model_sha256": predictor.sha256,
        "pooled_sha256": pooled.hexdigest(),
        "freeze": lock,
        "cases_sha256": csv_hash,
        "scores": checks,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=tuple(SIZES))
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    if a.threads < 1:
        p.error("positive thread count required")
    torch.set_num_threads(a.threads)
    report = replay(a.root, a.split)
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")
    if a.output:
        source.write(a.output, raw)
    print(raw.decode("ascii"))


if __name__ == "__main__":
    main()
