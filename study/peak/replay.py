"""Independent CPU replay of all three issues in the first clip of each panel.

Use the installed model, an alternate NumPy history transform and direct
categorical losses. Rebuild the pooled inputs directly from native observations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anviltrace import peak, source
from anviltrace.predict import Predictor

from . import cohort, lock, obtain, scores


def alternate_pool(frames):
    tiles = frames.reshape(49, 96, 4, 96, 4).transpose(0, 1, 3, 2, 4).reshape(49, 96, 96, 16)
    if tiles.max() == 255:
        raise ValueError("missing native pixel")
    average = np.floor(tiles.mean(3) + 0.5).astype(np.uint8)
    return np.stack((tiles.max(3), average), axis=1)


def inputs(root, clips, legacy=None):
    c = clips[0]
    panel = c.split
    if panel in {"fit", "select"}:
        panel = "development"
    selected = [r for r in cohort.inventory() if r.split in obtain.PANELS[panel]]
    rows = (cohort.RECORDS / (panel + ".csv")).read_bytes()
    hwc, expected = cohort.receipts(rows, selected)[c.tag]
    base = legacy if legacy is not None and panel == "sep" else root / "native"
    shard = obtain.SHARDS[c.archive - 1]
    data = source.decode(source.record(base, shard, c.index))
    if cohort.digest(data.transpose(1, 2, 0).tobytes()) != hwc:
        raise ValueError("wrong native input")
    pooled = alternate_pool(data)
    if cohort.digest(pooled.tobytes()) != expected:
        raise ValueError("independent pooling mismatch")
    return pooled


def features(x):
    past = x[:, 0]
    high = np.max(past, axis=0)
    now = past[-1]

    def rate(frame, k):
        return np.log1p(np.count_nonzero(frame >= k)) / np.log1p(frame.size)

    return np.stack(
        np.broadcast_arrays(
            1.0,
            now / 254.0,
            x[-1, 1] / 254.0,
            high / 254.0,
            rate(now, 133),
            rate(now, 181),
            rate(high, 219),
            rate(now, 133) - rate(past[0], 133),
        ),
        axis=-1,
    )


def measurements(law, truth):
    point = law.point[0].numpy()
    by = law.cdf[0].numpy()
    crossed = np.logical_or.accumulate(truth, axis=0)
    first = np.diff(by, axis=0, prepend=0.0, append=1.0)
    first_true = np.diff(crossed.astype(float), axis=0, prepend=0.0, append=1.0)
    # The locked program differences CDF errors and uses peak masses for
    # terminal scores. Here use full categorical distributions and last CDF.
    return {
        "point": float(np.mean((point - truth) ** 2)),
        "by": float(np.mean((by - crossed) ** 2)),
        "first": float(np.mean(np.sum((first - first_true) ** 2, axis=0))),
        **{key: float(v) for key, v in zip(scores.FORECAST, by[-1].mean((1, 2)), strict=True)},
        **{
            key: float(v)
            for key, v in zip(scores.BRIER, ((by[-1] - crossed[-1]) ** 2).mean((1, 2)), strict=True)
        },
    }


@torch.inference_mode()
def issue(model, record, history, future):
    output = model(history)
    if output.model_sha256 != lock.BASE_SHA:
        raise ValueError("different replay model")
    p = output.point[None].double()
    r = output.keep[None].double()
    x = features(history)
    w = [torch.ones((1, 7, 96, 96), dtype=torch.float64)]
    row = {"raw/limited": 0}
    for key in scores.METHODS[1:]:
        coef = np.asarray(record["adjustments"][key]["final"]["coefficients"])
        z = x[..., : len(coef)] @ coef
        shifted = z - z.max(axis=-1, keepdims=True)
        row[key + "/limited"] = int(np.any(shifted < -6, axis=-1).sum())
        w.append(torch.from_numpy(np.exp(np.maximum(shifted, -6))).movedim(-1, 0)[None])
    laws = peak.compare_weights(p, r, *w)
    truth = np.stack([future >= level for level in scores.CUTS], axis=1)
    ever = np.any(truth, axis=0)
    for k, hit in zip(scores.CUTS, ever, strict=True):
        row[f"observed-{k}"] = int(np.count_nonzero(hit))
    labels = ever.sum(0)
    prior = peak.peak_pmf(p, r)[0].numpy()
    row["unsupported"] = int((np.take_along_axis(prior, labels[None], axis=0) == 0).sum())
    for method, law in zip(scores.METHODS, laws, strict=True):
        row.update({f"{method}/{k}": v for k, v in measurements(law, truth).items()})
    return np.array([row[k] for k in scores.NAMES])


def check(actual, reference):
    indices = [
        i
        for i, key in enumerate(scores.NAMES)
        if key.startswith("observed-") or key.endswith("/limited")
    ]
    np.testing.assert_array_equal(actual[:, indices], reference[:, indices])
    # Float32 backbone variations may move extremely small category masses to zero.
    columns = [i for i in range(1, len(scores.NAMES)) if i not in indices]
    errors = np.abs(actual[:, columns] - reference[:, columns])
    if not np.isfinite(errors).all() or np.max(errors) > 1e-5:
        raise ValueError("CPU replay differs by more than 1e-5")
    return {
        "compared": int(errors.size),
        "matched_counts": len(indices) * len(scores.ORIGINS),
        "max_error": float(errors.max()),
        "cpu_unsupported": actual[:, 0].astype(int).tolist(),
        "reference_unsupported": reference[:, 0].astype(int).tolist(),
    }


def replay(root, folder, legacy=None):
    rows = cohort.inventory()
    freeze = lock.check()
    model = Predictor()
    record = json.loads((cohort.RECORDS / "fit.json").read_bytes())
    checks = {}
    for name in cohort.SPLITS[2:]:
        clips = [c for c in rows if c.split == name]
        data = inputs(root, clips, legacy)
        raw = (folder / name / "cases.csv").read_bytes()
        reference = scores.read_cases(clips, raw)[0]
        actual = np.stack(
            [
                issue(model, record, data[t - 12 : t + 1], data[t + 1 : t + 13, 0])
                for t in scores.ORIGINS
            ]
        )
        checks[name] = {
            "clip": clips[0].tag,
            "cases_sha256": cohort.digest(raw),
            "cpu": actual.tolist(),
            **check(actual, reference),
        }
        print(name, clips[0].tag, checks[name]["max_error"], flush=True)
    return {"freeze_sha256": freeze, "torch": str(torch.__version__), "panels": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--results", type=Path, default=cohort.RECORDS)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    result = replay(a.root, a.results, a.legacy)
    if a.output:
        source.write(a.output, scores.encode(result))


if __name__ == "__main__":
    main()
