"""Derive fixed-rank illustrations and display rasters from the published issue table."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from . import compare, freeze

MODELS = (compare.PRIMARY, "direct-4357")
RANKS = ("low", "middle", "high")
LEVEL = 133


def indices(entries, scores):
    """Sort by mean paired difference and select the closest issue within each event."""
    a = np.asarray(scores, dtype=np.float64)
    if a.shape != (len(entries), 3, 2) or len(entries) < 3 or not np.isfinite(a).all():
        raise ValueError("need three issues and two valid scores for each event")
    delta = a[:, :, 1] - a[:, :, 0]
    mean = delta.mean(1)
    order = sorted(range(len(mean)), key=lambda j: (mean[j], entries[j].name))
    for rank in (0, (len(mean) - 1) // 2, len(mean) - 1):
        i = order[rank]
        j = int(np.argmin(np.abs(delta[i] - mean[i])))
        yield rank, i, j


def selection(base, split):
    entries, keys, values = compare.load(base, split)
    scores = values[:, :, [keys.index("first/" + m) for m in MODELS]]
    for name, (rank, i, j) in zip(RANKS, indices(entries, scores), strict=True):
        e = entries[i]
        yield {
            "rank": rank + 1,
            "position": name,
            "id": e.name,
            "first": e.start.isoformat(),
            "index": e.index,
            "shard": e.shard,
            "origin": compare.ORIGINS[j],
            "event": scores[i].mean(axis=0).tolist(),
            "issue_scores": scores[i, j].tolist(),
        }


def raster(data):
    x = np.rint(255 * np.asarray(data, dtype=np.float64))
    if x.shape != (96, 96) or not np.all((x >= 0) & (x <= 255)):
        raise ValueError("expected a finite 96 by 96 probability map")
    return base64.b64encode(x.astype("u1").tobytes()).decode("ascii")


def read_raster(text):
    raw = base64.b64decode(text, validate=True)
    return np.frombuffer(raw, dtype=np.uint8).reshape(96, 96)


def check(base, split):
    book = json.loads((base / split / "examples.json").read_bytes())
    if book["split"] != split or book["level"] != LEVEL or book["models"] != list(MODELS):
        raise ValueError("wrong illustration design")
    for target, row in zip(selection(base, split), book["cases"], strict=True):
        for key, x in target.items():
            if isinstance(x, list):
                np.testing.assert_allclose(row[key], x, rtol=1e-12)
            elif row[key] != x:
                raise ValueError(f"event selection differs for {key}")
        y = read_raster(row["truth"])
        if not np.isin(y, [0, 255]).all():
            raise ValueError("expected a binary verification map")
        for image, loss in zip(row["maps"], row["slice_scores"], strict=True):
            p = read_raster(image)
            brier = np.square((p.astype(np.float64) - y) / 255).mean()
            # The display rounds probabilities to 1/255. Bound the error
            # on the RMS scale by the maximum rounding distance.
            if not (0 <= loss <= 1 and abs(np.sqrt(loss) - np.sqrt(brier)) <= 0.5 / 255 + 1e-7):
                raise ValueError("raster inconsistent with unrounded loss")
        if len(row["maps"]) != 2:
            raise ValueError("missing architecture")
    return book


def make(root, models, split, output):
    import torch

    from anviltrace import panel, source
    from anviltrace.formats import CUTS, split_case

    from . import plan, runtime

    freeze.check(models=models)
    base = freeze.RECORDS
    meta = plan.read(base / split / "summary.json")
    fit = plan.read(base / "fit.json")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    device = runtime.configure(True)
    networks = [runtime.network(models, m, device, fit["weights"][m]) for m in MODELS]
    events, values = panel.load(root, split)
    if source.digest(values) != meta["pooled_sha256"]:
        raise ValueError("different pooled sequence")
    keys = {e.key(): i for i, e in enumerate(events)}
    records = []
    for record in selection(base, split):
        i = keys[record["shard"], record["index"]]
        e = events[i]
        if e.tag != record["id"]:
            raise ValueError("case key mismatch")
        raw = source.decode(source.record(root, source.ALL[e.shard - 1], e.index))
        if not np.array_equal(panel.pool(raw), values[i]):
            raise ValueError("raw and pooled scans differ")
        t = record["origin"]
        x, y = split_case(values[i], t)
        truth = np.maximum.accumulate(y, axis=0)[:, None] >= np.asarray(CUTS)[None, :, None, None]
        hit = truth[-1, CUTS.index(LEVEL)]
        maps, slice_scores = [], []
        for model, score in zip(networks, record["issue_scores"], strict=True):
            with torch.inference_mode():
                out = model(torch.from_numpy(x[None]), backend="torch")
                cdf = out.cdf[0].double().numpy()
            measured = np.square(cdf - truth).mean()
            if abs(measured - score) > 2e-6:
                raise ValueError(f"CPU issue score {measured} differs from {score}")
            view = cdf[-1, CUTS.index(LEVEL)]
            maps.append(raster(view))
            slice_scores.append(float(np.square(view - hit).mean()))
        records.append(
            {
                **record,
                "panel": split,
                "group": e.kind,
                "issue": e.clock(t).isoformat(),
                "history": source.digest(x.tobytes()),
                "future": source.digest(y.tobytes()),
                "raw": source.digest(source.hwc(raw)),
                "clip": source.digest(values[i]),
                "truth": raster(hit),
                "maps": maps,
                "slice_scores": slice_scores,
            }
        )
        print(split, record["position"], e.tag, t, record["event"], slice_scores)
    book = {"split": split, "models": list(MODELS), "level": LEVEL, "cases": records}
    source.write(output, plan.encode(book))
    if output.resolve() == (base / split / "examples.json").resolve():
        check(base, split)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("test", "transfer"))
    p.add_argument("--root", type=Path, help="verified data, required for production")
    p.add_argument("--models", type=Path, help="nine frozen networks")
    p.add_argument("--output", type=Path, help="produce the illustration file")
    a = p.parse_args()
    if a.output:
        if not a.root or not a.models:
            p.error("--output requires --root and --models")
        make(a.root, a.models, a.split, a.output)
    else:
        book = check(freeze.RECORDS, a.split)
        print(a.split, "checked", len(book["cases"]), "selected issues")


if __name__ == "__main__":
    main()
