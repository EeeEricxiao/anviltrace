"""Compare raw maps from the import-free SIMD module to native PyTorch."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from anviltrace import source
from anviltrace.arrival import arrival
from anviltrace.formats import CUTS, FRAMES, HISTORY, ORIGINS, SIDE, check_input, split_case
from anviltrace.predict import POOLED, Predictor, example

from .compile import ROOT

FIELDS = ("point", "cdf", "keep", "offset", "weights", "independent", "constant", "shared")


def samples(examples=None):
    yield "embedded", example()
    for value in (0, 254):
        yield str(value), np.full(POOLED, value, dtype=np.uint8)
    rng = np.random.default_rng(1436)
    noise = rng.integers(0, 255, POOLED, dtype=np.uint8)
    noise[:, 0] = np.maximum(noise[:, 0], noise[:, 1])
    yield "noise", noise
    line = np.asarray([v for k in CUTS for v in (k - 1, k, k + 1)], dtype=np.uint8)
    data = np.resize(line, (HISTORY, SIDE, SIDE))
    yield "levels", np.stack([data, data // 2], axis=1)
    if examples:
        names = sorted(examples.glob("*.avc"))
        if len(names) not in (4, 10):
            raise ValueError("expected the four validation clips or all ten illustrated events")
        for name in names:
            video = np.frombuffer(name.read_bytes(), np.uint8).reshape(FRAMES, 2, SIDE, SIDE)
            for origin in ORIGINS:
                past, _ = split_case(video, origin)
                yield f"{name.stem}-{origin}", check_input(past)


def compare(model, history, wasm, packed):
    y = model(history)
    p = y.point.unsqueeze(0)
    r = y.keep.unsqueeze(0)
    controls = [arrival(p, torch.full_like(r, v))[0] for v in (0, 0.625, 1)]
    expected = (y.point, y.cdf, y.keep, y.offset, y.weights, *controls)
    run = subprocess.run(
        ["node", "lab/infer.mjs", str(wasm.resolve()), str(packed.resolve())],
        input=history.tobytes(),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    raw = np.frombuffer(run.stdout, dtype="<f4")
    if len(raw) != sum(x.numel() for x in expected):
        raise ValueError("wrong output size")
    sizes = np.cumsum([x.numel() for x in expected])
    errors = {}
    for name, ref, out in zip(FIELDS, expected, np.split(raw, sizes[:-1]), strict=True):
        diff = np.abs(out.reshape(ref.shape) - ref.numpy())
        # Offset units are 4 km cells. Out-of-frame trajectories on the zero
        # stress case amplify small differences through the tanh nonlinearity.
        max_tol = 0.002 if name == "offset" else 0.00015
        avg_tol = 0.0002 if name == "offset" else 0.000004
        worst, mean = float(diff.max()), float(diff.mean(dtype=np.float64))
        if not (worst <= max_tol and mean <= avg_tol):
            raise ValueError(f"{name} differs: max {worst}, mean {mean}")
        errors[name] = [worst, mean]
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wasm", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("--examples", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = Predictor()
    checks = {}
    print("max absolute difference", *FIELDS)
    for name, history in samples(a.examples):
        errs = compare(model, history, a.wasm, a.packed)
        print(name, *[f"{x[0]:.3g}" for x in errs.values()], flush=True)
        checks[name] = {"input_sha256": source.digest(history.tobytes()), "errors": errs}
    if a.output:
        record = {
            "torch": str(torch.__version__),
            "node": subprocess.check_output(["node", "--version"], text=True).strip(),
            "model_sha256": model.sha256,
            "wasm_sha256": source.digest(a.wasm.read_bytes()),
            "exported_sha256": source.digest(a.packed.read_bytes()),
            "error_fields": ["maximum_absolute", "mean_absolute"],
            "comparisons": checks,
        }
        source.write(
            a.output,
            (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii"),
        )


if __name__ == "__main__":
    main()
