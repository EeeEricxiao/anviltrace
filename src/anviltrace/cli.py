"""Forecast a historical radar sequence locally. Research only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import __version__, adjust
from .catalog import PRIMARY, PROFILES
from .ensemble import MixturePrediction, load_study
from .formats import CUTS, STEPS
from .predict import Predictor, example, manifest, read_history


def summarize(result):
    x, y = result["cell"]
    print(f"Cell ({x}, {y})    encoded VIL >= {result['level']}    run length {result['length']}")
    print("  lead       point         by      first     run by")
    for t, p, c, f, r in zip(
        *(result[key] for key in ("minutes", "point", "by", "first", "run_by")), strict=True
    ):
        print(f" +{t:2} m  {p:10.3%} {c:10.3%} {f:10.3%} {r:10.3%}")
    print(f"No hit within 60 min  {result['none']:.3%}")
    print(f"Expected scans with a hit  {result['expected_hits']:.4f} of {STEPS}")


def main(args=None):
    parser = argparse.ArgumentParser(prog="anviltrace", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "history", nargs="?", type=Path, help="13 observed scans (.npy or .avh), default S770190"
    )
    parser.add_argument(
        "--cell",
        nargs=2,
        metavar=("X", "Y"),
        type=int,
        default=(48, 48),
        help="zero-based cell column and row",
    )
    parser.add_argument("--level", choices=CUTS, default=133, type=int)
    parser.add_argument(
        "--length", type=int, default=3, help="consecutive scans for run-by probability"
    )
    parser.add_argument(
        "--model",
        choices=(*sorted(PROFILES), "mixture"),
        default=PRIMARY,
        help="choose a verified study fit or average all three main distributions",
    )
    parser.add_argument("--models", type=Path, help="folder containing extracted study weights")
    parser.add_argument(
        "--peak-fit",
        choices=("context", "global"),
        help="apply a research-only 2018 peak adjustment to main-4357 (default keeps the base law)",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--kernel",
        choices=("torch", "cuda"),
        default="torch",
        help="cuda requires the optional CUDA bindings",
    )
    parser.add_argument(
        "--json", action="store_true", help="write all cell probabilities to stdout as JSON"
    )
    parser.add_argument("--output", type=Path, help="also save full map arrays to a new .npz")
    parser.add_argument(
        "--export-example",
        type=Path,
        help="write the embedded demonstration input to a new .avh and exit",
    )
    a = parser.parse_args(args)
    try:
        if a.peak_fit and (a.model != PRIMARY or a.export_example):
            parser.error("--peak-fit requires a main-4357 forecast")
        if a.models is None and a.model != PRIMARY:
            parser.error("select a local --models folder for additional fits")
        if a.export_example:
            if a.history or a.output or a.export_example.suffix.lower() != ".avh":
                parser.error("use --export-example FILE.avh alone")
            history = example()
            with a.export_example.open("xb") as out:
                out.write(history.tobytes())
            return
        if a.output and (a.output.suffix.lower() != ".npz" or a.output.exists()):
            parser.error("output must be a new .npz file")
        if a.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        if a.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        x = example() if a.history is None else read_history(a.history)
        engine = (
            Predictor(device=a.device, kernel=a.kernel)
            if a.models is None
            else load_study(a.models, a.model, device=a.device, kernel=a.kernel)
        )
        forecast = engine(x)
        selected = adjust.apply(forecast, x, method=a.peak_fit) if a.peak_fit else forecast
        result = selected.cell(*a.cell, level=a.level, length=a.length)
        result.update({"model": forecast.name, "input_sha256": forecast.input_sha256})
        if isinstance(forecast, MixturePrediction):
            result["member_sha256"] = list(forecast.member_sha256)
        else:
            result["model_sha256"] = forecast.model_sha256
        if a.history is None:
            result.update({"event": manifest()["event"], "issue_utc": manifest()["issue_utc"]})
        if a.output:
            arrays = (
                selected.arrays(device=a.device, backend=a.kernel)
                if a.peak_fit
                else forecast.arrays()
            )
            with a.output.open("xb") as out:
                np.savez_compressed(out, **arrays)
        if a.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print("Historical research only. Not an alert.")
            print("Model", forecast.name)
            if a.peak_fit:
                print("Experimental peak fit", a.peak_fit)
            if a.history is None:
                print(f"SEVIR {result['event']}   {result['issue_utc']} UTC")
            summarize(result)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
