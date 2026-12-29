"""Measure the frozen path calculation after warm-up on real validation forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anviltrace import source
from anviltrace.arrival import arrival
from anviltrace.duration import count_grid, streak_grid
from anviltrace.formats import ORIGINS, split_case
from anviltrace.weights import load_model

from . import freeze, plan, runtime


def batch(examples):
    """Four validation events, three origins each. Never time repeated random data."""
    for r in plan.read(freeze.RECORDS / "examples.json"):
        raw = (examples / (r["id"] + ".avc")).read_bytes()
        if source.digest(raw) != r["clip"]:
            raise ValueError("unexpected example input")
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(49, 2, 96, 96)
        for t in ORIGINS:
            yield split_case(frames, t)[0]


def summarize(samples):
    q = np.quantile(samples, [0.1, 0.5, 0.9])
    return {
        "p10_ms": float(q[0]),
        "p50_ms": float(q[1]),
        "p90_ms": float(q[2]),
        "milliseconds": samples,
    }


def measure(steps, repeats, warmup):
    # Interleave in a balanced order. Each sample includes a complete
    # forward or forward plus pullback, never a backward with a cached graph.
    samples = {k: [] for k in steps}
    peaks = {k: [] for k in steps}
    order = list(steps)
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(warmup):
        for f in steps.values():
            f()
    torch.cuda.synchronize()
    for i in range(repeats):
        for key in order[i % len(order) :] + order[: i % len(order)]:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            begin.record()
            result = steps[key]()
            end.record()
            end.synchronize()
            samples[key].append(begin.elapsed_time(end))
            peaks[key].append(torch.cuda.max_memory_allocated() - base)
            del result
    return {
        k: {**summarize(x), "max_extra_tensor_bytes": max(peaks[k])} for k, x in samples.items()
    }


def benchmark(examples, repeats=32, warmup=8):
    if repeats < 8 or warmup < 1:
        raise ValueError("need warmup and eight or more timed samples")
    freeze.check()
    device = runtime.configure(False)
    meta = plan.read(freeze.RECORDS / "fit.json")
    model = load_model(
        freeze.ROOT / "src/anviltrace/assets/main-4357.safetensors",
        sha256=meta["weights"][plan.PRIMARY],
    ).to(device)
    x = torch.from_numpy(np.stack(list(batch(examples)))).to(device)
    with torch.no_grad():
        result = model(x, backend="cuda")
        p = result.point.contiguous()
        keep = result.keep.contiguous()
    gradient = torch.randn(
        p.shape, generator=torch.Generator(device=device).manual_seed(123), device=device
    )

    def forward(kind):
        return arrival(p, keep, backend=kind, validate=False)

    def gradient_pair(kind):
        v = p.detach().requires_grad_()
        r = keep.detach().requires_grad_()
        y = arrival(v, r, backend=kind, validate=False)
        return torch.autograd.grad(y, (v, r), gradient)

    errors = {}
    for name, a, b in zip(
        ("cdf", "dp", "dr"),
        (forward("cuda"), *gradient_pair("cuda")),
        (forward("torch"), *gradient_pair("torch")),
        strict=True,
    ):
        errors[name] = float((a - b).abs().max())
        torch.testing.assert_close(a, b, rtol=2e-5, atol=6e-6)
    torch.cuda.synchronize()
    paths = measure(
        {
            "torch_forward": lambda: forward("torch"),
            "cuda_forward": lambda: forward("cuda"),
            "torch_forward_gradient": lambda: gradient_pair("torch"),
            "cuda_forward_gradient": lambda: gradient_pair("cuda"),
        },
        repeats,
        warmup,
    )
    with torch.no_grad():
        paths.update(
            measure(
                {
                    "count_grid": lambda: count_grid(p, keep, backend="cuda", validate=False),
                    "streak_grid_3": lambda: streak_grid(
                        p, keep, 3, backend="cuda", validate=False
                    ),
                    "forecast_batch": lambda: model(x, backend="cuda"),
                    "forecast_single": lambda: model(x[:1], backend="cuda"),
                },
                repeats,
                warmup,
            )
        )
    return {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "repeats": repeats,
        "warmup": warmup,
        "batch_sha256": source.digest(x.cpu().numpy()),
        "shape": list(p.shape),
        "peak_errors": errors,
        "results": paths,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("examples", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = benchmark(a.examples)
    if a.output:
        source.write(a.output, plan.encode(result))
    print(json.dumps(result["peak_errors"]))
    for k, r in result["results"].items():
        print(k, *(round(r[f"p{j}_ms"], 4) for j in (10, 50, 90)), r["max_extra_tensor_bytes"])


if __name__ == "__main__":
    main()
