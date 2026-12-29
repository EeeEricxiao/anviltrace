"""Compare two exact postprocessors on the same real v0.1.0 validation history."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch

from anviltrace import conditioning, peak, predict, source
from study import runtime

from . import evaluate, fit, scores
from .cohort import RECORDS, digest


def ordered(i):
    return ("torch", "cuda") if i % 2 == 0 else ("cuda", "torch")


def timed(call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter_ns()
    result = call()
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns() - start
    return result, elapsed, torch.cuda.max_memory_allocated() - before


@torch.inference_mode()
def benchmark(coeff_path, rounds=12, warmup=2):
    if rounds < 2 or rounds % 2 or warmup < 1:
        raise ValueError("use at least one warm-up and an even number of paired rounds")
    device = runtime.configure(False)
    pooled = predict.example()
    history = torch.from_numpy(pooled).unsqueeze(0).to(device)
    net = fit.model(device)
    params = evaluate.coefficients(coeff_path, device)
    raw = net(history, backend="cuda")
    design = conditioning.context(history)
    w = tuple(conditioning.weights(design, b) for b in params)

    def run(backend):
        return peak.compare_weights(raw.point, raw.keep, *w, backend=backend)

    for i in range(warmup):
        for name in ordered(i):
            run(name)
    elapsed = {k: [] for k in ordered(0)}
    memory = {k: [] for k in ordered(0)}
    output = {}
    for i in range(rounds):
        for name in ordered(i):
            out, ns, peak_bytes = timed(lambda key=name: run(key))
            if i == 0:
                output[name] = out
            else:
                for previous, now in zip(output[name], out, strict=True):
                    for a, b in zip(previous, now, strict=True):
                        if not torch.equal(a, b):
                            raise ValueError("nondeterministic query")
            elapsed[name].append(ns)
            memory[name].append(peak_bytes)
            del out
    errors = {}
    for method, a, b in zip(scores.METHODS[1:], output["torch"], output["cuda"], strict=True):
        errors[method] = {}
        for key, x, y in zip(peak.Reweighted._fields, a, b, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-11)
            errors[method][key] = float((x - y).abs().amax())
    medians = {key: statistics.median(v) for key, v in elapsed.items()}
    return {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "example": "S770190/12",
        "history_sha256": digest(pooled.tobytes()),
        "network_sha256": fit.NETWORK,
        "coefficients_sha256": digest(coeff_path.read_bytes()),
        "queries": ["global", "context"],
        "warmup": warmup,
        "paired_rounds": rounds,
        "max_abs": errors,
        "timings_ns": elapsed,
        "median_ns": medians,
        "speedup": medians["torch"] / medians["cuda"],
        "max_additional_allocated_bytes": {key: max(v) for key, v in memory.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, default=RECORDS / "fit.json")
    p.add_argument("--output", type=Path)
    p.add_argument("--rounds", type=int, default=12)
    args = p.parse_args()
    result = benchmark(args.fit, args.rounds)
    if args.output:
        source.write(args.output, scores.encode(result))
    print("medians (ms)", {k: v / 1e6 for k, v in result["median_ns"].items()})
    print("speedup", result["speedup"], "errors", result["max_abs"])


if __name__ == "__main__":
    main()
