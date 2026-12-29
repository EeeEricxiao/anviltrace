"""Cross-check the frozen experiment, example ranks, training and deployment receipts.

Running without options needs only Python and NumPy. These are consistency
checks. Use the replays to regenerate the underlying forecasts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import casebook, evidence, freeze, occupancy_audit
from .evidence import PRIMARY, RUNS, SPLITS, read, require

CPU = {f"{t}/{m}" for m in [PRIMARY, "calibrated"] for t in ["point", "first", "time"]}
WEB = {f"point/{PRIMARY}"} | {
    f"{t}/{m}"
    for t in ["first", "time"]
    for m in [PRIMARY, "constant-4357", "shared", "independent"]
}
BENCHMARKS = {
    "torch_forward",
    "cuda_forward",
    "torch_forward_gradient",
    "cuda_forward_gradient",
    "count_grid",
    "streak_grid_3",
    "forecast_batch",
    "forecast_single",
}


def is_digest(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def benchmark(result, runtime):
    require(
        result["shape"] == [12, 12, 6, 96, 96]
        and result["warmup"] == 8
        and result["repeats"] == 32,
        "profile design changed",
    )
    require(set(result["results"]) == BENCHMARKS, "profile coverage")
    require(
        all(result[k] == runtime[k] for k in ["torch", "cuda", "gpu"])
        and is_digest(result["batch_sha256"]),
        "profile runtime or batch",
    )
    for k, b in result["results"].items():
        samples = np.asarray(b["milliseconds"], np.float64)
        require(
            samples.shape == (32,)
            and np.isfinite(samples).all()
            and samples.min() > 0
            and b["max_extra_tensor_bytes"] > 0,
            "invalid samples for " + k,
        )
        np.testing.assert_allclose(
            np.quantile(samples, [0.1, 0.5, 0.9]),
            [b[f"p{p}_ms"] for p in (10, 50, 90)],
            rtol=1e-12,
            atol=1e-12,
        )
    err = result["peak_errors"]
    require(
        set(err) == {"cdf", "dp", "dr"} and all(0 <= x < 6e-6 for x in err.values()),
        "profile parity",
    )


def reproduction(base, fit, lock):
    rep = read(base / "reproduction.json")
    require(rep["runtime"] == fit["runtime"] and rep["freeze"] == lock, "refit conditions")
    expected = {
        f: freeze.digest(base / f) for f in ("fit.json", "curves.csv", "flow.bin", "tuning.json")
    }
    require(rep["aggregate"] == expected and set(rep["runs"]) == RUNS, "refit coverage")
    for name, r in rep["runs"].items():
        trace = fit["trace"][name]
        raw = (json.dumps(trace["result"], sort_keys=True, indent=2) + "\n").encode("ascii")
        require(
            r["artifacts"]
            == {
                "model.safetensors": fit["weights"][name],
                "recipe.json": trace["recipe_sha256"],
                "curve.csv": trace["curve_sha256"],
                "result.json": hashlib.sha256(raw).hexdigest(),
            }
            and r["loss_series"] == trace["result"]["loss_series"]
            and r["steps"] == 12000,
            "refit artifacts " + name,
        )


def rescore(base, lock, receipt):
    """Compare the independent rerun to fixed paths, never paths from the receipt."""
    require(receipt["freeze"] == lock, "rescore used different frozen inputs")
    require(set(receipt["panels"]) == set(SPLITS), "rescore panel coverage")
    files = {
        "cases.csv",
        "comparison.csv",
        "reliability.csv",
        "surfaces.csv",
        "summary.json",
        "duration/issues.csv",
        "duration/comparison.csv",
        "duration/summary.json",
        "duration/thresholds.csv",
    }
    for name, n in SPLITS.items():
        data = receipt["panels"][name]
        require(data["issues"] == 3 * n, "rescore issue count")
        require(data["changed"] == [] and set(data["sha256"]) == files, "rescore coverage")
        for filename in sorted(files):
            actual = freeze.digest(base / name / filename)
            require(data["sha256"][filename] == actual, f"rescore digest {name}/{filename}")
        columns = set()
        for filename in ("cases.csv", "duration/issues.csv"):
            with (base / name / filename).open(encoding="ascii", newline="") as f:
                columns.update(next(csv.reader(f))[5:])
        delta = data["max_abs_issue_difference"]
        require(set(delta) == columns and len(columns) == 72, "rescore score columns")
        require(all(type(v) is float and v == 0.0 for v in delta.values()), "rescore differs")


def replay(record, name, model, summary, lock, web):
    require(
        record["split"] == name
        and record["issues"] == 3 * SPLITS[name]
        and record["cases_sha256"] == summary["files"]["cases.csv"]
        and record["model_sha256"] == model
        and record["pooled_sha256"] == summary["pooled_sha256"],
        "different replay population, inputs or weights",
    )
    if web:
        require(
            record["events"] == SPLITS[name]
            and is_digest(record["wasm_sha256"])
            and is_digest(record["exported_sha256"]),
            "runtime hashes",
        )
        rows = record["metrics"]
    else:
        require(record["freeze"] == lock and record["source"] == "native uint8", "CPU inputs")
        rows = record["scores"]
    require(set(rows) == (WEB if web else CPU), "missing replay score")
    maximum = 0.0
    for key, r in rows.items():
        value = summary["averages"][key]
        actual = abs(r["mean"] - value)
        if web:
            limit = r["max_abs_issue_error"]
            require(
                abs(r["published"] - value) < 1e-14
                and actual - 1e-11 <= r["mean_abs_issue_error"] <= limit + 1e-14
                and r["mean_abs_issue_error"] >= 0,
                "web error summary",
            )
        else:
            limit = r["max_abs_issue_difference"]
            require(abs((r["mean"] - value) - r["mean_difference"]) < 1e-14, "CPU error summary")
        # The CSV records have 12 significant digits.
        require(0 <= limit <= 1e-6 and actual <= limit + 1e-11, "replay tolerance " + key)
        maximum = max(maximum, limit)
    return maximum


def archives(base, fit, root=None):
    manifest = read(base / "archives.json")
    require(
        {k: manifest[k] for k in fit["development"]} == fit["development"], "development archives"
    )
    require(len(manifest) == 7, "archive count")
    for row in manifest.values():
        require(
            row["bytes"] > 0
            and all(is_digest(row[key]) for key in ("sha256", "rows_sha256", "pooled_sha256")),
            "archive fingerprints",
        )
    if root is not None:
        from .collect import receipt

        require(receipt(root, range(1, 8)) == manifest, "local archive receipts changed")


def deployment(base, fit, lock):
    result = read(base / "deployment.json")
    clips = {r["id"]: r["clip"] for r in read(base / "examples.json")}
    for name in ("test", "transfer"):
        for row in read(base / name / "examples.json")["cases"]:
            clips[row["id"]] = row["clip"]
    require(
        len(clips) == 10
        and result["clips"] == clips
        and result["issues"] == 30
        and result["freeze"] == lock,
        "deployment inputs changed",
    )
    errors = result["max_abs_issue_error"]
    require(set(errors) == RUNS | {"mixture"}, "deployment coverage")
    for name, pair in errors.items():
        require(
            set(pair) == {"point", "first", "time"} and all(0 <= v <= 1e-6 for v in pair.values()),
            "deployment differences " + name,
        )
    catalog = read(base.parent.parent / "src" / "anviltrace" / "assets" / "study.json")
    require(
        catalog["weights"] == fit["weights"]
        and catalog["instant_retention"]
        == {k: v for k, v in fit["retention"].items() if k.startswith("instant-")},
        "installed fit profiles differ from the frozen design",
    )


def parity(base, model, exports):
    record = read(base / "parity.json")
    require(
        record["model_sha256"] == model
        and (record["wasm_sha256"], record["exported_sha256"]) in exports,
        "map parity uses different weights or WebAssembly",
    )
    cases = read(base / "examples.json")
    for name in ("test", "transfer"):
        cases.extend(read(base / name / "examples.json")["cases"])
    keys = {"embedded", "0", "254", "noise", "levels"}
    data = record["comparisons"]
    require(data["embedded"]["input_sha256"] == cases[0]["history"], "different bundled history")
    for r in cases:
        tag = r["id"]
        for t in (12, 24, 36):
            keys.add(f"{tag}-{t}")
        require(data[f"{tag}-{r['origin']}"]["input_sha256"] == r["history"], "history parity")
    require(set(data) == keys and len(keys) == 35, "map test coverage")
    for entry in data.values():
        errors = entry["errors"]
        require(
            is_digest(entry["input_sha256"])
            and set(errors)
            == {"point", "cdf", "keep", "offset", "weights", "independent", "constant", "shared"},
            "map fields",
        )
        for k, (worst, mean) in errors.items():
            peak, avg = (0.002, 0.0002) if k == "offset" else (0.00015, 0.000004)
            require(0 <= mean <= worst <= peak and mean <= avg, "map parity tolerance")


# Import-free baseline compiled at c58b067 with the same Zig build recipe.
REFERENCE_ENGINE = "e1d10e4a57c687b3594434c57e3e6577c8985a76df35b9cd8dbedf805a776d29"


def web_benchmark(result, batch, exports):
    require(
        (result["wasm_sha256"], result["exported_sha256"]) in exports
        and result["reference_sha256"] == REFERENCE_ENGINE
        and result["batch_sha256"] == batch,
        "web timing inputs",
    )
    require(
        result["memory_bytes"] == 24 * 2**20
        and result["returned_bytes"] == 227 * 96**2 * 4
        and result["warmup"] == 12
        and result["repeats"] == 48,
        "web timing design",
    )
    names = {
        prefix + kind for prefix in ("", "reference_") for kind in ("predict", "fixed", "spells")
    }
    require(set(result["results"]) == names, "web timing coverage")
    for key, row in result["results"].items():
        samples = np.asarray(row["milliseconds"], np.float64)
        require(
            samples.shape == (48,) and np.isfinite(samples).all() and samples.min() > 0,
            "invalid web samples for " + key,
        )
        np.testing.assert_allclose(
            np.quantile(samples, [0.1, 0.5, 0.9]),
            [row[f"p{p}_ms"] for p in (10, 50, 90)],
            rtol=1e-12,
            atol=1e-12,
        )


def exact_web(record):
    bitwise = record["bitwise"]
    # Point, CDF, retention, displacement, blend, three other CDFs and
    # one pair of hit-count and run maps for every lead.
    channels = 72 + 72 + 11 + 24 + 48 + 3 * 72 + 2 * 12
    require(
        bitwise["reference_sha256"] == REFERENCE_ENGINE
        and record["wasm_sha256"] != REFERENCE_ENGINE
        and is_digest(bitwise["output_sha256"])
        and bitwise["bytes"] == record["issues"] * 96**2 * channels * 4
        and bitwise["duration_pairs"] == record["issues"],
        "web output comparison",
    )


def check(base, models=None, root=None, site=None):
    lock = freeze.check(root=base.parent.parent, models=models)
    evidence.inventory(base)
    evidence.training(base)
    fit = read(base / "fit.json")
    archives(base, fit, root)
    reproduction(base, fit, lock)
    rescore(base, lock, read(base / "rescore.json"))
    deployment(base, fit, lock)
    profile = read(base / "benchmark.json")
    benchmark(profile, fit["runtime"])
    exports = set()
    for name in SPLITS:
        evidence.panel(base, name)
        occupancy_audit.audit(base, name)
        if name != "validation":
            casebook.check(base, name)
        folder = base / name
        meta = read(folder / "summary.json")
        cpu = read(folder / "cpu.json")
        web = read(folder / "web.json")
        model = fit["weights"][PRIMARY]
        a = replay(cpu, name, model, meta, lock, False)
        b = replay(web, name, model, meta, lock, True)
        exact_web(web)
        exports.add((web["wasm_sha256"], web["exported_sha256"]))
        print(
            f"{name}: {3 * SPLITS[name]} issues, largest score differences CPU {a:.3g}, web {b:.3g}"
        )
    require(len(exports) == 1, "mixed web runtimes")
    web_benchmark(read(base / "web-benchmark.json"), profile["batch_sha256"], exports)
    parity(base, fit["weights"][PRIMARY], exports)
    if site is not None:
        require(
            (freeze.digest(site / "engine.wasm"), freeze.digest(site / "network.avm")) in exports,
            "site differs from the replay runtime",
        )
    print(
        "Checked 9 repeated fits, 27 regenerated files, 3 panels, 6 held-out cases and deployment receipts"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, help="also check all nine weight files")
    p.add_argument(
        "--root", type=Path, help="compare local archive receipts (requires study extras)"
    )
    p.add_argument("--site", type=Path, help="compare the exact web engine and exported model")
    a = p.parse_args()
    check(freeze.RECORDS, a.models, a.root, a.site)


if __name__ == "__main__":
    main()
