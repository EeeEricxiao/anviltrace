"""Assemble one offline HTML file and an equivalent site with separate assets."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from anviltrace import __version__, source
from anviltrace.formats import split_case
from anviltrace.predict import asset, manifest
from study import casebook
from study.peak import lock as peak_lock
from study.peak import tables as peak_tables

from . import export, fetch, report
from .compile import ROOT

HERE = ROOT / "lab"


def text(file):
    return (HERE / file).read_text(encoding="utf-8").strip()


def b64(data):
    return base64.b64encode(data).decode("ascii")


def packed(data):
    u = gzip.compress(data, compresslevel=9, mtime=0)
    return u[:9] + b"\xff" + u[10:]


def check_truth(spec, clip, record, level):
    """The study masks must show all future hits in the selected issue."""
    if (spec["id"], spec["origin"]) != (record["id"], record["origin"]):
        raise ValueError("held-out issue mismatch")
    sequence = np.frombuffer(clip, dtype=np.uint8).reshape(49, 2, 96, 96)
    _, future = split_case(sequence, spec["origin"])
    actual = np.any(future >= level, axis=0)
    if not np.array_equal(255 * actual, casebook.read_raster(record["truth"])):
        raise ValueError("displayed observations differ from the source clip")


def inventory(module, examples, *, development=False):
    wasm = module.read_bytes()
    if not wasm.startswith(b"\0asm\x01\0\0\0") or len(wasm) > 100000:
        raise ValueError("unexpected module")
    raw = asset("main-4357.safetensors").read_bytes()
    if source.digest(raw) != manifest()["sha256"]:
        raise ValueError("network archive differs")
    weights = export.pack(raw)
    cases = fetch.records(development=development)
    if json.loads((examples / "examples.json").read_bytes()) != cases:
        raise ValueError("unexpected sample list")
    files = {"engine.wasm": wasm, "network.avm": weights}
    books = {}
    if not development:
        for panel in ("test", "transfer"):
            book = json.loads((fetch.CASES.parent / panel / "examples.json").read_bytes())
            books.update({c["id"]: (c, book["level"]) for c in book["cases"]})
    for spec in cases:
        clip = (examples / (spec["id"] + ".avc")).read_bytes()
        if len(clip) != 903168 or source.digest(clip) != spec["clip"]:
            raise ValueError("clip mismatch")
        if "panel" in spec:
            check_truth(spec, clip, *books[spec["id"]])
        files[spec["id"] + ".avz"] = packed(clip)
    return cases, files


def build(module, examples, output, *, development=False):
    cases, files = inventory(module, examples, development=development)
    study = report.payload(development)
    files["study.avz"] = packed(study)
    peak_study = b"" if development else peak_tables.payload()
    if peak_study:
        files["peak.avz"] = packed(peak_study)
    script = "\n".join(
        text(name)
        for name in [
            "probability.js",
            "codec.js",
            "render.js",
            "trace.js",
            "links.js",
            "spells.js",
            "peak.js",
            "peak-view.js",
            "peak-stats.js",
            "peak-study.js",
            "study.js",
            "app.js",
        ]
    )
    worker = text("runtime.js") + "\n" + text("worker.js")
    if "</script" in (script + worker).lower():
        raise ValueError("embedded script contains a closing tag")
    fit = json.loads((ROOT / "study" / "records" / "fit.json").read_bytes())
    if manifest()["sha256"] != fit["weights"]["main-4357"]:
        raise ValueError("lab and retention calibration refer to different fits")
    peak_lock.check()
    correction_bytes = (ROOT / "study" / "peak" / "records" / "fit.json").read_bytes()
    correction = json.loads(correction_bytes)
    config = {
        "peakFit": source.digest(correction_bytes),
        "peakStudyBytes": len(peak_study),
        "peak": {
            key: value["final"]["coefficients"] for key, value in correction["adjustments"].items()
        },
        "studyBytes": len(study),
        "retention": round(100 * fit["retention"]["main-4357"]),
        "cases": cases,
        "model": manifest()["sha256"],
        "files": {
            key: {"bytes": len(data), "sha256": source.digest(data)} for key, data in files.items()
        },
    }
    payload = json.dumps(config, ensure_ascii=True, sort_keys=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    checksum = b64(hashlib.sha256(script.encode("utf-8")).digest())
    icon = text("mark.svg")
    html = text("index.html")
    for key, value in (
        ("VERSION", __version__),
        ("LOGO", icon),
        ("ICON", "data:image/svg+xml;base64," + b64(icon.encode())),
        (
            "STYLE",
            "\n".join(
                text(name) for name in ("style.css", "study.css", "peak.css", "peak-study.css")
            ),
        ),
        ("PEAK_STUDY", text("peak-study.html")),
        ("PEAK", text("peak.html")),
        ("GUIDE", text("guide.html")),
        ("STUDY", text("study.html")),
        ("CONFIG", payload),
        ("WORKER", worker),
        ("SCRIPT", script),
    ):
        token = "{{" + key + "}}"
        if token not in html:
            raise ValueError(f"missing slot {key}")
        html = html.replace(token, value)
    for offline, name in [(True, "AnvilTrace.html"), (False, "site/index.html")]:
        access = "none" if offline else "self"
        policy = (
            f"default-src 'none'; base-uri 'none'; form-action 'none'; connect-src '{access}'; "
            f"script-src 'sha256-{checksum}' 'wasm-unsafe-eval'; worker-src blob:; "
            "style-src 'unsafe-inline'; img-src data: blob:"
        )
        blocks = [
            f'<script type="application/octet-stream" id="asset-{key}">'
            + (b64(data) if offline else "")
            + "</script>"
            for key, data in files.items()
        ]
        body = html.replace("{{CSP}}", policy).replace("{{ASSETS}}", "\n".join(blocks)) + "\n"
        raw = body.encode("utf-8")
        source.write(output / name, raw)
        print(name, len(raw), source.digest(raw))
    for name, data in files.items():
        source.write(output / "site" / name, data)
        print(name, len(data), source.digest(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wasm", type=Path)
    p.add_argument("examples", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--development", action="store_true", help="preview with validation scores only")
    a = p.parse_args()
    build(a.wasm, a.examples, a.output, development=a.development)


if __name__ == "__main__":
    main()
