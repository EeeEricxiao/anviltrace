"""Render split and self-contained pages from a shared trusted template, without the ML stack."""

from __future__ import annotations

import base64
import hashlib
import json

from .compile import ROOT

HERE = ROOT / "lab"


def text(file):
    return (HERE / file).read_text(encoding="utf-8").strip()


def b64(data):
    return base64.b64encode(data).decode("ascii")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def public_case(row):
    return {
        k: row[k]
        for k in (
            "id",
            "panel",
            "position",
            "shard",
            "index",
            "first",
            "origin",
            "issue",
            "group",
            "history",
            "future",
            "raw",
            "clip",
        )
    }


def pages(files, cases, study_bytes, peak_bytes, model, version):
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
    if model != fit["weights"]["main-4357"]:
        raise ValueError("lab and retention calibration refer to different fits")
    correction_bytes = (ROOT / "study" / "peak" / "records" / "fit.json").read_bytes()
    correction = json.loads(correction_bytes)
    config = {
        "peakFit": digest(correction_bytes),
        "peakStudyBytes": peak_bytes,
        "peak": {
            key: value["final"]["coefficients"] for key, value in correction["adjustments"].items()
        },
        "studyBytes": study_bytes,
        "retention": round(100 * fit["retention"]["main-4357"]),
        "cases": cases,
        "model": model,
        "files": {key: {"bytes": len(data), "sha256": digest(data)} for key, data in files.items()},
    }
    payload = json.dumps(config, ensure_ascii=True, sort_keys=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    checksum = b64(hashlib.sha256(script.encode("utf-8")).digest())
    icon = text("mark.svg")
    html = text("index.html")
    for key, value in (
        ("VERSION", version),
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
        yield name, raw
