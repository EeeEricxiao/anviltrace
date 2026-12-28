"""Package one frozen network and a historical issue in the offline Python API."""

from __future__ import annotations

import argparse
from pathlib import Path

from anviltrace import source
from anviltrace.weights import restore

from . import plan, runtime


def bundle(models, examples, output, expected):
    demo = plan.read(examples / "examples.json")[0]
    if demo["id"] != "S770190" or demo["origin"] != 12 or demo["shard"] != 4:
        raise ValueError("unexpected example issue")
    name = plan.PRIMARY + ".safetensors"
    raw = runtime.path(models, plan.PRIMARY).read_bytes()
    if source.digest(raw) != expected:
        raise ValueError("primary weights mismatch")
    restore(raw)
    history = (examples / "S770190.avh").read_bytes()
    if source.digest(history) != demo["history"]:
        raise ValueError("example bytes differ")
    meta = {
        "model": name,
        "sha256": expected,
        "event": demo["id"],
        "history_sha256": demo["history"],
        "origin": demo["origin"],
        "issue_utc": demo["issue"],
        "source": "SEVIR VIL, validation split. Veillette, Samsi and Mattioli (2020).",
        "url": "https://registry.opendata.aws/sevir/",
    }
    for file, payload in {
        name: raw,
        "S770190.avh": history,
        "manifest.json": plan.encode(meta),
    }.items():
        source.write(output / file, payload)
        print(file, len(payload), source.digest(payload))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("examples", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=Path(__file__).resolve().parent / "records")
    a = p.parse_args()
    manifest = plan.read(a.records / "fit.json")
    bundle(a.models, a.examples, a.output, manifest["weights"][plan.PRIMARY])


if __name__ == "__main__":
    main()
