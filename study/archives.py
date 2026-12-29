"""Collect release fingerprints for all seven verified source objects."""

from __future__ import annotations

import argparse
from pathlib import Path

from anviltrace import source

from . import collect, freeze, plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    freeze.check()
    manifest = collect.receipt(a.root, range(1, 8))
    fit = plan.read(freeze.RECORDS / "fit.json")
    if any(manifest[k] != v for k, v in fit["development"].items()):
        raise ValueError("development input records changed")
    if a.output:
        source.write(a.output, plan.encode(manifest))
    elif manifest != plan.read(freeze.RECORDS / "archives.json"):
        raise ValueError("archive records differ")
    print(
        len(manifest),
        "archive receipts",
        sum(m["bytes"] for m in manifest.values()),
        "source bytes",
    )


if __name__ == "__main__":
    main()
