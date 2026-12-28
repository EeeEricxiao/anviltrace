"""Restore just the four illustrated records using pinned public byte ranges."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from anviltrace import source
from anviltrace.formats import pool, split_case

CASES = Path(__file__).resolve().parents[1] / "study" / "records" / "examples.json"


def records():
    values = json.loads(CASES.read_bytes())
    if len(values) != 4 or len({v["id"] for v in values}) != 4:
        raise ValueError("example identifiers differ")
    for v in values:
        if (
            v["shard"] != 4
            or not re.fullmatch(r"S[0-9]{6}", v["id"])
            or not 0 <= v["index"] < source.ALL[3].count
        ):
            raise ValueError("unexpected sample")
    return values


def restore(output):
    for spec in records():
        shard = source.ALL[spec["shard"] - 1]
        pos = source.HEAD + spec["index"] * source.RECORD
        raw = source.fetch("data/" + shard.key, shard.etag, shard.length, pos, pos + source.RECORD)
        if source.digest(raw) != spec["raw"]:
            raise ValueError("unexpected native record")
        scans = np.frombuffer(raw, dtype=np.uint8).reshape(source.SIZE, source.SIZE, source.FRAMES)
        clip = pool(scans.transpose(2, 0, 1))
        x, y = split_case(clip, spec["origin"])
        for field, arr in [("history", x), ("future", y), ("clip", clip)]:
            if source.digest(arr.tobytes()) != spec[field]:
                raise ValueError(f"unexpected {field}")
        source.write(output / (spec["id"] + ".avh"), x.tobytes())
        source.write(output / (spec["id"] + ".avc"), clip.tobytes())
        print(spec["id"], spec["clip"], flush=True)
    source.write(output / "examples.json", CASES.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    restore(args.output)


if __name__ == "__main__":
    main()
