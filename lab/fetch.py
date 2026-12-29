"""Restore the lab examples using pinned public byte ranges."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from anviltrace import source
from anviltrace.formats import pool, split_case

CASES = Path(__file__).resolve().parents[1] / "study" / "records" / "examples.json"


def records(*, development=False):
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
    if not development:
        from study import casebook

        for panel, allowed in [("test", (5, 6)), ("transfer", (7,))]:
            rows = casebook.check(CASES.parent, panel)["cases"]
            for row in rows:
                key = row["id"]
                pattern = r"S[0-9]{6}" if panel == "test" else r"R[0-9]+-[0-9]{4}"
                if (
                    row["shard"] not in allowed
                    or row["panel"] != panel
                    or not re.fullmatch(pattern, key)
                    or not 0 <= row["index"] < source.ALL[row["shard"] - 1].count
                ):
                    raise ValueError("unexpected held-out illustration")
                values.append(
                    {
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
                )
        if len({v["id"] for v in values}) != 10:
            raise ValueError("repeated example identifier")
    for v in values:
        if (
            v["origin"] not in (12, 24, 36)
            or v["issue"]
            != (datetime.fromisoformat(v["first"]) + timedelta(minutes=5 * v["origin"])).isoformat()
        ):
            raise ValueError("mismatched issue time")
    return values


def restore(output, *, development=False, root=None):
    cases = records(development=development)
    for spec in cases:
        shard = source.ALL[spec["shard"] - 1]
        pos = source.HEAD + spec["index"] * source.RECORD
        if root is None:
            raw = source.fetch(
                "data/" + shard.key, shard.etag, shard.length, pos, pos + source.RECORD
            )
        else:
            raw = source.hwc(source.decode(source.record(root, shard, spec["index"])))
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
    meta = (json.dumps(cases, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")
    source.write(output / "examples.json", meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, help="use the local raw event cache without network access")
    p.add_argument("--development", action="store_true", help="only the four validation examples")
    args = p.parse_args()
    restore(args.output, development=args.development, root=args.root)


if __name__ == "__main__":
    main()
