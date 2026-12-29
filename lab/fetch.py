"""Restore the lab examples using pinned public byte ranges."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from anviltrace import source
from anviltrace.formats import FEATURES, FRAMES, SIDE, pool, split_case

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


def get_clip(spec, root):
    shard = source.ALL[spec["shard"] - 1]
    pos = source.HEAD + spec["index"] * source.RECORD
    if root is None:
        raw = source.fetch("data/" + shard.key, shard.etag, shard.length, pos, pos + source.RECORD)
    else:
        raw = source.hwc(source.decode(source.record(root, shard, spec["index"])))
    if source.digest(raw) != spec["raw"]:
        raise ValueError(f"unexpected native record {spec['id']}")
    scans = np.frombuffer(raw, dtype=np.uint8).reshape(source.SIZE, source.SIZE, source.FRAMES)
    return pool(scans.transpose(2, 0, 1))


def restore_case(spec, output, root, refresh):
    history = output / (spec["id"] + ".avh")
    full = output / (spec["id"] + ".avc")
    cached = full.exists() and not refresh
    if cached:
        shape = (FRAMES, FEATURES, SIDE, SIDE)
        if full.stat().st_size != int(np.prod(shape)):
            raise ValueError(f"unexpected cached size {full}")
        clip = np.frombuffer(full.read_bytes(), dtype=np.uint8).reshape(shape)
    else:
        clip = get_clip(spec, root)
    x, y = split_case(clip, spec["origin"])
    for field, arr in [("clip", clip), ("history", x), ("future", y)]:
        if source.digest(arr.tobytes()) != spec[field]:
            raise ValueError(f"unexpected {field} for {spec['id']}")
    # Write the complete clip first so a retry can reconstruct a missing history.
    source.write(full, clip.tobytes())
    source.write(history, x.tobytes())
    return "checked" if cached else "restored"


def restore(output, *, development=False, root=None, workers=3, refresh=False):
    if not 1 <= workers <= 4:
        raise ValueError("expected one to four workers")
    cases = records(development=development)
    meta = (json.dumps(cases, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")
    index = output / "examples.json"
    if index.exists() and (index.stat().st_size != len(meta) or index.read_bytes() != meta):
        raise ValueError("example inventory differs, choose a fresh directory")
    with ThreadPoolExecutor(max_workers=workers) as pool_:
        jobs = {pool_.submit(restore_case, s, output, root, refresh): s for s in cases}
        for job in as_completed(jobs):
            spec = jobs[job]
            print(job.result(), spec["id"], spec["clip"], flush=True)
    source.write(index, meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, help="use the local raw event cache without network access")
    p.add_argument("--development", action="store_true", help="only the four validation examples")
    p.add_argument(
        "--workers", type=int, choices=range(1, 5), default=3, help="parallel records (default 3)"
    )
    p.add_argument(
        "--refresh", action="store_true", help="verify cached clips against fresh source records"
    )
    args = p.parse_args()
    restore(
        args.output,
        development=args.development,
        root=args.root,
        workers=args.workers,
        refresh=args.refresh,
    )


if __name__ == "__main__":
    main()
