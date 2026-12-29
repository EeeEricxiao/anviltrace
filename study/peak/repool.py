"""Check every pooled input and target against native radar with an alternate tile reduction."""

from __future__ import annotations

import argparse
from pathlib import Path

from anviltrace import source

from . import cohort, lock, obtain, replay


def check_clip(root, native, clip, digests):
    shard = obtain.SHARDS[clip.archive - 1]
    raw = source.decode(source.record(native, shard, clip.index))
    # The public HDF5 row is in [y,x,t]. The cached Zstandard frame is in [t,y,x].
    if cohort.digest(raw.transpose(1, 2, 0).tobytes()) != digests[0]:
        raise ValueError(f"native receipt mismatch for {clip.tag}")
    pooled = replay.alternate_pool(raw).tobytes()
    if cohort.digest(pooled) != digests[1]:
        raise ValueError(f"alternate aggregation mismatch for {clip.tag}")
    file = root / "pooled" / (clip.tag + ".bin")
    if file.stat().st_size != len(pooled) or file.read_bytes() != pooled:
        raise ValueError(f"pooled cache mismatch for {clip.tag}")
    return raw.nbytes, len(pooled)


def verify(root, panel, entries, legacy=None):
    clips = [c for c in entries if c.split in obtain.PANELS[panel]]
    receipt = (cohort.RECORDS / (panel + ".csv")).read_bytes()
    expected = cohort.receipts(receipt, clips)
    native = legacy if legacy is not None and panel == "sep" else root / "native"
    total = pooled = 0
    for i, c in enumerate(clips, 1):
        a, b = check_clip(root, native, c, expected[c.tag])
        total += a
        pooled += b
        if i % 256 == 0:
            print(panel, i, "clips verified", flush=True)
    print(
        panel,
        len(clips),
        "clips",
        total,
        "native bytes",
        pooled,
        "matching pooled bytes",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--legacy", type=Path, help="Use the original native September archive cache")
    p.add_argument("--panel", choices=tuple(obtain.PANELS), nargs="+", default=tuple(obtain.PANELS))
    args = p.parse_args()
    lock.check()
    entries = cohort.inventory()
    for panel in args.panel:
        verify(args.root, panel, entries, args.legacy)


if __name__ == "__main__":
    main()
