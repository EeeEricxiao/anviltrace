"""Declare the historical panel, then create the compact model input cache."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import source
from .formats import FEATURES, FRAMES, SIDE, pool

CUTS = (datetime(2018, 7, 23), datetime(2019, 1, 1))
SPLITS = ("train", "validation", "test")
ACTIVE = (*SPLITS, "transfer")
EVENTS = {"train": 1841, "validation": 635, "test": 1050, "missing": 374, "cadence": 10}


@dataclass(frozen=True)
class Event:
    name: str
    shard: int
    index: int
    episode: int
    kind: str
    first: datetime
    last: datetime
    split: str

    def clock(self, frame):
        if self.split not in ACTIVE or not 0 <= frame < FRAMES:
            raise ValueError("requires a regular, in-range frame")
        return self.first + timedelta(minutes=5 * frame)

    @property
    def tag(self):
        # Random event IDs may collide even when time and place differ.
        return self.name if self.shard != 7 else f"{self.name}-{self.index:04d}"

    def key(self):
        return self.shard, self.index


def classify(row):
    offsets = [int(n) for n in row["minute_offsets"].split(":")]
    if len(offsets) != FRAMES:
        raise ValueError("unexpected number of scans")
    center = datetime.fromisoformat(row["time_utc"])
    first = center + timedelta(minutes=offsets[0])
    last = center + timedelta(minutes=offsets[-1])
    obj = source.BY_NAME[row["file_name"]]
    random = obj == source.TRANSFER
    if random and center < datetime(2019, 10, 1):
        label = "outside"
    elif float(row["pct_missing"]) != 0:
        label = "missing"
    elif any(y - x != 5 for x, y in zip(offsets, offsets[1:], strict=False)):
        label = "cadence"
    elif random:
        label = "transfer"
    else:
        label = SPLITS[sum(center >= cut for cut in CUTS)]
    return Event(
        row["id"],
        source.ALL.index(obj) + 1,
        int(row["file_index"]),
        0 if random else int(float(row["episode_id"])),
        row["event_type"],
        first,
        last,
        label,
    )


def validate(events):
    if Counter(e.split for e in events) != EVENTS:
        raise ValueError("split sizes differ from pinned catalog")
    seen = set()
    end = None
    for name in SPLITS:
        group = [e for e in events if e.split == name]
        ids = {e.episode for e in group}
        if ids & seen:
            raise ValueError("episode leakage")
        seen.update(ids)
        if end and min(e.first for e in group) - end < timedelta(days=1):
            raise ValueError("scan times too close across splits")
        end = max(e.last for e in group)
        for e in group:
            if e.first.minute % 5 or e.first.second or e.clock(48) != e.last:
                raise ValueError("cadence mismatch")


def panel(root, *, transfer=False):
    if transfer:
        rows = source.catalog(root, transfer=True)
        events = [classify(r) for r in rows]
        if Counter(e.split for e in events) != {"outside": 736, "missing": 37, "transfer": 1466}:
            raise ValueError("unexpected out-of-period panel")
        selected = [(r, e) for r, e in zip(rows, events, strict=True) if e.split == "transfer"]
        if len({(e.first, r["llcrnrlat"], r["llcrnrlon"]) for r, e in selected}) != len(selected):
            raise ValueError("duplicate place and time")
        if any(e.clock(48) != e.last for _, e in selected):
            raise ValueError("irregular transfer sequence")
        return events
    events = [classify(r) for r in source.catalog(root)]
    validate(events)
    return events


def event_csv(events):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "shard", "index", "episode", "event_type", "first_utc", "last_utc", "split"])
    for e in events:
        w.writerow(
            [
                e.name,
                e.shard,
                e.index,
                e.episode,
                e.kind,
                e.first.isoformat(),
                e.last.isoformat(),
                e.split,
            ]
        )
    return f.getvalue().encode("ascii")


def prepare(root, number, events):
    shard = source.ALL[number - 1]
    folder = root / shard.label
    records = folder / "rows.csv"
    if not (folder / "SHA256").is_file():
        raise ValueError("verify the complete source object before pooling")
    with records.open("r", newline="", encoding="ascii") as f:
        receipts = list(csv.DictReader(f))
    out = folder / "pooled"
    report = ["id,split,hwc_sha256,pool_sha256\n"]
    selected = [e for e in events if e.shard == number]
    for e, row in zip(selected, receipts, strict=True):
        if e.name != row["id"] or e.index != int(row["index"]):
            raise ValueError("wrong receipt order")
        if e.split not in ACTIVE:
            continue
        if int(row["missing"]) != 0:
            raise ValueError("missing pixels in a catalog-complete record")
        x = source.decode(source.record(root, shard, e.index))
        if source.digest(source.hwc(x)) != row["hwc_sha256"]:
            raise ValueError("wrong event bytes")
        y = pool(x)
        raw = y.tobytes()
        source.write(out / (e.tag + ".bin"), raw)
        report.append(f"{e.tag},{e.split},{row['hwc_sha256']},{source.digest(raw)}\n")
    content = "".join(report).encode("ascii")
    source.write(folder / "pooled.csv", content)
    print(number, "pooled", len(report) - 1, source.digest(content), flush=True)


def path(root, e):
    return root / source.ALL[e.shard - 1].label / "pooled" / (e.tag + ".bin")


def load(root, split, shards=None, limit=None):
    if split not in ACTIVE:
        raise ValueError("unknown split")
    events = [
        e
        for e in panel(root, transfer=split == "transfer")
        if e.split == split and (not shards or e.shard in shards)
    ][:limit]
    if not events:
        raise ValueError(f"no events in {split}")
    checks = {}
    for idx in sorted({e.shard for e in events}):
        with (root / source.ALL[idx - 1].label / "pooled.csv").open(
            encoding="ascii", newline=""
        ) as f:
            for r in csv.DictReader(f):
                if r["split"] == split:
                    checks[r["id"]] = r["pool_sha256"]
    data = np.empty((len(events), FRAMES, FEATURES, SIDE, SIDE), dtype=np.uint8)
    for i, event in enumerate(events):
        f = path(root, event)
        if f.stat().st_size != data[i].nbytes:
            raise ValueError(f"wrong pooled length for {event.name}")
        raw = f.read_bytes()
        if source.digest(raw) != checks.get(event.tag):
            raise ValueError(f"pooled digest mismatch for {event.name}")
        data[i].reshape(-1)[:] = np.frombuffer(raw, np.uint8)
    return events, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "pool"))
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--shards", type=int, nargs="+", choices=range(1, 8), default=[1])
    args = p.parse_args()
    if 7 in args.shards and set(args.shards) != {7}:
        p.error("pool the transfer archive separately")
    events = panel(args.root, transfer=7 in args.shards)
    table = event_csv(events)
    print(Counter(e.split for e in events), source.digest(table), flush=True)
    if args.output:
        source.write(args.output, table)
    if args.action == "pool":
        for number in dict.fromkeys(args.shards):
            prepare(args.root, number, events)


if __name__ == "__main__":
    main()
