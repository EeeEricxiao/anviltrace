"""Construct the follow-up inventory using only the pinned catalog and prior inventories."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from study.compare import Entry, blocks

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
PRIOR = HERE.parent / "records"
COHORT_SHA = "8c16ddf8cde7232b4653b108c8bcce5805552f065d331a2b74761423f09ffa12"
LEGACY = {
    "events.csv": "f3b7c016defb8e5ed099517c68f40fc8e8448d251e41a97648dd4cda8878bded",
    "transfer.csv": "768e37ec57f3852aafa9597b77bc6abe8a0aef8d6ea3fabcc1aff370252626b7",
}
ARCHIVES = (
    ("2018-0901_1231", 2244, 16213716424, "0423c8516ebcd7e8b3c39c7c1ede7346-1933"),
    ("2019-0101_0430", 2256, 16300420768, "08a4044fe667800797fd398a516e69ce-1944"),
    ("2019-0501_0831", 2324, 16791745384, "2e1a4430cbd729b3541cb47f7c91a704-2002"),
    ("2019-0901_1231", 2239, 16177589614, "2e79e0247dcc133c0d44c4c8cea755c5-1929"),
)
SPLITS = ("fit", "select", "jan-apr", "may-aug", "sep")
EDGES = tuple(
    map(
        datetime.fromisoformat,
        ("2018-12-01", "2019-01-01", "2019-05-01", "2019-09-01", "2019-10-01"),
    )
)
EXCLUSIONS = {"prior-window": 1503, "missing": 666, "cadence": 24, "near-prior": 3777}
EXPECTED = dict(zip(SPLITS, (872, 387, 1153, 385, 296), strict=True))
HALF = timedelta(hours=2)
BUFFER = timedelta(minutes=250)
CADENCE = tuple(range(-120, 121, 5))
HEADER = ("id", "archive", "index", "center_utc", "nearest_prior_seconds", "split")


@dataclass(frozen=True)
class Clip:
    name: str
    archive: int
    index: int
    center: datetime
    distance: int
    split: str

    @property
    def tag(self):
        # An ID can occur multiple times within a single object.
        return f"{self.name}-{self.archive}-{self.index:04d}"

    @property
    def entry(self):
        return Entry(self.tag, self.archive, self.index, 0, self.center - HALF)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prior_midpoints(base=PRIOR):
    result = []
    for name, expected in LEGACY.items():
        raw = (base / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError("prior inventory changed")
        for row in csv.DictReader(io.StringIO(raw.decode("ascii"))):
            if row["split"] in {"train", "validation", "test", "transfer"}:
                start = datetime.fromisoformat(row["first_utc"])
                if datetime.fromisoformat(row["last_utc"]) != start + 2 * HALF:
                    raise ValueError("irregular prior window")
                result.append(start + HALF)
    if len(result) != 4992:
        raise ValueError("prior population mismatch")
    return sorted(result)


def separation(t, reference):
    at = bisect_left(reference, t)
    return min(abs(t - u) for u in reference[max(0, at - 1) : at + 1])


def assign(t, missing, offsets, distance):
    if t >= EDGES[-1]:
        return "prior-window"
    if missing != 0:
        return "missing"
    if offsets != CADENCE:
        return "cadence"
    if distance <= BUFFER:
        return "near-prior"
    return SPLITS[bisect_right(EDGES, t)]


def make(catalog):
    from anviltrace import source

    if (
        catalog.stat().st_size != source.CATALOG_SIZE
        or digest(catalog.read_bytes()) != source.CATALOG_SHA
    ):
        raise ValueError("catalog checksum mismatch")
    names = {source.Shard(*meta, "RANDOMEVENTS").key: i for i, meta in enumerate(ARCHIVES, 1)}
    prior = prior_midpoints()
    records = []
    places = set()
    with catalog.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["img_type"] != "vil" or r["file_name"] not in names:
                continue
            t = datetime.fromisoformat(r["time_utc"])
            if (r["size_x"], r["size_y"]) != ("384", "384") or t.microsecond:
                raise ValueError("unexpected dimensions or timestamp")
            distance = separation(t, prior)
            split = assign(
                t,
                float(r["pct_missing"]),
                tuple(map(int, r["minute_offsets"].split(":"))),
                distance,
            )
            if split in SPLITS:
                place = (t, r["llcrnrlat"], r["llcrnrlon"])
                if place in places:
                    raise ValueError("repeated place and time")
                places.add(place)
            records.append(
                Clip(
                    r["id"],
                    names[r["file_name"]],
                    int(r["file_index"]),
                    t,
                    int(distance.total_seconds()),
                    split,
                )
            )
    records.sort(key=lambda c: (c.archive, c.index))
    validate(records, prior)
    return records


def validate(records, prior):
    if Counter(c.split for c in records) != EXPECTED | EXCLUSIONS:
        raise ValueError("unexpected cohort sizes")
    keys = ((i, j) for i, (_, n, _, _) in enumerate(ARCHIVES, 1) for j in range(n))
    for c, key in zip(records, keys, strict=True):
        if (c.archive, c.index) != key or not re.fullmatch(r"R[0-9]{14}", c.name):
            raise ValueError("inventory row mismatch")
        dt = separation(c.center, prior)
        if dt != timedelta(seconds=c.distance):
            raise ValueError("wrong distance to prior observations")
        eligible = assign(c.center, 0, CADENCE, dt)
        if c.split not in {"missing", "cadence"} and c.split != eligible:
            raise ValueError("invalid window assignment")
    last = None
    for name in SPLITS:
        times = [c.center for c in records if c.split == name]
        if last is not None and min(times) - last <= timedelta(hours=16):
            raise ValueError("adjacent splits share a time block")
        last = max(times)


def encode(records):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(HEADER)
    for c in records:
        writer.writerow((c.name, c.archive, c.index, c.center.isoformat(), c.distance, c.split))
    return f.getvalue().encode("ascii")


def inventory(base=RECORDS):
    raw = (base / "cohort.csv").read_bytes()
    if digest(raw) != COHORT_SHA:
        raise ValueError("cohort checksum mismatch")
    rows = csv.reader(io.StringIO(raw.decode("ascii")))
    if tuple(next(rows)) != HEADER:
        raise ValueError("wrong inventory header")
    clips = [
        Clip(name, int(i), int(j), datetime.fromisoformat(t), int(seconds), label)
        for name, i, j, t, seconds, label in rows
    ]
    validate(clips, prior_midpoints())
    if encode(clips) != raw:
        raise ValueError("noncanonical inventory")
    return clips


def describe(clips):
    for name in SPLITS:
        part = [c for c in clips if c.split == name]
        entries = [c.entry for c in part]
        print(
            name,
            len(part),
            len({c.center for c in part}),
            len({c.center.date() for c in part}),
            *(int(blocks(entries, h).max()) + 1 for h in (8, 16)),
            min(c.distance for c in part) - 4 * 3600,
            "s minimum gap",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path, nargs="?")
    p.add_argument("--write", type=Path)
    args = p.parse_args()
    if args.write and not args.catalog:
        p.error("writing a new inventory requires the pinned catalog")
    if args.catalog:
        clips = make(args.catalog)
        if args.write:
            from anviltrace.source import write

            write(args.write, encode(clips))
        elif clips != inventory():
            raise ValueError("catalog and published cohort disagree")
    else:
        clips = inventory()
    print(len(clips), "inventory SHA-256", digest(encode(clips)))
    describe(clips)


RECEIPT_HEADER = ("tag", "split", "hwc_sha256", "pool_sha256")


def checked_receipt(row, c):
    if (
        len(row) != 4
        or row[:2] != [c.tag, c.split]
        or not all(re.fullmatch(r"[0-9a-f]{64}", v) for v in row[2:])
    ):
        raise ValueError("wrong clip or digest in inventory")
    return row[2], row[3]


def receipts(raw, clips):
    rows = csv.reader(io.StringIO(raw.decode("ascii")))
    if tuple(next(rows, ())) != RECEIPT_HEADER:
        raise ValueError("wrong receipt header")
    return {c.tag: checked_receipt(row, c) for row, c in zip(rows, clips, strict=True)}


if __name__ == "__main__":
    main()
