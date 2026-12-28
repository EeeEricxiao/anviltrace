"""Select four examples by current echo coverage, before inspecting future scores."""

from __future__ import annotations

import argparse
from pathlib import Path

from anviltrace import panel, source
from anviltrace.formats import ORIGINS, split_case

from .plan import encode

GROUPS = ("Hail", "Flash Flood", "Thunderstorm Wind", "Lightning")


def select(events, values):
    if len(events) != len(values) or any(e.split != "validation" for e in events):
        raise ValueError("only validation cases are used for illustration")
    origin = ORIGINS[0]
    count = (values[:, origin, 0] >= 160).sum(axis=(1, 2))
    for group in GROUPS:
        rows = [i for i, e in enumerate(events) if e.kind == group]
        rows.sort(key=lambda i: (count[i], events[i].tag))
        if not rows:
            raise ValueError("missing validation stratum")
        i = rows[(len(rows) - 1) * 3 // 4]
        yield i


def make(root, output):
    events, values = panel.load(root, "validation")
    cases = []
    for i in select(events, values):
        event = events[i]
        origin = ORIGINS[0]
        x, y = split_case(values[i], origin)
        raw = source.decode(source.record(root, source.ALL[event.shard - 1], event.index))
        info = {
            "raw": source.digest(source.hwc(raw)),
            "id": event.tag,
            "group": event.kind,
            "first": event.first.isoformat(),
            "issue": event.clock(origin).isoformat(),
            "index": event.index,
            "shard": event.shard,
            "origin": origin,
            "history": source.digest(x),
            "future": source.digest(y.tobytes()),
            "clip": source.digest(values[i]),
            "coverage_160": int((x[-1, 0] >= 160).sum()),
        }
        print(event.tag, event.kind, info["issue"], info["coverage_160"])
        source.write(output / (event.tag + ".avh"), x.tobytes())
        source.write(output / (event.tag + ".avc"), values[i].tobytes())
        cases.append(info)
    source.write(output / "examples.json", encode(cases))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    make(a.root, a.output)


if __name__ == "__main__":
    main()
