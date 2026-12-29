"""Population integrity and offline range-reader tests for the second study."""

import io
from collections import Counter
from datetime import datetime, timedelta
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest

from anviltrace import source
from study.compare import blocks
from study.peak import cohort, obtain


def test_exclusion_priority_and_closed_guard():
    def choose(center="2019-05-01", missing=0, offsets=cohort.CADENCE, gap=15001):
        return cohort.assign(
            datetime.fromisoformat(center), missing, offsets, timedelta(seconds=gap)
        )

    assert choose("2019-10-01", 1, (), 0) == "prior-window"
    assert choose(missing=0.02, offsets=(), gap=0) == "missing"
    assert choose(offsets=cohort.CADENCE[:-1], gap=0) == "cadence"
    assert choose(gap=15000) == "near-prior"
    assert choose("2019-04-30T23:59:59") == "jan-apr"
    assert choose() == "may-aug"
    assert choose("2018-12-01") == "select"


def test_actual_windows_against_every_old_split():
    clips = cohort.inventory()
    assert len(clips) == len({c.tag for c in clips}) == 9063
    assert len({c.name for c in clips}) < len(clips)
    active = [c for c in clips if c.split in cohort.SPLITS]
    assert Counter(c.split for c in active) == cohort.EXPECTED
    assert min(c.distance for c in active) - 4 * 3600 == 700
    assert [
        int(blocks([c.entry for c in active if c.split == s]).max()) + 1 for s in cohort.SPLITS
    ] == [64, 21, 63, 34, 15]
    # Independent all-pairs check. Compute differences between start times.
    prior = np.asarray(cohort.prior_midpoints(), dtype="datetime64[s]") - np.timedelta64(2, "h")
    lookup = {c.center: c.distance for c in active}
    for t, dist in lookup.items():
        start = np.datetime64(t - cohort.HALF, "s")
        assert np.abs(prior - start).min() == np.timedelta64(dist, "s")
        assert dist > 4 * 3600 + 600


def test_inventory_rejects_edit(tmp_path):
    rows = (cohort.RECORDS / "cohort.csv").read_bytes()
    (tmp_path / "cohort.csv").write_bytes(rows.replace(b",fit\n", b",sep\n", 1))
    with pytest.raises(ValueError, match="checksum"):
        cohort.inventory(tmp_path)


def test_ranges_never_span_gaps():
    indices = [0, 2, 3, 4, 5, 6, 7, 10, 11]
    assert list(obtain.groups(indices)) == [(0, 1), (2, 6), (6, 8), (10, 12)]
    assert list(obtain.groups([])) == []
    with pytest.raises(ValueError, match="increasing"):
        list(obtain.groups([5, 5]))
    for selected in obtain.PANELS.values():
        members = [c for c in cohort.inventory() if c.split in selected]
        assert len({c.archive for c in members}) == 1
        selected_indices = [c.index for c in members]
        assert [
            i for a, b in obtain.groups(selected_indices) for i in range(a, b)
        ] == selected_indices


class Reply(io.BytesIO):
    status = 206

    def __init__(self, req, shard, raw=b"abcdefgh", **overrides):
        super().__init__(raw)
        self.url = req.full_url
        self.headers = {
            "ETag": f'"{shard.etag}"',
            "Content-Range": f"bytes 70-77/{shard.length}",
            "Content-Length": "8",
            **overrides,
        }


def test_bounded_pinned_http(monkeypatch):
    shard = obtain.SHARDS[0]
    called = []

    def open_range(req, timeout):
        assert timeout == 45
        assert req.full_url == source.BASE + "data/" + shard.key
        assert req.get_header("Range") == "bytes=70-77"
        assert req.get_header("If-match") == f'"{shard.etag}"'
        called.append(req)
        if len(called) == 1:
            raise HTTPError(req.full_url, 503, "unavailable", {}, None)
        return Reply(req, shard)

    monkeypatch.setattr(
        obtain.urllib.request, "build_opener", lambda _: SimpleNamespace(open=open_range)
    )
    monkeypatch.setattr(obtain.time, "sleep", lambda _: None)
    assert obtain.fetch(shard, 70, 78) == b"abcdefgh"
    for obj, start, stop in [
        (source.ALL[0], 70, 78),
        (shard, -1, 5),
        (shard, 0, 5 * source.RECORD),
        (shard, 1, shard.length + 1),
    ]:
        with pytest.raises(ValueError):
            obtain.fetch(obj, start, stop)
    assert len(called) == 2


def test_rejects_transport_changes():
    req = SimpleNamespace(full_url="https://example.invalid")
    obj = obtain.SHARDS[0]

    def read(reply, deadline=float("inf")):
        return obtain.read_body(reply, req, obj, 70, 78, deadline)

    for fields in (
        {"Content-Range": "bytes 69-76/100"},
        {"Content-Length": "9"},
        {"ETag": "wrong"},
        {"Content-Encoding": "gzip"},
        {"raw": b"excessive"},
    ):
        with pytest.raises(ValueError):
            read(Reply(req, obj, **fields))
    with pytest.raises(OSError):
        read(Reply(req, obj, b"short"))
    with pytest.raises(TimeoutError):
        read(Reply(req, obj), 0)
    with pytest.raises(ValueError, match="redirect"):
        obtain.Direct().redirect_request(None, None, 302, None, None, None)


def test_round_trip_and_offline_resume(monkeypatch, tmp_path):
    shard = obtain.SHARDS[0]
    clips = [
        cohort.Clip("R12345678901234", 1, i, datetime(2018, 9, 1), 30000, "fit") for i in (2, 4)
    ]
    raw = np.zeros((384, 384, 49), np.uint8)
    raw[0, 0, 0] = 74
    seen = []

    def fetch(obj, a, b):
        assert obj == shard and b - a == source.RECORD
        seen.append((a - source.HEAD) // source.RECORD)
        return raw.tobytes()

    monkeypatch.setattr(obtain, "fetch", fetch)
    args = (tmp_path, tmp_path / "native", shard, clips)
    with pytest.raises(FileNotFoundError):
        obtain.restore(*args, False, 1, {})
    data = obtain.restore(*args, True, 2, {})
    checks = obtain.receipts(data, clips)
    assert checks[clips[0].tag][0] == cohort.digest(raw.tobytes())
    assert obtain.restore(*args, False, 1, checks) == data
    assert sorted(seen) == [2, 4]
    with pytest.raises(ValueError):
        obtain.receipts(data, clips[::-1])
    checks[clips[0].tag] = ("0" * 64, "1" * 64)
    with pytest.raises(ValueError, match="source digest"):
        obtain.restore(*args, False, 1, checks)


def test_failed_large_range_restarts_in_smaller_version_checked_pieces(monkeypatch):
    shard = obtain.SHARDS[1]
    called = []

    def get(req, timeout):
        assert req.get_header("If-match") == f'"{shard.etag}"'
        a, end = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        called.append((a, end + 1))
        body = bytes(range(a, end + 1)) if end + 1 - a <= 4 else b""
        return Reply(
            req,
            shard,
            body,
            **{
                "Content-Range": f"bytes {a}-{end}/{shard.length}",
                "Content-Length": str(end + 1 - a),
            },
        )

    monkeypatch.setattr(obtain, "RETRY_CHUNK", 4)
    monkeypatch.setattr(obtain.urllib.request, "build_opener", lambda _: SimpleNamespace(open=get))
    monkeypatch.setattr(obtain.time, "sleep", lambda _: None)
    assert obtain.fetch(shard, 10, 21) == bytes(range(10, 21))
    assert called == [(10, 21), (10, 21), (10, 14), (14, 18), (18, 21)]
