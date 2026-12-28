import csv
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zstandard as zstd

from anviltrace import panel, source
from anviltrace.formats import check_input, pool, split_case


def test_manifest_contains_every_event_and_no_shared_episodes():
    path = Path(__file__).resolve().parents[1] / "study" / "records" / "events.csv"
    raw = path.read_bytes()
    assert source.digest(raw) == "f3b7c016defb8e5ed099517c68f40fc8e8448d251e41a97648dd4cda8878bded"
    rows = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    assert len(rows) == 3910 == len({r["id"] for r in rows})
    assert len({(r["shard"], r["index"]) for r in rows}) == len(rows)
    seen = set()
    last = ""
    for label, n in panel.EVENTS.items():
        cases = [r for r in rows if r["split"] == label]
        assert len(cases) == n
        if label in panel.SPLITS:
            assert min(r["first_utc"] for r in cases) > last
            last = max(r["last_utc"] for r in cases)
            ids = {r["episode"] for r in cases}
            assert not seen & ids
            seen.update(ids)


def metadata(offsets=range(-120, 121, 5)):
    return dict(
        minute_offsets=":".join(map(str, offsets)),
        time_utc="2018-07-23 18:00:00",
        pct_missing="0.0",
        file_name=source.SHARDS[3].key,
        file_index="13",
        id="S000001",
        episode_id="112.0",
        event_type="Hail",
    )


def test_cadence_and_missing():
    row = metadata()
    e = panel.classify(row)
    assert e.split == "validation" and e.clock(24).isoformat() == "2018-07-23T18:00:00"
    assert e.key() == (4, 13)
    with pytest.raises(ValueError):
        e.clock(49)
    offsets = list(range(-120, 121, 5))
    offsets[17] = offsets[16]
    row = metadata(offsets)
    assert panel.classify(row).split == "cadence"
    with pytest.raises(ValueError):
        panel.classify(row).clock(0)
    row["pct_missing"] = "0.001"
    assert panel.classify(row).split == "missing"
    with pytest.raises(ValueError):
        panel.classify(metadata(offsets[:-1]))


def test_pool_rounding_order_and_no_future_information():
    a = np.zeros((49, 384, 384), np.uint8)
    a[0, 0, 4:6] = [21, 3]
    a[0, 7, 0] = 7
    a[48, -1, -1] = 254
    b = pool(a)
    assert b.dtype == np.uint8
    assert b[0, :, 0, 1].tolist() == [21, 2]
    assert b[0, :, 1, 0].tolist() == [7, 0]
    assert b[-1, :, -1, -1].tolist() == [254, 16]
    x, y = split_case(b, 12)
    assert np.array_equal(check_input(x), pool(a[:13]))
    assert not y.any()
    assert split_case(b, 36)[1][-1, -1, -1] == 254
    for i in [11, 37, True, 15.0]:
        with pytest.raises(ValueError):
            split_case(b, i)
    a[13:25] = 42
    new_x, new_y = split_case(pool(a), 12)
    assert np.array_equal(x, new_x) and np.all(new_y == 42)
    b[0, 0, 0, 1] = 0
    with pytest.raises(ValueError):
        check_input(x)
    a[-1, -1, -1] = 255
    for v in (a, a.astype(float), a[:0], a[0], a[:, :, :-1]):
        with pytest.raises(ValueError):
            pool(v)


def test_one_record_roundtrip_and_corruption_rejection(tmp_path):
    raw = np.random.default_rng(7).integers(0, 256, source.RECORD, dtype=np.uint8).tobytes()
    name = source.record(tmp_path, source.SHARDS[0], 0)
    source.encode(name, raw)
    payload = name.read_bytes()
    assert source.hwc(source.decode(name)) == raw
    assert source.decode(name)[48, 1, 5] == raw[(384 + 5) * 49 + 48]
    assert source.chw(raw).flags.c_contiguous
    source.write(name, payload)
    with pytest.raises(ValueError):
        source.write(name, b"different")
    assert name.read_bytes() == payload
    for msg in [
        b"bad",
        payload[:-1],
        payload + b"\0",
        payload[:-1] + bytes([payload[-1] ^ 1]),
        zstd.compress(b"tiny"),
    ]:
        name.write_bytes(msg)
        with pytest.raises((ValueError, zstd.ZstdError)):
            source.decode(name)
    with pytest.raises(ValueError):
        source.chw(raw[1:])
    with pytest.raises(ValueError):
        source.hwc(np.zeros(10))
    with pytest.raises(ValueError):
        source.record(tmp_path, source.SHARDS[0], -1)


def test_multipart_independent_of_read_sizes(monkeypatch):
    monkeypatch.setattr(source, "PART", 7)

    def md(data):
        return hashlib.md5(data, usedforsecurity=False).digest()

    for n in range(1, 40):
        h = source.Multipart()
        raw = bytes(range(n))
        parts = [md(raw[i : i + 7]) for i in range(0, n, 7)]
        for j in range(0, n, 11):
            h.feed(raw[j : j + 11])
            h.etag()
        assert h.count == n
        assert h.sha.hexdigest() == source.digest(raw)
        assert h.etag() == md(b"".join(parts)).hex() + "-" + str(len(parts))


def test_range_and_conditional_get(monkeypatch):
    shard = source.SHARDS[0]
    payload = b"abc"
    response = SimpleNamespace(
        url=source.BASE + "data/" + shard.key,
        status=206,
        headers={"ETag": '"test"', "Content-Range": "bytes 2-4/10"},
    )

    class Reply:
        def __enter__(self):
            return response

        def __exit__(self, *args):
            return False

    def serve(req, timeout):
        assert req.get_header("Range") == "bytes=2-4"
        assert req.get_header("If-match") == '"test"'
        response.read1 = io.BytesIO(payload).read1
        return Reply()

    monkeypatch.setattr(source.urllib.request, "urlopen", serve)

    def read():
        return source.fetch("data/" + shard.key, "test", 10, 2, 5, attempts=1)

    assert read() == payload
    payload = b"ab"
    with pytest.raises(OSError):
        read()
    response.headers["ETag"] = '"wrong"'
    with pytest.raises(ValueError):
        read()
    response.headers["ETag"] = '"test"'
    response.headers["Content-Range"] = "bytes 1-3/10"
    with pytest.raises(ValueError):
        read()
    with pytest.raises(ValueError):
        source.fetch("unknown", "test", 10, 1, 2)
    with pytest.raises(ValueError):
        source.fetch("CATALOG.csv", "test", 10, -1, 2)


def test_transfer_preserves_different_records_with_the_same_label():
    f = Path(__file__).resolve().parents[1] / "study" / "records" / "transfer.csv"
    assert (
        source.digest(f.read_bytes())
        == "768e37ec57f3852aafa9597b77bc6abe8a0aef8d6ea3fabcc1aff370252626b7"
    )
    with f.open("r", encoding="ascii", newline="") as stream:
        cases = [r for r in csv.DictReader(stream) if r["split"] == "transfer"]
    assert len({r["id"] for r in cases}) == 1455
    assert len(cases) == len({r["index"] for r in cases}) == 1466
    assert len({r["first_utc"] for r in cases}) == 184
    row = metadata()
    row.update(
        file_name=source.TRANSFER.key,
        id="R19101910027435",
        episode_id="",
        time_utc="2019-10-19 10:02:05",
    )
    first = panel.classify(row)
    assert first.split == "transfer" and first.shard == 7
    assert first.tag == "R19101910027435-0013"
    row["file_index"] = "29"
    assert panel.classify(row).tag != first.tag
    row["time_utc"] = "2019-09-01 01:30:00"
    assert panel.classify(row).split == "outside"


def test_slow_body_budget(monkeypatch):
    fake = io.BytesIO(b"abc")
    fake.headers = {"ETag": '"test"'}
    fake.url = source.BASE + "CATALOG.csv"
    fake.status = 200
    ts = iter([0.0, 151.0])
    monkeypatch.setattr(source.time, "monotonic", lambda: next(ts))
    monkeypatch.setattr(source.urllib.request, "urlopen", lambda *a, **k: fake)
    with pytest.raises(TimeoutError):
        source.fetch("CATALOG.csv", "test", 3, attempts=1)
