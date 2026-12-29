import json

import numpy as np
import pytest

from anviltrace.formats import FEATURES, FRAMES, SIDE, split_case
from lab import fetch


@pytest.fixture
def catalog(monkeypatch):
    clips = {}
    specs = []
    for i, origin in enumerate((12, 24, 36)):
        name = "S" + str(400000 + i)
        clip = np.broadcast_to(
            (np.arange(FRAMES, dtype=np.uint8) + i)[:, None, None, None],
            (FRAMES, FEATURES, SIDE, SIDE),
        ).copy()
        x, y = split_case(clip, origin)
        clips[name] = clip
        specs.append(
            {
                "id": name,
                "origin": origin,
                "history": fetch.source.digest(x.tobytes()),
                "future": fetch.source.digest(y.tobytes()),
                "clip": fetch.source.digest(clip.tobytes()),
            }
        )
    monkeypatch.setattr(fetch, "records", lambda **kw: specs)
    return specs, clips


def test_retry_preserves_complete_clips_and_recovers_history(tmp_path, catalog, monkeypatch):
    specs, clips = catalog
    blocked = specs[1]["id"]
    calls = []

    def partial(s, root):
        calls.append(s["id"])
        if s["id"] == blocked:
            raise OSError("interrupted")
        return clips[s["id"]]

    monkeypatch.setattr(fetch, "get_clip", partial)
    with pytest.raises(OSError, match="interrupted"):
        fetch.restore(tmp_path)
    assert not (tmp_path / "examples.json").exists()
    assert len(list(tmp_path.glob("*.avc"))) == 2
    calls.clear()
    # Simulate interruption between the two atomic writes.
    (tmp_path / (specs[0]["id"] + ".avh")).unlink()

    def complete(s, root):
        calls.append(s["id"])
        return clips[s["id"]]

    monkeypatch.setattr(fetch, "get_clip", complete)
    fetch.restore(tmp_path, workers=2)
    assert calls == [blocked]
    assert json.loads((tmp_path / "examples.json").read_bytes()) == specs
    for s in specs:
        path = tmp_path / (s["id"] + ".avh")
        assert fetch.source.digest(path.read_bytes()) == s["history"]
    calls.clear()
    fetch.restore(tmp_path, workers=1)
    assert not calls
    fetch.restore(tmp_path, refresh=True)
    assert sorted(calls) == sorted(clips)


@pytest.mark.parametrize(
    ("suffix", "data", "message"),
    [
        ("avc", b"truncated", "cached size"),
        ("avc", bytes(FRAMES * FEATURES * SIDE * SIDE), "unexpected clip"),
        ("avh", b"unrelated", "different existing file"),
    ],
)
def test_resume_never_overwrites_damaged_data(
    tmp_path, catalog, monkeypatch, suffix, data, message
):
    specs, clips = catalog
    monkeypatch.setattr(fetch, "get_clip", lambda s, root: clips[s["id"]])
    path = tmp_path / (specs[0]["id"] + "." + suffix)
    path.write_bytes(data)
    with pytest.raises(ValueError, match=message):
        fetch.restore(tmp_path)
    assert path.read_bytes() == data
    assert not (tmp_path / "examples.json").exists()


def test_invalid_inventory_and_worker_count_fail_before_download(tmp_path, catalog, monkeypatch):
    monkeypatch.setattr(fetch, "get_clip", lambda s, root: pytest.fail("unexpected request"))
    for workers in (0, 5):
        with pytest.raises(ValueError, match="workers"):
            fetch.restore(tmp_path, workers=workers)
    (tmp_path / "examples.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="inventory"):
        fetch.restore(tmp_path)
