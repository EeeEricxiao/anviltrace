import io
import json

import numpy as np
import pytest
import torch

from anviltrace import cli
from anviltrace.formats import CUTS, pool
from anviltrace.predict import (
    MAX_FILE,
    NATIVE,
    POOLED,
    Predictor,
    decode,
    digest,
    example,
    manifest,
    read_history,
)


def test_native_fortran_and_pooled_formats_are_equivalent(tmp_path):
    rng = np.random.default_rng(915)
    x = rng.integers(0, 255, NATIVE, dtype=np.uint8)
    reference = pool(x)
    for i, inp in enumerate([x, np.asfortranarray(x), reference, np.asfortranarray(reference)]):
        path = tmp_path / f"case-{i}.npy"
        np.save(path, inp, allow_pickle=False)
        np.testing.assert_array_equal(read_history(path), reference)
    path = tmp_path / "history.avh"
    path.write_bytes(reference.tobytes())
    np.testing.assert_array_equal(read_history(path), reference)


def test_reject_malformed_history_files(tmp_path):
    path = tmp_path / "bad.npy"
    for val in [
        np.zeros((14, 2, 96, 96), np.uint8),
        np.zeros(POOLED, np.float32),
        np.full(POOLED, 255, np.uint8),
    ]:
        np.save(path, val)
        with pytest.raises(ValueError):
            read_history(path)
    buf = io.BytesIO()
    np.save(buf, np.zeros(POOLED, dtype=np.uint8), allow_pickle=False)
    data = buf.getvalue()
    for raw in [data[:-1], data + b"!", b"\x93NUMPY", b"bad", b"0" * (MAX_FILE + 1)]:
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            read_history(path)
    x = np.zeros(POOLED, dtype=np.uint8)
    x[2, 1, 0, 0] = 1
    with pytest.raises(ValueError):
        decode(x.tobytes())
    with pytest.raises(ValueError):
        decode(x.tobytes()[:-1])


def test_packaged_forecast_is_checked_and_cell_view_matches_maps():
    x = example()
    model = Predictor()
    y = model(x)
    assert y.input_sha256 == manifest()["history_sha256"] == digest(x)
    assert y.model_sha256 == manifest()["sha256"]
    assert y.point.shape == y.cdf.shape == (12, 6, 96, 96)
    assert y.keep.shape == (11, 96, 96)
    assert y.offset.shape == (12, 2, 96, 96)
    assert y.weights.shape == (12, 4, 96, 96)
    assert (y.cdf >= y.point - 1e-6).all()
    for col, row, k in [(0, 0, 0), (27, 59, 2), (50, 17, 3), (95, 95, 5)]:
        cell = y.cell(col, row, CUTS[k], length=2)
        np.testing.assert_allclose(cell["by"], y.cdf[:, k, row, col], rtol=1e-5, atol=5e-7)
        np.testing.assert_array_equal(cell["point"], y.point[:, k, row, col])
        assert sum(cell["first"]) + cell["none"] == pytest.approx(1)
        assert cell["none"] == pytest.approx(cell["count"][0])
        assert cell["run_by"][0] == 0
        assert cell["run_by"][-1] <= 1 - cell["none"] + 1e-10
    for args in [(-1, 0), (1, 96), (False, 10), (3, 5, 132)]:
        with pytest.raises(ValueError):
            y.cell(*args)
    with pytest.raises(ValueError):
        Predictor(sha256="0" * 64)
    with pytest.raises(ValueError):
        Predictor(kernel="cuda")
    assert not y.cdf.requires_grad
    with torch.no_grad():
        again = model(np.asarray(x, order="F"))
    torch.testing.assert_close(again.cdf, y.cdf)


def test_cli_json_and_no_clobber(tmp_path, capsys):
    inp = tmp_path / "radar.avh"
    out = tmp_path / "maps.npz"
    cli.main(["--export-example", str(inp)])
    raw = inp.read_bytes()
    assert raw == example().tobytes()
    cli.main([str(inp), "--json", "--output", str(out), "--cell", "34", "47", "--level", "160"])
    report = json.loads(capsys.readouterr().out)
    assert report["cell"] == [34, 47] and report["level"] == 160
    assert "event" not in report
    with np.load(out, allow_pickle=False) as z:
        assert z["level"].tolist() == list(CUTS)
        np.testing.assert_allclose(report["by"], z["cdf"][:, 3, 47, 34], atol=5e-7)
    for cmd in (["--export-example", str(inp)], ["--output", str(out)]):
        with pytest.raises(SystemExit) as err:
            cli.main(cmd)
        assert err.value.code == 2
    assert inp.read_bytes() == raw
