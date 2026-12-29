"""Test the public research fit through tensors, CLI and ordinary NumPy files."""

import importlib.util
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from anviltrace import adjust, cli, peak
from anviltrace.formats import CUTS
from anviltrace.predict import Predictor, asset, digest, example
from study.peak import cohort


@pytest.fixture(scope="module")
def issue():
    x = example()
    return x, Predictor()(x)


def test_packaged_parameters_exactly_match_locked_2018_fit():
    raw = (cohort.RECORDS / "fit.json").read_bytes()
    record = json.loads(raw)
    profile = asset("peak.json").read_bytes()
    expected = {
        "format": 1,
        "network_sha256": record["network_sha256"],
        "fit_sha256": digest(raw),
        "features": record["features"],
        "coefficients": {k: v["final"]["coefficients"] for k, v in record["adjustments"].items()},
    }
    assert profile == (
        json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("ascii")
    assert digest(profile) == adjust.PROFILE_SHA256


@pytest.mark.parametrize("method", ["global", "context"])
def test_adjusted_law_preserves_normalizer_and_uses_all_levels(issue, method):
    x, base = issue
    original = base.point.clone()
    post = adjust.apply(base, np.asfortranarray(x), method=method)
    assert post.base is base and post.weight.shape == (7, 96, 96)
    assert post.weight.dtype == torch.float64 and post.weight.min() > 0
    assert (post.weight.amax(0) == 1).all()
    assert (post.weight[:, 0, 0].equal(post.weight[:, 48, 48])) == (method == "global")
    for i, (col, row) in enumerate([(92, 73), (22, 38), (48, 48), (0, 0), (95, 95), (13, 88)]):
        q = post.cell(col, row, CUTS[i], length=i + 1)
        assert q["peak_fit"] == method and "retention" not in q
        pmf = peak.peak_pmf(base.point[None, :, :, row, col], base.keep[None, :, row, col])[0]
        weighted = pmf * post.weight[:, row, col]
        np.testing.assert_allclose(q["peak_pmf"], weighted / weighted.sum(), rtol=0, atol=2e-12)
        assert sum(q["peak_pmf"][i + 1 :]) == pytest.approx(q["by"][-1], abs=2e-12)
        assert np.arange(13) @ q["count"] == pytest.approx(q["expected_hits"], abs=2e-12)
        np.testing.assert_allclose(np.cumsum(q["first"]), q["by"], rtol=0, atol=2e-12)
        assert abs(q["none"] - q["count"][0]) < 2e-12
        assert q["run_by"][-1] <= q["by"][-1] + 2e-12
    assert torch.equal(base.point, original)
    paths = post.sample_cell(48, 48, 128, generator=torch.Generator().manual_seed(7))
    assert paths.shape == (128, 12) and paths.min() >= 0 and paths.max() <= 6
    assert paths.equal(post.sample_cell(48, 48, 128, generator=torch.Generator().manual_seed(7)))
    if method == "context":
        q = post.cell(48, 48)
        assert q["by"][-1] == pytest.approx(0.45007, abs=3e-5)
        assert q["run_by"][-1] == pytest.approx(0.16698, abs=3e-5)


def test_adjusted_input_guards(issue, monkeypatch, tmp_path):
    x, base = issue
    with pytest.raises(ValueError, match="input"):
        adjust.apply(base, np.zeros_like(x), method="context")
    with pytest.raises(ValueError, match="main-4357"):
        adjust.apply(replace(base, model_sha256="0" * 64), x, method="global")
    with pytest.raises(ValueError, match="single"):
        adjust.apply(None, x, method="context")
    with pytest.raises(ValueError, match="select"):
        adjust.apply(base, x, method="other")
    post = adjust.apply(base, x, method="global")
    for args in ((-1, 0), (0, True), (0, 96), (0, 0, 999)):
        with pytest.raises(ValueError):
            post.cell(*args)
    with pytest.raises(ValueError):
        post.cell(0, 0, length=0)
    with pytest.raises(ValueError):
        post.arrays(backend="cuda")
    broken = tmp_path / "peak.json"
    broken.write_bytes(asset("peak.json").read_bytes() + b" ")
    monkeypatch.setattr(adjust, "asset", lambda name: broken)
    with pytest.raises(ValueError, match="checksum"):
        adjust.apply(base, x, method="context")


def test_adjusted_cli_and_replay_from_public_npz(tmp_path, capsys):
    out = tmp_path / "field.npz"
    args = [
        "--peak-fit",
        "context",
        "--json",
        "--output",
        str(out),
        "--cell",
        "55",
        "30",
        "--length",
        "2",
        "--level",
        "181",
    ]
    cli.main(args)
    q = json.loads(capsys.readouterr().out)
    assert q["peak_fit"] == "context" and q["cell"] == [55, 30] and q["model"] == "main-4357"
    with np.load(out, allow_pickle=False) as data:
        assert "keep" not in data and "retention" not in q
        for key in ("model_sha256", "input_sha256", "fit_sha256", "peak_fit"):
            assert data[key].item() == q[key]
        np.testing.assert_allclose(data["point"][:, 4, 30, 55], q["point"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(data["cdf"][:, 4, 30, 55], q["by"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(data["peak_pmf"][:, 30, 55], q["peak_pmf"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(data["peak_pmf"].sum(axis=0), 1, rtol=0, atol=2e-12)
        np.testing.assert_allclose(
            np.flip(np.cumsum(data["peak_pmf"][:0:-1], axis=0), axis=0),
            data["cdf"][-1],
            rtol=0,
            atol=2e-12,
        )
        inputs = [
            torch.from_numpy(data[key][None, ..., 30, 55])
            for key in ("base_point", "base_keep", "path_weight")
        ]
        run = peak.streak_cdf(*inputs, 2)
        np.testing.assert_allclose(run[0, :, 4], q["run_by"], rtol=0, atol=2e-12)
    before = digest(out.read_bytes())
    for cmd in (
        args,
        ["--peak-fit", "context", "--model", "mixture"],
        ["--peak-fit", "global", "--export-example", str(tmp_path / "x.avh")],
    ):
        with pytest.raises(SystemExit, match="2"):
            cli.main(cmd)
    assert digest(out.read_bytes()) == before and not (tmp_path / "x.avh").exists()


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("cuda") is None,
    reason="CUDA required",
)
def test_accelerated_maps_round_trip_to_the_same_cell(issue):
    x, base = issue
    post = adjust.apply(base, x, method="context")
    maps = post.arrays(device="cuda", backend="cuda")
    for x, y in ((4, 8), (46, 82), (48, 48)):
        cell = post.cell(x, y)
        np.testing.assert_allclose(maps["peak_pmf"][:, y, x], cell["peak_pmf"], atol=5e-12, rtol=0)
        np.testing.assert_allclose(maps["point"][:, 2, y, x], cell["point"], atol=5e-12, rtol=0)
        np.testing.assert_allclose(maps["cdf"][:, 2, y, x], cell["by"], atol=5e-12, rtol=0)


def test_probability_export_only_repairs_roundoff():
    dtype = torch.float64
    p = torch.tensor([[[1.0 + 2e-15, 0.4], [0.1, 0.1 + 2e-15]]], dtype=dtype)
    cdf = torch.tensor([[[1.0, 0.4], [1.0 - 1e-15, 0.4 - 1e-15]]], dtype=dtype)
    mass = torch.tensor([[-1e-15, 0.6, 0.4]], dtype=dtype)
    raw = peak.Reweighted(p, cdf, mass)
    law = adjust._export(raw)
    assert (law.cdf >= law.point).all() and law.cdf.max() == 1
    assert (law.cdf.diff(dim=1) >= 0).all() and (law.point.diff(dim=2) <= 0).all()
    assert law.peak.sum() == 1 and law.peak.min() == 0
    assert p.max() > 1 and mass.min() < 0
    for broken in (
        raw._replace(cdf=cdf - 1e-8),
        raw._replace(point=p * float("nan")),
        raw._replace(peak=mass * 1.001),
        raw._replace(peak=mass * 0),
    ):
        with pytest.raises(ValueError, match="incoherent"):
            adjust._export(broken)
