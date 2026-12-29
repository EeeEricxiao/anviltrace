import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from anviltrace import cli, predict
from anviltrace.arrival import arrival
from anviltrace.catalog import MEMBERS, PRIMARY, PROFILES
from anviltrace.ensemble import MixturePrediction, load_study, weight_path
from anviltrace.predict import Prediction, Predictor, example
from study.freeze import RECORDS


def test_catalog_matches_all_study_fits():
    meta = json.loads((RECORDS / "fit.json").read_bytes())
    assert {k: v.sha256 for k, v in PROFILES.items()} == meta["weights"]
    for name, profile in PROFILES.items():
        cfg = meta["trace"][name]["config"]
        assert profile.transport is cfg["transport"]
        assert profile.retention == (None if cfg["joint"] else meta["retention"][name])


def test_local_identity_and_ambiguous_weights(tmp_path):
    path = tmp_path / (PRIMARY + ".safetensors")
    raw = predict.asset(path.name).read_bytes()
    path.write_bytes(raw)
    assert load_study(tmp_path, PRIMARY).name == PRIMARY
    path.rename(tmp_path / "direct-4357.safetensors")
    with pytest.raises(ValueError, match="checksum"):
        load_study(tmp_path, "direct-4357")
    with pytest.raises(ValueError, match="exactly one"):
        load_study(tmp_path, "mixture")
    path.write_bytes(raw)
    nested = tmp_path / PRIMARY / "model.safetensors"
    nested.parent.mkdir()
    nested.write_bytes(raw)
    with pytest.raises(ValueError, match="exactly one"):
        weight_path(tmp_path, PRIMARY)
    with pytest.raises(ValueError, match="unknown study"):
        weight_path(tmp_path, "unknown")
    with pytest.raises(SystemExit):
        cli.main(["--model", "mixture"])


@pytest.mark.parametrize("name", ["instant-4357", "direct-4357"])
def test_inference_rules_follow_digest_even_after_renaming(name, tmp_path, monkeypatch):
    # Substitute a known identity to test the dispatch without the release ZIP.
    raw = predict.asset(PRIMARY + ".safetensors").read_bytes()
    path = tmp_path / "renamed.dat"
    path.write_bytes(raw)
    monkeypatch.setattr(predict, "BY_DIGEST", {predict.digest(raw): PROFILES[name]})
    pred = Predictor(weights=path)(example())
    assert pred.name == name
    if name.startswith("instant"):
        torch.testing.assert_close(pred.keep, torch.full_like(pred.keep, 0.68))
        torch.testing.assert_close(pred.cdf, arrival(pred.point[None], pred.keep[None])[0])
        np.testing.assert_allclose(pred.cell(48, 48)["retention"], 0.68)
    else:
        assert not torch.count_nonzero(pred.offset)
        assert torch.all(pred.weights[:, 0] == 1)
        assert not torch.count_nonzero(pred.weights[:, 1:])


def make_member(name, p, r):
    point = torch.full((12, 6, 1, 1), p, dtype=torch.float32)
    keep = torch.full((11, 1, 1), r, dtype=torch.float32)
    cdf = arrival(point[None], keep[None])[0]
    return Prediction(
        point,
        cdf,
        keep,
        torch.zeros((12, 2, 1, 1)),
        torch.zeros((12, 4, 1, 1)),
        PROFILES[name].sha256,
        "history",
    )


def test_mix_laws_after_member_inference_instead_of_averaging_the_parameters():
    members = tuple(
        make_member(m, p, r) for m, p, r in zip(MEMBERS, [0.2, 0.5, 0.8], [1, 0, 1], strict=True)
    )
    mix = MixturePrediction(members)
    row = mix.cell(0, 0, length=3)
    assert row["none"] == pytest.approx((0.8 + 0.5**12 + 0.2) / 3)
    assert row["count"][0] == pytest.approx(row["none"])
    assert sum(row["first"]) + row["none"] == pytest.approx(1.0)
    assert sum(row["count"]) == pytest.approx(1.0)
    assert row["expected_hits"] == pytest.approx(6.0)
    assert row["run_by"][2] == pytest.approx((0.2 + 0.5**3 + 0.8) / 3)
    assert row["member_retention"] == [[1.0] * 11, [0.0] * 11, [1.0] * 11]
    np.testing.assert_allclose(row["by"], mix.cdf[:, 2, 0, 0], atol=1e-6)
    maps = mix.arrays()
    np.testing.assert_allclose(maps["member_point"].mean(0), maps["point"], atol=1e-6)
    assert not any(v.dtype.hasobject for v in maps.values())
    assert "keep" not in maps and "retention" not in row
    assert maps["members"].tolist() == list(MEMBERS)
    for invalid in (
        members[:2],
        members[::-1],
        (*members[:2], replace(members[2], input_sha256="other")),
    ):
        with pytest.raises(ValueError, match="ordered main"):
            MixturePrediction(invalid)
