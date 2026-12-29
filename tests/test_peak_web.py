"""Offline checks of the historical browser replay and uncertainty estimates."""

import json

import numpy as np
import pytest

from study.peak import cohort, lock, scores, web


@pytest.fixture(scope="module")
def clips():
    return [c for c in cohort.inventory() if c.split == "sep"]


def test_loss_bounds_apply_to_all_three_methods(clips):
    rows = (cohort.RECORDS / "sep" / "cases.csv").read_bytes()
    vals = scores.read_cases(clips, rows)
    losses = scores.loss_cube(vals.mean(1))[:, :, 0]
    records = [[c.tag, *v] for c, v in zip(clips, losses, strict=True)]
    fields = {f"{m}/{q}": 0 for m in scores.METHODS for q in (*scores.BRIER, *scores.FORECAST)}
    out, maximum = web.differences(records, clips, fields, vals)
    assert maximum == 0
    report = json.loads((cohort.RECORDS / "sep" / "summary.json").read_bytes())
    for gap in (8, 16):
        check = web.contrast(out, clips, gap, report)
        assert check["max_abs_percentage_points"] < 1e-10
    with pytest.raises(ValueError, match="reordered"):
        web.differences(records[::-1], clips, fields, vals)
    records[0][2] += 1e-7
    with pytest.raises(ValueError, match="bounds"):
        web.differences(records, clips, fields, vals)
    for k in scores.BRIER:
        fields["global/" + k] = 1.1e-7
    assert web.differences(records, clips, fields, vals)[1] == pytest.approx(1e-7)
    fields["context/forecast-219"] = float("nan")
    with pytest.raises(ValueError, match="bounds"):
        web.differences(records, clips, fields, vals)


def test_support_is_per_issue_with_valid_cell_count(clips):
    row = [clips[0].tag, 12, 1]
    assert web.support([], clips) == 0
    assert web.support([row, [clips[0].tag, 24, 2]], clips) == 3
    for bad in (
        [row, row],
        [[row[0], 0, 1]],
        [[row[0], 12, 9217]],
        [["unknown", 24, 1]],
        [[row[0], 12, True]],
    ):
        with pytest.raises(ValueError, match="support"):
            web.support(bad, clips)


def test_actual_browser_provenance_and_alignment(clips):
    record = json.loads((cohort.RECORDS / "sep" / "web.json").read_bytes())
    frozen = lock.check()
    check = web.verify("sep", record, clips, frozen)
    assert check["max_abs_issue_field"] < 1e-5
    assert check["max_abs_peak_per_clip"] < 1e-5
    assert check["gaps"]["8"]["max_abs_percentage_points"] < 0.001
    for key in ["law", "runtime", "fit", "wasm", "inputs", "scorer"]:
        modified = {**record, "sha256": {**record["sha256"], key: "0" * 64}}
        with pytest.raises(ValueError, match="runtime"):
            web.verify("sep", modified, clips, frozen)
    with pytest.raises(ValueError, match="population"):
        web.verify("sep", {**record, "methods": list(reversed(record["methods"]))}, clips, frozen)
    with pytest.raises(ValueError, match="undefined"):
        web.contrast(np.zeros((len(clips), 3)), clips, 8, {})
