"""Adverse fixtures for the data-free replay."""

import csv
import hashlib
import json
from itertools import product

import numpy as np
import pytest

from study import compare, evidence, freeze

BASE = freeze.RECORDS
VALIDATION = BASE / "validation"


def change(path, destination, column, transform):
    with path.open(encoding="ascii", newline="") as src:
        reader = csv.DictReader(src)
        rows = list(reader)
        fields = reader.fieldnames
    rows[0][column] = transform(rows[0][column])
    with destination.open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_freeze_and_matched_training():
    assert freeze.check() == freeze.digest(freeze.LOCK)
    evidence.inventory(BASE)
    evidence.training(BASE)
    assert evidence.panel(BASE, "validation") == (635, 52, 2376)


@pytest.mark.parametrize("split", evidence.SPLITS)
def test_independent_cluster_construction(split):
    events = compare.entries(BASE, split)
    for gap in [4, 8, 12, 16, 24, 48]:
        np.testing.assert_array_equal(evidence.boundaries(events, gap), compare.blocks(events, gap))


def test_bin_envelope_includes_every_binary_assignment():
    # Includes empty bins, pure outcomes and probabilities right on a boundary.
    for n in range(5):
        for x in product([0.1, 0.14, 0.2], repeat=n):
            for y in product([0, 1], repeat=n):
                low, high = evidence.brier_bounds(n, sum(y), sum(x), 0.1, 0.2)
                brier = np.square(np.asarray(x) - np.asarray(y)).sum()
                assert low - 1e-12 <= brier <= high + 1e-12
    # With one hit and equal masses in total, perfectly sorted and reversed
    # assignments at the endpoints attain both bounds.
    assert evidence.brier_bounds(2, 1, 1, 0, 1) == pytest.approx((0, 2))


def test_shifted_issue_detected_even_with_fresh_checksum(tmp_path):
    target = tmp_path / "validation"
    target.mkdir()
    (tmp_path / "events.csv").write_bytes((BASE / "events.csv").read_bytes())
    cases = target / "cases.csv"
    change(VALIDATION / "cases.csv", cases, "origin", lambda _: "24")
    summary = json.loads((VALIDATION / "summary.json").read_bytes())
    summary["files"]["cases.csv"] = hashlib.sha256(cases.read_bytes()).hexdigest()
    (target / "summary.json").write_text(json.dumps(summary), encoding="ascii")
    with pytest.raises(ValueError, match="case order"):
        compare.load(tmp_path, "validation")


@pytest.mark.parametrize("field", ["skill_low", "low", "loss"])
def test_interval_mutation(tmp_path, field):
    events, keys, values = compare.load(BASE, "validation")
    dest = tmp_path / "comparison.csv"
    change(VALIDATION / dest.name, dest, field, lambda s: str(float(s) + 1e-6))
    with pytest.raises(AssertionError):
        evidence.intervals(dest, "validation", events, keys, values)


def test_wrong_count_and_brier_bounds(tmp_path):
    meta = evidence.read(VALIDATION / "summary.json")
    scores = evidence.surfaces(VALIDATION / "surfaces.csv", meta)
    bins = VALIDATION / "reliability.csv"
    change(bins, tmp_path / bins.name, "hits", lambda n: str(int(n) + 1))
    n = meta["events"] * 3 * 96**2
    with pytest.raises(ValueError, match="row totals"):
        evidence.reliability(tmp_path / bins.name, scores, n)
    key = "first", "calibrated", 5, 16
    h, b, new, _, below = scores[key]
    scores[key] = h, b, new, n, below
    with pytest.raises(ValueError, match="binned Brier"):
        evidence.reliability(bins, scores, n)


def test_inconsistent_time_error_and_mixture():
    _, keys, values = compare.load(BASE, "validation")
    modified = values[:1].copy()
    modified[0, 0, keys.index("time/direct-4357")] = 0
    with pytest.raises(ValueError, match="inconsistent time"):
        evidence.outcomes(keys, modified)
    modified = values[:1].copy()
    modified[0, 0, keys.index("first/mixture")] = 1
    with pytest.raises(ValueError, match="convexity"):
        evidence.outcomes(keys, modified)


def test_binary_history_tamper_detected(tmp_path):
    fit = evidence.read(BASE / "fit.json")
    for name in fit["weights"]:
        (tmp_path / f"{name}.safetensors").write_bytes(b"\0")
    with pytest.raises(ValueError, match="weights"):
        freeze.check(models=tmp_path)
