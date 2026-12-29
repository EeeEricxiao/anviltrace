"""Check that both report languages refer to the same ordered, validated scores."""

import json
from xml.etree import ElementTree

import numpy as np
import pytest

from study.peak import cohort, readout, tables


@pytest.fixture(scope="module")
def report():
    return json.loads(tables.payload())


def test_peaks_disclose_all_predeclared_comparisons(report):
    assert set(report["panels"]) == set(tables.PANELS)
    assert len(report["edges"]) == 28
    assert np.all(np.diff(report["edges"]) > 0)
    for name, p in report["panels"].items():
        base = cohort.RECORDS / name
        assert p["cases_sha256"] == cohort.digest((base / "cases.csv").read_bytes())
        for key in ("raw", "global", "context"):
            bins = np.array(p["bins"][key])
            assert bins.shape == (6, 27, 4)
            assert np.all(bins[:, :, 0].sum(1) == p["cells"])
            np.testing.assert_allclose(bins[:, :, 1].sum(1) / p["cells"], p["observed"], rtol=1e-12)
        d = readout.decomposition(p)
        assert d.shape == (6,)
        assert sum(d) == pytest.approx(p["gaps"]["8"]["context-vs-raw"]["peak"]["skill_pct"])
    assert sum(p["issues"] for p in report["panels"].values()) == 5502


def test_parallel_public_tables_and_svg(report):
    docs = cohort.HERE.parents[1] / "docs"
    for name, value in readout.artifacts(report):
        assert (docs / name).read_bytes() == value.encode()
        if name.endswith(".svg"):
            root = ElementTree.fromstring(value)
            assert root.get("aria-labelledby") == "heading desc"
            assert len(root.findall(".//{*}circle")) == 3
            assert len(root.findall(".//{*}text")) == 41
        for panel in report["panels"].values():
            assert readout.skill(panel["gaps"]["8"]["context-vs-raw"]["peak"]) in value
            if name.endswith(".md"):
                for k in ("cases.csv", "summary.json", "run.json", "reliability.csv"):
                    assert "records/" + panel["split"] + "/" + k in value


def test_coverage_uses_all_origins_and_counts_a_block_once(report):
    from study.peak import checks, scores

    selected = cohort.inventory()
    for name, p in report["panels"].items():
        clips = [c for c in selected if c.split == name]
        raw = (cohort.RECORDS / name / "cases.csv").read_bytes()
        data = scores.read_cases(clips, raw)
        coverage = p["coverage"]
        for j, k in enumerate(scores.CUTS):
            counts = data[:, :, scores.NAMES.index(f"observed-{k}")]
            assert coverage["hits"][j] == int(counts.sum()) == round(p["cells"] * p["observed"][j])
            assert coverage["clips"][j] == sum(bool(row.any()) for row in counts)
            for gap in (8, 16):
                groups = checks.groups(clips, gap)
                total = sum(bool(counts[group].any()) for group in groups)
                assert total == coverage["blocks"][str(gap)][j]
        assert all(
            np.all(np.diff(counts) <= 0)
            for counts in (coverage["hits"], coverage["clips"], *coverage["blocks"].values())
        )
