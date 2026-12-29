"""Offline cross-device checks distinguish grid averages, integer labels and bin changes."""

import json
from datetime import datetime

import numpy as np
import pytest

from study.peak import cohort, crosscheck, reliability, scores

CLIPS = [
    cohort.Clip(f"test{i}", 2, i, datetime(2019, 1, i + 1), 36000, "jan-apr") for i in range(2)
]


def test_issue_errors_locate_a_single_entry_and_separate_support():
    gpu = np.zeros((len(CLIPS), len(scores.ORIGINS), len(scores.NAMES)))
    cpu = gpu.copy()
    col = scores.NAMES.index("global/first")
    cpu[1, 2, col] = 1e-7
    cpu[0, 0, 0] = 1
    gpu[1, 0, 0] = 1
    paired = crosscheck.issue_errors(CLIPS, gpu, cpu)
    assert paired["max_by_method"] == {"raw": 0, "context": 0, "global": 1e-7}
    assert paired["max_abs"] == 1e-7
    assert paired["values"] == 270 and paired["counts_matched"] == 54
    assert paired["unsupported"] == {"cpu": 1, "cuda": 1, "issues_with_different_counts": 2}
    assert paired["worst"] == {
        "tag": CLIPS[1].tag,
        "origin": 36,
        "field": "global/first",
        "cpu": 1e-7,
        "cuda": 0,
    }
    with pytest.raises(ValueError, match="number of clips"):
        crosscheck.issue_errors(CLIPS, gpu, cpu[:1])
    cpu[1, 2, col] = 1e-2
    with pytest.raises(ValueError, match="large discrepancy"):
        crosscheck.issue_errors(CLIPS, gpu, cpu)


@pytest.mark.parametrize("field", ["observed-16", "context/limited"])
def test_integer_disagreement_never_averages_away(field):
    a = np.zeros((2, 3, len(scores.NAMES)))
    b = a.copy()
    if field.startswith("observed"):
        for method in scores.METHODS:
            k = scores.NAMES.index(method + "/brier-16")
            a[0, 0, k] = b[1, 0, k] = 1 / scores.CELLS
    a[0, 0, scores.NAMES.index(field)] = b[1, 0, scores.NAMES.index(field)] = 1
    with pytest.raises(ValueError, match="observations or different"):
        crosscheck.issue_errors(CLIPS, a, b)


def test_bin_reassignments_are_a_lower_bound_with_preserved_truth():
    a = np.zeros(reliability.SHAPE)
    b = a.copy()
    # Two cells trade adjacent bins. Equal occupancies can hide a hit/miss swap.
    a[0, 0, :2, 0] = b[0, 0, :2, 0] = 1
    a[0, 0, 0, 1] = b[0, 0, 1, 1] = 1
    # One more hit moves to a different bin in the other method.
    a[2, 3, 2, :2] = b[2, 3, 5, :2] = 1
    diff = crosscheck.bin_changes(a, b)
    assert diff == crosscheck.bin_changes(b, a)
    assert diff["minimum_reassignments"] == 3 and diff["different_count_or_hit_bins"] == 4
    assert diff["minimum_by_method"] == {"raw": 2, "context": 1, "global": 0}
    assert crosscheck.bin_changes(a, a)["minimum_reassignments"] == 0
    with pytest.raises(ValueError, match="axes"):
        crosscheck.bin_changes(a, b[:1])
    b[2, 3, 5, 1] = 0
    with pytest.raises(ValueError, match="observations"):
        crosscheck.bin_changes(a, b)


def test_interval_comparison_detects_a_sign_change_at_one_endpoint():
    path = cohort.RECORDS / "may-aug" / "summary.json"
    gpu, cpu = (json.loads(path.read_bytes()) for _ in range(2))
    ci = cpu["gaps"]["8"]["context-vs-raw"]["peak"]["skill_ci_pct"]
    assert ci[-1] < 0
    ci[-1] += 0.05
    change = crosscheck.peak_intervals(gpu, cpu)
    assert not change["8"]["same_signs"]
    assert change["8"]["max_abs_percentage_points"] == pytest.approx(0.05)
    assert change["16"]["same_signs"] and not change["16"]["max_abs_percentage_points"]


@pytest.mark.parametrize("splits", [(), ("fit",), ("sep", "sep")])
def test_runtime_rejects_duplicate_or_non_evaluation_panels(splits):
    with pytest.raises(ValueError, match="evaluation panels"):
        crosscheck.compare(cohort.RECORDS, splits)


def test_cuda_copy_cannot_serve_as_cpu_evidence():
    with pytest.raises(ValueError, match="wrong runtime"):
        crosscheck.compare(cohort.RECORDS, ("sep",))
