"""Recover every outcome from controlled issues and perturb the audit inputs."""

from datetime import datetime, timedelta

import numpy as np
import pytest
import torch

from anviltrace import peak
from study.peak import evaluate, reliability, scores
from study.peak.cohort import Clip


def fabricated():
    # The first two and the last three clips share centers. Block sizes differ.
    clips = [
        Clip(f"R{i:014d}", 2, i, datetime(2019, 1, 5) + timedelta(hours=t), 50000, "jan-apr")
        for i, t in enumerate((0, 0, 36, 108, 108, 108))
    ]
    matrix = np.zeros((len(clips), 3, len(scores.NAMES)))
    hist = np.zeros(reliability.SHAPE)
    fields = {k: i for i, k in enumerate(scores.NAMES)}
    n = scores.CELLS
    for i in range(len(clips)):
        obs = np.array([200 + i * 1200, 150 + i * 800, 100 + i * 400, 60 + i * 100, 20 + i * 60, 0])
        truth = (np.arange(n) < obs[:, None]).reshape(1, 6, 96, 96)
        matrix[i, :, 1:7] = obs
        for j, method in enumerate(scores.METHODS):
            for t in range(3):
                prob = np.array([0.9, 0.5, 0.2, 0.1, 0.05, 0.001]) * (
                    1 + (t - 1) * 0.05 - j * (i + 1) * 0.02
                )
                pred = np.broadcast_to(prob[None, :, None, None], truth.shape)
                hist[j] += reliability.histogram(pred, truth)
                y = obs / n
                brier = y * (1 - prob) ** 2 + (1 - y) * prob**2
                for columns, values in ((scores.BRIER, brier), (scores.FORECAST, prob)):
                    for key, value in zip(columns, values, strict=True):
                        matrix[i, t, fields[f"{method}/{key}"]] = value
                for k in scores.TOTALS:
                    matrix[i, t, fields[f"{method}/{k}"]] = brier.mean()
    return clips, matrix, hist


def test_paired_resampling_uses_clips_and_whole_time_blocks():
    clips, values, h = fabricated()
    raw = scores.cases(clips, values)
    result = scores.summarize(clips, raw)
    np.testing.assert_array_equal(values, scores.read_cases(clips, raw))
    reliability.verify(reliability.encode(h), result)
    assert result["clips_with_219"] == 0
    assert result["methods"]["context"]["ratio"][-1] is None
    rows = result["gaps"]["8"]
    assert (rows["blocks"], rows["largest_block"]) == (3, 3)
    actual = rows["context-vs-raw"]["peak"]
    loss = np.stack(
        [values[:, :, scores.NAMES.index(m + "/point")].mean(1) for m in ("raw", "context")]
    )
    delta = loss[0] - loss[1]
    assert actual["improvement"] == pytest.approx(delta.mean())
    assert actual["wins"] == np.sum(delta > 0)
    assert actual["losses"] == np.sum(delta < 0)
    index = np.random.Generator(np.random.PCG64(61937)).integers(3, size=(9999, 3))
    picked = np.array([0, 0, 1, 2, 2, 2])
    multiplicity = np.sum(index[:, :, None] == picked[None, None, :], axis=1)
    changes = (multiplicity * delta).sum(1) / multiplicity.sum(1)
    percent = 100 * (multiplicity * delta).sum(1) / (multiplicity * loss[0]).sum(1)
    np.testing.assert_allclose(actual["improvement_ci"], np.percentile(changes, [2.5, 97.5]))
    np.testing.assert_allclose(actual["skill_ci_pct"], np.percentile(percent, [2.5, 97.5]))
    leave = [delta[picked != j].mean() for j in range(3)]
    np.testing.assert_allclose(actual["omit_one_block"], [min(leave), max(leave)])


def test_cases_reject_misalignment_and_impossible_rates():
    clips, values, h = fabricated()
    raw = scores.cases(clips, values)
    with pytest.raises(ValueError, match="case order"):
        scores.read_cases(clips[::-1], raw)
    with pytest.raises(ValueError, match="extra"):
        scores.read_cases(clips, raw + b"extra\n")
    with pytest.raises(ValueError, match="case order"):
        scores.read_cases(clips, raw.replace(b",12,", b",13,", 1))
    for name, replacement in (
        ("raw/first", np.nan),
        ("raw/limited", 1),
        ("unsupported", 0.5),
        ("observed-219", 9216),
        ("context/forecast-219", 1),
        ("global/brier-219", 1),
    ):
        broken = values.copy()
        broken[0, 0, scores.NAMES.index(name)] = replacement
        with pytest.raises(ValueError):
            scores.cases(clips, broken)
    other = h.copy()
    other[0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="count"):
        reliability.verify(reliability.encode(other), scores.summarize(clips, raw))


def test_bins_place_internal_edges_on_right_and_include_one():
    p = np.broadcast_to(reliability.EDGES, (1, 6, 1, len(reliability.EDGES)))
    result = reliability.histogram(p, np.zeros_like(p))
    assert (result[:, :-1, 0] == 1).all() and (result[:, -1, 0] == 2).all()
    np.testing.assert_array_equal(result[0, :-1, 2], reliability.EDGES[:-2])


def test_first_score_includes_no_hit_and_uses_prefix_differences():
    instant = (
        torch.tensor([0.25, 0.375, 0.75], dtype=torch.float64)
        .view(1, 3, 1, 1, 1)
        .expand(1, 3, 6, 1, 1)
    )
    by = (
        torch.tensor([0.25, 0.5, 0.875], dtype=torch.float64).view(1, 3, 1, 1, 1).expand_as(instant)
    )
    pmf = torch.zeros(1, 7, 1, 1, dtype=torch.float64)
    pmf[:, 0], pmf[:, -1] = 0.125, 0.875
    out = peak.Reweighted(instant, by, pmf)
    for truth, first in (([0, 1, 0], 1), ([0, 0, 0], 3)):
        target = torch.tensor(truth, dtype=torch.float64).view(1, 3, 1, 1, 1).expand_as(by)
        presence = target.cummax(1).values
        v, p, e = evaluate.summarize_issue(
            out, torch.zeros(1, 1, 1, dtype=torch.bool), target, presence
        )
        expected = np.array([0.25, 0.25, 0.375, 0.125])
        expected[first] -= 1
        assert e == 0
        assert (p == 0.875).all()
        assert v[0, 0] == pytest.approx(float((target - instant).square().mean()))
        assert v[0, 1] == pytest.approx(float((presence - by).square().mean()))
        assert v[0, 2] == pytest.approx(np.sum(expected**2))


def test_check_exposes_incoherence_even_if_endpoint_matches():
    by = torch.tensor([0.5, 0.6], dtype=torch.float64).view(1, 2, 1, 1, 1).expand(1, 2, 6, 1, 1)
    pmf = torch.zeros(1, 7, 1, 1, dtype=torch.float64)
    pmf[:, 0], pmf[:, -1] = 0.4, 0.6
    point = by.clone()
    point[:, 1] = 0.02
    bad = peak.Reweighted(point, by, pmf)
    assert evaluate.verify_law(bad, by[:, -1]) == pytest.approx(0.08)


def test_numpy_audit_rejects_mismatched_or_changed_records(tmp_path):
    from study.peak import audit, cohort

    clips, values, h = fabricated()
    raw = scores.cases(clips, values)
    report = scores.summarize(clips, raw)
    table = reliability.encode(h)
    receipt = (
        ",".join(cohort.RECEIPT_HEADER)
        + "\n"
        + "".join(f"{c.tag},{c.split},{'a' * 64},{'b' * 64}\n" for c in clips)
    ).encode("ascii")
    key = "e" * 64
    meta = {
        "freeze_sha256": key,
        "panel_sha256": cohort.digest(receipt),
        "cases_sha256": cohort.digest(raw),
        "reliability_sha256": cohort.digest(table),
        "max_error": 1e-14,
        "batch": 8,
        "backend": "cuda",
    }
    for name, data in (
        ("run.json", scores.encode(meta)),
        ("cases.csv", raw),
        ("summary.json", scores.encode(report)),
        ("reliability.csv", table),
    ):
        (tmp_path / name).write_bytes(data)
    audit.verify(clips, tmp_path, receipt, key)
    with pytest.raises(ValueError, match="inputs"):
        audit.verify(clips, tmp_path, receipt, "d" * 64)
    report["gaps"]["8"]["context-vs-raw"]["peak"]["skill_pct"] += 1
    (tmp_path / "summary.json").write_bytes(scores.encode(report))
    with pytest.raises(ValueError, match="mismatch"):
        audit.verify(clips, tmp_path, receipt, key)


def test_recheck_paired_intervals_with_unequal_blocks_and_no_signal():
    from study.peak import checks

    clips, values, _ = fabricated()
    for data in (values, np.zeros_like(values)):
        raw = scores.cases(clips, data)
        summary = scores.summarize(clips, raw)
        checks.paired(clips, raw, summary)
        summary["gaps"]["16"]["context-vs-global"]["peak"]["improvement_ci"][1] += 2e-6
        with pytest.raises(ValueError, match="contrast differs"):
            checks.paired(clips, raw, summary)


def test_native_replay_binds_counts_and_case_order():
    from study.peak import checks, cohort, replay

    clips, values, _ = fabricated()
    raw = scores.cases(clips, values)
    sample = values[0].copy()
    sample[0, 0] = 1
    sample[0, scores.NAMES.index("raw/first")] += 1e-9
    record = {
        "clip": clips[0].tag,
        "cases_sha256": cohort.digest(raw),
        "cpu": sample.tolist(),
        **replay.check(sample, values[0]),
    }
    checks.cpu(clips, raw, record)
    with pytest.raises(ValueError, match="input"):
        checks.cpu(clips, raw + b"\n", record)
    for key in ("max_error", "compared", "matched_counts"):
        with pytest.raises(ValueError, match="CPU"):
            checks.cpu(clips, raw, {**record, key: record[key] + 1})
    record["cpu"][0][1] += 1
    with pytest.raises(ValueError):
        checks.cpu(clips, raw, record)


def test_web_record_binds_browser_kernel_engine_and_counts():
    import json

    from study.peak import checks, cohort, lock

    record = json.loads((cohort.RECORDS / "browser.json").read_bytes())
    key = lock.check()
    checks.browser(record, key)
    for field in ("freeze_sha256", "peak_js_sha256", "engine_sha256", "clips"):
        with pytest.raises(ValueError, match="coverage"):
            checks.browser({**record, field: None}, key)
    record["results"]["demo"]["max_abs"] = float("nan")
    with pytest.raises(ValueError, match="parity"):
        checks.browser(record, key)
