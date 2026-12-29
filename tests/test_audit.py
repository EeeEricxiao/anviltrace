import pytest

from study import audit, freeze
from study.evidence import PRIMARY, read


def test_reported_quantiles_are_reproducible_and_tamper_evident():
    profile = read(freeze.RECORDS / "benchmark.json")
    runtime = read(freeze.RECORDS / "fit.json")["runtime"]
    audit.benchmark(profile, runtime)
    profile["results"]["cuda_forward"]["p50_ms"] *= 0.5
    with pytest.raises(AssertionError):
        audit.benchmark(profile, runtime)


@pytest.mark.parametrize("web", [True, False])
def test_replay_keys_population_and_reported_error_bounds(web):
    folder = freeze.RECORDS / "validation"
    lock = freeze.check()
    summary = read(folder / "summary.json")
    model = read(freeze.LOCK)["weights"][PRIMARY]
    receipt = read(folder / ("web.json" if web else "cpu.json"))

    def check():
        return audit.replay(receipt, "validation", model, summary, lock, web)

    assert 0 <= check() <= 1e-6
    receipt["issues"] -= 1
    with pytest.raises(ValueError, match="population"):
        check()
    receipt["issues"] += 1
    values = receipt["metrics" if web else "scores"]
    row = values[f"first/{PRIMARY}"]
    row["mean"] += 0.0001
    with pytest.raises(ValueError, match="summary"):
        check()
    del values[f"first/{PRIMARY}"]
    with pytest.raises(ValueError, match="missing"):
        check()


@pytest.mark.parametrize(
    ("field", "action", "message"),
    [
        ("issues", lambda x: x - 1, "issue count"),
        ("changed", lambda _: ["cases.csv"], "coverage"),
        ("sha256", lambda x: {**x, "comparison.csv": "0" * 64}, "rescore digest"),
        (
            "max_abs_issue_difference",
            lambda x: {k: v for k, v in x.items() if k != "time/shared"},
            "score columns",
        ),
        (
            "max_abs_issue_difference",
            lambda x: {**x, "first/independent": 1e-12},
            "rescore differs",
        ),
    ],
)
def test_exact_rescore_covers_all_endpoints_and_summaries(field, action, message):
    receipt = read(freeze.RECORDS / "rescore.json")
    lock = freeze.check()
    audit.rescore(freeze.RECORDS, lock, receipt)
    panel = receipt["panels"]["transfer"]
    panel[field] = action(panel[field])
    with pytest.raises(ValueError, match=message):
        audit.rescore(freeze.RECORDS, lock, receipt)


def test_two_web_runtimes_use_identical_inputs_and_record_all_outputs():
    profile = read(freeze.RECORDS / "web-benchmark.json")
    reference = read(freeze.RECORDS / "benchmark.json")
    record = read(freeze.RECORDS / "validation" / "web.json")
    exports = {(record["wasm_sha256"], record["exported_sha256"])}

    def check():
        audit.web_benchmark(profile, reference["batch_sha256"], exports)

    check()
    profile["results"]["reference_fixed"]["p10_ms"] *= 0.8
    with pytest.raises(AssertionError):
        check()
    profile["batch_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="timing inputs"):
        check()
    audit.exact_web(record)
    record["bitwise"]["bytes"] -= 4
    with pytest.raises(ValueError, match="output comparison"):
        audit.exact_web(record)
