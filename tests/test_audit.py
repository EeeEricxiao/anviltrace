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
