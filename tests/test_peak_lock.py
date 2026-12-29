"""Check the independent implementation of selection and the publication lock."""

from copy import deepcopy

import numpy as np
import pytest

from study.peak import cohort, lock, scores


def profile():
    def score(name, loss):
        return {"peak_brier": loss, "limited": 0, "cells": lock.cells(name)}

    def configuration(d, r):
        return {
            "ridge": r,
            "coefficients": np.zeros((d, 7)).tolist(),
            "trace": [
                {"gradient_max": 0.1, "loss": 0, "step": 1.0},
                {"gradient_max": 1e-10, "loss": -0.1},
            ],
        }

    result = {
        "network_sha256": lock.BASE_SHA,
        "cohort_sha256": cohort.COHORT_SHA,
        "receipts_sha256": "a" * 64,
        "max_log_span": 6.0,
        "batch": 16,
        "backend": "cuda",
        "features": [
            "intercept",
            "local_peak",
            "local_mean",
            "local_peak_history",
            "current_extent_133",
            "current_extent_181",
            "history_extent_219",
            "extent_change_133",
        ],
        "populations": {},
        "raw": {},
        "adjustments": {},
    }
    for name in ("fit", "select"):
        result["populations"][name] = {
            "cells": lock.cells(name),
            "clips": cohort.EXPECTED[name],
            "examples_sha256": "e" * 64,
            "zero_support": 0,
        }
        result["raw"][name] = score(name, 0.5)
    for name, d in (("global", 1), ("context", 8)):
        grid = []
        for r, value in zip(lock.PENALTIES, (0.3, 0.2, 0.2, 0.4), strict=True):
            grid.append(
                {**configuration(d, r), "fit": score("fit", 0.1), "select": score("select", value)}
            )
        result["adjustments"][name] = {
            "grid": grid,
            "final": {**configuration(d, 1e-4), "development": score("development", 0.15)},
        }
    return result


def test_unaided_fit_validation_recomputes_ties_support_and_convergence():
    record = profile()
    lock.validate_fit(record, "a" * 64)
    for path, value in [
        (("adjustments", "context", "final", "ridge"), 1e-5),
        (("adjustments", "global", "grid", 0, "trace", 1, "gradient_max"), 1e-3),
        (("adjustments", "global", "grid", 0, "coefficients", 0, 3), np.nan),
        (("populations", "fit", "zero_support"), -1),
        (("raw", "select", "cells"), 0),
        (("features", 3), "future"),
        (("receipts_sha256",), "b" * 64),
    ]:
        changed = deepcopy(record)
        item = changed
        for name in path[:-1]:
            item = item[name]
        item[path[-1]] = value
        with pytest.raises(ValueError):
            lock.validate_fit(changed, "a" * 64)


def test_independent_numeric_conventions():
    from anviltrace import conditioning
    from study.peak import fit, solve

    assert tuple(profile()["features"]) == conditioning.NAMES
    assert solve.RIDGE == lock.PENALTIES
    assert fit.NETWORK == lock.BASE_SHA
    assert fit.BATCH == profile()["batch"]
    assert fit.METHODS == {"global": 1, "context": 8}
    assert tuple(fit.METHODS) == scores.METHODS[1:]
    assert lock.cells("development") == 1259 * 3 * 9216


def test_snapshot_validates_immutable_dependencies():
    from study import freeze

    assert len(set(lock.FILES)) == len(lock.FILES)
    assert len(set(lock.STUDY)) == len(lock.STUDY)
    assert all((freeze.ROOT / name).is_file() for name in lock.FILES)
    if lock.LOCK.exists():
        assert len(lock.check()) == 64
    else:
        assert all(
            (cohort.HERE / name).is_file() for name in lock.STUDY if not name.startswith("records/")
        )
