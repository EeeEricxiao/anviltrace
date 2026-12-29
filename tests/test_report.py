import json

import numpy as np
import pytest

from lab import report
from study.evidence import PRIMARY, read, rows
from study.freeze import RECORDS


@pytest.fixture(scope="module")
def preview():
    return json.loads(report.payload(development=True))


def test_validation_preview_contains_only_published_scores(preview):
    assert list(preview["panels"]) == ["validation"]
    panel = preview["panels"]["validation"]
    assert panel["groups"] == {"8": [103, 134], "16": [51, 212]}
    assert panel["n"] == 635
    assert set(panel["scores"]) == {
        "point",
        "first",
        "time",
        "count-rps",
        "count-brier",
        "run-2",
        "run-3",
        "run-6",
    }
    for task, scores in panel["scores"].items():
        path = RECORDS / "validation"
        if task.startswith(("run-", "count-")):
            path = path / "duration"
        means = read(path / "summary.json")["averages"]
        assert set(scores) == {k.split("/")[1] for k in means if k.startswith(task + "/")} - {
            PRIMARY
        }
        for key, row in scores.items():
            assert row["wins"] + row["losses"] + row["ties"] == 635
            np.testing.assert_allclose(row["loss"], means[task + "/" + PRIMARY], rtol=1e-9)
            np.testing.assert_allclose(row["reference_loss"], means[task + "/" + key], rtol=1e-9)
            assert row["8"][0] <= row["8"][1] and row["16"][0] <= row["16"][1]


def test_surface_cells_and_bins_match_level_major_lookup(preview):
    panel = preview["panels"]["validation"]
    for r in rows(RECORDS / "validation" / "surfaces.csv"):
        k = preview["levels"].index(int(r["level"]))
        t = preview["leads"].index(int(r["lead"]))
        field = panel["surfaces"][r["task"]]
        z = k * 12 + t
        assert field["totals"][z] == [int(r[n]) for n in ["n", "hits", "below_n", "below_hits"]]
        assert field["methods"][r["method"]][z] == [
            float(r[n]) for n in ["loss_sum", "below_loss_sum"]
        ]
        bins = panel["reliability"][r["task"]]
        if r["method"] in bins and int(r["lead"]) in preview["probes"]:
            m = k * 3 + preview["probes"].index(int(r["lead"]))
            b = bins[r["method"]][m]
            assert len(b) == len(preview["edges"]) - 1
            assert sum(x[0] for x in b) == int(r["n"])
            assert sum(x[1] for x in b) == int(r["hits"])
