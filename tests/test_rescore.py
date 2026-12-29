import pytest

from study.rescore import differences


def test_drift_uses_each_issue_and_rejects_bad_joins(tmp_path):
    a, b = tmp_path / "first", tmp_path / "second"
    rows = "id,shard,index,origin,issue_utc,x,y\nS1,4,0,12,T,0.4,0.2\nS1,4,0,24,U,0.2,0.2\n"
    a.write_text(rows, encoding="ascii")
    b.write_text(rows.replace("0.4", "0.25"), encoding="ascii")
    assert differences(a, b, 2) == pytest.approx({"x": 0.15, "y": 0.0})
    for wrong in [
        rows.replace("24", "36"),
        rows.replace("0.4", "nan"),
        rows.replace("x,y", "x,x"),
        rows.split("S1,4,0,24")[0],
    ]:
        b.write_text(wrong, encoding="ascii")
        with pytest.raises(ValueError):
            differences(a, b, 2)
