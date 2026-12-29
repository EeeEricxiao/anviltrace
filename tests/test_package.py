import io
import zipfile

import pytest

from study.package import archive


def test_release_weight_bundle_has_no_machine_paths_or_times():
    files = {"b": b"bytes", "a": b"data"}
    data = archive(files)
    assert data == archive(dict(reversed(files.items())))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.namelist() == ["a", "b"]
        for info in z.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.compress_type == zipfile.ZIP_STORED
            assert info.external_attr >> 16 == 0o100644
            assert z.read(info) == files[info.filename]
    for name in ("", ".", "..", "../a", "a/b", "a\\b", "a:b"):
        with pytest.raises(ValueError):
            archive({name: b"bad"})
