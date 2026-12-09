"""The 2.8.9 source row retains the whole helper boundary and mixed-set refusal."""
import json
from pathlib import Path
import pytest
from woof.hex import cuda_arwen_helper_scope_v2 as scope


def test_289_source_set_is_complete_and_uses_ordinary_route():
    mode = "engine-2.8.9-source"
    assert set(scope.ADMITTED_SOURCE_SETS[mode]) == set(scope.PUBLISHED_SOURCES)
    assert mode in scope.PUBLISHED_MODES  # ordinary route, no overlay event provider
    assert "source identity only" in scope.RUNTIME_DESCRIPTIONS[mode]
    rows = json.loads(Path(scope.__file__).with_name("data").joinpath("profiles", "engine-helper-sets.v1.json").read_text())["sets"]
    row = next(row for row in rows if row["id"] == mode)
    assert row["engine_commit"] == "7133bb1e2a3c2b3f0058fe2871b36be60f16e2aa"
    assert all(len(digest) == 64 for digest in row["sources"].values())


def test_unmeasured_helper_bytes_take_the_published_path_with_one_line(tmp_path, capsys):
    """0.7.3: an engine whose helper files are no measured set runs the published path (it was refused); the bind goes
    on to the module checks (here the fake tree has no rrtmg_legacy.py to import)."""
    for name in scope.PUBLISHED_SOURCES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unmeasured helper bytes" + bytes([10]))
    with pytest.raises(Exception) as caught:
        scope.bind_arwen_helpers_v2(tmp_path)
    assert "unknown or mixed woof execution source set" not in str(caught.value)
    said = capsys.readouterr().out
    assert "not a measured helper set" in said and "published path" in said
    assert scope.UNMEASURED_MODE in scope.RUNTIME_DESCRIPTIONS and scope.UNMEASURED_MODE not in scope.ADMITTED_SOURCE_SETS
