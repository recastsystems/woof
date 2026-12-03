"""hex 0.7.0 admits the gpuwm 3.0.8 candidate's radiation helper set.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 fold of the 3.0.8 speed half, 27 Nov 2026): rel/3.0.8-candidate moved
rrtmg_lw.py, rrtmg_sw.py and rrtmg_mcica.py (the HRRR-suite memory work), so every ArWen-route forecast on it refused
at start with "unknown or mixed woof execution source set", and 0.7.0's floor is gpuwm 3.0.8.
The same refusal again at ce41866fe6 (29 Nov 2026): that candidate moved woof/ingest/wrf_ozone.py (an opt-in
ozone route, off by default), so it needs its own row; the earlier row stays for the commits that carry its bytes."""
import json
from pathlib import Path

from woof.hex import cuda_arwen_helper_scope_v2 as scope

import pytest

ROW = "engine-3.0.8-candidate-6941b67fee-source"
ROWS = (ROW, "engine-3.0.8-candidate-ce41866fe6-source")


def _rows():
    return json.loads((Path(scope.__file__).with_name("data") / "profiles" / "engine-helper-sets.v1.json").read_text())


@pytest.mark.parametrize("row_id", ROWS)
def test_the_candidate_row_binds_the_six_helpers_and_the_transient_block(row_id):
    (row,) = [r for r in _rows()["sets"] if r["id"] == row_id]
    assert set(row["sources"]) == set(scope.PUBLISHED_SOURCES)
    assert list(row["execution_dependencies"]) == ["woof/core/transient_block.py"]
    assert scope.ADMITTED_SOURCE_SETS[row_id] == row["sources"]
    assert scope.EXECUTION_DEPENDENCIES[row_id] == row["execution_dependencies"]
    assert row_id in scope.PUBLISHED_MODES


def test_the_ce41866fe6_row_moves_only_the_ozone_source():
    sets = {r["id"]: r for r in _rows()["sets"]}
    old, new = sets[ROWS[0]], sets[ROWS[1]]
    moved = sorted(name for name in old["sources"] if old["sources"][name] != new["sources"][name])
    assert moved == ["woof/ingest/wrf_ozone.py"]
    assert old["execution_dependencies"] == new["execution_dependencies"]
