"""Every hand-written fast or fused form of the engine has a row that says how it was compared with the form it replaces.

Breakage (gpuwm 3.0.20): a fused plume kernel left out two pieces of WRF's code, and the test beside it passed because no
column of that test grew such a plume. Here a new fast form, or a changed one, fails until it is measured again, and a row
may say "proven" only with full branches, no lean and no one-sided presence.
"""
import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fast_forms", ROOT / "tools" / "fast_forms.py")
fast_forms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast_forms)

PROVEN = {"replaces": "the ordinary column", "suites": ["hrrrv5"], "verdict": "proven", "text": "t",
          "measured": {"case": "3 km region, step 2, and built columns", "columns": 10739, "sides": 4, "taken": 3,
                       "not_taken": {"line 12 else": "the option is fixed in every suite"},
                       "lean_ulp": 0.001, "lean_share": 1e-9, "presence_z": 0.4}}


@pytest.mark.skip(reason="(WOOF) the rows hold the text of gpuwm-hex and are held to it there; WOOF renames in it")
def test_every_fast_form_has_its_row():
    assert fast_forms.problems(fast_forms.discover(), fast_forms.registry()) == []


def test_the_scan_finds_the_forms_a_plain_run_is_known_to_use():
    found = fast_forms.discover()
    for name in ("cuda_dycore_fast_v841.py", "mpasphys/thompson_v842.py", "mpasphys/rrfs/tempo_fast_v325.py",
                 "mpasphys/rrfs/tempo_phase_v325.py", "mpasphys/rrfs/mynn_fast_v611.py"):
        assert name in found, name


def test_a_new_fast_kernel_without_a_row_is_reported(tmp_path):
    home = tmp_path / "src" / "hexcore"
    home.mkdir(parents=True)
    (home / "plume.py").write_text('SOURCE = """\nextern "C" __global__ void plume_fused(float* a) { a[0] = 1.0f; }\n"""\n')
    found = fast_forms.discover(tmp_path)
    assert list(found) == ["plume.py"]
    assert "no row" in fast_forms.problems(found, {"forms": {}})[0]


def _with(**changes):
    row = copy.deepcopy(PROVEN)
    for key, value in changes.items():
        (row["measured"] if key in row["measured"] else row)[key] = value
    return fast_forms.problems({"plume.py": {"text": "t"}}, {"forms": {"plume.py": row}})


def test_a_full_measurement_passes():
    assert _with() == []


@pytest.mark.parametrize("changes, words", [
    ({"text": "u"}, "changed since it was measured"),
    ({"taken": 2}, "branch sides were taken"),
    ({"lean_ulp": -0.3, "lean_share": -2e-4}, "mean leans"),
    ({"presence_z": 38.8}, "presence test"),
    ({"case": ""}, "no case"),
    ({"replaces": ""}, "does not say what the form replaces"),
    ({"verdict": "fine"}, "none of proven"),
], ids=["changed text", "branch not taken", "leans", "one-sided presence", "no case", "no ordinary form", "unknown verdict"])
def test_a_weak_measurement_cannot_be_called_proven(changes, words):
    assert any(words in line for line in _with(**changes))


def test_a_proven_row_needs_the_presence_test():
    row = copy.deepcopy(PROVEN)
    del row["measured"]["presence_z"]
    lines = fast_forms.problems({"plume.py": {"text": "t"}}, {"forms": {"plume.py": row}})
    assert any("presence test" in line for line in lines)
