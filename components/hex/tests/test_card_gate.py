"""One switch turns on every card test, every one is on the card list, and a listed one that skips is red."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

import conftest as tiers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "battery"))
import card_gate  # noqa: E402

CASE = '<testcase classname="t" name="{0}">{1}</testcase>'


def junit(folder, name, *cases):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.xml").write_text("<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>")


def test_a_listed_test_that_skips_without_a_declared_reason_is_red(tmp_path, capsys):
    skip = '<skipped message="explicit GPU/build slot allocation required"/>'
    junit(tmp_path / "junit", "a", CASE.format("ran", ""), CASE.format("noaa", skip))
    assert card_gate.main(["--out", str(tmp_path), "--junit-dir", str(tmp_path / "junit")]) == 1
    told = capsys.readouterr().out
    assert "CARD GATE RED" in told and "NOT RUN 1: explicit GPU/build slot" in told
    found = json.loads((tmp_path / "card-gate.json").read_text())
    assert found["unlisted_skips"] == {"explicit GPU/build slot allocation required": 1}


def test_a_skip_that_waits_for_a_second_card_is_named_and_green(tmp_path, capsys):
    junit(tmp_path / "junit", "a", CASE.format("ran", ""),
          CASE.format("two", '<skipped message="cross-card transport requires two assigned cards"/>'))
    assert card_gate.main(["--out", str(tmp_path), "--junit-dir", str(tmp_path / "junit")]) == 0
    assert "waiting 1: two cards in one host" in capsys.readouterr().out


@pytest.mark.parametrize("rows,words", [
    ([("t", "failed", "words differ")], "1 failed"),
    ([], "ran no card test"),
    ([("t", "skipped", "needs two cards")], "no card test passed"),
])
def test_a_failure_an_empty_file_and_a_run_with_nothing_passed_are_red(rows, words):
    found = card_gate.verdict({"tests/test_x.py": rows})
    assert found["verdict"] == "RED" and any(words in red for red in found["reds"])


def test_an_unreadable_result_is_a_failure(tmp_path):
    (tmp_path / "a.xml").write_text("<testsuites>")
    assert card_gate.outcomes(tmp_path / "a.xml")[0][1] == "failed"


def test_every_declared_skip_says_what_it_waits_for(tmp_path):
    assert card_gate.known_skips()
    (tmp_path / "skips.txt").write_text("two cards\n")
    with pytest.raises(ValueError, match="does not say"):
        card_gate.known_skips(tmp_path / "skips.txt")


def test_the_one_switch_turns_on_the_noaa_comparisons():
    """HEX_TEST_CUDA=1 alone used to leave the 800 NOAA physics comparisons out, unmarked and without a word."""
    code = ("import os, conftest; print(os.environ.get('RRFS_PHYSICS_GPU_TESTS'), os.environ.get('MPAS_REGIONAL_GPU'), "
            "os.environ.get('HEX_STOCHASTIC_RUST_TESTS'))")
    env = {k: v for k, v in os.environ.items() if k not in tiers.CARD_SWITCHES and k not in tiers._GPU_BAN_VARIABLES
           and k != "HEX_STOCHASTIC_RUST_TESTS"}
    env.update(HEX_TEST_CUDA="1", PYTHONPATH=os.pathsep.join([str(ROOT / "tests"), str(ROOT.parents[1])]))
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["1", "1", "None"]
    source = (ROOT / "tests/test_mpasphys_numeric_rrfs.py").read_text(encoding="utf-8")
    assert tiers._cupy_scope(source)[0], "the NOAA comparisons carry no card mark"


@pytest.mark.parametrize("source,marked", [
    ("GPU = pytest.mark.skipif(os.environ.get('MPAS_KF_GPU') != '1', reason='x')\n@GPU\ndef test_a(): pass\n"
     "def test_b(): pass\n", {"test_a"}),
    ("def _card():\n    if not cuda():\n        pytest.skip('no CUDA card')\ndef test_a():\n    _card()\n"
     "def test_b(): pass\n", {"test_a"}),
    ("@pytest.fixture\ndef card():\n    if os.environ.get('MPAS_MM5_GPU') != '1':\n        pytest.skip('x')\n"
     "def test_a(card): pass\ndef test_b(): pass\n", {"test_a"}),
])
def test_what_asks_for_a_card_is_marked(source, marked):
    whole, cupy, card = tiers._cupy_scope(source)
    assert not whole and {name for name in cupy | card if name.startswith("test_")} == marked


def test_every_file_with_a_card_test_is_on_the_card_list():
    listed = set(card_gate.listed(ROOT / "tools/battery/gpu_gates.txt"))
    missing = []
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        whole, cupy, card = tiers._cupy_scope(path.read_text(encoding="utf-8", errors="replace"))
        name = path.relative_to(ROOT).as_posix()
        whole = whole or bool(re.search(r"(?m)^pytestmark\s*=.*mark\.gpu", path.read_text(encoding="utf-8", errors="replace")))
        if (whole or any(each.startswith("test_") for each in cupy | card)) and name not in listed:
            missing.append(name)
    assert not missing, f"card tests that no card run reaches: {missing}"


def test_the_whole_gate_does_not_start_without_the_native_programs(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE: a release battery ran for hours without them; 127 tests failed on an unset name and 3,400 did not run."""
    names = [name for family in card_gate.NATIVE.values() for name in family]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    ran = []
    monkeypatch.setattr(card_gate, "run_file", lambda name, *rest: ran.append(name) or [("t", "passed", "")])
    assert card_gate.main(["--out", str(tmp_path / "a")]) == 2 and not ran
    told = capsys.readouterr().out
    assert "MPAS_NATIVE_LIBRARY is not set" in told and "hx11.sh WORK VENV TREE" in told
    built = tmp_path / "referee.env"
    built.write_text("".join(f'export {name}="{tmp_path}"\n' for name in names[1:]) + f"export {names[0]}=/not/there\n")
    assert card_gate.main(["--out", str(tmp_path / "b"), "--references", str(built)]) == 2 and not ran
    assert "=/not/there does not exist" in capsys.readouterr().out
    built.write_text("".join(f'export {name}="{tmp_path}"\n' for name in names))
    assert card_gate.main(["--out", str(tmp_path / "c"), "--references", str(built)]) == 0 and len(ran) > 100
    ran.clear()
    assert card_gate.main(["--out", str(tmp_path / "d"), "tests/test_x.py"]) == 0 and ran == ["tests/test_x.py"]


def test_the_reference_kit_exports_every_name_the_gate_asks_for():
    for family, names in card_gate.NATIVE.items():
        text = (ROOT / f"tools/hx11_referee/build_{family}.sh").read_text(encoding="utf-8")
        assert not [name for name in names if not re.search(rf"\b{name}\b", text)], family


def test_reference_files_reach_the_tests(tmp_path):
    (tmp_path / "referee.env").write_text('export RRFS_PHYSICS_REFERENCE_DIR="/refs/a b"\n')
    env = card_gate.references([tmp_path / "referee.env"], {"PATH": os.environ["PATH"]})
    assert env["RRFS_PHYSICS_REFERENCE_DIR"] == "/refs/a b"


def test_a_file_that_reads_recorded_columns_runs_once_for_each_set(tmp_path):
    for name in ("env-subnormal", "env-real-small-dry", "env-real-small-moist"):
        (tmp_path / f"{name}.sh").write_text(f"export WOOF_HEX_NATIVE_D1_REAL_FIXTURE={name}\n")
    env = {"PATH": os.environ["PATH"], "HX11_DYCORE_SETS": str(tmp_path)}
    rows = card_gate.runs(["tests/test_x.py", "tests/test_dycore_real_columns_cuda_v842.py"], env)
    assert [(label, its.get("WOOF_HEX_NATIVE_D1_REAL_FIXTURE")) for label, _, its in rows] == [
        ("tests/test_x.py", None),
        ("tests/test_dycore_real_columns_cuda_v842.py [real-small-dry]", "env-real-small-dry"),
        ("tests/test_dycore_real_columns_cuda_v842.py [real-small-moist]", "env-real-small-moist")]
    assert len(card_gate.runs(["tests/test_dycore_subnormal_v842.py"], {})) == 1     # and then it says what it lacks


def test_a_file_that_is_skipped_whole_says_its_own_reason(tmp_path):
    result = tmp_path / "a.xml"
    result.write_text("""<testsuites><testsuite><testcase classname="" name="tests.test_t"><skipped message="collection skipped">('/t.py', 5, "Skipped: could not import 'torch': No module named 'torch'")</skipped></testcase></testsuite></testsuites>""")
    assert card_gate.outcomes(result)[0][2] == "could not import 'torch': No module named 'torch"
