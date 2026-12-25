"""The strict leg's list (tools/battery/strict_files.txt) and the gate tools that run it.

``woof/wrf_exact.py`` reads ``GPUWM_WRF_EXACT`` once, at import, so a test
that grades the strict WRF arithmetic runs only in a process started with it
and skips everywhere else.  The gate releases use since 3.0.13
(``tools/release/chain/session-tools/gate-shards-290-*``) started no such
process: at the 3.0.17 GPU gate of record 254 tests in 49 files skipped for
want of one.  ``tools/battery/strict_files.txt`` is the strict leg's list and
``GATE290_LEG=strict`` runs it.  This file keeps the list whole on every
commit, the way ``tests/test_gpu_shard_manifest.py`` keeps the GPU shard's:

* every entry exists and is listed once, and reads the strict selection;
* every test file with a test that skips when the strict selection is off is
  listed (a new strict-only test joins the leg or this fails);
* the runner template, the launcher and the collector name the strict leg's
  manifest, variables and runner, and the judge refuses a strict host whose
  log lacks its process's probe line.
"""
from __future__ import annotations

import ast
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "battery" / "strict_files.txt"
TOOLS = ROOT / "tools" / "release" / "chain" / "session-tools"

#: Names whose value is the strict selection (woof.wrf_exact.ENABLED and the
#: aliases tests bind it to) and the helper km1 grades its 0-ULP claim with.
SELECTION_NAMES = {"ENABLED", "WRF_EXACT", "_exact_diffusion_selected"}


def _listed() -> list[str]:
    return [line.strip() for line in MANIFEST.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def _reads_selection(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in SELECTION_NAMES:
            return True
        if isinstance(n, ast.Attribute) and n.attr in ("ENABLED", "WRF_EXACT"):
            return True
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("GPUWM_WRF_EXACT"):
            return True
    return False


def _selection_off(test: ast.AST) -> bool:
    """The condition is true when the strict selection is OFF: ``not ENABLED``,
    ``os.environ.get("GPUWM_WRF_EXACT") != "1"``, ``... or not ENABLED``."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _reads_selection(test.operand)
    if isinstance(test, ast.Compare) and _reads_selection(test):
        return (any(isinstance(op, ast.NotEq) for op in test.ops)
                or any(isinstance(c, ast.Constant) and c.value in ("0", "", False) for c in test.comparators))
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return any(_selection_off(v) for v in test.values)
    return False


def _strict_only_skips(source: str) -> int:
    """How many skips in ``source`` are taken when the strict selection is off."""
    count = 0
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.If) and _selection_off(node.test):
            count += sum(1 for sub in node.body for n in ast.walk(sub)
                         if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "skip")
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "skipif"
                and node.args and _selection_off(node.args[0])):
            count += 1
    return count


def test_every_entry_exists_once_and_reads_the_strict_selection():
    listed = _listed()
    assert listed, "the strict leg lists no file"
    assert len(listed) == len(set(listed)), "the strict leg lists a file twice"
    for entry in listed:
        path = ROOT / entry
        assert path.is_file(), f"{entry} is listed for the strict leg and does not exist"
        text = path.read_text(encoding="utf-8")
        assert "GPUWM_WRF_EXACT" in text or "wrf_exact" in text or "WRF_EXACT" in text, (
            f"{entry} never reads the strict selection; a default leg runs all of it")


def test_every_file_with_a_strict_only_test_is_listed():
    listed = set(_listed())
    missing = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        try:
            skips = _strict_only_skips(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if skips and rel not in listed:
            missing.append(f"{rel} ({skips} skips taken outside a strict process)")
    assert not missing, ("test files with tests that run only under GPUWM_WRF_EXACT=1 are on no strict leg; "
                         "add them to tools/battery/strict_files.txt: " + "; ".join(missing))


def test_the_detector_reads_the_skip_forms_the_suite_uses():
    """The forms the listed files gate on, each counted once; a default-only skip is not counted."""
    assert _strict_only_skips(
        "from woof.wrf_exact import ENABLED\n"
        "def test_a():\n    if not ENABLED:\n        pytest.skip('requires GPUWM_WRF_EXACT=1')\n") == 1
    assert _strict_only_skips(
        "import os\n@pytest.mark.skipif(os.environ.get('GPUWM_WRF_EXACT') != '1', reason='strict')\n"
        "def test_b():\n    pass\n") == 1
    assert _strict_only_skips(
        "pytestmark = pytest.mark.skipif(not wrf_exact.ENABLED, reason='strict')\n") == 1
    assert _strict_only_skips(
        "@pytest.mark.skipif(not _exact_diffusion_selected(), reason='both variables')\ndef test_c():\n    pass\n") == 1
    # Skipped UNDER strict (a default-arithmetic test): not a strict-only test.
    assert _strict_only_skips(
        "from woof.wrf_exact import ENABLED\n"
        "def test_d():\n    if ENABLED:\n        pytest.skip('requires a default-arithmetic process')\n") == 0


def test_the_strict_runner_starts_strict_processes_on_its_own_manifest():
    if not TOOLS.is_dir():
        pytest.skip("the release gate's scripts are not in the public tree")
    host = (TOOLS / "gate-shards-290-host.sh").read_text(encoding="utf-8")
    strict = host.split("strict)", 1)[1].split(";;", 1)[0]
    assert "MANIFEST=tools/battery/strict_files.txt" in strict
    assert 'MARK="not slow and not network"' in strict
    assert "export GPUWM_WRF_EXACT=1 GPUWM_WRF_EXACT_DIFFUSION=1" in host.split("strict)", 1)[1].split("*)", 1)[0]
    assert 'grep -qxF "$f" $P/$MANIFEST' in host
    assert '-m "$MARK"' in host and '"gpu and not slow and not network"' not in host.split("PYTEST()", 1)[1]
    # Its own venv, home and temp: the default leg's runner on the same host never shares a folder with it.
    assert "V=$L/venv-p$SFX" in host and "HOME=$L/home$SFX TMPDIR=$L/tmp$SFX" in host
    assert "strict process: ENABLED True DIFFUSION_ENABLED True" in host
    launch = (TOOLS / "gate-shards-290-launch.sh").read_text(encoding="utf-8")
    assert "strict:*-strict) RUNNER=gate-shards-290-host-strict.sh" in launch and "s|@LEG@|$LEG|g" in launch
    collect = (TOOLS / "gate-shards-290-collect.sh").read_text(encoding="utf-8")
    assert "strict) MANIFEST=tools/battery/strict_files.txt" in collect and "--leg $LEG" in collect
    finish = (TOOLS / "finish_gate_290.template.sh").read_text(encoding="utf-8")
    assert "GATE290_LEG=strict GATE290_PREHOLD=$PH bash $D/gate-shards-290-launch.sh $E $OUT-strict" in finish
    assert "GATE290_LEG=strict bash $D/gate-shards-290-collect.sh" in finish


@pytest.fixture(scope="module")
def judge():
    if not TOOLS.is_dir():
        pytest.skip("the release gate's scripts are not in the public tree")
    spec = importlib.util.spec_from_file_location("gate_shards_290_judge", TOOLS / "gate-shards-290-judge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_judge_refuses_a_strict_host_whose_processes_were_not_strict(judge):
    start = "start 2026-12-18T00:00:00Z host test-host revision " + "e" * 40 + "\n"
    strict = start + "leg strict manifest tools/battery/strict_files.txt marker not slow and not network\n"
    default = start + "leg default manifest tools/battery/gpu_shard_files.txt marker gpu and not slow and not network\n"
    assert judge.leg_problem(strict + judge.STRICT_PROBE + "\n", "strict") is None
    assert "probe line" in judge.leg_problem(strict, "strict")
    assert "probe line" in judge.leg_problem(strict + "strict process: ENABLED False DIFFUSION_ENABLED True\n", "strict")
    assert "judged as the strict leg" in judge.leg_problem(default, "strict")
    assert "judged as the default leg" in judge.leg_problem(strict + judge.STRICT_PROBE + "\n", "default")
    assert judge.leg_problem(default, "default") is None
    # A default runner from before the strict leg (3.0.17 and older forks) writes no leg line.
    assert judge.leg_problem(start, "default") is None
    assert judge.leg_problem(start, "strict") is not None
