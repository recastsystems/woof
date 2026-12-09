"""``requires_gpu`` puts a test on the GPU legs, not on no leg at all.

``tests/conftest.py`` spells "needs a card" two ways: the ``gpu`` marker (what
every battery leg selects on with ``-m``) and ``requires_gpu`` (a skip when no
card is visible).  Until 3.0.11 the second did not imply the first.  A test
that reaches the card through an engine module, with no cupy in its own
source, and carried only ``requires_gpu`` was skipped on every CPU leg (the
CPU legs set GPUWM_NO_LOCAL_GPU=1, so no card is visible) and deselected on
every GPU leg (``-m "gpu and ..."``), so it ran on no gate.  R5 of 3 Dec 2026
at 3.0.9 skipped 55 such stage-1 tests across 11 files for "no CUDA GPU /
cupy"; 295 across the tree carried the decorator without the marker.

The collection hook now marks every item carrying ``requires_gpu`` ``gpu``.
These checks run a scratch module through the real conftest in a subprocess,
the way tests/test_gpu_marker_discipline.py does, and read what each marker
expression selects.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

_TESTS = pathlib.Path(__file__).resolve().parent
_ROOT = _TESTS.parent

_SCRATCH = (
    "from conftest import requires_gpu\n\n\n"
    "@requires_gpu\n"
    "def test_reaches_the_card_through_the_engine():\n"
    "    # No cupy in this source: conftest's import detector cannot see it.\n"
    "    pass\n\n\n"
    "def test_cpu_only():\n"
    "    pass\n"
)


def _collect(tmp_path: pathlib.Path, markexpr: str) -> str:
    scratch = tmp_path / "test_scratch_requires_gpu.py"
    scratch.write_text(_SCRATCH, encoding="utf-8")
    # The conftest's must-run plugin reads its manifest from the run's root.
    manifest = tmp_path / "tools" / "battery" / "must_run_gates.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes((_ROOT / "tools" / "battery" / "must_run_gates.txt").read_bytes())
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    # tests/ first, so ``-p conftest`` names the tests/ conftest, not the root one.
    env.update({"GPUWM_NO_LOCAL_GPU": "1",
                "PYTHONPATH": os.pathsep.join([str(_TESTS), str(_ROOT)])})
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "conftest",
         "--collect-only", "-q", "-m", markexpr, str(scratch)],
        capture_output=True, text=True, cwd=str(tmp_path), env=env, timeout=600)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"collection failed (rc={proc.returncode}):\n{out}"
    return out


def test_requires_gpu_leaves_the_cpu_selection(tmp_path):
    out = _collect(tmp_path, "not gpu and not slow and not network")
    assert "test_reaches_the_card_through_the_engine" not in out, (
        "a requires_gpu test is still selected by the CPU legs' -m expression, "
        "where it can only skip:\n" + out)
    assert "test_cpu_only" in out, out


def test_requires_gpu_joins_the_gpu_selection(tmp_path):
    out = _collect(tmp_path, "gpu and not slow and not network")
    assert "test_reaches_the_card_through_the_engine" in out, (
        "a requires_gpu test is not selected by the GPU legs' -m expression, so "
        "it runs on no gate:\n" + out)
    assert "test_cpu_only" not in out, out
