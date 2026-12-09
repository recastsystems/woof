"""docs/public/MULTIGPU.md's interpreter-lock paragraph, held against the doors and the interpreters.

Up to 3.0.11 the page said "Multi-card admission and forecasts require the lock to be disabled". The doors
never refused: ``free_threading.refuse_multi_card_under_gil`` prints one line and the split runs, slower, with
the same history bytes. A reader on a standard Python believed a split would not start, and a reader who then
exported ``PYTHON_GIL=0`` to a whole shell stopped every Python 3.13+ tool in it. The rewrite first said that
every Python built with the lock refuses to start under ``PYTHON_GIL=0``; that is false for 3.11 and 3.12,
which ignore the variable and which the package supports (``requires-python = ">=3.11"``).

These tests fail on the 3.0.11 page and on that first rewrite.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MULTIGPU = REPO_ROOT / "docs" / "public" / "MULTIGPU.md"
PYPROJECT = REPO_ROOT / "pyproject.toml"


def _page() -> str:
    # One space for every run of whitespace, so a sentence is found across the page's line breaks.
    return re.sub(r"\s+", " ", MULTIGPU.read_text(encoding="utf-8"))


def _python_floor() -> tuple[int, int]:
    text = PYPROJECT.read_text(encoding="utf-8")
    found = re.search(r'requires-python\s*=\s*">=\s*(\d+)\.(\d+)', text)
    assert found, "pyproject.toml declares no requires-python floor"
    return int(found.group(1)), int(found.group(2))


def test_the_page_no_longer_says_a_split_needs_the_lock_off():
    page = _page()
    assert not re.search(r"require[sd]? the (interpreter )?lock to be disabled", page, re.I), (
        "MULTIGPU.md says a multi-card run needs the lock off; the doors warn and run")
    assert "still runs and writes the same history bytes, slower" in page


def test_a_split_on_a_locked_interpreter_warns_and_runs(monkeypatch, capsys):
    from woof import free_threading as ft

    monkeypatch.setattr(ft, "multi_card_lock_reason", lambda: "a standard build")
    monkeypatch.setattr(ft, "_WARNED", set())
    assert ft.refuse_multi_card_under_gil(2, "woof go") is None
    line = capsys.readouterr().err
    assert "2-card split" in line and "runs with its rank threads taking turns" in line


def test_the_python_gil_sentence_names_the_versions_it_is_true_for():
    page = _page()
    assert not re.search(r"every Python built with the lock refuses", page), (
        "Python 3.11 and 3.12 ignore PYTHON_GIL=0; only 3.13 and later built with the lock refuse it")
    assert "every Python 3.13 or later built with the lock refuses to start" in page
    if _python_floor() < (3, 13):
        assert "Python 3.11 and 3.12 ignore the variable" in page


@pytest.mark.skipif(bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
                    reason="a free-threaded build accepts PYTHON_GIL=0; the sentence is about builds with the lock")
def test_this_interpreter_does_what_the_page_says_under_python_gil_0():
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    env["PYTHON_GIL"] = "0"
    done = subprocess.run([sys.executable, "-c", "print('started')"], env=env,
                          capture_output=True, text=True, timeout=60)
    if sys.version_info >= (3, 13):
        assert done.returncode != 0
        assert "Disabling the GIL is not supported by this build" in done.stderr
    else:
        assert done.returncode == 0 and done.stdout.strip() == "started", done.stderr
