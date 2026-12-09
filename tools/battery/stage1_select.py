"""Collect exactly the Stage 1 files a list names, by folder (a pytest plugin, loaded with -p).

tools/battery/run_stage1.py hands pytest a long Stage 1 list this way instead of as file arguments: Windows refuses a
command line past 32,767 characters, and on Windows pytest compares every file argument with every sibling through
samefile(), which kept each worker collecting for over 24 minutes at 1,131 files. pytest is given the folders; this
plugin ignores each test module the list does not name, and stops the session naming any listed file that was never
collected, so nothing is dropped in silence.

On Windows the runner also names tools/battery/stage1_windows_known.txt (GPUWM_STAGE1_KNOWN_FAILURES): each test
listed there, with the reason it fails on Windows, runs and is reported as an expected failure (strict: one that
passes fails the run, so a fixed test must leave the list). A listed test that is not collected stops the session.
"""
from __future__ import annotations

import os
import pathlib

import pytest

PLUGIN = "tools.battery.stage1_select"
LIST_VARIABLE = "GPUWM_STAGE1_FILE_LIST"
ROOT_VARIABLE = "GPUWM_STAGE1_ROOT"
KNOWN_VARIABLE = "GPUWM_STAGE1_KNOWN_FAILURES"

_selected: set[str] | None = None
_seen: set[str] = set()


def _listed() -> set[str]:
    global _selected
    if _selected is None:
        text = pathlib.Path(os.environ[LIST_VARIABLE]).read_text(encoding="utf-8")
        _selected = {line.strip() for line in text.splitlines() if line.strip()}
    return _selected


def _relative(path: pathlib.Path) -> str | None:
    try:
        return path.resolve().relative_to(pathlib.Path(os.environ[ROOT_VARIABLE])).as_posix()
    except ValueError:
        return None


def pytest_ignore_collect(collection_path: pathlib.Path, config):
    if LIST_VARIABLE not in os.environ:
        return None
    if collection_path.suffix != ".py" or collection_path.name in ("conftest.py", "__init__.py"):
        return None
    return None if _relative(collection_path) in _listed() else True


def pytest_collectreport(report):
    if LIST_VARIABLE in os.environ:
        _seen.add(report.nodeid.split("::", 1)[0])


def pytest_collection_finish(session):
    if LIST_VARIABLE not in os.environ:
        return
    missing = sorted(_listed() - _seen)
    if missing:
        raise pytest.UsageError("Stage 1 listed files that were never collected: " + ", ".join(missing))


def known_failures(path) -> dict[str, str]:
    """The ``node id | reason`` rows of a known-failure list (blank lines and ``#`` lines skipped)."""
    rows: dict[str, str] = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        nodeid, bar, reason = line.partition(" | ")
        if not bar or not reason.strip():
            raise pytest.UsageError(f"{path}: a known failure needs 'node id | reason': {line}")
        rows[nodeid.strip()] = reason.strip()
    return rows


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    path = os.environ.get(KNOWN_VARIABLE)
    if not path:
        return
    known = known_failures(path)
    marked = set()
    for item in items:
        reason = known.get(item.nodeid)
        if reason is not None:
            item.add_marker(pytest.mark.xfail(strict=True, reason="known on this platform: " + reason))
            marked.add(item.nodeid)
    missing = sorted(set(known) - marked)
    if missing:
        raise pytest.UsageError("the known-failure list names tests that were not collected: " + ", ".join(missing))
