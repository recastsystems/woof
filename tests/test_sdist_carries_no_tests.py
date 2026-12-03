"""The source distribution carries no test it cannot run.

Measured on the 3.0.8 candidate's sdist (30 Nov 2026): 3,304
``tests/test_*.py`` files and none of ``tests/conftest.py``, ``tests/data``,
``tests/fixtures`` or ``tools/battery``, so no test that does ``from conftest
import ...`` or imports ``tools.battery`` collected from the unpacked archive.
setuptools' default file set adds ``tests/test*.py`` on its own
(``sdist._add_defaults_optional``); nothing in MANIFEST.in asked for them.

The suite cannot ride along whole: tests/data is 763 MB beside an 88 MB sdist
and PyPI's 100,000,000 B per-file cap, so MANIFEST.in prunes ``tests`` and the
suite runs from a clone of the repository.  This measures the file list
setuptools builds, the optional defaults included, with MANIFEST.in applied.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
import tomllib

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"
MANIFEST = REPO_ROOT / "MANIFEST.in"

#: Imports a shipped file may not make, because the sdist does not carry them.
ABSENT_IMPORT = re.compile(
    r"^\s*(?:from\s+(?:conftest|tests|tools\.battery)\b|import\s+(?:conftest|tests|tools\.battery)\b)",
    re.MULTILINE)


def _sdist_files(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    if not (PYPROJECT.is_file() and MANIFEST.is_file() and (REPO_ROOT / "setup.py").is_file()):
        pytest.skip("the sdist shape gate needs the source tree")
    # In a source tree the measurement always runs.  It skipped wherever setuptools was missing (a
    # module-level importorskip), and the release dry run's test venv has none, so these tests and the
    # two in test_sdist_carries_named_docs.py, which import this helper, reported "2 skipped" over an
    # sdist nobody measured.  pyproject.toml declares setuptools as the build backend and in [dev].
    try:
        import setuptools
    except ImportError:
        pytest.fail("the sdist shape gate cannot measure the sdist: this environment lacks the build "
                    "backend pyproject.toml declares ([build-system] requires and the [dev] extra name "
                    "setuptools>=77); install it (pip install 'setuptools>=77') and rerun", pytrace=False)
    from setuptools.command.sdist import sdist
    from setuptools.config import expand
    from distutils.filelist import FileList

    with PYPROJECT.open("rb") as stream:
        project = tomllib.load(stream)
    config = project["tool"]["setuptools"]
    find = config["packages"]["find"]
    distribution = setuptools.dist.Distribution({
        "name": "woof",
        "version": project["project"]["version"],
        "packages": expand.find_packages(include=find.get("include", ["*"]),
                                         exclude=find.get("exclude", []),
                                         root_dir=str(REPO_ROOT)),
        "package_data": config["package-data"],
        "exclude_package_data": config.get("exclude-package-data", {}),
    })
    distribution.script_name = "setup.py"
    command = sdist(distribution)
    command.finalize_options()
    command.filelist = FileList()
    monkeypatch.chdir(REPO_ROOT)
    command._add_defaults_optional()   # the step that sweeps tests/test*.py
    command._add_defaults_python()
    command.read_template()
    return {name.replace(os.sep, "/") for name in command.filelist.files}


def test_the_sdist_carries_nothing_under_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = _sdist_files(monkeypatch)
    carried = sorted(name for name in listed if name.startswith("tests/"))
    assert not carried, (
        f"{len(carried)} file(s) under tests/ would ship in the sdist without the "
        "conftest, data and tools/battery they need, e.g.:\n  " + "\n  ".join(carried[:10]))
    # The measurement reaches the package itself: a prune one level too wide fails here.
    assert "woof/__init__.py" in listed and "woof/table_assets.py" in listed


def test_no_shipped_python_file_imports_what_the_sdist_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = _sdist_files(monkeypatch)
    offenders = []
    for name in sorted(listed):
        if not name.endswith(".py"):
            continue
        text = (REPO_ROOT / name).read_text(encoding="utf-8", errors="replace")
        match = ABSENT_IMPORT.search(text)
        if match:
            offenders.append(f"{name}: {match.group(0).strip()}")
    assert not offenders, (
        "shipped files import modules the sdist does not carry:\n  " + "\n  ".join(offenders[:20]))
