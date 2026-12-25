"""An installed woof keeps its tools, tilestream and configs to itself.

THE BREAKAGE THIS PREVENTS: through 3.0.19 the wheel wrote ``tools``,
``tilestream``, ``configs`` and ``mpas_cycle_bridge`` at the top of
``site-packages``, and so does WOOF's.  Installing WOOF beside woof
replaced 482 of woof's files with WOOF's, and uninstalling WOOF deleted 673
of them, after which woof could not check or size a domain.
"""

from __future__ import annotations

from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not (REPO_ROOT / "setup.py").is_file(),
                                reason="setup.py is not in this tree")


@pytest.fixture
def site(tmp_path, monkeypatch) -> Path:
    """``site-packages`` as setup.py builds it, with another package's folders beside it."""

    import setuptools
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    move = runpy.run_path(str(REPO_ROOT / "setup.py"), run_name="setup_under_test")["own_folders_into_package"]
    lib = tmp_path / "site-packages"
    (lib / "woof").mkdir(parents=True)
    # What a bare ``import woof`` reads (tests/test_provenance.py copies the same closure).
    for name in ("__init__.py", "_env.py", "own_folders.py", "own_program.py", "cupy_windows_warning.py", "numerics.py"):
        shutil.copy2(REPO_ROOT / "woof" / name, lib / "woof" / name)
    _folders(lib, "woof")
    (lib / "docs").mkdir()
    (lib / "docs/mpas-seam.md").write_text("seam")
    move(lib)
    assert not [name for name in ("tools", "tilestream", "configs", "mpas_cycle_bridge") if (lib / name).exists()]
    assert (lib / "docs/mpas-seam.md").is_file() and (lib / "woof/_own/docs/mpas-seam.md").is_file()
    return lib


def _folders(lib: Path, owner: str) -> None:
    for package in ("tools", "tilestream", "mpas_cycle_bridge"):
        (lib / package).mkdir()
        (lib / package / "__init__.py").write_text("")
        (lib / package / "mine.py").write_text(
            f"OWNER = {owner!r}\nif __name__ == '__main__':\n    import sys; print(OWNER, sys.argv[1:])\n")
    (lib / "configs").mkdir()
    (lib / "configs/case.toml").write_text(owner)


def _run(lib: Path, *arguments: str, cwd: Path | None = None) -> str:
    """A fresh interpreter whose only installed packages are ``lib``'s, path files read."""

    # site.addsitedir reads woof-own.pth exactly as an environment's own site-packages does.
    starter = f"import site; site.addsitedir({str(lib)!r}); import runpy, sys; "
    if arguments[0] == "-m":
        body = f"sys.argv = {list(arguments[1:])!r}; runpy.run_module({arguments[1]!r}, run_name='__main__', alter_sys=True)"
    else:
        body = arguments[0]
    done = subprocess.run([sys.executable, "-I", "-S", "-c", starter + body], capture_output=True, text=True,
                          cwd=cwd or lib.parent)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


WHO = ("import woof, tools.mine, tilestream.mine, mpas_cycle_bridge.mine; from woof import own_folders; "
       "print(tools.mine.OWNER, tilestream.mine.OWNER, mpas_cycle_bridge.mine.OWNER, "
       "own_folders.path('configs/case.toml').read_text())")


def test_another_package_with_the_same_folders_changes_nothing(site):
    assert _run(site, WHO) == "woof woof woof woof"
    _folders(site, "woof")  # installing WOOF 1.2.10 beside it
    assert _run(site, WHO) == "woof woof woof woof"
    for name in ("tools", "tilestream", "configs", "mpas_cycle_bridge"):  # and removing it again
        shutil.rmtree(site / name)
    assert _run(site, WHO) == "woof woof woof woof"


def test_the_path_file_is_not_the_one_gpuwm_installs(site):
    """gpuwm 3.1 installs ``gpuwm-own.pth``. Under one name the package installed last pointed the file at its own
    folder, and uninstalling either took ``python -m tools.X`` from the other."""

    assert [entry.name for entry in site.glob("*.pth")] == ["woof-own.pth"]
    assert (site / "woof-own.pth").read_text() == "woof/_own\n"


def test_the_other_package_still_reads_its_own(site):
    _folders(site, "woof")
    assert _run(site, "import tools.mine; print(tools.mine.OWNER)") == "woof"


def test_a_program_started_by_gpuwm_is_gpuwms(site):
    _folders(site, "woof")
    assert _run(site, "-m", "woof.own_program", "tools.mine", "--flag", "3") == "woof ['--flag', '3']"


def test_no_console_script_names_a_moved_folder_directly():
    """A console script ``tools.X:main`` imports ``tools`` before woof, so beside another package's
    ``tools`` in ``site-packages`` (WOOF 1.2.10) it would start that package's program."""

    import tomllib

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    named = {name: target for table in ("scripts", "gui-scripts") for name, target in project.get(table, {}).items()
             if target.split(":")[0].split(".")[0] in ("tools", "tilestream", "configs", "mpas_cycle_bridge")}
    assert not named, named


def test_a_console_script_through_gpuwm_runs_gpuwms_copy(site):
    _folders(site, "woof")
    (site / "woof/_own/tools/carried_physics_channel.py").write_text("def main():\n    print('woof channel')\n")
    (site / "tools/carried_physics_channel.py").write_text("def main():\n    print('woof channel')\n")
    assert _run(site, "from woof.own_program import carried_channel; carried_channel()") == "woof channel"


def test_the_documented_module_lines_start_from_an_install(site):
    assert _run(site, "-m", "tools.mine", "a") == "woof ['a']"


def test_a_readers_own_tools_folder_still_wins_for_the_reader(site, tmp_path):
    mine = tmp_path / "work"
    mine.mkdir()
    _folders(mine, "reader")
    assert _run(site, f"sys.path.insert(0, {str(mine)!r}); import woof, tools.mine; print(tools.mine.OWNER)") == "reader"


def test_a_checkout_reads_the_folders_beside_the_package():
    from woof import own_folders
    assert own_folders.root() == REPO_ROOT
    assert own_folders.path("configs/gfs_12km_quickstart.toml").is_file()
    assert own_folders.path("woof/__init__.py") == REPO_ROOT / "woof/__init__.py"


def test_a_tool_that_climbs_out_of_the_package_finds_its_neighbours_beside_it():
    """A tool that takes REPO up to ``site-packages`` when it runs from ``woof/_own`` (so the woof files it reads
    are found) cannot reach another tool as ``REPO / "tools"``: an install has no such folder.  The HRRR benchmark
    started its bridge seal that way, and every HRRR start of an installed wheel stopped at the seal."""

    import re

    climbs = re.compile(r'(REPO|parent)\.name == "_own"')
    wrong = {path.name: re.findall(r'REPO\s*/\s*"tools"', text)
             for path in sorted((REPO_ROOT / "tools").glob("*.py"))
             if climbs.search(text := path.read_text(encoding="utf-8"))}
    assert not {name: hits for name, hits in wrong.items() if hits}
    assert "seal_hrrr_native_bridge.py" in (REPO_ROOT / "tools/hrrr_single_domain_benchmark.py").read_text(encoding="utf-8")
    assert (REPO_ROOT / "tools/seal_hrrr_native_bridge.py").is_file()
