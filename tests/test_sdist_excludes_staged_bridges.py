"""A SOURCE archive never carries one platform's native programs.

On the 2.5.0 Linux shakeout ``python -m build`` after
``tools/stage_wheel_bridges.py --platform linux-x86_64`` swept 18 staged ELF
files into woof's source archive, 95,236,252 B up to 114,906,421 B.  The
programs are staged into ``recast-woof-rda`` now, so two things hold it:

* ``MANIFEST.in`` prunes ``recast-woof-rda`` from woof's source archive.
* ``recast-woof-rda/MANIFEST.in`` prunes the staged programs from its own source archive, which holds
  WOOF-RDA and the notices.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tomllib

import pytest

pytest.importorskip("setuptools")

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP = REPO_ROOT / "setup.py"
MANIFEST = REPO_ROOT / "MANIFEST.in"
PYPROJECT = REPO_ROOT / "pyproject.toml"
NATIVE = REPO_ROOT / "recast-woof-rda"

#: Where the staging tool puts the programs.  Spelled here rather than
#: imported so the test still means something if the package cannot be imported.
STAGED_PREFIX = "recast-woof-rda/recast_woof_native/bridges"


def _require_source_tree() -> None:
    if not (SETUP.is_file() and PYPROJECT.is_file() and NATIVE.is_dir()):
        pytest.skip("the source archive's shape needs the source tree")


def _pyproject() -> dict:
    with PYPROJECT.open("rb") as stream:
        return tomllib.load(stream)


def _declared_packages() -> list[str]:
    from setuptools.config import expand

    find = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    return expand.find_packages(
        include=find.get("include", ["*"]),
        exclude=find.get("exclude", []),
        root_dir=str(REPO_ROOT),
    )


@pytest.fixture()
def staged_tree(tmp_path) -> Path:
    """The real repository, with artifact-shaped bytes staged in it.

    Removed afterwards; a directory that already exists is somebody's staged
    build and is not touched.
    """

    _require_source_tree()
    staged = REPO_ROOT / STAGED_PREFIX
    if staged.exists():
        pytest.skip(f"{staged} already exists; this tree is really staged "
                    "and the fixture must not delete somebody's artifacts")
    staged.mkdir(parents=True)
    try:
        (staged / "BUNDLE.json").write_text(
            '{"schema": "gpuwm-wheel-bridge-bundle-v1", '
            '"platform": "linux-x86_64", "artifacts": []}\n',
            encoding="utf-8")
        (staged / "rw_wrfbatch").write_bytes(b"\x7fELF" + b"\x00" * 512)
        (staged / "libnetcdf_writer.so").write_bytes(b"\x7fELF" + b"\x00" * 512)
        yield staged
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def _sdist_file_list(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Every file setuptools would put in the archive, MANIFEST.in applied.

    ``_add_defaults_python`` folds ``package_data`` into the source archive and
    ``read_template`` is where ``MANIFEST.in`` takes files back out.  Running
    both reads the archive's membership without a full build.
    """

    import setuptools
    from setuptools.command.sdist import sdist

    from distutils.filelist import FileList

    config = _pyproject()["tool"]["setuptools"]
    distribution = setuptools.dist.Distribution({
        "name": "woof",
        "version": _pyproject()["project"]["version"],
        "packages": _declared_packages(),
        "package_data": config["package-data"],
        "exclude_package_data": config.get("exclude-package-data", {}),
    })
    distribution.script_name = "setup.py"
    command = sdist(distribution)
    command.finalize_options()
    command.filelist = FileList()
    monkeypatch.chdir(REPO_ROOT)
    command._add_defaults_python()
    # setuptools' version-control plugins offer every tracked file; a staged
    # program offered that way has to be pruned too.
    command.filelist.extend(
        str(path.relative_to(REPO_ROOT))
        for path in NATIVE.rglob("*") if path.is_file())
    command.read_template()
    return {name.replace(os.sep, "/") for name in command.filelist.files}


def test_the_source_archive_carries_nothing_of_the_native_package(
        staged_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listed = _sdist_file_list(monkeypatch)
    smuggled = sorted(name for name in listed
                      if name.startswith(("recast-woof-rda/", "recast_woof_native/")))
    assert not smuggled, (
        f"{len(smuggled)} file(s) of recast-woof-rda would ship inside woof's "
        "source archive:\n  " + "\n  ".join(smuggled))


def test_the_prune_does_not_take_the_rest_of_the_package_with_it(
        staged_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A prune written one directory too wide is silent until a cut."""

    listed = _sdist_file_list(monkeypatch)
    for needed in ("woof/__init__.py",
                   "woof/bridges.py",
                   "woof/native_package.py",
                   "woof/data/bridges/bridge-pins.json"):
        assert needed in listed, (
            f"{needed} would be absent from the source archive; the prune of "
            "recast-woof-rda is too wide")


def test_the_manifest_prunes_the_native_package() -> None:
    """The line itself, readable without setuptools."""

    _require_source_tree()
    directives = [
        line.split("#", 1)[0].strip()
        for line in MANIFEST.read_text(encoding="utf-8").splitlines()
    ]
    assert "prune recast-woof-rda" in directives, (
        "MANIFEST.in no longer prunes recast-woof-rda, so a source archive built "
        "from a staged tree carries that platform's native programs")


def test_the_native_packages_source_archive_holds_the_notices_and_no_program(tmp_path: Path) -> None:
    """Driven through the real recast-woof-rda/setup.py in a copy of its folder, with a program staged."""

    _require_source_tree()
    tree = tmp_path / "tree"
    shutil.copytree(REPO_ROOT / "licenses", tree / "licenses")
    (tree / "woof").mkdir()
    for name in ("LICENSE", "NOTICE", "woof/native_package.py"):
        shutil.copyfile(REPO_ROOT / name, tree / name)
    project = tree / "recast-woof-rda"
    shutil.copytree(NATIVE, project, ignore=shutil.ignore_patterns(
        "bridges", "build", "dist", "*.egg-info", "licenses", "__pycache__"))
    staged = project / "recast_woof_native" / "bridges"
    staged.mkdir()
    (staged / "rw_example").write_bytes(b"\x7fELF")
    completed = subprocess.run(
        [sys.executable, "setup.py", "sdist"], cwd=str(project),
        capture_output=True, text=True, errors="replace", timeout=900)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    archive, = project.glob("dist/*.tar.gz")
    with tarfile.open(archive) as handle:
        names = {name.split("/", 1)[1] for name in handle.getnames() if "/" in name}
    assert not [name for name in names if "bridges" in name.split("/")]
    assert {"setup.py", "NOTICE", "licenses/NOTICE", "recast_woof_native/VERSION", "woof_rda/VERSION"} <= names
