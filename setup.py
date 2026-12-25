"""Source provenance and file selection of the engine's distribution.

Everything about this distribution is declared in ``pyproject.toml``.
This file handles what setuptools cannot express declaratively: stamping
the source commit, refusing a wheel whose native pins name nothing, and
keeping development and private files out of the wheel and the sdist.

The wheel is ``py3-none-any`` on every platform.  Through 3.0.19 two more
of it carried one platform's native programs each; those are the
``recast-woof-rda`` distribution now (``recast-woof-rda/setup.py``), which
``pyproject.toml`` pins ``==``.  At the old path the wheel holds the small
files of ``woof/native_forwarders.py``, for published packages that read it.
"""

from __future__ import annotations

import functools
import json
import os
import runpy
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _BuildPy
from setuptools.command.sdist import sdist as _Sdist

try:  # setuptools >= 70.1 vendors bdist_wheel; older trees use the wheel package
    from setuptools.command.bdist_wheel import bdist_wheel as _BdistWheel
except ImportError:  # pragma: no cover - older setuptools
    from wheel.bdist_wheel import bdist_wheel as _BdistWheel

_HERE = Path(__file__).resolve().parent


def _build_provenance(version: str) -> dict:
    """Stamp at build time; retain the stamp when a wheel comes from an sdist."""
    identity = dict(schema="gpuwm-build-provenance-v1", version=version,
                    commit="unknown")
    if (_HERE / ".git").exists():
        try:
            result = subprocess.run(
                ["git", "-C", str(_HERE), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True, timeout=10)
            commit = result.stdout.strip()
            if len(commit) == 40 and all(c in "0123456789abcdef" for c in commit):
                identity["commit"] = commit
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            stamp = json.loads((_HERE / "gpuwm-build-provenance.json").read_text())
            if (isinstance(stamp, dict)
                    and stamp.get("schema") == identity["schema"]
                    and stamp.get("version") == version):
                commit = stamp.get("commit")
                if (isinstance(commit, str) and len(commit) == 40
                        and all(c in "0123456789abcdef" for c in commit)):
                    identity["commit"] = commit
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return identity


#: The packaged bridge pins document of the tree being built.  Read
#: directly rather than through :mod:`woof.bridge_assets`, because
#: setup.py must not import the package it is packaging.
_PINS_PATH = _HERE / "woof" / "data" / "bridges" / "bridge-pins.json"

#: Explicit opt-in for building a wheel from an UNPINNED tree.  Dev and
#: test fixtures set it (their wheels never leave a temp directory); a
#: release must not, and a wheel built under it is unpublishable by
#: construction.
_UNPINNED_OK_ENV = "WOOF_ALLOW_UNPINNED_WHEEL"


def _refuse_unpinned_wheel() -> None:
    """No wheel is built while the packaged bridge pins pin nothing.

    The breakage this prevents happened, on the 2.5.0 candidate:
    ``tools/build_bridge_bundle.py pin`` was skipped before the wheel
    build, the wheel shipped ``release: null, platforms: {}``, and on a
    clean home ``pip install recast-woof && woof setup`` reported FAILED
    bridges -- no GRIB decoder, no NetCDF decoder, renderer
    ``rw_wrfbatch`` not built -- while every check on the builder's own
    box passed, because its bridges were staged long ago.  The pin step
    existed; nothing made skipping it fail.  This does.

    Only the two facts the skip erases are checked -- a named release
    and at least one pinned platform.  Deep validation belongs to
    ``woof.bridge_assets.parse_pins``, which the pin tool already runs
    on every document it writes.
    """

    if os.environ.get(_UNPINNED_OK_ENV) == "1":
        print(f"setup.py: WARNING: {_UNPINNED_OK_ENV}=1 -- building a "
              "wheel from an unpinned tree.  It must never be published: "
              "on a clean home `woof setup` cannot stage the bridges "
              "from it.", file=sys.stderr)
        return
    try:
        payload = json.loads(_PINS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"setup.py: REFUSED: the packaged bridge pins document "
            f"{_PINS_PATH.relative_to(_HERE)} is unreadable ({error}); a "
            "wheel built without it installs on a clean home as FAILED "
            "bridges.  Restore woof/data/bridges/bridge-pins.json, run "
            "tools/build_bridge_bundle.py pin, then build.")
    release = payload.get("release") if isinstance(payload, dict) else None
    platforms = payload.get("platforms") if isinstance(payload, dict) else None
    if release and isinstance(platforms, dict) and platforms:
        return
    raise SystemExit(
        "setup.py: REFUSED: woof/data/bridges/bridge-pins.json declares "
        "no release and no platforms, and a wheel built from an unpinned "
        "tree is the 2.5.0 release blocker verbatim: on a clean home, "
        "`pip install recast-woof && woof setup` reports FAILED bridges -- no "
        "GRIB decoder, no NetCDF decoder, renderer rw_wrfbatch not built "
        "-- while every check on the builder's own box passes because its "
        "bridges were staged long ago.  Run the pin step first:\n"
        "  python tools/build_bridge_bundle.py pin --release <tag> "
        "--source-rev <commit> --bundle <each bundle from `pack`>\n"
        "(RELEASE_CHECKLIST.md, 'Per-cut: the assets a wheel's pins point "
        f"at').  For a local dev/test wheel that will never be published, "
        f"set {_UNPINNED_OK_ENV}=1.")


#: ``woof/native_forwarders.py``, run by path: the build imports no woof.
_FORWARDERS = runpy.run_path(str(_HERE / "woof" / "native_forwarders.py"))


def _write_forwarders(package: Path, version: str) -> None:
    """woof's old program folder in the build tree: the forwarders and nothing else.

    A build tree left by 3.0.19 still holds that release's programs there,
    and packed they would run in place of recast-woof-rda's.
    """

    folder = package / _FORWARDERS["SUBDIR"]
    folder.mkdir(parents=True, exist_ok=True)
    files = _FORWARDERS["contents"](version)
    for stale in folder.iterdir():
        if stale.name not in files:
            stale.unlink()
    for name, data in files.items():
        (folder / name).write_bytes(data)
        (folder / name).chmod(0o755)


#: ``woof/own_folders.py``, run by path for its two names.
_OWN = runpy.run_path(str(_HERE / "woof" / "own_folders.py"))

#: What puts an install's own folders last on a fresh interpreter's path, so
#: the documented ``python -m tools.X`` lines start (one line, a folder
#: relative to the ``site-packages`` it lies in; ``site`` reads it).
OWN_PATH_FILE = "woof-own.pth"


def own_folders_into_package(build_lib: Path) -> None:
    """Move the built top-level folders into ``woof/_own`` and name them in a path file.

    THE BREAKAGE THIS PREVENTS: ``tools``, ``tilestream``, ``configs`` and
    ``mpas_cycle_bridge`` at the top of ``site-packages`` are also what
    WOOF's wheel writes there.  Installing WOOF beside woof replaced
    482 of woof's files, and uninstalling WOOF deleted 673 of them
    (``woof/own_folders.py``).

    ``docs/mpas-seam.md`` stays at the top, where published woof hex
    releases read it, and a copy goes with the rest.
    """

    own = build_lib / "woof" / _OWN["FOLDER"]
    if own.exists():
        shutil.rmtree(own)
    own.mkdir(parents=True)
    for name in _OWN["NAMES"]:
        if (build_lib / name).is_dir():
            shutil.move(str(build_lib / name), str(own / name))
    seam = build_lib / "docs" / "mpas-seam.md"
    if seam.is_file():
        (own / "docs").mkdir()
        shutil.copy2(seam, own / "docs" / seam.name)
    (build_lib / OWN_PATH_FILE).write_text(f"woof/{_OWN['FOLDER']}\n", encoding="ascii")


def _mark_forwarders_executable(wheel: Path) -> None:
    """A wheel packed on Windows records no execute bit; pip installs what the wheel records.

    The regular-file bit belongs to the mode: pip ignores a mode without it
    (``recast-woof-rda/setup.py``, ``_EXECUTABLE_MODE``).
    """

    prefix = f"woof/{_FORWARDERS['SUBDIR']}/"
    packed = wheel.with_suffix(".whl.part")
    with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            payload = source.read(info)
            if info.filename.startswith(prefix):
                info.external_attr = 0o100755 << 16
            target.writestr(info, payload)
    packed.replace(wheel)


class _EngineWheel(_BdistWheel):
    """The one wheel of the engine, for every platform."""

    def run(self) -> None:
        # Metadata and PEP 660 editable installs finalize bdist_wheel to
        # obtain tags; they do not build a distributable package.  Gate
        # the actual wheel build, before it copies any package bytes.
        _refuse_unpinned_wheel()
        super().run()
        if os.name == "nt":
            for _command, _version, path in self.distribution.dist_files:
                if path.endswith(".whl"):
                    _mark_forwarders_executable(Path(path))

    def write_wheelfile(self, wheelfile_base, *args, **kwargs):
        super().write_wheelfile(wheelfile_base, *args, **kwargs)
        stamp = _build_provenance(self.distribution.get_version())
        (Path(wheelfile_base) / "build-provenance.json").write_text(
            json.dumps(stamp, sort_keys=True) + "\n", encoding="utf-8")


class _SourceDistribution(_Sdist):
    def make_release_tree(self, base_dir, files):
        # The private files RELEASE-EXCLUDE.txt drops from the public tree
        # (see is_release_excluded below) stay out of a source archive too.
        files = [name for name in files if not is_release_excluded(name)]
        super().make_release_tree(base_dir, files)
        (Path(base_dir) / "gpuwm-build-provenance.json").write_text(
            json.dumps(_build_provenance(self.distribution.get_version()),
                       sort_keys=True) + "\n", encoding="utf-8")
        # As in the wheels: PyPI takes no file of 100,000,000 bytes or more. The tree keeps its plain files (a release tree
        # holds links to them, and only the link is replaced).
        pack_wheel_xz_data(Path(base_dir))


#: Module-name globs, per package, that are development material and never
#: reach a wheel: the pytest suites and the fault-injection probes that live
#: BESIDE tilestream's operational modules rather than under tests/.
#:
#: The breakage this prevents was measured on the 2.7.0 candidate: all
#: three woof wheels carried 42 ``tilestream/test_*.py`` suites (one of
#: them 136,872 B) and the six ``tilestream/skeptic_*.py`` probes at import
#: top level, because ``[tool.setuptools.packages.find] exclude`` matches
#: PACKAGES (``tilestream.skeptic*`` named a sub-package that does not
#: exist) and ``exclude-package-data`` matches data files, and neither can
#: name a MODULE.  ``build_py.find_package_modules`` is the one place a
#: module is selected for the wheel, so the filter lives there.  MANIFEST.in
#: carries the matching ``recursive-exclude`` for the sdist; both halves
#: are measured by tests/test_operational_package_excludes_probes.py.
DEVELOPMENT_MODULE_GLOBS: dict[str, tuple[str, ...]] = {
    "tilestream": ("test_*", "skeptic_*"),
}


def is_development_module(package: str, module: str) -> bool:
    """Is ``package.module`` development material that never ships?"""

    import fnmatch

    return any(fnmatch.fnmatchcase(module, pattern)
               for pattern in DEVELOPMENT_MODULE_GLOBS.get(package, ()))


#: Packages whose wheel payload is exactly their ``package-data``
#: declaration.  setuptools' ``include-package-data`` (on by default for a
#: pyproject build) also hands every sdist member that lives under a
#: declared package to the wheel, and ``docs`` is a declared package for one
#: file (``docs/mpas-seam.md``, see pyproject.toml).  MEASURED on the 2.9.2
#: candidate: when MANIFEST.in started shipping the public pages in the
#: source archive, the manylinux wheel grew from 3,161 to 3,287 members
#: (+1,850,932 compressed bytes, all ``docs/``) and tripped the cut's
#: 100,000,000-byte per-file limit.  The sdist keeps its pages; the wheel
#: keeps its declaration.  tests/test_mpas_seam_doc_is_packaged.py measures
#: it with a manifest contribution present.
DECLARATION_ONLY_DATA_PACKAGES: tuple[str, ...] = ("docs",)


@functools.lru_cache(maxsize=None)
def verify_oracle_trees() -> tuple[str, ...]:
    """``woof.data_assets.VERIFY_ORACLE_TREES``, read without importing woof."""

    import ast

    source = _HERE / "woof" / "data_assets.py"
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if (isinstance(node, ast.AnnAssign)
                and getattr(node.target, "id", None) == "VERIFY_ORACLE_TREES"):
            return tuple(ast.literal_eval(node.value))
    raise SystemExit("woof/data_assets.py declares no VERIFY_ORACLE_TREES")


def is_verify_oracle_file(path: str) -> bool:
    """Is ``path`` inside a verification-oracle tree the gpuwm-kernels companion ships?

    pyproject's exclude-package-data drops these trees from the wheel for
    files the ``woof`` package-data glob finds, but MANIFEST.in keeps them
    in the sdist, and a wheel built FROM that sdist sees them as manifest
    files of the PEP 420 namespace packages under woof/data (``namespaces =
    true``), where a ``woof`` key cannot reach.  Measured before this
    filter: the wheel built from the sdist carried all 713 oracle files
    again.  Filtering on the path covers every package they could land in.
    """

    posix = "/" + Path(path).as_posix().lstrip("/")
    return any(f"/woof/data/{tree}/" in posix for tree in verify_oracle_trees())


@functools.lru_cache(maxsize=None)
def wheel_xz_data() -> tuple[str, ...]:
    """``woof.packed_data.WHEEL_XZ_DATA``, read without importing woof."""

    import ast

    source = _HERE / "woof" / "packed_data.py"
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if (isinstance(node, ast.AnnAssign)
                and getattr(node.target, "id", None) == "WHEEL_XZ_DATA"):
            return tuple(ast.literal_eval(node.value))
    raise SystemExit("woof/packed_data.py declares no WHEEL_XZ_DATA")


def pack_wheel_xz_data(build_lib: Path) -> list[tuple[str, int, int]]:
    """Re-encode the :func:`wheel_xz_data` members of ``build_lib`` as ``<name>.xz``.

    The breakage this prevents (WOOF 1.1.6): the platform wheel built at
    105,480,112 bytes against PyPI's 100,000,000-byte per-file limit.  These
    four members deflate to 13.9 MB in a wheel and to 3.6 MB as xz; their
    readers (woof.packed_data) take either form.  The source archive carries
    them packed too; the tree and an editable install keep the plain files.
    Returns (path, plain bytes, xz bytes) per member re-encoded.
    """

    import lzma
    from concurrent.futures import ThreadPoolExecutor

    def one(relative: str):
        plain = build_lib / relative
        if not plain.is_file():
            return None
        raw = plain.read_bytes()
        packed = lzma.compress(raw, preset=9)
        if lzma.decompress(packed) != raw:
            raise SystemExit(f"{relative}: xz round trip differs; prevents shipping altered data")
        plain.with_name(plain.name + ".xz").write_bytes(packed)
        plain.unlink()
        return relative, len(raw), len(packed)

    with ThreadPoolExecutor(max_workers=len(wheel_xz_data()) or 1) as pool:
        return [row for row in pool.map(one, wheel_xz_data()) if row is not None]


#: The export's own list of what the public tree never holds.
#:
#: THE BREAKAGE THIS PREVENTS: a 3.0.3 candidate wheel built from the
#: development tree carried 45 files that RELEASE-EXCLUDE.txt keeps out of the
#: public tree: 44 configuration records whose paths name the build machine's
#: home directory, and one development script.  The export strips them, so a
#: wheel built from the public tree never held them, but ``configs =
#: ["**/*"]`` and the ``tools`` package swept them into a wheel built from
#: the development tree.  A file RELEASE-EXCLUDE.txt drops from the public
#: tree is now in no wheel or sdist built from any tree, and the candidate
#: seal refuses an artifact that still carries one.  A tree without the list
#: (an extracted sdist) has nothing to drop.
_RELEASE_EXCLUDE = _HERE / "RELEASE-EXCLUDE.txt"


@functools.lru_cache(maxsize=None)
def release_exclusions() -> tuple[str, ...]:
    """The rules of RELEASE-EXCLUDE.txt, as ``tools/release_exclusions.py`` reads them."""

    if not _RELEASE_EXCLUDE.is_file():
        return ()
    return tuple(line for raw in _RELEASE_EXCLUDE.read_text(encoding="utf-8").splitlines()
                 if (line := raw.strip()) and not line.startswith("#"))


def is_release_excluded(path) -> bool:
    """Is this tree file one the export drops from the public tree?

    The match is ``tools.release_exclusions.matches``: a literal path, or a
    trailing ``/**`` for a subtree.  ``path`` is relative to this tree (as
    setuptools hands it over) or absolute inside it.
    """

    rules = release_exclusions()
    if not rules:
        return False
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            candidate = candidate.resolve().relative_to(_HERE)
        except ValueError:
            return False
    rel = candidate.as_posix()
    for rule in rules:
        if rule.endswith("/**"):
            root = rule[:-3]
            if rel == root or rel.startswith(root + "/"):
                return True
        elif rel == rule:
            return True
    return False


class _OperationalBuildPy(_BuildPy):
    """Copies every module of a package into the wheel EXCEPT the probes and the private files."""

    def build_package_data(self) -> None:  # noqa: D102
        super().build_package_data()
        if getattr(self, "editable_mode", False):
            return  # an editable install reads the checkout's plain files
        for relative, plain, packed in pack_wheel_xz_data(Path(self.build_lib)):
            self.announce(f"packed {relative} as xz: {plain:,} -> {packed:,} B", level=2)
    def run(self) -> None:
        super().run()
        if not getattr(self, "editable_mode", False):
            _write_forwarders(Path(self.build_lib) / "woof", self.distribution.get_version())
            own_folders_into_package(Path(self.build_lib))

    def find_package_modules(self, package, package_dir):  # noqa: D102
        return [row for row in super().find_package_modules(package, package_dir)
                if not is_development_module(row[0], row[1])
                and not is_release_excluded(row[2])]

    def find_data_files(self, package, src_dir):  # noqa: D102
        return [path for path in self._declared_data_files(package, src_dir)
                if not is_verify_oracle_file(path) and not is_release_excluded(path)]

    def _declared_data_files(self, package, src_dir):
        if package not in DECLARATION_ONLY_DATA_PACKAGES:
            return super().find_data_files(package, src_dir)
        manifest = self.manifest_files
        self.manifest_files = {}
        try:
            return super().find_data_files(package, src_dir)
        finally:
            self.manifest_files = manifest


setup(cmdclass={"bdist_wheel": _EngineWheel, "sdist": _SourceDistribution,
                "build_py": _OperationalBuildPy})
