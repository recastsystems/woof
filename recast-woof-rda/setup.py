"""Build hook of recast-woof-rda: the platform tag, the execute bits, the terms.

* ``recast_woof_native/bridges`` absent -> the wheel holds no program and is
  ``py3-none-any``.  pip resolves it on a system no build is published for
  (macOS, aarch64, musl), where every Rust door of woof refuses by name
  with the build-from-source command.
* ``recast_woof_native/bridges`` present -> the wheel carries native code for one
  platform and is tagged for it (``py3-none-win_amd64``,
  ``py3-none-manylinux_2_28_x86_64``).  The platform comes from the staged
  ``BUNDLE.json``, never from the machine running the build, so a
  cross-staged bundle cannot be tagged as the builder's own platform.

The ABI tag stays ``none`` and the Python tag ``py3``: the artifacts are
executables and cdylibs launched or ``ctypes``-loaded by path.  They link no
libpython, and a ``cp313`` tag would multiply the release by every Python.

``tools/stage_wheel_bridges.py`` creates that directory.  The source archive
builds the wheel without programs: their sources are the Rust workspaces of
the repository, which woof's own source archive carries.
"""

from __future__ import annotations

import functools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.dist import Distribution

try:  # setuptools >= 70.1 vendors bdist_wheel; older trees use the wheel package
    from setuptools.command.bdist_wheel import bdist_wheel as _BdistWheel
except ImportError:  # pragma: no cover - older setuptools
    from wheel.bdist_wheel import bdist_wheel as _BdistWheel

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_STAGED = _HERE / "recast_woof_native" / "bridges"
_MANIFEST = _STAGED / "BUNDLE.json"

#: Builds a development or measurement wheel that is never published.
_UNPINNED_OK_ENV = "WOOF_ALLOW_UNPINNED_WHEEL"


def _copy_terms() -> None:
    """licenses/ of the repository and its NOTICE (as licenses/NOTICE), beside this file.

    ``license-files`` cannot name a path above the project, and a second
    tracked copy drifts: the kernel companions' copies had.  They are
    ignored by git here.  A source archive holds them already.
    """

    wanted = {path.relative_to(_REPO): path for path in (_REPO / "licenses").rglob("*")
              if path.is_file()}
    wanted[Path("licenses/NOTICE")] = _REPO / "NOTICE"
    for relative, source in sorted(wanted.items()):
        target, data = _HERE / relative, source.read_bytes()
        if not target.is_file() or target.read_bytes() != data:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    for path in list((_HERE / "licenses").rglob("*")):
        if path.is_file() and path.relative_to(_HERE) not in wanted:
            path.unlink()


def _build_provenance(version: str) -> dict:
    """The commit this wheel was built from."""
    identity = dict(schema="gpuwm-build-provenance-v1", version=version,
                    commit="unknown")
    if (_REPO / ".git").exists():
        try:
            result = subprocess.run(
                ["git", "-C", str(_REPO), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True, timeout=10)
            commit = result.stdout.strip()
            if len(commit) == 40 and all(c in "0123456789abcdef" for c in commit):
                identity["commit"] = commit
        except (OSError, subprocess.SubprocessError):
            pass
    return identity


#: Platform key (woof's spelling) -> the wheel platform tag it installs on.
#:
#: manylinux_2_28 rather than a plain ``linux_x86_64``: PyPI rejects the
#: bare tag outright. The Linux release build and all native probes run
#: inside the pinned manylinux_2_28 image, with a checked symbol/dependency
#: policy; the Ubuntu host's newer libc is not the payload's baseline.
PLATFORM_TAGS = {
    "win-x86_64": "win_amd64",
    "linux-x86_64": "manylinux_2_28_x86_64",
}

#: The glibc the Linux tag promises, and the reading that checks the staged
#: bytes keep that promise.  The linker writes each version requirement's
#: name (``GLIBC_2.34`` and the like) into the file, so the newest one any
#: staged ELF names is the oldest glibc that can load every artifact.
_LINUX_POLICY_GLIBC = (2, 28)
_GLIBC_VERSION = re.compile(rb"GLIBC_(\d+)\.(\d+)")
_ELF_MAGIC = b"\x7fELF"


@functools.lru_cache(maxsize=None)
def _staged_glibc_floor(staged: Path = _STAGED) -> tuple[tuple[int, int], str] | None:
    """``((major, minor), artifact)``: the newest glibc a staged ELF needs, or None."""

    newest = None
    for path in sorted(staged.rglob("*")):
        if not path.is_file():
            continue
        with path.open("rb") as handle:
            if handle.read(4) != _ELF_MAGIC:
                continue
        found = [(int(a), int(b)) for a, b in _GLIBC_VERSION.findall(path.read_bytes())]
        if found and (newest is None or max(found) > newest[0]):
            newest = (max(found), path.relative_to(staged).as_posix())
    return newest


def _platform_tag(platform: str) -> str:
    """The wheel platform tag for the staged bytes, read from the bytes.

    The breakage this prevents (2.9.4 cut, 2026-10-22): the battery's
    measurement wheel was built from bridges compiled on an Ubuntu glibc
    2.43 host and still tagged ``manylinux_2_28_x86_64``, because the tag
    came from ``PLATFORM_TAGS`` alone.  pip installed it on the woof hex
    CI runner (Ubuntu 24.04, glibc 2.39) and 398 tests failed with
    ``version `GLIBC_2.43' not found`` (rw_mpas_hostprep, rw_mpas_static,
    rw_wrfbatch).  A Linux wheel whose artifacts need a newer glibc than
    the policy is now tagged with the glibc they need, so pip refuses it
    where it cannot load; :func:`_refuse_off_policy_wheel` refuses to build
    such a wheel at all outside a development build.
    """

    tag = PLATFORM_TAGS[platform]
    if platform != "linux-x86_64":
        return tag
    floor = _staged_glibc_floor()
    if floor is None or floor[0] <= _LINUX_POLICY_GLIBC:
        return tag
    (major, minor), _artifact = floor
    return f"manylinux_{major}_{minor}_x86_64"


def _refuse_off_policy_wheel(platform: str) -> None:
    """No release wheel carries Linux artifacts newer than the manylinux_2_28 policy.

    The release builds the Linux bridges inside the pinned manylinux_2_28
    image (``tools/build_linux_release_bridges.py``, the cut's native stage),
    where nothing can bind a newer symbol.  Bridges built on the host bind
    its glibc (2.43 on the Ubuntu nodes: ``atan2f``, ``acosf``, ``libm``), and
    a wheel of them installs on RHEL 8/9 and Ubuntu 22.04/24.04 as helpers
    that cannot start.  A development or measurement wheel
    (``WOOF_ALLOW_UNPINNED_WHEEL=1``, never published) is built, tagged with
    the glibc its bytes need.
    """

    tag = _platform_tag(platform)
    if tag == PLATFORM_TAGS[platform]:
        return
    (major, minor), artifact = _staged_glibc_floor()
    if os.environ.get(_UNPINNED_OK_ENV) == "1":
        print(f"setup.py: WARNING: recast_woof_native/bridges/{artifact} needs glibc "
              f"{major}.{minor}, newer than the {PLATFORM_TAGS[platform]} policy; this "
              f"development wheel is tagged {tag}, so pip installs it only where it loads.",
              file=sys.stderr)
        return
    raise SystemExit(
        f"setup.py: REFUSED: recast_woof_native/bridges/{artifact} needs glibc "
        f"{major}.{minor}, newer than the {PLATFORM_TAGS[platform]} policy the "
        "release promises: these bridges were built on a host, not in the pinned "
        "manylinux_2_28 image, and on any host older than glibc "
        f"{major}.{minor} every door that starts one fails with \"version "
        f"`GLIBC_{major}.{minor}' not found\".  Build the Linux bridges with "
        "tools/build_linux_release_bridges.py (the cut's native stage), stage "
        "them, then build.")


def _staged_platform() -> str | None:
    """The platform the staged artifacts are for, or None if none staged."""

    if not _MANIFEST.is_file():
        return None
    try:
        manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"{_MANIFEST} is unreadable ({error}); a staged bridge directory "
            "with no manifest cannot be tagged, because nothing says which "
            "platform its bytes are for.  Re-run tools/stage_wheel_bridges.py "
            "or pass --clean to build the pure wheel.") from None
    platform = manifest.get("platform")
    if platform not in PLATFORM_TAGS:
        raise SystemExit(
            f"{_MANIFEST} names platform {platform!r}, which has no wheel tag "
            f"in setup.py PLATFORM_TAGS; known: {sorted(PLATFORM_TAGS)}")
    return platform


class _BinaryDistribution(Distribution):
    """Declares the distribution impure when it carries staged artifacts."""

    def has_ext_modules(self) -> bool:  # noqa: D102 - setuptools protocol
        return _staged_platform() is not None

    def is_pure(self) -> bool:  # noqa: D102 - setuptools protocol
        return _staged_platform() is None


#: Unix mode the staged executables and shared libraries must carry
#: inside the wheel.
#:
#: The regular-file type bit (``stat.S_IFREG``, 0o100000) is part of the
#: constant, not decoration.  A zip's ``external_attr`` high half is a
#: WHOLE ``st_mode``, type bits included, and pip's installer tests it as
#: one -- ``pip._internal.utils.unpacking.zip_item_is_executable`` is
#: ``mode and stat.S_ISREG(mode) and mode & 0o111`` -- so a bare 0o755
#: fails ``S_ISREG`` and pip drops the execute bits it was asked to keep.
#: Measured on the published 2.7.4 manylinux wheel: ``pip install`` wrote
#: the bridge binaries 0644 and the first door to reach one refused by
#: name with rc 2, while ``uv``, which does not apply that predicate,
#: installed the same wheel 0775 and never showed it.
#: ``tools/build_bridge_bundle.py`` already writes ``0o100755 << 16``,
#: which is why the standalone bundles were unaffected and only the wheel
#: carried the defect.  tests/test_wheel_bridge_staging.py holds both
#: constants against pip's own predicate.
_EXECUTABLE_MODE = 0o100755
_DEFAULT_MODE = 0o100644

#: Archive prefix of the staged artifacts, as it appears in the wheel.
_STAGED_PREFIX = "recast_woof_native/bridges/"

#: Deflate level of the platform wheel's rewrite.  9 rather than zlib's
#: default 6 is 0.77 MB on the Linux wheel, measured at 2.8.9, against
#: the 100,000,000-byte per-file limit both platform wheels were over.
_WHEEL_DEFLATE_LEVEL = 9


def _force_executable_bits(wheel_path: Path) -> int:
    """Stamp 0755 on every staged artifact inside a built wheel.

    A wheel records each member's unix mode in the zip's
    ``external_attr``, and ``bdist_wheel`` copies it from the file on
    disk.  On Windows there is no executable bit to copy, so a
    manylinux wheel cross-built there ships its binaries 0644 -- present,
    correct, and unrunnable.  Measured, not theorised: installing that
    wheel into a clean venv on a real Linux userland put all eleven
    artifacts in place and then died with ``PermissionError: [Errno 13]
    Permission denied`` on the first one executed.

    Forcing it here rather than trusting the build host is deliberate.
    The mode is a property of what the file IS -- a program -- not of
    the machine that packed it, and a release must not depend on having
    been assembled on a platform that happens to preserve it.

    Rewrites the archive, which RECORD tolerates: RECORD hashes member
    CONTENT, and no content changes.  The rewrite is also where the
    platform wheel's deflate level is set (:data:`_WHEEL_DEFLATE_LEVEL`).
    The level is given to ``writestr`` because a member written from a
    ``ZipInfo`` ignores the level the archive was opened with.
    """

    import shutil
    import tempfile
    import zipfile

    stamped = 0
    with tempfile.TemporaryDirectory() as work:
        rebuilt = Path(work) / wheel_path.name
        with zipfile.ZipFile(wheel_path) as source:
            # Level 9 keeps the platform wheel under the 100,000,000-byte per-file limit.
            with zipfile.ZipFile(rebuilt, "w", zipfile.ZIP_DEFLATED,
                                 compresslevel=_WHEEL_DEFLATE_LEVEL) as target:
                for info in source.infolist():
                    payload = source.read(info.filename)
                    updated = zipfile.ZipInfo(info.filename, info.date_time)
                    updated.compress_type = info.compress_type
                    updated.external_attr = info.external_attr
                    if (info.filename.startswith(_STAGED_PREFIX)
                            and not info.filename.endswith("/")
                            and not info.filename.endswith("BUNDLE.json")):
                        updated.external_attr = (_EXECUTABLE_MODE << 16)
                        stamped += 1
                    elif not info.external_attr >> 16:
                        updated.external_attr = (_DEFAULT_MODE << 16)
                    target.writestr(updated, payload,
                                    compresslevel=_WHEEL_DEFLATE_LEVEL)
        shutil.move(str(rebuilt), str(wheel_path))
    return stamped


class _PlatformWheel(_BdistWheel):
    """Tags the wheel ``py3-none-<platform>`` when artifacts are staged."""

    def finalize_options(self) -> None:
        platform = _staged_platform()
        if platform is not None:
            self.plat_name = _platform_tag(platform)
            self.plat_name_supplied = True
        super().finalize_options()
        self.root_is_pure = platform is None

    def get_tag(self) -> tuple[str, str, str]:
        python_tag, abi_tag, plat_tag = super().get_tag()
        if _staged_platform() is None:
            return python_tag, abi_tag, plat_tag
        # Keep py3/none: these are subprocess binaries and ctypes cdylibs,
        # not CPython extension modules.  See the module docstring.
        return "py3", "none", plat_tag

    def run(self) -> None:
        if _staged_platform() is not None:
            _refuse_off_policy_wheel(_staged_platform())
        super().run()
        if _staged_platform() is None:
            return
        for _command, _version, path in self.distribution.dist_files:
            wheel_path = Path(path)
            if wheel_path.suffix != ".whl":
                continue
            stamped = _force_executable_bits(wheel_path)
            self.announce(
                f"stamped 0{_EXECUTABLE_MODE & 0o7777:o} on {stamped} staged "
                f"artifact(s) in {wheel_path.name}", level=2)

    def write_wheelfile(self, wheelfile_base, *args, **kwargs):
        super().write_wheelfile(wheelfile_base, *args, **kwargs)
        stamp = _build_provenance(self.distribution.get_version())
        (Path(wheelfile_base) / "build-provenance.json").write_text(
            json.dumps(stamp, sort_keys=True) + "\n", encoding="utf-8")


if (_REPO / "woof" / "native_package.py").is_file() and (_REPO / "licenses").is_dir():
    _copy_terms()
elif not (_HERE / "licenses" / "NOTICE").is_file():
    raise SystemExit("recast-woof-rda is built from the woof repository or from its own source archive; "
                     f"{_HERE} is neither: licenses/ is missing")
setup(distclass=_BinaryDistribution, cmdclass={"bdist_wheel": _PlatformWheel})
