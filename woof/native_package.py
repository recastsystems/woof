"""Where the prebuilt native programs of an installed ``woof`` are.

Through 3.0.19 the ``woof`` platform wheels carried them, in
``woof/libexec/bridges``.  From WOOF 1.2.12 they are the package
``recast_woof_native`` inside the distribution ``recast-woof-rda``, beside
WOOF-RDA (``woof_rda``).  ``woof`` pins it ``==`` and every ``pip install
recast-woof`` brings it; it asks for ``recast-woof`` of the same version in
turn, which pip and uv both resolve.

``recast-woof-rda`` has a wheel for each platform a build is published for and
one for every other system, which holds no program: that one keeps ``pip
install woof`` the same line everywhere, and the programs are then built
from source as before.

The directory is inside ``recast_woof_native`` and never inside ``woof``.  Two
distributions writing to one directory break on the first upgrade: pip
installs the new ``recast-woof-rda`` first and then removes the old ``woof``,
whose record names the same paths, and every program is gone.

A package of another version is not read.  Its programs run and answer, and
the Python that calls them was written against other ones.
"""

from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass
from pathlib import Path

#: Distribution and import name, spelled here for every reader in ``woof``.
NATIVE_DISTRIBUTION = "recast-woof-rda"
NATIVE_PACKAGE = "recast_woof_native"

#: The directory inside the package, and the record the staging tool writes.
NATIVE_SUBDIR = "bridges"
NATIVE_MANIFEST = "BUNDLE.json"

#: Where a source checkout stages the same directory before a wheel is built.
CHECKOUT_RELATIVE = (NATIVE_DISTRIBUTION, NATIVE_PACKAGE, NATIVE_SUBDIR)

_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class NativePackage:
    """The installed package as this ``woof`` sees it.

    ``directory`` is the directory its programs are read from.  With a
    ``problem`` it names a path that does not exist, so a ladder that lists
    what it searched says which version it wanted.
    """

    directory: Path
    required: str | None
    found: str | None
    problem: str | None


@functools.lru_cache(maxsize=None)
def _is_checkout(root: Path) -> bool:
    from woof.data_assets import _is_checkout_root

    return _is_checkout_root(root)


def checkout_bridge_dir(root: Path | None = None) -> Path:
    """The staging directory of a source checkout, whether it exists or not."""

    return (root or _ROOT).joinpath(*CHECKOUT_RELATIVE)


def _located() -> Path | None:
    """The installed package's directory, or None.

    A directory pip left behind with nothing but a ``__pycache__`` is found
    as a namespace, which has no origin, and is not the package.
    """

    import importlib.util

    try:
        spec = importlib.util.find_spec(NATIVE_PACKAGE)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).resolve().parent


@functools.lru_cache(maxsize=1)
def installed() -> NativePackage:
    """The installed ``recast-woof-rda``, held to the version ``woof`` pins."""

    from woof.data_assets import (_UNKNOWN_VERSION, _public_version,
                                   _required_version)

    required = _required_version(NATIVE_DISTRIBUTION)
    site = _ROOT
    absent = site / f"{NATIVE_PACKAGE}-{required}" / NATIVE_SUBDIR
    if required == _UNKNOWN_VERSION:
        return NativePackage(
            checkout_bridge_dir(), None, None,
            "this woof is a source tree nobody installed, so no "
            f"{NATIVE_DISTRIBUTION} version belongs to it")
    package = _located()
    if package is None:
        return NativePackage(absent, required, None,
                             f"{NATIVE_DISTRIBUTION} is not installed")
    try:
        found = (package / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        found = ""
    if not found:
        return NativePackage(absent, required, None,
                             f"{package} does not say which version it is")
    if _public_version(found) != required:
        return NativePackage(absent, required, found,
                             f"{NATIVE_DISTRIBUTION} {found} is installed")
    directory = package / NATIVE_SUBDIR
    if not (directory / NATIVE_MANIFEST).is_file():
        return NativePackage(
            directory, required, found,
            f"the installed {NATIVE_DISTRIBUTION} {found} is the one for "
            "systems without prebuilt programs")
    return NativePackage(directory, required, found, None)


def bridge_dir() -> Path:
    """The directory the prebuilt programs of this ``woof`` are read from.

    A checkout that staged its own build reads that; everything else reads
    the installed package.
    """

    staged = checkout_bridge_dir()
    if (staged / NATIVE_MANIFEST).is_file() and _is_checkout(_ROOT):
        return staged
    return installed().directory


def install_command(*, reinstall: bool = False) -> str:
    """The one pip line that puts the right package in place."""

    required = installed().required
    pin = "" if required is None else f"=={required}"
    again = "--force-reinstall --no-deps " if reinstall else ""
    return f"pip install {again}{NATIVE_DISTRIBUTION}{pin}"


def _pip_has_programs_for_this_system() -> bool:
    """Whether pip takes a wheel that holds programs here.

    The Linux one asks for glibc 2.28.  On an older one, or on musl, pip
    keeps taking the wheel without programs, and installing it again brings
    the reader back to the same refusal.
    """

    if not sys.platform.startswith("linux"):
        return True
    try:
        name, version = (os.confstr("CS_GNU_LIBC_VERSION") or "").split()
        major, minor = (int(part) for part in version.split(".")[:2])
    except (AttributeError, OSError, ValueError):
        return False
    return name == "glibc" and (major, minor) >= (2, 28)


def _answer(filename: str | None,
            artifact: str | None) -> tuple[str, bool] | None:
    """What is wrong with the package and whether pip must reinstall it.

    None where the package is not the answer: in a source tree, on a system
    pip has no programs for, for a program the package leaves to the first
    run that asks for it, and for one that is in its place.
    """

    from woof import bridge_assets

    platform = bridge_assets.host_platform()
    if platform is None:
        return None
    carried = {row.name: bridge_assets.artifact_filename(row, platform)
               for row in bridge_assets.wheel_artifacts()}
    if artifact is not None and artifact not in carried:
        return None
    if filename is None:
        filename = carried[artifact]
    elif filename not in carried.values():
        return None
    state = installed()
    if (state.required is None or _is_checkout(_ROOT)
            or not _pip_has_programs_for_this_system()):
        return None
    if state.problem is None:
        if (state.directory / filename).is_file():
            return None
        return (f"{NATIVE_DISTRIBUTION} {state.found} is installed and "
                f"{filename} is missing from it"), True
    return state.problem, (state.found is not None
                           and state.directory.parent.is_dir())


def remedy(filename: str, artifact: str | None = None) -> str | None:
    """Why ``filename`` is missing and the line that brings it, or None."""

    from woof import __version__

    answer = _answer(filename, artifact)
    if answer is None:
        return None
    cause, reinstall = answer
    state = installed()
    if state.problem is None:
        head = f"# {cause}.  This puts it back:"
    else:
        outcome = ("This line installs the one for\n# this system"
                   if reinstall else "This line fixes it")
        head = (f"# woof {__version__} reads its native programs from "
                f"{NATIVE_DISTRIBUTION} {state.required},\n"
                f"# and {cause}.  {outcome}:")
    return f"{head}\n  {install_command(reinstall=reinstall)}"


def stage_command(artifact: str) -> str:
    """The one command that brings ``artifact`` to this install.

    The pip line when the package is missing, of another version or short of
    the file, and ``woof fetch-bridges`` when the package is not the answer.
    Breakage it prevents: a refusal that says ``woof fetch-bridges`` to a
    reader whose ``recast-woof-rda`` is of another version, which repairs this
    run and leaves the install as it was.
    """

    answer = _answer(None, artifact)
    if answer is None:
        return "woof fetch-bridges"
    return install_command(reinstall=answer[1])


def stage_cause(artifact: str) -> str:
    """Why ``artifact`` is missing, as a sentence, or ``""``."""

    from woof import __version__

    answer = _answer(None, artifact)
    if answer is None:
        return ""
    return (f"woof {__version__} reads its native programs from "
            f"{NATIVE_DISTRIBUTION} {installed().required}, and {answer[0]}.")


__all__ = ["CHECKOUT_RELATIVE", "NATIVE_DISTRIBUTION", "NATIVE_MANIFEST",
           "NATIVE_PACKAGE", "NATIVE_SUBDIR", "NativePackage", "bridge_dir",
           "checkout_bridge_dir", "install_command", "installed", "remedy",
           "stage_cause", "stage_command"]
