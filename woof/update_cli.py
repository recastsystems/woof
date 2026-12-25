"""``woof update``: the upgrade command for THIS environment, printed.

A reader who has a version and wants the next one reaches for ``woof
update`` before they reach for a README, and until now that gesture
answered ``invalid choice: 'update'`` -- an error message that says the
tool does not know the word, not that the upgrade is ``pip``.  A field
run on the shipped 1.5.0 wheel filed exactly that.

This command PRINTS and never executes.  Upgrading the interpreter's own
packages from inside a process that interpreter is running is how a
half-replaced install happens: pip would be rewriting files under the
running process's import path, and the failure mode is a traceback in a
module that no longer matches the one already imported.  So the whole
value here is discovery -- naming the distribution this install actually
came from, and the exact command for this interpreter -- and the reader
runs it from their shell, where it is safe.

The distribution is resolved, not assumed.  Two distributions publish
the ``woof`` package (the full wheel and the preprocessing-only one),
and :func:`woof.runtime_manifest.installed_distribution` already answers
"which one installed the code that is running" by locating the package
file that was actually imported.  Printing ``pip install --upgrade
recast-woof`` to somebody whose install came from the other distribution would
be an instruction that installs a second copy rather than upgrading the
one they have.

Downloaded assets are not part of the wheel and do not move when it is
replaced: the bridges and the physics tables are staged under the user
data directory precisely so an upgrade cannot delete them.  That is
stated here because the alternative -- a reader who assumes a 315 MiB
download has to be repeated -- costs the download.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path


def _preserved_asset_dirs() -> list[Path]:
    """User-level directories a wheel replacement does not touch.

    Resolved through the modules that own them rather than re-spelled
    here, so a staging location that moves moves in one place.  A home
    directory that cannot be resolved at all is not an error worth a
    nonzero exit on an informational command; the line is simply not
    printed.
    """

    directories: list[Path] = []
    try:
        from woof.bridges import legacy_bridge_dir

        # The shared root: every release's versioned directory sits in
        # it, and a pip upgrade touches none of them.
        directories.append(legacy_bridge_dir())
    except (ImportError, RuntimeError, OSError):  # pragma: no cover
        pass
    try:
        from woof.physics_compat import user_thompson_table_root

        directories.append(user_thompson_table_root())
    except (ImportError, RuntimeError, OSError):  # pragma: no cover
        pass
    return directories


def _is_windows() -> bool:
    """Whether the upgrade line is a PowerShell one.

    The tests force the platform here, never through the global ``os.name``:
    pathlib picks its path class from ``os.name``, so rewriting it makes every
    ``Path()`` in the process raise, pytest's own failure report included (the
    3.0.19 public CI's Windows CPU job died that way).
    """

    return os.name == "nt"


def upgrade_command(distribution: str, tool: str = "pip") -> str:
    """The upgrade line for THIS interpreter with ``tool``, pasteable as printed.

    ``sys.executable -m pip`` rather than a bare ``pip``: a machine with
    several interpreters has several ``pip`` entry points, and the one
    first on PATH is regularly not the one that owns the environment the
    reader just ran ``woof`` from.  Naming the interpreter removes the
    guess.  ``tool="uv"`` names the same interpreter to ``uv pip
    --python``: an environment uv made has no pip in it (``python -m pip``
    there says "No module named pip").

    On Windows the line is a PowerShell one: PowerShell reads a quoted
    path as a string, not a program, and refuses the ``-m`` after it, so
    the interpreter is run with the call operator ``&`` and quoted the
    PowerShell way (a single quote doubled).  ``uv`` is the program there,
    and the quoted interpreter is only its argument.
    """

    if _is_windows():
        interpreter = "'" + sys.executable.replace("'", "''") + "'"
    else:
        interpreter = shlex.quote(sys.executable)
    if tool == "uv":
        return (f"uv pip install --python {interpreter} --upgrade "
                f"{distribution}")
    if _is_windows():
        return f"& {interpreter} -m pip install --upgrade {distribution}"
    return f"{interpreter} -m pip install --upgrade {distribution}"


def recorded_installer(distribution) -> str | None:
    """The tool the distribution's ``INSTALLER`` record names, lower case.

    pip and uv each write their own name into ``<dist-info>/INSTALLER``
    when they install a distribution (the packaging spec's "Recording
    installed projects").  ``None`` when there is no record, it is empty,
    or the distribution cannot be read.
    """

    try:
        text = distribution.read_text("INSTALLER")
    except Exception:                                   # noqa: BLE001
        return None
    name = (text or "").strip().lower()
    return name or None


def _interpreter_has_pip() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("pip") is not None
    except (ImportError, ValueError):
        return False


def upgrade_tools(installer: str | None, *, has_pip: bool | None = None) -> tuple:
    """Which upgrade lines to print: one when the install says who made it, both otherwise.

    ``("uv",)`` when uv recorded the install; ``("pip",)`` when pip did and
    this interpreter still imports pip.  Anything else -- no record, another
    installer, or a pip record with pip since removed -- prints both lines
    rather than guess.  Breakage prevented: every install was told
    ``<venv>/bin/python3 -m pip``, which a uv environment does not have.
    """

    if installer == "uv":
        return ("uv",)
    if installer == "pip" and (_interpreter_has_pip() if has_pip is None
                               else has_pip):
        return ("pip",)
    return ("pip", "uv")


def upgrade_advice(distribution: str, installer: str | None, *,
                   has_pip: bool | None = None) -> str:
    """The commands :func:`upgrade_tools` picks, as one pasteable phrase."""

    tools = upgrade_tools(installer, has_pip=has_pip)
    if len(tools) == 1:
        return upgrade_command(distribution, tools[0])
    return (f"{upgrade_command(distribution, 'pip')} (pip), or "
            f"{upgrade_command(distribution, 'uv')} (an environment uv made, "
            "which has no pip)")


def update_report() -> list[str]:
    """The printed lines, as a list, so a test can read them.

    Built rather than printed so the composition is inspectable without
    capturing stdout, which is the same shape ``doctor`` uses for its
    own report.
    """

    from woof import __version__
    from woof.runtime_manifest import installed_distribution

    distribution = installed_distribution()
    lines: list[str] = []
    if distribution is None:
        # A source tree that was never installed.  There is no
        # distribution to upgrade and no version to compare against, so
        # saying "run pip install --upgrade recast-woof" would install a
        # SECOND copy beside the checkout that is running -- the exact
        # confusion this command exists to prevent.
        package_root = Path(__file__).resolve().parent
        lines.append(
            f"woof update: this woof is running from {package_root}, "
            "which no installed distribution provides.")
        lines.append(
            "  There is nothing for pip to upgrade here: update the "
            "source tree the way you obtained it.")
        lines.append(
            "  # `pip install --upgrade` would install a SECOND copy "
            "beside this one, not replace it.")
        return lines

    name = distribution.metadata["Name"]
    lines.append(f"woof update: {name} {__version__} is installed; "
                 "this command prints the upgrade and runs nothing.")
    tools = upgrade_tools(recorded_installer(distribution))
    short = {"pip": ("when the right pip is on PATH",
                     f"pip install --upgrade {name}"),
             "uv": ("inside the activated environment",
                    f"uv pip install --upgrade {name}")}
    for tool in tools:
        label = "upgrade:" if len(tools) == 1 else f"upgrade with {tool}:"
        lines.append(f"  {label} {upgrade_command(name, tool)}")
    for tool in tools:
        where, command = short[tool]
        lines.append(f"  # the short form, {where}:")
        lines.append(f"  #   {command}")
    lines.append(
        "  Run it from your shell, not from here: replacing a package's "
        "files under the process importing them is how a half-upgraded "
        "install happens.")
    preserved = _preserved_asset_dirs()
    if preserved:
        lines.append(
            "  Downloaded assets are NOT part of the wheel and survive "
            "the upgrade:")
        for directory in preserved:
            lines.append(f"    {directory}")
        lines.append(
            "  # `woof doctor` re-checks the whole estate afterwards; "
            "`woof setup` stages anything it names.")
    return lines


def update_main(args=None) -> int:
    """Print the report.  No network, no subprocess, no filesystem write."""

    for line in update_report():
        print(line)
    return 0


def register_cli(subparsers) -> None:
    parser = subparsers.add_parser(
        "update",
        help="print the exact upgrade command for this install (the "
             "distribution that provides it and the interpreter running "
             "it); prints only -- nothing is downloaded or replaced")
    parser.set_defaults(func=update_main)
    return parser


__all__ = ["recorded_installer", "register_cli", "update_main",
           "update_report", "upgrade_advice", "upgrade_command",
           "upgrade_tools"]
