"""The environment switches a command reads: ``--fast``, and a word about a switch nothing reads.

THE BREAKAGE THIS PREVENTS (0.7.13): two swapped letters in the name of the speed switch ran the fast default without a
word, because a name no code reads is no error to the system; and that switch had no option on the command line.
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

PREFIXES = ("WOOF_HEX_", "GPUWM_FWD_")      # (WOOF) woof._env gives an earlier GPUWM_HEX_ name its WOOF_HEX_ twin
_NAME = re.compile(rb"(?:WOOF_HEX|GPUWM_HEX|GPUWM_FWD|WOOF_FWD)_[A-Z0-9_]+")

#: Read by this package's compiled programs and named in no Python file (crates/*).
READ_BY_PROGRAMS = (
    "GPUWM_HEX_HISTORY_DIRECT_EXTEND_MIB", "WOOF_HEX_HISTORY_DIRECT_MIN_KIB", "WOOF_HEX_HISTORY_DIRECT_WRITES",
    "GPUWM_HEX_NETCDF_CLASSIC_PREFIX", "GPUWM_HEX_POOL_DIRECT_READS", "GPUWM_HEX_POOL_FIELD_THREADS",
)

#: Set beside the switches once they were read, so the processes a run starts do not say the same again.
_CHECKED = "GPUWM_HEX_SWITCHES_CHECKED"


def known() -> frozenset[str]:
    """Every switch name the package's code holds. One that ends in ``_`` is prose about a group, not a switch."""

    found = set(READ_BY_PROGRAMS)
    for path in Path(__file__).resolve().parent.rglob("*.py"):
        found.update(name.decode() for name in _NAME.findall(path.read_bytes()))
    found |= {"WOOF_" + name[len("GPUWM_"):] for name in found if name.startswith("GPUWM_HEX_")}   # (WOOF) its own spelling
    return frozenset(name for name in found if not name.endswith("_"))


def unread(environ: Any = None) -> dict[str, str | None]:
    """``{name: the nearest switch there is}`` for each switch set in the environment that no code reads.

    The package is read only when the environment holds such a name at all (0.4 s for 570 files)."""

    env = os.environ if environ is None else environ
    mine = sorted(name for name in env if name.startswith(PREFIXES) and name != _CHECKED)
    if not mine or env.get(_CHECKED) == "1":
        return {}
    names = known()
    return {name: next(iter(difflib.get_close_matches(name, sorted(names), n=1, cutoff=0.8)), None)
            for name in mine if name not in names}


def say_unread(environ: Any = None) -> tuple[str, ...]:
    """One line on stderr for each switch that is set and that nothing reads."""

    env = os.environ if environ is None else environ
    lines = tuple(
        f"woof hex: {name} is set and no part of this release reads it"
        + (f"; did you mean {near}?" if near else "") for name, near in unread(env).items())
    for line in lines:
        print(line, file=sys.stderr, flush=True)
    if any(name.startswith(PREFIXES) for name in env):
        env[_CHECKED] = "1"
    return lines


#: The commands that run a forecast, each with ``--fast``.
FAST_COMMANDS = ("forecast", "global", "regional", "country", "zoom", "mesh-plan", "moving", "cycle", "ensemble", "s2s")


def add_fast_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fast", choices=("on", "off"), default=None,
        help="the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 "
             "(docs/fast-mode.md)")


def fast_word(argv: Sequence[str]) -> str | None:
    """The value of the last ``--fast`` on a command line, also inside ``--forecast-arg``; ``None`` without one."""

    value = None
    words = [str(word) for word in argv]
    for word, following in zip(words, [*words[1:], ""]):
        word = word.removeprefix("--forecast-arg=")
        if word == "--fast":
            value = following.removeprefix("--forecast-arg=")
        elif word.startswith("--fast="):
            value = word.partition("=")[2]
    return value


def apply_fast_option(argv: Sequence[str], environ: Any = None) -> str | None:
    """Set the environment to what ``--fast`` says, before any door reads it; the command line wins over the environment.

    ``off`` is ``WOOF_HEX_FAST_DEFAULT=0`` with no ``GPUWM_FWD_SPEED``. ``on`` takes away the words that would hold the
    default off, so the run is a plain run; a part switched off by its own name stays off."""

    from .turbo_controls import FAST_DEFAULT_MARK, GFS_V17_FAST_DEFAULT_MARK, _held_off

    value = fast_word(argv)
    if value not in ("on", "off"):
        return None                     # absent, or a word the parser refuses by name
    env = os.environ if environ is None else environ
    if value == "off":
        env[FAST_DEFAULT_MARK] = "0"
        env.pop("GPUWM_FWD_SPEED", None)
    else:
        for name in (FAST_DEFAULT_MARK, GFS_V17_FAST_DEFAULT_MARK, "GPUWM_FWD_SPEED"):
            if _held_off(env, name):
                env.pop(name)
    return value
