# SPDX-License-Identifier: Apache-2.0
"""The forecast command's own flags, typed directly on a command that runs a forecast.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): ``woof hex regional ... --physics-suite hrrrv5`` and ``woof hex global
... --dt 300`` stopped at "unrecognized arguments". The suite, the time step and the checkpoints of a region or a globe
were reachable only as ``--forecast-arg=--physics-suite=hrrrv5``, a flag inside a flag.

``regional``, ``global``, ``run-plan``, ``country``, ``mesh-plan``, ``cycle``, ``moving`` and ``ensemble`` hand their
``--forecast-arg`` list to the forecast. :func:`woof.hex.option_spellings.own_words` puts a forecast flag typed on one of
them into that list, checked as the forecast command checks it, so everything that reads the list (the plan, the card
price, the start's soil and boundary suite, the resume line) sees the same request either way.
"""
from __future__ import annotations

import argparse
from functools import lru_cache

#: The flags a composing command sets itself, from its own plan: its files, its times and its product stage. They are
#: not taken here, because a second value would leave the run and its plan disagreeing.
SET_BY_THE_COMMAND = frozenset({
    "--mesh", "--grid", "--static", "--init", "--init-source", "--lbc-dir", "--start-time", "--hours",
    "--history-every-minutes", "--out", "--scratch", "--receipt", "--case-label", "--repo", "--preflight", "--no-card",
    "--no-products", "--store", "--no-store", "--store-record-all", "--products-detached", "--no-products-detached",
    "--members", "--member-buffers", "--help", "-h"})

DIRECT_TITLE = "the forecast's own flags"
DIRECT_TEXT = (
    "Every flag of `woof hex forecast` that this command does not set itself is taken here as written, for example "
    "--physics-suite NAME (hrrrv5, gfs_v17, convection_permitting; `woof hex physics list`), --physics KEY=VALUE, "
    "--convection SCHEME, --dt SECONDS, --radiation-seconds S, --checkpoint-hours H[,H...], --restart-from FILE, "
    "--physics-namelist FILE. `woof hex forecast --help` describes each one.")
ARG_HELP = "one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME"


def add_forecast_arg(target, parser: argparse.ArgumentParser | None = None) -> None:
    """``--forecast-arg`` on ``target`` (a parser or one of its groups) and the note that the flags work directly."""
    target.add_argument("--forecast-arg", action="append", default=[], metavar="ARG", help=ARG_HELP)
    (parser if parser is not None else target).add_argument_group(DIRECT_TITLE, DIRECT_TEXT)


@lru_cache(maxsize=1)
def forecast_options() -> dict[str, argparse.Action]:
    """The forecast command's options a composing command takes: the word and its argparse action."""
    from .forecast_door import add_forecast_arguments

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_forecast_arguments(parser)
    return {word: action for word, action in parser._option_string_actions.items() if word not in SET_BY_THE_COMMAND}


def problem(word: str, action: argparse.Action, value: str | None) -> str | None:
    """Why the forecast command would not read ``value`` for ``word``, or None."""
    if action.nargs == 0:
        return None if value is None else f"argument {word}: takes no value"
    if value is None:
        return None if action.nargs == "?" else f"argument {word}: expected one argument"
    try:
        read = action.type(value) if action.type is not None else value
    except (argparse.ArgumentTypeError, TypeError, ValueError) as error:
        kind = getattr(action.type, "__name__", "value")
        said = str(error) if isinstance(error, argparse.ArgumentTypeError) else f"invalid {kind} value: {value!r}"
        return f"argument {word}: {said}"
    if action.choices is not None and read not in action.choices:
        return (f"argument {word}: invalid choice: {value!r} (choose from "
                + ", ".join(str(item) for item in action.choices) + ")")
    return None


__all__ = ["ARG_HELP", "DIRECT_TEXT", "SET_BY_THE_COMMAND", "add_forecast_arg", "forecast_options", "problem"]
