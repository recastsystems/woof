"""One choice, any command's word for it: the folder a run writes, the place, the grid spacing and the analysis an
ensemble is recentred on.

THE BREAKAGE THIS PREVENTS: ``regional`` takes ``--work-dir``, ``mesh-plan`` ``--out-dir``, ``moving prepare``
``--casedir`` and ``products`` ``--out``; a place is ``--point LAT,LON``, ``--at LAT,LON``, ``--lat --lon`` or
``--center-lat --center-lon``; a spacing is ``--fine-dx-m``, ``--fine-km``, ``--dx-km`` or ``--resolution-km``. A line
carried from one command to the next stopped at "unrecognized arguments". Each command keeps the words its ``--help``
prints and also reads the others': :func:`own_words` puts an argument vector into the command's own before argparse
reads it. A word the command owns, or a prefix argparse resolves to one of its options, is never touched. A command
that runs a forecast (it has ``--forecast-arg``) also takes the forecast command's own flags as written: they go into
that list (woof.hex.forecast_flags).
"""
from __future__ import annotations

import argparse
from typing import Sequence

#: The folder (or the one file) a command writes.
FOLDER = ("--work-dir", "--out-dir", "--casedir", "--out", "--output")
#: A place: one ``LAT,LON`` word, or a latitude and a longitude word.
PLACE = ("--point", "--at")
PLACE_PAIRS = (("--lat", "--lon"), ("--center-lat", "--center-lon"))
#: A grid spacing, and the metres in one unit of each word.
SPACING_M = {"--fine-dx-m": 1.0, "--fine-km": 1000.0, "--dx-km": 1000.0, "--resolution-km": 1000.0}
#: The analysis an ensemble is recentred on (only on a command that recentres: it has ``--recenter-humidity``).
ANALYSIS = ("--recenter-on", "--analysis")


def leaf(parser: argparse.ArgumentParser, argv: Sequence[str]) -> argparse.ArgumentParser:
    """The parser of the command ``argv`` names (``moving case`` is two words deep)."""
    for token in argv:
        action = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
        if action is None or token not in action.choices:
            break
        parser = action.choices[token]
    return parser


def _renames(owned) -> dict[str, str]:
    """Another command's word: this command's word, for the words that mean the same thing in the same unit."""
    names: dict[str, str] = {}
    folder = [word for word in FOLDER if word in owned]
    if len(folder) == 1:
        names.update((word, folder[0]) for word in FOLDER if word != folder[0])
    elif "--out-dir" in folder and "--work-dir" not in folder:
        names["--work-dir"] = "--out-dir"           # mesh-plan: --out is the plan, --out-dir the run
    place = [word for word in PLACE if word in owned]
    if len(place) == 1:
        names.update((word, place[0]) for word in PLACE if word != place[0])
    if "--recenter-humidity" in owned:
        analysis = [word for word in ANALYSIS if word in owned]
        if len(analysis) == 1:
            names.update((word, analysis[0]) for word in ANALYSIS if word != analysis[0])
    return names


def _numbers(text: str, count: int) -> list[str] | None:
    parts = [part.strip() for part in str(text).split(",")]
    try:
        [float(part) for part in parts]
    except ValueError:
        return None
    return parts if len(parts) == count else None


def own_words(parser: argparse.ArgumentParser, argv: Sequence[str]) -> list[str]:
    """``argv`` in the words of the command it names. Nothing changes for a line already in them, and a value that does
    not read as a place or a number is left for argparse to refuse as it was typed."""
    argv = [str(token) for token in argv]
    command = leaf(parser, argv)
    owned = command._option_string_actions
    if any(action.nargs == argparse.REMAINDER for action in command._actions):
        return argv                                 # the rest of the line is another program's
    renames = _renames(owned)
    single = next((word for word in PLACE if word in owned), None)
    pair = next((words for words in PLACE_PAIRS if all(word in owned for word in words)), None)
    spacing = [word for word in SPACING_M if word in owned]

    def foreign(word: str) -> bool:
        return word not in owned and len(command._get_option_tuples(word)) != 1

    # A command that runs a forecast takes the forecast's own flags as they are (woof.hex.forecast_flags).
    runs_a_forecast = "--forecast-arg" in owned
    out: list[str] = []
    halves: dict[str, str] = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            return out + argv[index:]
        word, joined, value = token.partition("=")
        index += 1
        if runs_a_forecast and word.startswith("--") and word not in owned and word not in renames:
            from .forecast_flags import forecast_options, problem
            action = forecast_options().get(word)
            if action is not None:
                given = value if joined else None
                if given is None and action.nargs != 0 and index < len(argv) and not argv[index].startswith("--"):
                    given = argv[index]
                    index += 1
                wrong = problem(word, action, given)
                if wrong:
                    command.error(wrong)
                out.append(f"--forecast-arg={word}" + ("" if given is None else f"={given}"))
                continue
        if not word.startswith("--") or not foreign(word):
            out.append(token)
            continue
        if not joined and index < len(argv):
            value = argv[index]
        used = 0 if joined else 1
        if word in renames:
            out.append(f"{renames[word]}={value}" if joined else renames[word])
            continue
        if word in SPACING_M and len(spacing) == 1 and _numbers(value, 1):
            metres = float(value) * SPACING_M[word]
            out.append(f"{spacing[0]}={metres / SPACING_M[spacing[0]]:.10g}")
            index += used
            continue
        if word in PLACE and single is None and pair is not None and (parts := _numbers(value, 2)):
            out += [f"{flag}={part}" for flag, part in zip(pair, parts)]
            index += used
            continue
        given = next((words for words in PLACE_PAIRS if word in words), None)
        if given and (single or pair) and _numbers(value, 1):
            if pair is not None:
                out.append(f"{pair[given.index(word)]}={value}")
                index += used
                continue
            other = given[1 - given.index(word)]
            if any(item.partition("=")[0] == other for item in argv):
                halves[word] = value
                if other in halves:
                    out.append(f"{single}={halves[given[0]]},{halves[given[1]]}")
                index += used
                continue
        out.append(token)
    return out


__all__ = ["leaf", "own_words"]
