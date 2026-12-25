"""What ``woof hex --help`` and the ``--help`` of the three largest commands print first.

THE BREAKAGE THIS PREVENTS: ``woof hex --help`` listed 57 commands in one block, and ``forecast --help`` was 820 lines,
so a new user could not find the command, or the option, that starts a forecast. The first page has the everyday commands
with one line each and every other command by what it is for; ``COMMAND --help-all`` prints a command's every option.
tests/test_help_pages.py holds these tables to the commands and options that exist.
"""
from __future__ import annotations

import argparse
import textwrap

WIDTH = 100

#: The commands of a first week, in the order they are met.
EVERYDAY_COMMANDS = (
    ("doctor", "check this machine: ready or not, and the one command to run next"),
    ("sources", "list the analyses a forecast can start from, and the global meshes"),
    ("global", "run a global forecast, from its start time to its maps"),
    ("regional", "run a forecast over one region, around a point or a drawn area"),
    ("zoom", "run a forecast on a globe with one fine area, around a point or a drawn area"),
    ("moving", "run a fine region that follows a storm"),
    ("ensemble", "run a global ensemble (global and regional also take --members)"),
    ("products", "draw maps, soundings and meteograms from a finished run"),
)

#: Every other command, by what it is for.
OTHER_COMMANDS = (
    ("Run", ("forecast", "resume", "country", "cycle", "global-cycle", "run-plan", "s2s", "swath",
             "moving-ensemble", "ensemble-prepare", "recentre", "add-nest", "pair")),
    ("Prepare a start", ("init-source", "init", "intermediate", "lbc", "lbc-wait", "cull", "mesh-plan", "mesh-check",
                         "mesh-rotate", "noaa-mesh",
                         "surface-update", "surface-series", "chem-sources")),
    ("Maps and files", ("render", "redraw", "export", "store", "tiles", "globe", "globe-check", "globe-store", "levels",
                        "sounding", "soundings")),
    ("Set up and look up", ("version", "examples", "physics", "physics-resources", "fetch-assets")),
    ("Check a result", ("score", "bench", "tc-verify", "verify-dycore", "verify-mpas", "oracle-gate")),
    ("Derivatives and research", ("tangent", "adjoint-test", "sensitivity", "param-grad", "hillclimb", "ask")),
)

_START = (("--source", "NAME", "the analysis to start from; `woof hex sources` lists them"),
          ("--cycle", "YYYY-MM-DDTHH", "the start time, in UTC"),
          ("--hours", "H", "how long to forecast"),
          ("--work-dir", "DIR", "the folder for everything the run writes"),
          ("--history-every-minutes", "M", "time between saved states, and so between maps"))
_RUN = (("--members", "1-8", "run an ensemble of these members"),
        ("--devices", "0,1", "the cards to run on, by number"),
        ("--stage", "plan", "print what would run and the card memory it needs, and start nothing"),
        ("--forecast-arg", "=--OPTION=VALUE", "pass on an option of `woof hex forecast`, for example "
                                               "--forecast-arg=--physics-suite=mesoscale_reference; repeat for more"))

#: command: (what it does, an example, its everyday options as (option, value, plain words)).
EVERYDAY_OPTIONS = {
    "global": (
        "Run a global forecast: mesh, start, forecast, maps.",
        "woof hex global --row global-120km --cycle 2026-12-20T00 --hours 6 --work-dir my-globe",
        (("--row", "NAME", "the global mesh, for example global-120km; --list shows them all"), *_START, *_RUN,
         ("--list", "", "print the global meshes and stop"))),
    "regional": (
        "Run a forecast over one region: mesh, start, boundaries, forecast, maps.",
        "woof hex regional --point 35.3,-97.5 --source hrrr --cycle 2026-12-20T00 --hours 6 --work-dir my-region",
        (("--point", "LAT,LON", "the centre of the region"),
         ("--radius-km", "KM", "how far the fine area reaches from the centre"),
         ("--fine-dx-m", "M", "the grid spacing of the fine area, in metres"),
         ("--shape", "FILE", "a drawn area instead of a circle around a point"), *_START,
         ("--boundary-source", "NAME", "where the edges come from, when not from the start's own model"), *_RUN,
         ("--no-products", "", "write the forecast and draw no maps"))),
    "zoom": (
        "Run a forecast on a globe with one fine area: mesh, start, forecast, maps. No edges, so nothing comes in "
        "from outside.",
        "woof hex zoom --point 35.5,-97.5 --work-dir my-zoom",
        (("--point", "LAT,LON", "the centre of the fine area"),
         ("--fine-dx-m", "M", "the grid spacing of the fine area, in metres"),
         ("--radius-km", "KM", "how far the fine area reaches from the centre (default 200, or less where the card does "
                               "not hold that)"),
         ("--background-km", "KM", "the grid spacing of the rest of the globe"),
         ("--shape", "FILE", "a drawn area instead of a circle around a point"),
         ("--source", "NAME", "the analysis to start from (default: the finest that covers the fine area, else GFS)"),
         ("--cycle", "YYYY-MM-DDTHH", "the start time in UTC, or latest"),
         ("--hours", "H", "how long to forecast"),
         ("--work-dir", "DIR", "a new folder for everything the run writes"),
         ("--history-every-minutes", "M", "time between saved states, and so between maps"),
         ("--card", "NAME", "the card to size the run for, by name or memory (24gb); default: the card in this computer"),
         ("--cards", "N", "how many cards the run uses"),
         ("--stage", "plan", "print the size, the memory and the time, and start nothing"),
         ("--forecast-arg", "=--OPTION=VALUE", "pass on an option of `woof hex forecast`"))),
    "forecast": (
        "Run the model from a start file that is already built. `global` and `regional` build one and call this.",
        "woof hex forecast --mesh NAME --init init.nc --hours 6 --out my-forecast",
        (("--mesh", "NAME", "the mesh of the start file"),
         ("--grid", "FILE", "the mesh's grid file"),
         ("--static", "FILE", "the mesh's land and terrain file"),
         ("--init", "FILE", "the start file, from `woof hex init`"),
         ("--lbc-dir", "DIR", "the boundary files of a regional mesh"),
         ("--out", "DIR", "a new folder for the forecast"),
         ("--hours", "H", "how long to forecast"),
         ("--physics-suite", "NAME", "the physics; `woof hex physics list` shows the suites"),
         ("--physics", "KEY=VALUE", "change one physics choice of the suite; repeat for more"),
         ("--physics-namelist", "FILE", "take the physics from an MPAS namelist.atmosphere"),
         ("--dt", "SECONDS", "the time step"),
         ("--history-every-minutes", "M", "time between saved states, and so between maps"),
         ("--checkpoint-hours", "H,H", "write a restart file at these forecast hours"),
         ("--restart-from", "FILE", "go on from a restart file"),
         ("--devices", "0,1", "the cards to run on, by number"),
         ("--preflight", "", "check the files and the card memory, and start nothing"),
         ("--no-products", "", "write the forecast and draw no maps"))),
}


def _rows(rows, first):
    for name, words in rows:
        lines = textwrap.wrap(words, WIDTH - first - 4, break_on_hyphens=False, break_long_words=False)
        yield f"  {name.ljust(first)}  {lines[0]}"
        yield from (" " * (first + 4) + line for line in lines[1:])


def front_page(unlisted: dict[str, str], note: str | None = None) -> str:
    """``woof hex --help``; ``unlisted`` is woof.hex.cli's own table of commands named apart, each with why."""
    others = [(name, "  ".join(word for word in names if word not in unlisted)) for name, names in OTHER_COMMANDS]
    first = max(len(name) for name, _words in EVERYDAY_COMMANDS)
    group = max(len(name) for name, _names in OTHER_COMMANDS)
    lines = ["woof hex: MPAS weather forecasts on GPUs, over the globe or one region.", "",
             "  woof hex COMMAND [options]", "", "Everyday commands:", *_rows(EVERYDAY_COMMANDS, first), "",
             "More commands:", *_rows(others, group), "",
             "woof hex COMMAND --help      what a command does and its options",
             "woof hex COMMAND --help-all  every option of global, regional and forecast, the rare ones included",
             "woof hex --help-all          one line on every command",
             "woof hex --version           the installed version"]
    apart = "Not in the list: " + "; ".join(f"{name} ({why})" for name, why in unlisted.items()) + "." if unlisted else None
    for text in (apart, note):
        lines += ["", *textwrap.wrap(text, WIDTH, break_on_hyphens=False)] if text else []
    return "\n".join(lines) + "\n"


def command_page(command: str, parser: argparse.ArgumentParser) -> str:
    """The everyday ``--help`` of a command in :data:`EVERYDAY_OPTIONS`; ``parser`` is that command's own."""
    does, example, options = EVERYDAY_OPTIONS[command]
    actions = {word: action for action in parser._actions for word in action.option_strings}
    rows = []
    for name, value, words in options:
        default = actions[name].default
        if isinstance(default, (str, int, float)) and not isinstance(default, bool) and name != "--stage":
            words += f" (default {default})"
        rows.append((f"{name}{'' if value.startswith('=') or not value else ' '}{value}", words))
    first = min(max(len(name) for name, _words in rows), 38)
    more = len({id(action) for action in actions.values()}) - len(options) - 1      # not counting --help itself
    return "\n".join([does, "", f"  {example}", "", "Everyday options:", *_rows(rows, first), "",
                      f"{more} more options: woof hex {command} --help-all"]) + "\n"
