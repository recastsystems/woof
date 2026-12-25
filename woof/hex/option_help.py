"""Help for the options whose parser gave none, one row a word, and the page that lists every command's options.

A command's own ``help=`` always stands. :func:`fill` (called where ``woof hex`` builds its parser) gives the rest the
words here, so ``--help`` and ``docs/cli-options.md`` (tools/build_cli_options_doc.py) say what every option does.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): ``docs/cli-options.md`` listed some 1,900 option names with no word on any
of them, compile switches beside ``--hours``, and about 200 options said nothing in ``--help`` either.
"""
from __future__ import annotations

import argparse
import re
from typing import Any, Iterator

#: Word -> what it does, for every command that gives no help of its own.
WORDS: dict[str, str] = {
    "--adopt": "a finished investigation folder this session may read (repeatable)",
    "--await-within-minutes": "wait for a moved member's preparation only when the move is this near, minutes",
    "--basemap-dir": "folder of the map outlines (default: the installed ones)",
    "--budget": "largest time for the scoring, seconds",
    "--budget-min": "largest card time to approve, minutes",
    "--cache": "folder the downloads are kept in",
    "--cam-coefficient": "MPAS config_mpas_cam_coef: second-order damping of the top levels, as CAM does it",
    "--cam-damping-levels": "MPAS config_number_cam_damping_levels: how many top levels that damping covers",
    "--case": "the case folder or file the command reads",
    "--case-template": "a history or init file whose cell order the start is written in",
    "--cases": "which benchmark cases, comma separated, or all",
    "--clobber": "replace existing output files",
    "--coef-3rd-order": "MPAS config_coef_3rd_order: weight of the upwind part of third-order advection",
    "--comparator": "another build of the word-by-word comparison program",
    "--convert-exe": "another build of rw_mpas_convert, the grid converter",
    "--count": "how many members",
    "--cpu-threads": "processor threads to use (default: chosen from the machine)",
    "--cycle": "the source cycle, UTC, YYYY-MM-DDTHH",
    "--cycle-index": "which cycle of a cycled run this placement is for",
    "--cycles": "how many cycles",
    "--damping-start-m": "MPAS config_zd: height where the upper damping begins, m",
    "--deck": "folder of the native run's namelist and streams",
    "--deep-soil-moisture": "how the deep soil moisture is made: as the Fortran does, or with its defect mended",
    "--device": "where the work runs",
    "--dx-km": "the nest's grid spacing, km",
    "--engine": "another build of the engine program this step runs",
    "--extrap-airtemp": "MPAS config_extrap_airtemp: how temperature is carried below the source's lowest level",
    "--export-field-set": "which fields the export stage writes: surface, or full with the pressure levels",
    "--factor": "how many times the reruns' own scatter counts as a real difference",
    "--fg-interval": "seconds between the first-guess files",
    "--field-set": "which fields are written: full, or surface alone",
    "--final": "mark the reference as final",
    "--fine-km": "fine spacing, km",
    "--fine-radius-km": "radius of the fine core, km",
    "--fixtures": "folder of the recorded comparison cases",
    "--follow-poll-seconds": "with --follow: how often to look for a new frame, seconds",
    "--freeze": "write the manifest as the fixed one",
    "--fullstep-lts-buffer-rings": "local time stepping: rings of cells round each class that also take its step",
    "--geog": "root of the geography data, WPS_GEOG (default: where woof fetch-geog put it)",
    "--global-size": "size of a global map, WIDTHxHEIGHT in pixels",
    "--gpuwm-checkout": "a woof source tree to run instead of the installed engine",
    "--grid": "the mesh's grid file",
    "--hex-order": "the cell order file the start is written in",
    "--history": "one history file, or the folder that holds them",
    "--history-every-minutes": "minutes between history frames",
    "--history-hours": "hours between history frames",
    "--hours": "forecast length, hours",
    "--humidity-input": "file with the humidity the pressure levels need",
    "--idle-minutes": "with --follow: stop when no new hour has come for this long",
    "--init": "the initial-condition file",
    "--input": "the file to read",
    "--interval-hours": "hours between two times of the series",
    "--jobs": "how many work side by side",
    "--json": "print JSON for a program instead of text",
    "--keep-output": "keep the forecast's output after scoring",
    "--keep-scratch": "keep the scratch folder",
    "--lat": "latitude, degrees north",
    "--lbc-exe": "another build of rw_mpas_lbc, the boundary builder",
    "--lbc-interval-seconds": "seconds between boundary times",
    "--leads": "forecast hours to draw",
    "--levels-exe": "another build of rw_mpas_levels, the pressure-level program",
    "--lon": "longitude, degrees east",
    "--manifest": "the JSON file that names the members",
    "--map-bounds": "west, east, south and north edge of the map, degrees",
    "--map-output": "also write the fields on a lat-lon grid to this file",
    "--map-spacing-deg": "spacing of that lat-lon grid, degrees",
    "--max-distance-m": "farthest source point a cell may take a value from, m",
    "--max-retries": "how often a failed forecast segment is started again",
    "--member": "the member of an ensemble source",
    "--mesh": "the registered mesh name",
    "--mesh-exe": "another build of rw_mpas_mesh, the mesh generator",
    "--mesh-rows": "the mesh-rows.json file that registers the mesh",
    "--met-engine": "another build of the source decoder",
    "--metrics": "a file of the weather measures that place the fine regions",
    "--model-label": "the model name the maps and files carry",
    "--name": "a name for it",
    "--nfglevels": "number of levels in the first-guess file",
    "--no-global": "draw no global maps",
    "--no-mesh-view": "draw no maps of the whole mesh",
    "--no-points": "draw no soundings and meteograms",
    "--no-score": "run the cases and do not score them",
    "--nominal-dx-m": "the fine region's spacing, m",
    "--observation-config": "JSON file of the observations the forecast is scored against",
    "--oned-underflow": "keep the smallest numbers, or drop them as an Intel Fortran build does",
    "--order-map": "file that maps the start's cell order to another one",
    "--out": "folder or file the result is written to",
    "--out-dir": "folder the result is written to",
    "--output": "file the result is written to",
    "--overwrite": "replace existing output files",
    "--parent-grid": "the parent run's grid file",
    "--parent-init": "the parent run's initial-condition file",
    "--parent-static": "the parent run's static file",
    "--physics": "one scheme choice, KEY=VALUE (repeatable)",
    "--physics-suite": "the physics suite (woof hex physics list describes them)",
    "--pin-set": "which release's lookup tables",
    "--points-exe": "another build of rw_mpas_points, the sounding program",
    "--policy": "a file of the rules that move or keep a fine region",
    "--prep-threads": "threads of each member's preparation",
    "--prep-tile-workers": "static tiles built side by side",
    "--pressure-file": "file with the pressure levels' heights",
    "--pressure-variables": "variables to read on pressure levels",
    "--pwp-analysis-source": "ocean analysis that starts the mixed-layer ocean",
    "--queue-wait-seconds": "how long to wait for a free card, seconds",
    "--radius-km": "radius of the region, km",
    "--ratchet": "file of the recorded results to compare with",
    "--rayleigh-u": "MPAS config_rayleigh_damp_u: also damp the horizontal wind near the top",
    "--receipt": "file the record of this step is written to",
    "--regional-size": "size of a regional map, WIDTHxHEIGHT in pixels",
    "--remap-grid": "with --analysis on another mesh: that mesh's grid file",
    "--remap-static": "with --analysis on another mesh: that mesh's static file",
    "--renderer-exe": "another build of the map renderer",
    "--repo": "a source checkout to run from (default: the installed package)",
    "--research-license": "the licence a research-only source is used under",
    "--resolution-km": "mesh spacing, km",
    "--resume": "go on with a run that stopped",
    "--row": "the table row that names the mesh and its settings",
    "--scratch": "folder for temporary files",
    "--seal-every-hours": "forecast hours between two restart points",
    "--seed": "seed of the random perturbations",
    "--segment-timeout": "stop a forecast segment that runs longer than this, seconds",
    "--session": "name of the session",
    "--sfc-prefix": "path and prefix of the first-guess surface files",
    "--simulation-start": "start time of the forecast, YYYY-MM-DD_HH:MM:SS (default: read from the run)",
    "--size-km": "width of the nest, km",
    "--slot": "the time slot to explain",
    "--source": "the source model of the start (woof hex sources lists them)",
    "--source-hour": "forecast hour of the source to start from",
    "--source-table": "another table of sources (tests)",
    "--species": "chemical species to prepare",
    "--split": "which part of the benchmark cases",
    "--stage": "run one stage, or all",
    "--staged": "folder that already holds the source's files (repeatable)",
    "--start-member": "name of the member the run starts on",
    "--start-time": "start time, YYYY-MM-DD_HH:MM:SS",
    "--static": "the mesh's static file",
    "--static-exe": "another build of rw_mpas_static, the static builder",
    "--stochastic-seed": "seed of the members' random perturbations",
    "--stop-after": "end after this step",
    "--stop-time": "end time, YYYY-MM-DD_HH:MM:SS",
    "--storm-merge-input": "the donor's files (repeatable)",
    "--storm-merge-radius-km": "radius inside which the donor's storm is taken whole, km",
    "--storm-merge-supplement": "one more donor file for a named role, ROLE=FILE (repeatable)",
    "--storm-merge-width-km": "width of the blend round that radius, km",
    "--surface-interval": "seconds between two times of the surface update file",
    "--table": "another table of rows (tests)",
    "--theta-adv-order": "MPAS config_theta_adv_order: order of the temperature's advection",
    "--threads": "processor threads to use",
    "--tiles-exe": "another build of rw_wxtiles, the tile program",
    "--time-index": "which time of the input file",
    "--timeout": "longest wait for one observation download, seconds",
    "--truth": "the analysis the maps are compared with",
    "--until-hour": "with --follow: stop once this forecast hour is whole",
    "--use-spechumd": "MPAS config_use_spechumd: take the source's specific humidity, not its relative humidity",
    "--valid-time": "the valid time, UTC",
    "--var": "the field to draw",
    "--verdict-timeout": "how long the forecast waits at a frame for the decision to move, seconds",
    "--version": "print the version",
    "--vertical-spec": "the vertical grid: a packaged name or a JSON file",
    "--virtual-factor": "the constant that turns temperature into virtual temperature: as the Fortran, or one everywhere",
    "--watch-timeout-minutes": "how long to wait for the parent run's next frame, minutes",
    "--what": "which files to download",
    "--work-dir": "folder the whole run is written to",
    "--work-root": "folder the comparison builds and runs in",
}

#: The same for one command, where the general words would not fit it.
OF_COMMAND: dict[tuple[str, str], str] = {
    ("verify-dycore", "--backend"): "which side is compared: the NumPy path, the card, or both",
    ("init-source", "--blend-core"): "with a blended source: centre and radius of the inner model's part, LAT,LON,KM",
    ("init-source", "--blend-fallback"): "with a blended source: refuse where the inner model has no data, or use the outer one",
    ("ensemble", "--cycle-hours"): "hours between the cycles of a lagged ensemble",
    ("cycle plan", "--jobs"): "culls built side by side",
    ("cycle run", "--jobs"): "culls built side by side",
    ("ensemble", "--out"): "folder the ensemble is written to",
    ("ensemble", "--mesh"): "the registered mesh name (default: the manifest's)",
    ("levels", "--idle-minutes"): "with --follow: stop when no new hour has come for this long",
}

#: The options a first run of each command needs, in the order a reader meets them.
COMMON: dict[str, tuple[str, ...]] = {
    "forecast": ("--mesh", "--grid", "--static", "--init", "--start-time", "--hours", "--out", "--physics-suite", "--dt",
                 "--history-every-minutes", "--lbc-dir", "--devices", "--checkpoint-hours", "--restart-from",
                 "--no-products", "--preflight"),
    "global": ("--row", "--cycle", "--hours", "--source", "--work-dir", "--physics-row", "--history-every-minutes",
               "--devices", "--stage", "--skip", "--no-products", "--members", "--list"),
    "run-plan": ("--row", "--cycle", "--hours", "--source", "--work-dir"),
    "regional": ("--point", "--fine-dx-m", "--radius-km", "--cycle", "--hours", "--source", "--work-dir",
                 "--history-every-minutes", "--shape", "--ellipse", "--boundary-source", "--devices", "--stage",
                 "--no-products", "--members", "--points"),
    "country": ("--row", "--cycle", "--hours", "--source", "--work-dir", "--stage", "--skip"),
    "zoom": ("--point", "--fine-dx-m", "--radius-km", "--background-km", "--shape", "--source", "--cycle", "--hours",
             "--work-dir", "--history-every-minutes", "--card", "--cards", "--stage"),
    "mesh-plan": ("--point", "--fine-dx-m", "--radius-km", "--global-mesh", "--region", "--spec", "--generate", "--run",
                  "--source", "--cycle", "--hours", "--out-dir", "--cards"),
    "ensemble": ("--manifest", "--mesh", "--out", "--devices", "--hours"),
    "moving run": ("--case", "--out", "--hours", "--devices"),
    "moving case": ("--storm", "--source", "--cycle", "--hours", "--fine-km", "--out"),
    "init-source": ("--source", "--cycle", "--grid", "--static", "--out-dir", "--lead-hours", "--physics-suite"),
    "products": ("--out", "--products", "--view", "--region", "--hours", "--jobs", "--no-points"),
    "redraw": ("--list", "--products", "--hours", "--view", "--out"),
    "export": ("--out", "--format", "--resolution-deg", "--grib2", "--field-set"),
    "s2s": ("--row", "--source", "--cycle", "--members", "--days", "--work-dir", "--devices"),
    "cycle run": ("--parent-grid", "--parent-static", "--parent-init", "--cycles", "--out"),
    "store": ("--follow", "--until-hour"),
    "fetch-assets": ("--mesh", "--out"),
    "physics list": ("--json",), "physics resolve": ("--physics-suite", "--physics"),
}

#: Words that serve work on hex itself, by name; a group called "developer options" is one as well.
DEVELOPER = re.compile(r"^--(.*-exe|repo|gpuwm-checkout|table|source-table|fixtures|engine|met-engine|case-template"
                       r"|samehost-(layouts|part|partition|column-costs|column-cost-model|ranks)|oned-underflow"
                       r"|numerics|clobber|identity-.*|ratchet|comparator)$")


def commands(parser: argparse.ArgumentParser, name: str = "") -> Iterator[tuple[str, argparse.ArgumentParser, str]]:
    """(command, its parser, its one line of help), the parser itself first."""
    yield name, parser, ""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            lines = {choice.dest: choice.help or "" for choice in action._choices_actions}
            for word in sorted(action.choices):
                rows = commands(action.choices[word], f"{name} {word}".strip())
                first = next(rows)
                yield first[0], first[1], lines.get(word, "")
                yield from rows


def words_for(command: str, action: argparse.Action) -> str | None:
    for flag in action.option_strings:
        if (command, flag) in OF_COMMAND:
            return OF_COMMAND[command, flag]
    for flag in action.option_strings:
        if flag in WORDS:
            return WORDS[flag]
    return None


def fill(parser: argparse.ArgumentParser, name: str = "") -> argparse.ArgumentParser:
    """Give every option of ``parser`` and its commands that has no help the words of this table."""
    for command, child, _line in commands(parser, name):
        for action in child._actions:
            if action.option_strings and action.help is None:
                text = words_for(command, action)
                if text is not None:
                    action.help = text.replace("%", "%%")
    return parser


class FromCores(int):
    """A default worked out from this computer's cores: the page says that, not the count of the computer that wrote it."""

    words = "all this computer's cores"


class QuarterOfCores(FromCores):
    words = "a quarter of this computer's cores"


def _default(action: argparse.Action, text: str) -> str:
    value = action.default
    if isinstance(value, FromCores):
        return value.words
    if action.required:
        return "required"
    if value in (None, False, argparse.SUPPRESS, "", "{}") or value == [] or re.search(r"\bdefault\b", text, re.I):
        return ""
    if value is True:
        return "on"
    shown = str(value)
    return "" if shown.startswith("/") or "\\" in shown or len(shown) > 40 else shown


def one_line(text: str, limit: int = 220) -> str:
    """The first sentence, on one line; cut at a word when it is longer than ``limit``."""
    text = " ".join(text.split())
    end = re.search(r"(?<!e\.g)(?<!i\.e)(?<!vs)\.\s+(?=[A-Z`-])", text)
    text = text[:end.start()] if end else text.rstrip(".")
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(",;:(") + " ..."
    return text


def _row(parser: argparse.ArgumentParser, action: argparse.Action) -> str:
    text = "" if action.help in (None, argparse.SUPPRESS) else parser._get_formatter()._expand_help(action)
    said = one_line(text) or "(for this command's own helpers)"
    value = ""
    if action.nargs != 0:
        named = action.metavar if isinstance(action.metavar, str) else None
        value = named or ("|".join(map(str, action.choices)) if action.choices else "")
    flags = ", ".join(f"`{flag}`" for flag in action.option_strings)
    cells = [flags + (f" {value}" if value else ""), said, _default(action, text)]
    return "| " + " | ".join(re.sub(r"([|<])", r"\\\1", cell) for cell in cells) + " |"


def page_section(command: str, parser: argparse.ArgumentParser, line: str) -> list[str]:
    """One command's part of docs/cli-options.md: what it does, its common options, the rest, the developers'."""
    actions = [action for action in parser._actions
               if action.option_strings and "--help" not in action.option_strings]
    if not actions:
        return []
    kind = {id(action): group.title for group in parser._action_groups for action in group._group_actions}
    common = COMMON.get(command, ())
    ranks = {flag: number for number, flag in enumerate(common)}
    first = sorted((a for a in actions if set(a.option_strings) & set(common) or a.required),
                   key=lambda a: min((ranks.get(f, len(ranks)) for f in a.option_strings)))
    def for_developers(action):
        return (kind.get(id(action)) or "").startswith("developer") or action.help is argparse.SUPPRESS or any(
            DEVELOPER.match(flag) for flag in action.option_strings)
    rest = [a for a in actions if a not in first]
    more = sorted((a for a in rest if not for_developers(a)), key=lambda a: a.option_strings)
    last = sorted((a for a in rest if for_developers(a)), key=lambda a: a.option_strings)
    out = [f"## `woof hex{' ' + command if command else ''}`", ""]
    if line:
        out += [one_line(line, 400) + ".", ""]
    named = "Common option" if first and more else "Option"
    for title, heading, rows in ((named, None, first), ("Option", "More options" if first else None, more),
                                 ("Option", "For work on hex itself", last)):
        if rows:
            out += [f"### {heading}", ""] if heading else []
            out += [f"| {title} | What it does | Default |", "|---|---|---|", *(_row(parser, a) for a in rows), ""]
    return out
