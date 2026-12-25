"""A short first-use guide over the complete existing command parser."""
from __future__ import annotations

import argparse
import sys
import textwrap


_START = """Recast WOOF: GPU weather forecasts. woof runs WOOF-ArWen (WRF); woof hex runs WOOF-HEX-A (MPAS)
usage: woof COMMAND [OPTIONS]

Create and launch
  woof domain                   Create a configuration with guided questions
  woof go CONFIG --dry-run      Review the launch plan
  woof go CONFIG                Prepare and run your forecast
  woof sources                  List input models and acquisition routes

Existing WRF files and restarts
  woof run --wrfinput DIR       Start from wrfinput/wrfbdy and namelist.input
  woof run --met-em DIR         Start from WPS met_em and namelist.input
  woof resume CONFIG --outdir RUN_DIR   Continue from a checkpoint

Pictures
  woof render WRFOUT... --series --out DIR     Draw a run's products
  woof render --diff A_RUN B_RUN --out DIR     Run A minus run B

WOOF-HEX-A (preview), regional and global
  woof hex --help               MPAS-style unstructured-mesh model
  woof hex global --help        Global forecasts on WOOF-HEX-A

Set up or troubleshoot
  woof setup --with-geog        Install native tools, tables and geography
  woof doctor                   Check this installation and show remedies
  woof version                  Show the version and code actually running

CONFIG is your .toml file; DIR and RUN_DIR are your folders.
  woof COMMAND --help           All options for a command
  woof --help-all               List every command
"""


#: The commands of ``woof --help-all``, in the order a forecaster meets them.  A command in no group is listed under
#: "More commands", so a new one is never missing from the list.
GROUPS = (
    ("Make and run a forecast", (
        "domain", "hex", "rda", "domain-fit", "domain-tiles", "research", "case-catalog", "cyclone-setup",
        "preset", "companion-setups", "import-namelist", "go", "ensemble", "run", "resume", "branch", "downscale",
        "standby", "race", "suite", "multi-run", "stream", "cycle")),
    ("Input data and geography", (
        "sources", "fetch", "fetch-geog", "cds-credentials", "adapt", "prep", "sim")),
    ("Maps and output", (
        "render", "soundings", "ensemble-products", "enprod", "href", "hiresw", "sref", "simulated-radar", "storm-diagnostics",
        "storm-detect", "cells", "export", "export-grib2", "export-awips", "ml-export")),
    ("Check a forecast against observations", (
        "obs", "scoreboard", "verify-visuals", "verify-ensemble")),
    ("Special forecasts", (
        "tc", "tc-tracks", "tc-verify", "tc-strata", "fire-static", "fire-ignition", "fire-danger", "fire-ideal", "hydro",
        "ocean", "surge", "solar", "hubwind", "les-batch", "earth2", "mesh", "sensitivity")),
    ("This computer", (
        "setup", "doctor", "check", "physics-catalog", "remote", "fetch-tables", "fetch-bridges", "warm-kernels",
        "bench", "report", "update", "version")),
)

#: Tools for working on ArWen itself, or that its own programs call: ``woof dev NAME``.  Each still answers to its
#: plain name, which scripts and the pages use.
DEVELOPER = (
    "adjoint-test", "cases", "certify", "companion-domains", "companion-forcing", "companion-query", "compose-source",
    "downscale-parent", "dual-run", "earth2-diagnose", "hf-fetch", "ideal-plan", "ingest", "kernels", "run-plan",
    "source-intermediate", "spectral", "spectral-op", "speedrun", "static", "timeline", "verify", "verify-exact")

#: One option under the names different commands give it.  Where a command has exactly one of a row's names, it takes
#: the others too.
#: THE BREAKAGE THIS PREVENTS: ``woof domain`` takes --point and ``woof go`` took only --center for the same thing,
#: and answered the other with "unrecognized arguments".
SAME_OPTION = (
    ("--point", "--center"),
    ("--outdir", "--out", "--output", "--output-dir", "--out-dir"),
    ("--spacing-km", "--root-dx"),
    ("--devices", "--device"),
    ("--dry-run", "--dry"),
)

#: Names worth offering for one another although they do not mean quite the same.
_RELATED = SAME_OPTION + (
    ("--extent-km", "--point-extent-km", "--radius-km"),
    ("--cycle", "--start", "--start-time", "--init"),
    ("--card", "--devices", "--cards", "--gpu", "--gpus"),
    ("--threads", "--workers", "--jobs"),
    ("--products", "--render-products"),
)


def accept_other_names(parser) -> None:
    """Let ``parser`` take each option under the names other commands give it (:data:`SAME_OPTION`)."""
    known = parser._option_string_actions
    for names in SAME_OPTION:
        held = {id(known[name]): name for name in names if name in known}
        if len(held) == 1:
            action = known[next(iter(held.values()))]
            for name in names:
                known.setdefault(name, action)


def nearest_options(parser, typed: str) -> list[str]:
    """The options of ``parser`` the reader most likely meant by ``typed``."""
    from difflib import get_close_matches

    shown = {name for action in parser._actions if action.help != argparse.SUPPRESS
             for name in action.option_strings if name.startswith("--")}
    related = [name for names in _RELATED if typed in names for name in names if name in shown]
    return list(dict.fromkeys(related + get_close_matches(typed, sorted(shown), n=2, cutoff=0.75)))[:3]


def _commands(parser) -> dict:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    return {}


def developer_tokens(tokens: list[str]) -> list[str]:
    """``woof dev NAME ...`` as ``woof NAME ...``."""
    if tokens[:1] == ["dev"] and len(tokens) > 1 and tokens[1] in DEVELOPER:
        return list(tokens[1:])
    return list(tokens)


def register_developer(sub) -> None:
    """``woof dev``: the list of the developer commands, one line each."""
    lines = {action.dest: " ".join((action.help or "").split()) for action in sub._choices_actions}
    width = max(map(len, DEVELOPER)) + 2
    listed = "\n".join(textwrap.fill(lines[name], width=100, initial_indent=f"  {name:<{width}}",
                                     subsequent_indent=" " * (width + 2))
                       for name in DEVELOPER if name in lines)
    parser = sub.add_parser(
        "dev", help="tools for working on WOOF-ArWen itself; woof dev --help lists them",
        usage="woof dev COMMAND [OPTIONS]", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Tools for working on WOOF-ArWen itself, or that its own programs call.\n\n" + listed,
        epilog="woof dev COMMAND --help shows a command's options. Each also runs without `dev`.")
    parser.add_argument("developer_command", metavar="COMMAND", nargs="?", choices=DEVELOPER, help="the tool to run")
    parser.set_defaults(func=lambda args: parser.print_help() or 0)


def all_commands(parser) -> str:
    """``woof --help-all``: every command, grouped by what it is for."""
    sub = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    lines = {action.dest: action for action in sub._choices_actions}
    grouped = {name for _title, names in GROUPS for name in names} | set(DEVELOPER) | {"dev"}
    formatter = parser._get_formatter()
    formatter.add_usage(parser.usage, parser._actions, parser._mutually_exclusive_groups)
    formatter.add_text(parser.description)
    for title, names in (*GROUPS, ("More commands", tuple(name for name in lines if name not in grouped))):
        here = [lines[name] for name in names if name in lines]
        if here:
            formatter.start_section(title)
            formatter.add_arguments(here)
            formatter.end_section()
    listed = textwrap.fill(", ".join(name for name in DEVELOPER if name in lines), width=78, initial_indent="  ",
                           subsequent_indent="  ", break_on_hyphens=False)
    commands = formatter.format_help() + f"\nDeveloper commands (woof dev --help describes each):\n{listed}\n\n"
    formatter = parser._get_formatter()
    formatter.start_section("options")
    formatter.add_arguments([action for action in parser._actions if action.option_strings])
    formatter.end_section()
    formatter.add_text(parser.epilog)
    return commands + formatter.format_help()


class AllCommandsHelp(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser._print_message(all_commands(parser), sys.stdout)
        parser.exit()


class ForecastParser(argparse.ArgumentParser):
    """Only the top level is abbreviated; command parsers remain exhaustive."""

    def format_help(self):
        if self.prog == "woof":
            return _START
        return super().format_help()

    def _check_value(self, action, value):
        if (self.prog == "woof"
                and isinstance(action, argparse._SubParsersAction)
                and value not in action.choices):
            from difflib import get_close_matches
            near = get_close_matches(str(value), list(action.choices), n=2, cutoff=0.6)
            meant = f" (did you mean {' or '.join('woof ' + name for name in near)}?)" if near else ""
            raise argparse.ArgumentError(
                action, f"invalid choice: {value!r}{meant}; run woof --help for common "
                "actions or woof --help-all for every command")
        return super()._check_value(action, value)

    def parse_known_args(self, args=None, namespace=None, **keywords):
        accept_other_names(self)
        return super().parse_known_args(args, namespace, **keywords)

    def parse_args(self, args=None, namespace=None):
        tokens = [str(token) for token in (sys.argv[1:] if args is None else args)]
        parsed, unknown = self.parse_known_args(tokens, namespace)
        if unknown:
            self.error(self.unknown_options(tokens, unknown))
        return parsed

    def unknown_options(self, tokens, unknown) -> str:
        """``unrecognized arguments: ...`` with the options the command does have that are nearest."""
        owner = self
        for token in tokens:
            choices = _commands(owner)
            if token in choices:
                owner = choices[token]
        said = "unrecognized arguments: " + " ".join(unknown)
        for token in unknown:
            typed = token.split("=", 1)[0]
            near = nearest_options(owner, typed) if typed.startswith("--") else []
            if near:
                said += f"\n  {typed}: did you mean {' or '.join(near)}?"
        return said + f"\n  {owner.prog} --help lists its options"
