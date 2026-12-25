"""CLI orchestration for the shared Rust tropical-cyclone verification tool."""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess


NAME = "tc-verify"
#: Where a source checkout of woof builds it.
CRATE = "tools/tc-verify"


def _binary() -> str | None:
    """The program: WOOF_TC_VERIFY, one on the PATH, else the one the installed woof finds or fetches.

    THE BREAKAGE THIS PREVENTS (woof hex 0.5.0 to 0.7.13): no woof hex wheel carries the program and this command
    looked no further, so it stopped with "executable unavailable" beside a woof whose own ``tc-verify`` downloads
    the same program on first use."""

    named = os.environ.get("WOOF_TC_VERIFY") or shutil.which(NAME)
    if named:
        return named
    from woof import bridges
    find = lambda: bridges.find_artifact("WOOF_TC_VERIFY", bridges.executable_name(NAME), crate_relative=CRATE)   # noqa: E731
    found = find() or (find() if bridges.fetch_on_demand(NAME) else None)
    return str(found) if found else None


def run(args):
    binary = _binary()
    if not binary:
        raise ValueError("the tropical-cyclone scoring program is not on this computer and could not be downloaded: "
                         "connect to the internet and run this again, or run woof fetch-bridges where there is a "
                         "connection; WOOF_TC_VERIFY names a copy built from source")
    forward = ["--help"] if args.tc_verify_help else ["--version"] if args.tc_verify_version else args.tc_verify_args
    return subprocess.run([binary, *forward], check=False).returncode


def register_cli(subparsers):
    parser = subparsers.add_parser("tc-verify", add_help=False,
        help="score TC forecasts against observed best tracks and generate storm pages")
    parser.add_argument("-h", "--help", action="store_true", dest="tc_verify_help")
    parser.add_argument("--version", action="store_true", dest="tc_verify_version")
    parser.add_argument("tc_verify_args", nargs=argparse.REMAINDER)
    parser.set_defaults(func=run, handler=run)
