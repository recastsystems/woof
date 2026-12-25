"""Every option and argument of every command says what it does, and the page generator holds the line.

The breakage it prevents (item 62 of 20 Dec 2026): the option reference and ``--help`` printed "(the
parser declares no help text for this option)" on 482 rows -- seven of them `woof go` options, the
command most users run, and the rest across tc-strata, spectral-op, tc-tracks, the prepared-forecast
runners, the carried-channel tool, source-intermediate, storm-detect, earth2 and others.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools import build_cli_options_doc as gen  # noqa: E402


def test_every_option_and_argument_of_every_command_has_help():
    blank = []
    for command, parser in gen.doors().items():
        for action in parser._actions:
            if "--help" in action.option_strings or isinstance(action, argparse._SubParsersAction):
                continue
            if not " ".join((action.help or "").split()):
                blank.append(f"{command} {'/'.join(action.option_strings) or action.dest}")
    assert not blank, f"{len(blank)} without help: " + "; ".join(blank)


def test_the_page_says_what_every_option_does():
    page = (REPO / "docs/public/CLI-OPTIONS.md").read_text(encoding="utf-8")
    assert "declares no help text" not in page


def test_the_generator_refuses_a_blank_option_on_any_command():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet-one")
    with pytest.raises(SystemExit, match="--quiet-one"):
        gen._options(parser, command="woof any-command")
    parser = argparse.ArgumentParser()
    parser.add_argument("--said", help="it says")
    assert gen._options(parser, command="woof any-command") == [("--said", "it says")]


def test_the_generator_refuses_a_blank_argument_on_any_command():
    parser = argparse.ArgumentParser()
    parser.add_argument("quiet_path")
    with pytest.raises(SystemExit, match="quiet_path"):
        gen._arguments(parser, command="woof any-command")
