"""The first help page is short and complete, and a misspelt command names the one meant."""
from __future__ import annotations

import argparse

import pytest

from woof.hex import cli, help_pages


def _said(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    out = capsys.readouterr()
    return stop.value.code, out.out + out.err


def test_the_first_page_has_every_command_once_and_fits_a_screen(capsys):
    code, text = _said(["--help"], capsys)
    listed = [name for name, _words in help_pages.EVERYDAY_COMMANDS]
    listed += [name for _group, names in help_pages.OTHER_COMMANDS for name in names]
    assert sorted(listed) == sorted(name for row in cli._DOORS for name in row[0])
    assert code == 0 and all(name in text for name in listed)
    assert len(text.splitlines()) <= 45 and max(map(len, text.splitlines())) <= help_pages.WIDTH
    assert _said([], capsys) == (2, text)
    assert all(f"{name} ({why})" in " ".join(text.split()) for name, why in cli._unlisted().items())


@pytest.mark.parametrize("command", sorted(help_pages.EVERYDAY_OPTIONS))
def test_a_large_command_shows_its_everyday_options_first(command, capsys):
    code, short = _said([command, "--help"], capsys)
    assert code == 0 and len(short.splitlines()) <= 40 and f"woof hex {command} --help-all" in short
    code, full = _said([command, "--help-all"], capsys)
    commands = next(a for a in cli.build_parser(command)._actions if isinstance(a, argparse._SubParsersAction))
    # a word one command passes to another (regional's --shared-edges, set by a roster) is left out of the help on purpose
    known = [word for word, action in commands.choices[command]._option_string_actions.items()
             if word.startswith("--") and action.help is not argparse.SUPPRESS]
    assert code == 0 and [word for word in known if word not in full] == []
    assert all(option in known for option, _value, _words in help_pages.EVERYDAY_OPTIONS[command][2])


@pytest.mark.parametrize("command", sorted(help_pages.EVERYDAY_OPTIONS))
def test_the_example_on_each_page_parses(command):
    argv = help_pages.EVERYDAY_OPTIONS[command][1].split()[2:]      # after `woof hex`
    cli.build_parser(command).parse_args(argv)


@pytest.mark.parametrize("typed,meant", [("globl", "global"), ("regionl", "regional"), ("docter", "doctor"), ("product", "products")])
def test_a_misspelt_command_names_the_one_meant(typed, meant, capsys):
    code, text = _said([typed, "--hours", "1"], capsys)
    assert code == 2 and f"Did you mean {meant}?" in text and len(text.splitlines()) == 1
