"""``--fast`` on the command line, and a word about a switch nothing reads (woof.hex.switches)."""

from __future__ import annotations

import pytest

from woof.hex import cli, switches
from woof.hex.turbo_controls import apply_fast_default


def test_a_switch_nothing_reads_is_named_with_the_nearest_one(capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.13): a misspelt switch was ignored without a word and the run took the default."""
    env = {"WOOF_HEX_FAST_DEFUALT": "0", "WOOF_HEX_RUC_SNOW": "hrrr", "WOOF_HEX_HISTORY_DIRECT_WRITES": "1",
           "WOOF_HEX_QQQQ_ZZZZ_NOTHING_LIKE_IT": "1", "PATH": "x"}
    lines = switches.say_unread(env)
    assert [line.split()[2] for line in lines] == ["WOOF_HEX_FAST_DEFUALT", "WOOF_HEX_QQQQ_ZZZZ_NOTHING_LIKE_IT"]
    assert "did you mean WOOF_HEX_FAST_DEFAULT?" in lines[0] and "did you mean" not in lines[1]
    assert capsys.readouterr().err.splitlines() == list(lines)
    # The processes of the run inherit the environment and say nothing again.
    assert switches.say_unread(env) == ()


def test_an_environment_without_a_switch_reads_no_file(monkeypatch):
    monkeypatch.setattr(switches, "known", lambda: pytest.fail("the package was read for nothing"))
    env = {"PATH": "x"}
    assert switches.say_unread(env) == () and env == {"PATH": "x"}


def test_the_programs_switches_are_in_their_source():
    from pathlib import Path

    crates = Path(__file__).resolve().parents[1]
    text = "".join(path.read_text(encoding="utf-8", errors="replace")
                   for path in crates.rglob("*.rs") if "target" not in path.parts)
    if not text or not (crates / "crates").is_dir():       # (WOOF) the crates stay in the gpuwm-hex repository
        pytest.skip("this tree has no Rust sources")
    assert [name for name in switches.READ_BY_PROGRAMS if name not in text] == []


@pytest.mark.parametrize("argv", [["global", "--fast", "off"], ["regional", "--fast=off"],
                                  ["global", "--forecast-arg=--fast=off"],
                                  ["global", "--forecast-arg=--fast", "--forecast-arg=off"]])
def test_fast_off_is_the_default_of_0_7_13_for_the_whole_run(argv):
    env = {"GPUWM_FWD_SPEED": "1"}
    assert switches.apply_fast_option(argv, env) == "off"
    assert env == {"WOOF_HEX_FAST_DEFAULT": "0"}
    assert apply_fast_default("gfs_v17", env) is False and "GPUWM_FWD_SPEED" not in env


def test_fast_on_wins_over_an_environment_that_holds_the_default_off():
    env = {"WOOF_HEX_FAST_DEFAULT": "0", "GPUWM_FWD_SPEED": "0", "WOOF_HEX_FAST_IO": "0"}
    assert switches.apply_fast_option(["global", "--fast", "on"], env) == "on"
    assert env == {"WOOF_HEX_FAST_IO": "0"}
    assert apply_fast_default("hrrrv5", env) is True and env["GPUWM_FWD_SPEED"] == "1"


def test_every_command_that_runs_a_forecast_has_the_option():
    import argparse

    parser = cli.build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices
    for name in switches.FAST_COMMANDS:
        assert any("--fast" in action.option_strings for action in commands[name]._actions), name


def test_fast_and_strict_together_are_refused_before_anything_runs(capsys, monkeypatch):
    monkeypatch.setattr(cli, "_main_once", lambda argv: pytest.fail("the run started"))
    assert cli.main(["global", "--fast", "on", "--numerics", "strict"]) == 2
    assert "Leave one of them out" in capsys.readouterr().err


def test_the_table_in_the_manual_names_switches_and_options_that_exist():
    import argparse
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs/manual/09-reference.md").read_text(encoding="utf-8")
    table = text.split("The other switches a user may want.")[1].split("\nA `WOOF_HEX_`")[0]
    rows = [row.split("|")[1:3] for row in table.splitlines() if row.startswith("| `")]
    assert len(rows) >= 10
    known = switches.known()
    parser = cli.build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices
    options = {word for action in commands["forecast"]._actions + commands["regional"]._actions
               for word in action.option_strings}
    for switch, option in rows:
        name = re.search(r"`([A-Z0-9_]+)", switch).group(1)
        assert name in known or name == "GPUWM_WPS_GEOG", name
        for word in re.findall(r"`(--[a-z-]+)", option):
            assert word in options, word


def test_every_switch_of_this_package_is_known_under_its_own_name():
    """(WOOF) The names were looked for in the engine's spelling alone, so every WOOF_HEX_ switch a user set was said to be
    read by nothing, a resumed forecast lost them, and other hosts did not get them."""
    from woof.hex import multihost

    env = {"WOOF_HEX_ASYNC_HISTORY": "1", "WOOF_HEX_HISTORY_DIRECT_EXTEND_MIB": "8", "WOOF_HEX_POOL_DIRECT_READS": "0"}
    assert switches.unread(env) == {}
    assert "WOOF_HEX_ASYNC_HISTORY".startswith(multihost._FORWARD_PREFIXES)
