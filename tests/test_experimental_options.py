"""Published options keep their defaults and state the limits of the trials."""
import argparse

import pytest


@pytest.fixture(scope="module")
def commands():
    from woof.cli import build_parser

    parser = build_parser()
    return next(a.choices for a in parser._actions
                if isinstance(a, argparse._SubParsersAction))


@pytest.mark.parametrize("command,flag,default,scope", [
    ("downscale", "--child-transport", "linear", "15-minute"),
    ("downscale", "--child-config", None, "rain_mix6_off"),
    ("run", "--edge-advect-minutes", None, "166 km"),
    ("go", "--edge-advect-minutes", None, "166 km"),
])
def test_one_help_entry_with_trial_scope(commands, command, flag, default, scope):
    parser = commands[command]
    action, = [a for a in parser._actions if flag in a.option_strings]
    assert parser.get_default(action.dest) == default
    assert "experimental" in action.help.lower()
    assert scope in action.help
    if flag == "--child-transport":
        assert action.choices == ("linear", "steering", "auto")
        assert "neither" in action.help.lower() and "default" in action.help.lower()


def test_downscale_capability_phrases_survive_the_combined_help(commands):
    text = " ".join(commands["downscale"].format_help().split())
    assert "edge hold follows the parent frame interval" in text
    assert "perimeter strip written by the parent" in text


def test_the_run_command_offers_no_switch_that_changes_nothing(commands):
    """--qv-relaxation-mass left the rain band it was offered for as it was."""
    text = commands["run"].format_help()
    assert "qv-relaxation-mass" not in text


def test_the_edge_advection_option_reaches_the_forecast(monkeypatch):
    from woof import cli, wrfinput_forecast

    # The front door's device check is not what these tests read; without
    # it they run the same on a machine with no visible card.
    from woof import capabilities, provenance_gate
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a: None)
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    calls = []
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast",
                        lambda *args, **kw: calls.append(kw) or 0)
    base = ["run", "--wrfinput", "inputs", "--outdir", "out"]
    assert cli.main(base) == 0
    assert cli.main([*base, "--edge-advect-minutes", "15"]) == 0
    default, selected = calls
    assert not default.get("scheme_selectors")
    assert default.get("edge_advect_minutes") is None
    assert selected["edge_advect_minutes"] == 15
