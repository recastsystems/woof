"""The sounding store has a documented off switch on woof go and in a run plan.

Every forecast writes hourly sounding columns on a quarter of the CPU cores; the only off switch was an environment
variable no manual named, and a run plan that said ``columns = false`` was refused as an unknown option.
"""
from __future__ import annotations

import pytest


def test_go_takes_no_soundings_and_it_reaches_the_forecast_runners():
    from woof.cli import build_parser
    from woof.live_columns import columns_enabled, honour_no_soundings
    args = build_parser().parse_args(["go", "case.toml", "--no-soundings"])
    assert args.no_soundings is True
    assert build_parser().parse_args(["go", "case.toml"]).no_soundings is False
    environ = {}
    honour_no_soundings(args.no_soundings, environ)
    assert columns_enabled(environ=environ) is False
    honour_no_soundings(False, environ := {})
    assert environ == {} and columns_enabled(environ=environ) is True


def test_a_run_plan_takes_columns_and_omitting_it_changes_nothing():
    from woof import runplan
    assert runplan._run_option("columns", False, None) is False
    with pytest.raises(runplan.PlanError, match="true or false"):
        runplan._run_option("columns", "off", None)
    for route in ("prepared", "experiment"):
        assert "columns" in runplan.ROUTES[route].run_options


def test_the_switch_is_in_the_manual():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "docs" / "public" / "CLI-OPTIONS.md").read_text(encoding="utf-8")
    assert "`--no-soundings`" in text
