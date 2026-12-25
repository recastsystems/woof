"""``--cycle latest`` on every command that takes a source: a region, a country, a zoom globe and a start.

CPU only, no network: HTTP HEAD is a stand-in."""
from __future__ import annotations

import argparse
import datetime as dt

import pytest

from woof.hex import global_cycle, regional_door
from woof.hex.cli import build_parser

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 19, 14, 10, tzinfo=UTC)


@pytest.fixture
def clock(monkeypatch):
    """The sources as they stood at NOW: HRRR's 13 UTC cycle is up to forecast hour 3, 12 UTC whole, GFS 06 UTC whole."""
    asked = []

    def head(url, timeout=20.0):
        asked.append(url)
        if "hrrr.20261219/conus/hrrr.t13z" in url:
            return any(f"f{h:02d}." in url for h in range(4))
        if "hrrr.20261219/conus/hrrr.t12z" in url or "hrrr.20261219/conus/hrrr.t06z" in url:
            return True
        return "gfs.20261219/06/" in url or "gfs.20261219/00/" in url

    monkeypatch.setattr(global_cycle, "head", head)
    monkeypatch.setattr(global_cycle, "utcnow", lambda: NOW)
    monkeypatch.setattr(global_cycle.time, "sleep", lambda s: pytest.fail("must not wait"))
    return asked


def words(**more):
    return argparse.Namespace(**{"cycle": "latest", "source": None, "stage": "plan", "lead_hours": 0,
                                 "boundary_source": None, "boundary_cycle": None, "max_wait_minutes": 120.0,
                                 "poll_seconds": 60.0, "member": None, **more})


@pytest.mark.parametrize("command", [
    ["regional", "--point", "35.3,-97.5", "--work-dir", "r"], ["country", "--point", "48,8", "--work-dir", "c"],
    ["zoom", "--point", "35.3,-97.5"], ["mesh-plan", "--global-mesh", "--point", "35.3,-97.5"], ["init-source"],
    ["global", "--work-dir", "g"]])
def test_every_command_with_a_cycle_takes_latest_and_a_wait(command):
    args = build_parser(command[0]).parse_args([*command, "--cycle", "latest", "--max-wait-minutes", "5"])
    assert args.cycle == "latest" and args.max_wait_minutes == 5.0


def test_a_region_takes_the_newest_cycle_that_holds_its_edges(clock):
    """0.7.13: only `global` read the word; a region refused it as not YYYY-MM-DDTHH."""
    _, hrrr = regional_door.resolve_regional_source("hrrr")
    args = words()
    regional_door.newest_cycle(args, hrrr, 1)
    assert args.cycle == "2026-12-19T13"                    # one hour: up to f01, which is posted
    args = words()
    regional_door.newest_cycle(args, hrrr, 12)
    assert args.cycle == "2026-12-19T12"                    # twelve hours of edges: 13 UTC has three
    args = words(boundary_source="gfs")
    regional_door.newest_cycle(args, hrrr, 12)
    assert args.cycle == "2026-12-19T13"                    # edges from GFS: the start alone


def test_a_plan_names_a_due_cycle_its_run_waits_for(clock, monkeypatch, capsys):
    monkeypatch.setattr(global_cycle, "utcnow", lambda: NOW + dt.timedelta(minutes=10))
    args = words()                                          # 13 UTC is due for twelve hours by now, and has three
    regional_door.newest_cycle(args, regional_door.resolve_regional_source("hrrr")[1], 12)
    assert args.cycle == "2026-12-19T13" and "the run waits for it" in capsys.readouterr().err


def test_a_blend_takes_a_cycle_both_halves_have(clock):
    row = global_cycle.source_row("hrrr-gfs")
    args = words()
    regional_door.newest_cycle(args, row, 0)
    assert args.cycle == "2026-12-19T06"
    assert set(global_cycle.posting(row)["cycle_hours"]) == {0, 6, 12, 18}


def test_an_explicit_cycle_is_left_alone(clock):
    args = words(cycle="2026-12-18T00")
    regional_door.newest_cycle(args, regional_door.resolve_regional_source("hrrr")[1], 6)
    assert args.cycle == "2026-12-18T00" and clock == []


def test_the_source_nobody_named_is_chosen_before_its_cycle(monkeypatch, capsys):
    """A region outside HRRR starts from GFS: `latest` is GFS's newest cycle then, not a word that cannot be read."""
    row, _ = regional_door.load_row(None, regional_door.TABLE)
    args = words()
    assert regional_door.choose_source(args, row, (48.0, 8.0), 300.0) == "gfs"
    assert args.cycle == "latest" and int(args.lead_hours) == 0


def test_later_forecast_hours_are_due_later():
    block = global_cycle.source_row("gfs")["posting"]
    cycle = dt.datetime(2026, 12, 19, 0, tzinfo=UTC)
    due = [global_cycle.due_at(block, cycle, lead) for lead in (0, 24, 120, 240)]
    assert due == sorted(due) and due[-1] - due[0] > dt.timedelta(minutes=30)
