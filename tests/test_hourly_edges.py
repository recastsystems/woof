"""A forecast takes new weather at its edges every hour the source publishes it.

2026-12-20: a plain ERA5 run was fed at its edges every 6 h and a plain GFS
run every 3 h, although both are published hourly.
"""
from datetime import datetime
import tomllib

import pytest

from woof import fetch
from woof.cli import main as cli_main
from woof.core.preflight import recorded_forcing_interval_seconds
from woof.source_adapters import default_edge_interval_seconds


def _config(tmp_path, capsys, *flags):
    out = tmp_path / "area.toml"
    rc = cli_main(["domain", "--point=39.0,-96.0", "--card", "24gb", "--out", str(out), *flags])
    said = capsys.readouterr()
    assert rc == 0, said.err
    return tomllib.loads(out.read_text(encoding="utf-8")), out.with_name("area.namelist.wps").read_text(), said.out


@pytest.mark.parametrize("source, cycle, hours, cadence, window", [
    ("gfs", "2026-12-20T12", 24, 1, 24), ("gfs", "2026-12-20T12", 120, 1, 120),
    # Published every 3 h past f120, and one window has one spacing.
    ("gfs", "2026-12-20T12", 121, 3, 123), ("gfs", "2026-12-20T12", 240, 3, 240),
    # The archives that keep a 2019 cycle hold every third hour.
    ("gfs", "2019-06-01T00", 4, 3, 6),
    ("era5", "1999-05-03T12", 24, 1, 24), ("era5", "1999-05-03T12", 5, 1, 5)])
def test_a_plain_forecast_is_fed_hourly_where_its_source_is_hourly(tmp_path, capsys, source, cycle, hours, cadence, window):
    config, namelist, said = _config(tmp_path, capsys, "--source", source, "--cycle", cycle, "--hours", str(hours))
    assert (config["fetch"]["cadence"], config["fetch"]["hours"]) == (cadence, window)
    assert f"interval_seconds = {cadence * 3600}," in namelist
    assert ("weather every hour" in said) == (cadence == 1)
    if source == "era5":
        assert config["case_data"]["forcing_interval_s"] == 3600.0


def test_the_line_says_what_the_hourly_download_costs(tmp_path, capsys):
    _, _, said = _config(tmp_path, capsys, "--source", "gfs", "--cycle", "2026-12-20T12", "--hours", "24")
    line = next(row for row in said.splitlines() if row.startswith("edges: "))
    assert "GFS weather every hour (25 times, about " in line and "--cadence 3 takes 9 times, about " in line


def test_a_named_spacing_is_kept(tmp_path, capsys):
    config, namelist, said = _config(
        tmp_path, capsys, "--source", "gfs", "--cycle", "2026-12-20T12", "--hours", "24", "--cadence", "3")
    assert config["fetch"]["cadence"] == 3 and "interval_seconds = 10800," in namelist
    assert "weather every hour" not in said


def test_a_bare_fetch_takes_the_spacing_the_door_writes():
    assert fetch.container_forecast_hours("gfs", 4) == (0, 1, 2, 3, 4)
    assert fetch.container_forecast_hours("gfs", 126)[:3] == (0, 3, 6)
    assert fetch.container_forecast_hours("gfs", 6, cycle="2019-06-01T00") == (0, 3, 6)
    # The NCEI copies are 3-hourly at any date.
    assert fetch.container_forecast_hours("gfs", 6, cycle="2023-06-01T00", transport="ncei-0p5") == (0, 3, 6)
    assert fetch.default_fetch_cadence("era5") == 1
    assert fetch.default_fetch_cadence("era5", product="ensemble_members") == 6
    assert fetch.default_fetch_cadence("gdas") == 1 and fetch.default_fetch_cadence("hrrr") == 1


def test_a_table_with_no_cadence_is_priced_at_what_its_fetch_takes():
    table = {"source": "gfs", "cycle": "2026-12-20T12", "hours": 24}
    assert recorded_forcing_interval_seconds({"fetch": table}) == 3600.0
    assert recorded_forcing_interval_seconds({"fetch": {**table, "hours": 240}}) == 10800.0
    assert recorded_forcing_interval_seconds({"fetch": {**table, "cycle": "2019-06-01T00"}}) == 10800.0


def test_every_other_source_keeps_its_own_spacing():
    from woof.source_adapters import source_adapters
    finer = {row.source_id for row in source_adapters()
             if default_edge_interval_seconds(row.source_id, hours=24, cycle=datetime(2026, 12, 20, 12))
             != row.forcing_interval_seconds}
    assert finer == {"gfs", "era5"}


def test_a_storm_run_is_priced_at_the_spacing_it_downloads():
    """`woof cyclone-setup` read only a coarser ladder: an hourly fetch table
    was written beside a 3-hourly namelist and a 6-hourly [case_data]."""
    from woof.cyclone_setup import _forcing_interval

    assert _forcing_interval("gfs", cycle="2026090500", start_hour=0, hours=24) == 3600.0
    assert _forcing_interval("gfs", cycle="2026090500", start_hour=0, hours=119) == 3600.0
    assert _forcing_interval("gfs", cycle="2026090500", start_hour=0, hours=240) == 10800.0
    assert _forcing_interval("era5", cycle="2020010100", start_hour=0, hours=24) == 3600.0
