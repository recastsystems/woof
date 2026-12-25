"""A configuration made from WRF namelists runs once a source is named: go --source and import-namelist --source."""

from __future__ import annotations

import tomllib
from argparse import Namespace

import pytest

from woof import cli, config_source
from woof.domain_wizard import experiment_from_text
from woof.ensemble import wofs_recipe

WPS = """&share
 wrf_core = 'ARW', max_dom = 2,
 start_date = '2026-07-28_{hour}:00:00','2026-07-28_{hour}:00:00',
 end_date = '2026-07-29_00:00:00','2026-07-29_00:00:00',
 interval_seconds = 3600,
/
&geogrid
 parent_id = 1, 1, parent_grid_ratio = 1, 3, i_parent_start = 1, 40, j_parent_start = 1, 38,
 e_we = 121, 121, e_sn = 113, 112, dx = 6000, dy = 6000, map_proj = 'lambert',
 ref_lat = {lat}, ref_lon = {lon}, truelat1 = 30.0, truelat2 = 50.0, stand_lon = {lon},
/
"""
INPUT = """&time_control
 run_hours = {hours},
 start_year = 2026, 2026, start_month = 07, 07, start_day = 28, 28, start_hour = {hour}, {hour},
 interval_seconds = 3600, input_from_file = .true., .true., history_interval = 60, 60,
/
&domains
 time_step = 30, max_dom = 2, e_we = 121, 121, e_sn = 113, 112, e_vert = 9, 9,
 eta_levels = 1.0, 0.9, 0.8, 0.7, 0.6, 0.45, 0.3, 0.15, 0.0,
 p_top_requested = 5000, dx = 6000, dy = 6000, grid_id = 1, 2, parent_id = 0, 1,
 i_parent_start = 1, 40, j_parent_start = 1, 38, parent_grid_ratio = 1, 3, parent_time_step_ratio = 1, 3,
 feedback = 0,
/
&physics
 mp_physics = 8, 8, cu_physics = 0, 0, ra_lw_physics = 4, 4, ra_sw_physics = 4, 4, radt = 10, 10,
 bl_pbl_physics = 1, 1, sf_sfclay_physics = 1, 1, sf_surface_physics = 2, 2, num_soil_layers = 4,
/
&dynamics
 diff_opt = 1, 1, km_opt = 4, 4,
/
&bdy_control
 spec_bdy_width = 5, specified = .true.,
/
"""


def _pair(folder, *, lat=40.0, lon=-97.0, hour="06", hours=6):
    wps, inp = folder / "namelist.wps", folder / "namelist.input"
    wps.write_text(WPS.format(lat=lat, lon=lon, hour=hour))
    inp.write_text(INPUT.format(hour=hour, hours=hours))
    return str(wps), str(inp)


def _import(folder, capsys, *extra, name="storm.toml", **where):
    code = cli.main(["import-namelist", *_pair(folder, **where), "--output", str(folder / name), *extra])
    return code, folder / name, capsys.readouterr()


def test_the_import_ends_with_the_command_that_runs_it(tmp_path, capsys):
    code, config, said = _import(tmp_path, capsys)
    assert code == 0 and "fetch" not in tomllib.loads(config.read_text())
    assert f"Next: woof go {config} --source hrrr\n" in said.out
    # Outside HRRR's area the command names a model that reaches it.
    _, config, said = _import(tmp_path, capsys, name="italy.toml", lat=45.0, lon=10.0)
    assert f"Next: woof go {config} --source gfs\n" in said.out


def test_the_import_writes_the_source_it_is_given(tmp_path, capsys):
    code, config, said = _import(tmp_path, capsys, "--source", "hrrr")
    fetch = tomllib.loads(config.read_text())["fetch"]
    assert code == 0 and said.out.rstrip().endswith(f"Next: woof go {config}")
    assert (fetch["source"], fetch["cycle"], fetch["hours"]) == ("hrrr", "2026-07-28T06", 6)
    south, west, north, east = (float(v) for v in fetch["area"].split(","))
    assert south < 37.0 and north > 43.0 and west < -101.0 and east > -93.0
    code, config, said = _import(tmp_path, capsys, "--source", "hrrr", name="po.toml", lat=45.0, lon=10.0)
    assert code == 2 and not config.exists() and "does not cover this domain" in said.err


def test_go_takes_the_source_and_leaves_the_users_file_alone(tmp_path, capsys):
    _, config, _ = _import(tmp_path, capsys)
    before = config.read_bytes()
    for _ in range(2):          # the same command twice
        args = Namespace(config=config, source="gfs")
        wofs_recipe.prepare_launch(args)
        assert args.config == tmp_path / "storm-gfs.toml" and args.source is None
    assert config.read_bytes() == before
    written = args.config.read_text()
    assert written.startswith(before.decode().rstrip("\n"))
    assert tomllib.loads(written)["fetch"]["cycle"] == "2026-07-28T06"
    # The file that names gfs takes --source gfs as said already, and no other source.
    args = Namespace(config=tmp_path / "storm-gfs.toml", source="gfs")
    wofs_recipe.prepare_launch(args)
    assert args.config == tmp_path / "storm-gfs.toml"
    with pytest.raises(wofs_recipe.LadderRefusal, match="already owns its source"):
        wofs_recipe.prepare_launch(Namespace(config=tmp_path / "storm-gfs.toml", source="hrrr"))


def test_a_start_between_runs_and_a_long_forecast_take_an_earlier_run(tmp_path, capsys):
    """GFS runs every six hours; HRRR's runs of most hours end after 18."""
    _, config, _ = _import(tmp_path, capsys, hour="08", hours=30)
    experiment = experiment_from_text(config.read_text(), source=str(config))
    gfs = config_source.fetch_table_for(experiment, "gfs")
    assert (gfs["cycle"], gfs["forecast_start_hour"], gfs["hours"]) == ("2026-07-28T06", 2, 30)
    hrrr = config_source.fetch_table_for(experiment, "hrrr")
    assert (hrrr["cycle"], hrrr["forecast_start_hour"], hrrr["hours"]) == ("2026-07-28T06", 2, 30)


def test_a_config_without_a_source_is_told_the_command(tmp_path, capsys):
    from woof.go_cli import NO_SOURCE
    assert "woof go storm.toml --source" in NO_SOURCE.format(config="storm.toml")
