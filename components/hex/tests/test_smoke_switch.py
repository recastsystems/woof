# SPDX-License-Identifier: Apache-2.0
"""``--smoke``: NOAA's smoke scheme with RAVE's fires."""
import json
import types
from datetime import datetime, timezone

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import smoke_inputs
from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal


def utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


def refused(*flags):
    return forecast_args_slot_refusal(list(flags), nominal_dx_m=3000.0)


def test_smoke_is_planned_on_an_rrfs_suite_and_refused_by_name_on_another():
    assert refused("--smoke", "--physics-suite=hrrrv5") is None
    assert refused("--smoke=observed", "--physics-suite=hrrrv5") is None
    said = refused("--smoke", "--physics-suite=convection_permitting")
    assert "convection_permitting suite does not carry" in said and "--physics-suite hrrrv5" in said
    assert "the default suite does not carry" in refused("--smoke")
    assert refused("--smoke", "--physics-suite=hrrrv5", "--samehost-devices=0,1") is None
    assert "one machine" in refused("--smoke", "--physics-suite=hrrrv5", "--hosts=a:0,b:0")
    assert "give one" in refused("--smoke", "--physics-suite=hrrrv5", "--physics=config_smoke_scheme=off")


def test_smoke_sets_noaas_settings_under_what_the_run_names():
    import argparse
    from woof.hex.forecast_door import add_forecast_arguments
    from woof.hex.mpasphys.forecast_v842 import native_route
    parser = argparse.ArgumentParser()
    add_forecast_arguments(parser)
    config, text = native_route(parser.parse_args(
        ["--smoke", "--physics-suite", "hrrrv5", "--physics", "plume_alpha=0.1"]), default_mode="correct")
    options = config.options
    assert (options["config_smoke_scheme"], options["num_chem"], options["ebb_dcycle"]) == ("on", 1, 1)
    assert (options["plumerise_opt"], options["drydep_opt"], options["pm_settling"], options["wetdep_ls_opt"]) == (1, 1, 1, 1)
    assert options["plume_alpha"] == 0.1 and config.active("smoke")
    plain, _ = native_route(parser.parse_args(["--physics-suite", "hrrrv5"]), default_mode="correct")
    assert not plain.active("smoke") and plain.options["num_chem"] == 0


def test_a_region_takes_the_bare_switch():
    from woof.hex.cli import build_parser
    from woof.hex.option_spellings import own_words
    words = own_words(build_parser(), ["regional", "--point", "45,-113", "--smoke", "--hours", "2"])
    assert "--forecast-arg=--smoke" in words
    words = own_words(build_parser(), ["regional", "--point", "45,-113", "--smoke", "observed"])
    assert "--forecast-arg=--smoke=observed" in words


def test_a_forecast_reads_only_fires_from_before_its_start():
    start = utc(2026, 8, 12, 20)
    for ahead, day, hour in ((0, 11, 20), (3, 11, 23), (4, 12, 0), (23, 12, 19), (24, 11, 20), (30, 12, 2)):
        valid = utc(2026, 8, 12 + (20 + ahead) // 24, (20 + ahead) % 24)
        assert smoke_inputs.source_hour(valid, start, "day-before") == utc(2026, 8, day, hour)
        assert smoke_inputs.source_hour(valid, start, "observed") == valid


def _mesh(path):
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as data:
        data.createDimension("nCells", 3)
        data.createVariable("areaCell", "f8", ("nCells",))[:] = [8e6, 9e6, 9e6]
        data.sphere_radius = 6371229.0


def _fires(tmp_path, missing=(), folder="fires"):
    _mesh(tmp_path / "mesh.nc")
    asked = []

    def fetch(row, stamp, path):
        asked.append(stamp)
        if stamp[:13] in missing:
            raise FileNotFoundError(f"no file for {stamp}")
        path.write_bytes(b"raw")

    def prepare(*, row, input, mesh, output, valid_time, max_distance_m):
        assert [v["species"] for v in row["variables"]] == ["smoke", "fire_power", "fire_energy"]
        assert 2000 < max_distance_m < 2500
        hour = float(valid_time[11:13])
        with netCDF4.Dataset(output, "w", format="NETCDF3_64BIT_DATA") as data:
            data.createDimension("nCells", 3)
            for name, units, value in (("smoke", "kg m-2 s-1", 1e-9 * hour), ("fire_power", "MW", hour),
                                       ("fire_energy", "MJ", 2 * hour)):
                variable = data.createVariable(name, "f4", ("nCells",))
                variable.units = units
                variable[:] = [0.0, value, 0.0]

    return smoke_inputs.Fires(mesh=tmp_path / "mesh.nc", folder=tmp_path / folder, start=utc(2026, 8, 12, 20),
                              choice="day-before", fetch=fetch, prepare=prepare), asked


class _Provider(types.SimpleNamespace):
    def __getitem__(self, pool):
        return self.pools[pool]


def _provider(ids=(1, 2, 3), calendar=None, **arguments):
    n = len(ids)
    held = {("emission_input", "e_bb_in"): np.zeros((1, 1, n), np.float32),
            ("diag_physics", "frp_in"): np.zeros(n, np.float32), ("diag_physics", "fre_in"): np.zeros(n, np.float32)}
    calendar = {} if calendar is None else calendar
    return _Provider(
        cp=np, native=types.SimpleNamespace(_authority=lambda pool, name, level: held[pool, name]),
        pools={"mesh": {"indexToCellID": np.asarray(ids, np.int32)}},
        session=types.SimpleNamespace(arguments=types.SimpleNamespace(calendar=calendar, **arguments))), held, calendar


def test_each_hours_fires_reach_the_scheme_in_its_own_units(tmp_path, capsys):
    pytest.importorskip("woof.netcdf_bridge")
    fires, asked = _fires(tmp_path, missing=("2026-08-11T21", "2026-08-10T21", "2026-08-09T21", "2026-08-08T21"))
    provider, held, calendar = _provider()
    try:
        fires.first()
        assert "1 of 3 cells burning, 20 MW" in capsys.readouterr().out
        calendar["current_date"] = "2026-08-12_20:00:00"
        fires.update(provider)
        np.testing.assert_allclose(held["emission_input", "e_bb_in"][0, 0], [0, 20.0, 0], rtol=1e-6)  # ug m-2 s-1
        np.testing.assert_allclose(held["diag_physics", "frp_in"], [0, 20e6, 0])                       # W
        np.testing.assert_allclose(held["diag_physics", "fre_in"], [0, 40e6, 0])                       # W s
        held["diag_physics", "frp_in"][:] = -1
        calendar["current_date"] = "2026-08-12_20:59:40"
        fires.update(provider)
        assert (held["diag_physics", "frp_in"] == -1).all()             # nothing moves between hours
        calendar["current_date"] = "2026-08-12_21:00:00"                # RAVE has no 21 UTC file on any of four days
        fires.update(provider)
        assert "keeps the fires of the hour before" in capsys.readouterr().err
        calendar["current_date"] = "2026-08-12_22:00:00"
        fires.update(provider)
        np.testing.assert_allclose(held["diag_physics", "frp_in"], [0, 22e6, 0])
    finally:
        fires._pool.shutdown()                                          # the hour prepared ahead is finished first
    assert asked[0] == "2026-08-11T20:00:00Z"
    read = json.loads((tmp_path / "fires/smoke-fires.json").read_text())["read"]
    assert [row.get("fires") for row in read] == ["2026-08-11_20", None, "2026-08-11_22"]
    assert "no file for" in read[1]["kept"]
    assert not list((tmp_path / "fires").glob("rave.*.nc"))              # the 5 MB downloads are not kept


def test_the_start_is_read_from_the_time_every_init_file_carries(tmp_path, monkeypatch):
    # A start made by `regional` or `init` has xtime and no config_start_time attribute.
    _mesh(tmp_path / "init.nc")
    with netCDF4.Dataset(tmp_path / "init.nc", "a") as data:
        data.createDimension("Time", 1)
        data.createDimension("StrLen", 64)
        data.createVariable("xtime", "S1", ("Time", "StrLen"))[:] = netCDF4.stringtochar(
            np.array(["2026-08-12_20:00:00".ljust(64)], "S64"))
    fires, asked = _fires(tmp_path)
    made = {}
    monkeypatch.setattr(smoke_inputs, "Fires", lambda **named: made.update(named) or fires)
    run = types.SimpleNamespace(smoke="day-before", init=tmp_path / "init.nc", grid=None, out=tmp_path / "out")
    smoke_inputs.start(run)
    smoke_inputs.stop()
    assert made["start"] == utc(2026, 8, 12, 20) and asked[0] == "2026-08-11T20:00:00Z"


def test_every_field_the_scheme_reads_with_these_settings_is_one_the_run_fills():
    # With any other fire cycle the scheme asks for the day-before averages and the ecology table, never frp_in.
    from woof.hex.mpasphys.rrfs import smoke_resident
    from woof.hex.mpasphys.forecast_v842 import native_route
    import argparse
    from woof.hex.forecast_door import add_forecast_arguments
    parser = argparse.ArgumentParser()
    add_forecast_arguments(parser)
    config, _ = native_route(parser.parse_args(["--smoke", "--physics-suite", "hrrrv5"]), default_mode="correct")
    scheme = smoke_resident.pinned(config)
    sizes = {"num_e_bb_in": 1, "num_e_ant_in": 0}
    active = {name for name in ("e_bb_in", "frp_in", "fre_in", "eco_id", "efs_smold", "frp_prev24", "hwp_prev24")
              if scheme._native_smoke_field_active(name, "from_mpas", config.options, sizes)}
    assert active == {"e_bb_in", "frp_in", "fre_in"}


def test_what_a_stopped_run_left_is_made_again_and_a_failure_is_not_another_days_fires(tmp_path, capsys):
    fires, asked = _fires(tmp_path)
    for name in ("fires.2026-08-11_20.nc.request.json", "fires.2026-08-11_20.nc", "rave.2026081120.nc.part"):
        (tmp_path / "fires" / name).write_text("half")
    try:
        assert fires.ask(utc(2026, 8, 12, 20)).result()["source"] == utc(2026, 8, 11, 20)
        assert asked == ["2026-08-11T20:00:00Z"] and not capsys.readouterr().err

        def broken(**_):
            raise RuntimeError("chemistry source decode failed (1)")

        fires._prepare = broken
        with pytest.raises(RuntimeError, match="decode failed"):
            fires.ask(utc(2026, 8, 12, 21)).result()
        assert asked[-1] == "2026-08-11T21:00:00Z"
    finally:
        fires.close()


def test_a_run_whose_first_hour_has_no_fires_file_says_so_before_it_starts(tmp_path):
    fires, _ = _fires(tmp_path, missing=tuple(f"2026-08-{day:02d}T20" for day in range(5, 13)))
    try:
        with pytest.raises(ValueError, match="no RAVE fire file for 2026-08-11 20 UTC"):
            fires.first()
    finally:
        fires.close()


def test_a_smoke_run_has_a_map_of_its_smoke(tmp_path):
    import numpy as np
    from woof.hex import smoke_inputs
    from woof.hex.chem_transport import product_slugs
    pm = np.array([[40.0, -1e-6, 9.0], [10.0, 0.0, 9.0]], np.float32)
    zgrid = np.array([[0.0, 0.0, 0.0], [100.0, 50.0, 1.0], [300.0, 90.0, 2.0]], np.float32)
    made = smoke_inputs.planes(pm, zgrid, 2)
    ground, column = made["smoke_surface_concentration"], made["smoke_column_mass"]
    assert ground[1:] == (("nCells",), "ug m-3") and ground[0].tolist() == [40.0, 0.0]
    assert column[1:] == (("nCells",), "kg m-2") and np.allclose(column[0], [6.0e-6, 0.0])
    assert product_slugs(tmp_path) == ()
    (tmp_path / smoke_inputs.FOLDER).mkdir()
    (tmp_path / smoke_inputs.FOLDER / smoke_inputs.RECORD).write_text("{}")
    assert product_slugs(tmp_path) == ("var:wrf_smoke_surface_concentration", "var:wrf_smoke_column_mass")


def test_the_planes_join_the_fields_the_history_already_adds(monkeypatch):
    import types
    import numpy as np
    from woof.hex import smoke_inputs
    fields = {("diag_physics", "PM2_5"): np.ones((2, 3), np.float32), ("mesh", "zgrid"): np.arange(9.0).reshape(3, 3)}
    layout = types.SimpleNamespace(dimensions={"nCells": 3}, fields=[{"pool": "diag_physics", "pool_name": "PM2_5"}])
    diagnostics = types.SimpleNamespace(cp=types.SimpleNamespace(asnumpy=np.asarray), authority=lambda *key: fields[key],
                                        session=types.SimpleNamespace(layout=layout))
    output = types.SimpleNamespace(extra_history=lambda: {"other": 1})
    smoke_inputs.attach_output(diagnostics, output)
    assert output.extra_history() == {"other": 1}
    monkeypatch.setattr(smoke_inputs, "_ACTIVE", object())
    smoke_inputs.attach_output(diagnostics, output)
    assert set(output.extra_history()) == {"other", *smoke_inputs.PLANES}


def test_each_card_of_a_split_run_takes_the_fires_of_its_own_cells(tmp_path):
    # THE BREAKAGE: --smoke was refused on several cards, and a card took the first cells of the mapped fires, whichever
    # cells it held.  Rank threads share the one Fires; each card reads its cells by their global ids.
    pytest.importorskip("woof.netcdf_bridge")
    fires, _ = _fires(tmp_path)
    calendar = {"current_date": "2026-08-12_20:00:00"}
    first, held_first, _ = _provider(ids=(3, 2), calendar=calendar)
    second, held_second, _ = _provider(ids=(2, 1), calendar=calendar)
    try:
        fires.first()
        fires.update(first)
        fires.update(second)
        np.testing.assert_allclose(held_first["diag_physics", "frp_in"], [0, 20e6])
        np.testing.assert_allclose(held_second["diag_physics", "frp_in"], [20e6, 0])
        np.testing.assert_allclose(held_second["emission_input", "e_bb_in"][0, 0], [20.0, 0], rtol=1e-6)
    finally:
        fires._pool.shutdown()
    read = json.loads((tmp_path / "fires/smoke-fires.json").read_text())["read"]
    assert [row["model_hour"] for row in read] == ["2026-08-12_20"]


def test_a_rank_process_reads_the_hours_rank_0_recorded(tmp_path, monkeypatch):
    # A rank process holds no Fires and its physics sees the pools' own argument object, not the command's flags: it
    # finds the folder in the environment it was started with, reads the file rank 0 recorded for the hour on its own
    # cells, and waits for an hour rank 0 has not recorded yet.
    pytest.importorskip("woof.netcdf_bridge")
    fires, _ = _fires(tmp_path, folder=smoke_inputs.FOLDER)
    calendar = {"current_date": "2026-08-12_20:00:00"}
    rank0, _, _ = _provider(calendar=calendar)
    rank1, held, _ = _provider(ids=(2,), calendar=calendar)
    try:
        fires.first()
        fires.update(rank0)
    finally:
        fires._pool.shutdown()
    monkeypatch.setattr(smoke_inputs, "_ACTIVE", None)
    monkeypatch.setattr(smoke_inputs, "_FOLLOWER", None)
    monkeypatch.delenv(smoke_inputs.FOLLOW_ENV, raising=False)
    smoke_inputs.update(rank1)
    assert (held["diag_physics", "frp_in"] == 0).all()                 # a run with no --smoke: nothing to follow
    monkeypatch.setenv(smoke_inputs.FOLLOW_ENV, str(tmp_path / smoke_inputs.FOLDER))
    smoke_inputs.update(rank1)
    np.testing.assert_allclose(held["diag_physics", "frp_in"], [20e6])
    calendar["current_date"] = "2026-08-12_21:00:00"
    follower = smoke_inputs.Follower(tmp_path / smoke_inputs.FOLDER, wait_seconds=0.3)
    with pytest.raises(RuntimeError, match="recorded no fires for 2026-08-12 21 UTC"):
        follower.update(rank1)


def test_the_planes_of_a_split_run_are_gathered_to_rank_0():
    import types
    from woof.hex import smoke_inputs
    fields = {("diag_physics", "PM2_5"): np.ones((2, 3), np.float32), ("mesh", "zgrid"): np.arange(9.0).reshape(3, 3)}
    layout = types.SimpleNamespace(dimensions={"nCells": 3, "nCellsSolve": 2},
                                   fields=[{"pool": "diag_physics", "pool_name": "PM2_5"}])
    diagnostics = types.SimpleNamespace(cp=types.SimpleNamespace(asnumpy=np.asarray), authority=lambda *key: fields[key],
                                        session=types.SimpleNamespace(layout=layout))
    sent = []
    comm = types.SimpleNamespace(gather=lambda packet, root=0: sent.append(packet) or [packet])
    execution = types.SimpleNamespace(comm=comm, rank=0, partition=types.SimpleNamespace(cell_l2g=np.array([4, 1, 0])),
                                      global_layout=types.SimpleNamespace(dimensions={"nCells": 5}))
    output = types.SimpleNamespace()
    smoke_inputs.attach_output(diagnostics, output, arguments=types.SimpleNamespace(smoke="observed"),
                               halo=types.SimpleNamespace(execution=execution))
    frame = output.extra_history()
    assert sent[0][2].tolist() == [4, 1]                                 # the two owned cells, by global index
    assert frame["smoke_surface_concentration"][0].tolist() == [0, 1, 0, 0, 1]


def test_the_hour_of_the_fires_at_a_step_that_is_no_whole_number_of_seconds():
    """At 14.4 s the calendar reads 20:59:59 on the hour: every hour took the fires of the hour before."""
    from types import SimpleNamespace
    from woof.hex.smoke_inputs import model_hour
    for stamp, hour in (("2026-08-12_20:59:59", 21), ("2026-08-12_21:00:00", 21), ("2026-08-12_21:59:45", 21)):
        provider = SimpleNamespace(session=SimpleNamespace(arguments=SimpleNamespace(calendar={"current_date": stamp})))
        assert model_hour(provider).hour == hour
