"""The met_em door: WRF's delayed nest, and ``--tiles``.

Two gaps an outside runner mapped against the 3.0.13 wheel:

1. ``woof run --met-em`` and ``woof check --met-em`` refused a nest whose
   ``namelist.input start_*`` is later than d01's (WRF's delayed nest with
   ``fine_input_stream = 2``): the door wrote the ROOT's start for every
   domain into the namelist.wps it synthesizes, so the importer refused a
   "per-domain start mismatch" against a file the user never wrote, and it
   then required every domain's met_em series to begin at the root start.
2. ``woof run --met-em`` had no way to turn on ``[tiles]``.

CPU only: the met_em layout is read from the runner's real case (attributes
copied from metgrid's own files, d01 9 km 121x101, d02 3 km 151x121 at
i/j_parent_start 36/31); no file is decoded and no card is opened.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import metem_door

LAYOUT = {
    1: dict(nx=120, ny=100, GRID_ID=1.0, PARENT_ID=1.0, I_PARENT_START=1.0, J_PARENT_START=1.0,
            PARENT_GRID_RATIO=1.0, DX=9000.0, DY=9000.0, CEN_LAT=38.0000114440918),
    2: dict(nx=150, ny=120, GRID_ID=2.0, PARENT_ID=1.0, I_PARENT_START=36.0, J_PARENT_START=31.0,
            PARENT_GRID_RATIO=3.0, DX=3000.0, DY=3000.0, CEN_LAT=38.000022888183594),
}

NAMELIST = """&time_control
 run_days = 0, run_hours = 4, run_minutes = 0, run_seconds = 0,
 start_year = 2026, 2026, start_month = 03, 03, start_day = 02, 02,
 start_hour = 12, {d02_hour}, start_minute = 00, 00, start_second = 00, 00,
 end_year = 2026, 2026, end_month = 03, 03, end_day = 02, 02,
 end_hour = 16, 16, end_minute = 00, 00, end_second = 00, 00,
 interval_seconds = 10800,
 input_from_file = .true., .true.,
 fine_input_stream = {stream}, {stream},
 history_interval = 15, 60,
 frames_per_outfile = 1, 1,
 restart = .false., restart_interval = 60,
 io_form_history = 2, io_form_restart = 2, io_form_input = 2, io_form_boundary = 2,
/
&domains
 time_step = 45,
 max_dom = {max_dom},
 e_we = 121, 151, e_sn = 101, 121, e_vert = 45, 45,
 p_top_requested = 5000,
 num_metgrid_levels = 34, num_metgrid_soil_levels = 4,
 dx = 9000, 3000, dy = 9000, 3000,
 grid_id = 1, 2, parent_id = 0, 1,
 i_parent_start = 1, 36, j_parent_start = 1, 31,
 parent_grid_ratio = 1, 3, parent_time_step_ratio = 1, 3,
 feedback = 0, smooth_option = 0,
/
&physics
 mp_physics = 8, 8,
 ra_lw_physics = 4, 4, ra_sw_physics = 4, 4, radt = 9, 9,
 bl_pbl_physics = 1, 1, sf_sfclay_physics = 1, 1, sf_surface_physics = 2, 2,
 bldt = 0, 0, cu_physics = 1, 0, cudt = 5, 5,
 isfflx = 1, ifsnow = 1, icloud = 1, surface_input_source = 1,
 num_soil_layers = 4, num_land_cat = 21, sf_urban_physics = 0, 0,
/
&dynamics
 hybrid_opt = 2, w_damping = 0, diff_opt = 1, 1, km_opt = 4, 4, diff_6th_opt = 0, 0,
 diff_6th_factor = 0.12, 0.12, base_temp = 290., damp_opt = 3, zdamp = 5000., 5000.,
 dampcoef = 0.2, 0.2, khdif = 0, 0, kvdif = 0, 0, non_hydrostatic = .true., .true.,
 moist_adv_opt = 1, 1, scalar_adv_opt = 1, 1, gwd_opt = 0,
/
&bdy_control
 spec_bdy_width = 5, specified = .true.,
/
&namelist_quilt
 nio_tasks_per_group = 0, nio_groups = 1,
/
"""


def _one_domain(text):
    """The namelist cut to d01's column (max_dom = 1 refuses a second value)."""
    import re
    out = []
    for line in text.splitlines():
        if "=" in line and "," in line and not line.strip().startswith("&"):
            parts = re.split(r",\s*(?=[a-z_0-9]+\s*=)", line.strip().rstrip(","))
            kept = []
            for part in parts:
                key, value = part.split("=", 1)
                kept.append(f"{key.strip()} = {value.split(',')[0].strip()}")
            line = " " + ", ".join(kept) + ","
        out.append(line)
    return "\n".join(out) + "\n"


def _case(tmp_path, monkeypatch, *, d02_hour=15, stream=2, d02_files=("15",), max_dom=2,
          d01_files=("12", "15", "18")):
    directory = tmp_path / "metgrid"
    directory.mkdir()
    text = NAMELIST.format(d02_hour=d02_hour, stream=stream, max_dom=max_dom)
    if max_dom == 1:
        text = _one_domain(text)
    (directory / "namelist.input").write_text(text, encoding="utf-8")
    for hour in d01_files:
        (directory / f"met_em.d01.2026-03-02_{hour}:00:00.nc").write_bytes(b"")
    if max_dom > 1:
        for hour in d02_files:
            (directory / f"met_em.d02.2026-03-02_{hour}:00:00.nc").write_bytes(b"")

    def metadata(path):
        gid = int(path.name.split(".")[1][1:])
        layout = dict(LAYOUT[gid])
        nx, ny = layout.pop("nx"), layout.pop("ny")
        attributes = dict(layout, MAP_PROJ=1.0, CEN_LON=-97.0, TRUELAT1=30.0, TRUELAT2=60.0,
                          STAND_LON=-97.0, MOAD_CEN_LAT=38.0000114440918, POLE_LAT=90.0,
                          POLE_LON=0.0, MMINLU="MODIFIED_IGBP_MODIS_NOAH", NUM_LAND_CAT=21.0)
        _, time = metem_door.parse_met_em_name(path)
        return SimpleNamespace(path=path, global_attributes=attributes, nx=nx, ny=ny,
                               start_date=time.strftime("%Y-%m-%d_%H:%M:%S"),
                               variables={"LAI12M": (1, 12, ny, nx)})

    monkeypatch.setattr(metem_door, "_metadata", metadata)
    monkeypatch.setattr(metem_door, "met_em_source_top_pressure_pa", lambda path: 1000.0)
    return directory


# ---- GAP 1: WRF's delayed nest ----------------------------------------------

def test_a_delayed_stream_2_nest_is_accepted_and_born_from_its_parent(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch)
    run = metem_door.resolve_metem_run(directory)
    exp = run.experiment
    assert exp.start_time.isoformat() == "2026-03-02T12:00:00"
    assert exp.domain_start_time(2).isoformat() == "2026-03-02T15:00:00"
    (nest,) = run.delayed_nests
    assert (nest.grid_id, nest.parent_id, nest.birth) == (2, 1, metem_door.NEST_BIRTH_PARENT)
    assert "born from d01's state" in nest.sentence(exp.start_time)
    assert run.paths[2][0].name == "met_em.d02.2026-03-02_15:00:00.nc"
    # The importer's "own analysis" sentence does not describe this door's
    # run: the key is booked as honoured instead.
    assert not [item for item in run.substitution_report.substitutions
                if item.key == "fine_input_stream"]
    (row,) = [row for row in run.substitution_report.fixed if row.key == "fine_input_stream"]
    assert "honoured for d02" in row.reason


def test_a_column_with_both_kinds_of_nest_books_them_apart(tmp_path):
    # d02 starts with d01 and d03 an hour later, every entry 2: a common WRF
    # namelist.  One sentence for both would record two sources for d03.
    import re
    import tomllib
    from woof.experiment import build_experiment
    from woof.namelist_import import import_namelists
    from woof.wrfinput_door import synthesize_wps_namelist

    def third(line):
        parts = re.split(r",\s*(?=[a-z_0-9]+\s*=)", line.strip().rstrip(","))
        return " " + ", ".join(
            part if len(values := part.split("=", 1)[1].split(",")) < 2
            else part.rstrip() + "," + values[-1] for part in parts) + ","
    text = "\n".join(third(line) if "=" in line and not line.strip().startswith("&") else line
                     for line in NAMELIST.format(d02_hour=12, stream=2, max_dom=3).splitlines()) + "\n"
    for old, new in (("start_hour = 12, 12, 12", "start_hour = 12, 12, 13"),
                     ("parent_id = 0, 1, 1", "parent_id = 0, 1, 2"),
                     ("grid_id = 1, 2, 2", "grid_id = 1, 2, 3"),
                     ("dx = 9000, 3000, 3000", "dx = 9000, 3000, 1000"),
                     ("dy = 9000, 3000, 3000", "dy = 9000, 3000, 1000")):
        assert old in text, old
        text = text.replace(old, new)
    layout = {**LAYOUT, 3: dict(LAYOUT[2], GRID_ID=3.0, PARENT_ID=2.0, DX=1000.0, DY=1000.0)}
    items = {}
    for gid, row in layout.items():
        attributes = dict(row, MAP_PROJ=1.0, CEN_LON=-97.0, TRUELAT1=30.0, TRUELAT2=60.0,
                          STAND_LON=-97.0)
        items[gid] = SimpleNamespace(
            path=Path(f"met_em.d{gid:02d}.2026-03-02_12:00:00.nc"), grid_id=gid,
            start_date="2026-03-02_12:00:00", global_attributes=attributes,
            nx=attributes.pop("nx"), ny=attributes.pop("ny"))
    (tmp_path / "namelist.wps").write_text(synthesize_wps_namelist(items, start_dates=False))
    (tmp_path / "namelist.input").write_text(text)

    def book(**kw):
        return import_namelists(tmp_path / "namelist.wps", tmp_path / "namelist.input",
                                landuse_identity={"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "NUM_LAND_CAT": 21},
                                metgrid_initialization=True, **kw)
    toml, report = book(delayed_nest_parent_birth=True)
    exp = build_experiment(tomllib.loads(toml), source="test")
    assert exp.domain_start_time(3).isoformat() == "2026-03-02T13:00:00"
    (row,) = [row for row in report.fixed if row.key == "fine_input_stream"]
    assert "honoured for d03" in row.reason and "d02" not in row.reason.split(":")[0]
    (declared,) = [row for row in report.substitutions if row.key == "fine_input_stream"]
    assert "domains [1, 2]" in declared.reason
    # Every other door keeps the one declared divergence.
    plain_toml, plain = book()
    assert plain_toml == toml
    (declared,) = [row for row in plain.substitutions if row.key == "fine_input_stream"]
    assert "domains [1, 2, 3]" in declared.reason
    assert not [row for row in plain.fixed if row.key == "fine_input_stream"]


def test_a_parent_born_nest_need_not_start_on_a_forcing_time(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("13",))
    (nest,) = metem_door.resolve_metem_run(directory).delayed_nests
    assert nest.start_time.isoformat() == "2026-03-02T13:00:00"


def test_a_stream_0_nest_off_a_forcing_time_is_refused_at_plan_review(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("13",), stream=0)
    with pytest.raises(ValueError, match="Set fine_input_stream = 2"):
        metem_door.resolve_metem_run(directory)


def test_met_em_files_before_the_nest_start_are_left_out(tmp_path, monkeypatch):
    # What a second metgrid run in the same directory leaves behind.
    directory = _case(tmp_path, monkeypatch, d02_files=("12", "15"))
    run = metem_door.resolve_metem_run(directory)
    assert [path.name for path in run.paths[2]] == ["met_em.d02.2026-03-02_15:00:00.nc"]


def test_a_delayed_nest_whose_met_em_is_missing_at_its_start_is_refused_by_file(
        tmp_path, monkeypatch):
    # d02 starts 13Z but metgrid wrote d02 only at 15Z (case2d/nest2late's shape).
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("15",))
    with pytest.raises(ValueError) as refused:
        metem_door.resolve_metem_run(directory)
    message = str(refused.value)
    assert "met_em.d02.2026-03-02_13:00:00.nc" in message
    assert "which is not there" in message
    assert "2026-03-02_15:00:00" in message
    assert "per-domain start mismatch" not in message


def test_a_delayed_nest_with_met_em_only_at_the_root_start_is_refused_by_file(
        tmp_path, monkeypatch):
    # case2d/nest2late: d02 met_em at 12Z, d02 start_* 13Z.
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("12",))
    with pytest.raises(ValueError, match=r"met_em\.d02\.2026-03-02_13:00:00\.nc"):
        metem_door.resolve_metem_run(directory)


def test_a_delayed_stream_0_nest_starts_from_its_own_met_em(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, stream=0)
    run = metem_door.resolve_metem_run(directory)
    assert run.experiment.domain_start_time(2).isoformat() == "2026-03-02T15:00:00"
    (nest,) = run.delayed_nests
    assert nest.birth == metem_door.NEST_BIRTH_OWN_INPUT
    assert run.paths[2][0].name == "met_em.d02.2026-03-02_15:00:00.nc"


def test_a_concurrent_nest_is_unchanged(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d02_hour=12, d02_files=("12",))
    run = metem_door.resolve_metem_run(directory)
    assert run.experiment.domain_start_time(2) == run.experiment.start_time
    assert run.delayed_nests == ()
    # Stream 2 on a nest that starts with its parent keeps the importer's
    # declared divergence, as before.
    assert "fine_input_stream" in [item.key for item in run.substitution_report.substitutions]
    assert "[tiles]" not in run.toml_text


def test_the_root_still_needs_met_em_at_its_own_start(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d01_files=("15", "18"))
    with pytest.raises(ValueError, match="met_em must start at the namelist start"):
        metem_door.resolve_metem_run(directory)


def test_the_synthesized_wps_namelist_can_leave_the_start_to_namelist_input():
    from woof.wrfinput_door import synthesize_wps_namelist
    item = SimpleNamespace(path=Path("met_em.d01.2026-03-02_12:00:00.nc"), grid_id=1,
                           start_date="2026-03-02_12:00:00",
                           global_attributes=dict(LAYOUT[1], MAP_PROJ=1.0, CEN_LON=-97.0,
                                                  TRUELAT1=30.0, TRUELAT2=60.0, STAND_LON=-97.0),
                           nx=120, ny=100)
    assert "start_date" in synthesize_wps_namelist({1: item})
    assert "start_date" not in synthesize_wps_namelist({1: item}, start_dates=False)


def _initializer(monkeypatch, **kwargs):
    import woof.case_data as case_data
    from woof.metem_forecast import MetemInitialization
    monkeypatch.setattr(case_data, "trace_gas_overrides_from_config", lambda *a, **k: None)
    inputs = SimpleNamespace(boundaries=None, experiment_config=None,
                             authority_sha256={"experiment_config": None})
    return MetemInitialization(inputs, **kwargs)


def test_only_a_parent_born_nest_is_free_of_the_forcing_seam(monkeypatch):
    from datetime import datetime
    start = datetime(2026, 3, 2, 15)
    nests = (metem_door.DelayedNest(2, 1, start, 2, metem_door.NEST_BIRTH_PARENT, Path("a")),
             metem_door.DelayedNest(3, 1, start, 0, metem_door.NEST_BIRTH_OWN_INPUT, Path("b")))
    assert _initializer(monkeypatch, delayed_nests=nests).live_born_children == (2,)
    assert _initializer(monkeypatch).live_born_children == ()


def test_run_seconds_must_reach_every_nest():
    from datetime import datetime, timedelta
    from woof.metem_forecast import refuse_nest_after_window
    start = datetime(2026, 3, 2, 12)
    nest = metem_door.DelayedNest(2, 1, start + timedelta(hours=3), 2, "parent", Path("m"))
    run = SimpleNamespace(experiment=SimpleNamespace(start_time=start), delayed_nests=(nest,))
    refuse_nest_after_window(run, 3 * 3600 + 45)
    with pytest.raises(ValueError, match="at or before d02 starts"):
        refuse_nest_after_window(run, 3 * 3600)


# ---- GAP 2: --tiles ------------------------------------------------------------

@pytest.mark.parametrize("mode", ["on", "auto"])
def test_tiles_writes_the_table_the_toml_door_reads(tmp_path, monkeypatch, mode):
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    run = metem_door.resolve_metem_run(directory, tiles=mode)
    assert f'[tiles]\nmode = "{mode}"' in run.toml_text
    assert run.experiment.tiles.mode == mode and run.experiment.tiles.enabled
    assert run.tiles == mode


def test_no_tiles_flag_leaves_the_run_unchanged(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    plain = metem_door.resolve_metem_run(directory)
    assert "[tiles]" not in plain.toml_text
    assert plain.tiles is None
    assert not (getattr(plain.experiment, "tiles", None) and plain.experiment.tiles.enabled)
    assert metem_door.with_tiles_table(plain.toml_text, None) == plain.toml_text


def test_with_tiles_table_refuses_a_bad_mode_and_a_second_table():
    with pytest.raises(ValueError, match="--tiles must be one of"):
        metem_door.with_tiles_table("x = 1\n", "off")
    with pytest.raises(ValueError, match="already carries a \\[tiles\\] table"):
        metem_door.with_tiles_table('[tiles]\nmode = "on"\n', "auto")


def _run_args(*tokens):
    from woof import cli
    return cli.build_parser().parse_args(["run", *tokens])


def test_run_takes_tiles_on_met_em_only():
    args = _run_args("--met-em", "m", "--tiles", "auto")
    assert args.tiles == "auto"
    assert _run_args("--met-em", "m").tiles is None


def test_the_met_em_worker_parser_forwards_tiles(monkeypatch):
    from woof import metem_forecast, provenance_gate
    forwarded = []
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    monkeypatch.setattr(metem_forecast, "run_metem_forecast",
                        lambda *a, **kw: forwarded.append(kw) or 0)
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o", "--tiles", "on"]) == 0
    assert forwarded[-1]["tiles"] == "on"
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o"]) == 0
    assert "tiles" not in forwarded[-1]


def test_import_namelist_tiles_writes_the_table(tmp_path, monkeypatch):
    from woof import cli
    import woof.namelist_import as importer
    monkeypatch.setattr(importer, "import_namelists",
                        lambda *a, **k: ('[experiment]\nname = "x"\n',
                                         SimpleNamespace(format=lambda: "report")))
    wps = tmp_path / "namelist.wps"
    nml = tmp_path / "namelist.input"
    wps.write_text("&share\n/\n")
    nml.write_text("&time_control\n/\n")
    out = tmp_path / "big.toml"
    assert cli.main(["import-namelist", str(wps), str(nml), "--output", str(out),
                     "--tiles", "auto"]) == 0
    assert '[tiles]\nmode = "auto"' in out.read_text(encoding="utf-8")
    plain = tmp_path / "plain.toml"
    assert cli.main(["import-namelist", str(wps), str(nml), "--output", str(plain)]) == 0
    assert "[tiles]" not in plain.read_text(encoding="utf-8")


def test_the_met_em_initializer_offers_the_store_direct_restore(monkeypatch):
    # What lets the prepared tree restore a streamed met_em domain straight
    # into the host store (as the TOML [tiles] route does) instead of
    # holding its whole state on the card beside the tile buffers.
    door = _initializer(monkeypatch)
    bundle = SimpleNamespace(fractional_seaice=True, isoilwater=14,
                             geog_selection=SimpleNamespace(
                                 landuse_global_attrs=lambda: {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH"}))
    domain = SimpleNamespace(grid_id=1)
    assert door.store_physics(SimpleNamespace(sst_update=0), domain, bundle) == {
        "fractional_seaice": True, "isoilwater": 14}
    with pytest.raises(ValueError, match="d01 would stream: sst_update = 1"):
        door.store_physics(SimpleNamespace(sst_update=1), domain, bundle)
    assert door.store_landuse_attrs(bundle) == {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH"}


@pytest.mark.parametrize("key,value", [("dfi_opt", 3), ("sst_update", 1)])
def test_tiles_on_refuses_what_no_tile_can_run(key, value):
    run = dict(dfi_opt=0, sst_update=0)
    exp = SimpleNamespace(domains=(SimpleNamespace(grid_id=1, run=SimpleNamespace(**run)),))
    metem_door.refuse_unstreamable(exp)
    run[key] = value
    exp = SimpleNamespace(domains=(SimpleNamespace(grid_id=1, run=SimpleNamespace(**run)),))
    with pytest.raises(ValueError, match=f"--tiles on: .*{key} = {value}"):
        metem_door.refuse_unstreamable(exp)


def _fallback_tree(**run):
    from woof.core import streaming
    fields = dict(dfi_opt=0, sst_update=0)
    fields.update(run)
    domain = SimpleNamespace(run=SimpleNamespace(**fields), tiles=None)
    from dataclasses import make_dataclass
    tree = make_dataclass("Tree", ["root", "domains", "tiles"])
    return tree(domain, (domain,), streaming.OFF)


def test_a_tree_that_does_not_fit_streams_store_direct_when_a_nest_starts_late(capsys):
    from woof import prepared_domain_tree_forecast as tree
    gib = 2**30
    refusal = SimpleNamespace(free_bytes=10 * gib, need_bytes=20 * gib, terms={"model state": 6 * gib})
    plain = tree._external_door_streams(_fallback_tree(), object(), refusal)
    assert plain.tiles.mode == "auto" and plain.tiles.vram_budget_bytes == 4 * gib
    late = tree._external_door_streams(_fallback_tree(), object(), refusal, store_direct=True)
    assert late.tiles.mode == "auto" and late.tiles.vram_budget_bytes is None
    # A tile cannot bind the whole domain's SST planes: the card's refusal stands.
    assert tree._external_door_streams(_fallback_tree(sst_update=1), object(), refusal) is None


def _check_args(*tokens):
    import argparse
    from woof.core import preflight as pf
    from woof.ingest.preflight import register_cli as ingest_register
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pf.register_cli(sub)
    ingest_register(sub)
    return parser.parse_args(["check", *tokens])


def test_check_met_em_prices_the_tiles_the_run_would_write(monkeypatch, tmp_path, capsys):
    from woof import cli
    seen = []

    def resolve(path, **kw):
        seen.append(kw)
        raise ValueError("resolved")

    monkeypatch.setattr("woof.metem_door.resolve_metem_run", resolve)
    assert cli.combined_check_main(_check_args("--met-em", str(tmp_path), "--tiles", "on")) == 2
    assert seen[-1] == {"tiles": "on", "tiles_vram_gib": None}
    assert cli.combined_check_main(_check_args("--met-em", str(tmp_path), "--tiles", "auto",
                                               "--tiles-vram-gib", "12")) == 2
    assert seen[-1] == {"tiles": "auto", "tiles_vram_gib": 12.0}
    assert cli.combined_check_main(_check_args("--met-em", str(tmp_path))) == 2
    assert seen[-1] == {}
    config = tmp_path / "x.toml"
    config.write_text("")
    assert cli.combined_check_main(_check_args(str(config), "--tiles", "auto")) == 2
    assert "a CONFIG is priced with its own [tiles] table" in capsys.readouterr().err


def test_tiles_vram_gib_bounds_the_planner_in_the_same_table(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    run = metem_door.resolve_metem_run(directory, tiles="auto", tiles_vram_gib=12.5)
    assert f'[tiles]\nmode = "auto"\nvram_budget_bytes = {int(12.5 * 2**30)}' in run.toml_text
    assert run.experiment.tiles.vram_budget_bytes == int(12.5 * 2**30)
    with pytest.raises(ValueError, match="give --tiles too"):
        metem_door.with_tiles_table("x = 1\n", None, vram_gib=4.0)
    with pytest.raises(ValueError, match="positive number of GiB"):
        metem_door.with_tiles_table("x = 1\n", "on", vram_gib=0.0)


def test_the_worker_and_the_run_door_carry_tiles_vram_gib(monkeypatch):
    from woof import metem_forecast, provenance_gate
    forwarded = []
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    monkeypatch.setattr(metem_forecast, "run_metem_forecast",
                        lambda *a, **kw: forwarded.append(kw) or 0)
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o", "--tiles", "auto",
                                "--tiles-vram-gib", "12"]) == 0
    assert forwarded[-1]["tiles"] == "auto" and forwarded[-1]["tiles_vram_gib"] == 12.0
    args = _run_args("--met-em", "m", "--tiles", "on", "--tiles-vram-gib", "9.5")
    assert args.tiles_vram_gib == 9.5


def test_the_door_reserves_the_streamed_peak_for_a_tiled_run(monkeypatch):
    # `woof run --met-em DIR --tiles auto` on 3 km 1000x800x45 was refused at
    # the door against its 28.5 GiB resident envelope on a 24 GiB card whose
    # streamed plan needs about 11 GiB.
    import woof.core.preflight as preflight
    import woof.core.streaming as streaming
    import woof.core.mynn_pbl_scratch as mynn
    from woof import supervisor
    from woof.core.streaming import StreamingOptions
    gib = 2**30
    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda: {"total_bytes": 24 * gib})
    monkeypatch.setattr(preflight, "profile_from_device_probe", lambda probe: SimpleNamespace(name="card"))
    monkeypatch.setattr(streaming, "planner_machine", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(mynn, "card_from_device_probe", lambda probe: None)
    monkeypatch.setattr(preflight, "admission_estimate",
                        lambda exp, **kw: SimpleNamespace(peak_envelope_bytes=28 * gib))
    monkeypatch.setattr(preflight, "streamed_forecast_envelope",
                        lambda exp, **kw: SimpleNamespace(peak_vram_bytes=11 * gib))
    tiled = SimpleNamespace(tiles=StreamingOptions(mode="auto"))
    plain = SimpleNamespace(tiles=None)
    assert supervisor.priced_reservation_bytes(tiled) == 11 * gib
    assert supervisor.priced_reservation_bytes(plain) == 28 * gib
