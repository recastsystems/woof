"""Regional orchestration receipts must survive unsuccessful stages."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import regional_door as door
from woof.hex.cli import build_parser
from woof.hex.errors import MpasPortError


def arguments(tmp_path):
    return build_parser().parse_args([
        "regional", "--point", "36.5,-97.5", "--cycle", "2024-05-06T18",
        "--hours", "3", "--work-dir", str(tmp_path / "run")])


@pytest.mark.parametrize("failure", [None, "returncode", "refusal", "exception"])
def test_receipt_records_stage_outcomes_and_restores_environment(tmp_path, monkeypatch, failure):
    args = arguments(tmp_path)
    monkeypatch.setenv("WOOF_HEX_MESH_ROWS", "previous-rows")
    monkeypatch.setenv("WOOF_HEX_REGIONAL_CONTRACT_DIR", "previous-contracts")
    mesh = {"row": "generated-cull", "grid": "grid.nc", "static": "static.nc"}
    monkeypatch.setattr(door, "_generated", lambda value: {"cull": mesh})
    seen = []

    def runner(name):
        def run(args, value, status):
            live = json.loads((args.work_dir / "regional-receipt.json").read_text())
            assert live["stages"][name]["outcome"] == "running"
            assert os.environ["WOOF_HEX_MESH_ROWS"].endswith(os.pathsep + "previous-rows")
            seen.append(name)
            if name == "products":
                if failure == "refusal":
                    raise MpasPortError("renderer missing")
                if failure == "exception":
                    raise RuntimeError("renderer crashed")
                return {"returncode": 1 if failure else 0,
                        "counts": {"rendered": 4, "skipped": 2, "failed": 1 if failure else 0}}
            return {"returncode": 0}
        return run

    monkeypatch.setattr(door, "_RUNNERS", {name: runner(name) for name in door.STAGES})
    # The forecast is whole: a program that only draws, failing or refused, leaves the run a success that names what is
    # missing (woof.hex.drawing_programs). A fault of the door itself is still raised.
    undrawn = failure in ("returncode", "refusal")
    if failure == "exception":
        with pytest.raises(RuntimeError):
            door.run_regional(args)
    else:
        assert door.run_regional(args) == 0
    receipt = json.loads((args.work_dir / "regional-receipt.json").read_text())
    assert receipt["mesh"] == mesh
    assert receipt["outcome"] == ("failed" if failure == "exception" else "done")
    assert bool(receipt.get("products_missing")) == undrawn
    assert receipt["seconds"] >= 0 and receipt["finished_utc"] >= receipt["started_utc"]
    assert seen == list(door.STAGES)
    for name, stage in receipt["stages"].items():
        assert stage["outcome"] == ("failed" if failure and name == "products" else "done"), name
        assert stage["seconds"] >= 0 and stage["finished_utc"] >= stage["started_utc"]
    if failure not in ("refusal", "exception"):
        assert receipt["products"]["counts"]["rendered"] == 4
    assert os.environ["WOOF_HEX_MESH_ROWS"] == "previous-rows"
    assert os.environ["WOOF_HEX_REGIONAL_CONTRACT_DIR"] == "previous-contracts"


def test_a_staged_run_keeps_every_stage_in_its_receipt(tmp_path, monkeypatch):
    # 0.7.6 walk: mesh, then --stage forecast, then --stage products left a receipt holding products only, mesh null.
    mesh = {"row": "generated-cull", "grid": "grid.nc", "static": "static.nc"}
    monkeypatch.setattr(door, "_generated", lambda value: {"cull": mesh})
    monkeypatch.setattr(door, "_RUNNERS", {name: (lambda args, value, status: {"returncode": 0})
                                           for name in door.STAGES})

    def staged(stage, cycle="2024-05-06T18"):
        args = build_parser().parse_args([
            "regional", "--point", "36.5,-97.5", "--cycle", cycle, "--hours", "3",
            "--work-dir", str(tmp_path / "run"), "--stage", stage])
        assert door.run_regional(args) == 0
        return json.loads((args.work_dir / "regional-receipt.json").read_text())

    staged("mesh")
    staged("forecast")
    receipt = staged("products")
    assert list(receipt["stages"]) == ["mesh", "forecast", "products"]
    assert all(stage["outcome"] == "done" for stage in receipt["stages"].values())
    assert receipt["mesh"] == mesh and receipt["outcome"] == "done"
    assert [item["stages"] for item in receipt["invocations"]] == [["mesh"], ["forecast"], ["products"]]
    assert all(item["outcome"] == "done" for item in receipt["invocations"])
    # Another plan in the same folder starts a fresh receipt.
    other = staged("products", cycle="2024-05-07T00")
    assert list(other["stages"]) == ["products"] and other["mesh"] is None and len(other["invocations"]) == 1


def test_hrrr_is_limited_area_and_cannot_initialize_global_mesh():
    from woof.hex.init_sources import load_table, resolve_source

    table = load_table()
    assert resolve_source(table, "hrrr-conus", coverage="limited_area")["intermediate"]["row"] == "hrrr"
    with pytest.raises(MpasPortError, match="covers a limited area"):
        resolve_source(table, "hrrr")
    gfs = resolve_source(table, "gfs", coverage="limited_area")
    assert gfs["intermediate"]["profile"] == "gfs-pressure-grib2-v1"
    assert gfs["first_guess"]["use_spechumd"] == "yes"
    assert resolve_source(table, "gfs")["first_guess"]["use_spechumd"] == "no"


def test_mesh_rows_take_vertical_and_soil_counts_from_the_completed_init(tmp_path):
    from woof.hex import mesh_rows
    from netCDF4 import Dataset

    init = tmp_path / "init.nc"
    with Dataset(str(init), "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("nVertLevels", 59)
        ds.createDimension("nSoilLevels", 9)
    row = mesh_rows.MeshRow(
        kind="generated-cull", name="cull", n_cells=2, n_edges=6,
        n_levels=55, n_interfaces=56, n_soil_levels=4, nominal_dx_m=1000.0,
        dt_seconds=6.0, grid="grid.nc", grid_bytes=0, grid_sha256="0" * 64,
        static="static.nc", static_bytes=0, static_sha256="1" * 64,
        spec_sha256="2" * 64, generator_receipt="generator.json",
        static_receipt="static.json", point_deg=(37.67, -84.11),
        fine_dx_m=1000.0, core_radius_km=420.0, background_km=3.0,
        admission={}, parent_row="parent", boundary_zone_width=7,
        bdy_mask_sha256="3" * 64, lbc_source="hrrr",
    )
    rows = mesh_rows.write_rows(tmp_path / "mesh-rows.json", [row])
    result = door._sync_mesh_rows_to_init(rows, init)
    updated = mesh_rows.read_rows(rows)[0]
    assert result == {"n_levels": 59, "n_soil_levels": 9, "rows": 1}
    assert (updated.n_levels, updated.n_interfaces, updated.n_soil_levels) == (59, 60, 9)


def _gfs_region(tmp_path, cycle, lead, hours, *extra, source="gfs"):
    return door.plan(build_parser().parse_args([
        "regional", "--point=-5.5,18.5", "--cycle", cycle, "--source", source, "--lead-hours", str(lead),
        "--hours", str(hours), "--fine-dx-m", "3000", "--radius-km", "600", "--background-km", "48",
        "--work-dir", str(tmp_path / "run"), *extra]))


def test_a_southern_region_reaches_the_mesh_door_on_every_python(tmp_path, monkeypatch):
    """On Python 3.11-3.13 argparse reads "-5.5,18.5" after a bare --point as an unknown option, so every region south of
    the equator stopped at its mesh stage ("--point: expected one argument"); 3.14, on WOOF's boxes, accepts it."""
    value = _gfs_region(tmp_path, "2026-10-27T18", 3, 12)
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append(argv) or 0)
    # Source prefetch has its own tests; this check only parses the mesh command.
    monkeypatch.setattr(door, "_start_source_prefetch", lambda *args: None)
    door._stage_mesh(type("A", (), {"geog": None})(), value, None)
    assert build_parser().parse_args(seen[0]).point == "-5.5,18.5"


def test_gfs_region_starts_at_any_lead_gfs_writes(tmp_path):
    """GFS writes every hour to 120 h (its row's ladder). A region from GFS 18Z +3 h was refused because the plan
    read only the row's 6 h interval."""
    value = _gfs_region(tmp_path, "2026-10-27T18", 3, 12)
    assert value["start_time"] == "2026-10-27_21:00:00"
    assert value["boundary_interval_hours"] == 1
    # past 120 h GFS writes every 3 h: 123 h, 126 h and 129 h are leads, 121 h is not
    assert _gfs_region(tmp_path, "2026-10-27T18", 123, 6)["boundary_interval_hours"] == 3
    with pytest.raises(door.RegionalRefusal, match="writes no lead"):
        _gfs_region(tmp_path, "2026-10-27T18", 121, 6)
    with pytest.raises(door.RegionalRefusal, match="writes no lead"):
        _gfs_region(tmp_path, "2026-10-27T18", 380, 6)


def test_composition_selectors_keep_the_composition_humidity_and_door(tmp_path):
    value = _gfs_region(tmp_path, "2026-10-27T18", 0, 6, "--source-parameters", "member=1")
    assert value["source"]["intermediate_row"] == "gfs"
    assert value["source"]["first_guess"]["use_spechumd"] == "yes"
    plain = _gfs_region(tmp_path, "2026-10-27T18", 0, 6)
    assert plain["source"]["intermediate_row"] is None
    assert plain["source"]["first_guess"]["use_spechumd"] == "no"


def test_table_regions_take_the_finest_step_the_source_posts(tmp_path):
    """The HRDPS hex sheets (2026-10-29) put "hex from GFS 0.25 deg (6-hourly boundaries)" beside "HRDPS (hourly
    boundaries)": the gfs, ifs, ifs-0p1, ifs-ens and gefs rows all declare interval_hours 6, and the door took that as
    the step although GFS posts hourly to 120 h and IFS and GEFS every 3 h. A 6 h region from GFS got only its start
    and end boundaries."""
    assert _gfs_region(tmp_path, "2026-10-07T18", 0, 6)["boundary_interval_hours"] == 1
    assert _gfs_region(tmp_path, "2026-10-07T18", 0, 7)["boundary_interval_hours"] == 1
    for source, extra in (("ifs", ()), ("gefs", ("--member", "0"))):
        assert _gfs_region(tmp_path, "2026-10-07T18", 0, 6, *extra, source=source)["boundary_interval_hours"] == 3, source
    # IFS 0.1 degree starts at its first preparable cycle (2026-10-20 12Z, fix/hex-ifs-0p1-first-cycle).
    assert _gfs_region(tmp_path, "2026-10-21T00", 0, 6, source="ifs-0p1")["boundary_interval_hours"] == 3
    # GFS past 120 h and IFS past 144 h (00/12 UTC) post more coarsely; a window across the change takes the
    # finest step posted through all of it.
    assert _gfs_region(tmp_path, "2026-10-07T18", 114, 12)["boundary_interval_hours"] == 3
    assert _gfs_region(tmp_path, "2026-10-07T12", 138, 12, source="ifs")["boundary_interval_hours"] == 6


def test_boundary_interval_knob_picks_a_posted_coarser_step_or_is_refused_by_name(tmp_path):
    assert _gfs_region(tmp_path, "2026-10-07T18", 0, 12, "--boundary-interval-hours", "6")[
        "boundary_interval_hours"] == 6
    assert _gfs_region(tmp_path, "2026-10-07T18", 3, 12, "--boundary-interval-hours", "3")[
        "boundary_interval_hours"] == 3
    # A step that does not divide the run reads the posted hour past its end (test_region_offstep_ends): 0, 4, 8.
    four = _gfs_region(tmp_path, "2026-10-07T18", 0, 6, "--boundary-interval-hours", "4")
    assert (four["boundary_interval_hours"], four["boundary_hours"]) == (4, 8)
    with pytest.raises(door.RegionalRefusal, match="--boundary-interval-hours 2"):
        _gfs_region(tmp_path, "2026-10-07T18", 120, 6, "--boundary-interval-hours", "2")
    with pytest.raises(door.RegionalRefusal, match="--boundary-interval-hours 1"):
        _gfs_region(tmp_path, "2026-10-07T18", 0, 6, "--boundary-interval-hours", "1", source="ifs")
    with pytest.raises(door.RegionalRefusal, match="would be ignored"):
        door.plan(build_parser().parse_args([
            "regional", "--point", "33.5,-101.0", "--source", "hrrr", "--cycle", "2026-10-23T18", "--hours", "3",
            "--boundary-interval-hours", "1", "--work-dir", str(tmp_path / "run")]))


def _hrrrv5_plan(tmp_path, source="gfs"):
    args = build_parser().parse_args([
        "regional", "--point", "45.75,-75.75", "--cycle", "2026-10-07T18", "--hours", "6",
        "--source", source, "--work-dir", str(tmp_path / "run"), "--forecast-arg=--physics-suite=hrrrv5"])
    return args, door.plan(args)


def test_a_producer_suite_refuses_a_vertical_spec_it_would_ignore(tmp_path):
    """hrrrv5 builds its start on its producer's L60 grid: a region given --vertical-spec ran on L60 and said nothing
    (LEFT-BEHIND 13 Nov). It is now refused by name at the plan, before any fetch; the default suite keeps it."""

    spec = tmp_path / "levels.json"
    spec.write_text("{}")
    base = ["regional", "--point", "45.75,-75.75", "--cycle", "2026-10-07T18", "--hours", "6", "--source", "gfs",
            "--work-dir", str(tmp_path / "run"), "--vertical-spec", str(spec)]
    with pytest.raises(door.RegionalRefusal, match="cannot apply to the hrrrv5 suite"):
        door.plan(build_parser().parse_args([*base, "--forecast-arg=--physics-suite=hrrrv5"]))
    assert door.plan(build_parser().parse_args(base))["paths"]["vertical_spec"] == str(spec.resolve())


def test_a_producer_suite_takes_its_producers_boundaries_and_the_measured_levels(tmp_path, monkeypatch):
    """hrrrv5 through `woof hex regional`: the boundaries were rw_mpas_lbc's v8.4.2 series on the row's level
    count, for an init on the RRFS fork's L60 grid; the counts the intermediate door measured now win."""

    args, value = _hrrrv5_plan(tmp_path)
    met = tmp_path / "run" / "met"
    met.mkdir(parents=True)
    (met / "intermediate-receipt.json").write_text(json.dumps(
        {"files": [], "levels": {"count": 39, "init_switches": {"--nfgsoillevels": 4}}}))
    lbc_dir = tmp_path / "run" / "mesh" / "lbc"
    monkeypatch.setattr(door, "_generated", lambda value: {"cull": {"lbc_dir": str(lbc_dir)}})
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append(argv) or 0)
    assert door._first_guess(value)["nfglevels"] == 39
    assert door._producer_suite(value) == "hrrrv5"
    door._stage_lbc(args, value, status=None)
    argv = seen[0]
    assert argv[argv.index("--nfglevels") + 1] == "39"
    assert argv[argv.index("--physics-suite") + 1] == "hrrrv5"
    # Noah in place of RUC is the start's word alone: the boundaries carry no soil and take no --physics.
    value["forecast_args"] = [*value["forecast_args"], "--forecast-arg=--physics=config_lsm_scheme=sf_noah"]
    assert door._init_suite_argv(value) == ["--physics-suite", "hrrrv5", "--physics", "config_lsm_scheme=sf_noah"]
    door._stage_lbc(args, value, status=None)
    assert "--physics" not in seen[1] and seen[1][seen[1].index("--physics-suite") + 1] == "hrrrv5"


def test_an_mpas_a_suite_keeps_the_v842_boundaries(tmp_path, monkeypatch):
    args = build_parser().parse_args([
        "regional", "--point", "45.75,-75.75", "--cycle", "2026-10-07T18", "--hours", "6",
        "--source", "gem-hrdps", "--work-dir", str(tmp_path / "run")])
    value = door.plan(args)
    monkeypatch.setattr(door, "_generated", lambda value: {"cull": {"lbc_dir": str(tmp_path / "lbc")}})
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append(argv) or 0)
    assert door._producer_suite(value) is None
    door._stage_lbc(args, value, status=None)
    assert "--physics-suite" not in seen[0]
    # No intermediate receipt yet: the row's own count.
    assert seen[0][seen[0].index("--nfglevels") + 1] == "39"


def test_the_lbc_door_hands_a_producer_suite_to_its_case_9(tmp_path, monkeypatch):
    from datetime import datetime

    from woof.hex import hrrr_intermediate as hi
    from woof.hex.mpasphys.rrfs import cold_start_rrfs as cs

    init = tmp_path / "init.nc"
    init.write_bytes(b"\0")
    mets = [tmp_path / f"MET_{hour}" for hour in (18, 19)]
    for path in mets:
        path.write_bytes(b"\0")
    monkeypatch.setattr(hi, "intermediate_valid_times", lambda met_dir: [
        (datetime(2026, 10, 7, 18), mets[0]), (datetime(2026, 10, 7, 19), mets[1])])
    called = {}

    def fake(producer, **kwargs):
        called.update(kwargs, producer=producer[0])
        out = kwargs["out_dir"]
        out.mkdir(parents=True, exist_ok=True)
        files = []
        for stamp in ("2026-10-07_18.00.00", "2026-10-07_19.00.00"):
            (out / f"lbc.{stamp}.nc").write_bytes(b"\0")
            files.append(str(out / f"lbc.{stamp}.nc"))
        return {"producer": {"key": producer[0]}, "seconds": 0.0, "files": files, "stages": []}

    monkeypatch.setattr(cs, "run_rrfs_lbc", fake)
    args = build_parser().parse_args([
        "lbc", "--grid", str(init), "--met-dir", str(tmp_path), "--out-dir", str(tmp_path / "lbc"),
        "--start-time", "2026-10-07_18:00:00", "--stop-time", "2026-10-07_19:00:00", "--nfglevels", "39",
        "--extrap-airtemp", "lapse-rate", "--use-spechumd", "yes", "--physics-suite", "hrrrv5"])
    assert hi.run_lbc(args) == 0
    assert called["producer"].startswith("rrfs-mpas")
    assert called["nfglevels"] == 39 and called["init"] == init
    assert [when for when, _ in called["intervals"]] == ["2026-10-07_18:00:00", "2026-10-07_19:00:00"]
    receipt = json.loads((tmp_path / "lbc" / "lbc-door-receipt.json").read_text())
    assert receipt["route"] == "init-producer case 9" and len(receipt["files"]) == 2


def test_a_gsl_drag_suite_gets_its_orographic_statistics_before_the_card(tmp_path, monkeypatch):
    """hrrrv5 from HRDPS (Ottawa 2026-10-07 18Z, 2026-10-29): the producer makes ugwp_oro_data.nc only with GSL's
    topo_ugwp geography; without it the door passed nothing and the forecast died after the contract.  The
    producer's file wins; otherwise hex's own method builds it beside the cull's grid at the init stage."""
    import woof.hex.ugwp_oro as ugwp_oro

    args, value = _hrrrv5_plan(tmp_path)
    grid = tmp_path / "run" / "mesh" / "cull.grid.nc"
    monkeypatch.setattr(door, "_generated", lambda value: {"cull": {"row": "cull-row", "grid": str(grid)}})
    built = []
    monkeypatch.setattr(ugwp_oro, "ensure", lambda g, out, geog=None, log=None: built.append((g, out)) or
                        {"source": "built", "out": str(out)})
    status = SimpleNamespace(note=lambda text: None)
    assert door._orographic_statistics(args, value, status) == ugwp_oro.default_path(grid, "cull-row")
    assert built == [(str(grid), ugwp_oro.default_path(grid, "cull-row"))]
    made = Path(value["paths"]["init"]).with_name("ugwp_oro_data.nc")
    made.parent.mkdir(parents=True, exist_ok=True)
    made.write_bytes(b"")
    assert door._orographic_statistics(args, value, status) == made and len(built) == 1


def test_a_suite_without_the_gsl_drag_names_no_orographic_statistics(tmp_path, monkeypatch):
    args = build_parser().parse_args([
        "regional", "--point", "45.75,-75.75", "--cycle", "2026-10-07T18", "--hours", "6",
        "--source", "gfs", "--work-dir", str(tmp_path / "run"),
        "--forecast-arg=--physics-suite=convection_permitting"])
    value = door.plan(args)
    monkeypatch.setattr(door, "_generated", lambda value: pytest.fail("no statistics are needed"))
    assert door._orographic_statistics(args, value, status=None) is None


def test_the_region_is_drawn_while_its_forecast_runs_and_the_full_pass_keeps_those_hours(tmp_path, monkeypatch):
    """The independent check of the map-speed fix (2026-10-30): `woof hex regional` rendered its maps only in its
    products stage after the forecast, so a region run showed no map until its whole forecast had run. A first look
    now follows the forecast (one frame per draw, several at once) into the case the full pass names, and the full
    pass takes its receipt."""
    args = arguments(tmp_path)
    mesh = {"row": "generated-cull", "grid": "grid.nc", "static": "static.nc"}
    monkeypatch.setattr(door, "_generated", lambda value: {"cull": mesh})
    looks = []

    class Look:
        def __init__(self, forecast, **kwargs):
            self.forecast, self.kwargs, self.started, self.finished = forecast, kwargs, False, False
            looks.append(self)

        def start(self):
            self.started = True

        def finish(self):
            self.finished = True
            return {"status": "drawn", "live": {"drawn": 3}}

        def receipt(self):
            return Path(self.forecast).parent / "live-frames.json"

    import woof.hex.first_look as first_look
    monkeypatch.setattr(first_look, "FirstLook", Look)
    seen = {}

    def cli(argv, status):
        seen["products"] = [str(a) for a in argv]
        case = Path(argv[argv.index("--out") + 1]) / argv[argv.index("--case") + 1]
        case.mkdir(parents=True)
        (case / "products-manifest.json").write_text(json.dumps({"views": []}))
        return 0

    def runner(name):
        def run(args, value, status):
            if name == "forecast":
                assert looks and looks[0].started and not looks[0].finished   # drawing beside the forecast
            return {"returncode": 0}
        return run

    monkeypatch.setattr(door, "_cli", cli)
    monkeypatch.setattr(door, "_RUNNERS", {**{name: runner(name) for name in door.STAGES},
                                           "products": door._stage_products})
    assert door.run_regional(args) == 0
    (look,) = looks
    assert look.finished and look.kwargs["case"] == "generated-cull-2024050618"
    assert Path(look.kwargs["out"]) == Path(look.forecast) / "products"
    products = seen["products"]
    assert products[products.index("--case") + 1] == "generated-cull-2024050618"   # the case the live draws used
    assert products[products.index("--live-frames") + 1] == str(Path(look.forecast).parent / "live-frames.json")
    receipt = json.loads((args.work_dir / "regional-receipt.json").read_text())
    assert receipt["stages"]["forecast"]["first_look"]["status"] == "drawn"


@pytest.mark.parametrize("point,radius", [("50,-100", "100"), ("45,-75", "150")])
def test_packaged_mapped_source_waits_for_mesh_before_decoding(tmp_path, monkeypatch, point, radius):
    args = build_parser().parse_args([
        "regional", "--point", point, "--radius-km", radius, "--source", "gem-hrdps",
        "--cycle", "2026-10-31T12", "--hours", "1", "--work-dir", str(tmp_path)])
    value = door.plan(args)
    assert value["source"]["intermediate_row"] == "gem-hrdps"
    monkeypatch.setattr(door, "_start_table_decode", lambda *a: pytest.fail("mapped decode needs the mesh"))
    from woof.hex import card_fit
    started = []
    joined = {"returncode": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0, "average_cpu_cores": 0.0, "log": "x"}
    monkeypatch.setattr(card_fit, "start_stage",
                        lambda argv, **kw: started.append(list(argv)) or SimpleNamespace(finish=lambda: joined))
    door._start_source_prefetch(args, value, SimpleNamespace(note=lambda *a: None))
    # Only its download runs beside the mesh (0.7.9); the compose reads the mesh's support and waits for it.
    assert [argv[argv.index("--prefetch-source") + 1] for argv in started] == ["gem-hrdps"]
    monkeypatch.setattr(door, "_generated", lambda v: {"_path": "generated-plan.json"})
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append(argv) or 0)
    assert door._stage_intermediate(args, value, None)["returncode"] == 0
    assert seen[0][:5] == ["intermediate", "--source", "gem-hrdps", "--from-plan", "generated-plan.json"]


def test_contract_deck_is_not_a_default_stage_and_runs_when_asked(tmp_path, monkeypatch):
    """0.7.3: the forecast no longer waits on the contract deck (its opener stopped requiring it on 2026-10-10)."""
    assert "contract" not in door.STAGES and "contract" not in door.PARENT_STAGES
    assert "contract" in door.ON_REQUEST_STAGES
    mesh = {"row": "generated-cull", "grid": "grid.nc", "static": "static.nc"}
    monkeypatch.setattr(door, "_generated", lambda value: {"cull": mesh})
    seen = []

    def runner(name):
        def run(args, value, status):
            seen.append(name)
            return {"returncode": 0, "counts": {"rendered": 1, "skipped": 0, "failed": 0}}
        return run

    monkeypatch.setattr(door, "_RUNNERS", {name: runner(name) for name in (*door.STAGES, "contract")})
    assert door.run_regional(arguments(tmp_path)) == 0
    assert seen == list(door.STAGES)
    seen.clear()
    args = build_parser().parse_args([
        "regional", "--point", "36.5,-97.5", "--cycle", "2024-05-06T18", "--hours", "3",
        "--work-dir", str(tmp_path / "run2"), "--stage", "contract"])
    assert door.run_regional(args) == 0
    assert seen == ["contract"]


def test_namelist_step_other_than_the_row_step_runs_with_one_line(tmp_path):
    namelist = tmp_path / "namelist.atmosphere"
    namelist.write_text("&nhyd_model\n    config_dt = 15.0\n/\n", encoding="utf-8")
    line = door.namelist_step_note(str(namelist), 18.0)
    assert line and "runs at 15 s" in line
    assert door.namelist_step_note(str(namelist), 15.0) is None


def test_the_plan_shows_what_runs_and_not_the_template(tmp_path, capsys):
    """0.7.13 opened the plan of a 3 km, 150 km, 1 h region with point-937m, 937.5 m, 100 km and 3 h."""
    from woof.hex.cli import main

    assert main(["regional", "--point", "32.5,-90", "--fine-dx-m", "3000", "--radius-km", "150", "--source", "hrrr",
                 "--cycle", "2026-11-30T18", "--hours", "1", "--stage", "plan", "--work-dir", str(tmp_path / "run")]) == 0
    said = capsys.readouterr()
    row = json.loads(said.out[said.out.index("{"):])["row"]
    assert (row["id"], row["fine_dx_m"], row["radius_km"], row["hours"]) == ("point-3000m", 3000.0, 150.0, 1)
    assert row["template"] == "point-937m"
    line = next(text for text in said.err.splitlines() if text.startswith("woof hex regional: 3 km cells"))
    assert "to 150 km from 32.50N 90.00W" in line and "1 h from hrrr 2026-11-30T18" in line


def test_a_region_runs_any_length_and_reads_the_next_posted_hour_past_its_end(tmp_path):
    """0.7.13 refused every region that was not a whole number of hours ("--hours 6.5 is not a whole number of hours of
    at least 1 ..."), so no 30 or 90 minute nowcast, though a run that ends between two posted hours already reads the
    next one (boundary_span) and the forecast interpolates its edges to its end."""
    value = _gfs_region(tmp_path, "2026-10-07T18", 0, 6.5)
    assert value["hours"] == 6.5 and value["stop_time"] == "2026-10-08_00:30:00"
    assert (value["boundary_interval_hours"], value["boundary_hours"]) == (1, 7)
    assert value["boundary_stop_time"] == "2026-10-08_01:00:00"
    # The row's hourly frames do not divide 6.5 h: every 30 minutes, so the last frame is the run's end.
    assert value["history_every_minutes"] == 30
    assert door._series_hours(value) == (0, 7)
    half = _gfs_region(tmp_path, "2026-10-07T18", 3, 0.5)
    assert (half["hours"], half["boundary_hours"], half["history_every_minutes"]) == (0.5, 1, 30)
    assert (half["start_time"], half["stop_time"]) == ("2026-10-07_21:00:00", "2026-10-07_21:30:00")
    assert door._series_hours(half) == (3, 4)
    # A whole number of hours plans as before; a caller's own cadence is the caller's.
    whole = _gfs_region(tmp_path, "2026-10-07T18", 0, 6)
    assert type(whole["hours"]) is int and whole["hours"] == 6 and whole["history_every_minutes"] == 60
    assert _gfs_region(tmp_path, "2026-10-07T18", 0, 1.5, "--history-every-minutes", "45")[
        "history_every_minutes"] == 45
    for bad in ("0", "-1"):
        with pytest.raises(door.RegionalRefusal, match="not a positive length"):
            door.plan(build_parser().parse_args([
                "regional", "--point=-5.5,18.5", "--cycle", "2026-10-07T18", "--source", "gfs", f"--hours={bad}",
                "--work-dir", str(tmp_path / "run")]))


def test_history_cadence_divides_the_run_when_the_caller_names_none():
    assert door.history_cadence(1.5, None, 60) == 30
    assert door.history_cadence(0.75, None, 60) == 15
    assert door.history_cadence(6, None, 60) == 60
    assert door.history_cadence(1.5, 20, 60) == 20
