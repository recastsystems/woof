import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex.cli import build_parser
from woof.hex.country_door import TABLE, plan, load_row
from woof.hex.errors import MpasPortError


def arguments(tmp_path, table=TABLE, row="philippines"):
    return build_parser().parse_args(["country", "--row", row, "--table", str(table),
        "--cycle", "2025-11-03T00", "--work-dir", str(tmp_path / "run"), "--gpuwm-checkout", str(tmp_path / "engine")])


def test_row_connects_mesh_source_region_and_product_set(tmp_path):
    result = plan(arguments(tmp_path))
    assert PathExists(result["paths"]["spec"])
    assert result["commands"]["init"][2] == "gfs"
    assert result["commands"]["forecast"][2] == "ph48-3"
    assert "--init-source" in result["commands"]["forecast"]
    assert result["scorecard"]["region"]["west"] == 116.0
    assert "--region" in result["commands"]["products"]
    for command in result["commands"].values():
        build_parser().parse_args(command)


def PathExists(path):
    from pathlib import Path
    return Path(path).is_file()


def test_installed_engine_reaches_the_country_door_without_a_checkout(tmp_path):
    # A pip install has no woof checkout. The forecast door already defaults
    # to the installed engine; the country door must not demand a checkout
    # the forecast it composes does not need.
    args = build_parser().parse_args(["country", "--row", "philippines", "--cycle", "2025-11-03T00",
                                      "--work-dir", str(tmp_path / "run")])
    forecast = plan(args)["commands"]["forecast"]
    assert "--gpuwm-checkout" not in forecast
    build_parser().parse_args(forecast)
    checked_out = plan(arguments(tmp_path))["commands"]["forecast"]
    assert checked_out[checked_out.index("--gpuwm-checkout") + 1] == str(tmp_path / "engine")


def test_an_unseen_country_is_only_a_row(tmp_path):
    data = json.loads(TABLE.read_text())
    row = copy.deepcopy(data["countries"][0])
    row["id"] = "new-area"
    row["mesh"]["id"] = "another-mesh"
    row["scorecard"]["region"] = {"west": -10, "south": 40, "east": 10, "north": 60}
    data["countries"] = [row]
    table = tmp_path / "table.json"
    table.write_text(json.dumps(data))
    result = plan(arguments(tmp_path, table, "new-area"))
    assert result["commands"]["forecast"][2] == "another-mesh"
    assert result["scorecard"]["region"]["west"] == -10


def test_disconnected_product_set_is_refused(tmp_path):
    data = json.loads(TABLE.read_text())
    data["countries"][0]["product_set"] = "missing"
    table = tmp_path / "table.json"
    table.write_text(json.dumps(data))
    with pytest.raises(MpasPortError, match="absent product set"):
        load_row("philippines", table)


def test_observation_file_override_does_not_move_the_country(tmp_path):
    args = arguments(tmp_path)
    args.observation_config = tmp_path / "observations.json"
    args.observation_config.write_text(json.dumps({"region": {"west": 0}, "observation_files": {"time": {"surface": "local.csv"}}}))
    result = plan(args)
    assert result["scorecard"]["region"]["west"] == 116.0
    assert result["scorecard"]["observation_files"]["time"]["surface"] == "local.csv"


def test_forecast_stage_leaves_destination_creation_to_driver(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    from woof.hex import cli
    from woof.hex.country_door import run_country
    args = arguments(tmp_path)
    args.stage = "forecast"
    args.work_dir.mkdir()
    (args.work_dir / "mesh-rows.json").write_text('{}')
    def handler(argv):
        assert not (args.work_dir / "forecast").exists()
        assert Path(os.environ["WOOF_HEX_OBSERVATION_CONFIG"]).is_file()
        return 0
    monkeypatch.setattr(cli, "main", handler)
    # composing doors run the forecast through cli.run_stage (a child process); same stand-in
    monkeypatch.setattr(cli, "run_stage", lambda argv, env=None, _door=(handler): _door(list(argv)))
    monkeypatch.setenv("WOOF_HEX_OBSERVATION_CONFIG", "previous")
    assert run_country(args) == 0
    assert os.environ["WOOF_HEX_OBSERVATION_CONFIG"] == "previous"


@pytest.mark.parametrize(("stage", "skip", "expected"), [
    ("all", [], ["prepare", "forecast", "products"]),
    ("all", ["products"], ["prepare", "forecast"]),
    ("all", ["prepare", "products"], ["forecast"]),
    ("forecast", [], ["forecast"]),
    ("products", ["products"], []),
    ("score", [], ["score"]),
    ("all --score", [], ["prepare", "forecast", "products", "score"]),
    ("all --score", ["score"], ["prepare", "forecast", "products"]),
])
def test_country_dispatches_selected_stages_with_global_status(tmp_path, monkeypatch, stage, skip, expected):
    from woof.hex import country_door
    args = arguments(tmp_path)
    assert args.stage == "all" and args.score is False
    args.stage, args.skip, args.score = stage.split()[0], skip, "--score" in stage
    called = []
    def execute(name, args, value, status, *rest):
        called.append(name)
        return {"returncode": 0}
    monkeypatch.setattr(country_door, "_run_stage", execute)
    assert country_door.run_country(args) == 0
    assert called == expected
    events = [json.loads(line) for line in (args.work_dir / "events.jsonl").read_text().splitlines()]
    assert [e["stage"] for e in events if e["event"] == "stage-start"] == expected
    assert [e["stage"] for e in events if e["event"] == "stage-end"] == expected
    assert json.loads((args.work_dir / "status.json").read_text())["state"] == "done"
    receipt = json.loads((args.work_dir / "country-receipt.json").read_text())
    assert list(receipt["stages"]) == expected
    assert all(s["seconds"] >= 0 for s in receipt["stages"].values())


def test_country_failure_stops_following_stages_and_restores_environment(tmp_path, monkeypatch):
    import os
    from woof.hex import country_door
    args = arguments(tmp_path)
    called = []
    def execute(name, args, value, status, *rest):
        called.append(name)
        assert os.environ["WOOF_HEX_MESH_ROWS"].startswith(str(args.work_dir / "mesh-rows.json"))
        return {"returncode": 7 if name == "forecast" else 0}
    monkeypatch.setattr(country_door, "_run_stage", execute)
    monkeypatch.setenv("WOOF_HEX_MESH_ROWS", "prior-rows")
    monkeypatch.setenv("WOOF_HEX_OBSERVATION_CONFIG", "prior-config")
    assert country_door.run_country(args) == 7
    assert called == ["prepare", "forecast"]
    assert os.environ["WOOF_HEX_MESH_ROWS"] == "prior-rows"
    assert os.environ["WOOF_HEX_OBSERVATION_CONFIG"] == "prior-config"
    assert json.loads((args.work_dir / "status.json").read_text())["state"] == "failed"
    assert json.loads((args.work_dir / "country-receipt.json").read_text())["stages"]["forecast"]["returncode"] == 7


def test_country_plan_is_explicit_and_does_not_create_run(tmp_path, capsys):
    from woof.hex.country_door import run_country
    args = arguments(tmp_path)
    args.stage = "plan"
    assert run_country(args) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "gpuwm-hex.country-plan/v1"
    assert not args.work_dir.exists()


def test_country_skip_is_repeatable_and_rejects_unknown_stages(tmp_path):
    args = arguments(tmp_path)
    command = ["country", "--row", "philippines", "--cycle", args.cycle, "--work-dir", str(args.work_dir)]
    assert build_parser().parse_args(command + ["--skip", "products", "--skip", "score"]).skip == ["products", "score"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(command + ["--skip", "typo"])


@pytest.mark.parametrize("verified", [False, True])
def test_country_score_stage_takes_the_door_scorecards_answer(tmp_path, monkeypatch, verified):
    from woof.hex import cli, country_door, observation_scorecard
    args = arguments(tmp_path)
    args.stage = "score"
    args.work_dir.mkdir()
    (args.work_dir / "mesh-rows.json").write_text('{}')
    def blocking(*args, **kwargs):
        raise AssertionError("a composing door must not run synchronous scoring")
    monkeypatch.setattr(cli, "run_stage", blocking)
    state = "PARTIALLY_MEASURED" if verified else "QUEUED"
    monkeypatch.setattr(observation_scorecard, "door_scorecard",
                        lambda *args, **said: {"status": state, "note": "CPU scoring"})
    assert country_door.run_country(args) == 0
    receipt = json.loads((args.work_dir / "country-receipt.json").read_text())
    assert receipt["stages"]["score"]["status"] == state


def test_country_default_prepares_before_forecast_and_scores_nothing(tmp_path, monkeypatch):
    from woof.hex import cli, country_door, mesh_rows, observation_scorecard
    args = arguments(tmp_path)
    args.grid, args.static, args.init = [tmp_path / name for name in ("grid.nc", "static.nc", "init.nc")]
    args.grid.touch()
    args.static.touch()
    stages = []
    monkeypatch.setattr(mesh_rows, "describe_generated", lambda **kw: kw)
    monkeypatch.setattr(mesh_rows, "write_rows", lambda path, rows: path.write_text('{}'))
    def door(argv):
        stages.append(argv[0])
        if argv[0] == "forecast":
            assert (args.work_dir / "mesh-rows.json").is_file()
            assert args.init.is_file()
        elif argv[0] == "init-source":
            args.init.touch()
        return 0
    monkeypatch.setattr(cli, "main", door)
    # composing doors run the forecast through cli.run_stage (a child process); same stand-in
    monkeypatch.setattr(cli, "run_stage", lambda argv, env=None, _door=(door): _door(list(argv)))
    monkeypatch.setattr(observation_scorecard, "door_scorecard", lambda *a, **k: pytest.fail("scored without --score"))
    assert country_door.run_country(args) == 0
    assert stages == ["init-source", "forecast", "products"]


@pytest.mark.parametrize("override", [False, True])
def test_country_static_uses_helper_geography_default_or_explicit_override(tmp_path, monkeypatch, override):
    from woof.hex import country_door, engines, mesh_rows, prep_store
    args = arguments(tmp_path)
    args.stage = "prepare"
    args.grid, args.static, args.init = [tmp_path / name for name in ("grid.nc", "static.nc", "init.nc")]
    args.grid.touch()
    args.init.touch()
    args.geog = tmp_path / "explicit-geography" if override else None
    calls = []
    monkeypatch.setattr(engines, "resolve", lambda spec: tmp_path / spec.name)
    monkeypatch.setattr(prep_store, "run_or_fetch", lambda argv, **kw: calls.append(argv))
    monkeypatch.setattr(mesh_rows, "describe_generated", lambda **kw: kw)
    monkeypatch.setattr(mesh_rows, "write_rows", lambda path, rows: path.write_text('{}'))
    assert country_door.run_country(args) == 0
    assert len(calls) == 1
    static = calls[0]
    assert static[0].endswith("rw_mpas_static")
    if override:
        assert static[static.index("--geog") + 1] == str(args.geog)
    else:
        # Omit the flag so the native helper keeps its root lookup and its
        # fetch-geog diagnostic, instead of a second Python lookup ladder.
        assert "--geog" not in static


def test_country_missing_geography_keeps_fetch_command_and_refused_receipt(tmp_path, monkeypatch):
    import os
    import stat
    from woof.hex import country_door, engines, prep_store
    if os.name == "nt":
        pytest.skip("shell stand-in")
    args = arguments(tmp_path)
    args.stage = "prepare"
    args.grid = tmp_path / "grid.nc"
    args.grid.touch()
    helper = tmp_path / "rw_mpas_static"
    helper.write_text("#!/bin/sh\necho 'the geography archive is missing required dataset(s)' >&2\n"
                      "echo 'run woof fetch-geog --datasets mesh' >&2\nexit 2\n")
    helper.chmod(helper.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(engines, "resolve", lambda spec: helper)
    monkeypatch.setattr(prep_store, "run_or_fetch", lambda argv, runner: runner(argv))
    with pytest.raises(MpasPortError, match="woof fetch-geog --datasets mesh"):
        country_door.run_country(args)
    assert "geography archive is missing" in (args.work_dir / "static.log").read_text()
    receipt = json.loads((args.work_dir / "country-receipt.json").read_text())
    assert "woof fetch-geog --datasets mesh" in receipt["refused"]
    assert json.loads((args.work_dir / "status.json").read_text())["state"] == "refused"


def test_region_maps_stream_while_the_forecast_runs_and_the_full_pass_skips_them(tmp_path, monkeypatch):
    """WOOF hex region runs on 0.4.4 (2026-10-24): no first look, so no map until the forecast and the full pass ended.
    The forecast stage now runs a first look into the full pass's tree and case, and the products stage takes its
    receipt."""
    from pathlib import Path
    from woof.hex import cli, country_door, first_look
    value = plan(arguments(tmp_path))
    products = value["commands"]["products"]
    case = products[products.index("--case") + 1]
    assert case == "ph48-3-2025110300"            # the name the forecast's receipt gives, known before it exists
    looks, commands = [], []

    class Look:
        def __init__(self, forecast, **kw):
            looks.append({"forecast": forecast, **kw})

        def start(self):
            pass

        def finish(self):
            return {"status": "drawn", "live": {"drawn": 3}}

        def receipt(self):
            return Path(tmp_path / "run" / "live-frames.json")

    monkeypatch.setattr(first_look, "FirstLook", Look)
    monkeypatch.setattr(cli, "run_stage", lambda argv: commands.append(list(argv)) or 0)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "mesh-rows.json").write_text("[]")
    status = type("S", (), {"note": lambda self, text: None})()
    state: dict = {}
    args = arguments(tmp_path)
    for name in ("forecast", "products"):
        assert country_door._run_stage(name, args, value, status, ("forecast", "products"), state)["returncode"] == 0
    look = looks[0]
    forecast = value["commands"]["forecast"]
    assert look["forecast"] == tmp_path / "run" / "forecast"
    assert look["grid"] == forecast[forecast.index("--grid") + 1] and look["case"] == case
    assert look["start_time"] == "2025-11-03_00:00:00"
    assert "--region" in look["extra"] and "--no-points" not in look["extra"]
    assert commands[1][-2:] == ["--live-frames", str(tmp_path / "run" / "live-frames.json")]
    # No products stage: no first look (nothing would replace its pictures).
    looks.clear()
    country_door._run_stage("forecast", args, value, status, ("forecast",), {})
    assert looks == []


def test_an_mpas_v842_suite_region_takes_the_plain_parent_init(tmp_path, monkeypatch):
    """country --forecast-arg=--physics-suite=convection_permitting: the parent init is not completed through the
    WOOF-ArWen column seam (which refuses cld_fraction); the MPAS suite route runs from the plain init."""
    from woof.hex import country_door, physics_suites

    def refuse(*args, **kwargs):
        raise AssertionError("the WOOF-ArWen column seam was asked to resolve an MPAS-A v8.4.2 suite")

    monkeypatch.setattr(physics_suites, "resolve_physics", refuse)
    value = {"commands": {"forecast": ["forecast", "--init", "x.nc", "--physics-suite=convection_permitting"]}}
    assert country_door._suite_parent_init(value, tmp_path / "init.nc", {"id": "m", "fine_dx_m": 30000.0}) is None


def _blend_plan(tmp_path, source, *extra):
    return plan(build_parser().parse_args([
        "country", "--point", "36.0,-96.0", "--radius-km", "700", "--fine-dx-m", "7500", "--source", source,
        "--cycle", "2026-11-15T12", "--hours", "3", "--work-dir", str(tmp_path / "work"), "--stage", "plan", *extra]))


@pytest.mark.parametrize("extra", [(), ("--boundary-source", "gfs"), ("--forecast-arg=--physics-suite=hrrrv5",)])
def test_a_blended_start_runs_its_outside_row_and_lays_the_inside_over_it(tmp_path, extra):
    """THE BREAKAGE THIS PREVENTS (to 0.7.13): `country --source hrrr-gfs` refused, and named two hand-built steps."""
    value = _blend_plan(tmp_path, "hrrr-gfs", *extra)
    assert value["blend"] == {"source": "hrrr-gfs", "member": None, "outside_member": None}
    assert value["row"]["init_source"] == "gfs-rrfs"
    init = value["commands"]["init"]
    assert init[init.index("--source") + 1] == "gfs-rrfs"
    assert value["boundary_source"] == ("gfs" if "--boundary-source" in extra else "gfs-rrfs")
    assert ("producer_init" in value["commands"]) == any("hrrrv5" in word for word in extra)


def test_the_country_blend_replaces_the_region_start_in_place(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from woof.hex import cli, country_door

    value = _blend_plan(tmp_path, "hrrr-gfs")
    start = Path(value["paths"]["init"])
    start.parent.mkdir(parents=True, exist_ok=True)
    start.write_text("gfs")
    seen = []

    def main(argv):
        seen.append(argv)
        out = Path(argv[argv.index("--out-dir") + 1])
        out.mkdir(parents=True)
        (out / "init.nc").write_text("blended over " + Path(argv[argv.index("--outside-init") + 1]).read_text())
        return 0

    monkeypatch.setattr(cli, "main", main)
    args = SimpleNamespace(work_dir=tmp_path / "work", cycle="2026-11-15T12", lead_hours=2, endpoint_workers=4,
                           geog=tmp_path / "geog")
    out = country_door._blend_start(args, value, SimpleNamespace(note=lambda text: None))
    assert out["returncode"] == 0 and start.read_text() == "blended over gfs"
    argv = seen[0]
    assert argv[:3] == ["init-source", "--source", "hrrr-gfs"] and argv[argv.index("--lead-hours") + 1] == "2"
    assert argv[argv.index("--grid") + 1] == str(tmp_path / "work" / "mesh.grid.nc")
    assert "--physics-suite" not in argv and "--member" not in argv


def test_a_blend_with_an_ensemble_inside_takes_a_member_for_each_half():
    """THE BREAKAGE THIS PREVENTS (to 0.7.13): `regional --source refs-gfs --member 3` refused."""
    from woof.hex.regional_door import RegionalRefusal, blend_halves, resolve_regional_source

    refs_gfs, refs_gefs = (resolve_regional_source(name)[1] for name in ("refs-gfs", "refs-gefs"))
    outside, inside_member, own = blend_halves(refs_gfs, "3")
    assert (outside["id"], inside_member, own) == ("gfs", 3, None)
    outside, inside_member, own = blend_halves(refs_gefs, "3", "5")
    assert (outside["id"], inside_member, own) == ("gefs", 3, "5")
    with pytest.raises(RegionalRefusal, match="--outside-member names gefs's"):
        blend_halves(refs_gefs, "3")
    with pytest.raises(RegionalRefusal, match="name its member with --member"):
        blend_halves(refs_gfs, None)
    with pytest.raises(RegionalRefusal):
        blend_halves(refs_gfs, "99")
    outside, inside_member, own = blend_halves(resolve_regional_source("hrrr-gefs")[1], "5")
    assert (outside["id"], inside_member, own) == ("gefs", None, "5")


def test_a_named_profile_reaches_the_cold_init(tmp_path):
    """THE BREAKAGE (2026-11-15): --forecast-arg=--physics-profile=hrrr-like prepared an init with no aerosol
    fields and the forecast refused at its start; the profile's init row was never asked for."""
    exact = arguments(tmp_path)
    exact.forecast_arg = ["--physics-mode=exact"]
    assert "--physics-profile" not in plan(exact)["commands"]["init"]
    args = arguments(tmp_path)
    args.forecast_arg = ["--physics-profile=hrrr-like"]
    value = plan(args)
    init = value["commands"]["init"]
    assert init[init.index("--physics-profile") + 1] == "hrrr-like"
    assert "--physics-profile=hrrr-like" in value["commands"]["forecast"]


@pytest.mark.parametrize("suite,layers", [("rrfs_v2_dev", 9), ("convection_permitting", 4)])
def test_a_regions_rows_say_what_its_start_holds(tmp_path, monkeypatch, suite, layers):
    """THE BREAKAGE (22 Dec 2026, a 12 km region from GFS on rrfs_v2_dev): the region's mesh rows said four soil levels
    whatever its start held, so the forecast door refused every such region after its preparation. The door's own steps,
    with the programs that need a mesh replaced; the cut leaves a start on the suite's levels, as rw_mpas_cull does."""
    from argparse import Namespace
    from dataclasses import MISSING, fields, replace

    from netCDF4 import Dataset

    from woof.hex import cli, country_door, engines, mesh_point, mesh_rows, prep_store, ugwp_oro
    (tmp_path / "geog").mkdir()
    (tmp_path / "run").mkdir()
    value = plan(build_parser().parse_args([
        "country", "--point", "34.0,-77.0", "--radius-km", "600", "--fine-dx-m", "12000", "--source", "gfs", "--cycle",
        "2026-12-20T00", "--hours", "2", "--geog", str(tmp_path / "geog"), "--work-dir", str(tmp_path / "run"),
        f"--forecast-arg=--physics-suite={suite}"]))
    init = value["commands"]["init"]
    assert (init[init.index("--physics-suite") + 1] if "--physics-suite" in init else None) == (suite if layers == 9 else None)

    class Prepared(Exception):
        pass

    class Source:
        class future:
            def result():
                raise Prepared

        def wait(self, when):
            pass

    def main(argv):
        if argv[0] == value["commands"]["cull"][0]:
            with Dataset(tmp_path / "run" / "mesh.init.nc", "w", format="NETCDF3_64BIT_OFFSET") as start:
                start.createDimension("nVertLevels", 55)
                start.createDimension("nSoilLevels", layers)
        return 0

    def row(name, **_):
        made = {f.name: None for f in fields(mesh_rows.MeshRow) if f.default is MISSING and f.default_factory is MISSING}
        made.update(name=name, kind="generated-global", n_cells=10, n_edges=30, n_levels=55, n_interfaces=56, n_soil_levels=4,
                    nominal_dx_m=12000.0, dt_seconds=60.0, admission={})
        return mesh_rows.MeshRow(**made)
    kept = []
    monkeypatch.setattr(cli, "main", main)
    monkeypatch.setattr(prep_store, "run_or_fetch", lambda *a, **k: None)
    monkeypatch.setattr(engines, "resolve", lambda spec, *a, **k: spec.name)
    monkeypatch.setattr(mesh_point, "admit_pair", lambda *a, **k: {})
    monkeypatch.setattr(ugwp_oro, "prepare_for_forecast", lambda *a, **k: None)
    monkeypatch.setattr(country_door, "_suite_parent_init", lambda *a: None)
    monkeypatch.setattr(mesh_rows, "describe_generated", row)
    monkeypatch.setattr(mesh_rows, "describe_cull", lambda name, parent, **_: replace(parent, name=name))
    monkeypatch.setattr(mesh_rows, "write_rows", lambda path, rows: (Path(path).write_text("{}"), kept.append(list(rows))))
    monkeypatch.setattr(mesh_rows, "read_rows", lambda path: kept[-1])
    with pytest.raises(Prepared):
        country_door._prepare_region_stages(Namespace(work_dir=tmp_path / "run", geog=None, endpoint_workers=1), value,
                                            Namespace(note=lambda text: None), Source())
    assert [(r.n_levels, r.n_soil_levels) for r in kept[-1]] == [(55, layers), (55, layers)]


@pytest.mark.parametrize("extra", [(), ("--forecast-arg=--physics-suite=hrrrv5",)])
def test_a_blends_outside_half_starts_from_the_boundary_cycle(tmp_path, monkeypatch, extra):
    """The breakage: `country --source hrrr-gfs` at 21Z with GFS 18Z edges asked GFS for a 21Z run for its start."""
    from woof.hex import country_door, regional_door
    words = ["country", "--point", "36.0,-96.0", "--radius-km", "700", "--fine-dx-m", "7500", "--source", "hrrr-gfs", "--cycle",
             "2026-11-15T21", "--hours", "3", "--work-dir", str(tmp_path / "work"), "--stage", "plan", *extra]
    with pytest.raises(MpasPortError, match="--boundary-cycle 2026-11-15T18"):
        plan(build_parser().parse_args(words))
    args = build_parser().parse_args([*words, "--boundary-cycle", "2026-11-15T18"])
    value = plan(args)
    init = value["commands"]["init"]
    assert init[init.index("--cycle") + 1] == "2026-11-15T18" and init[init.index("--lead-hours") + 1] == "3"
    assert (value["cycle"], value["lead_hours"], value["start_time"]) == ("2026-11-15T18", 3, "2026-11-15_21:00:00")
    assert not value["split_boundary"] and value["boundary_lead_hours"] == 3
    seen = {}
    monkeypatch.setattr(regional_door, "blend_over_start", lambda *a, **k: seen.update(k))
    args.endpoint_workers = 1
    country_door._blend_start(args, value, SimpleNamespace(note=None))
    assert (seen["cycle"], seen["lead"]) == ("2026-11-15T21", 0)
