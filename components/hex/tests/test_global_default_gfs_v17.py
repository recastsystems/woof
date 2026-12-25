"""A plain global run gets gfs_v17 from every source whose gfs_v17 start exists; any other keeps the mesh's suite and says why."""
import pytest

from woof.hex import global_door
from woof.hex.cli import build_parser
from woof.hex.gfs_v17_builder import SourceRowMissing, row_for, table_rows


def _plan(tmp_path, monkeypatch, *extra, row="global-60km"):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    args = build_parser().parse_args(["global", "--row", row, "--cycle", "2024-05-21T00",
                                      "--work-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache"),
                                      "--stage", "plan", *extra])
    return args, global_door.plan(args)


def _suite(value):
    forecast = value["commands"]["forecast"]
    named = [item.split("=", 1)[1] for item in forecast if str(item).startswith("--physics-suite=")]
    named += [forecast[i + 1] for i, item in enumerate(forecast) if item == "--physics-suite"]
    return named[-1] if named else None


def _has_row(source):
    try:
        row_for(source)
        return True
    except SourceRowMissing:
        return False


@pytest.mark.parametrize("source", ["gfs", "gfs-rrfs"])
def test_a_plain_run_from_a_gfs_start_runs_gfs_v17(tmp_path, monkeypatch, capsys, source):
    extra = () if source == "gfs" else ("--source", source)
    _, value = _plan(tmp_path, monkeypatch, *extra)
    assert _suite(value) == "gfs_v17"
    err = capsys.readouterr().err
    # The first line names the precision this run uses and the switch that changes it (0.7.6: binary32 is the
    # gfs_v17 default; this battery runs strict numerics, so it reads binary64 and names the way it was chosen).
    assert "physics gfs_v17" in err and "WOOF_HEX_GFS_V17_FAST_DEFAULT" in err and "the GFS analysis itself" in err


@pytest.mark.parametrize("source", ["ifs", "aifs", "icon", "cfs", "gfs-gdex", "era5"])
def test_a_plain_run_from_every_source_with_a_row_runs_gfs_v17(tmp_path, monkeypatch, capsys, source):
    assert _has_row(source), source
    _, value = _plan(tmp_path, monkeypatch, "--source", source, "--accept-licence", "all")
    assert _suite(value) == "gfs_v17"
    err = capsys.readouterr().err
    assert f"physics gfs_v17 (GFS v17), the default for a global run from --source {source}" in err
    assert "shared gfs_v17 start builder" in err


def test_the_source_check_is_the_builders_row_lookup():
    """Every global source the table gives a gfs_v17 row gets the default; one without keeps the mesh's suite."""
    table = table_rows()
    with_row = sorted(sid for sid in table if _has_row(sid))
    assert {"gfs", "gfs-rrfs", "ifs", "aifs", "gefs", "icon", "cfs", "gfs-gdex"} <= set(with_row)


def test_a_source_without_a_row_keeps_the_mesh_suite_and_says_why(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    import argparse
    args = argparse.Namespace(forecast_arg=[], physics_row=None, source="no-such-source")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) is None
    err = capsys.readouterr().err
    assert "the default for a mesh of this spacing" in err and "gfs_v17 is the default only from a source with a gfs_v17 start" in err
    assert args.forecast_arg == []


@pytest.mark.parametrize("source", ["gfs", "ifs", "ecmwf", "gefs"])
def test_a_globe_with_storm_scale_cells_runs_the_storm_physics(source, capsys):
    """THE BREAKAGE (0.7.5 to 0.7.14, rows 645, 799 and 818): a plain 60 -> 3 km storm zoom from GFS ran GFS v17."""
    import argparse
    for dx, chosen in ((3000.0, None), (9999.0, None), (10000.0, "gfs_v17"), (15000.0, "gfs_v17")):
        args = argparse.Namespace(forecast_arg=[], physics_row=None, source=source)
        assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": dx}) == chosen, (source, dx)
        err = capsys.readouterr().err
        assert ("cells down to" in err and "coarse global model" in err) == (chosen is None)


def test_every_name_of_a_source_picks_the_same_physics(capsys):
    """THE BREAKAGE (0.7.14, row 812): --source ecmwf ran convection_permitting where --source ifs ran gfs_v17."""
    import argparse
    from woof.hex import init_sources
    from woof.hex.gfs_v17_builder import SourceRowMissing, row_for

    table = init_sources.load_table()
    checked = 0
    for row in table["sources"]:
        name = row["id"]
        for word in (name, *(row.get("aliases") or ())):
            for spelled in (word, word.upper(), word.replace("-", "_")):
                args = [argparse.Namespace(forecast_arg=[], physics_row=None, source=s) for s in (name, spelled)]
                picks = [global_door.global_default_suite(a, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) for a in args]
                assert picks[0] == picks[1], (name, spelled, picks)
                checked += 1
    assert checked > 60
    assert row_for("ecmwf") == row_for("ifs")
    with pytest.raises(SourceRowMissing):
        row_for("no-such-source")


def test_one_option_is_laid_over_gfs_v17_or_over_the_mesh_set_and_the_line_says_which(capsys):
    """Row 29: one --physics option on the global command ran a different set."""
    import argparse
    args = argparse.Namespace(forecast_arg=["--convection=ntiedtke"], physics_row=None, source="gfs")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) is None
    err = capsys.readouterr().err
    assert "gfs_v17 does not take config_convection_scheme=ntiedtke" in err


def test_local_time_stepping_keeps_the_mesh_suite(capsys):
    import argparse
    args = argparse.Namespace(forecast_arg=["--fullstep-local-timestep"], physics_row=None, source="gfs")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) is None
    assert "gfs_v17 with local time stepping is experimental" in capsys.readouterr().err


def test_a_named_suite_is_never_replaced(tmp_path, monkeypatch, capsys):
    _, value = _plan(tmp_path, monkeypatch, "--forecast-arg=--physics-suite=convection_permitting")
    assert _suite(value) == "convection_permitting"
    assert "physics gfs_v17" not in capsys.readouterr().err


def test_a_row_that_names_its_physics_is_kept(tmp_path, monkeypatch, capsys):
    _, value = _plan(tmp_path, monkeypatch, row="global-60km-morrison")
    assert _suite(value) != "gfs_v17"
    assert "physics gfs_v17" not in capsys.readouterr().err


def test_the_high_top_row_runs_its_declared_arwen_physics(tmp_path, monkeypatch, capsys):
    """global-120km-high-top declares physics=arwen and an 80-layer grid whose runtime binds RRTMG with monthly
    ozone; a plain global run of it keeps arwen_mpas_column instead of mixing gfs_v17 with the row's RRTMG options."""
    _, value = _plan(tmp_path, monkeypatch, row="global-120km-high-top")
    assert _suite(value) == "arwen_mpas_column"
    err = capsys.readouterr().err
    assert "physics gfs_v17" not in err and "physics arwen_mpas_column" in err


def test_a_vertical_declaration_that_binds_radiation_keeps_the_mesh_suite(capsys):
    import argparse
    args = argparse.Namespace(forecast_arg=[], physics_row=None, source="gfs")
    row = {"vertical_spec": "countries/s2s80-v1.json"}
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 120000.0}, row) is None
    assert "binds radiation" in capsys.readouterr().err
    assert args.forecast_arg == []


def test_a_plain_globe_with_smoke_keeps_gfs_v17(capsys):
    """gfs_v17 carries the smoke and dust tracers itself, so `global --chemistry-config` with no physics named runs
    the suite a run without them runs (0.7.13 stopped; gfs_v17 did not carry them)."""
    import argparse
    from woof.hex.chem_transport import admit_arguments
    args = argparse.Namespace(forecast_arg=[], physics_row=None, source="gfs", chemistry_config="smoke.json")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) == "gfs_v17"
    assert "physics convection_permitting" not in capsys.readouterr().err
    admit_arguments(argparse.Namespace(chemistry_config="smoke.json", physics_suite="gfs_v17", physics_backend=None,
                                       physics=None))


def test_run_plan_prints_the_plan_global_runs_for_every_row_and_source(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.13): `run-plan` said convection_permitting and a 600 s step on the 120 km row, where
    `global` with the same words runs gfs_v17 at 720 s: the default rule did not know the command."""
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    parser, table = build_parser(), global_door.load_table(None)
    sources = ["gfs", *[s for s in ("ifs", "gefs", "aifs", "hrrr") if s in table_rows() or s == "hrrr"]]

    def planned(command, row, source):
        argv = [command, "--row", row, "--cycle", "2026-10-11T12", "--source", source, "--accept-licence", "all",
                "--work-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache")]
        try:
            return global_door.plan(parser.parse_args(argv))
        except Exception as error:  # a pair the command refuses is refused in the same words by both
            return f"{type(error).__name__}: {error}"

    plans = 0
    for row in [r["id"] for r in table["rows"]]:
        for source in sources if row in ("global-120km", "global-60km") else ["gfs"]:
            run, shown = planned("global", row, source), planned("run-plan", row, source)
            assert run == shown, (row, source)
            plans += isinstance(run, dict)
    assert plans >= len(table["rows"]) // 2
    shown = planned("run-plan", "global-120km", "gfs")
    assert _suite(shown) == "gfs_v17" and shown["step"]["dt_seconds"] == 720
