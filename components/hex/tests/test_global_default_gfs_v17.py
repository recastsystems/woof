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
    assert "physics gfs_v17" in err and "GPUWM_HEX_GFS_V17_FAST_DEFAULT" in err and "the GFS analysis itself" in err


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
    assert "the mesh's default" in err and "gfs_v17 is the default only from a source with a gfs_v17 start" in err
    assert args.forecast_arg == []


def test_local_time_stepping_keeps_the_mesh_suite(capsys):
    import argparse
    args = argparse.Namespace(forecast_arg=["--fullstep-local-timestep"], physics_row=None, source="gfs")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) is None
    assert "refused by name with --fullstep-local-timestep" in capsys.readouterr().err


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
