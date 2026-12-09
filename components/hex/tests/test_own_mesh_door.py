"""0.7.3: the forecast door runs a mesh of the user's own, read from its files (no registered row needed)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")


def _file(path: Path, *, levels: int | None = None, dc: bool = False) -> Path:
    with netCDF4.Dataset(str(path), "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("nCells", 12)
        ds.createDimension("nEdges", 30)
        if levels:
            ds.createDimension("nVertLevels", levels)
            ds.createDimension("nSoilLevels", 4)
        if dc:
            ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = np.full(30, 15000.0)
            ds.createVariable("nominalMinDc", "f8", ())[...] = 15000.0
    return path


def test_unregistered_mesh_with_its_files_gets_a_row_and_one_line(tmp_path, monkeypatch, capsys):
    from woof.hex import forecast_door, mesh_rows

    monkeypatch.delenv(mesh_rows.MESH_ROWS_ENVIRONMENT, raising=False)
    grid = _file(tmp_path / "mine.grid.nc")
    static = _file(tmp_path / "mine.static.nc", dc=True)
    init = _file(tmp_path / "mine.init.nc", levels=55)
    args = argparse.Namespace(mesh=None, grid=grid, static=static, init=init, lbc_dir=None,
                              scratch=tmp_path / "scratch", out=tmp_path / "out")
    name = forecast_door.register_own_mesh(args, None)
    assert name.startswith("own-mine.grid-")
    assert "is not among the registered rows" in capsys.readouterr().err
    registry = forecast_door.load_registry()
    assert registry[name].cells == 12 and registry[name].nominal_dx_m == 15000.0
    assert registry[name].dt_seconds == 90.0   # MPAS's 6 s per km
    # A name the user gives is kept.
    args.mesh = "my-15km"
    assert forecast_door.register_own_mesh(args, "my-15km") == "my-15km"
    assert "my-15km" in forecast_door.load_registry()


def test_own_mesh_rows_stay_out_of_scratch_so_the_door_can_claim_it(tmp_path, monkeypatch):
    # 0.7.6 walk: with --scratch the rows file went into the scratch folder before resolve_request reclaimed it, and
    # the reclaim refused that folder as having an unknown owner (exit 2 before any card).
    from woof.hex import forecast_door, mesh_rows
    from woof.hex.run_owner import reclaim_dead_directory

    monkeypatch.delenv(mesh_rows.MESH_ROWS_ENVIRONMENT, raising=False)
    grid = _file(tmp_path / "mine.grid.nc")
    static = _file(tmp_path / "mine.static.nc", dc=True)
    init = _file(tmp_path / "mine.init.nc", levels=55)
    scratch = tmp_path / "work" / "scratch"
    out = tmp_path / "runs" / "out"
    args = argparse.Namespace(mesh=None, grid=grid, static=static, init=init, lbc_dir=None, scratch=scratch, out=out)
    assert forecast_door.register_own_mesh(args, None) is not None
    rows = Path(os.environ[mesh_rows.MESH_ROWS_ENVIRONMENT].split(os.pathsep)[0])
    assert rows == out.parent.absolute() / "own-mesh-rows.json" and rows.is_file()
    assert not scratch.exists()
    reclaim_dead_directory(scratch)   # the door's own reclaim: no refusal


def test_without_files_an_unregistered_name_is_still_named(tmp_path):
    from woof.hex import forecast_door

    args = argparse.Namespace(mesh="nope", grid=None, static=None, init=None)
    assert forecast_door.register_own_mesh(args, "nope") is None


def test_init_source_is_not_required(tmp_path, capsys):
    import inspect
    from woof.hex import forecast_door

    source = inspect.getsource(forecast_door.resolve_request)
    assert '"--init-source",' not in source   # no longer a _require
