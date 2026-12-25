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
    assert rows == out.parent.absolute() / "out.own-mesh-rows.json" and rows.is_file()
    assert not scratch.exists()
    reclaim_dead_directory(scratch)   # the door's own reclaim: no refusal


_RUN = """
import argparse, sys, time
from pathlib import Path
from woof.hex import forecast_door
me, other, root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
files = {k: root / f"{me}.{k}.nc" for k in ("grid", "static", "init")}
name = forecast_door.register_own_mesh(argparse.Namespace(mesh=None, lbc_dir=None, scratch=None, out=root / "runs" / me, **files), None)
(root / f"{me}.registered").touch()
limit = time.monotonic() + 100
while not (root / f"{other}.registered").exists():
    assert time.monotonic() < limit, "the other run never came"
    time.sleep(0.02)
print(name, name in forecast_door.load_registry())
"""


def test_two_runs_with_output_folders_side_by_side_keep_their_own_meshes(tmp_path):
    """THE BREAKAGE: both wrote own-mesh-rows.json into the folder above --out, and the first run lost its row."""
    import subprocess
    import sys
    from woof.hex import mesh_rows

    for run in ("a", "b"):
        _file(tmp_path / f"{run}.grid.nc"); _file(tmp_path / f"{run}.static.nc", dc=True)
        _file(tmp_path / f"{run}.init.nc", levels=55)
    env = {key: value for key, value in os.environ.items() if key != mesh_rows.MESH_ROWS_ENVIRONMENT}
    runs = [subprocess.Popen([sys.executable, "-c", _RUN, *pair, str(tmp_path)], env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE) for pair in (("a", "b"), ("b", "a"))]
    for run, me in zip(runs, "ab"):
        said, error = run.communicate(timeout=180)
        assert run.returncode == 0, error
        name, found = said.split()
        assert name.startswith(f"own-{me}.grid-") and found == "True"


def test_one_process_takes_the_same_mesh_into_two_folders(tmp_path, monkeypatch):
    from woof.hex import forecast_door, mesh_rows

    monkeypatch.setenv(mesh_rows.MESH_ROWS_ENVIRONMENT, "")
    files = dict(grid=_file(tmp_path / "m.grid.nc"), static=_file(tmp_path / "m.static.nc", dc=True),
                 init=_file(tmp_path / "m.init.nc", levels=55))
    for member in ("m1", "m2"):
        name = forecast_door.register_own_mesh(argparse.Namespace(mesh=None, lbc_dir=None, scratch=None,
                                                                  out=tmp_path / member, **files), None)
        assert name in forecast_door.load_registry()


def test_without_files_an_unregistered_name_is_still_named(tmp_path):
    from woof.hex import forecast_door

    args = argparse.Namespace(mesh="nope", grid=None, static=None, init=None)
    assert forecast_door.register_own_mesh(args, "nope") is None


def test_init_source_is_not_required(tmp_path, capsys):
    import inspect
    from woof.hex import forecast_door

    source = inspect.getsource(forecast_door.resolve_request)
    assert '"--init-source",' not in source   # no longer a _require
