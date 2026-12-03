"""The render door given a grid file: terrain from the static beside it, and no column store it cannot write.

THE BREAKAGE (woof hex 0.6.2, the README's ``woof hex render`` on the README's own 120 km global run, the grid
file as ``--mesh``): every map was drawn and the door printed ``COLUMNS ... failed=1: RuntimeError: column store
not written: variable not found in WRF file: HGT``. The grid file has no ``ter`` and, with no ``--init``, the frames
had neither terrain nor base geopotential.
"""
from __future__ import annotations

from pathlib import Path

import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import render_door
from woof.hex.column_store import COLUMN_FIELDS, column_frames


def _mpas(path: Path, cells: int, *, terrain: bool) -> Path:
    with netCDF4.Dataset(str(path), "w") as dataset:
        dataset.createDimension("nCells", cells)
        dataset.createVariable("latCell", "f8", ("nCells",))[:] = 0.0
        if terrain:
            dataset.createVariable("ter", "f4", ("nCells",))[:] = 100.0
    return path


def test_a_grid_file_takes_its_terrain_from_the_static_beside_it(tmp_path):
    grid = _mpas(tmp_path / "x1.42.grid.nc", 42, terrain=False)
    static = _mpas(tmp_path / "x1.42.static.nc", 42, terrain=True)
    assert render_door.terrain_mesh(grid, None) == static


def test_the_global_doors_static_name_is_found(tmp_path):
    grid = _mpas(tmp_path / "x1.42.grid.nc", 42, terrain=False)
    native = _mpas(tmp_path / "x1.42.native.static.nc", 42, terrain=True)
    assert render_door.terrain_mesh(grid, None) == native


def test_nothing_is_swapped_when_the_converter_already_has_terrain(tmp_path):
    grid = _mpas(tmp_path / "x1.42.grid.nc", 42, terrain=False)
    _mpas(tmp_path / "x1.42.static.nc", 42, terrain=True)
    assert render_door.terrain_mesh(grid, tmp_path / "init.nc") is None  # the converter reads the init's ter
    static = _mpas(tmp_path / "y.static.nc", 42, terrain=True)
    assert render_door.terrain_mesh(static, None) is None


def test_a_static_of_another_mesh_or_without_terrain_is_not_used(tmp_path):
    grid = _mpas(tmp_path / "x1.42.grid.nc", 42, terrain=False)
    _mpas(tmp_path / "x1.42.static.nc", 43, terrain=True)
    _mpas(tmp_path / "x1.42.native.static.nc", 42, terrain=False)
    assert render_door.terrain_mesh(grid, None) is None
    unreadable = tmp_path / "mesh.nc"
    unreadable.write_bytes(b"not netcdf")
    assert render_door.terrain_mesh(unreadable, None) is None


def test_the_column_store_is_offered_only_frames_with_heights():
    whole = {"output": "a", "absent_wrf_fields": ["SNOWNC"]}
    no_init = {"output": "b", "absent_wrf_fields": ["PHB"]}
    no_ground = {"output": "c", "absent_wrf_fields": ["HGT", "PHB"]}
    assert column_frames([whole, no_init, no_ground]) == [whole]
    assert column_frames([no_init, no_ground]) == []
    assert {"HGT", "PHB"} <= set(COLUMN_FIELDS)
