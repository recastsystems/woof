"""forecast_door._mesh_file_spacing_m reads a unit-sphere grid's spacing in metres.

THE BREAKAGE (zoom-ensemble proof on the queue box, 10 Dec 2026): the 96 -> 3 km zoom grid (sphere_radius 1) was read
as a 0.000470867 m nominal spacing, so the hrrrv5 deck lookup found no NOAA row for it, and an unregistered run of such
a grid would take its step from that spacing.  Fails before: the spacing came back in radians of arc.
"""
from argparse import Namespace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from woof.hex import forecast_door

netCDF4 = pytest.importorskip("netCDF4")


def _grid(path: Path, radius: float, dc) -> Path:
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.sphere_radius = radius
        ds.createDimension("nEdges", len(dc))
        ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = dc
    return path


def test_a_unit_sphere_grid_is_read_in_metres(tmp_path):
    grid = _grid(tmp_path / "grid.nc", 1.0, [3000.0 / 6371229.0, 4000.0 / 6371229.0])
    spacing = forecast_door._mesh_file_spacing_m(Namespace(init=None, grid=grid, static=None))
    assert spacing == pytest.approx(3000.0, rel=1e-12)


def test_a_file_in_metres_is_read_as_written(tmp_path):
    init = _grid(tmp_path / "init.nc", 6371229.0, [2473.071, 3100.0])
    spacing = forecast_door._mesh_file_spacing_m(Namespace(init=init, grid=None, static=None))
    assert spacing == pytest.approx(2473.071, rel=1e-12)
