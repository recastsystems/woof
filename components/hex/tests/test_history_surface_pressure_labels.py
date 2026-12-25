"""A history frame names its two surface pressures: units, a long name, and when in the step each is taken.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, the default gfs_v17 globe and every ArWen-physics frame): ``psfc`` was
written with empty units and no long name beside ``surface_pressure``. In one real frame the two differed by 14.3 Pa
on average and 227 Pa at most, and nothing in the file said which one was the frame's own surface pressure.
"""

from __future__ import annotations

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

CELLS, EDGES, LEVELS = 642, 1920, 10


@pytest.fixture()
def driver(monkeypatch):
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    for name, value in (("N_CELLS", CELLS), ("N_EDGES", EDGES), ("N_LEVELS", LEVELS), ("N_INTERFACES", LEVELS + 1),
                        ("N_SOIL_LEVELS", 4)):
        monkeypatch.setattr(proof, name, value)
    return proof


def _frame():
    rng = np.random.default_rng(5)
    surface = rng.uniform(60_000.0, 104_000.0, CELLS).astype(np.float32)
    arrays = {"theta": rng.uniform(250, 320, (LEVELS, CELLS)).astype(np.float32),
              "surface_pressure": surface,
              "psfc": (surface + rng.normal(0.0, 20.0, CELLS)).astype(np.float32),
              "t2": rng.uniform(250, 300, CELLS).astype(np.float32)}
    static = {"indexToCellID": np.arange(1, CELLS + 1, dtype=np.int32), "latCell": np.zeros(CELLS, np.float32),
              "lonCell": np.zeros(CELLS, np.float32), "ter": np.zeros(CELLS, np.float32),
              "indexToEdgeID": np.arange(1, EDGES + 1, dtype=np.int32), "latEdge": np.zeros(EDGES, np.float32),
              "lonEdge": np.zeros(EDGES, np.float32)}
    return {"arrays": arrays, "receipt": {"step": 3}, "valid_time": "2026-10-11_13:00:00",
            "start_time": "2026-10-11_12:00:00"}, static


def test_both_surface_pressures_carry_units_a_long_name_and_when_they_are_taken(tmp_path, driver):
    snapshot, static = _frame()
    path = tmp_path / "cuda-history.2026-10-11_13.00.00.nc"
    driver.write_snapshot_netcdf(path, snapshot, static)
    with netCDF4.Dataset(path) as data:
        psfc = data.variables["psfc"]
        surface = data.variables["surface_pressure"]
        assert psfc.getncattr("units") == "Pa"
        assert surface.getncattr("units") == "Pa"
        assert psfc.getncattr("long_name").strip()
        assert surface.getncattr("long_name").strip()
        assert psfc.getncattr("long_name") != surface.getncattr("long_name")
        # each says when it is taken, and the one to read for the valid time is named in both
        assert "valid time" in surface.getncattr("comment")
        assert "start of the step" in psfc.getncattr("comment")
        assert "surface_pressure" in psfc.getncattr("comment")
        # the values are the frame's, unchanged
        np.testing.assert_array_equal(np.asarray(psfc[0]), snapshot["arrays"]["psfc"])
        np.testing.assert_array_equal(np.asarray(surface[0]), snapshot["arrays"]["surface_pressure"])
