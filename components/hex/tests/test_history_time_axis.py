"""Every writer of a forecast's files declares Time unlimited, as MPAS-A does.

THE BREAKAGE (0.7.13, the default global run at 60 km): the frames of the default route carried a fixed Time of 1.
``convert_mpas`` keeps only an unlimited dimension apart from a field's own; it took the fixed one for one more
dimension to hold in memory and asked for 2.3 TB. A layout learned for a fixed Time also differs from the one netCDF-C
gives an unlimited Time, so the encoder's probe declares it the same way (woof.hex.history_deflate).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

CELLS, EDGES, LEVELS = 4001, 12000, 55


@pytest.fixture()
def driver(monkeypatch):
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    for name, value in (("N_CELLS", CELLS), ("N_EDGES", EDGES), ("N_LEVELS", LEVELS), ("N_INTERFACES", LEVELS + 1),
                        ("N_SOIL_LEVELS", 4)):
        monkeypatch.setattr(proof, name, value)
    return proof


def _frame():
    rng = np.random.default_rng(3)
    arrays = {"theta": rng.uniform(250, 320, (LEVELS, CELLS)).astype(np.float32),
              "w": rng.normal(0, 1, (LEVELS + 1, CELLS)).astype(np.float32),
              "normal_u": rng.normal(0, 9, (LEVELS, EDGES)).astype(np.float32),
              "tslb": rng.uniform(250, 300, (4, CELLS)).astype(np.float32),
              "t2": rng.uniform(250, 300, CELLS).astype(np.float32)}
    static = {"indexToCellID": np.arange(1, CELLS + 1, dtype=np.int32), "latCell": np.zeros(CELLS, np.float32),
              "lonCell": np.zeros(CELLS, np.float32), "ter": np.zeros(CELLS, np.float32),
              "indexToEdgeID": np.arange(1, EDGES + 1, dtype=np.int32), "latEdge": np.zeros(EDGES, np.float32),
              "lonEdge": np.zeros(EDGES, np.float32)}
    return {"arrays": arrays, "receipt": {"step": 3}, "valid_time": "2026-12-16_13:00:00",
            "start_time": "2026-12-16_12:00:00"}, static


def test_the_default_routes_frame_has_an_unlimited_time_and_reads_back(tmp_path, driver):
    snapshot, static = _frame()
    path = tmp_path / "cuda-history.2026-12-16_13.00.00.nc"
    driver.write_snapshot_netcdf(path, snapshot, static)
    with netCDF4.Dataset(path) as data:
        assert data.dimensions["Time"].isunlimited() and len(data.dimensions["Time"]) == 1
        assert data.variables["xtime"].shape == (1, 64)
        for name, value in snapshot["arrays"].items():
            assert data.variables[name].dimensions[0] == "Time"
            np.testing.assert_array_equal(np.asarray(data.variables[name][0]).T, value)
        # the axis a converter reserves memory for is one record, not a dimension of the field
        fixed = [d for d in data.variables["theta"].dimensions if not data.dimensions[d].isunlimited()]
        assert fixed == ["nCells", "nVertLevels"]


def test_the_encoders_learned_layout_is_the_files_own(tmp_path, driver):
    from woof.hex import history_deflate
    snapshot, static = _frame()
    path = tmp_path / "frame.nc"
    driver.write_snapshot_netcdf(path, snapshot, static)
    learned = history_deflate._module_layouts(driver)
    with netCDF4.Dataset(path) as data:
        for name in snapshot["arrays"]:
            variable = data.variables[name]
            assert list(variable.chunking()) == learned[variable.dimensions]["chunks"], name


def test_a_large_field_goes_in_chunk_by_chunk(tmp_path):
    """history_chunks writes the first record of an unlimited Time by name; the values are the field's."""
    from woof.hex.history_chunks import write_variable
    from woof.hex.host_parallel import MIN_PARALLEL_ELEMENTS
    levels = 32
    cells = MIN_PARALLEL_ELEMENTS // levels + 7
    payload = np.arange(cells * levels, dtype=np.float32).reshape(1, cells, levels)
    with netCDF4.Dataset(tmp_path / "large.nc", "w", format="NETCDF4_CLASSIC") as data:
        data.createDimension("Time", None)
        data.createDimension("nCells", cells)
        data.createDimension("nVertLevels", levels)
        variable = data.createVariable("theta", "f4", ("Time", "nCells", "nVertLevels"), zlib=True, complevel=1)
        write_variable(variable, payload)
        assert variable.shape == payload.shape
        np.testing.assert_array_equal(variable[:], payload)


def test_the_other_frame_writers_declare_it_unlimited():
    """The GFS-format stream and the moving regions' boundary frames, by their own source: neither opens a card here."""
    from woof.hex import gfs_history
    from woof.hex.mpasphys import moving_v842
    for module in (gfs_history, moving_v842):
        text = inspect.getsource(module)
        assert 'createDimension("Time", None)' in text and 'createDimension("Time", 1)' not in text, module.__name__
