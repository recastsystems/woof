"""One card's limited-area gfs_v17 host reads its start through the garbage column (woof.hex.gfs_v17_start).

THE BREAKAGE THIS PREVENTS: the one-card driver registered the gfs_v17 start with no cells, so a limited-area host
(the mesh's cells and one garbage column) read one value more than the start holds and stopped at construction:
"cannot reshape array of size 51671 into shape (1, 51672)" (3 km Iowa region, 18 Dec 2026).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.gfs_v17_start import limited_area_start_cells, register_one_card_limited_area

gfs_v17_host = pytest.importorskip("woof.core.gfs_v17_host")
mpas_column_suite = pytest.importorskip("woof.core.mpas_column_suite")
netCDF4 = pytest.importorskip("netCDF4")


def _mesh(n, *, donor=None, original=None):
    arrays = {} if original is None else {"cell_order_original": np.asarray(original)}
    attrs = {} if donor is None else {"regional_garbage_donor_cell": donor}
    return SimpleNamespace(dimensions={"nCells": n}, arrays=arrays, attrs=attrs)


def _start(path, n):
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", n)
        for name, values in {"gfs_slmsk": np.ones(n), "gfs_weasd": np.arange(n, dtype=float) + 10.0}.items():
            d.createVariable(name, "f8", ("nCells",))[:] = values
    return path


@pytest.fixture(autouse=True)
def _clean_registration():
    yield
    gfs_v17_host.register_start_file(None)


def test_the_garbage_column_reads_the_donor_and_the_mesh_width_stays():
    cells, total = limited_area_start_cells(_mesh(6, donor=2), 7)
    assert cells.tolist() == [0, 1, 2, 3, 4, 5, 2] and total == 6
    cells, total = limited_area_start_cells(_mesh(6), 7)                     # no donor named: the last cell
    assert cells.tolist() == [0, 1, 2, 3, 4, 5, 5]
    cells, _ = limited_area_start_cells(_mesh(4, donor=1, original=[3, 0, 2, 1]), 5)
    assert cells.tolist() == [3, 0, 2, 1, 0]                                 # the start is in the original order
    assert limited_area_start_cells(_mesh(6), 6) is None                     # a global host: nothing to register
    with pytest.raises(ValueError, match="garbage column"):
        limited_area_start_cells(_mesh(6), 9)


def test_one_cards_limited_area_host_seeds_its_frame_from_the_start(tmp_path):
    """The engine's own start reader (woof mpas_column_suite._seed_gfs_surface_from_start) on a 6-cell start and
    a 7-column host: with the registration this module makes it fills every column, the garbage one from its donor;
    with the registration the driver made before (no cells) it stops as the Iowa run did."""
    path = _start(tmp_path / "init.nc.gfs_v17.nc", 6)
    gfs_v17_host.register_start_file(path)
    host = {"regional": {}, "prepared": SimpleNamespace(mesh=_mesh(6, donor=2)), "constructor_values": {"n_columns": 7}}
    seed = mpas_column_suite._seed_gfs_surface_from_start
    with pytest.raises(ValueError, match="reshape"):
        seed(str(path), {"snow": np.zeros((1, 7))}, 7, cells=gfs_v17_host.registered_start_cells(),
             nmesh=gfs_v17_host.registered_start_nmesh())
    host["prepared"].mesh.arrays["areaCell"] = np.arange(1.0, 7.0)
    receipt = register_one_card_limited_area(host)
    assert receipt == {"start": str(path), "columns": 7, "mesh_cells": 6, "garbage_reads_cell": 2,
                       "mesh_cell_areas": True}
    # the resolution row's areas are the mesh's six, as limited-area ranks register them, not the host's seven
    from woof.core import gfs_v17_whole_mesh
    assert gfs_v17_whole_mesh.cell_area(np.full(7, 99.0)).tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    fields = {"snow": np.zeros((1, 7))}
    seed(str(path), fields, 7, cells=gfs_v17_host.registered_start_cells(), nmesh=gfs_v17_host.registered_start_nmesh())
    assert fields["snow"].ravel().tolist() == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 12.0]


def test_a_global_host_another_suite_and_no_start_are_left_as_they_are(tmp_path):
    path = _start(tmp_path / "init.nc.gfs_v17.nc", 6)
    gfs_v17_host.register_start_file(path)
    whole = {"regional": None, "prepared": SimpleNamespace(mesh=_mesh(6)), "constructor_values": {"n_columns": 6}}
    assert register_one_card_limited_area(whole) is None
    assert register_one_card_limited_area({**whole, "regional": {}}) is None   # limited area, no garbage column
    assert gfs_v17_host.registered_start_cells() is None
    gfs_v17_host.register_start_file(None)
    limited = {"regional": {}, "prepared": SimpleNamespace(mesh=_mesh(6)), "constructor_values": {"n_columns": 7}}
    assert register_one_card_limited_area(limited) is None                     # no gfs_v17 start: another suite


def test_the_one_card_driver_registers_before_it_builds_the_backend():
    import inspect
    from woof.hex.drivers import run_cuda_v841_forecast as driver

    source = inspect.getsource(driver.execute_forecast)
    assert source.index("register_one_card_limited_area(host)") < source.index("proof._construct_device_stack(")
