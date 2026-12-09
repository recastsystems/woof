"""Regression tests for CoupledOcean open-ocean mask and gfs_v17 surface skin updates.

THE BREAKAGE THIS PREVENTS (0.7.6 before this fix):
1. Standard global MPAS meshes have no lakemask variable and mark ~153 disconnected inland lake
   cells (Great Slave Lake, Lake Balkhash, Caspian Sea, Great Lakes, etc.) with landmask == 0.
   CoupledOcean built its sea mask solely from landmask == 0, allowing the 1-deg ocean grid to
   own inland lakes and coastal land cells.
2. Under gfs_v17, CoupledOcean.publish() called MPAS service.convert_surface() (which overwrote
   driver.fields['tsk'] on ALL landmask==0 cells, including non-owned inland lakes) and checked
   MPAS xice instead of GFS sea_ice_area_fraction_of_sea_area_fraction / sea_land_ice_mask,
   clobbering 100%-sea-ice coastal cells (Amur estuary, Norton Sound) by up to +23 K.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import ocean_coupled


def test_open_ocean_sea_mask_excludes_inland_lakes_and_gfs_land():
    # 10 cells:
    # 0..4: connected open-ocean component (5 cells)
    # 5: coastal cell with landmask=0 in MPAS static and GFS landfrac=0.65: coupled by its ocean fraction (0.35)
    # 6..7: disconnected inland lake component (2 cells, e.g. Great Slave Lake, landmask=0, no lakemask)
    # 8: explicit lakemask=1 cell adjacent to ocean
    # 9: land cell (landmask=1)
    landmask = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.int32)
    lakemask = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.int32)
    gfs_landfrac = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.65, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    coc = np.zeros((10, 3), dtype=np.int32)
    neoc = np.zeros(10, dtype=np.int32)
    edges = {
        0: [1, 4, 8],
        1: [0, 2],
        2: [1, 3],
        3: [2, 4],
        4: [3, 0],
        5: [4, 9],
        6: [7, 9],
        7: [6, 9],
        8: [0, 9],
        9: [5, 6, 7],
    }
    for i, nbrs in edges.items():
        neoc[i] = len(nbrs)
        for j, nb in enumerate(nbrs):
            coc[i, j] = nb + 1

    sea = ocean_coupled.open_ocean_sea_mask(
        landmask,
        lakemask=lakemask,
        gfs_landfrac=gfs_landfrac,
        cells_on_cell=coc,
        n_edges_on_cell=neoc,
    )
    expected = np.array([True, True, True, True, True, True, False, False, False, False])
    np.testing.assert_array_equal(sea, expected)
    frac = ocean_coupled.cell_ocean_fraction(sea, gfs_landfrac=gfs_landfrac)
    np.testing.assert_allclose(frac, [1, 1, 1, 1, 1, 0.35, 0, 0, 0, 0], rtol=0, atol=1e-6)
    # a cell GFS calls all land is never sea, whatever the MPAS land mask says
    all_land = gfs_landfrac.copy(); all_land[5] = 1.0
    sea_land = ocean_coupled.open_ocean_sea_mask(landmask, lakemask=lakemask, gfs_landfrac=all_land,
                                                 cells_on_cell=coc, n_edges_on_cell=neoc)
    assert not sea_land[5]


@pytest.mark.gpu
def test_gfs_v17_publish_preserves_inland_lakes_and_gfs_sea_ice():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")

    # 4 cells:
    # 0: open ocean, owned, ice-free -> MUST update tsk to new ocean skin (281.5 + 0.2 = 281.7 K)
    # 1: inland lake, NOT owned -> MUST remain untouched (259.26 K)
    # 2: coastal full sea ice (Amur estuary): owned=True, MPAS xice=0.0, GFS fice=1.0, slmsk=2 -> MUST remain 254.86 K
    # 3: land, NOT owned -> MUST remain 265.00 K
    o = object.__new__(ocean_coupled.CoupledOcean)
    o.owned = cp.asarray([True, False, True, False])
    o.threshold = 0.5
    o.ocean_frac = cp.asarray([1.0, 0.0, 1.0, 0.0])  # the merged coupler blends by ocean fraction

    convert_calls = []
    refresh_calls = []

    driver_fields = {
        "sst": cp.asarray([280.0, 274.69, 273.15, 273.15], dtype=cp.float32),
        "tsk": cp.asarray([280.2, 259.26, 254.86, 265.00], dtype=cp.float32),
        "xice": cp.asarray([0.0, 0.0, 0.0, 0.0], dtype=cp.float32),
    }
    gf = {
        "reference_sea_surface_temperature": cp.asarray([280.0, 274.69, 273.15, 273.15], dtype=cp.float32),
        "sea_surface_temperature": cp.asarray([280.2, 274.69, 273.15, 273.15], dtype=cp.float32),
        "surface_skin_temperature_over_water": cp.asarray([280.2, 274.69, 273.15, 273.15], dtype=cp.float32),
        "sea_ice_area_fraction_of_sea_area_fraction": cp.asarray([0.0, 0.86, 1.0, 0.0], dtype=cp.float32),
        "sea_land_ice_mask": cp.asarray([0.0, 2.0, 2.0, 1.0], dtype=cp.float32),
    }
    seam = SimpleNamespace(
        gfs_physics_group=True,
        _driver=SimpleNamespace(fields=driver_fields),
        _gfs_host=SimpleNamespace(f=gf),
    )

    class _Service:
        backend = SimpleNamespace(_seam=seam)
        owned = {
            "sst": cp.asarray([280.0, 274.69, 273.15, 273.15], dtype=cp.float32),
            "sstsk": cp.asarray([280.0, 274.69, 273.15, 273.15], dtype=cp.float32),
            ocean_coupled.PREFIX + "sst_atm": cp.asarray([281.5, 274.69, 277.95, 273.15], dtype=cp.float32),
        }

        def convert_surface(self):
            convert_calls.append(True)
            # Simulate MPAS physics_update_sst clobbering inland lakes from sst
            driver_fields["tsk"][1] = self.owned["sst"][1]

        def refresh_classification(self):
            refresh_calls.append(True)

    o.service = _Service()
    o.publish(convert=True)

    assert convert_calls == []
    assert len(refresh_calls) == 1
    tsk = cp.asnumpy(driver_fields["tsk"])
    np.testing.assert_allclose(tsk[0], 281.7, rtol=0, atol=1e-4)
    np.testing.assert_array_equal(tsk[1], np.float32(259.26))
    np.testing.assert_array_equal(tsk[2], np.float32(254.86))
    np.testing.assert_array_equal(tsk[3], np.float32(265.00))
