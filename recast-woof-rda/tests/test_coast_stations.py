"""A station on land beside the sea is compared with land, not with the water cell it happens to fall in."""
import types

import numpy as np
from scipy.spatial import cKDTree

from woof_rda.engines.fast.multi_radar_obs_gpu import station_cells

# a row of cells 0.03 degrees apart on the equator: three of sea, then land
LON = np.arange(8) * 0.03
TREE = cKDTree(np.column_stack([np.zeros(8), LON]))
GEOM = types.SimpleNamespace(land_np=np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int8))


def cells(lons, networks=None, geom=GEOM):
    return station_cells(geom, TREE, np.zeros(len(lons)), np.asarray(lons), 1.0, networks)


def test_a_land_station_in_a_water_cell_takes_the_nearest_land_cell():
    away, cell = cells([0.062, 0.121], ["MADIS_ASOS", "MADIS_ASOS"])
    assert cell.tolist() == [3, 4]
    np.testing.assert_allclose(away, [0.028, 0.001], atol=1e-9)


def test_buoys_and_tide_gauges_stay_on_the_water():
    assert cells([0.062, 0.062], ["MARITIME", "MADIS_NOS-NWLON"])[1].tolist() == [2, 2]


def test_without_a_land_mask_the_nearest_cell_stands():
    assert cells([0.062], geom=types.SimpleNamespace())[1].tolist() == [2]


def test_a_station_with_no_land_about_it_keeps_its_cell():
    sea = types.SimpleNamespace(land_np=np.zeros(8, dtype=np.int8))
    assert cells([0.062], ["MADIS_ASOS"], sea)[1].tolist() == [2]
