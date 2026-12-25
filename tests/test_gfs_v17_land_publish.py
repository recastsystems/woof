"""The gfs_v17 group's land state reaches the history fields (CPU).

Breakage these prevent: in every gfs_v17 run, smois/tslb/sh2o in the history (and soilw/soilt in gfs-sfcf) were the
start's values at every hour, and the 0 h frame showed the init's decoded snow (twice the snow water) instead of
the host's (4 Dec 2026, 60 km L55, GFS and GEFS starts)."""
import numpy as np
import pytest

from woof.core import mpas_column_suite as mcs

NCOL = 6
MASK = np.array([1, 1, 0, 2, 1, 0], dtype=np.int32)   # land, land, sea, ice, land, sea


def _fields():
    return {
        "smois": np.full((4, NCOL), 1.0, np.float32),
        "tslb": np.full((4, NCOL), 271.0, np.float32),
        "sh2o": np.full((4, NCOL), 1.0, np.float32),
        "snow": np.zeros(NCOL, np.float32),
        "snowh": np.zeros(NCOL, np.float32),
    }


def test_soil_layers_published_at_land_columns_only():
    pool = {
        "sea_land_ice_mask": MASK.copy(),
        "volume_fraction_of_condensed_water_in_soil": np.tile(np.array([.30, .25, .20, .15])[:, None], NCOL),
        "soil_temperature": np.tile(np.array([280., 281., 282., 283.])[:, None], NCOL),
        "volume_fraction_of_unfrozen_water_in_soil": np.tile(np.array([.29, .24, .19, .14])[:, None], NCOL),
    }
    f = _fields()
    mcs._publish_gfs_surface(pool, f, NCOL)
    land = MASK == 1
    np.testing.assert_allclose(f["smois"][:, land], np.tile(np.array([.30, .25, .20, .15], np.float32)[:, None], 3))
    np.testing.assert_allclose(f["tslb"][0, land], 280.0)
    np.testing.assert_allclose(f["sh2o"][3, land], 0.14, rtol=1e-6)
    # water and ice keep the driver's own convention
    assert np.all(f["smois"][:, ~land] == 1.0)
    assert np.all(f["tslb"][:, ~land] == 271.0)


def test_soil_change_in_the_host_reaches_the_frame():
    smc = np.full((4, NCOL), 0.30)
    pool = {"sea_land_ice_mask": MASK.copy(), "volume_fraction_of_condensed_water_in_soil": smc}
    f = _fields()
    mcs._publish_gfs_surface(pool, f, NCOL)
    smc[0] -= 0.01                       # the land step dries the top layer
    mcs._publish_gfs_surface(pool, f, NCOL)
    np.testing.assert_allclose(f["smois"][0, MASK == 1], 0.29, rtol=1e-6)


def test_snow_depth_published_in_metres():
    pool = {"lwe_thickness_of_surface_snow_amount": np.full(NCOL, 40.0), "lwe_surface_snow": np.full(NCOL, 120.0)}
    f = _fields()
    mcs._publish_gfs_surface(pool, f, NCOL)
    np.testing.assert_allclose(f["snow"], 40.0)
    np.testing.assert_allclose(f["snowh"], 0.12, rtol=1e-6)


def test_layer_count_mismatch_is_left_alone():
    pool = {"sea_land_ice_mask": MASK.copy(), "soil_temperature": np.full((4, NCOL), 280.0)}
    f = {"tslb": np.full((9, NCOL), 271.0, np.float32)}     # a 9-layer land model's field is not this one
    mcs._publish_gfs_surface(pool, f, NCOL)
    assert np.all(f["tslb"] == 271.0)


def test_zero_hour_frame_takes_the_start_state(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "x.gfs_v17.nc"
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", NCOL)
        d.createVariable("gfs_slmsk", "f8", ("nCells",))[:] = MASK.astype(float)
        d.createVariable("gfs_weasd", "f8", ("nCells",))[:] = np.arange(NCOL) * 10.0
        d.createVariable("gfs_snowd", "f8", ("nCells",))[:] = np.arange(NCOL) * 50.0
        for k in range(4):
            d.createVariable(f"gfs_stc{k + 1}", "f8", ("nCells",))[:] = 280.0 + k
            d.createVariable(f"gfs_smc{k + 1}", "f8", ("nCells",))[:] = 0.3 - 0.05 * k
            d.createVariable(f"gfs_slc{k + 1}", "f8", ("nCells",))[:] = 0.2 - 0.05 * k
    f = _fields()
    f["snow"][:] = 999.0                 # the init's decoded snow, which the frame must not show
    mcs._seed_gfs_surface_from_start(str(path), f, NCOL)
    np.testing.assert_allclose(f["snow"], np.arange(NCOL) * 10.0)
    np.testing.assert_allclose(f["snowh"], np.arange(NCOL) * 0.05, rtol=1e-6)
    land = MASK == 1
    np.testing.assert_allclose(f["smois"][2, land], 0.2, rtol=1e-6)
    np.testing.assert_allclose(f["tslb"][3, land], 283.0)
    assert np.all(f["smois"][:, ~land] == 1.0)


def test_zero_hour_seed_follows_the_rank_cells(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "x.gfs_v17.nc"
    nmesh = 10
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", nmesh)
        d.createVariable("gfs_slmsk", "f8", ("nCells",))[:] = np.ones(nmesh)
        d.createVariable("gfs_weasd", "f8", ("nCells",))[:] = np.arange(nmesh) * 1.0
    cells = np.array([9, 7, 5, 3, 1, 0])
    f = _fields()
    mcs._seed_gfs_surface_from_start(str(path), f, NCOL, cells=cells, nmesh=nmesh)
    np.testing.assert_allclose(f["snow"], cells.astype(float))


# k-icec: the history's xice (gfs-sfcf icec) is the ice concentration the GFS host steps on, from 0 h on.
# THE BREAKAGE THESE PREVENT (hex 0.7.5 known issue, 60 km, 3 Dec 2026 00Z ifs and aifs starts): the history's icec
# was the init's sea ice, 1 at every water cell whose source skin was below 271 K, while the host ran on GFS's own
# concentration (median 0.93 there).
def test_sea_ice_published_from_the_host_concentration():
    fice = np.array([0.0, 0.0, 0.0, 0.62, 0.0, 0.18])
    pool = {"sea_land_ice_mask": MASK.copy(), "sea_ice_area_fraction_of_sea_area_fraction": fice}
    f = _fields()
    f["xice"] = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0], np.float32)     # the init's 271 K ice
    mcs._publish_gfs_surface(pool, f, NCOL)
    np.testing.assert_allclose(f["xice"], fice.astype(np.float32))
    fice[3] = 0.55                       # the sea-ice step melts the ice
    mcs._publish_gfs_surface(pool, f, NCOL)
    assert f["xice"][3] == np.float32(0.55)


def test_zero_hour_frame_takes_the_start_sea_ice(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "x.gfs_v17.nc"
    fice = np.array([0.0, 0.0, 0.0, 0.93, 0.0, 0.2])
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", NCOL)
        d.createVariable("gfs_slmsk", "f8", ("nCells",))[:] = MASK.astype(float)
        d.createVariable("gfs_fice", "f8", ("nCells",))[:] = fice
    f = _fields()
    f["xice"] = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0], np.float32)
    mcs._seed_gfs_surface_from_start(str(path), f, NCOL)
    np.testing.assert_allclose(f["xice"], fice.astype(np.float32))


def test_snow_cover_leaf_area_canopy_water_and_ground_heat_flux_reach_the_frame():
    """The history had none of the four: the driver's arrays kept their launch fill (leaf area 2, the rest 0)."""
    pool = {
        "sea_land_ice_mask": MASK.copy(),
        "surface_snow_area_fraction": np.array([.9, .2, .7, .7, 0., .7]),
        "surface_snow_area_fraction_over_ice": np.full(NCOL, .8),
        "leaf_area_index": np.array([.5, 4., 9.99e20, 9.99e20, 1., 9.99e20]),
        "canopy_water_amount": np.array([.1, .2, 5., 5., .3, 5.]),
        "upward_heat_flux_in_soil": np.array([30., -80., 7., 7., 0., 7.]),
    }
    f = _fields() | {"snowc": np.zeros((1, NCOL), np.float32), "lai": np.full((1, NCOL), 2.0, np.float32),
                     "canwat": np.zeros((1, NCOL), np.float32), "grdflx": np.zeros((1, NCOL), np.float32)}
    mcs._publish_gfs_surface(pool, f, NCOL)
    np.testing.assert_allclose(f["snowc"][0], [.9, .2, 0., .8, 0., 0.], rtol=1e-6)
    np.testing.assert_allclose(f["lai"][0], [.5, 4., 0., 0., 1., 0.], rtol=1e-6)
    np.testing.assert_allclose(f["canwat"][0], [.1, .2, 0., 0., .3, 0.], rtol=1e-6)
    np.testing.assert_allclose(f["grdflx"][0], [-30., 80., 0., 0., 0., 0.], rtol=1e-6)   # positive into the soil
    # an engine field the pool has nothing for keeps the driver's own
    mcs._publish_gfs_surface({"sea_land_ice_mask": MASK.copy()}, f, NCOL)
    np.testing.assert_allclose(f["lai"][0], [.5, 4., 0., 0., 1., 0.], rtol=1e-6)


def test_the_runoff_totals_reach_the_history_apart():
    """The suite accumulates surface runoff and the sum of both; no output had either (hex 0.7.14)."""
    pool = {"sea_land_ice_mask": MASK.copy(), "surface_runoff": np.linspace(0.0, 5.0, NCOL),
            "total_runoff": np.linspace(0.0, 5.0, NCOL) + 0.25}
    f = {name: np.zeros((1, NCOL), np.float32) for name in ("sfcrunoff", "udrunoff")}
    mcs._publish_gfs_surface(pool, f, NCOL)
    land = MASK == 1
    np.testing.assert_allclose(f["sfcrunoff"][0, land], pool["surface_runoff"][land], rtol=1e-6)
    np.testing.assert_allclose(f["udrunoff"][0, land], 0.25, rtol=1e-6)
    assert not f["sfcrunoff"][0, ~land].any() and not f["udrunoff"][0, ~land].any()
