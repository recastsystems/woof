"""The wind's rotation is the grid's own geometry, on both hemispheres.

geogrid's SINALPHA leaves the hemisphere out, metgrid's wind rotation has it
(rotate_winds_module.F:173,224).  Turning the start and boundary winds with
geogrid's field set them up to twice the map angle off south of the equator:
4 to 8 m/s rms at 300 hPa over Argentina and southern Australia (GFS,
17 Aug 2026 00 UTC), against the height field they came with.
"""
import numpy as np
import pytest

from woof import numerics
from woof.ingest.horiz import lambert_rotation
from woof.ingest.preprocess_backend import _rotate_earth_to_grid_cpu
from woof.static.lambert import LambertGrid
from woof.static import projection
from woof.static.projection import MercatorGrid, PolarStereoGrid

GRIDS = {
    "oklahoma": (LambertGrid, 35.0, -97.5, 30.0, 60.0, -97.5),
    "argentina": (LambertGrid, -35.0, -60.0, -30.0, -60.0, -60.0),
    "off-centre": (LambertGrid, -34.0, 18.0, -30.0, -60.0, 28.0),
    "arctic": (PolarStereoGrid, 75.0, 30.0, 70.0, 0.0, 0.0),
    "antarctic": (PolarStereoGrid, -75.0, 30.0, -70.0, 0.0, 0.0),
    "tropics": (MercatorGrid, -10.0, 130.0, -10.0, 0.0, 130.0),
}


def _grid(name):
    kind, lat, lon, first, second, stand = GRIDS[name]
    return kind(ref_lat=lat, ref_lon=lon, truelat1=first, truelat2=second,
                stand_lon=stand, dx=12000.0, dy=12000.0, e_we=61, e_sn=51)


def _north_on_the_grid(grid, lat, lon):
    """The grid components of a unit wind toward true north, by stepping north."""
    x0, y0 = grid.latlon_to_ij(lat, lon)
    x1, y1 = grid.latlon_to_ij(lat + 1.0e-3, lon)
    length = np.hypot(x1 - x0, y1 - y0)
    return (x1 - x0) / length, (y1 - y0) / length


@pytest.fixture(params=["fast", "strict"])
def mode(request, monkeypatch):
    monkeypatch.setattr(numerics, "_mode", request.param)
    return request.param


@pytest.mark.parametrize("name", GRIDS)
@pytest.mark.parametrize("stagger", ["mass", "u", "v"])
def test_a_wind_toward_the_pole_follows_the_meridian(name, stagger, mode):
    grid = _grid(name)
    lat, lon = {"mass": grid.latlon_mass, "u": grid.latlon_u, "v": grid.latlon_v}[stagger]()
    east, north = np.zeros(lat.shape, np.float32), np.ones(lat.shape, np.float32)
    u, v = _rotate_earth_to_grid_cpu(east, north, *lambert_rotation(grid, stagger))
    want_u, want_v = _north_on_the_grid(grid, lat, lon)
    np.testing.assert_allclose(u, want_u, rtol=0, atol=2e-5)
    np.testing.assert_allclose(v, want_v, rtol=0, atol=2e-5)


@pytest.mark.parametrize("name", GRIDS)
def test_the_stored_field_is_the_true_angle_and_geogrids_in_strict(name, mode):
    grid = _grid(name)
    sina, cosa = grid.rotation_m()
    want_u, want_v = _north_on_the_grid(grid, *grid.latlon_mass())
    southern = name in ("argentina", "off-centre", "antarctic")
    sign = -1.0 if southern and mode == "strict" else 1.0
    np.testing.assert_allclose(sina, sign * want_u, rtol=0, atol=1e-5)
    np.testing.assert_allclose(cosa, want_v, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(grid.native_static_geometry()["SINALPHA"], sina)
    # A WPS file's field is brought to the same convention, once.
    lat, lon = grid.latlon_mass()
    code = {"lambert": 1, "polar": 2, "mercator": 3}[grid.map_proj]
    how = dict(map_proj=code, truelat1=grid.truelat1, stand_lon=grid.stand_lon)
    from_file = projection.stored_sinalpha(grid.rotation(lon)[0], lon, **how)
    np.testing.assert_allclose(from_file, sina, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(projection.stored_sinalpha(from_file, lon, **how), from_file)


@pytest.mark.parametrize("name", GRIDS)
def test_a_child_reads_the_angle_the_model_stores_from_a_wrf_file(name, mode):
    """THE BREAKAGE THIS PREVENTS: a child of a southern stock WRF file held +11.15 degrees where -11.15 is right."""
    from types import SimpleNamespace

    from woof.offline_child import _read_record

    class Record(SimpleNamespace):
        def __getitem__(self, _):
            return self.values

    grid = _grid(name)
    lon = grid.latlon_mass()[1]
    dims = ("Time", "south_north", "west_east")
    parent = SimpleNamespace(
        filepath=lambda: "wrfout_d01", TRUELAT1=grid.truelat1, STAND_LON=grid.stand_lon,
        MAP_PROJ={"lambert": 1, "polar": 2, "mercator": 3}[grid.map_proj],
        variables={"XLONG": Record(values=lon[None], dimensions=dims),
                   "SINALPHA": Record(values=grid.rotation(lon)[0][None], dimensions=dims)})
    np.testing.assert_allclose(_read_record(parent, "SINALPHA"), grid.rotation_m()[0], rtol=0, atol=1e-7)


@pytest.mark.parametrize("name", GRIDS)
@pytest.mark.parametrize("writer,old", [("3.0.19", True), (None, True), ("3.0.20", False), ("0+unknown", False)])
def test_a_southern_tree_of_an_older_version_is_prepared_again(name, writer, old):
    from woof.ingest.prepared_cache import PreparedCacheMismatchError, refuse_old_southern_winds

    header = {} if writer is None else {"writer": {"gpuwm_version": writer}}
    if old and name in ("argentina", "off-centre", "antarctic"):
        with pytest.raises(PreparedCacheMismatchError, match="woof go runs/a.toml --prepare-only"):
            refuse_old_southern_winds(header, _grid(name), "runs/a.toml")
    else:
        refuse_old_southern_winds(header, _grid(name))
