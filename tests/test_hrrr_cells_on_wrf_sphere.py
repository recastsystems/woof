"""HRRR's cells are placed where HRRR has them.

HRRR is a WRF run: its cells lie on WPS's 6,370 km sphere.  Its GRIB header
names 6,371.229 km, and the grid was read on that, which put every cell past
its place by 1.9e-4 of the distance from the south-west corner: 0.5 km in
Colorado, 1.2 km and more in the north-east.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

# XLAT_M/XLONG_M of HRRR CONUS v4's own geo_em at its south-west and
# north-east mass points.
SOUTH_WEST = (21.138123, -122.719528)
NORTH_EAST = (47.843636, -60.901367)
NX, NY = 1799, 1059


def _km(a, b):
    la, lb = np.radians(a[0]), np.radians(b[0])
    dlon = np.radians(a[1] - b[1])
    h = np.sin((la - lb) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin(dlon / 2) ** 2
    return 2 * 6370.0 * float(np.arcsin(np.sqrt(h)))


def _corner(grid):
    lat, lon = grid.ij_to_latlon(float(NX), float(NY))
    return float(lat), float(lon)


def _native():
    from woof.ingest.hrrr import hrrr_source_grid
    return hrrr_source_grid()


def _declared(name):
    from woof.mapped_source import declared_lambert_source_grid
    from importlib import resources
    document = json.loads(
        (resources.files("woof") / "authorities" / name).read_text(encoding="utf-8"))
    return declared_lambert_source_grid(document["grid"]["parameters"])


def _donor(table):
    from importlib import resources
    from woof.ingest.land_state import _donor_grid
    document = json.loads((resources.files("woof") / "data" / table).read_text(encoding="utf-8"))
    row = next(d for d in document["donors"] if d["id"].startswith("hrrr-f00"))
    projection = {"lat1": 21.138123, "lon1": 237.280472, "latin1": 38.5, "latin2": 38.5,
                  "lov": 262.5, "dlon": 3000.0, "dlat": 3000.0, "nx": NX, "ny": NY}
    return _donor_grid(projection, row["grib2"]["earth_radius_m"])


def _window():
    from woof.source_adapters import get_source_adapter
    return get_source_adapter("hrrr").coverage_window.grid()


def _export():
    """The grid `woof export --earth2 e2s-hrrr-3km` samples a forecast on for StormCast."""
    from importlib import resources
    from woof.static.lambert import EARTH_RADIUS_M, LambertGrid
    document = json.loads((resources.files("woof") / "data/ml_export/profiles.json").read_text(encoding="utf-8"))
    row = document["profiles"]["e2s-hrrr-3km"]
    scale = EARTH_RADIUS_M / row["radius"]
    return LambertGrid(ref_lat=row["lat0"], ref_lon=row["lon0"] - 360, truelat1=row["truelat1"],
                       truelat2=row["truelat2"], stand_lon=row["stand_lon"] - 360, dx=row["dx"] * scale,
                       dy=row["dy"] * scale, e_we=NX + 1, e_sn=NY + 1, known_x=1.0, known_y=1.0)


@pytest.mark.parametrize("grid", [
    _native,
    lambda: _declared("rw-wps-hrrr-native-grib2.mapping.json"),
    lambda: _declared("rw-wps-hrrr-prs-grib2.mapping.json"),
    lambda: _declared("rw-wps-hrrr-surface-vegetation-grib2.mapping.json"),
    lambda: _donor("start-air.v1.json"),
    lambda: _donor("soil/land-state.v1.json"),
    _window,
    _export,
], ids=["hrrr", "hrrr-native", "hrrr-prs", "vegetation", "air-donor", "soil-donor", "coverage", "export"])
def test_the_far_corner_is_hrrrs_own(grid):
    assert _km(_corner(grid()), NORTH_EAST) < 0.01


def test_strict_keeps_the_header_sphere():
    code = ("from woof.ingest.hrrr import hrrr_source_grid as g; "
            "a,b=g().ij_to_latlon(1799.,1059.); print(float(a),float(b))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "GPUWM_WRF_EXACT": "1"}).stdout.split()
    assert 1.0 < _km((float(out[0]), float(out[1])), NORTH_EAST) < 1.4


def test_rrfs_keeps_the_sphere_its_post_interpolates_to():
    from woof.source_adapters import get_source_adapter
    assert get_source_adapter("rrfs").coverage_window.earth_radius_m == 6371229.0


# HRRR's own (i, j) of the first cell of each StormCast window, counted from 1.
STORMCAST = {"stormcast": (580, 274), "stormcast-conus": (4, 18)}


def _stormcast(name):
    from importlib import resources
    from woof.mapped_source import load_mapping
    return load_mapping(str(resources.files("woof") / "authorities" /
                            f"rw-wps-earth2-{name}-hrrr-netcdf.mapping.json"))["grid"]


def _window_offsets(grid, name, truth):
    """Distance (km) of every 16th cell of the window from the same HRRR cell on TRUTH."""
    (i0, j0), p = STORMCAST[name], grid["parameters"]
    from woof.mapped_source import declared_lambert_source_grid
    placed = declared_lambert_source_grid(p)
    j, i = np.meshgrid(np.arange(0, p["ny"], 16), np.arange(0, p["nx"], 16), indexing="ij")
    a = placed.ij_to_latlon(i + 1.0, j + 1.0)
    b = truth.ij_to_latlon(i + float(i0), j + float(j0))
    la, lb = np.radians(a[0]), np.radians(b[0])
    dlon = np.radians(np.asarray(a[1]) - np.asarray(b[1]))
    h = np.sin((la - lb) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin(dlon / 2) ** 2
    return 2 * 6370.0 * np.arcsin(np.sqrt(h))


@pytest.mark.parametrize("name", STORMCAST)
def test_stormcast_cells_are_hrrrs(name):
    """StormCast's cells are HRRR's; its files carry them on the header's sphere, 0.6 km off on average."""
    offsets = _window_offsets(_stormcast(name), name, _native())
    assert offsets.max() < 0.001, (offsets.mean(), offsets.max())


@pytest.mark.parametrize("name", STORMCAST)
def test_stormcast_files_are_checked_on_the_sphere_they_are_written_on(name):
    from woof.static.lambert import LambertGrid
    grid = _stormcast(name)
    assert grid["file_coordinates"]["earth_radius_m"] == 6371229.0
    dx = 3000.0 * 6370000.0 / 6371229.0
    header = LambertGrid(ref_lat=21.138123, ref_lon=-122.719528, truelat1=38.5, truelat2=38.5, stand_lon=-97.5,
                         dx=dx, dy=dx, e_we=1800, e_sn=1060, known_x=1.0, known_y=1.0)
    written = {"parameters": {**grid["parameters"], **grid["file_coordinates"]}}
    assert _window_offsets(written, name, header).max() < 0.001
    assert _window_offsets(written, name, _native()).mean() > 0.55


def test_strict_leaves_stormcast_where_its_file_writes_it():
    code = ("import json; from importlib import resources; from woof.mapped_source import load_mapping; "
            "g = load_mapping(str(resources.files('woof') / 'authorities' / "
            "'rw-wps-earth2-stormcast-hrrr-netcdf.mapping.json'))['grid']; "
            "print(json.dumps([g['parameters'][k] for k in ('lat1', 'lon1', 'earth_radius_m')] + ['file_coordinates' in g]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "GPUWM_WRF_EXACT": "1"}).stdout
    assert json.loads(out) == [31.139358359689744, 252.46869011943866, 6371229.0, False]


def test_file_coordinates_of_another_window_are_refused():
    from woof.mapped_source import _validate_grid_declaration
    grid = _stormcast("stormcast")
    grid = {**grid, "file_coordinates": {**grid["file_coordinates"], "lat1": 31.2}}
    with pytest.raises(ValueError, match="within one cell"):
        _validate_grid_declaration(grid, "netcdf")
