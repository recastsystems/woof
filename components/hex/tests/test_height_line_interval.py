"""Pressure-level maps draw their height lines at one interval a level and view, whatever the hour: the real renderer.

THE BREAKAGE THIS PREVENTS (hex 3 km run over Oklahoma, 18 Dec 2026): the 850 hPa map had one thin line every 6 dam and
no label, so on a flat day it read as a state border. The lines are now every 3 dam at 925, 850 and 700 hPa, 1.5 on a
map under 800 km across and 0.75 under 350 km, and 6 on a whole-globe map. The level and the view choose, never the
hour's heights: a flat hour and one with a deep low of the same run have the same lines (engine patch 0059).
"""
import os
import subprocess

import numpy as np
import pytest

from woof.hex import engines

netCDF4 = pytest.importorskip("netCDF4")
Image = pytest.importorskip("PIL.Image")

NZ = 8
#: name: south, north, west, east, grid spacing in degrees, GPUWM_GRID_LABEL
VIEWS = {"globe": (-90.0, 90.0, -180.0, 178.0, 2.0), "region": (20.0, 25.4, -60.0, -54.0, 0.03),
         "area": (20.0, 21.2, -60.0, -58.8, 0.03)}


def renderer():
    """This distribution's own renderer, or one named in the environment; a bare checkout falls back on WOOF's other one."""
    path, where = engines.locate(engines.RENDERER)
    if path is None or where == "woof's bridge directories":
        pytest.skip(f"no rw_wrfbatch of this distribution (found: {where}); set WOOF_HEX_RW_WRFBATCH to a built one")
    return path


def frame(path, view, hour, rise_dam):
    """A converted hex frame whose heights rise evenly by `rise_dam` from its south edge to its north edge, calm."""
    south, north, west, east, step = VIEWS[view]
    lat, lon = np.meshgrid(np.linspace(south, north, round((north - south) / step) + 1),
                           np.linspace(west, east, round((east - west) / step) + 1), indexing="ij")
    ny, nx = lat.shape
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as d:
        for name, size in (("Time", None), ("DateStrLen", 19), ("south_north", ny), ("west_east", nx),
                           ("south_north_stag", ny + 1), ("west_east_stag", nx + 1), ("bottom_top", NZ),
                           ("bottom_top_stag", NZ + 1)):
            d.createDimension(name, size)
        metres = np.float32(step * 111177.0)
        d.setncatts({"SIMULATION_START_DATE": "2026-10-31_06:00:00", "START_DATE": "2026-10-31_06:00:00",
                     "WEST-EAST_GRID_DIMENSION": nx + 1, "SOUTH-NORTH_GRID_DIMENSION": ny + 1,
                     "BOTTOM-TOP_GRID_DIMENSION": NZ + 1, "GRID_ID": 1, "PARENT_ID": 0, "MAP_PROJ": 6,
                     "DX": metres, "DY": metres, "TRUELAT1": np.float32(0.0), "TRUELAT2": np.float32(0.0),
                     "STAND_LON": np.float32(lon.mean()), "CEN_LAT": np.float32(lat.mean()),
                     "CEN_LON": np.float32(lon.mean()), "MOAD_CEN_LAT": np.float32(lat.mean()),
                     "POLE_LAT": np.float32(90.0), "POLE_LON": np.float32(0.0), "GPUWM_MODEL_LABEL": "hex",
                     "GPUWM_GRID_LABEL": "test"})
        times = d.createVariable("Times", "S1", ("Time", "DateStrLen"))
        times[0, :] = np.array(list(f"2026-10-31_{hour:02d}_00_00"), dtype="S1")
        surface = ("Time", "south_north", "west_east")
        mass, stag = ("Time", "bottom_top") + surface[1:], ("Time", "bottom_top_stag") + surface[1:]
        # Mass levels 500 m, 1,000 m, ... in a scale height of 8 km, all raised alike towards the north.
        edges = (np.arange(NZ + 1) * 500.0 + 250.0)[:, None, None]
        centres = (edges[1:] + edges[:-1]) / 2.0
        rise = 10.0 * rise_dam * ((lat - south) / (north - south) - 0.5)[None]
        for name, dims, value in (("XLAT", surface, lat), ("XLONG", surface, lon), ("HGT", surface, 0.0),
                                  ("SINALPHA", surface, 0.0), ("COSALPHA", surface, 1.0), ("PHB", stag, 9.81 * edges),
                                  ("PH", stag, 9.81 * rise), ("T", mass, 0.0), ("P", mass, 0.0),
                                  ("PB", mass, 101325.0 * np.exp(-centres / 8000.0)), ("QVAPOR", mass, 0.005),
                                  ("PSFC", surface, 101325.0), ("T2", surface, 288.0), ("Q2", surface, 0.005),
                                  ("U10", surface, 0.0), ("V10", surface, 0.0),
                                  ("U", ("Time", "bottom_top", "south_north", "west_east_stag"), 0.0),
                                  ("V", ("Time", "bottom_top", "south_north_stag", "west_east"), 0.0)):
            d.createVariable(name, "f4", dims)[0, ...] = value


def intervals(tmp_path, view, hour, rise_dam):
    """The interval of each level's map, from the lines that cross it: rows that are dark over a third of the width."""
    work = tmp_path / f"{view}-{hour}"
    work.mkdir()
    file = work / f"wrfout_d01_2026-10-31_{hour:02d}_00_00"
    frame(file, view, hour, rise_dam)
    done = subprocess.run([str(renderer()), "--store-root", str(work / "store"), "--out-dir", str(work / "out"),
                           "--products", "925mb_height_winds,850mb_height_winds,700mb_height_winds", "--barbs",
                           "--frames", "all", str(file)], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "RUSTWX_THEME": ""})
    assert done.returncode == 0, done.stdout + done.stderr
    found = {}
    for level in (925, 850, 700):
        picture, = (work / "out").rglob(f"*{level}mb_height_winds*.png")
        dark = np.asarray(Image.open(picture).convert("L")) < 90
        rows = dark.sum(axis=1) > dark.shape[1] / 3
        lines = int(np.count_nonzero(rows[1:] & ~rows[:-1])) - 2  # the frame's top and bottom are the other two
        found[level] = min((0.75, 1.5, 3.0, 6.0), key=lambda step: abs(rise_dam / step - lines))
    return found


def test_the_interval_is_the_levels_and_the_views(tmp_path):
    assert intervals(tmp_path, "globe", 6, 72.0) == {925: 6.0, 850: 6.0, 700: 6.0}
    assert intervals(tmp_path, "region", 6, 9.0) == {925: 1.5, 850: 1.5, 700: 1.5}
    assert intervals(tmp_path, "area", 6, 6.0) == {925: 0.75, 850: 0.75, 700: 0.75}


def test_every_hour_of_a_run_has_one_interval(tmp_path):
    flat, steep = intervals(tmp_path, "region", 6, 4.5), intervals(tmp_path, "region", 7, 36.0)
    assert flat == steep == {925: 1.5, 850: 1.5, 700: 1.5}
