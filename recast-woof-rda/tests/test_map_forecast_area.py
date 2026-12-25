"""The 4D-Var's maps show where the forecast ends, as the maps of ``woof hex`` do (cycle_driver.forecast_area_argument)."""
from __future__ import annotations

import json
import math

import netCDF4
import numpy as np
import pytest

from woof_rda.engines.fast import cycle_driver as fd


def _mesh(path, zone=True, edge=True):
    """Five by five square cells of a degree, the outer row a boundary zone."""
    n = 5
    corner = lambda r, c: r * (n + 1) + c + 1  # noqa: E731
    owners = {}
    for r in range(n):
        for c in range(n):
            ring = [corner(r, c), corner(r, c + 1), corner(r + 1, c + 1), corner(r + 1, c)]
            for a, b in zip(ring, ring[1:] + ring[:1]):
                owners.setdefault((min(a, b), max(a, b)), []).append(r * n + c + 1)
    with netCDF4.Dataset(path, "w") as grid:
        for name, size in (("nCells", n * n), ("nEdges", len(owners)), ("nVertices", (n + 1) ** 2), ("TWO", 2)):
            grid.createDimension(name, size)
        grid.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = [
            (cells + [0 if edge else cells[0]])[:2] for cells in owners.values()]
        grid.createVariable("verticesOnEdge", "i4", ("nEdges", "TWO"))[:] = list(owners)
        rows, columns = np.divmod(np.arange((n + 1) ** 2), n + 1)
        grid.createVariable("latVertex", "f8", ("nVertices",))[:] = np.radians(30.0 + rows)
        grid.createVariable("lonVertex", "f8", ("nVertices",))[:] = np.radians(275.0 + columns)
        if zone:
            grid.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = [
                0 if 1 <= r <= 3 and 1 <= c <= 3 else 7 for r in range(n) for c in range(n)]
    return path


def test_the_ground_a_region_s_maps_do_not_draw_is_shaded(tmp_path):
    """THE BREAKAGE THIS PREVENTS: the map window is a box round a region that is a circle and whose outer seven rows are
    not drawn; Louisville and Birmingham, outside a forecast over Tennessee, looked dry on its maps."""
    flag, path = fd.forecast_area_argument(_mesh(tmp_path / "region.grid.nc"), tmp_path)
    (area,) = json.loads(open(path, encoding="utf-8").read())["areas"]
    assert flag == "--overlays" and area["outside"]
    (ring,) = area["rings"]
    assert len(ring) == 12 and {lat for lat, _ in ring} == {31.0, 32.0, 33.0, 34.0}
    # With its words the temperature map's line is too long, and the hour moves to a row the minutes do not replace.
    assert "note" not in area


def test_a_globe_s_maps_are_drawn_as_before(tmp_path):
    assert fd.forecast_area_argument(_mesh(tmp_path / "globe.grid.nc", zone=False, edge=False), tmp_path) == []
    assert not (tmp_path / "forecast-area.json").exists()


@pytest.mark.parametrize("wesn", [(-85.0, -76.0, 27.2, 35.4), (-94.12, -82.88, 32.10, 39.50), (140.0, 152.0, -40.0, -30.0),
                                  (-5.0, 7.0, -4.0, 6.0)])
def test_the_converted_window_covers_the_whole_map(wesn):
    """THE BREAKAGE THIS PREVENTS: the window was measured through the middle of the box, and a white margin stood on each
    side of the map. Every point of the box's edge, on a conic map about its middle, lies in the window now."""
    west, east, south, north = wesn
    lat0, lon0, width, height = (float(x) for x in fd.convert_window(wesn).split(":")[1].split(","))
    assert (lat0, lon0) == pytest.approx((0.5 * (south + north), 0.5 * (west + east)))
    t = np.linspace(0.0, 1.0, 101)
    lat = np.radians(np.concatenate([south + t * (north - south)] * 2 + [np.full(101, south), np.full(101, north)]))
    lon = np.radians(np.concatenate([np.full(101, west), np.full(101, east)] + [west + t * (east - west)] * 2) - lon0)
    p0 = math.radians(lat0)
    # azimuthal equal-area about the middle: within 1 % of a conic one at these sizes
    k = np.sqrt(2.0 / (1.0 + math.sin(p0) * np.sin(lat) + math.cos(p0) * np.cos(lat) * np.cos(lon)))
    x = 6371.0 * k * np.cos(lat) * np.sin(lon)
    y = 6371.0 * k * (math.cos(p0) * np.sin(lat) - math.sin(p0) * np.cos(lat) * np.cos(lon))
    assert 1.01 * np.abs(x).max() <= 0.5 * width and 1.01 * np.abs(y).max() <= 0.5 * height
    assert 0.5 * width < 1.12 * np.abs(x).max() and 0.5 * height < 1.12 * np.abs(y).max(), "no more than needed"
