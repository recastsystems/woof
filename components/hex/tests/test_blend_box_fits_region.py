"""The box a blended start cuts by is fitted to the region the start is for.

THE BREAKAGE THIS CLOSES (0.7.6): the cut was always the one lat-lon box inscribed in the inside source's whole map,
25.0-49.65 N, 123.1-71.9 W for RRFS and HRRR, whose west side the Lambert map's south-west corner pins.  A start over
Washington and Oregon was cut with the coast, the Olympics and the Cascades' west slope outside the box and the rest
inside the taper, so it got next to no RRFS.  Now the door fits the box to the mesh's interior (a limited-area mesh),
its refined core (a zoom globe) or ``--blend-core``, and keeps the whole-map box wherever that gives the region as
much of the inside source (the middle of CONUS: unchanged)."""
import math
from pathlib import Path

import numpy as np
import pytest

from woof.hex import blend_start as blend
from woof.hex import init_sources

WHOLE_MAP = {"south": 25.0, "north": 49.65, "west": -123.1, "east": -71.9}
#: Coastal and west-slope points of Washington and Oregon the whole-map box leaves out (all west of 123.1 W).
PNW_WEST = {"Astoria": (46.19, -123.83), "Hoquiam": (46.98, -123.89), "Newport": (44.63, -124.05),
            "Coos Bay": (43.37, -124.22), "Forks": (47.95, -124.39), "Tillamook": (45.46, -123.84)}


def _lattice_grid(path: Path, south, north, west, east, step, *, rings=0, fine=None) -> Path:
    """A grid file with cells on a lat-lon lattice: ``rings`` outer rows marked as boundary rings (a limited-area
    mesh), and when ``fine`` (a box) is given, cells inside it a sixteenth of the others' area (a refined core)."""

    from netCDF4 import Dataset

    lat, lon = np.meshgrid(np.arange(south, north + step / 2, step), np.arange(west, east + step / 2, step),
                           indexing="ij")
    area = np.full(lat.shape, 9.0e8)
    if fine is not None:
        inside = (lat >= fine[0]) & (lat <= fine[1]) & (lon >= fine[2]) & (lon <= fine[3])
        area[inside] = 9.0e8 / 16.0
    mask = np.zeros(lat.shape, dtype=np.int32)
    if rings:
        mask[:rings, :] = mask[-rings:, :] = mask[:, :rings] = mask[:, -rings:] = 1
    index = np.arange(lat.size).reshape(lat.shape)
    neighbours = np.full(lat.shape + (4,), -1, dtype=np.int32)
    neighbours[1:, :, 0], neighbours[:-1, :, 1] = index[:-1, :], index[1:, :]
    neighbours[:, 1:, 2], neighbours[:, :-1, 3] = index[:, :-1], index[:, 1:]
    neighbours = neighbours.reshape(-1, 4)
    counts = (neighbours >= 0).sum(axis=1)
    neighbours = np.sort(np.where(neighbours >= 0, neighbours, np.iinfo(np.int32).max), axis=1)
    neighbours = np.where(neighbours == np.iinfo(np.int32).max, -1, neighbours)
    with Dataset(str(path), "w") as d:
        d.createDimension("nCells", lat.size)
        d.createDimension("maxEdges", 4)
        d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = neighbours + 1
        d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = counts
        d.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat.ravel())
        d.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon.ravel())
        d.createVariable("areaCell", "f8", ("nCells",))[:] = area.ravel()
        if rings:
            d.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = mask.ravel()
    return path


def _inside(box, point):
    return box["south"] <= point[0] <= box["north"] and box["west"] <= point[1] <= box["east"]


def test_whole_map_box_is_unchanged_with_no_region():
    assert blend.inscribed_box("rrfs") == WHOLE_MAP
    assert blend.inscribed_box("hrrr") == WHOLE_MAP


def test_pacific_northwest_mesh_gets_the_coast(tmp_path):
    # A limited-area mesh over Washington and Oregon (the regional door's 3 km box at 45.6 N 120.6 W), lattice cells.
    grid = _lattice_grid(tmp_path / "pnw.grid.nc", 41.0, 50.2, -127.6, -113.6, 0.1, rings=3)
    region = blend.start_region(grid)
    assert region is not None and region.kind == "limited-area interior"
    whole = blend.region_weight(np.array([[WHOLE_MAP[s] for s in blend.SIDES]]), region, 400.0)[0]
    box = blend.inscribed_box("rrfs", region=region, taper_km=400.0)
    fitted = blend.region_weight(np.array([[box[s] for s in blend.SIDES]]), region, 400.0)[0]
    assert box != WHOLE_MAP
    assert [name for name, point in PNW_WEST.items() if _inside(WHOLE_MAP, point)] == []
    assert [name for name, point in PNW_WEST.items() if not _inside(box, point)] == []
    assert box["west"] <= -126.0, box
    assert fitted > whole + 0.10, (whole, fitted)
    # The fitted box lies inside RRFS's map: the door's own trim leaves it as it is.
    source = blend._SourceMap("rrfs", 0.05)
    raw = {"south": box["south"] - blend.BOX_INSET_DEG, "north": box["north"] + blend.BOX_INSET_DEG,
           "west": box["west"] - blend.BOX_INSET_DEG, "east": box["east"] + blend.BOX_INSET_DEG}
    assert source.holds(raw)


def test_door_cut_for_a_pacific_northwest_mesh_takes_the_fitted_box(tmp_path):
    # The door's choice is made on this mesh's own cuts (plan_cut pulls each side in by the rings).
    grid = _lattice_grid(tmp_path / "pnw.grid.nc", 41.0, 50.2, -127.6, -113.6, 0.1, rings=3)
    region = blend.start_region(grid)
    box, plan, choice = blend.choose_cut(grid, "rrfs", region, 400.0)
    assert choice["box"] == "fitted", choice
    assert choice["region_weight_by_box"]["fitted"] > choice["region_weight_by_box"]["whole map"] + 0.05, choice
    assert plan["region_box"]["west"] < -124.4, plan["region_box"]  # the coast is inside the cut
    assert plan == blend.plan_cut(grid, box)


def test_door_cut_in_the_middle_of_conus_is_the_cut_it_was(tmp_path):
    grid = _lattice_grid(tmp_path / "plains.grid.nc", 31.0, 41.0, -104.0, -91.0, 0.1, rings=3)
    box, plan, choice = blend.choose_cut(grid, "rrfs", blend.start_region(grid), 400.0)
    # The whole-map box and its cut; the fitted box is only named beside it, for a cut RRFS's map would not hold.
    assert (box, choice["box"]) == (WHOLE_MAP, "whole map")
    assert set(choice) <= {"box", "boxes"}
    assert plan == blend.plan_cut(grid, WHOLE_MAP)


def test_auto_start_reaches_a_portland_core():
    # The zoom globe's automatic start: a 150 km core about Portland reaches 124.6 W, outside the whole-map box, so
    # it fell back to GFS alone; the box fitted to the core holds it and the start blends RRFS.
    table = init_sources.load_table(None)
    row, why = blend.auto_source(table, (45.52, -122.68), 150.0)
    assert row == "rrfs-gfs", why


@pytest.mark.parametrize("centre,radius_km", [((36.0, -97.5), 648.0), ((38.5, -96.5), 2100.0)])
def test_middle_of_conus_keeps_the_whole_map_box(centre, radius_km):
    region = blend.cap_region(centre, radius_km)
    assert blend.inscribed_box("rrfs", region=region, taper_km=400.0) == WHOLE_MAP
    assert blend.inscribed_box("hrrr", region=region, taper_km=300.0) == WHOLE_MAP


def test_middle_of_conus_limited_area_mesh_keeps_the_whole_map_box(tmp_path):
    grid = _lattice_grid(tmp_path / "plains.grid.nc", 31.0, 41.0, -104.0, -91.0, 0.1, rings=3)
    assert blend.inscribed_box("rrfs", region=blend.start_region(grid), taper_km=400.0) == WHOLE_MAP


def test_region_outside_the_map_keeps_the_whole_map_box():
    region = blend.cap_region((61.22, -149.90), 300.0)
    assert blend.inscribed_box("rrfs", region=region, taper_km=400.0) == WHOLE_MAP


def test_uniform_globe_has_no_region_and_a_zoom_globe_its_core(tmp_path):
    uniform = _lattice_grid(tmp_path / "uniform.grid.nc", -60.0, 60.0, -180.0, 179.0, 3.0)
    assert blend.start_region(uniform) is None
    zoom = _lattice_grid(tmp_path / "zoom.grid.nc", -60.0, 60.0, -180.0, 179.0, 1.0, fine=(42.0, 49.0, -125.0, -117.0))
    region = blend.start_region(zoom)
    assert region.kind == "refined core"
    assert region.bounds() == pytest.approx({"south": 42.0, "north": 49.0, "west": -125.0, "east": -117.0})


def test_blend_core_is_a_cap():
    region = blend.cap_region((45.0, -120.0), 300.0)
    distance = np.degrees(np.arccos(np.clip(
        np.sin(np.radians(region.lat)) * math.sin(math.radians(45.0)) + np.cos(np.radians(region.lat))
        * math.cos(math.radians(45.0)) * np.cos(np.radians(region.lon + 120.0)), -1.0, 1.0)))
    assert region.lat.size > 2000
    assert float(distance.max()) * blend.KM_PER_DEGREE <= 300.0 + 1e-6


def test_a_fitted_box_needs_the_taper():
    with pytest.raises(blend.BlendRefusal, match="taper_km"):
        blend.inscribed_box("rrfs", region=blend.cap_region((45.0, -120.0), 300.0))


@pytest.mark.parametrize("reflect", [False, True])
def test_cut_does_not_trim_a_face_for_a_corner_already_outside_it(reflect):
    # The first cell is nearer the south side, but the second cell forces
    # the west side past them both. Only the third cell still binds south.
    lat = np.array([1., 4., .2, .7, 5.])
    lon = np.array([1.2, 1.5, 5., 4., 4.])
    if reflect:
        lat, lon = -lat, -lon
    hops = np.array([7, 7, 7, 8, 9])
    lo, hi = (-10., 0.) if reflect else (0., 10.)
    box = dict(south=lo, north=hi, west=lo, east=hi)
    cut = blend.cut_box(lat, lon, hops, box, 8)
    np.testing.assert_array_equal(blend._in_box(lat, lon, cut), hops >= 8)


def test_cut_rechecks_the_other_sides_before_recovering_a_corner():
    # Two sides can each be extended alone but extending both admits a
    # forbidden corner. No expansion may drop an already selected cell.
    lat = np.array([.1, .10001, .06, 5., 6.])
    lon = np.array([.10001, .1, 5., .06, 6.])
    hops = np.array([7, 7, 8, 8, 9])
    cut = blend.cut_box(lat, lon, hops, dict(south=0., north=10., west=0., east=10.), 8)
    kept = blend._in_box(lat, lon, cut)
    assert kept[-1] and not kept[:2].any() and kept[2:4].sum() == 1


@pytest.mark.parametrize("outer_edge, accepted", [(29.05, True), (25.0, False)])
def test_fitted_cut_reuses_the_decoder_grid_only_if_every_edge_fits(tmp_path, monkeypatch, outer_edge, accepted):
    from netCDF4 import Dataset
    from woof.hex import cull_door

    def write_grid(path, edge):
        _lattice_grid(path, 29., 31., -85., -83., .25)
        with Dataset(path, "r+") as d:
            d.createDimension("nEdges", 1)
            d.createVariable("latEdge", "f8", ("nEdges",))[:] = np.radians(edge)
            d.createVariable("lonEdge", "f8", ("nEdges",))[:] = np.radians(-84.)

    decoder = tmp_path / "original.grid.nc"
    write_grid(decoder, 29.1)
    initial = decoder.read_bytes()
    box = dict(south=29., north=31., west=-85., east=-83.)
    taken = {"box": box, "plan": {"region_box": dict(box, south=29.5)},
             "attempts": [{"guard_rings": 3}]}

    def plan(grid, candidate, *, guard_rings, recover_corners):
        assert guard_rings == 3 and recover_corners
        return {"region_box": candidate, "region": {}}

    def cull(engine, grid, region_path, out, **options):
        write_grid(out, outer_edge)
        return {"output": str(out)}

    monkeypatch.setattr(blend, "plan_cut", plan)
    monkeypatch.setattr(cull_door, "cull_one", cull)
    result = blend._recover_fitted_cut(decoder, decoder, taken, blend.cap_region((29.6, -84.), 50.), 100., None)
    assert (result is not None) == accepted
    assert decoder.read_bytes() == initial
