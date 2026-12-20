"""A blended start on a zoom globe cuts by a box whose real cut the inside source's map holds, anywhere inside that map.

THE BREAKAGE THIS CLOSES (published 0.7.6, the site's zoom globe: 96 -> 3 km zoom globe, 400 km core at 35.5N
97.5W, 163,522 cells, hrrr-gfs 2026-12-08 06Z): the whole-map box and the box fitted to the core both scored 1.000, the
tie kept the whole-map box, and the fitted box was never planned.  The real cull of the whole-map box reaches 24.83N and
71.00W on the zoom's coarse outer cells and edges, and the intermediate door's box over them leaves HRRR's grid past its
south-east corner, so the door refused the start (rc 2: "leaves hrrr's native grid on its east side and has no ground
left to give there").  ``decoder_box_fits`` returned True for the native HRRR road without checking, so no other box
or guard ring was tried.  A core near HRRR's south edge failed the same way.  Now the door checks the real cut with the
intermediate door's own box, keeps the fitted box beside the whole-map box, grows it by the cut's ring pull-in so the
core gets full weight, and refuses by name a core outside the map.

The cut points below are the cells and edges that set the intermediate door's box (extreme latitude and longitude),
read from the real cull (rw_mpas_mesh) of the site's mesh (sha256 dfae46aa...), and of that mesh rotated on the sphere
so the 400 km core's rim sits 150 km inside each edge of HRRR's grid (test host hex-t2-night/blendbox/edges.json).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import blend_start as blend  # noqa: E402
from woof.hex import init_sources  # noqa: E402
from woof.hex.cli import build_parser  # noqa: E402

WHOLE_MAP = {"south": 25.0, "north": 49.65, "west": -123.1, "east": -71.9}
ZOOM_CORE = ((35.5, -97.5), 400.0)

#: (cells, edges) as (lat, lon east) degrees.
CUTS = {
    # The site zoom: the whole-map box's cut (published 0.7.6), refused by the intermediate door.
    "zoom whole map": ([[25.125881783, 283.34501142], [43.393595952, 288.558949228], [44.105660727, 236.522766259],
                        [50.054558588, 243.01838704]],
                       [[24.825421637, 283.311390775], [43.588608358, 289.00044739], [44.207896856, 236.042614311],
                        [50.379941384, 243.112072732]]),
    # The site zoom: the grown fitted box's cut (26.8-44.0N, 108.2-86.45W), taken by the door.
    "zoom fitted": ([[26.661499655, 270.682468321], [40.733386148, 251.670401708], [42.44048644, 273.993948254],
                     [44.149894692, 272.337441124]],
                    [[26.503658955, 270.703876111], [40.684348277, 251.49136774], [42.438617835, 274.210769985],
                     [44.301151299, 272.42110971]]),
    # Core at 29.211N 97.505W, 150 km inside HRRR's south edge: published 0.7.6 took the whole map; refused.
    "south whole map": ([[25.911373426, 244.187881582], [46.934805852, 237.20679629], [43.796435471, 288.951798078],
                         [49.84779048, 245.364912314]],
                        [[25.665231386, 244.152478761], [46.747217466, 236.641148323], [43.741202117, 289.555693936],
                         [50.31758636, 245.400324871]]),
    "south fitted": ([[25.014383852, 255.686977765], [34.631673883, 252.867308645], [36.00041795, 272.422818353],
                      [37.577804344, 270.908752728]],
                     [[24.923305233, 255.712800324], [34.589322868, 252.704011353], [36.002234412, 272.608709673],
                      [37.71844808, 270.972534255]]),
    # Cores 150 km inside the west (35.954N 121.609W), east (35.957N 73.402W) and north (47.781N 97.507W) edges.
    "west fitted": ([[30.71039975, 245.698123969], [41.005329098, 247.088458257], [42.671138453, 246.190054872],
                     [41.678414981, 234.909876078]],
                    [[30.620140488, 245.718226305], [40.995333052, 247.228449158], [42.779097474, 246.253565156],
                     [41.709953071, 234.833806815]]),
    "east fitted": ([[30.037825971, 279.008510522], [41.433369705, 276.043867224], [43.763409569, 278.216936615],
                     [42.673832328, 289.798913657]],
                    [[29.942816069, 278.947410498], [41.392072582, 275.87977951], [43.885764622, 278.304689873],
                     [42.708934729, 289.893421226]]),
    "north fitted": ([[39.56602778, 270.965209671], [41.461970169, 273.134230403], [51.575754177, 270.536686304],
                      [41.467530153, 251.864693101]],
                     [[39.429298455, 270.955346555], [41.748773761, 273.324083041], [51.636357828, 270.503359577],
                      [41.479310509, 251.693791518]]),
}


def _cut(path: Path, name: str) -> Path:
    """A grid file holding a real cut's extreme cells and edges (what the intermediate door's box is drawn over)."""

    cells, edges = CUTS[name]
    with netCDF4.Dataset(str(path), "w") as dataset:
        for location, points in (("Cell", cells), ("Edge", edges)):
            dataset.createDimension("n" + location, len(points))
            for coordinate, index in (("lat", 0), ("lon", 1)):
                dataset.createVariable(coordinate + location, "f8", ("n" + location,))[:] = \
                    np.radians([point[index] for point in points])
    return path


def _lattice(path: Path, step: float, fine, *, south=-60.0, north=60.0, west=-180.0, east=179.75) -> Path:
    """A lat-lon lattice of cells (four neighbours each) with a refined core: cells inside ``fine`` (a box) a
    sixteenth of the others' area, so :func:`blend.start_region` finds the core as it does on a zoom globe."""

    lat, lon = np.meshgrid(np.arange(south, north + step / 2, step), np.arange(west, east + step / 2, step),
                           indexing="ij")
    area = np.full(lat.shape, 9.0e8)
    inside = (lat >= fine[0]) & (lat <= fine[1]) & (lon >= fine[2]) & (lon <= fine[3])
    area[inside] = 9.0e8 / 16.0
    index = np.arange(lat.size).reshape(lat.shape)
    neighbours = np.full(lat.shape + (4,), -1, dtype=np.int32)
    neighbours[1:, :, 0], neighbours[:-1, :, 1] = index[:-1, :], index[1:, :]
    neighbours[:, 1:, 2], neighbours[:, :-1, 3] = index[:, :-1], index[:, 1:]
    neighbours = neighbours.reshape(-1, 4)
    counts = (neighbours >= 0).sum(axis=1)
    neighbours = np.sort(np.where(neighbours >= 0, neighbours, np.iinfo(np.int32).max), axis=1)
    neighbours = np.where(neighbours == np.iinfo(np.int32).max, -1, neighbours)
    with netCDF4.Dataset(str(path), "w") as d:
        d.createDimension("nCells", lat.size)
        d.createDimension("maxEdges", 4)
        d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = neighbours + 1
        d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = counts
        d.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat.ravel())
        d.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon.ravel())
        d.createVariable("areaCell", "f8", ("nCells",))[:] = area.ravel()
    return path


#: The site zoom's refined core as a lat-lon box (start_region of the real mesh: 31.40-39.62N, 102.45-92.47W).
ZOOM_FINE = (31.40, 39.62, -102.45, -92.47)


# --- the check on the real cut --------------------------------------------------------------------------------------
def test_native_check_refuses_the_zoom_whole_map_cut(tmp_path):
    # Published 0.7.6 said True here, and the intermediate door then refused the same cut.
    assert not blend.decoder_box_fits(_cut(tmp_path / "cut.grid.nc", "zoom whole map"), "hrrr")


def test_native_check_refuses_the_whole_map_cut_of_a_core_near_the_south_edge(tmp_path):
    assert not blend.decoder_box_fits(_cut(tmp_path / "cut.grid.nc", "south whole map"), "hrrr")


@pytest.mark.parametrize("name", ["zoom fitted", "south fitted", "west fitted", "east fitted", "north fitted"])
def test_native_check_takes_the_fitted_cuts(tmp_path, name):
    from woof.hex import hrrr_intermediate as h

    cut = _cut(tmp_path / "cut.grid.nc", name)
    assert blend.decoder_box_fits(cut, "hrrr")
    h.target_from_mesh(cut, h.source_row("hrrr"))  # the intermediate door's own box: no refusal


# --- the choice -----------------------------------------------------------------------------------------------------
def test_a_tie_names_the_fitted_box_beside_the_whole_map(tmp_path):
    grid = _lattice(tmp_path / "zoom.grid.nc", 1.0, ZOOM_FINE)
    region = blend.start_region(grid)
    box, plan, choice = blend.choose_cut(grid, "hrrr", region, 300.0)
    assert box == WHOLE_MAP and choice["box"] == "whole map"  # the default box is unchanged
    assert plan == blend.plan_cut(grid, WHOLE_MAP)
    fitted = choice["boxes"]["fitted"]
    assert fitted != WHOLE_MAP and blend.cap_inside_box(*ZOOM_CORE, fitted)


def test_door_takes_the_box_the_native_grid_holds(tmp_path):
    # The door's loop on the zoom: the whole-map box's real cut (stored) leaves HRRR; the fitted box's cut is taken
    # at one guard ring, before the whole-map box is retried with more.
    grid = _lattice(tmp_path / "zoom.grid.nc", 1.0, ZOOM_FINE)
    region_path, cut_grid = tmp_path / "cut-region.json", tmp_path / "cut.grid.nc"
    plan = blend.plan_cut(grid, WHOLE_MAP)
    fitted = {"south": 26.8, "north": 44.0, "west": -108.2, "east": -86.45}
    choice = {"box": "whole map", "boxes": {"whole map": WHOLE_MAP, "fitted": fitted}}
    seen = []

    def cull(path):
        region = json.loads(Path(path).read_text())
        whole = region["lon_deg"][0] < -110.0
        seen.append("whole map" if whole else "fitted")
        _cut(cut_grid, "zoom whole map" if whole else "zoom fitted")
        return {"seconds": 0.1}

    taken = blend.cut_for_source(grid, WHOLE_MAP, plan, choice, "hrrr", region_path, cut_grid, cull)
    assert taken["name"] == "fitted" and taken["box"] == fitted
    assert seen == ["whole map", "fitted"]
    assert [(a["box"], a["guard_rings"], a["decoder_box_fits"]) for a in taken["attempts"]] == \
        [("whole map", 1, False), ("fitted", 1, True)]


def test_a_cut_that_fits_is_the_only_cut(tmp_path):
    # Every start that built before: its chosen box's first cut fits, and nothing else is planned or cut.
    grid = _lattice(tmp_path / "zoom.grid.nc", 1.0, ZOOM_FINE)
    plan = blend.plan_cut(grid, WHOLE_MAP)
    calls = []

    def cull(path):
        calls.append(json.loads(Path(path).read_text()))
        _cut(tmp_path / "cut.grid.nc", "zoom fitted")
        return {"seconds": 0.1}

    taken = blend.cut_for_source(grid, WHOLE_MAP, plan, {"box": "whole map", "boxes": {
        "whole map": WHOLE_MAP, "fitted": {"south": 26.8, "north": 44.0, "west": -108.2, "east": -86.45}}},
        "hrrr", tmp_path / "cut-region.json", tmp_path / "cut.grid.nc", cull)
    assert taken["name"] == "whole map" and taken["plan"] == plan and calls == [plan["region"]]


def test_no_cut_that_fits_is_refused_by_name(tmp_path):
    grid = _lattice(tmp_path / "zoom.grid.nc", 1.0, ZOOM_FINE)

    def cull(path):
        _cut(tmp_path / "cut.grid.nc", "zoom whole map")
        return {}

    with pytest.raises(blend.BlendRefusal, match="hrrr's map holds no cut of the whole map box"):
        blend.cut_for_source(grid, WHOLE_MAP, blend.plan_cut(grid, WHOLE_MAP), {"box": "whole map"}, "hrrr",
                             tmp_path / "cut-region.json", tmp_path / "cut.grid.nc", cull)


def test_fitted_box_grows_until_the_core_has_full_weight(tmp_path):
    # Quarter-degree cells: plan_cut pulls each side in by eight rings (2 degrees), so the box fitted one taper beyond
    # the core leaves the core's rim inside the taper; grown by that pull-in, its cut gives the whole core full weight.
    grid = _lattice(tmp_path / "zoom.grid.nc", 0.25, ZOOM_FINE, south=15.0, north=60.0, west=-135.0, east=-60.0)
    region = blend.start_region(grid)
    first = blend.fitted_box("hrrr", region, 300.0)
    before = blend._plan_weight(blend.plan_cut(grid, first), region, 300.0)
    box, plan = blend.grown_fit(grid, "hrrr", region, 300.0, first)
    after = blend._plan_weight(plan, region, 300.0)
    assert before < 0.99 and after == pytest.approx(1.0, abs=1e-9), (before, after)
    assert box["south"] < first["south"] and box["north"] > first["north"]
    assert blend._SourceMap("hrrr", 0.05).holds({"south": box["south"] - blend.BOX_INSET_DEG,
                                                 "north": box["north"] + blend.BOX_INSET_DEG,
                                                 "west": box["west"] - blend.BOX_INSET_DEG,
                                                 "east": box["east"] + blend.BOX_INSET_DEG})


def test_no_pull_is_the_fit_it_was():
    region = blend.cap_region((45.52, -122.68), 150.0)
    source = blend._SourceMap("rrfs", 0.05)
    assert source.fitted(region, 400.0, blend.BOX_INSET_DEG) == \
        source.fitted(region, 400.0, blend.BOX_INSET_DEG, {side: 0.0 for side in blend.SIDES})


# --- a core outside the map ------------------------------------------------------------------------------------------
def test_core_outside_the_map_is_refused_by_name():
    refusal = blend.region_outside_refusal(blend.cap_region((61.22, -149.90), 400.0), Path("zoom.grid.nc"), "hrrr",
                                           300.0, "hrrr-gfs", "hrrr", "gfs-rrfs")
    assert refusal and "hrrr-gfs" in refusal and "lies outside hrrr's map" in refusal and "gfs-rrfs alone" in refusal
    for centre in ((35.5, -97.5), (29.211, -97.505), (35.954, -121.609), (35.957, -73.402), (47.781, -97.507)):
        assert blend.region_outside_refusal(blend.cap_region(centre, 400.0), Path("zoom.grid.nc"), "hrrr", 300.0,
                                            "hrrr-gfs", "hrrr", "gfs-rrfs") is None, centre


def test_named_blend_for_a_core_outside_the_map_refuses_before_any_build(tmp_path, monkeypatch):
    grid = _lattice(tmp_path / "anchorage.grid.nc", 1.0, (57.0, 65.0, -158.0, -141.0))
    given = tmp_path / "init.nc"
    with netCDF4.Dataset(str(given), "w") as d:
        d.createDimension("Time", None)
        d.createDimension("StrLen", 64)
        d.createVariable("xtime", "S1", ("Time", "StrLen"))[0, :] = np.array(list("2026-12-08_06:00:00".ljust(64)),
                                                                              dtype="S1")
    args = build_parser().parse_args([
        "init-source", "--source", "hrrr-gfs", "--cycle", "2026-12-08T06", "--out-dir", str(tmp_path / "blend"),
        "--grid", str(grid), "--static", str(grid), "--outside-init", str(given)])
    monkeypatch.setattr(blend, "_build_inside_and_blend", lambda *a, **k: pytest.fail("nothing may be cut or fetched"))
    with pytest.raises(blend.BlendRefusal, match=r"hrrr-gfs: the refined core .* lies outside hrrr's map"):
        init_sources.run_init_source_command(args)


# --- rrfs-gfs takes the same door -------------------------------------------------------------------------------------
def test_rrfs_gfs_takes_the_same_choice_and_loop(tmp_path):
    from woof.hex import packaged_intermediate

    if not packaged_intermediate.handles("rrfs"):
        pytest.skip("this install has no packaged RRFS road")
    grid = _lattice(tmp_path / "zoom.grid.nc", 1.0, ZOOM_FINE)
    _, _, choice = blend.choose_cut(grid, "rrfs", blend.start_region(grid), 400.0)
    assert choice["box"] == "whole map" and "fitted" in choice["boxes"]
    assert blend.decoder_box_fits(_cut(tmp_path / "fitted.grid.nc", "zoom fitted"), "rrfs")
    assert math.isfinite(blend.region_weight(np.array([[choice["boxes"]["fitted"][s] for s in blend.SIDES]]),
                                             blend.start_region(grid), 400.0)[0])
