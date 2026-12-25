"""render-anywhere item 4 (hex 0.6.2, 22 Nov 2026): a mesh's separate fine regions are views of their own.

On a mesh with two 3 km regions far apart (Singapore and Sabah, 1,500 km apart) the products door's Core zoom, its
only default sounding and the 3D export were one box over both and the coarse sea between. These tests hold the
region finder (woof.hex.fine_regions) to the places that showed it, on a synthetic lat-lon "mesh" whose cells carry
the same spacing pattern.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from woof.hex import fine_regions


def lattice(lat0, lat1, lon0, lon1, step):
    """A lat-lon lattice as MPAS-style arrays: latCell, lonCell (radians), cellsOnCell (1-based), nEdgesOnCell."""
    lats = np.arange(lat0, lat1 + 1e-9, step)
    lons = np.arange(lon0, lon1 + 1e-9, step)
    ny, nx = lats.size, lons.size
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    index = (jj * nx + ii).ravel()
    neighbours = np.zeros((index.size, 4), dtype=np.int64)
    for slot, (dj, di) in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0))):
        j2, i2 = jj.ravel() + dj, ii.ravel() + di
        ok = (j2 >= 0) & (j2 < ny) & (i2 >= 0) & (i2 < nx)
        neighbours[ok, slot] = j2[ok] * nx + i2[ok] + 1
    lat = np.radians(np.repeat(lats, nx))
    lon = np.radians(((np.tile(lons, ny) + 180.0) % 360.0) - 180.0)
    return lat, lon, neighbours, np.full(index.size, 4)


def spacing_with(lat, lon, boxes, fine=3.0, coarse=26.0):
    spacing = np.full(lat.size, coarse)
    dlat, dlon = np.degrees(lat), np.degrees(lon) % 360.0
    for la0, la1, lo0, lo1 in boxes:
        inside = (dlat >= la0) & (dlat <= la1) & (dlon >= lo0 % 360.0) & (dlon <= lo1 % 360.0)
        spacing[inside] = fine
    return spacing


def test_singapore_and_sabah_are_two_regions_largest_first():
    lat, lon, cells, edges = lattice(-2.0, 9.0, 100.0, 120.0, 0.05)
    spacing = spacing_with(lat, lon, [(-0.6, 1.55, 102.3, 104.65), (5.2, 7.0, 115.6, 118.2)])
    regions = fine_regions.regions_from_arrays(lat, lon, spacing, cells, edges)
    assert len(regions) == 2
    assert regions[0]["cells"] >= regions[1]["cells"]  # largest first
    sabah, singapore = sorted(regions, key=lambda r: -r["lat"])
    assert sabah["lat"] == pytest.approx(6.1, abs=0.1) and sabah["lon"] == pytest.approx(116.9, abs=0.1)
    assert singapore["lat"] == pytest.approx(0.475, abs=0.1) and singapore["lon"] == pytest.approx(103.475, abs=0.1)
    # each window is the region itself with the region plateau with a 15 per cent margin, not the 2,000 km between them
    assert 280 < sabah["width_km"] < 400 and 200 < sabah["height_km"] < 280
    assert 260 < singapore["width_km"] < 360 and 240 < singapore["height_km"] < 330
    assert sabah["window"].startswith("region:6.") and singapore["window"].startswith("region:0.")
    # the default sounding of a region with no city in it is on the region's own fine cells
    assert spacing_with(np.radians([sabah["centre_cell"]["lat"]]), np.radians([sabah["centre_cell"]["lon"]]),
                        [(5.2, 7.0, 115.6, 118.2)])[0] == 3.0


def test_the_cape_and_the_southern_ocean_one_above_the_other_are_two_regions():
    # case-south: two 3 km polygons 800 km apart, one above the other; the converter framed them as one 169 x 471 strip
    lat, lon, cells, edges = lattice(-43.0, -31.5, 15.5, 21.5, 0.05)
    spacing = spacing_with(lat, lon, [(-34.5, -32.35, 18.25, 19.95), (-42.0, -40.2, 16.8, 20.2)])
    regions = fine_regions.regions_from_arrays(lat, lon, spacing, cells, edges)
    assert len(regions) == 2
    assert all(r["height_km"] < 330 for r in regions)


def test_two_regions_close_together_stay_one_core():
    # Fiji's two 3 km polygons sit about 50 km apart: one box frames both well, as the converter's mesh window does.
    lat, lon, cells, edges = lattice(-20.0, -14.0, 176.0, 182.0, 0.04)
    spacing = spacing_with(lat, lon, [(-18.4, -17.3, 177.2, 178.7), (-17.0, -16.1, 178.9, 180.45)])
    regions = fine_regions.regions_from_arrays(lat, lon, spacing, cells, edges)
    assert len(regions) == 1


def test_a_region_across_180_is_framed_across_180_not_round_the_globe():
    lat, lon, cells, edges = lattice(-20.0, -14.0, 170.0, 190.0, 0.05)
    spacing = spacing_with(lat, lon, [(-17.3, -16.1, 178.25, 180.45), (-19.5, -18.8, 171.0, 172.0)])
    regions = fine_regions.regions_from_arrays(lat, lon, spacing, cells, edges)
    across = max(regions, key=lambda r: abs(r["lon"]))
    assert abs(abs(across["lon"]) - 179.35) < 0.15
    assert across["width_km"] < 400  # 2.2 degrees of longitude at 17 S, plus margin; not 358 degrees


def test_a_mesh_with_one_region_keeps_the_converter_mesh_window(monkeypatch, tmp_path):
    lat, lon, cells, edges = lattice(30.0, 40.0, -125.0, -115.0, 0.05)
    spacing = spacing_with(lat, lon, [(36.0, 38.5, -123.0, -119.5)])
    assert len(fine_regions.regions_from_arrays(lat, lon, spacing, cells, edges)) == 1
    monkeypatch.setattr(fine_regions, "mesh_regions", lambda mesh: [{"window": "region:1,1,1,1"}])
    assert fine_regions.mesh_window(tmp_path / "x.grid.nc") == ("mesh", None)
    assert fine_regions.separate_regions(None) is None


def test_a_whole_globe_is_centred_on_the_fine_region_and_a_uniform_globe_on_zero(monkeypatch):
    """render-anywhere item 24 (Fiji, hex 0.6.2): every whole-globe map was Robinson about 0, so a fine region on the
    date line sat half at each edge. The render door now names the fine region's longitude to the renderer."""
    import numpy as np
    from woof.hex import render_door

    lat, lon, cells, edges = lattice(-20.0, -14.0, 170.0, 190.0, 0.05)
    spacing = spacing_with(lat, lon, [(-17.3, -16.1, 178.25, 180.45)])
    fiji = fine_regions.regions_from_arrays(lat, lon, spacing, cells, edges)
    monkeypatch.setattr(fine_regions, "mesh_regions", lambda mesh: fiji)
    centre, why = render_door.globe_central_meridian("mesh.grid.nc")
    assert abs(abs(centre) - 179.35) < 0.2 and "middle of the globe" in why
    uniform = fine_regions.regions_from_arrays(lat, lon, np.full(lat.size, 15.0), cells, edges)
    monkeypatch.setattr(fine_regions, "mesh_regions", lambda mesh: uniform)
    assert render_door.globe_central_meridian("mesh.grid.nc") is None
    # the whole-globe graticule labels sit beside the map's own centre
    glat, glon = np.meshgrid(np.linspace(-89.5, 89.5, 90), np.linspace(-179.5, 179.5, 180), indexing="ij")
    labels = render_door.graticule_overlays(glat, glon, central_meridian=178.6)["labels"]
    assert {round(label["lon"], 1) for label in labels if label["text"].endswith(("N", "S"))} == {13.6}


def test_the_doors_take_each_region_as_its_own_view_points_and_export_grid(monkeypatch):
    from woof.hex import export_door, products_door

    regions = [
        {"lat": 6.1, "lon": 116.9, "width_km": 330.0, "height_km": 240.0, "cells": 5000, "finest_km": 3.0,
         "window": "region:6.1000,116.9000,330.0,240.0", "centre_cell": {"lat": 6.1, "lon": 116.9}},
        {"lat": 0.48, "lon": 103.48, "width_km": 300.0, "height_km": 280.0, "cells": 4000, "finest_km": 3.0,
         "window": "region:0.4800,103.4800,300.0,280.0", "centre_cell": {"lat": 0.48, "lon": 103.48}},
    ]
    monkeypatch.setattr(fine_regions, "mesh_regions", lambda mesh: [dict(r) for r in regions])
    window, why = fine_regions.mesh_window("mesh.grid.nc")
    assert window == regions[0]["window"] and "2 separate fine regions" in why
    plan = export_door.export_plan("mesh", "mesh.grid.nc")
    assert [(e["domain"], e["view"], e["window"]) for e in plan] == [
        (1, "mesh", regions[0]["window"]), (2, "mesh-2", regions[1]["window"])]
    points = products_door.fine_region_points(regions)
    # each region's own centre cell first, then the listed cities inside it: Sabah has none
    assert points == [("Core zoom centre", 6.1, 116.9), ("Core zoom 2 centre", 0.48, 103.48),
                      ("Singapore", 1.35, 103.82)]
    lat, lon, half = products_door.fine_union_centre(regions)
    assert 2.0 < lat < 4.5 and 108.0 < lon < 112.0 and half > 800.0
    assert products_door.view_title("refined-core-2") == "Core zoom 2 {spacing}"


def test_regions_come_in_the_order_the_spec_lists_them_with_its_names():
    """render-anywhere item 41 (the Cape mesh, 22 Nov 2026): "Core zoom" was the Southern Ocean box, because it had
    more cells, and the Western Cape the user listed first was "Core zoom 2". Regions now follow the spec."""
    lat, lon, cells, edges = lattice(-43.0, -31.0, 16.0, 21.0, 0.05)
    cape, ocean = (-34.5, -32.35, 18.25, 19.95), (-42.0, -40.2, 16.8, 20.2)
    regions = fine_regions.regions_from_arrays(lat, lon, spacing_with(lat, lon, [cape, ocean]), cells, edges)
    assert regions[0]["lat"] < -40   # by cells the ocean comes first
    spec = {"background_km": 120.0, "regions": [
        {"shape": {"kind": "cap", "center_deg": [-37.0, 18.5], "radius_km": 900}, "spacing_km": 24.0},
        {"name": "Western Cape", "spacing_km": 3.0, "shape": {"kind": "polygon", "vertices_deg": [
            [-34.5, 18.25], [-34.5, 19.95], [-32.35, 19.95], [-32.35, 18.25]]}},
        {"spacing_km": 3.0, "shape": {"kind": "polygon", "vertices_deg": [
            [-42.0, 16.8], [-42.0, 20.2], [-40.2, 20.2], [-40.2, 16.8]]}}]}
    ordered = fine_regions.spec_order(regions, spec)
    assert [r["lat"] > -36 for r in ordered] == [True, False]
    assert ordered[0]["name"] == "Western Cape" and "name" not in ordered[1]
    assert fine_regions.spec_order(regions, None) == regions          # no spec: largest first, as before


def test_the_spec_beside_the_grid_orders_the_mesh_regions(monkeypatch, tmp_path):
    import json

    grid = tmp_path / "mesh.grid.nc"
    grid.write_bytes(b"g")
    two = [{"lat": -41.1, "lon": 18.5, "width_km": 380.0, "height_km": 280.0, "cells": 6046},
           {"lat": -33.4, "lon": 19.1, "width_km": 243.0, "height_km": 328.0, "cells": 4476}]
    monkeypatch.setattr(fine_regions, "_regions_cached", lambda *a: tuple(two))
    assert [r["cells"] for r in fine_regions.mesh_regions(grid)] == [6046, 4476]
    (tmp_path / "resolution-spec.json").write_text(json.dumps({"regions": [
        {"spacing_km": 3.0, "shape": {"kind": "cap", "center_deg": [-33.4, 19.1], "radius_km": 150}},
        {"spacing_km": 3.0, "shape": {"kind": "cap", "center_deg": [-41.1, 18.5], "radius_km": 150}}]}))
    assert [r["cells"] for r in fine_regions.mesh_regions(grid)] == [4476, 6046]


def test_the_components_are_the_neighbour_passes_labels():
    """The C connected components give the labels the neighbour passes gave (each region named by its lowest cell),
    on a grid with refined patches, holes, a ring, single stray cells and padding slots (fine_regions._components
    names the cost the passes had at 13.4 M cells)."""
    import numpy as np

    from woof.hex.fine_regions import _components, _components_by_passes

    rng = np.random.default_rng(7)
    ny, nx = 90, 120
    count = ny * nx
    index = np.arange(count).reshape(ny, nx)
    cells_on_cell = np.zeros((count, 8), dtype=np.int32)
    n_edges = np.zeros(count, dtype=np.int32)
    for j in range(ny):
        for i in range(nx):
            near = [index[j + dj, i + di] + 1 for dj, di in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1))
                    if 0 <= j + dj < ny and 0 <= i + di < nx]
            cells_on_cell[index[j, i], :len(near)] = near
            n_edges[index[j, i]] = len(near)
            cells_on_cell[index[j, i], len(near):] = rng.integers(0, count + 1, 8 - len(near))  # padding is ignored
    for trial in range(6):
        refined = rng.random(count) < (0.35 + 0.1 * trial)
        refined[index[10:30, 10:40].ravel()] = True
        refined[index[50:80, 60:110].ravel()] = True
        refined[index[60:70, 75:95].ravel()] = trial % 2 == 0
        np.testing.assert_array_equal(_components(refined, cells_on_cell, n_edges),
                                      _components_by_passes(refined, cells_on_cell, n_edges))


def test_a_quasi_uniform_globe_has_no_fine_regions(monkeypatch, tmp_path):
    """hex 0.7.6 (8 Dec 2026, gfs_v17 at 60 km): the 60 km x1.163842 globe, 48.2 to 60.9 km, was split near its 12
    pentagons into 12 fine regions, so a plain render (window mesh) rendered a North Pacific box and whole-globe maps were
    centred on 175 W. A quasi-uniform mesh is one region, the converter's mesh window, centred on 0."""
    from woof.hex import render_door

    lat, lon, cells, edges = lattice(-60.0, 60.0, -180.0, 179.0, 1.0)
    # 12 patches 1.26 times finer than the rest, as the pentagons of an x1 mesh are
    spacing = np.full(lat.size, 60.9)
    dlat, dlon = np.degrees(lat), np.degrees(lon)
    for k in range(12):
        centre_lat, centre_lon = (-45.0 if k % 2 else 45.0), -165.0 + 30.0 * k
        spacing[(np.abs(dlat - centre_lat) < 6.0) & (np.abs(dlon - centre_lon) < 6.0)] = 48.2
    regions = fine_regions.regions_from_arrays(lat, lon, spacing, cells, edges)
    assert len(regions) == 1 and regions[0]["cells"] == lat.size and regions[0]["share"] == 1.0
    monkeypatch.setattr(fine_regions, "mesh_regions", lambda mesh: regions)
    assert fine_regions.mesh_window(tmp_path / "x1.163842.grid.nc") == ("mesh", None)
    assert render_door.globe_central_meridian("x1.163842.grid.nc") is None
    # a refined mesh (twice finer and more) keeps its regions: the same patches at 30 km are 12 regions again
    refined = np.where(spacing < 50.0, 30.0, 60.9)
    assert len(fine_regions.regions_from_arrays(lat, lon, refined, cells, edges)) == 12


NOVA_SCOTIA = [[43.3, -66.0], [43.8, -63.5], [45.3, -62.0], [46.0, -64.0], [45.5, -67.5], [44.2, -68.3]]
STATIC_ZONE = {"lat": 44.7, "lon": -65.1, "width_km": 520.0, "height_km": 330.0, "cells": 12507}
MOVING_CORE = {"lat": 54.25, "lon": -60.75, "width_km": 330.0, "height_km": 330.0, "cells": 9100}
CORE_CAP = {"kind": "cap", "center_deg": [54.25, -60.75], "radius_km": 150.0}


def test_a_moving_members_spec_named_for_its_grid_orders_and_names_its_views(monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS (E4 6 h moving case with a static zone, 17 Dec 2026): the members' specs
    (NAME.spec.json beside NAME.grid.nc) list the moving core first and name the static zone, but the door read only a
    resolution-spec.json, so the views came largest first: every segment showed the Nova Scotia zone titled "Moving
    core" and the Labrador core "Core zoom 2"."""
    import json

    grid = tmp_path / "mn05425e29925xstart.grid.nc"
    grid.write_bytes(b"g")
    monkeypatch.setattr(fine_regions, "_regions_cached", lambda *a: (dict(STATIC_ZONE), dict(MOVING_CORE)))
    assert [r["cells"] for r in fine_regions.mesh_regions(grid)] == [12507, 9100]     # no spec: largest first
    (tmp_path / "mn05425e29925xstart.spec.json").write_text(json.dumps({"background_km": 96.0, "regions": [
        {"shape": CORE_CAP, "spacing_km": 3.0, "transition_km": 30.0, "moving": True},
        {"name": "nova-scotia", "spacing_km": 3.0, "shape": {"kind": "polygon", "vertices_deg": NOVA_SCOTIA}}]}))
    (tmp_path / "start.spec.json").write_text(json.dumps({"regions": []}))       # another member's: not this grid's
    ordered = fine_regions.mesh_regions(grid)
    assert [r["cells"] for r in ordered] == [9100, 12507]
    assert "name" not in ordered[0] and ordered[1]["name"] == "nova-scotia"


def test_the_moving_core_comes_first_whatever_place_the_spec_gives_it():
    """A spec staged before 0.7.7 listed the static zone first (and named none): the region marked "moving" is still
    the first view, so the moving run's "Moving core" headline goes to it."""
    regions = [dict(STATIC_ZONE), dict(MOVING_CORE)]
    staged = {"regions": [{"spacing_km": 3.0, "shape": {"kind": "polygon", "vertices_deg": NOVA_SCOTIA}},
                          {"spacing_km": 3.0, "shape": CORE_CAP, "moving": True}]}
    assert [r["cells"] for r in fine_regions.spec_order(regions, staged)] == [9100, 12507]
    unmarked = {"regions": [dict(region, moving=False) for region in staged["regions"]]}
    assert [r["cells"] for r in fine_regions.spec_order(regions, unmarked)] == [12507, 9100]   # spec order, as before
