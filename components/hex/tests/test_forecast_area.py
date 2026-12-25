"""Where a limited-area forecast ends is drawn on its maps (woof.hex.forecast_area)."""

from __future__ import annotations

import json

import netCDF4
import numpy as np
import pytest

from woof.hex import forecast_area, render_door


def _mesh(path, cells=((0, 0), (0, 1), (1, 0)), hole=False):
    """Square cells a degree across at (row, column): a limited-area mesh's edges, vertices and their coordinates."""
    if hole:
        cells = [(r, c) for r in range(3) for c in range(3) if (r, c) != (1, 1)]
    index = {cell: k + 1 for k, cell in enumerate(cells)}
    corners, edges = {}, {}
    for r, c in cells:
        ring = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            for v in (a, b):
                corners.setdefault(v, len(corners) + 1)
            edges.setdefault(frozenset((a, b)), []).append(index[(r, c)])
    with netCDF4.Dataset(path, "w") as grid:
        for name, size in (("nCells", len(cells)), ("nEdges", len(edges)), ("nVertices", len(corners)), ("TWO", 2)):
            grid.createDimension(name, size)
        sides = grid.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))
        ends = grid.createVariable("verticesOnEdge", "i4", ("nEdges", "TWO"))
        for k, (edge, owners) in enumerate(edges.items()):
            sides[k] = (owners + [0])[:2]
            ends[k] = [corners[v] for v in edge]
        lat = {k: 35.0 + r for (r, c), k in corners.items()}
        lon = {k: 239.0 + c for (r, c), k in corners.items()}  # 121 W: written 0 to 360, as some meshes are
        for name, table in (("latVertex", lat), ("lonVertex", lon)):
            grid.createVariable(name, "f8", ("nVertices",))[:] = np.radians([table[k] for k in sorted(table)])
        for name, at in (("latCell", 0), ("lonCell", 1)):
            centre = [(35.5 + cell[0], 239.5 + cell[1])[at] for cell in cells]
            grid.createVariable(name, "f8", ("nCells",))[:] = np.radians(centre)
    return path


def _frame(path, mesh, shift=0.0):
    with netCDF4.Dataset(mesh) as grid, netCDF4.Dataset(path, "w") as out:
        out.createDimension("nCells", len(grid.dimensions["nCells"]))
        for name in ("latCell", "lonCell"):
            out.createVariable(name, "f8", ("nCells",))[:] = grid[name][:] + shift
    return path


def test_the_outline_is_the_closed_edge_of_the_cells(tmp_path):
    rings = forecast_area.outline(_mesh(tmp_path / "region.grid.nc"))
    assert len(rings) == 1 and len(rings[0]) == 8
    assert set(rings[0]) == {(35.0, -121.0), (35.0, -120.0), (35.0, -119.0), (36.0, -119.0), (36.0, -120.0),
                             (37.0, -120.0), (37.0, -121.0), (36.0, -121.0)}
    for (a, b), (c, d) in zip(rings[0], rings[0][1:] + rings[0][:1]):
        assert abs(a - c) + abs(b - d) == pytest.approx(1.0), "neighbours on the ring share an edge"


def test_a_hole_is_a_ring_of_its_own(tmp_path):
    rings = forecast_area.outline(_mesh(tmp_path / "ring.grid.nc", hole=True))
    assert [len(ring) for ring in rings] == [12, 4]


def test_the_outline_leaves_out_the_boundary_zone_the_maps_do_not_draw(tmp_path):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026 13Z, Tennessee, 3 km): the maps leave out the seven rows that follow the
    driving model, the outline went round them, and Birmingham and Chattanooga lay in a white ring that read as dry."""
    cells = [(r, c) for r in range(5) for c in range(5)]
    mesh = _mesh(tmp_path / "region.grid.nc", cells=cells)
    with netCDF4.Dataset(mesh, "a") as grid:
        zone = grid.createVariable("bdyMaskCell", "i4", ("nCells",))
        zone[:] = [0 if 1 <= r <= 3 and 1 <= c <= 3 else 7 for r, c in cells]
    rings = forecast_area.outline(mesh)
    assert [len(ring) for ring in rings] == [12]
    assert {lat for lat, _ in rings[0]} == {36.0, 37.0, 38.0, 39.0}
    assert {lon for _, lon in rings[0]} == {-120.0, -119.0, -118.0, -117.0}
    with netCDF4.Dataset(mesh, "a") as grid:
        grid["bdyMaskCell"][:] = 0
    assert [len(ring) for ring in forecast_area.outline(mesh)] == [20]


def test_a_globe_and_a_moved_region_have_none(tmp_path):
    mesh = _mesh(tmp_path / "region.grid.nc")
    still, moved = _frame(tmp_path / "a.nc", mesh), _frame(tmp_path / "b.nc", mesh, shift=0.01)
    assert forecast_area.overlay(mesh, [still])["note"] == "outside the line: no forecast"
    assert forecast_area.overlay(mesh, [still, moved]) is None
    assert forecast_area.overlay(None) is None
    with netCDF4.Dataset(mesh, "a") as grid:
        grid["cellsOnEdge"][:] = 1
    assert forecast_area.overlay(mesh, [still]) is None


def test_the_shading_joins_the_graticule_and_a_storm_s_track(tmp_path):
    area = forecast_area.overlay(_mesh(tmp_path / "region.grid.nc"))
    lines, areas = tmp_path / "lines.json", tmp_path / "areas.json"
    lines.write_text(json.dumps({"lines": [{"points": [[35, -121], [36, -121]]}]}))
    areas.write_text(json.dumps({"areas": [area]}))
    merged = json.loads(render_door.merge_overlays(lines, areas, tmp_path).read_text())
    assert set(merged) == {"lines", "areas"} and merged["areas"][0]["rings"] == [[list(p) for p in ring] for ring in area["rings"]]
