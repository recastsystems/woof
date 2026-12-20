"""Static zones in a moving case (ask E4, experimental): drawn areas held in every member while the region follows.

THE BREAKAGE THESE PREVENT: a moving case carried caps only.  A drawn polygon stopped the frozen-far-field builder
("moving-zone spacing evaluates cap regions only"); a static 3 km cap was taken for the 3 km following core when the
move's rotation was found (the finest cap); a geometry 2 member (the moving case's default) was rebuilt against the
tanh blend of geometry 1, whose spacing is the background a few widths past the cap while the generator's ramp grows
for thousands of km; and a rotated member would have carried the static zones away with the region.
"""
import json
import math

import numpy as np
import pytest

from woof.hex import mesh_ask, moving_members as members
from woof.hex.moving_author import author_case, mesh_block
from woof.hex.moving_case import MovingCaseError, load_case, spec, static_regions
from woof.hex.moving_zone import spec_anchor, spec_density, spec_spacing_m, unit_from_deg

POLYGON = {"kind": "polygon", "vertices_deg": [[44.0, -100.0], [44.0, -94.0], [48.0, -94.0], [48.0, -100.0]]}
STATIC = [{"name": "drawn", "shape": POLYGON, "fine_dx_m": 3000.0}]


def _case(tmp_path, zones=STATIC, geometry=None, corridor=False, center=(35.0, -97.0)):
    mesh = mesh_block(3.0, 96.0, 150.0, geometry)
    if zones is not None:
        mesh["static_zones"] = zones
    if corridor:
        mesh["corridor"] = {"cross_track_km": 450.0}
    case = {"start_time": "2026-12-09_00:00:00", "dt_seconds": 18.75, "n_levels": 55,
            "vertical_spec": "tc55-v1.json", "storm": {"initial_center_deg": list(center)}, "mesh": mesh, "hours": 6}
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    return path, case


def test_without_static_zones_the_member_spec_is_unchanged(tmp_path):
    _, case = _case(tmp_path, zones=None)
    assert spec(case, "m", 35.0, -97.0) == {
        "name": "m", "background_km": 96.0,
        "regions": [{"shape": {"kind": "cap", "center_deg": [35.0, -97.0], "radius_km": 150.0},
                     "spacing_km": 3.0, "transition_km": 54.0}]}


def test_static_zones_are_the_same_regions_in_every_member_and_the_core_is_marked(tmp_path):
    _, case = _case(tmp_path)
    a, b = spec(case, "a", 35.0, -97.0), spec(case, "b", 36.0, -95.5)
    statics = static_regions(case)
    assert statics and a["regions"][-len(statics):] == b["regions"][-len(statics):] == statics
    assert not any(r.get("moving") for r in statics)
    # the moving core first: the products door's first view ("Moving core") is the spec's first fine region
    assert [r.get("moving") for r in a["regions"][:-len(statics)]] == [True]
    assert a["regions"][0]["shape"]["center_deg"] == [35.0, -97.0]
    # the static zone is the mesh-ask expansion of the row, under the case's own background and geometry 2, named
    row = {"kind": mesh_ask.ROW_KIND, "background_km": 96.0, "zones": STATIC, "generator": {"geometry": 2}}
    assert statics == [dict(r, name="drawn") for r in mesh_ask.expand(row)["spec"]["regions"]]


def test_the_anchor_is_the_moving_region_not_a_static_cap_as_fine():
    static_cap = {"shape": {"kind": "cap", "center_deg": [46.0, -90.0], "radius_km": 200.0}, "spacing_km": 3.0,
                  "transition_km": 54.0}
    body = {"background_km": 96.0, "regions": [
        static_cap, {"shape": {"kind": "cap", "center_deg": [35.0, -97.0], "radius_km": 150.0}, "spacing_km": 3.0,
                     "transition_km": 54.0, "moving": True}]}
    assert np.allclose(spec_anchor(body), unit_from_deg(35.0, -97.0))
    # without the mark (every spec without static zones) the finest cap, as before
    plain = {"background_km": 96.0, "regions": [body["regions"][1] | {"moving": False}]}
    assert np.allclose(spec_anchor(plain), unit_from_deg(35.0, -97.0))


def test_a_polygon_is_evaluated_through_the_census_field(tmp_path):
    _, case = _case(tmp_path)
    body = spec(case, "a", 35.0, -97.0)
    lat = np.array([46.0, 40.0, 35.0, 0.0])
    lon = np.array([-97.0, -97.0, -97.0, 60.0])
    points = np.stack([unit_from_deg(a, b) for a, b in zip(lat, lon)])
    got = spec_spacing_m(body, points, case["mesh"]["generator"])
    want = 1000.0 * mesh_ask.field_spacing_km({"spec": body, "generator": case["mesh"]["generator"]}, lat, lon)
    assert np.allclose(got, want, rtol=1e-9)
    assert got[0] == pytest.approx(3000.0)        # inside the drawn polygon
    assert got[2] == pytest.approx(3000.0)        # inside the moving core
    assert got[3] == pytest.approx(96000.0)       # the far background


def test_geometry_2_members_are_relaxed_against_the_ramp_not_the_tanh(tmp_path):
    _, case = _case(tmp_path, zones=None)
    body = spec(case, "a", 0.0, 0.0)
    # 1,000 km from the centre: 850 km past the 150 km cap's line, ramp width 54 km doubling in 81 km
    point = unit_from_deg(math.degrees(1000.0 / 6371.229), 0.0)[None, :]
    assert spec_spacing_m(body, point, {"geometry": 2})[0] == pytest.approx(3000.0 * (1.0 + 850.0 / 81.0), rel=1e-6)
    # geometry 1 (no generator): the tanh blend as it always was, at the background there
    assert spec_spacing_m(body, point)[0] == pytest.approx(96000.0, rel=1e-6)
    assert spec_density(body, point, {"geometry": 2})[0] == pytest.approx((3.0 / 34.48148148) ** 4, rel=1e-6)


def test_geometry_1_caps_keep_the_old_field_bytes():
    body = {"background_km": 48.0, "regions": [
        {"shape": {"kind": "cap", "center_deg": [20.0, -60.0], "radius_km": 300.0}, "spacing_km": 6.0,
         "transition_km": 108.0},
        {"shape": {"kind": "cap", "center_deg": [20.0, -60.0], "radius_km": 200.0}, "spacing_km": 3.0,
         "transition_cells": 18}]}
    rng = np.random.default_rng(3)
    points = rng.normal(size=(64, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    back = 1.0 / 48000.0
    inv = np.full(len(points), back)
    for region in body["regions"]:
        centre = unit_from_deg(*region["shape"]["center_deg"])
        s = np.arctan2(np.linalg.norm(np.cross(points, centre), axis=-1), points @ centre) - \
            region["shape"]["radius_km"] * 1000.0 / 6371229.0
        width = (region.get("transition_km") or region["transition_cells"] * region["spacing_km"]) * 1000.0 / 6371229.0
        inv = np.maximum(inv, back + (1.0 / (region["spacing_km"] * 1000.0) - back) * 0.5 * (1.0 - np.tanh(s / width)))
    assert np.array_equal(spec_spacing_m(body, points), 1.0 / inv)


def test_static_zones_are_refused_under_geometry_1_and_on_a_corridor(tmp_path):
    path, _ = _case(tmp_path, geometry=1)
    with pytest.raises(MovingCaseError, match="geometry 2"):
        load_case(path)
    path, _ = _case(tmp_path, corridor=True)
    with pytest.raises(MovingCaseError, match="whole-globe"):
        load_case(path)
    path, _ = _case(tmp_path, zones=[{"shape": POLYGON}])
    with pytest.raises(MovingCaseError, match="fine_dx_m"):
        load_case(path)


def test_the_case_door_writes_static_zones_and_refuses_another_background(tmp_path):
    zones = tmp_path / "zones.json"
    zones.write_text(json.dumps({"kind": mesh_ask.ROW_KIND, "zones": STATIC}))
    case = author_case(tmp_path / "c.json", point=(35.0, -97.0), target="low", cycle="2026-12-09T00", fine_km=3.0,
                       background_km=96.0, fine_radius_km=150.0, hours=6.0, static_zones=zones)
    assert case["mesh"]["static_zones"] == STATIC
    assert load_case(tmp_path / "c.json")["mesh"]["static_zones"] == STATIC
    zones.write_text(json.dumps({"background_km": 120.0, "zones": STATIC}))
    with pytest.raises(MovingCaseError, match="one background"):
        author_case(tmp_path / "d.json", point=(35.0, -97.0), target="low", cycle="2026-12-09T00", fine_km=3.0,
                    background_km=96.0, fine_radius_km=150.0, hours=6.0, static_zones=zones)
    assert not (tmp_path / "d.json").exists()


def test_a_case_with_static_zones_generates_its_start_and_is_never_rotated(tmp_path, monkeypatch):
    path, case = _case(tmp_path)
    monkeypatch.setattr(members, "load_case", lambda _: case)
    monkeypatch.setattr(members, "read_stage", lambda _: {})
    calls = {}
    monkeypatch.setattr(members, "rotation_template", lambda *a, **k: calls.setdefault("template", True))
    monkeypatch.setattr(members, "prepare_member",
                        lambda *a, **kw: calls.setdefault("rotate_from", kw.get("rotate_from")) or {})
    members.prepare_case(path, tmp_path, log=lambda _: None)
    assert "template" not in calls and calls["rotate_from"] is None
    monkeypatch.undo()
    with pytest.raises(MovingCaseError, match="not rotated"):
        members.prepare_member(path, tmp_path, "m", 36.0, -95.0, rotate_from="start")


def test_the_crossing_test_is_skipped_only_where_no_point_can_be_inside():
    lat = np.concatenate((np.linspace(40.0, 52.0, 97), np.full(5, 46.0), [-46.0, 0.0]))
    lon = np.concatenate((np.full(97, -97.0), [-103.0, -99.0, -97.0, -95.0, -91.0], [83.0, 10.0]))
    d = mesh_ask.signed_distance_km(POLYGON, lat, lon)
    inside = (lat > 44.0) & (lat < 48.0) & (lon > -100.0) & (lon < -94.0)
    near_edge = (np.abs(lat - 44.0) < 0.05) | (np.abs(lat - 48.0) < 0.05)
    assert np.array_equal((d < 0)[~near_edge], inside[~near_edge])
    assert (d[-2:] > 5000.0).all()


def _sphere(n=3000):
    from scipy.spatial import ConvexHull
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    t = k * np.pi * (3 - np.sqrt(5))
    points = np.stack([r * np.cos(t), r * np.sin(t), z], -1)
    neighbours = [set() for _ in range(n)]
    for a, b, c in ConvexHull(points).simplices:
        neighbours[a] |= {b, c}
        neighbours[b] |= {a, c}
        neighbours[c] |= {a, b}
    counts = np.array([len(s) for s in neighbours])
    cells_on_cell = np.zeros((n, counts.max()), dtype=np.int64)
    for i, s in enumerate(neighbours):
        cells_on_cell[i, :len(s)] = sorted(s)
    return points, cells_on_cell, counts


def test_a_frozen_far_field_member_with_a_polygon_carries_its_generators_word_for_word():
    from woof.hex.moving_zone import build_member_centres
    points, cells_on_cell, counts = _sphere()
    assert (np.linalg.norm(points, axis=1) != 1.0).any()     # generators a rounding off unit length

    def member(lat, lon):
        return {"background_km": 400.0, "regions": [
            {"shape": POLYGON | {"vertices_deg": [[-10, 100], [-10, 120], [10, 120], [10, 100]]},
             "spacing_km": 399.6, "transition_km": 600.0},
            {"shape": {"kind": "cap", "center_deg": [lat, lon], "radius_km": 1200.0}, "spacing_km": 320.0,
             "transition_km": 600.0, "moving": True}]}

    result = build_member_centres(points, np.ones(len(points)), cells_on_cell, counts, member(40, -30), member(41, -28),
                                  generator={"geometry": 2}, quality_floor=0.0)
    carried = result.carried_source
    assert 0 < len(carried) < len(points)
    assert result.centres[:len(carried)].tobytes() == points[carried].tobytes()
    assert result.receipt["spacing_field"]["generator"] == {"geometry": 2}


@pytest.mark.parametrize("static, carry", [(True, True), (False, False)])
def test_a_static_zone_move_asks_for_the_carry_operator(tmp_path, monkeypatch, static, carry):
    """The whole-domain overlap of two frozen-far-field members stopped a static-zone run at 2 h ("overlap area
    marginals failed to converge: 1.5e-09", queue box, 10 Dec 2026); the controller asks for the carry operator."""
    from types import SimpleNamespace
    from woof.hex import moving_run
    _, case = _case(tmp_path, zones=STATIC if static else None)
    started = []
    monkeypatch.setattr(moving_run, "start_child", lambda argv, **kw: started.append(argv) or object())
    controller = moving_run.Controller.__new__(moving_run.Controller)
    controller.case, controller.stitch, controller.zone_transfer = case, False, False
    controller.a = SimpleNamespace(zone_carry=True)
    controller.members_dir, controller.procs = tmp_path, {}
    controller.state = {"current": "a", "members": {"a": {"grid": "a.nc"}, "b": {"grid": "b.nc", "status": "ready"}}}
    controller.event = lambda *a, **k: None
    assert controller.ensure_operator("b") is False
    assert ("--carry" in [str(x) for x in started[0]]) is carry


def _voronoi_grid(path, points, areas=None):
    """The spherical Voronoi mesh of ``points`` written as an MPAS grid (unit sphere), as the zone map reads one. A
    vertex is the circumcentre of its Delaunay triangle taken in index order, so a polygon that keeps its generator and
    its neighbours keeps its vertices word for word. Returns each cell's spherical area and its neighbour set."""
    from netCDF4 import Dataset
    from scipy.spatial import ConvexHull
    from woof.hex.moving_remap import spherical_area
    triangles = np.sort(ConvexHull(points).simplices, axis=1)
    a, b, c = (points[triangles[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal *= np.sign(np.einsum("ij,ij->i", normal, a + b + c))[:, None]
    vertices = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    n = len(points)
    around = [[] for _ in range(n)]
    for t, row in enumerate(triangles):
        for p in row:
            around[p].append(t)
    regions = []
    for p in range(n):
        ts = np.array(around[p])
        e1 = np.cross([0.0, 0.0, 1.0] if abs(points[p, 2]) < 0.9 else [1.0, 0.0, 0.0], points[p])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(points[p], e1)
        regions.append([int(t) for t in ts[np.argsort(np.arctan2(vertices[ts] @ e2, vertices[ts] @ e1))]])
    counts = np.array([len(r) for r in regions])
    width, edges, pairs, cells_on_edge = int(counts.max()), {}, [], []
    cells_on_cell, edges_on_cell, vertices_on_cell = (np.zeros((n, width), dtype=np.int32) for _ in range(3))
    for p, region in enumerate(regions):
        for k, t in enumerate(region):
            u = region[(k + 1) % len(region)]
            q = (set(triangles[t].tolist()) & set(triangles[u].tolist()) - {p}).pop()
            key = (min(p, q), max(p, q))
            if key not in edges:
                edges[key] = len(edges)
                pairs.append((t, u))
                cells_on_edge.append(key)
            cells_on_cell[p, k], edges_on_cell[p, k], vertices_on_cell[p, k] = q + 1, edges[key] + 1, t + 1
    pairs, cells_on_edge = np.array(pairs), np.array(cells_on_edge)

    def arc(x, y):
        return np.arctan2(np.linalg.norm(np.cross(x, y), axis=-1), np.einsum("ij,ij->i", x, y))
    if areas is None:
        areas = np.array([spherical_area(vertices[r]) for r in regions])
    with Dataset(path, "w") as ds:
        ds.setncattr("sphere_radius", 1.0)
        for name, size in (("nCells", n), ("nEdges", len(edges)), ("nVertices", len(vertices)),
                           ("maxEdges", width), ("TWO", 2)):
            ds.createDimension(name, size)
        for name, dims, values in (
                ("xCell", ("nCells",), points[:, 0]), ("yCell", ("nCells",), points[:, 1]),
                ("zCell", ("nCells",), points[:, 2]), ("areaCell", ("nCells",), areas),
                ("xVertex", ("nVertices",), vertices[:, 0]), ("yVertex", ("nVertices",), vertices[:, 1]),
                ("zVertex", ("nVertices",), vertices[:, 2]),
                ("dvEdge", ("nEdges",), arc(vertices[pairs[:, 0]], vertices[pairs[:, 1]])),
                ("dcEdge", ("nEdges",), arc(points[cells_on_edge[:, 0]], points[cells_on_edge[:, 1]]))):
            ds.createVariable(name, "f8", dims)[:] = values
        for name, dims, values in (
                ("nEdgesOnCell", ("nCells",), counts), ("cellsOnCell", ("nCells", "maxEdges"), cells_on_cell),
                ("edgesOnCell", ("nCells", "maxEdges"), edges_on_cell),
                ("verticesOnCell", ("nCells", "maxEdges"), vertices_on_cell),
                ("cellsOnEdge", ("nEdges", "TWO"), cells_on_edge + 1)):
            ds.createVariable(name, "i4", dims)[:] = values
    return areas, [frozenset(int(v) - 1 for v in row[:k]) for row, k in zip(cells_on_cell, counts)]


def _generated_and_rebuilt(tmp_path):
    """A generated member and its frozen-far-field successor, as E4's first move had them: a 6 km static patch (the
    drawn zone) on a coarse globe; the successor moved the generators of one cap (the band) and declares every
    carried polygon's area one to three ulps of the unit sphere off the start's, as a --from-centres member does
    after the rebuild renormalised the start's centres (E4 on 0.7.10: 98,952 same polygons, up to 3.35 ulps apart)."""
    rng = np.random.default_rng(7)
    n = 1200
    k = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    coarse = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    coarse += rng.normal(0.0, 1e-3, coarse.shape)
    zone_centre = unit_from_deg(10.0, 40.0)
    coarse = coarse[coarse @ zone_centre < np.cos(0.05)]
    east = np.cross([0.0, 0.0, 1.0], zone_centre)
    east /= np.linalg.norm(east)
    north = np.cross(zone_centre, east)
    i, j = np.meshgrid(np.arange(-8, 9), np.arange(-8, 9))
    u, v = 1e-3 * (i + 0.5 * (j % 2)), 1e-3 * j * np.sqrt(3) / 2
    fine = zone_centre + u.reshape(-1, 1) * east + v.reshape(-1, 1) * north
    fine += rng.normal(0.0, 1e-5, fine.shape)
    points = np.concatenate((coarse, fine))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    source_area, source_nb = _voronoi_grid(tmp_path / "start.grid.nc", points)
    moved = points.copy()
    band = points @ unit_from_deg(-30.0, -100.0) > np.cos(0.35)
    moved[band] += rng.normal(0.0, 0.02, (int(band.sum()), 3))
    moved[band] /= np.linalg.norm(moved[band], axis=1, keepdims=True)
    target_area, target_nb = _voronoi_grid(tmp_path / "member.grid.nc", moved)
    # Carried: the same generator with the same, unmoved neighbours (moving_zone.ZoneMap's same polygon).
    carried = np.array([not band[c] and source_nb[c] == target_nb[c] and not band[list(source_nb[c])].any()
                        for c in range(len(points))])
    offsets = np.resize([1.0, -2.0, 3.0, -1.0, 2.0, -3.0], int(carried.sum())) * np.finfo(np.float64).eps
    target_area = target_area.copy()
    target_area[carried] = source_area[carried] + offsets
    _voronoi_grid(tmp_path / "member.grid.nc", moved, target_area)
    fine_ids = np.arange(len(coarse), len(points))
    return tmp_path / "start.grid.nc", tmp_path / "member.grid.nc", carried, fine_ids, source_area, target_area


def test_the_first_static_zone_move_carries_every_same_polygon_and_overlaps_the_band_only(tmp_path):
    """THE BREAKAGE THIS PREVENTS (E4 on the 0.7.10 wheel, 17 Dec 2026): the carry operator kept a cell only
    when its two declared areas agreed to 1e-14 of the cell. From the generated start to the first --from-centres
    member the same polygons are declared a few ulps apart (3.3e-9 of a 3 km cell), so 5,102 of 98,952 were carried,
    the "changed zone" was 118,625 of 123,727 cells and its overlap of near-identical polygons stopped at "overlap area
    marginals failed to converge: 3.29e-09"; the run stopped at its first move."""
    from woof.hex import moving_members
    from woof.hex.moving_remap import ConservativeMap, DONOR_AREA_RTOL, RECIPIENT_AREA_RTOL
    start, member, carried, fine, source_area, target_area = _generated_and_rebuilt(tmp_path)
    assert carried[fine].all() and 0 < (~carried).sum() < len(carried) // 4
    # The patch's rounding is above the recipient tolerance: a carried row cannot close both marginals by overlap.
    assert np.max(np.abs(target_area[fine] / source_area[fine] - 1)) > 5 * RECIPIENT_AREA_RTOL
    result = moving_members.build_carry_operator(start, member, tmp_path / "op.npz")
    receipt = result["operator_receipt"]
    assert receipt["carried_cells"] == int(carried.sum())
    assert receipt["zone_target_cells"] == int((~carried).sum())
    assert receipt["reconciled_relative_max"] <= RECIPIENT_AREA_RTOL
    assert receipt["donor_area_relative_max"] <= DONOR_AREA_RTOL
    assert receipt["carried_area_difference_ulps_max"] <= 3.0 + 1e-9 <= moving_members.CARRY_AREA_ULPS
    weights = ConservativeMap.load(tmp_path / "op.npz")
    field = np.random.default_rng(3).normal(280.0, 10.0, len(source_area))
    copied = weights.intensive(field)[carried]
    assert np.max(np.abs(copied / field[carried] - 1)) <= np.max(
        moving_members.CARRY_AREA_ULPS * np.finfo(float).eps / target_area)
    total = (weights.intensive(field) * weights.target_area).sum() / (field * weights.source_area).sum() - 1
    assert abs(total) < 1e-14


def test_a_polygon_declared_beyond_rounding_is_refused_and_the_zone_route_test_is_unchanged(tmp_path):
    from netCDF4 import Dataset
    from woof.hex.moving_zone import ZoneMap
    start, member, carried, fine, source_area, target_area = _generated_and_rebuilt(tmp_path)
    relative = ZoneMap.build(start, member)       # the ArWen zone route: the relative 1e-8 test, as before
    assert "carried_area_ulps" not in relative.receipt
    assert len(relative.carried_target) == int(carried.sum())
    ulps = ZoneMap.build(start, member, area_ulps=32.0)
    assert np.array_equal(ulps.carried_target, relative.carried_target)
    assert ulps.receipt["carried_area_difference_ulps_max"] <= 3.0 + 1e-9
    cell = int(fine[len(fine) // 2])               # 1000 ulps: 2.6e-7 of a 6 km cell, not rounding
    with Dataset(member, "a") as ds:
        ds.variables["areaCell"][cell] = source_area[cell] + 1000 * np.finfo(np.float64).eps
    with pytest.raises(ValueError, match="declared areas differ"):
        ZoneMap.build(start, member, area_ulps=32.0)
