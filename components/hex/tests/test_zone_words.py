"""A zone of a global mesh is read as one: no limited-area words, and a zone past a quarter turn of its centre is
either built (a lat_lon_box, as boxes side by side) or refused with what is wrong and what works (woof hex 0.7.12).

THE BREAKAGES THESE PREVENT (price-cliff leg B and the wide-region fold, 18 Dec 2026): `mesh-plan --global-mesh` of
a 120 km globe with a 60 km box 82.3 degrees across from its centre printed "building it as a limited area (a global
variable-resolution mesh is the other choice)" three times, though it built a global mesh; a zone reaching 90
degrees or more was refused with "use woof hex mesh-plan --global-mesh", which the run already was. With that check
lifted, the generator built a 150 x 240 degree box as its complement (60 km over 95 % of the cells outside it):
it takes the side of an outline holding its corners' centre, and that centre fell outside the grown outline.
"""
import math

import numpy as np
import pytest

from woof.hex import mesh_ask, mesh_shape
from woof.hex.mesh_ask import MeshAskRefusal


def _row(lat_deg, lon_deg, domain=None):
    row = {"kind": "gpuwm-hex.mesh-ask/v1", "background_km": 120,
           "zones": [{"name": "box", "shape": {"kind": "lat_lon_box", "lat_deg": lat_deg, "lon_deg": lon_deg},
                      "fine_dx_m": 60000}]}
    if domain is not None:
        row["domain"] = domain
    return row


def test_a_zone_of_a_globe_says_nothing_about_a_limited_area(capsys):
    # leg B's box: 82.3 degrees from its centre
    zones = mesh_ask._zones(_row([-50.0, 50.0], [-160.0, -4.0], {"kind": "globe"}))
    assert zones[0]["asked_shape"]["kind"] == "polygon" and not zones[0]["asked_shape"].get("pieces")
    assert "limited area" not in capsys.readouterr().out
    # nor does any later step that projects the outline (the growth's own size check is quiet)
    mesh_shape._check_size(zones[0]["asked_shape"], quiet=True)
    assert capsys.readouterr().out == ""


def test_a_limited_area_still_hears_its_line(capsys):
    mesh_ask._zones(_row([-50.0, 50.0], [-160.0, -4.0], {"kind": "region", "rim_km": 500, "around": "box"}))
    assert "building it as a limited area" in capsys.readouterr().out
    with pytest.raises(mesh_shape.ShapeRefusal, match="mesh-plan --global-mesh"):
        mesh_shape._check_size(mesh_shape._box_polygon([-75.0, 75.0], [-180.0, 60.0]))


def test_a_globe_zone_past_a_quarter_turn_is_refused_with_what_works_not_with_global_mesh():
    # an ellipse 11,000 x 6,000 km: about 99 degrees from its centre at the ends of its long axis
    row = {"kind": "gpuwm-hex.mesh-ask/v1", "background_km": 120, "domain": {"kind": "globe"},
           "zones": [{"name": "oval", "fine_dx_m": 60000,
                      "shape": {"kind": "ellipse", "center_deg": [0.0, -60.0], "semi_major_km": 11000.0,
                                "semi_minor_km": 6000.0, "azimuth_deg": 90.0}}]}
    with pytest.raises(MeshAskRefusal) as refused:
        mesh_ask._zones(row)
    words = str(refused.value)
    assert "--global-mesh" not in words and "regional door" not in words
    assert "past the 90 deg a zone of a global mesh is built within" in words
    assert "Split it into zones that each reach less than 90 deg" in words and "lat_lon_box" in words


@pytest.mark.parametrize("lat_deg, lon_deg", [([-75.0, 75.0], [-180.0, 60.0]),     # 150 x 240 degrees
                                              ([-80.0, 80.0], [-180.0, 150.0]),    # 160 x 330 degrees
                                              ([-20.0, 20.0], [-180.0, 150.0])])   # a band 330 degrees long
def test_a_wide_box_zone_of_a_globe_is_laid_down_as_boxes_each_within_reach(lat_deg, lon_deg):
    row = mesh_shape.shape_from_document({"kind": "lat_lon_box", "lat_deg": lat_deg, "lon_deg": lon_deg}, globe=True)
    pieces = row["pieces"]
    assert len(pieces) > 1
    assert all(mesh_shape.reach_deg(piece)[2] < mesh_shape.GLOBE_BOX_PIECE_REACH_DEG for piece in pieces)
    # each piece's inside, for the generator, is the side holding its corners' centre: inside the asked box
    south, north, west, east = row["box_deg"]
    for piece in pieces:
        lat, lon = mesh_shape.centroid(piece)
        assert south <= lat <= north and (lon - west) % 360.0 <= east - west
    # together they are the box: points inside it are inside a piece, points outside it are in none
    rng = np.random.default_rng(7)
    lat_in = rng.uniform(south + 1.0, north - 1.0, 400)
    lon_in = west + 1.0 + rng.uniform(0.0, east - west - 2.0, 400)
    assert np.all(np.asarray(mesh_ask.signed_distance_km(row, lat_in, lon_in)) < 0.0)
    lat_out = np.full(50, min(89.0, north + 5.0))
    lon_out = np.linspace(-179.0, 179.0, 50)
    assert np.all(np.asarray(mesh_ask.signed_distance_km(row, lat_out, lon_out)) > 0.0)
    # its area is the box's, its centre the box's centre
    area = 6371.229 ** 2 * math.radians(east - west) * (math.sin(math.radians(north)) - math.sin(math.radians(south)))
    assert mesh_ask.shape_area_km2(row) == pytest.approx(area, rel=0.02)
    assert mesh_ask.shape_centre(row) == pytest.approx((0.5 * (south + north),
                                                        (0.5 * (west + east) + 180.0) % 360.0 - 180.0))


@pytest.mark.parametrize("geometry", [1, 2])
def test_the_generator_is_handed_the_pieces_one_region_each(monkeypatch, geometry):
    monkeypatch.setattr(mesh_ask, "grown", lambda shape, distance, tolerance: dict(shape))  # the growth is not tested
    row = _row([-75.0, 75.0], [-180.0, 60.0], {"kind": "globe"})
    asked = mesh_ask.expand(row, geometry=geometry)
    pieces = asked["zones"][0]["shape"]["pieces"]
    fine = [r for r in asked["spec"]["regions"] if r["spacing_km"] == pytest.approx(60.0)]
    assert len(fine) == len(pieces)
    assert all(set(r["shape"]) == {"kind", "vertices_deg"} for r in asked["spec"]["regions"])


def test_a_box_a_globe_zone_can_hold_whole_stays_one_outline():
    row = mesh_shape.shape_from_document({"kind": "lat_lon_box", "lat_deg": [-50.0, 50.0],
                                          "lon_deg": [-160.0, -4.0]}, globe=True)
    assert "pieces" not in row and mesh_ask.zone_shapes(row) == [row]


def test_a_fine_region_that_is_most_of_the_globe_is_drawn_as_the_globe():
    """The 150 x 240 degree box's frame ran pole to pole over 289 degrees: drawn as one picture it was a whole-globe map
    with a blank lens where its gap fell. Such a region is the globe's: 'global-mesh', the whole sphere at its spacing."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from woof.hex import fine_regions
    from test_wide_region_views import _box_mesh

    window, why = fine_regions.wide_window_from_arrays(*_box_mesh(-75.0, 75.0, -180.0, 60.0))
    assert window == "global-mesh" and "the fine region is the globe's" in why
    # price-cliff leg B's box keeps its lat-lon frame, and no frame reaches past 75 degrees of latitude
    window, _ = fine_regions.wide_window_from_arrays(*_box_mesh(-50.0, 50.0, -160.0, -4.0))
    south, north = (float(v) for v in window.split(":", 1)[1].split(",")[:2])
    assert window.startswith("latlon:") and -75.0 <= south < -50.0 and 50.0 < north <= 75.0


def test_the_products_draw_a_globe_wide_fine_region_as_a_uniform_globe(monkeypatch, tmp_path, capsys):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from woof.hex import products_door
    from test_products_door import _arguments, _histories, _points_stand_in, _stand_in_engines

    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "wide_window", lambda mesh: ("global-mesh", "most of the globe"))
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    args = _arguments(tmp_path, _histories(tmp_path), case="globe-wide")
    args.no_points = True
    assert products_door.run_products(args) == 0
    manifest = json.loads((tmp_path / "out" / "globe-wide" / "products-manifest.json").read_text(encoding="utf-8"))
    views = {v["view"]: v for v in manifest["views"]}
    assert {"global", "north-america", "europe"} <= set(views) and "refined-context" not in views
    assert views["refined-core"]["rc"] == 0 and views["refined-core"]["note"].startswith("the fine region is the globe's")
    assert [v["view"] for v in manifest["views_not_drawn"]] == ["refined-core"]
    windows = [c[c.index("--window") + 1] for stage, c in seen if stage == "CONVERT" and "--window" in c]
    assert "mesh" not in windows
    assert "PRODUCTS refined-core not drawn: most of the globe" in capsys.readouterr().out
