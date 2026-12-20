"""A painted zone (``{"kind": "spacing_grid", ...}``): the row layer reads the grid the generator builds.

THE BREAKAGE THIS PREVENTS (engine ask E5, 10 Dec 2026): a painted field (3 km here, 6 km there, a hole
left coarse) could only reach the generator traced into outlines, one region per spacing, with its holes filled; a
``spacing_grid`` row was refused ("the shape is neither a Shape row ... nor GeoJSON").  The row now expands to the
generator's ``spacing_grid`` region, and the census evaluates the same growth limiter the generator runs
(``mesh_ask.SpacingGridField``, rw-mpas ``mesh::spacing_grid``), so a plan counts what is built.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from woof.hex import mesh_ask  # noqa: E402
from woof.hex.mesh_ask import MeshAskRefusal  # noqa: E402


def painted(fine: float = 3.0, growth: float | None = None) -> dict:
    """3 km in a 40 x 40 texel block with a 10 x 10 hole, 0.05 degree texels (rw-mpas spacing_grid's own test)."""
    nlat = nlon = 60
    values = []
    for i in range(nlat):
        for j in range(nlon):
            block = 10 <= i < 50 and 10 <= j < 50
            hole = 25 <= i < 35 and 25 <= j < 35
            values.append(fine if block and not hole else 0.0)
    return {"kind": "spacing_grid", "lat0": 35.0, "lon0": -100.0, "dlat": 0.05, "dlon": 0.05, "nlat": nlat,
            "nlon": nlon, "spacing_km": values}


def row(shape: dict | None = None, **zone_words) -> dict:
    zone = {"name": "paint", "shape": shape or painted()}
    zone.update(zone_words)
    return {"kind": mesh_ask.ROW_KIND, "background_km": 96.0, "zones": [zone],
            "grading": {"kind": "ramp", "growth_per_cell": 0.037}}


def test_a_painted_zone_expands_to_the_generators_spacing_grid_region() -> None:
    asked = mesh_ask.expand(row())
    (region,) = asked["spec"]["regions"]
    assert region["shape"]["kind"] == "spacing_grid"
    assert region["spacing_km"] == 3.0
    assert region["shape"]["growth_per_cell"] == pytest.approx(0.037)
    assert region["shape"]["spacing_km"][10 * 60 + 10] == 3.0
    assert asked["generator"]["geometry"] == 2
    assert asked["zones"][0]["fine_m"] == 3000.0
    # The texels travel at the generator's own precision.
    odd = painted(fine=3.1)
    region = mesh_ask.expand(row(odd))["spec"]["regions"][0]
    assert region["spacing_km"] == float(__import__("numpy").float32(3.1))


@pytest.mark.parametrize(("change", "words"), [
    ({"fine_dx_m": 2500.0}, "finest texel"),
    ({"inside": "other"}, "nests in no zone"),
])
def test_painted_zone_refusals(change, words) -> None:
    with pytest.raises(MeshAskRefusal, match=words):
        mesh_ask.expand(row(**change))


@pytest.mark.parametrize(("shape", "words"), [
    ({**painted(), "nlat": 1, "spacing_km": [3.0] * 60}, "two rows"),
    ({**painted(), "spacing_km": [3.0] * 10}, "row-major needs"),
    ({**painted(), "dlat": -0.05}, "positive"),
    ({**painted(), "lat0": 89.0}, "latitude"),
    ({**painted(), "spacing_km": [0.0] * 3600}, "nothing painted"),
    ({**painted(), "colour": "red"}, "does not know"),
])
def test_grid_shape_refusals(shape, words) -> None:
    with pytest.raises(MeshAskRefusal, match=words):
        mesh_ask.expand(row(shape))


def test_geometry_1_refuses_a_painted_zone() -> None:
    with pytest.raises(MeshAskRefusal, match="geometry 2"):
        mesh_ask.expand(row(), geometry=1)


def test_a_region_is_not_cut_around_a_painted_grid() -> None:
    document = row()
    document["domain"] = {"kind": "region", "rim_km": 300.0}
    with pytest.raises(MeshAskRefusal, match="no outline"):
        mesh_ask.expand(document)


def test_the_limiter_holds_the_growth_between_any_two_texels() -> None:
    import numpy as np

    field = mesh_ask.SpacingGridField(painted(), 96.0, 0.037)
    lat = field.lat0 + np.arange(field.rows) * field.dlat
    lon = field.lon0 + np.arange(field.cols) * field.dlon
    worst = 0.0
    for a, b in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 3), (5, 2)):
        v0 = field.values[: field.rows - a: 7, : field.cols - b: 11]
        v1 = field.values[a::7, b::11][: v0.shape[0], : v0.shape[1]]
        la0, la1 = lat[: field.rows - a: 7][:, None], lat[a::7][: v0.shape[0]][:, None]
        dl = (lon[b::11][: v0.shape[1]] - lon[: field.cols - b: 11])[None, :]
        cos = np.sin(la0) * np.sin(la1) + np.cos(la0) * np.cos(la1) * np.cos(dl)
        d = np.arccos(np.clip(cos, -1.0, 1.0)) * mesh_ask.EARTH_RADIUS_KM * 1000.0
        worst = max(worst, float((np.abs(v1 - v0) / d).max()))
    assert worst <= 0.037 * (1.0 + 1e-9)
    assert worst > 0.030
    # The sweep settles in a few rounds (it ran 70 to 84 on the P7 grid when it waited for no change at all).
    assert field.rounds <= 6


def test_the_paint_holds_the_hole_grades_and_far_away_is_the_background() -> None:
    field = mesh_ask.SpacingGridField(painted(), 96.0, 0.037)
    assert float(field.spacing_km(35.0 + 15 * 0.05, -100.0 + 15 * 0.05)) == 3.0
    centre = float(field.spacing_km(35.0 + 29.5 * 0.05, -100.0 + 29.5 * 0.05))
    assert 3.6 < centre < 4.2
    assert float(field.spacing_km(-20.0, 60.0)) == 96.0
    # The padding reaches the background, so the field is continuous where the grid ends.
    assert field._border_is_background()


def test_the_census_and_the_field_read_the_grid() -> None:
    asked = mesh_ask.expand(row())
    assert float(mesh_ask.field_spacing_km(asked, 35.0 + 15 * 0.05, -100.0 + 15 * 0.05)[0]) == 3.0
    counted = mesh_ask.census(asked, samples=400_000)
    (zone,) = counted["zones"]
    # 40 x 40 texels less the 10 x 10 hole, at 3 km: about 1,500 columns, by the lattice.
    area = mesh_ask.shape_area_km2(painted())
    assert zone["columns"] == pytest.approx(area / (math.sqrt(3.0) / 2.0 * 9.0), rel=0.35)
    assert counted["spacing_km_by_column"]["min"] == 3.0


def _engine():
    try:
        from woof.hex.engines import MESH, resolve

        exe = resolve(MESH)
    except Exception:  # noqa: BLE001 - no generator installed: the parity test has nothing to read
        return None
    help_text = subprocess.run([str(exe), "--help"], capture_output=True, text=True).stdout
    return exe if "spacing_grid" in help_text else None


def test_the_plan_counts_what_the_generator_sizes(tmp_path) -> None:
    """The census's whole-sphere count of the grid field is the generator's own dry-run count, within 1 %."""
    exe = _engine()
    if exe is None:
        pytest.skip("no rw_mpas_mesh that reads spacing_grid is installed")
    asked = mesh_ask.expand(row())
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(asked["spec"]))
    done = subprocess.run([str(exe), "--spec", str(spec_path), "--dry-run", *asked["generator"]["words"]],
                          capture_output=True, text=True, check=True)
    sized = json.loads(done.stdout)
    counted = mesh_ask.census(asked, samples=1_000_000)
    assert counted["columns"] == pytest.approx(float(sized["predicted_cells"]), rel=0.01)
    assert float(sized["steepest_requested_gradient_percent_per_cell"]) <= 3.7 + 1e-9
