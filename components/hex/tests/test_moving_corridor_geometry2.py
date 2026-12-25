"""A corridor case's members under the geometry 2 generator (the ramp): the seam is laid where the ramp from the
moving region has reached the fixed ring's spacing, and the stitch relaxes against that field."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from woof.hex import moving_case, moving_members, moving_zone

CASE = Path(__file__).resolve().parents[1] / "verification" / "moving48" / "cases" / "tc-wp-2025110300.json"


def _case(geometry):
    case = json.loads(CASE.read_text())
    if geometry == 2:
        case["mesh"]["generator"] = {"geometry": 2}
    return case


def test_geometry_1_keeps_its_seam_radii():
    radii = moving_case.stitch(_case(1))
    # fine 450 km + the 6 km ring's 162 + 108 km; six rows of the 12 km fixed ring past it.
    assert radii == {"inner_radius_km": 720.0, "outer_radius_km": 792.0, "fixed_spacing_km": 12.0}


def test_geometry_2_lays_the_seam_past_the_ramp():
    case = _case(2)
    radii = moving_case.stitch(case)
    assert radii["fixed_spacing_km"] == 12.0
    # The 6 km ring's line is at 612 km and geometry 2 doubles a spacing over 1.5 widths (108 km): 12 km at 774 km.
    assert 774.0 <= radii["inner_radius_km"] <= 774.0 + 2 * 12.0
    assert radii["outer_radius_km"] == radii["inner_radius_km"] + 6 * 12.0
    body = moving_case.spec(case, "start", *case["storm"]["initial_center_deg"])
    centre = moving_zone.spec_anchor(body)
    helper = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(helper, centre); e1 /= np.linalg.norm(e1); e2 = np.cross(centre, e1)
    for radius in (radii["inner_radius_km"], radii["outer_radius_km"]):
        angle = radius * 1000.0 / moving_zone.EARTH_RADIUS_M
        theta = np.linspace(0, 2 * math.pi, 36, endpoint=False)
        ring = np.cos(angle) * centre + np.sin(angle) * (np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2)
        spacing = moving_zone.spec_spacing_m(body, ring, case["mesh"]["generator"]) / 1000.0
        # The whole seam lies in the fixed ring's uniform spacing (the corridor reaches past it here).
        assert np.allclose(spacing, 12.0, rtol=0.01)
    # Under geometry 1's tanh blend the same radius was not yet at the fixed spacing all round: the seam would sit on
    # the ramp, which is the defect the geometry-2 radius prevents.
    assert moving_case.stitch(_case(1))["inner_radius_km"] < radii["inner_radius_km"]


def test_the_corridor_is_built_with_the_generator_words_and_the_stitch_reads_its_field(monkeypatch, tmp_path):
    case = _case(2)
    assert moving_members.mesh_words(case) == ["--geometry", "2", "--rings", "keep"]
    seen = {}

    def insert(*args, **words):
        seen.update(words)
        raise ValueError("outside the fixed corridor (stand-in)")

    monkeypatch.setattr(moving_zone, "build_insert_member", insert)
    monkeypatch.setattr(moving_members, "_grid_centres", lambda path: np.zeros((3, 3)))
    (tmp_path / "template.spec.json").write_text(json.dumps(moving_case.spec(case, "template", *case["storm"]["initial_center_deg"])))
    with pytest.raises(ValueError, match="stand-in"):
        moving_members.build_stitched_mesh(case, "m1", *case["storm"]["initial_center_deg"], tmp_path)
    assert seen["generator"] == {"geometry": 2}
    assert seen["inner_radius_km"] == moving_case.stitch(case)["inner_radius_km"]
