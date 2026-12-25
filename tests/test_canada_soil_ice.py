"""Canada's soil water is the liquid part alone: a start takes the ice, a record of its own, with it.

THE BREAKAGE THIS PREVENTS: on 20 Dec 2026 12Z the frozen ground of HRDPS began at 0.077 m3/m3 where HRRR has 0.191, over
GFS layers that held all of theirs; with the ice it is 0.164.
"""
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import pytest

from woof.fetch_routes import resolve_request
from woof.mapped_source import MAPPED_SOIL_MOISTURE, mapped_frames_to_regular_snapshots
import test_mapped_frameset_streaming as fixture

AUTHORITIES = Path(__file__).resolve().parents[1] / "woof/authorities"


@pytest.fixture
def frames():
    dry = fixture._one_frame()
    like = dry.fields["skin_temperature"]
    ice = np.zeros(like.values.shape)
    ice[0, 0] = 0.087
    fields = {**dry.fields, "volumetric_soil_ice": replace(like, units="m3 m-3", values=ice)}
    return dry, replace(dry, fields=fields)


def _soil(frame, **choices):
    return mapped_frames_to_regular_snapshots((frame,), **choices)[0].fields[MAPPED_SOIL_MOISTURE]


def test_the_top_layer_starts_with_its_ice(frames):
    dry, icy = frames
    before, after = _soil(dry), _soil(icy)
    assert after[0, 0, 0] == pytest.approx(before[0, 0, 0] + 0.087)
    np.testing.assert_array_equal(after[0, 0, 1:], before[0, 0, 1:])
    np.testing.assert_array_equal(after[1:], before[1:])
    np.testing.assert_array_equal(_soil(icy, cloud="wrf"), before)


@pytest.mark.parametrize("source, name", (("gem-hrdps", "SOILVIC"), ("gem-rdps", "SoilVolumetricIceContent"),
                                          ("gem-gdps", "SoilVolumetricIceContent")))
def test_every_canadian_model_fetches_and_reads_its_soil_ice(source, name):
    plan = resolve_request(source, cycle=datetime(2026, 12, 20, 12), hours=3)
    assert any(re.search(rf"_{name}_Sfc_", obj.key) for obj in plan.objects)
    row = json.loads((AUTHORITIES / f"rw-wps-{source}-grib2.mapping.json").read_text("utf-8"))["fields"]["volumetric_soil_ice"]
    assert row["optional"] and row["units"]["target"] == "m3 m-3"
    # A file set fetched before this row has no ice and still prepares; hex's writer adds it by the same name.
    contract = json.loads((AUTHORITIES / "wps-intermediate-fields.v1.json").read_text("utf-8"))
    assert [b.get("first_level_plus") for b in contract["bindings"] if b["wps"] == "SM"] == ["volumetric_soil_ice"]
