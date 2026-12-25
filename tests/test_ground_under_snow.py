"""Under snow the ground starts at the source's soil, not at the snow's surface.

A 3 km ECMWF start over Hokkaido (20 Dec 2026) began its ground about 18 C
under ECMWF's own top soil layer and warmed it 11 C in the first hour:
real.exe puts the skin temperature at 0 m of RUC's soil, and under snow the
skin is the top of the snow.
"""

import numpy as np
import pytest

from woof.ingest import ruc_soil
from woof.ingest.ruc_soil import (ground_surface_temperature,
                                   preprocess_land_surface_soil)

SHAPE = (2, 3)
#: columns: deep snow, 5 cm of snow, bare ground; the second row the same.
DEPTH = np.array([[0.6, 0.05, 0.0]] * 2)


def _fields(source):
    layers = {"ecmwf": (("ST000007", 271.0), ("ST007028", 273.0), ("ST028100", 276.0), ("ST100289", 280.0)),
              "gfs": (("GFS_ST000010", 271.0), ("GFS_ST010040", 273.0), ("GFS_ST040100", 276.0),
                      ("GFS_ST100200", 280.0))}[source]
    fields = {"LANDSEA": np.ones(SHAPE), "SKINTEMP": np.full(SHAPE, 253.0), "TMN": np.full(SHAPE, 281.0),
              "SNOW": DEPTH * 200.0, "SNOWH": DEPTH.copy()}
    for name, value in layers:
        fields[name] = np.full(SHAPE, value)
        fields[name.replace("ST", "SM", 1)] = np.full(SHAPE, 0.25)
    return fields


def _start(source, **options):
    return preprocess_land_surface_soil(_fields(source), sf_surface_physics=3, soil_type=np.full(SHAPE, 6), **options)


@pytest.mark.parametrize("source", ("ecmwf", "gfs"))
def test_the_ground_under_snow_starts_at_the_source_soil(source):
    state = _start(source)
    top = np.asarray(state.soil_temperature)[0]
    assert np.allclose(top[:, 0], 271.0)          # was 253: the snow's own surface
    assert np.allclose(top[:, 1], 262.0)          # half covered, half of the way
    assert np.allclose(top[:, 2], 253.0, atol=3e-5)       # bare ground keeps the skin
    # The second level (1 cm) lies between that surface and the first layer.
    assert np.allclose(np.asarray(state.soil_temperature)[1, :, 0], 271.0)
    # The snow's surface itself is untouched.
    assert np.array_equal(np.asarray(state.tsk), np.full(SHAPE, 253.0))
    receipt = state.land_state["ground_under_snow"]
    assert receipt["land_cells_under_snow"] == 4 and receipt["largest_change_k"] == 18.0


def test_a_start_without_snow_is_unchanged(monkeypatch):
    fields = _fields("ecmwf")
    fields["SNOW"][:] = fields["SNOWH"][:] = 0.0
    run = lambda: preprocess_land_surface_soil(fields, sf_surface_physics=3, soil_type=np.full(SHAPE, 6))
    new = run()
    monkeypatch.setattr("woof.wrf_exact.ENABLED", True)
    old = run()
    assert np.array_equal(new.soil_temperature, old.soil_temperature)
    assert "ground_under_snow" not in new.land_state


def test_exact_mode_keeps_real_exe(monkeypatch):
    monkeypatch.setattr("woof.wrf_exact.ENABLED", True)
    state = _start("ecmwf")
    assert np.array_equal(np.asarray(state.soil_temperature)[0], np.full(SHAPE, 253.0))


def test_water_and_missing_values_keep_the_skin():
    skin = np.array([[250.0, 250.0, 250.0]])
    ground, receipt = ground_surface_temperature(
        skin=skin, top_soil=np.array([[270.0, np.nan, 270.0]]), snow_water=np.full((1, 3), 50.0),
        snow_depth=np.full((1, 3), 0.3), land=np.array([[False, True, True]]))
    assert ground.tolist() == [[250.0, 250.0, 270.0]] and receipt["land_cells_under_snow"] == 1
    assert ruc_soil.FULL_SNOW_COVER_DEPTH_M == 0.1
