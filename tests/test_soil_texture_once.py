"""A GFS start on RUC places its soil water on each cell's texture once.

The conversion from GFS's soil model to RUC's read each 3 km cell's own
class, which already moves a 0.25 degree value onto that cell's texture; the
texture step after it (woof/ingest/soil_downscale.py) did it a second time,
so sand and clay under one GFS value started too far apart in wetness.  Only
ECMWF and ICON starts, whose own class map is read, skipped the second step.
The conversion is now made on the source cell's mean texture, and the
texture step places the water once: sand and clay inside one source cell
stand at the same place between air-dry and saturation.
"""

import numpy as np
import pytest

from woof.core.noah import load_tables
from woof.ingest import land_state
from woof.ingest.ruc_soil import preprocess_land_surface_soil
from woof.ingest.soil_downscale import SoilMeshPlan

SAND, CLAY = 1, 12
SHAPE = (27, 27)
#: one source cell is nine target cells across: 0.27 degree over 0.03.
PLAN = SoilMeshPlan(0.27, 0.27, 0.03, 0.03)
INNER = (slice(9, 18), slice(9, 18))
GFS = (("000010", 0.30), ("010040", 0.28), ("040100", 0.26), ("100200", 0.24))


def _soil():
    # Two sand columns and one clay column, repeated: every source cell holds
    # the same mix, so its mean texture is the same everywhere inside.
    columns = np.array([SAND, SAND, CLAY] * 9)
    return np.broadcast_to(columns, SHAPE).astype(np.float64)


def _fields():
    fields = {"LANDSEA": np.ones(SHAPE), "SKINTEMP": np.full(SHAPE, 285.0), "TMN": np.full(SHAPE, 284.0),
              "SNOW": np.zeros(SHAPE)}
    for depth, water in GFS:
        fields[f"GFS_SM{depth}"] = np.full(SHAPE, water)
        fields[f"GFS_ST{depth}"] = np.full(SHAPE, 285.0)
    return fields


def _wetness(theta, soil):
    """Where the water stands between RUC's air-dry and saturation, per class."""
    table = load_tables(mminsl="STAS-RUC")
    index = soil.astype(int) - 1
    dry = np.asarray(table.drysmc)[index]
    wet = np.asarray(table.maxsmc)[index]
    return (theta - dry) / (wet - dry)


def test_one_gfs_value_converts_to_one_value_over_mixed_soil():
    soil = _soil()
    out, receipt = land_state.convert_source_soil_moisture(
        _fields(), sf_surface_physics=3, soil_type=soil, landmask=np.ones(SHAPE),
        source_footprint_cells=PLAN.footprint_cells)
    top = np.asarray(out["GFS_SM000010"])[INNER]
    assert np.ptp(top) < 1e-9                    # sand and clay took different values
    assert "texture step places it" in receipt["texture"]
    assert "target_texture" not in receipt       # the texture step still runs


def test_sand_and_clay_under_one_gfs_value_start_equally_wet():
    soil = _soil()
    state = preprocess_land_surface_soil(_fields(), sf_surface_physics=3, soil_type=soil,
                                         landmask=np.ones(SHAPE), soil_mesh=PLAN)
    assert state.soil_texture_downscale["applied"] is True
    moisture = np.asarray(state.soil_moisture, dtype=np.float64)
    # The surface level takes HRRR's share of the water below it, which goes by
    # field capacity (tests/test_ruc_surface_moisture.py).
    for level in range(1, moisture.shape[0]):
        wetness = _wetness(moisture[level], soil)[INNER]
        sand = wetness[soil[INNER] == SAND]
        clay = wetness[soil[INNER] == CLAY]
        # One application of the texture: equal wetness.  Two left the top
        # level at 0.59 on sand and 0.74 on clay.
        assert abs(sand.mean() - clay.mean()) < 1e-4, (level, sand.mean(), clay.mean())


def test_without_a_texture_step_the_conversion_keeps_each_cells_class():
    soil = _soil()
    out, receipt = land_state.convert_source_soil_moisture(
        _fields(), sf_surface_physics=3, soil_type=soil, landmask=np.ones(SHAPE))
    top = np.asarray(out["GFS_SM000010"])[INNER]
    assert np.ptp(top) > 0.01 and "texture" not in receipt
