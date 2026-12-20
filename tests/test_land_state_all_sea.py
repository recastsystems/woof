"""An all-sea regional domain on the RUC land model prepares: the soil-moisture remap copies over water.

The breakage this holds shut (10 Dec 2026, gpuwm 3.0.14): a 600 km box following a Southern Ocean low, GFS soil
into RUC (the HRRR suite), every d01 cell water, failed its preparation with exit 2: the air-dry/saturation check
read the whole grid before the land mask, and on a grid with no land every value is NaN.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.ingest import land_state


def _gfs(value, shape=(2, 3)):
    return {f"GFS_SM{a}": np.full(shape, value) for a in ("000010", "010040", "040100", "100200")}


def test_an_all_sea_domain_on_ruc_copies_the_moisture():
    soil_type = np.full((2, 3), 14)                      # STAS water everywhere
    fields = _gfs(1.0)
    out, receipt = land_state.convert_source_soil_moisture(
        fields, sf_surface_physics=3, soil_type=soil_type, landmask=np.zeros((2, 3)))
    assert out is fields
    assert receipt["moisture"] == "copied: no land cell in the domain"
    assert receipt["land_cells_converted"] == 0


def test_a_coast_domain_still_remaps_its_land_cells():
    soil_type = np.array([[14, 14, 14], [4, 6, 8]])
    landmask = np.array([[0, 0, 0], [1, 1, 1]])
    out, receipt = land_state.convert_source_soil_moisture(
        _gfs(0.3), sf_surface_physics=3, soil_type=soil_type, landmask=landmask)
    assert receipt["land_cells_converted"] == 3
