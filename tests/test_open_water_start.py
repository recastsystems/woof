"""Open water at the start: the source's own water, never below freezing, and never another basin's."""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ingest import open_water
from woof.ingest.cpu_backend import masked_fields_cpu_backend
from woof.ingest.water_temperature import assemble_water_temperature

numerics_fast = pytest.fixture(lambda monkeypatch: monkeypatch.setattr("woof.numerics.mode", lambda: "fast") or
                               monkeypatch.setattr("woof.numerics.peek", lambda: "fast"))


def _coast():
    """10 x 12 source cells: land at -18 C west, sea at +5 C east, and one shared column between them."""

    landsea = np.zeros((10, 12))
    landsea[:, :5], landsea[:, 5] = 1.0, 0.4
    skin = np.where(landsea >= 0.9, 255.0, 278.0)
    skin[:, 5] = 0.4 * 255.0 + 0.6 * 278.0
    return skin, landsea


def test_a_cell_part_land_gives_water_the_water_beside_it():
    native = masked_fields_cpu_backend()
    skin, landsea = _coast()
    out = open_water.water_skin(skin, landsea, np.array([[2.0, 8.0]]), np.array([[4.0, 7.0]]), native=native)
    np.testing.assert_allclose(out[:, 5], 278.0)
    unmoved = landsea != 0.4
    np.testing.assert_array_equal(out[unmoved], skin[unmoved])


def test_a_lake_smaller_than_a_source_cell_gives_its_own_share():
    native = masked_fields_cpu_backend()
    skin, landsea = np.full((9, 9), 258.0), np.ones((9, 9))
    landsea[4, 4], skin[4, 4] = 0.4, 0.4 * 258.0 + 0.6 * 276.0
    out = open_water.water_skin(skin, landsea, np.array([[4.0]]), np.array([[4.0]]), native=native)
    assert out[4, 4] == pytest.approx(276.0)
    assert open_water.water_skin(np.full((9, 9), 258.0), np.ones((9, 9)), np.array([[4.0]]), np.array([[4.0]]),
                                 native=native) is None


def test_open_water_starts_no_colder_than_it_freezes(numerics_fast):
    land = np.zeros((3, 6), dtype=bool)
    land[:, 2:4] = True
    lake = np.zeros_like(land)
    lake[:, 4:] = True
    skin = np.full(land.shape, 280.0)
    skin[1, 0], skin[1, 5], skin[2, 1] = 262.0, 258.0, 250.0
    ice = np.zeros(land.shape)
    ice[2, 1] = 1.0
    values, _, receipt = assemble_water_temperature(
        mapped_sst=None, mapped_skin=skin, target_land=land, target_lake=lake, ice_fraction=ice)
    assert (values[1, 0], values[1, 5], values[0, 0]) == (271.35, 273.15, 280.0)
    assert receipt["raised_to_freezing"] == {"cells": 2, "lake_cells": 1, "coldest_K": 258.0, "lake_K": 273.15,
                                             "sea_K": 271.35}
    exact, _, receipt = assemble_water_temperature(
        mapped_sst=None, mapped_skin=skin, target_land=land, target_lake=lake, policy="wrf_compat")
    np.testing.assert_array_equal(exact, skin)
    assert "raised_to_freezing" not in receipt


def test_strict_numerics_keep_the_mapped_water(monkeypatch):
    monkeypatch.setattr("woof.numerics.peek", lambda: "strict")
    values, _, receipt = assemble_water_temperature(
        mapped_sst=None, mapped_skin=np.full((2, 2), 260.0), target_land=np.zeros((2, 2), dtype=bool),
        target_lake=np.zeros((2, 2), dtype=bool))
    assert (values == 260.0).all() and "raised_to_freezing" not in receipt


def test_a_gfs_lake_takes_its_own_air_by_default(monkeypatch):
    from woof.case_data import gfs_preparation_policy, lake_skin_choice

    monkeypatch.setattr("woof.numerics.peek", lambda: "fast")
    assert gfs_preparation_policy(None)["gfs_lake_skin"] == "air_temperature"
    assert gfs_preparation_policy(None, {"gfs_lake_skin": "wps"})["gfs_lake_skin"] == "wps"
    assert lake_skin_choice(SimpleNamespace(water_temperature_policy="wrf_compat")) == "wps"
    monkeypatch.setattr("woof.numerics.peek", lambda: "strict")
    assert gfs_preparation_policy(None)["gfs_lake_skin"] == "wps"
    assert gfs_preparation_policy(None, {"gfs_lake_skin": "air_temperature"})["gfs_lake_skin"] == "air_temperature"


def test_the_day_mean_counts_the_leads_gfs_has_posted():
    from woof.ingest.boundary_stream import scheduled_leads_posted

    start = datetime(2026, 12, 18, 16)
    schedule = {"leads": [{"lead": 3 * n, "expected_at": f"{start + timedelta(minutes=20 * n):%Y-%m-%dT%H:%M:%SZ}"}
                          for n in range(5)]}
    assert scheduled_leads_posted(schedule, start - timedelta(minutes=1)) == 0
    assert scheduled_leads_posted(schedule, start + timedelta(minutes=41)) == 3
    assert scheduled_leads_posted(schedule, start + timedelta(days=1)) == 5
    assert scheduled_leads_posted({"leads": [{"lead": 0}, {"lead": 3, "expected_at": "soon"}]}, start) == 2
