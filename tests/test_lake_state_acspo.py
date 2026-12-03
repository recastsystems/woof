"""The acspo-l3s lake-state row: observed lake surface temperature anywhere.

Breakage it prevents: inland lakes started from a forcing whose own lake
model has drifted (RRFS had Mille Lacs at 5.0 C on 23 Nov 2026 00Z and
0.3 C on 25 Nov 18Z, where the satellite measured 7.5 C and 6.5 C), with
no observed source a run could choose; and the file's float32 axes being
refused by the native sampler as not regular.
"""
from datetime import datetime, timezone

import numpy as np
import pytest

from woof.ingest.lake_state import decode_field, source_rows


def _acspo_like(path, valid):
    from woof.io.classic_product import ClassicProduct
    # A 0.02 degree grid north to south as ACSPO serves it, stored in float32.
    lat = np.float32(46.29) - np.float32(0.02) * np.arange(4, dtype=np.float32)
    lon = np.float32(-93.69) + np.float32(0.02) * np.arange(4, dtype=np.float32)
    sst = np.full((1, 4, 4), 7.0, np.float32)
    sst[0, 0, :] = np.nan                       # cloud: no value
    with ClassicProduct(path) as ds:
        for name, size in (("time", 1), ("latitude", 4), ("longitude", 4)):
            ds.createDimension(name, size)
        v = ds.createVariable("time", "f8", ("time",)); v.units = "seconds since 1970-01-01T00:00:00Z"
        v[:] = np.asarray([valid.timestamp()])
        v = ds.createVariable("latitude", "f4", ("latitude",)); v.units = "degrees_north"; v[:] = lat
        v = ds.createVariable("longitude", "f4", ("longitude",)); v.units = "degrees_east"; v[:] = lon
        v = ds.createVariable("sea_surface_temperature", "f4", ("time", "latitude", "longitude"))
        v.units = "degree_C"; v[:] = sst
    return lat, lon


def test_the_row_is_opt_in_free_and_reads_north_to_south():
    row = source_rows()["acspo-l3s"]
    assert row["automatic"] is False and row["research_only"] is False
    assert row["coordinate_decimals"] == 2
    field = row["field"][0]
    assert field["name"] == "water_temperature" and field["units"] == "degree_C"
    url = field["url"].format(**field, time="2026-11-22T12:00:00Z", south=43.8, north=50.8, west=-99.0, east=-87.0)
    assert "[(50.8):1:(43.8)][(-99.0):1:(-87.0)]" in url
    # No row but the ACSPO ones rounds its axes, so the others sample as before.
    assert [r for r in source_rows() if "coordinate_decimals" in source_rows()[r]] == ["acspo-l3s", "acspo-l3s-na"]


def test_the_plan_says_a_downloading_row_is_downloaded_not_read_from_a_file():
    from types import SimpleNamespace

    from woof.ingest.lake_state import plan_sentence
    line = plan_sentence(SimpleNamespace(lake_state_source="acspo-l3s", lake_state_path=""))
    assert "downloaded at the start" in line and "within 48 h" in line and "lake_state_path" not in line
    # A row with no download address still names the file it needs.
    assert "lake_state_path" in plan_sentence(SimpleNamespace(lake_state_source="era5-land", lake_state_path=""))


def test_float32_axes_decode_at_the_grid_centres_and_cloud_stays_missing(tmp_path):
    valid = datetime(2026, 11, 22, 12, tzinfo=timezone.utc)
    path = tmp_path / "acspo.nc"
    _acspo_like(path, valid)
    row = source_rows()["acspo-l3s"]
    field = row["field"][0]
    lat = np.array([46.25, 46.24, 46.29])
    lon = np.array([-93.65, -93.64, -93.65])
    values, record = decode_field(path, row, field, "2026-11-23T00:00:00Z", lat, lon)
    np.testing.assert_allclose(values[:2], 7.0 + 273.15, rtol=1e-6)
    assert np.isnan(values[2])                  # the cloudy row
    assert record["age_hours"] == 12.0
    # Without the row's decimals the same file is refused, which is why the key exists.
    bare = {k: v for k, v in row.items() if k != "coordinate_decimals"}
    with pytest.raises(ValueError, match="malformed coordinates"):
        decode_field(path, bare, field, "2026-11-23T00:00:00Z", lat, lon)
