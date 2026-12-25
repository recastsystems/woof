"""What a combined ensemble file says of itself (item 30, 23 December 2026; no CUDA, no native reducer).

WHAT BREAKAGE THIS PREVENTS: 302 variables without a word on what they are, which hours a rain amount covers or that
updraft helicity is a largest value; latitudes and longitudes that common programs did not find; corner words that turned
a line upside down on a map; limits that were gone from one hour to the next without a word.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from woof.ensemble import batch_products as bp
from test_ensemble_reducer_repairs import VALID, frame, written


def test_the_file_names_its_fields_their_times_and_what_it_leaves_out(tmp_path):
    left = ({"field": "qpf_3h", "product": "probability", "status": "not drawn", "thresholds": [101.6, 152.4],
             "reason": "no member reaches these amounts at this time"},
            {"field": "snow_depth", "product": "all", "status": "not drawn", "reason": "no winter weather"})
    said = written(tmp_path / "a.nc", frame(left_out=left), totals_since="2026-12-22_21:00:00")
    assert said["XLAT"]["units"] == "degrees_north" and said["XLONG"]["units"] == "degrees_east"
    assert said["XLAT"]["standard_name"] == "latitude" and said["XLONG"]["standard_name"] == "longitude"
    for name, attributes in said.items():
        if name is not None:
            assert attributes.get("long_name"), name
    mean = said["qpf_3h_mean"]
    assert mean["long_name"] == "ensemble mean: 3 h precipitation, from 2026-12-22_21:00:00 to 2026-12-23_00:00:00"
    assert mean["valid_period"] == "from 2026-12-22_21:00:00 to 2026-12-23_00:00:00"
    assert mean["coordinates"] == "XLAT XLONG" and mean["units"] == "mm"
    assert said["qpf_3h_probability"]["long_name"].startswith("share of the members at or above each limit in qpf_3h_thresholds")
    np.testing.assert_allclose(said["qpf_3h_thresholds"]["not_reached"], [101.6, 152.4], rtol=1e-6)
    assert "no member reaches" in said["qpf_3h_thresholds"]["not_reached_reason"]
    assert said[None]["forecast_start"] == "2026-12-22_21:00:00"
    assert float(said[None]["grid_spacing_m"]) == pytest.approx(3000, rel=0.02)
    assert [row["field"] for row in json.loads(said[None]["ensemble_left_out"])] == ["qpf_3h", "snow_depth"]
    # The first corner is the south-west one of a grid whose rows run north; the words follow the rows.
    assert said["qpf_3h_spaghetti"]["corner_order"].startswith("bits 0,1,2,3: south-west (y,x), south-east (y,x+1), north-east")
    said = written(tmp_path / "b.nc", frame(), north_first=True)
    assert said["qpf_3h_spaghetti"]["corner_order"].startswith("bits 0,1,2,3: north-west (y,x), north-east (y,x+1), south-east")
    assert "ensemble_left_out" not in said[None]


@pytest.mark.parametrize("field,period", [("rain_total", "from the start of the run to"), ("refl", "at"),
                                          ("uh", "from the last start of the running maximum to")])
def test_each_kind_of_time_is_named(field, period):
    words, said = bp.field_description(field, VALID)
    assert said == f"{period} {VALID}" and words


def test_a_running_maximum_names_its_start_where_the_run_records_it():
    since = "2026-12-22_23:00:00"
    assert bp.field_description("uh", VALID, None, since) == ("largest 2-5 km updraft helicity", f"from {since} to {VALID}")


def test_every_field_of_the_table_has_words():
    assert set(bp.FIELD_WORDS) == set(bp.PRODUCT_THRESHOLDS)


def test_the_file_opens_with_its_coordinates_in_xarray(tmp_path):
    xarray = pytest.importorskip("xarray")
    path = tmp_path / "x.nc"
    written(path, frame())
    with xarray.open_dataset(path, engine="netcdf4") as data:
        assert {"XLAT", "XLONG"} <= set(data["qpf_3h_mean"].coords)
        assert data["qpf_3h_mean"].attrs["long_name"].startswith("ensemble mean: 3 h precipitation")
