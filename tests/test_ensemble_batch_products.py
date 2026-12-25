"""Allocation and product-schema controls that do not initialize CUDA."""

import numpy as np
import pytest

from woof.ensemble.batch_products import (FieldProducts, ThresholdCondition,
    compound_memory_plan, product_memory_plan, rain_memory_plan)


def test_product_ledger_prices_each_output_and_paintball_word():
    requests = (FieldProducts("refl", "dBZ", (20, 40), paintball=True, spaghetti=True),)
    plan = product_memory_plan(requests, {"refl": (3, 5)}, members=65, reserved_bytes=1024, include_pmm=True)
    rows = {r["name"]: r for r in plan.inventory(65)}
    assert rows["refl:mean"]["shape"] == (3, 5)
    assert rows["refl:pmm"]["shape"] == (3, 5)
    assert rows["refl:probability"]["shape"] == (2, 3, 5)
    assert rows["refl:paintball"]["shape"] == (2, 2, 3, 5)
    assert rows["refl:spaghetti"]["shape"] == (2, 65, 2, 4)
    assert sum(r["payload_bytes"] for r in rows.values()) == 300 + 60 + 8 + 120 + 480 + 1040
    assert plan.required_bytes(65) == 1024 + sum(r["allocated_bytes"] for r in rows.values())
    with pytest.raises(MemoryError, match="exhaust device memory"):
        plan.admit(65, available_bytes=plan.required_bytes(65) - 1)


@pytest.mark.parametrize("kwargs,match", [
    ({"field": "bad-name", "units": "K"}, "identifier"),
    ({"field": "t2", "units": ""}, "units"),
    ({"field": "t2", "units": "K", "comparison": "gte"}, "comparison"),
    ({"field": "t2", "units": "K", "thresholds": (np.inf,)}, "finite"),
    ({"field": "t2", "units": "K", "thresholds": (1, 1 + 1e-10)}, "duplicate"),
    ({"field": "t2", "units": "K", "paintball": True}, "thresholds"),
])
def test_threshold_identity_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        FieldProducts(**kwargs)


def test_contour_grid_and_roster_validation():
    request = FieldProducts("t2", "K", (300,), spaghetti=True)
    with pytest.raises(ValueError, match="two-dimensional"):
        product_memory_plan((request,), {"t2": (4, 3, 5)}, members=10)
    with pytest.raises(ValueError, match="duplicate"):
        product_memory_plan((request, request), {"t2": (3, 5)}, members=10)
    with pytest.raises(ValueError, match="input shape"):
        product_memory_plan((request,), {}, members=10)
    with pytest.raises(TypeError, match="integer"):
        product_memory_plan((request,), {"t2": (3, 5)}, members=True)


def test_rain_ledger_is_bounded_by_longest_window():
    plan = rain_memory_plan((3, 5), members=10, output_interval_ticks=60,
                            window_ticks=(3600, 10800, 21600))
    rows = {r["name"]: r for r in plan.inventory(10)}
    assert rows["rain:history"]["shape"] == (10, 361, 3, 5)
    assert rows["rain:history"]["payload_bytes"] == 10 * 361 * 3 * 5 * 4
    assert rows["rain:window:3600"]["shape"] == (10, 3, 5)
    assert rows["rain:invalid"]["shape"] == (1,)
    with pytest.raises(ValueError, match="interpolation"):
        rain_memory_plan((3, 5), members=10, output_interval_ticks=61, window_ticks=(3600,))


def test_product_source_has_no_literal_float_division():
    from woof.ensemble.batch_products import _SOURCE, _RAIN_SOURCE, _COMPOUND_SOURCE
    import re
    assert not re.findall(r"/\s*(?:\d+\.\d*|\d+[eE][+-]?\d+)[fFlL]?", _SOURCE + _RAIN_SOURCE + _COMPOUND_SOURCE)


def test_compound_event_ledger_includes_argument_tables():
    conditions = (ThresholdCondition("wind", "m s-1", 15),
                  ThresholdCondition("humidity", "%", 20, "le"))
    plan = compound_memory_plan((3, 5), conditions)
    rows = {r["name"]: r for r in plan.inventory(10)}
    assert rows["compound:event"]["shape"] == (10, 3, 5)
    assert rows["compound:pointers"]["dtype"] == np.dtype("uint64").str
    assert rows["compound:thresholds"]["payload_bytes"] == 8


def test_snow_windows_require_both_totals_and_the_six_hour_cadence():
    from pathlib import Path
    from types import SimpleNamespace

    from woof.ensemble.precip_type import DAY_WINDOWS, DEPTH_CHANGE, SavedFramePrecipType

    products = SavedFramePrecipType(SimpleNamespace(asnumpy=np.copy, asarray=np.asarray))
    shape = (380, 518)
    hour = 3_600_000_000

    def at(member, lead, value):
        row = {"snow_depth": np.full(shape, value), "snow_10to1_total": np.full(shape, value)}
        products._day_windows(member, lead * hour, row)
        return row

    assert not DAY_WINDOWS.keys() & at("a", 0, 3).keys()
    assert not DAY_WINDOWS.keys() & at("a", 1, 4).keys()
    assert not DAY_WINDOWS.keys() & at("b", 24, 9).keys()
    row = at("a", 24, 12)
    assert DAY_WINDOWS.keys() & row.keys() == {"snow_10to1_24h"}
    np.testing.assert_array_equal(row["snow_10to1_24h"], 9)
    np.testing.assert_array_equal(row[DEPTH_CHANGE], 9)
    assert not DAY_WINDOWS.keys() & at("a", 25, 15).keys()
    missing_end = {}
    products._day_windows("a", 48 * hour, missing_end)
    assert not DAY_WINDOWS.keys() & missing_end.keys()

    from _woof_snapshot import engine_note

    note = engine_note("3.0.15")
    if note is None:
        pytest.skip("the code half is checked; Recast WOOF's CHANGELOG links to the engine's notes")
    assert "both totals" in note and "six hours" in note


def test_a_default_run_asks_for_snow_sleet_types_and_heavy_rain():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): a winter ensemble drew freezing rain and ice by default and no snow
    or sleet map, and its rain chances stopped at 1 in."""
    from woof.ensemble.batch_products import DEFAULT_THRESHOLDS, WINTER_FIELDS, default_product_requests
    fields = {request.field: request for request in default_product_requests(DEFAULT_THRESHOLDS)[0]}
    assert {"snow_10to1_total", "snow_kuchera_total", "ice_pellets_total", "ptype_snow", "ptype_ice_pellets",
            "snow_depth", "qpf_24h", "qpf_48h"} <= set(fields)
    assert set(WINTER_FIELDS) <= set(fields) and {"freezing_rain_total", "ice_accretion"} <= set(WINTER_FIELDS)
    assert max(fields["rain_total"].thresholds) == pytest.approx(304.8, abs=1e-3)


def test_an_hour_leaves_out_winter_fields_without_winter_weather_and_amounts_no_member_reaches():
    from woof.ensemble.batch_products import (WINTER_FIELDS, default_product_requests, DEFAULT_THRESHOLDS, frame_requests,
                                               frame_signs, merged_signs)
    requests = default_product_requests(DEFAULT_THRESHOLDS)[0]
    plane = lambda value: np.full((1, 3, 4), value, np.float32)  # noqa: E731
    warm = {"temperature2": plane(298.0), "snow_liquid_total": plane(0.0), "ptype_snow": plane(0.0),
            "snow_depth": plane(np.nan), "rain_total": plane(60.0), "qpf_1h": plane(np.nan)}
    signs = frame_signs(warm, np)
    assert signs == {"winter": False, "rain_max": {"qpf_1h": None, "rain_total": 60.0}}
    kept, rows = frame_requests(requests, signs)
    kept = {request.field: request for request in kept}
    assert not set(WINTER_FIELDS) & set(kept) and {row["field"] for row in rows} >= set(WINTER_FIELDS)
    assert [round(value, 1) for value in kept["rain_total"].thresholds] == [25.0, 50.8]
    assert [round(value, 1) for value in kept["qpf_1h"].thresholds] == [1.0, 5.0, 10.0, 25.0]
    # Hail on a warm afternoon is some mm of the land model's snow (Florida, 20 Aug 2026: 3.6 mm deep, 6.7 mm fallen),
    # and 0.2 mm of ice fell with it.
    hail = frame_signs({**warm, "snow_depth": plane(3.6), "snow_model_total": plane(6.7),
                        "snow_liquid_total": plane(0.2)}, np)
    assert not set(WINTER_FIELDS) & {request.field for request in frame_requests(requests, hail)[0]}
    # One member with snow, or air near freezing, brings the whole winter group back.
    for sign in ({"ptype_snow": plane(1.0)}, {"temperature2": plane(274.0)}, {"snow_depth": plane(30.0)},
                 {"snow_liquid_total": plane(3.0)}):
        both = merged_signs(signs, frame_signs({**warm, **sign}, np))
        assert set(WINTER_FIELDS) <= {request.field for request in frame_requests(requests, both)[0]}
    # Without signs (a frame an earlier release began) nothing is left out.
    assert frame_requests(requests, None) == (tuple(requests), [])


def test_rain_amounts_have_neighbourhood_chances_at_whole_hours_only():
    from woof.ensemble.batch_products import DEFAULT_THRESHOLDS, default_neighbourhood_requests, default_product_requests
    from woof.ensemble.batch_products import frame_requests
    lat = 35.0 + np.arange(40)[:, None] * 0.027 * np.ones((1, 30))
    lon = -97.0 + np.arange(30)[None, :] * 0.0330 * np.ones((40, 1))
    requests, reason = default_neighbourhood_requests(default_product_requests(DEFAULT_THRESHOLDS)[0], lat, lon)
    assert reason is None and {r.field for r in requests if r.nmep_km} >= {"refl", "uh", "rain_total", "qpf_24h"}
    between = {r.field for r in frame_requests(requests, None, valid_time="2026-12-20_18:15:00")[0] if r.nmep_km}
    assert {"refl", "uh"} <= between and not {"rain_total", "qpf_1h"} & between
    coarse, reason = default_neighbourhood_requests(requests[:1], lat[::9, ::9] * 12, lon[::9, ::9] * 12)
    assert reason is not None and coarse == requests[:1]


def test_a_run_from_half_past_has_its_rain_chances_at_its_own_whole_hours():
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): the clock's full hour decided, so a run from 21:30 had the rain chances
    within 40 km at none of its hours."""
    from woof.ensemble.batch_products import whole_hour
    for start, on, off in (("2026-12-22_21:30:00", "2026-12-22_22:30:00", "2026-12-22_22:00:00"),
                           ("2026-12-22_21:00:00", "2026-12-23_03:00:00", "2026-12-23_03:30:00"),
                           ("2026-12-22_18:45:00", "2026-12-22_19:45:00", "2026-12-22_19:15:00"),
                           (None, "2026-12-22_19:00:00", "2026-12-22_19:45:00")):
        assert whole_hour(on, start) and not whole_hour(off, start), start
    assert whole_hour("2026-12-22T19:45:00Z", "2026-12-22_18:45:00") and whole_hour("week 3") and whole_hour(None)
