"""The f000 frame's surface-layer diagnostics come from the first physics call (CPU tier).

Breakage (woof.hex.f000_first_call): a start file with no 10 m wind published f000 with
u10/v10 = -1e30 in every cell, so every f000 sounding showed "0-6 km shear NaN kt".
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from woof.hex import f000_first_call as first

MISSING = np.float32(-1.0e30)


def _frame(n=6):
    return {
        "u10": np.full(n, MISSING, np.float32),
        "v10": np.full(n, MISSING, np.float32),
        "t2": np.linspace(280, 285, n).astype(np.float32),
        "q2": np.full(n, 0.004, np.float32),
        "hfx": np.zeros(n, np.float32),
        "qfx": np.zeros(n, np.float32),
        "lh": np.zeros(n, np.float32),
        "pblh": np.zeros(n, np.float32),
    }


def _call(n=6):
    return {
        "u10": np.arange(n, dtype=np.float32) - 2.0,
        "v10": np.arange(n, dtype=np.float32) + 1.0,
        "t2": np.full(n, 290.0, np.float32),
        "q2": np.full(n, 0.007, np.float32),
        "hfx": np.full(n, 12.0, np.float32),
        "qfx": np.full(n, 1e-5, np.float32),
        "lh": np.full(n, 30.0, np.float32),
        "pblh": np.full(n, 150.0, np.float32),
    }


def test_missing_wind_and_placeholders_come_from_the_first_call():
    frame, call = _frame(), _call()
    record = first.complete_arwen_start_frame(frame, call, {"q2": {"source": "start file q2"}})
    assert record["applied"]
    np.testing.assert_array_equal(frame["u10"], call["u10"])
    np.testing.assert_array_equal(frame["v10"], call["v10"])
    for name in ("hfx", "qfx", "lh", "pblh"):
        np.testing.assert_array_equal(frame[name], call[name])
    # the start file's own 2 m temperature and humidity are kept
    np.testing.assert_array_equal(frame["t2"], _frame()["t2"])
    np.testing.assert_array_equal(frame["q2"], _frame()["q2"])
    assert record["fields"]["u10"]["cells_without_value_after"] == 0
    assert set(record["unchanged"]) == {"t2", "q2"}


def test_a_carried_analysis_wind_is_kept_cell_by_cell():
    frame, call = _frame(), _call()
    frame["u10"][:3] = 5.0
    frame["v10"][:] = 1.5
    first.complete_arwen_start_frame(frame, call, {"q2": {"source": "start file q2"}})
    np.testing.assert_array_equal(frame["u10"][:3], 5.0)
    np.testing.assert_array_equal(frame["u10"][3:], call["u10"][3:])
    np.testing.assert_array_equal(frame["v10"], 1.5)


def test_uncarried_humidity_takes_the_first_call_not_the_lowest_level_fallback():
    frame, call = _frame(), _call()
    record = first.complete_arwen_start_frame(
        frame, call, {"q2": {"source": "lowest model level qv, bounded to [0, saturation]"}})
    np.testing.assert_array_equal(frame["q2"], call["q2"])
    assert "q2" in record["fields"]


def test_no_first_call_leaves_the_frame_as_captured():
    frame = _frame()
    record = first.complete_arwen_start_frame(frame, None, None)
    assert record["applied"] is False
    assert np.all(frame["u10"] == MISSING)


def test_a_computed_flux_is_never_overwritten():
    frame, call = _frame(), _call()
    frame["hfx"][:] = 3.0
    first.complete_arwen_start_frame(frame, call, None)
    np.testing.assert_array_equal(frame["hfx"], 3.0)


def test_mpas_names_and_all_zero_humidity():
    frame = {"u10": np.full(4, MISSING, np.float32), "t2m": np.full(4, 281.0, np.float32),
             "q2": np.zeros(4, np.float32), "hpbl": np.zeros(4, np.float32),
             "ust": np.zeros(4, np.float32), "lai": np.zeros(4, np.float32), "grdflx": np.zeros(4, np.float32)}
    call = {"lai": np.full(4, 1.5, np.float32), "grdflx": np.full(4, -7.0, np.float32),
            "u10": np.ones(4, np.float32), "t2m": np.full(4, 283.0, np.float32),
            "q2": np.full(4, 0.006, np.float32), "hpbl": np.full(4, 400.0, np.float32),
            "ust": np.full(4, 0.3, np.float32)}
    first.complete_start_frame(frame, call, analysis=first.MPAS_ANALYSIS,
                               placeholders=first.MPAS_PLACEHOLDERS, humidity=first.MPAS_HUMIDITY)
    np.testing.assert_array_equal(frame["u10"], 1.0)
    np.testing.assert_array_equal(frame["t2m"], 281.0)
    np.testing.assert_array_equal(frame["q2"], np.float32(0.006))
    np.testing.assert_array_equal(frame["hpbl"], 400.0)
    np.testing.assert_array_equal(frame["ust"], np.float32(0.3))
    # A 120 km start frame had no leaf area and no ground heat flux anywhere; its GRIB2 file held maps of zeros.
    np.testing.assert_array_equal(frame["lai"], np.float32(1.5))
    np.testing.assert_array_equal(frame["grdflx"], np.float32(-7.0))


def test_mpas_non_finite_humidity_takes_the_first_call_cell_by_cell():
    # An IFS start carries q2 as NaN in every cell (the recorded run): the f000 frame must
    # not publish it; a partly carried q2 keeps its own finite cells.
    call = {"q2": np.full(4, 0.006, np.float32)}
    frame = {"q2": np.full(4, np.nan, np.float32)}
    record = first.complete_start_frame(frame, call, analysis=first.MPAS_ANALYSIS,
                                        placeholders=first.MPAS_PLACEHOLDERS, humidity=first.MPAS_HUMIDITY)
    np.testing.assert_array_equal(frame["q2"], np.float32(0.006))
    assert record["fields"]["q2"]["cells_without_value_after"] == 0
    frame = {"q2": np.array([0.004, np.nan, MISSING, 0.005], np.float32)}
    first.complete_start_frame(frame, call, analysis=first.MPAS_ANALYSIS,
                               placeholders=first.MPAS_PLACEHOLDERS, humidity=first.MPAS_HUMIDITY)
    np.testing.assert_array_equal(frame["q2"], np.array([0.004, 0.006, 0.006, 0.005], np.float32))


def test_an_all_zero_analysis_field_is_a_placeholder():
    # The same IFS start writes t2m = 0 K in every cell: f000 takes the first call's 2 m temperature.
    frame = {"t2m": np.zeros(4, np.float32), "u10": np.array([0.0, 1.0, 0.0, 2.0], np.float32)}
    call = {"t2m": np.full(4, 288.0, np.float32), "u10": np.full(4, 9.0, np.float32)}
    first.complete_start_frame(frame, call, analysis=first.MPAS_ANALYSIS,
                               placeholders=first.MPAS_PLACEHOLDERS, humidity=first.MPAS_HUMIDITY)
    np.testing.assert_array_equal(frame["t2m"], 288.0)
    np.testing.assert_array_equal(frame["u10"], np.array([0.0, 1.0, 0.0, 2.0], np.float32))


def test_shape_mismatch_refuses():
    frame, call = _frame(), _call(5)
    with pytest.raises(ValueError, match="u10"):
        first.complete_arwen_start_frame(frame, call, None)


def test_handoff_releases_a_waiting_writer():
    handoff = first.FirstCallHandoff()
    seen = []
    worker = threading.Thread(target=lambda: seen.append(handoff.take()))
    worker.start()
    handoff.put({"u10": 1})
    handoff.put(None)  # a second put is ignored
    worker.join(120)
    assert seen == [{"u10": 1}]


def test_driver_completion_updates_the_receipt_rows():
    pytest.importorskip("netCDF4")
    from woof.hex.drivers import run_cuda_v841_forecast as forecast

    arrays = _frame()
    snapshot = {"arrays": arrays, "receipt": {
        "step": 0, "arrays": {name: {} for name in arrays},
        "f000_completed_surface_diagnostics": {"q2": {"source": "start file q2"}}}}
    record = forecast.complete_f000_from_first_call(snapshot, _call())
    assert record["applied"]
    assert snapshot["receipt"]["arrays"]["u10"]["minimum"] == pytest.approx(-2.0)
    with pytest.raises(ValueError):
        forecast.complete_f000_from_first_call({"arrays": {}, "receipt": {"step": 3}}, _call())


def test_a_start_2m_temperature_from_the_source_valley_is_brought_to_the_model_mountain():
    """render-anywhere item 7 (Mount Kinabalu, GFS 2026-11-22 06Z, hrrrv5): the start's 2 m temperature is the
    source's surface; on a 3,100 m model mountain it read 76 F (297.6 K) over a lowest level near 283 K, and the next
    hour 49 F. It is now held within 2 K of the lowest level, keeping its relative humidity; a cell whose start value
    already sits within 2 K of its column is untouched, at any terrain height, either hemisphere."""
    n = 3
    kappa = 287.04 / 1004.5
    pressure = np.array([[69000.0, 68000.0], [101000.0, 100000.0], [60000.0, 59000.0]])   # (cells, levels)
    t1 = np.array([283.0, 300.0, 268.0])
    theta = np.stack([t1 / (pressure[:, 0] / 1e5) ** kappa, t1 / (pressure[:, 0] / 1e5) ** kappa + 3], axis=1)
    arrays = {"t2m": np.array([297.6, 301.0, 262.0], np.float32), "q2": np.array([0.0150, 0.020, 0.002], np.float32)}
    before_q = arrays["q2"].copy()
    record = first.two_metre_at_model_terrain(arrays, temperature="t2m", humidity="q2", theta=theta[None],
                                              pressure=pressure[None], surface_pressure=pressure[:, 0])
    assert np.allclose(arrays["t2m"], [285.0, 301.0, 266.0], atol=1e-3)
    assert record["cells_moved"] == 2 and arrays["t2m"].dtype == np.float32
    assert arrays["q2"][1] == before_q[1]                       # an untouched cell keeps its humidity
    assert arrays["q2"][0] < before_q[0] and arrays["q2"][2] > before_q[2]   # same relative humidity, new temperature
    psfc = pressure[:, 0]
    rh = lambda q, t: q / first._saturation_mixing_ratio(np.asarray(t, float), psfc)
    assert np.allclose(rh(arrays["q2"], arrays["t2m"])[[0, 2]],
                       np.clip(rh(before_q, [297.6, 301.0, 262.0]), 0, 1)[[0, 2]], rtol=1e-4)


def test_levels_first_columns_are_read_as_the_arwen_route_stores_them():
    pressure = np.array([[90000.0, 95000.0], [89000.0, 94000.0]])   # (levels, cells)
    theta = np.array([[300.0, 300.0], [305.0, 305.0]])
    arrays = {"t2": np.array([310.0, 290.0], np.float32)}
    first.two_metre_at_model_terrain(arrays, temperature="t2", humidity=None, theta=theta, pressure=pressure,
                                     surface_pressure=pressure[0])
    t1 = theta[0] * (pressure[0] / 1e5) ** (287.04 / 1004.5)
    assert np.allclose(arrays["t2"], [t1[0] + 2.0, t1[1] - 2.0], atol=1e-3)


def test_the_surface_layer_and_land_fields_of_the_start_frame_are_the_first_calls():
    """The start frame is written before any physics: its friction velocity was the value the field was allocated with,
    and a gfs_v17 start frame has no leaf area until the first call has run."""
    frame = _frame() | {"ust": np.full(6, 1.0e-4, np.float32), "canwat": np.linspace(0, 1, 6, dtype=np.float32)}
    call = _call() | {"ust": np.linspace(.1, .6, 6, dtype=np.float32), "lai": np.linspace(0, 5, 6, dtype=np.float32),
                      "canwat": np.full(6, 9.0, np.float32)}
    record = first.complete_arwen_start_frame(frame, call, {"q2": {"source": "start file q2"}})
    np.testing.assert_array_equal(frame["ust"], call["ust"])
    np.testing.assert_array_equal(frame["lai"], call["lai"])
    np.testing.assert_array_equal(frame["canwat"], np.linspace(0, 1, 6, dtype=np.float32))    # the start's own
    assert "canwat" in record["unchanged"] and {"ust", "lai"} <= set(record["fields"])


def test_a_start_value_for_land_and_one_for_water_are_the_allocations_too():
    """A 120 km gfs_v17 start frame held a roughness of 0.1 m on all land and 0.0001 m on all water, and a leaf area of 2
    on all land; an hour later there were 37,313 and 19 values."""
    land = np.array([1, 0, 1, 0, 1, 0], bool)
    frame = _frame() | {"znt": np.where(land, .1, 1e-4).astype(np.float32), "lai": np.where(land, 2, 0).astype(np.float32),
                        "ust": np.linspace(.1, .6, 6, dtype=np.float32)}
    call = _call() | {"znt": np.linspace(.01, 1.4, 6, dtype=np.float32), "lai": np.linspace(0, 5, 6, dtype=np.float32),
                      "ust": np.full(6, 9.0, np.float32)}
    record = first.complete_arwen_start_frame(frame, call, {"q2": {"source": "start file q2"}})
    np.testing.assert_array_equal(frame["znt"], call["znt"])
    np.testing.assert_array_equal(frame["lai"], call["lai"])
    assert "ust" in record["unchanged"]    # six values in six cells: computed, so kept


def test_radiation_and_cloud_of_the_start_frame_are_the_first_calls():
    """f000 showed 0 W m-2 of outgoing longwave everywhere and no cloud over an overcast start (0.7.15)."""
    n, levels = 6, 4
    cloud = np.linspace(0.0, 1.0, n * levels).astype(np.float32).reshape(n, levels)
    olr, sun = np.linspace(110.0, 290.0, n).astype(np.float32), np.linspace(20.0, 850.0, n).astype(np.float32)
    frame = {"t2m": np.full(n, 285.0, np.float32), "cldfrac": np.zeros_like(cloud), "olrtoa": np.zeros(n, np.float32),
             "swdnb": np.zeros(n, np.float32), "acswdnb": np.zeros(n, np.float32)}
    call = {"cldfrac": cloud, "olrtoa": olr, "swdnb": sun, "acswdnb": sun}
    record = first.complete_start_frame(frame, call, analysis=first.MPAS_ANALYSIS,
                                        placeholders=first.MPAS_PLACEHOLDERS, humidity=first.MPAS_HUMIDITY)
    for name in ("cldfrac", "olrtoa", "swdnb"):
        assert name in first.MPAS_FIELDS
        np.testing.assert_array_equal(frame[name], call[name])
        assert name in record["fields"]
    # an accumulation starts at zero
    np.testing.assert_array_equal(frame["acswdnb"], 0.0)

    frame = {"t2": np.full(n, 285.0, np.float32), "q2": np.full(n, 0.004, np.float32),
             "olr": np.zeros(n, np.float32), "swdown": np.zeros(n, np.float32), "cldfrac": np.zeros_like(cloud),
             "glw": np.full(n, 300.0, np.float32)}
    sky = np.linspace(180.0, 410.0, n).astype(np.float32)
    first.complete_arwen_start_frame(frame, {"olr": olr, "swdown": sun, "cldfrac": cloud, "glw": sky},
                                     {"q2": {"source": "start file q2"}})
    np.testing.assert_array_equal(frame["olr"], olr)
    np.testing.assert_array_equal(frame["swdown"], sun)
    np.testing.assert_array_equal(frame["cldfrac"], cloud)
    # the state's glw is allocated at 300 W m-2, not at zero
    np.testing.assert_array_equal(frame["glw"], sky)
    assert {"olr", "swdown", "cldfrac"} <= set(first.ARWEN_FIELDS)
