"""The global ingest leaves out the temperatures of stuck aircraft sensors (WOOF-RDA 1.2.9).

THE BREAKAGE THIS PREVENTS: the GDAS aircraft dumps (NCAR ds351.0) carry no NCEP quality mark on most reports, and
1.2.8 kept every temperature they hold. On 2025-01-06 09-15Z, 33 aircraft reported 267-276 K at every level from
the ground to 206 hPa: 5,727 aircraft temperatures above 300 hPa were warmer than 260 K (the warmest air at 300 hPa
anywhere is near 250 K), and withheld aircraft temperatures at 300-50 hPa scored 13.4 K rms against the background
where radiosondes scored 1.85 K. The ingest now leaves out all the temperatures of an aircraft whose temperature
hardly moves while it climbs or descends, or whose temperatures mostly fall outside gross limits, and any single
temperature outside those limits; the aircraft's winds are kept.

The data test needs the raw files of one cycle: set ``WOOF_RDA_TEST_GLOBAL_RAW`` to a folder with a GDAS prepBUFR
(``prepbufr.gdas.YYYYMMDD.tHHz.nr``, NCAR ds337.0) and its aircraft dumps (``gdas.aircar`` and ``gdas.aircft``,
NCAR ds351.0), and ``WOOF_RDA_TEST_GLOBAL_WINDOW`` to the window, ``2025-01-06T09:00:00Z,2025-01-06T15:00:00Z``.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

oi = pytest.importorskip("woof_rda.engines.global_4dvar.obs_ingest")

RAW = os.environ.get("WOOF_RDA_TEST_GLOBAL_RAW", "")
WINDOW = os.environ.get("WOOF_RDA_TEST_GLOBAL_WINDOW", "")


def _aircraft(name, p_hpa, t_k, wind=True):
    n = len(p_hpa)
    return {"lat": np.full(n, 40.0, np.float32), "lon": np.linspace(-100.0, -90.0, n).astype(np.float32),
            "p_pa": (np.asarray(p_hpa, np.float64) * 100.0).astype(np.float32),
            "T_k": np.asarray(t_k, np.float32),
            "u": np.full(n, 10.0 if wind else np.nan, np.float32), "v": np.full(n, -5.0 if wind else np.nan, np.float32),
            "epoch": np.arange(n, dtype=np.float64) * 60.0, "station": np.array([name] * n, dtype="<U16")}


def _cat(*ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def _t_of(out, name):
    return out["T_k"][out["station"] == name]


P_CLIMB = np.linspace(1000.0, 250.0, 30)


def test_the_standard_atmosphere_matches_its_table():
    got = oi.standard_atmosphere_temperature(np.array([101325.0, 50000.0, 30000.0, 22632.06, 10000.0, 5474.889, 2000.0]))
    # ICAO table: 500 hPa at 5,574 m (-21.2 C), 300 hPa at 9,164 m (-44.6 C), 20 hPa at 26,481 m (-50.0 C)
    assert got == pytest.approx([288.15, 251.95, 228.58, 216.65, 216.65, 216.65, 223.13], abs=0.1)


def test_a_stuck_sensor_climbing_loses_its_temperatures_and_keeps_its_winds():
    """A 2025-01-06 aircraft (2GL1X5BA): 267-273 K from 990 hPa to 238 hPa."""
    stuck = _aircraft("STUCK", P_CLIMB, np.linspace(273.0, 267.5, 30))
    good = _aircraft("GOOD", P_CLIMB, oi.standard_atmosphere_temperature(P_CLIMB * 100.0) + 3.0)
    out, st = oi.screen_aircraft_temperatures(_cat(stuck, good))
    assert np.isnan(_t_of(out, "STUCK")).all()
    assert np.isfinite(out["u"][out["station"] == "STUCK"]).all() and (out["station"] == "STUCK").sum() == 30
    assert np.isfinite(_t_of(out, "GOOD")).all()
    assert st["aircraft_stuck"] == 1 and st["aircraft_left_out"] == ["STUCK"]


def test_a_stuck_sensor_at_cruise_loses_its_temperatures():
    """A 2025-01-06 aircraft (12H1X5BA): 267-268.5 K at 206-284 hPa, where the stuck screen has no lapse to see."""
    p = np.linspace(206.0, 284.0, 15)
    out, st = oi.screen_aircraft_temperatures(_aircraft("CRUISE", p, np.linspace(267.3, 268.5, 15)))
    assert np.isnan(out["T_k"]).all()
    assert st["aircraft_outside_gross_limits"] == 1


def test_one_bad_temperature_goes_and_the_aircraft_stays():
    """A 2025-01-06 aircraft (AU0185): 300.0 K once at 227 hPa among 61 good temperatures."""
    t = oi.standard_atmosphere_temperature(P_CLIMB * 100.0) - 2.0
    t[-2] = 300.0
    out, st = oi.screen_aircraft_temperatures(_aircraft("SPIKE", P_CLIMB, t))
    assert np.isnan(out["T_k"][-2]) and np.isfinite(np.delete(out["T_k"], -2)).all()
    assert st["single_temperatures_left_out"] == 1 and st["aircraft_left_out"] == []


def test_real_air_is_kept():
    """A polar climb through a 20 K surface inversion, a hot desert departure, cold and warm cruise, and an aircraft
    with too few temperatures to judge by its lapse."""
    p_inv = np.linspace(1000.0, 400.0, 25)
    t_inv = np.interp(p_inv, [400.0, 700.0, 900.0, 1000.0], [222.0, 245.0, 255.0, 235.0])
    p_hot = np.linspace(1000.0, 700.0, 12)
    t_hot = oi.standard_atmosphere_temperature(p_hot * 100.0) + 30.0
    d = _cat(_aircraft("POLAR", p_inv, t_inv), _aircraft("DESERT", p_hot, t_hot),
             _aircraft("COLDCRUISE", np.full(8, 250.0), np.full(8, 196.0)),
             _aircraft("WARMCRUISE", np.full(8, 300.0), np.full(8, 249.0)),
             _aircraft("FEW", np.array([1000.0, 700.0, 500.0, 400.0]), np.full(4, 255.0)))
    out, st = oi.screen_aircraft_temperatures(d)
    assert np.isfinite(out["T_k"]).all()
    assert st["aircraft_left_out"] == [] and st["single_temperatures_left_out"] == 0


def test_a_record_left_with_nothing_is_dropped():
    d = _cat(_aircraft("STUCK", P_CLIMB, np.full(30, 270.0), wind=False),
             _aircraft("GOOD", P_CLIMB, oi.standard_atmosphere_temperature(P_CLIMB * 100.0)))
    out, st = oi.screen_aircraft_temperatures(d)
    assert (out["station"] == "STUCK").sum() == 0 and st["records_dropped"] == 30


@pytest.mark.skipif(not (RAW and WINDOW), reason="set WOOF_RDA_TEST_GLOBAL_RAW and WOOF_RDA_TEST_GLOBAL_WINDOW")
@pytest.mark.skipif(shutil.which("gcc") is None, reason="the ingest's helper is compiled with gcc")
def test_no_aircraft_temperature_above_300_hpa_is_warmer_than_260_k(tmp_path):
    start, end = WINDOW.split(",")
    oi.ingest_global_obs(Path(RAW), tmp_path, start, end)
    a = np.load(tmp_path / "global_aircraft.npz")
    p, t = a["p_pa"], a["T_k"]
    warm = np.isfinite(t) & (p < 30000.0) & (t > 260.0)
    assert int(warm.sum()) == 0
    assert int((np.isfinite(t) & (p < 30000.0)).sum()) > 10000
