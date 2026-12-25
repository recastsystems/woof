"""OU SHARP aircraft soundings, opt-in (WOOF-RDA 1.2.8): parse, place at the airport, and refuse recent windows.

THE BREAKAGE THIS PREVENTS: the regional 4dvar engine had an aircraft-profile reader (``acars_*.npz``) that no command
fed. ``woof rda sharp-acars`` writes that file from the SHARP archive's text soundings; these tests hold the parse,
the units (knots, Celsius, hPa), the airport positions, the WMO calm rule, the analysis-window flag, and the
48-hour refusal the source's terms ask for. No network: the fetch refuses before it reads anything.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from woof_rda.errors import RefusedInputError
from woof_rda.obs import sharp_acars as sa

SAMPLE = """%TITLE%
  AUS   250106/1203

   LEVEL       HGHT       TEMP       DWPT       WDIR       WSPD
-------------------------------------------------------------------
%RAW%
 1007.89,     47.00,     -0.95,    -10.28,    348.00,     18.04
  998.95,    122.00,     -1.25,    -10.51,    341.00,     20.95
  985.25,    238.00,     -1.95,  -9999.00,      0.00,     26.00
  973.33,    340.00,     -2.95,    -10.93,    270.00,     27.94
%END%"""


def test_a_sounding_is_read_in_its_units():
    pr = sa.parse_sharp(SAMPLE)
    assert pr["code"] == "AUS" and pr["time"] == datetime(2025, 1, 6, 12, 3, tzinfo=timezone.utc)
    assert pr["p_hpa"].tolist() == [1007.89, 998.95, 985.25, 973.33]
    assert math.isnan(pr["td_c"][2])


def test_levels_are_placed_at_the_airport_with_the_calm_rule_and_the_window_flag():
    pr = sa.parse_sharp(SAMPLE)
    airports = sa.load_airports()
    t = pr["time"]
    arr, st = sa.profiles_to_arrays([pr], airports, t - timedelta(minutes=15), t)
    assert st["profiles"] == 1 and st["levels"] == 4 and not st["unknown_airports"]
    assert arr["lat"][0] == pytest.approx(airports["AUS"][0]) and arr["lon"][0] == pytest.approx(airports["AUS"][1])
    assert arr["pressure_pa"][0] == pytest.approx(100789.0)
    assert arr["T_k"][0] == pytest.approx(272.2)
    # 270 degrees at 27.94 kt: a west wind, u > 0
    assert arr["u"][3] == pytest.approx(27.94 * sa.KNOT, rel=1e-5) and abs(arr["v"][3]) < 1e-4
    # direction 0 with a speed is no wind (WMO 0 11 001: 0 is calm)
    assert math.isnan(arr["u"][2]) and math.isnan(arr["v"][2])
    assert arr["in_da_window"].tolist() == [1, 1, 1, 1]
    later, _ = sa.profiles_to_arrays([pr], airports, t + timedelta(minutes=5), t + timedelta(minutes=20))
    assert later["in_da_window"].tolist() == [0, 0, 0, 0]


def test_an_unknown_airport_is_skipped_and_counted():
    pr = dict(sa.parse_sharp(SAMPLE), code="ZZZ9")
    arr, st = sa.profiles_to_arrays([pr], sa.load_airports(), pr["time"], pr["time"])
    assert arr["lat"].size == 0 and st["unknown_airports"] == {"ZZZ9": 1}


def test_the_airport_table_holds_the_archives_codes():
    airports = sa.load_airports()
    for code in ("ATL", "DEN", "DAL", "MDW", "PBI", "BIF", "PVR", "MWCR", "MMUN", "MMMY", "MSLP"):
        assert code in airports or "K" + code in airports, code


def test_a_window_younger_than_48_hours_is_refused(tmp_path):
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    with pytest.raises(RefusedInputError, match="older than 48 hours"):
        sa.fetch_window(now - timedelta(hours=47), 15.0, tmp_path, now=now)
    assert not any(tmp_path.iterdir())


def test_levels_far_from_the_airport_are_left_out():
    """Above 700 hPa the aircraft is 43 to 239 km (medians) from the airport the file places it at."""
    high = SAMPLE.replace("%END%", "  700.00,   3012.00,      1.00,     -9.00,    270.00,     40.00\n"
                                   "  699.00,   3023.00,      1.00,     -9.00,    270.00,     40.00\n"
                                   "  250.00,  10363.00,    -50.00,    -60.00,    270.00,    120.00\n%END%")
    pr = sa.parse_sharp(high)
    arr, st = sa.profiles_to_arrays([pr], sa.load_airports(), pr["time"], pr["time"])
    assert st["levels"] == 5 and st["levels_above_700_hpa_left_out"] == 2
    assert arr["pressure_pa"].min() == pytest.approx(70000.0)


def test_no_report_younger_than_48_hours_is_asked_for(tmp_path, monkeypatch):
    """An analysis 48.5 hours old reads reports to an hour after it: 47.5 hours old."""
    asked = []
    monkeypatch.setattr(sa, "_get", lambda url, timeout=30.0: asked.append(url) or "")
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    with pytest.raises(RefusedInputError, match="47.5 hours old"):
        sa.fetch_window(now - timedelta(hours=48.5), 15.0, tmp_path, now=now)
    assert not asked and not any(tmp_path.iterdir())
    sa.fetch_window(now - timedelta(hours=48.5), 15.0, tmp_path, pad_min=20.0, now=now)
    sa.fetch_window(now - timedelta(hours=49), 15.0, tmp_path, now=now)
    assert asked


def test_a_level_is_placed_by_pressure(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    pytest.importorskip("cupy")
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import start_log_pressure

    p = np.array([[95000.0, 70000.0, 30000.0]])
    t, qv = np.array([[295.0, 280.0, 230.0]]), np.array([[0.015, 0.004, 0.0001]])
    with netCDF4.Dataset(tmp_path / "init.nc", "w") as ds:
        for name, n in (("Time", 1), ("nCells", 1), ("nVertLevels", 3)):
            ds.createDimension(name, n)
        for name, v in (("theta", t * (1e5 / p) ** (287.0 / 1004.5)), ("qv", qv), ("rho", p / (287.0 * t * (1.0 + qv * 461.6 / 287.0)))):
            ds.createVariable(name, "f8", ("Time", "nCells", "nVertLevels"))[0] = v
    np.testing.assert_allclose(np.exp(start_log_pressure(tmp_path / "init.nc")), p, rtol=1e-6)
