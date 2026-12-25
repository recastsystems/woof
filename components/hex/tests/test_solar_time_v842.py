"""RP9: the default suites' sun keeps true solar time; exact mode keeps MPAS's mean solar time word for word."""
import datetime
import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import rrtmg_sw_v842 as sw
from woof.hex.mpasphys.driver_v842 import resolve_namelist


def almanac_minutes(day):
    """The equation of time from the sun's orbit (Meeus, Astronomical Algorithms, low accuracy; about 2 s)."""
    n = (day - datetime.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    mean, anomaly = math.radians(280.460 + 0.9856474 * n), math.radians(357.528 + 0.9856003 * n)
    longitude = mean + math.radians(1.915 * math.sin(anomaly) + 0.020 * math.sin(2 * anomaly))
    tilt = math.radians(23.439 - 4e-7 * n)
    ascension = math.atan2(math.cos(tilt) * math.sin(longitude), math.cos(longitude))
    return math.degrees((mean - ascension + math.pi) % (2 * math.pi) - math.pi) * 4.0


def noon_error(day, corrections):
    """Minutes by which the kernel's hour angle is zero away from the almanac's solar noon at Greenwich."""
    julian = np.float32(day.timetuple().tm_yday - 1 + day.hour / 24.0)
    gmt = np.float32(day.hour)
    ahead = (float(sw.solar_clock(gmt, julian, corrections)) - float(gmt)) * 60.0
    return ahead - almanac_minutes(day)


@pytest.mark.parametrize("month,day,late", [(11, 3, 16.4), (2, 11, -14.2), (5, 14, 3.7), (7, 26, -6.5)])
def test_the_default_sun_is_within_a_minute_of_the_almanac(month, day, late):
    when = datetime.datetime(2026, month, day, 12)
    assert abs(noon_error(when, ("RP9",))) < 1.0
    # What the run did before, and what exact mode keeps: MPAS's sun is late by the whole equation of time.
    assert noon_error(when, ()) == pytest.approx(-late, abs=0.3)


def test_every_day_of_the_year():
    days = [datetime.datetime(2026, 1, 1, 12) + datetime.timedelta(days=k) for k in range(365)]
    assert max(abs(noon_error(d, ("RP9",))) for d in days) < 1.0


def test_exact_mode_hands_the_kernel_mpas_own_word():
    gmt = np.float32(18.0)
    assert sw.solar_clock(gmt, np.float32(306.5), ()) is gmt


@pytest.mark.parametrize("suite", ["convection_permitting", "mesoscale_reference"])
def test_the_clock_reaches_the_shortwave_controls(suite):
    text = f"&physics\nconfig_physics_suite='{suite}'\n/"
    correct = resolve_namelist(text, physics_mode="correct", default_backend="hex-cuda")
    exact = resolve_namelist(text, physics_mode="exact", default_backend="hex-cuda")
    assert "RP9" in correct.corrections and "RP9" not in exact.corrections

    class Provider(dict):
        rrtmg_sw_v842_resources = SimpleNamespace(driver_controls=lambda options, **k: {"o3input": 2})
        native = SimpleNamespace(get_table=lambda name: (np.array({"mpas_atmphys_manager.curr_julday": np.float32(306.5),
            "mpas_atmphys_manager.gmt": np.float32(12.0), "mpas_atmphys_manager.julday": np.int32(307),
            "mpas_atmphys_manager.year": np.int32(2026)}[name]), ()))
        session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nVertLevels": 3, "nCellsSolve": 2}))

    def clock(config):
        level = np.zeros((4, 2), np.float32)
        names = ("pres_hyd_p", "t_p", "dz_p", "pi_p", "qvrad_p", "qcrad_p", "qirad_p", "qsrad_p", "pres2_hyd_p", "t2_p")
        provider = Provider(prepared={n: level for n in names}, diag_physics={n: level for n in
            ("cldfrac", "re_cloud", "re_ice", "re_snow")}, constants={"degrad": .01745, "dpd": .98},
            scalar_state={"dt_radtsw": 1800., "has_reqc": 0, "has_reqi": 0, "has_reqs": 0})
        provider.values = provider
        call = SimpleNamespace(options=dict(config.options), time_seconds=0.0, corrections=config.corrections)
        return sw.bind_native_pools(provider, call)["radiation_sw_input"]["controls"]["gmt"]

    assert clock(exact) == np.float32(12.0)
    assert clock(correct) == pytest.approx(12.0 + 16.4 / 60.0, abs=0.02)


def test_a_suite_with_its_own_solar_time_does_not_get_it_twice():
    """NOAA's RRFS radiation already adds the equation of time in its kernel (rrfs.radiation_rrfs)."""
    from woof.hex.mpasphys.rrfs import radiation_rrfs
    assert "rrfs_eot(julian)" in radiation_rrfs.CUDA_SOURCE
    assert "RP9" not in getattr(radiation_rrfs, "CORRECTIONS", ())
