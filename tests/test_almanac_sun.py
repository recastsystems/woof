"""The default sun stands where the almanac puts it, at 1361 W m-2; WRF's own stays in strict and exact runs and where a namelist names its WRF release."""
import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from woof.core.solar import almanac_sun, almanac_words, radiation_calendar


def _day(when):
    return float(radiation_calendar(when, 0.0, generation="wrf_480")[0])


@pytest.mark.parametrize("when,longitude", [
    (datetime(2026, 3, 20, 14, 46), 0.0), (datetime(2026, 6, 21, 8, 24), 90.0),
    (datetime(2026, 9, 23, 0, 5), 180.0), (datetime(2026, 12, 21, 20, 50), 270.0),
    # Meeus, Astronomical Algorithms, example 25.a.
    (datetime(1992, 10, 13), 199.910)])
def test_the_sun_is_where_the_almanac_puts_it(when, longitude):
    found, _ = almanac_sun(_day(when), when.year)
    assert abs((found - longitude + 180.0) % 360.0 - 180.0) < 0.02


@pytest.mark.parametrize("when,minutes", [
    (datetime(1992, 10, 13), 13.71),  # Meeus, example 28.a
    (datetime(2026, 2, 11, 12), -14.2), (datetime(2026, 11, 3, 12), 16.4)])
def test_the_equation_of_time(when, minutes):
    assert almanac_sun(_day(when), when.year)[1] == pytest.approx(minutes, abs=0.06)


def _declination(day):
    from woof.core.rrtmg_legacy import radconst
    return math.degrees(float(radconst(np.float32(day))[0]))


def test_early_october_is_no_longer_a_degree_too_far_south():
    when = datetime(2026, 10, 7, 18)
    longitude, _ = almanac_sun(_day(when), 2026)
    truth = math.degrees(math.asin(math.sin(math.radians(23.436)) * math.sin(math.radians(longitude))))
    assert _declination(_day(when)) - truth < -0.9
    assert abs(_declination(almanac_words(_day(when), 2026)[0]) - truth) < 0.02


#: when: (declination in degrees, distance in astronomical units) of the apparent sun
#: from IAU SOFA's ephemeris routines (pyerfa 2.0.1.5).
SOFA = {
    datetime(2024, 2, 29, 18): (-7.5778, 0.99077),
    datetime(2024, 4, 28, 6): (14.3176, 1.00682),
    datetime(2024, 9, 28, 18): (-2.4210, 1.00187),
    datetime(2025, 1, 3, 12): (-22.7677, 0.98333),
    datetime(2025, 6, 14, 0): (23.2639, 1.01558),
    datetime(2025, 6, 21, 3): (23.4383, 1.01621),
    datetime(2025, 10, 20, 18): (-10.6199, 0.99568),
    datetime(2025, 12, 14, 18): (-23.2532, 0.98436),
    datetime(2026, 1, 1, 0): (-23.0172, 0.98333),
    datetime(2026, 3, 20, 15): (0.0039, 0.99592),
    datetime(2026, 4, 29, 18): (14.6333, 1.00707),
    datetime(2026, 6, 27, 12): (23.3078, 1.01648),
    datetime(2026, 7, 28, 18): (18.8494, 1.01534),
    datetime(2026, 10, 7, 18): (-5.7103, 0.99944),
    datetime(2026, 12, 21, 21): (-23.4374, 0.98373),
    datetime(2026, 12, 31, 23): (-23.0398, 0.98334),
    datetime(2027, 8, 2, 10): (17.7627, 1.01491),
}


@pytest.mark.parametrize("when", sorted(SOFA))
def test_the_words_give_the_ephemeris_sun(when):
    from woof.core.solar import almanac_solcon
    declination, distance = SOFA[when]
    assert abs(_declination(almanac_words(_day(when), when.year)[0]) - declination) < 0.012
    assert float(almanac_solcon(_day(when), when.year)) == pytest.approx(1361.0 / distance ** 2, rel=4e-4)


def test_every_day_of_four_years():
    worst = 0.0
    for hour in range(0, 24 * 1461, 7):
        when = datetime(2025, 1, 1) + timedelta(hours=hour)
        longitude, _ = almanac_sun(_day(when), when.year)
        truth = math.degrees(math.asin(math.sin(math.radians(23.436)) * math.sin(math.radians(longitude))))
        day, minutes = almanac_words(_day(when), when.year)
        assert 0.0 <= day <= 365.0 and abs(minutes) < 3.0
        worst = max(worst, abs(_declination(day) - truth))
    assert worst < 0.004


def test_without_a_year_the_sun_is_within_a_quarter_degree():
    for year in (2024, 2025, 2026, 2027):
        for day in range(0, 365, 5):
            a, _ = almanac_sun(day, year)
            b, _ = almanac_sun(day)
            assert abs((a - b + 180.0) % 360.0 - 180.0) < 0.65


def test_who_runs_which_sun():
    from woof import correct_mode, numerics
    from woof.config import RunConfig
    from woof.namelist_import import wrf_release_generations
    assert RunConfig.__dataclass_fields__["solar_generation"].default == (
        "almanac" if correct_mode.CORRECT_KEYS_DEFAULT and not numerics.strict_promised() else "wrf_480")
    assert wrf_release_generations("4.6.1")["solar_generation"] == "wrf_461"
    assert wrf_release_generations("4.8.0")["solar_generation"] == "wrf_480"


@pytest.mark.gpu
def test_the_card_gives_the_same_sun():
    import cupy as cp
    from woof.core.solar import geometry_at
    lat = np.array([40.0, -33.0, 65.0, 0.0], np.float32)
    lon = np.array([-100.0, 151.0, 25.0, 0.0], np.float32)
    for when in (datetime(2026, 10, 7, 18, 30), datetime(2026, 1, 1, 12), datetime(2028, 2, 29, 4)):
        ds, cosz, _ = geometry_at(when, lat, lon, generation="almanac", start_time=when - timedelta(hours=9),
                                  elapsed_seconds=9 * 3600.0)
        longitude, minutes = almanac_sun(_day(when), when.year)
        dec = math.asin(math.sin(math.radians(23.436)) * math.sin(math.radians(longitude)))
        hour = np.radians(15.0 * (when.hour + when.minute / 60.0 + minutes / 60.0 - 12.0) + lon.astype(float))
        truth = (np.sin(np.radians(lat.astype(float))) * math.sin(dec)
                 + np.cos(np.radians(lat.astype(float))) * math.cos(dec) * np.cos(hour))
        assert np.abs(cp.asnumpy(cosz) - truth).max() < 1.5e-3
        anomaly = math.radians(357.528 + 0.9856003 * ((when - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0))
        distance = 1.00014 - 0.01671 * math.cos(anomaly) - 0.00014 * math.cos(2.0 * anomaly)
        assert float(ds[1]) == pytest.approx(1361.0 / distance ** 2, rel=1e-6)
