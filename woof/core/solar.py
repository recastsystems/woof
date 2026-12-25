"""Where the sun is, and how strong: the almanac's sun, or WRF's.

``almanac`` (the default outside strict runs) is the low-precision formula of
the Astronomical Almanac: declination within 0.01 degree and equation of time
within 0.05 minute from 1950 to 2050, with a total irradiance of 1361 W m-2 at
one astronomical unit (Kopp and Lean 2011) over the square of the almanac's
own distance.  WRF's ``radconst`` moves the
sun along a circular orbit from a fixed 22 March: its declination is up to
1.1 degrees off (too far south in early October by 1.0, which takes about
1.5 % off noon sunlight at 40 N), and its 1370 W m-2 is 0.7 % too strong.
``wrf_480`` and ``wrf_461`` keep WRF's words for strict and imported runs.
"""
import math

import numpy as np

SOLAR_GENERATIONS = {
    'wrf_461': {'phase_days': 1.0, 'sin_two_coefficient': 0.04089,
                'source': 'WRF v4.6.1 calc_coszen',
                'algorithm': 'wrf-v4.6.1-solar-eot-v1'},
    'wrf_480': {'phase_days': 0.5, 'sin_two_coefficient': 0.040849,
                'source': 'WRF v4.8.0 calc_coszen',
                'algorithm': 'wrf-v4.8.0-solar-eot-v1'},
    'almanac': {'phase_days': 0.5, 'sin_two_coefficient': 0.040849,
                'source': 'Astronomical Almanac, low-precision formulas for the Sun',
                'algorithm': 'almanac-sun-tsi1361-v1'},
}
DEFAULT_SOLAR_GENERATION = 'wrf_480'
#: Total solar irradiance at one astronomical unit, W m-2 (Kopp and Lean
#: 2011, doi:10.1029/2010GL045777).
ALMANAC_SOLAR_CONSTANT = 1361.0
#: The obliquity WRF's radconst holds (OBECL), degrees.
_WRF_TILT = 23.5


def solar_generation(value=DEFAULT_SOLAR_GENERATION):
    if value not in SOLAR_GENERATIONS:
        raise ValueError(f'solar_generation={value!r} must be almanac, wrf_480 or wrf_461; '
                         'an unknown phase would change COSZEN and surface shortwave')
    return SOLAR_GENERATIONS[value]


def wrf_frame_words(generation):
    """Whether the calendar words are WRF 4.8's frame words."""
    solar_generation(generation)
    return generation != 'wrf_461'


def _almanac_days(julian, year=None):
    """Days since J2000.0 of WRF's day of the year (0.0 = 1 January 00 UTC)."""
    if year is None:
        return float(julian) + 8766.39 - 0.5
    year = int(year)
    before = 365 * (year - 2000) + (year - 1997) // 4 - (year - 2001) // 100 + (year - 2001) // 400
    return float(julian) + before - 0.5


def _almanac_position(julian, year=None):
    """``(ecliptic longitude, tilt, mean longitude)`` of the almanac's sun, degrees."""
    days = _almanac_days(julian, year)
    mean = 280.460 + 0.9856474 * days
    anomaly = math.radians(357.528 + 0.9856003 * days)
    longitude = mean + 1.915 * math.sin(anomaly) + 0.020 * math.sin(2.0 * anomaly)
    return longitude, 23.439 - 4.0e-7 * days, mean


def almanac_sun(julian, year=None):
    """``(ecliptic longitude in degrees, equation of time in minutes)``.

    ``julian`` is WRF's day of the year (0.0 = 1 January 00 UTC).  Without a
    ``year`` the middle of a leap cycle stands in, which moves the sun by up
    to 0.2 degree near the equinoxes.
    """
    longitude, tilt, mean = _almanac_position(julian, year)
    lam, tilt = math.radians(longitude), math.radians(tilt)
    ascension = math.degrees(math.atan2(math.cos(tilt) * math.sin(lam), math.cos(lam)))
    return longitude % 360.0, 4.0 * ((mean - ascension + 180.0) % 360.0 - 180.0)


def almanac_solcon(julian, year=None):
    """Sunlight at the top of the air facing the sun, W m-2: 1361 over R squared.

    R is the almanac's distance in astronomical units, good to 0.0003.  WRF's
    eccentricity series read on the substitute day of :func:`almanac_words`
    was up to 2 W m-2 off, late April and late October.
    """
    anomaly = math.radians(357.528 + 0.9856003 * _almanac_days(julian, year))
    distance = 1.00014 - 0.01671 * math.cos(anomaly) - 0.00014 * math.cos(2.0 * anomaly)
    return np.float32(ALMANAC_SOLAR_CONSTANT / (distance * distance))


def almanac_words(julian, year=None):
    """``(julian, minutes)`` that make WRF's formulas give the almanac's sun.

    The day is the one on which WRF's circular orbit, with its tilt of 23.5
    degrees, has the almanac's declination.  It differs from the calendar's by
    at most two days, and by up to five within a week of a solstice, where the
    declination hardly moves.  The minutes, added to XTIME, replace WRF's
    equation of time on that day with the almanac's.  Every kernel that holds
    ``radconst`` and ``calc_coszen`` stays as it is; the strength of the sun
    is :func:`almanac_solcon`, not the series on that day.
    """
    longitude, tilt, _ = _almanac_position(julian, year)
    _, minutes = almanac_sun(julian, year)
    lam = math.radians(longitude)
    wrf = math.asin(math.sin(math.radians(tilt)) * math.sin(lam)
                    / math.sin(math.radians(_WRF_TILT)))
    if math.cos(lam) < 0.0:
        wrf = math.pi - wrf
    day = 80.0 + (math.degrees(wrf) % 360.0) * 365.0 / 360.0
    if day >= 365.0:
        day -= 365.0
    angle = 2.0 * math.pi * (day - 0.5) / 365.0
    wrf_minutes = 229.18 * (
        0.000075 + 0.001868 * math.cos(angle) - 0.032077 * math.sin(angle)
        - 0.014615 * math.cos(2.0 * angle) - 0.040849 * math.sin(2.0 * angle))
    return np.float32(day), np.float32(minutes - wrf_minutes)


def radiation_calendar(start_time, elapsed_seconds, *,
                       generation=DEFAULT_SOLAR_GENERATION):
    """``(julian, xtime, gmt)`` float32 at ``start_time + elapsed_seconds``.

    ``wrf_480`` forms them as WRF's frame does
    (woof.core.wrf_radiation_clock.wrf_calendar_scalars:
    ``REAL(dayOfYear_r8) - 1.0``, ``REAL(days)*24.*60. + REAL(seconds)/60.``,
    and GMT from the start hour), the words the radiation driver receives.
    The earlier statements rounded the day fraction once, as
    ``REAL(day)``; on days whose JULIAN and JULIAN+1 sit in different
    binades (day 0, 1, 3, 7, 15, 31, 63, 127 and 255) that word differs
    from WRF's in about half of the calls, and DECLIN, the equation of
    time, COSZEN and HRANG follow it (tools/wrf480_solar_replay).
    ``wrf_461`` keeps those statements, so the earlier generation stays
    byte-identical.
    """
    solar_generation(generation)
    if generation != 'wrf_461':
        from woof.core.wrf_radiation_clock import wrf_calendar_scalars
        return wrf_calendar_scalars(start_time, elapsed_seconds)
    from datetime import timedelta
    valid = start_time + timedelta(seconds=float(elapsed_seconds))
    hour = (valid.hour + valid.minute / 60.0 + valid.second / 3600.0
            + valid.microsecond / 3.6e9)
    julian = np.float32((int(valid.timetuple().tm_yday) - 1) + hour / 24.0)
    gmt = np.float32(start_time.hour + start_time.minute / 60.0
                     + start_time.second / 3600.0 + start_time.microsecond / 3.6e9)
    return julian, np.float32(float(elapsed_seconds) / 60.0), gmt


def solar_period_seconds(cfg, rounded_seconds):
    """The WRF solar midpoint reads requested RADT, separately from STEPRA."""
    if getattr(cfg, 'solar_generation', DEFAULT_SOLAR_GENERATION) == 'wrf_461':
        return float(rounded_seconds)
    from woof.config import effective_radt_minutes
    return float(effective_radt_minutes(cfg)) * 60.0


def solar_geometry_device(julian, xtime, gmt, latitude, longitude, *,
                          generation=DEFAULT_SOLAR_GENERATION, declination=None,
                          year=None):
    """DECLIN/SOLCON, COSZEN and HRANG with WRF REAL(4) operation order.

    ``almanac`` runs the same kernel on the words of :func:`almanac_words`;
    ``year`` is the year ``julian`` belongs to.
    """
    import cupy as cp
    from woof.core.kernels import load_module
    from woof.core.rrtmg_legacy import _DEGRAD, _DPD
    solar_generation(generation)
    if generation == 'almanac':
        sunlight = almanac_solcon(julian, year)
        julian, minutes = almanac_words(julian, year)
        xtime = np.float32(np.float32(xtime) + minutes)
        declination = None
    lat = cp.ascontiguousarray(cp.asarray(latitude, dtype=cp.float32))
    lon = cp.ascontiguousarray(cp.asarray(longitude, dtype=cp.float32))
    if lat.shape != lon.shape:
        raise ValueError('radiation latitude/longitude shapes must match')
    scalars = np.asarray([julian, xtime, gmt], np.float32)
    if not np.isfinite(scalars).all():
        raise ValueError('solar calendar scalars must be finite')
    module = load_module('rrtmg_legacy_solar')
    ds = cp.empty(2, cp.float32)
    coszen = cp.empty_like(lat)
    hrang = cp.empty_like(lat)
    from woof.wrf_exact import ENABLED as exact
    if declination is None and exact:
        # Strict: WRF's scalar ASIN takes the qualified host C library's
        # binary32 rounding (woof.static.rust_bridge.scalar_reference_asin_f32),
        # as the wrf_461 route (rrtmg_legacy.solar_geometry_device) always
        # has.  Named breakage: the device transcription is glibc 2.43's
        # correctly rounded asinf, and a referee wrf.exe on glibc 2.39 rounds
        # DECLIN one ulp apart on some calls (A071 on WRF 4.8.0, 2024-05-21
        # 21Z, the step-169 radiation call; WRF-480 assembly gate).
        from woof.static.rust_bridge import scalar_reference_asin_f32
        argument = cp.empty(1, cp.float32)
        module.get_function('rls_radconst_with_argument')((1,), (1,),
            (scalars[0], _DEGRAD, _DPD, ds, argument))
        ds[0] = np.float32(scalar_reference_asin_f32(cp.asnumpy(argument))[0])
    else:
        module.get_function('rls_radconst')((1,), (1,),
            (scalars[0], _DEGRAD, _DPD, ds))
    if declination is not None:
        ds[0] = np.float32(declination)
    if generation == 'almanac':
        ds[1:].fill(sunlight)
    if lat.size:
        module.get_function('rls_calc_coszen_hrang')(((lat.size+255)//256,), (256,),
            (np.int64(lat.size), lat, lon, *scalars, _DEGRAD,
             np.int32(generation != 'wrf_461'), ds, coszen, hrang))
    return ds, coszen, hrang


def geometry_at(valid_time, latitude, longitude, *, hour_offset_seconds=0.,
                generation=DEFAULT_SOLAR_GENERATION, start_time=None,
                elapsed_seconds=0.):
    """Use the delivered call calendar; shift only XTIME for the midpoint."""
    if not np.isfinite(hour_offset_seconds):
        raise ValueError('hour_offset_seconds must be finite')
    if start_time is None:
        start_time = valid_time
        elapsed_seconds = 0.
    if generation != 'wrf_461':
        # WRF's frame words: JULIAN at the call time, XTIME since the start,
        # GMT the start hour (radiation_calendar); then XTIME + RADT*0.5.
        julian = radiation_calendar(valid_time, 0.)[0]
        _, xtime, gmt = radiation_calendar(start_time, elapsed_seconds)
        xtime = np.float32(xtime + np.float32(hour_offset_seconds/60.))
        return solar_geometry_device(julian, xtime, gmt, latitude, longitude,
                                     generation=generation, year=valid_time.year)
    hour = (valid_time.hour + valid_time.minute/60. + valid_time.second/3600.
            + valid_time.microsecond/3.6e9)
    gmt = (start_time.hour + start_time.minute/60. + start_time.second/3600.
           + start_time.microsecond/3.6e9)
    # WRF adds separately rounded XTIME and RADT*0.5 in minute units.
    xtime = np.float32(np.float32(elapsed_seconds/60.) + np.float32(hour_offset_seconds/60.))
    return solar_geometry_device(valid_time.timetuple().tm_yday-1+hour/24.,
        xtime, gmt, latitude, longitude,
        generation=generation)
