"""The almanac's sun for correct mode: where it stands and how strong it is.

MPAS's ``radconst`` (mpas_atmphys_driver_radiation_sw.F, WRF's own) moves the sun along a circular orbit from a fixed
22 March.  Its declination is up to 1.2 degrees off, 1.0 to 1.2 too far south from late September to mid October, and
its 1370 W m-2 is 0.7 % above the sun's measured 1361 (Kopp and Lean 2011, doi:10.1029/2010GL045777).  This is the
low-precision formula of the Astronomical Almanac, as WOOF-ArWen's default sun has it (woof.core.solar): within 0.005
degree, 0.05 minute of time and 0.25 W m-2 of the IAU SOFA ephemeris on every day of 2024 to 2027.
"""
from __future__ import annotations

import math

#: Sunlight at one astronomical unit, W m-2.
SOLAR_CONSTANT = 1361.0


def sun(julian: float, year: int) -> tuple[float, float, float]:
    """``(declination in radians, equation of time in minutes, W m-2 at the top of the air facing the sun)``.

    ``julian`` is MPAS's ``curr_julday``: days since 1 January 00 UTC of ``year``."""
    year = int(year)
    leap_days = (year - 1997) // 4 - (year - 2001) // 100 + (year - 2001) // 400
    days = float(julian) + 365 * (year - 2000) + leap_days - 0.5
    mean = 280.460 + 0.9856474 * days
    anomaly = math.radians(357.528 + 0.9856003 * days)
    longitude = math.radians(mean + 1.915 * math.sin(anomaly) + 0.020 * math.sin(2.0 * anomaly))
    tilt = math.radians(23.439 - 4.0e-7 * days)
    ascension = math.degrees(math.atan2(math.cos(tilt) * math.sin(longitude), math.cos(longitude)))
    distance = 1.00014 - 0.01671 * math.cos(anomaly) - 0.00014 * math.cos(2.0 * anomaly)
    return (math.asin(math.sin(tilt) * math.sin(longitude)), 4.0 * ((mean - ascension + 180.0) % 360.0 - 180.0),
            SOLAR_CONSTANT / (distance * distance))
