"""The place a latitude and longitude is named by in a map title or a plan: a town, or a distance from one."""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path

TABLE = Path(__file__).with_name("data") / "places.v1.json"
EARTH_KM = 6371.229
#: A point this close to a town is that town; the largest one inside it gives the name.
HERE_KM = 25.0
#: Countries whose towns are named with their state or province.
BY_STATE = ("United States", "Canada", "Australia", "Brazil", "India", "China", "Russia", "Mexico")
_BEARINGS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")


@functools.lru_cache(maxsize=1)
def table() -> tuple[tuple, ...]:
    return tuple(tuple(row) for row in json.loads(TABLE.read_text(encoding="utf-8"))["places"])


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    a, b, c, d = map(math.radians, (lat1, lon1, lat2, lon2))
    h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


def _name(row: tuple) -> str:
    town, state, country = row[:3]
    where = state if country in BY_STATE and state and state != town else country
    return town if where == town else f"{town}, {where}"


def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> str:
    """The direction of point 2 from point 1, in words."""
    a, b, c, d = map(math.radians, (lat1, lon1, lat2, lon2))
    angle = math.degrees(math.atan2(math.sin(d - b) * math.cos(c),
                                    math.cos(a) * math.sin(c) - math.sin(a) * math.cos(c) * math.cos(d - b)))
    return _BEARINGS[int(round((angle % 360) / 45)) % 8]


def name_of(lat: float, lon: float) -> str:
    """``Oklahoma City, Oklahoma``; ``60 km west of Dodge City, Kansas``; far from any town, the distance from the
    nearest large one."""
    lon = (float(lon) + 180.0) % 360.0 - 180.0
    if abs(lat) >= 89.5:
        return "the North Pole" if lat > 0 else "the South Pole"
    rows = [(distance_km(lat, lon, row[3], row[4]), row) for row in table()]
    here = [item for item in rows if item[0] <= HERE_KM]
    if here:
        return _name(max(here, key=lambda item: item[1][5])[1])
    # Farther out a larger town names the place better than the nearest hamlet: distance against size.
    far, row = min(rows, key=lambda item: item[0] / max(1.0, math.log10(max(item[1][5], 10)) - 2.0))
    step = 10 if far < 300 else 50 if far < 1000 else 100
    return f"{round(far / step) * step:,.0f} km {bearing(row[3], row[4], lat, lon)} of {_name(row)}"


#: A map headline names a town this close to its centre; farther, the country the nearest town is in.
NEAR_KM = 150.0
#: Farther than this from any town a headline gives the latitude and longitude.
COUNTRY_KM = 600.0


def short_name(lat: float, lon: float) -> str:
    """A map headline's place, in few words: ``Oklahoma City``; ``near Dodge City`` within :data:`NEAR_KM`; farther,
    the country of the nearest town (``Germany``); far from any, ``25N 60W``."""
    lon = (float(lon) + 180.0) % 360.0 - 180.0
    if abs(lat) >= 89.5:
        return "North Pole" if lat > 0 else "South Pole"
    rows = [(distance_km(lat, lon, row[3], row[4]), row) for row in table()]
    here = [item for item in rows if item[0] <= HERE_KM]
    if here:
        return max(here, key=lambda item: item[1][5])[1][0]
    far, row = min(rows, key=lambda item: item[0] / max(1.0, math.log10(max(item[1][5], 10)) - 2.0))
    if far <= NEAR_KM:
        return f"near {row[0]}"
    nearest, closest = min(rows, key=lambda item: item[0])
    return closest[2] if nearest <= COUNTRY_KM else coordinates(lat, lon)


def coordinates(lat: float, lon: float) -> str:
    """``35.5N 97.5W``"""
    lon = (float(lon) + 180.0) % 360.0 - 180.0
    return f"{abs(lat):.4g}{'N' if lat >= 0 else 'S'} {abs(lon):.4g}{'E' if lon >= 0 else 'W'}"


__all__ = ["bearing", "coordinates", "distance_km", "name_of", "short_name"]
