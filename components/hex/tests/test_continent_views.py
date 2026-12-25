"""A whole-globe run draws a close-up of every inhabited continent, each over the land it names."""

import math

from woof.hex import products_door

#: A city well inside each continent, and the view that must hold it.
INSIDE = {
    "north-america": (39.10, -94.58),    # Kansas City
    "europe": (48.86, 2.35),             # Paris
    "south-america": (-23.55, -46.63),   # Sao Paulo
    "africa": (-1.29, 36.82),            # Nairobi
    "asia": (28.61, 77.21),              # New Delhi
    "australia": (-33.87, 151.21),       # Sydney
}


def _holds(spec: str, lat: float, lon: float) -> bool:
    clat, clon, width_km, height_km = (float(v) for v in spec.removeprefix("region:").split(","))
    north_km = (lat - clat) * 111.32
    east_km = ((lon - clon + 180.0) % 360.0 - 180.0) * 111.32 * math.cos(math.radians(lat))
    return abs(north_km) <= height_km / 2 and abs(east_km) <= width_km / 2


def test_every_inhabited_continent_has_a_close_up():
    assert set(products_door.DEFAULT_REGIONS) == set(INSIDE)


def test_each_close_up_holds_its_continent_and_its_sounding_city():
    for view, (lat, lon) in INSIDE.items():
        assert _holds(products_door.DEFAULT_REGIONS[view], lat, lon), view
    for name, lat, lon in products_door.GLOBAL_POINTS:
        assert any(_holds(spec, lat, lon) for spec in products_door.DEFAULT_REGIONS.values()), name
