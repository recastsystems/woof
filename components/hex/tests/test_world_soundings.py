"""The soundings of a whole globe are spread over the continents (products_door.GLOBAL_POINTS)."""

from woof.hex import products_door as door
from woof.hex.products_door import great_circle_km


def test_a_globe_draws_one_or_two_soundings_a_continent():
    names = [name for name, _, _ in door.GLOBAL_POINTS]
    assert names == ["Oklahoma City", "Sao Paulo", "London", "Nairobi", "New Delhi", "Tokyo", "Sydney"]
    assert door.DEFAULT_GLOBAL_POINT_COUNT == len(names)
    # No two within 1,000 km of each other: three Plains cities two grid cells apart was the breakage.
    points = door.GLOBAL_POINTS
    closest = min(great_circle_km(a[1], a[2], b[1], b[2]) for i, a in enumerate(points) for b in points[i + 1:])
    assert closest > 1000.0
    # The Southern Hemisphere and the tropics have a sounding.
    assert sum(lat < 0 for _, lat, _ in points) >= 3
    assert any(abs(lat) < 23.5 for _, lat, _ in points)
