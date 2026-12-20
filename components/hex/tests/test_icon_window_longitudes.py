"""A region's boundary window from a whole-sphere row starts at a longitude gdt101_remap plans (-180..180).

THE BREAKAGE IT PREVENTS (woof hex 0.7.7): a hex region from ICON west of Greenwich failed at its first boundary hour,
"gdt101_remap plan refused icon: target exceeds the regional, non-polar or memory envelope", on gpuwm 3.0.14 and 3.0.15:
the window kept the row's 0..360 longitudes. gdt101_remap (3.0.15 final8) planned "-108.25 32.25 0.25 0.25 83 59" and
refused "251.75 32.25 0.25 0.25 83 59", the same points.
"""
from __future__ import annotations

import pytest

from woof.hex.init_sources import windowed_target

ROW = "0 -90 0.25 0.25 1440 721"


def _start(grid: str) -> float:
    return float(grid.split()[0])


@pytest.mark.parametrize("window, first", [
    ((32.25, -108.25, 46.75, -87.75), -108.25),     # Kansas, signed longitudes
    ((32.25, 251.75, 46.75, 272.25), -108.25),      # Kansas as the door writes it (0..360): was 251.75
    ((-44.56, 100.70, -22.04, 132.30), 100.5),      # the record's Australian window: unchanged
    ((15.0, -170.0, 30.0, -150.0), -170.0),         # Hawaii
    ((50.0, 170.0, 60.0, 200.0), 170.0),            # across the date line from the east: may run past 180
    ((50.0, -190.0, 60.0, -160.0), 170.0),          # the same, asked from the west
])
def test_a_window_starts_between_minus_180_and_180(window, first):
    grid = windowed_target(ROW, window)
    assert -180.0 <= _start(grid) < 180.0
    assert _start(grid) == pytest.approx(first)


def test_the_kept_points_are_the_same_lattice_points():
    grid = windowed_target(ROW, (32.25, -108.25, 46.75, -87.75)).split()
    assert grid[2:4] == ["0.25", "0.25"] and grid[4:6] == ["83", "59"] and float(grid[1]) == 32.25
    assert (float(grid[0]) - 0.0) / 0.25 == int((float(grid[0]) - 0.0) / 0.25)


def test_a_regional_row_keeps_its_own_longitudes():
    assert windowed_target("250 30 0.25 0.25 100 80", (32.0, 255.0, 40.0, 265.0)).split()[0] == "255"
