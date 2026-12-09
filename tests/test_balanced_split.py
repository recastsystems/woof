"""A split axis is cut so every rank computes the same width, halo included.

CPU-hermetic geometry.  Breakages these catch: an inner rank (two halos)
left wider than the end ranks (one halo), so every step waits on it; a
balanced cut that drops or doubles a column; the cut changing where it was
already balanced (one or two ranks, a periodic axis), which would move the
existing 2-rank and periodic plans for nothing.
"""
from __future__ import annotations

import pytest

from tilestream import multigpu as mg
from tilestream import spec as tspec


def _windows(specs, axis):
    return [s.cnx if axis == "x" else s.cny for s in specs]


def test_four_ranks_on_a_specified_axis_compute_equal_windows():
    specs = mg.plan_split(1129, 799, 26, gx=4, gy=1, periodic=False)
    tspec.validate_plan(specs, 799, 1129)
    assert _windows(specs, "x") == [321, 321, 321, 322]
    assert [s.interior_nx for s in specs] == [295, 269, 269, 296]
    even = [(t * 1129) // 4 for t in range(4)] + [1129]
    assert [w + h for w, h in zip(
        [even[k + 1] - even[k] for k in range(4)], (26, 52, 52, 26))] == [308, 334, 334, 309]


@pytest.mark.parametrize("count", [3, 4, 5, 8])
def test_windows_differ_by_at_most_one_and_cover_the_axis(count):
    specs = mg.plan_split(200, 160 * count, 14, gx=1, gy=count, periodic=False)
    tspec.validate_plan(specs, 160 * count, 200)
    windows = _windows(specs, "y")
    assert max(windows) - min(windows) <= 1
    assert sum(s.interior_ny for s in specs) == 160 * count


@pytest.mark.parametrize("kwargs", [dict(gx=2, gy=1, periodic=False),
                                    dict(gx=4, gy=1, periodic=True),
                                    dict(gx=2, gy=2, periodic=False),
                                    dict(gx=1, gy=1, periodic=False)])
def test_already_balanced_plans_are_unchanged(kwargs):
    nx, ny, halo = 200, 160, 14
    specs = mg.plan_split(nx, ny, halo, **kwargs)
    gx, gy = kwargs["gx"], kwargs["gy"]
    xb = [(t * nx) // gx for t in range(gx)] + [nx]
    yb = [(t * ny) // gy for t in range(gy)] + [ny]
    assert [(s.i0, s.i1) for s in specs] == [(xb[tx], xb[tx + 1]) for _ in range(gy)
                                             for tx in range(gx)]
    assert [(s.j0, s.j1) for s in specs] == [(yb[ty], yb[ty + 1]) for ty in range(gy)
                                             for _ in range(gx)]


def test_an_axis_too_narrow_to_balance_keeps_the_even_cut():
    # 4 x 40 = 160 columns at halo 14: balanced inner interiors would be
    # (160 + 84) // 4 - 28 = 33 wide, which is fine; at halo 30 they would be
    # (160 + 180) // 4 - 60 = 25 < 31, so the even cut (40 each) stays.
    specs = mg.plan_split(160, 64, 30, gx=4, gy=1, periodic=False)
    assert [s.interior_nx for s in specs] == [40, 40, 40, 40]


def test_shares_still_override_the_balanced_cut():
    specs = mg.plan_split(400, 64, 14, gx=4, gy=1, periodic=False, shares=[1, 1, 1, 1])
    assert [s.interior_nx for s in specs] == [100, 100, 100, 100]
