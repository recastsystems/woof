"""The gfs_v17 price has no step at a completed shape, and an out-of-memory floor a completed run superseded is not a
point of its curve.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 plan check, 18 Dec 2026): on the WOOF-ArWen route gfs_v17:binary32 at 55
levels asked 31,600 MiB of one card at 163,842 columns (the 60 km shape that completed on a 32 GB card) and 35,163.7
MiB at 164,118 (a 60 km globe with a 1 x 1 degree 30 km box): 3,564 MiB more for 276 columns, because the completed
shape capped the ask only up to its own size and the curve above it still read the 0.7.5 out-of-memory floor (31,940
MiB) that 0.7.8's completed 24 h runs on that card class (28,306 MiB) superseded. The forecast door and the plan both
priced that way. The same step stood above the 120 km shape (13,112 MiB at 40,962 columns, 18,522 at 40,963) and the
30 km shape (87,997 MiB at 655,362, 88,853 at 655,363).
"""
from __future__ import annotations

import pytest

from woof.hex import card_fit, device_admission as A, mesh_point, numerics

MIB = A.MIB
KEY = "gfs_v17:binary32"
RTX5090 = A.KNOWN_CARDS["32gib-170sm"]
CLIFF = (160_000, 163_842, 164_118, 170_000, 184_939, 200_000)
IDLE_5090_FREE_MIB = 31_642.6


@pytest.fixture(autouse=True)
def _measured_rows_alone(monkeypatch):
    """The measured rows' own prices: gpuwm 3.0.18 reads the drag coordinate without the step-1 copy gpuwm 3.0.14 to
    3.0.17 make, which test_gfs_v17_step_one_copy_price.py prices."""
    monkeypatch.setattr("woof.hex.gfs_v17_drag_coordinate.installed_gpuwm", lambda: "3.0.18")


def ask(cells, suite=KEY, levels=55, numerics_mode="fast"):
    return A.arwen_suite_floor_bytes(cells, levels, suite, card=RTX5090, numerics=numerics_mode) / MIB


def measured_run_slope(suite=KEY, levels=55):
    """The steepest rise a column between completed one-card runs of ``suite`` at least a quarter apart, plus the
    margin: what the runs allow a price to climb."""
    runs = [p for p in A.ARWEN_ROUTE_RUN_PEAKS
            if p.suite == suite and p.levels == levels and p.ranks == 1 and not p.ngw and not p.lower_bound]
    slopes = [(b.peak_mib - a.peak_mib) / (b.cells - a.cells) for a in runs for b in runs
              if b.cells > a.cells and b.cells - a.cells >= 0.25 * b.cells]
    return max(slopes) * (1.0 + A.ROUTE_RUN_MARGIN)


def test_the_price_rises_smoothly_across_the_60_km_shape():
    prices = [ask(cells) for cells in CLIFF]
    assert prices == sorted(prices), list(zip(CLIFF, prices))
    sizes = A._anchor_sizes(55, KEY)
    for (c0, p0), (c1, p1) in zip(zip(CLIFF, prices), zip(CLIFF[1:], prices[1:])):
        slope = (p1 - p0) / (c1 - c0)
        if c0 >= 163_842:
            # above the 60 km shape no measured size until 655,362: never steeper than the runs allow
            assert slope <= measured_run_slope() + 1e-9, (c0, c1, slope)
        else:
            # under it, straight from the 120 km shape's ask to the 60 km shape's: never steeper than that
            lo = max(size for size in sizes if size <= c0)
            hi = min(size for size in sizes if size >= c1)
            assert slope <= (ask(hi) - ask(lo)) / (hi - lo) + 1e-9, (c0, c1, slope)
    # the step that was: 276 columns more than the shape that completed on a 32 GB card
    assert prices[2] - prices[1] <= measured_run_slope() * 276
    assert prices[2] == pytest.approx(31_631.7 - 2_723.0, abs=0.1) and prices[2] < IDLE_5090_FREE_MIB


@pytest.mark.parametrize("suite, levels", [(KEY, 55), ("gfs_v17", 127)])
def test_no_completed_shape_is_a_step(suite, levels):
    for size in A._anchor_sizes(levels, suite):
        for numerics_mode in ("fast", "strict") if suite == "gfs_v17" else ("fast",):
            below, at, above = (ask(size + d, suite, levels, numerics_mode) for d in (-1, 0, 1))
            assert below <= at <= above < at + 1.0, (suite, levels, size, numerics_mode, below, at, above)


def test_a_floor_a_completed_run_contradicts_is_not_a_point_of_the_curve():
    rows = [p for p in A.ARWEN_ROUTE_RUN_PEAKS if p.suite == KEY]
    floors = [p for p in rows if p.lower_bound]
    assert [p.peak_mib for p in A.superseded_floors(rows)] == [31_940.0] == [p.peak_mib for p in floors]
    assert all(not p.lower_bound for p in A.route_peak_rows("arwen", KEY))
    assert A.route_run_curve_mib(163_842, "arwen", 55, KEY) == 28_847.0   # the completed runs' largest there
    # A floor stands where no completed run on a card with no more memory held less: a 96 GB run says nothing of
    # what a 32 GB card can hold.
    from dataclasses import replace
    floor = floors[0]
    roomy = replace(floor, lower_bound=False, multiprocessors=188, peak_mib=28_847.0)
    assert A.superseded_floors([floor, roomy]) == ()
    tight = replace(floor, lower_bound=False, peak_mib=28_306.0)
    larger_floor = replace(floor, peak_mib=27_000.0)
    assert A.superseded_floors([floor, tight]) == (floor,)
    assert A.superseded_floors([larger_floor, tight]) == ()          # the run held more than the floor
    assert A.superseded_floors([floor, replace(tight, cells=100_000)]) == ()   # fewer columns: no word on this size


def test_the_measured_shapes_keep_their_asks():
    assert ask(40_962) == pytest.approx(13_112.0, abs=0.05)
    assert ask(163_842) == pytest.approx(31_600.0 - 2_723.0, abs=0.05)   # less the scratch woof.hex.physics_scratch leaves
    assert ask(655_362) == pytest.approx(87_997.0, abs=0.05)
    assert ask(163_842, "gfs_v17") == pytest.approx(47_558.8, abs=0.1)
    assert ask(40_962, "gfs_v17", 127) == pytest.approx(31_600.0, abs=0.05)
    assert round(ask(163_842, "gfs_v17", 127)) == 95_658


def test_a_superseded_floor_still_bounds_a_level_count_no_run_of_the_key_measured():
    """binary32 has runs at 55 levels only; at 127 levels its price is the 55-level curve scaled by levels. The runs
    that superseded the 0.7.5 floor were at 55 levels, so scaled to 127 the floor stands: the 60 km price stays over
    the 71,883 MiB a 2 h run of the tree before the 0.7.0 fold held there, with the margin (it was 81,127.6 before
    the fold of the superseded floor, and would have been 73,271.4 without this)."""
    at = ask(163_842, KEY, 127)
    assert at == pytest.approx(81_127.6, abs=0.1)
    assert at >= 71_883.0 * (1.0 + A.ROUTE_RUN_MARGIN)
    assert A.route_run_curve_mib(163_842, "arwen", 55, KEY, keep_superseded=True) == 31_940.0


def test_one_rank_on_its_card_is_priced_as_the_member_alone():
    for cells in CLIFF:
        one = A.arwen_shared_card_floor_bytes([cells], 55, KEY, card=RTX5090, numerics="fast") / MIB
        assert one == pytest.approx(ask(cells), abs=0.01)


def test_the_words_name_the_completed_shape_and_not_the_superseded_floor():
    words = A.arwen_suite_runs_words(164_118, 55, KEY)
    assert "ran out of memory" not in words and "31,940" not in words
    assert "straight from the 31,600.0 MiB the completed 163,842-column shape asks" in words
    assert "163,842 columns at 55 levels held 28,306 MiB" in words


def test_the_plan_asks_what_the_door_asks_and_the_smallest_30_km_region_fits_a_32_gb_card(monkeypatch):
    for name in ("GPUWM_FWD_SPEED", "WOOF_GFS_V17_FP32_POOL", "WOOF_HEX_GFS_V17_FAST_DEFAULT", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "_mode", "fast")
    card = mesh_point.resolve_card("32gb")
    for cells in CLIFF:
        fit = card_fit.predict(cells, card=card, levels=55, dt_seconds=180, hours=1, suite="gfs_v17")
        assert fit["required_free_mib"] == pytest.approx(ask(cells), abs=0.01), cells
    assert card_fit.predict(164_118, card=card, levels=55, dt_seconds=180, hours=1, suite="gfs_v17")["fits"]


def test_meshes_under_120_km_are_priced_by_their_cells():
    """A 240 km globe held 6,930 MiB (6 h, 21 Dec 2026); a 13,194-cell mesh was asked 120 km's 13,112 MiB and refused
    on a 10 GB card."""
    ask = {cells: A.arwen_suite_floor_bytes(cells, 55, KEY) / MIB for cells in (10_242, 13_194, 25_000, 40_962)}
    assert ask[10_242] < 8_000 and ask[13_194] < 9_000 < 10_240
    assert ask[10_242] < ask[13_194] < ask[25_000] < ask[40_962]
    assert abs(ask[40_962] - 13_112) <= 1
