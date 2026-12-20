"""A gfs_v17 run under strict numerics is priced with its binary64 radiation (device_admission.STRICT_RADIATION_ROWS).

THE BREAKAGE IT PREVENTS (woof hex 0.7.7): every 127-level gfs_v17 run the one-card price reads was made with default
numerics, whose radiation image is binary32 (13,664 B local frame at 127 levels).  Under --numerics strict the seam
builds it in binary64 (16,784 B, and every column array of the call twice as wide), about 3.5 GiB more at 120 km and
127 levels on an RTX 5090; the door still asked 31,643 MiB of a card with 32,149 MiB free and said the run fits.
"""
from __future__ import annotations

import pytest

from woof.hex import card_fit, device_admission as A, mesh_point, numerics

MIB = A.MIB
RTX5090 = A.KNOWN_CARDS["32gib-170sm"]
PRO6000 = A.KNOWN_CARDS["96gib-188sm"]
EMPTY_5090_FREE_MIB = 32_149.0


@pytest.fixture(autouse=True)
def _measured_rows_alone(monkeypatch):
    """The measured rows' own prices: gpuwm 3.0.18 reads the drag coordinate without the step-1 copy gpuwm 3.0.14 to
    3.0.17 make, which test_gfs_v17_step_one_copy_price.py prices."""
    monkeypatch.setattr("woof.hex.gfs_v17_drag_coordinate.installed_gpuwm", lambda: "3.0.18")


def test_strict_120km_l127_gfs_v17_no_longer_fits_an_empty_5090():
    fast = A.arwen_suite_floor_bytes(40_962, 127, "gfs_v17", card=RTX5090, numerics="fast") / MIB
    strict = A.arwen_suite_floor_bytes(40_962, 127, "gfs_v17", card=RTX5090, numerics="strict") / MIB
    assert fast == pytest.approx(31_600.0, abs=0.1)          # the completed default-numerics run, under an idle card
    assert fast <= EMPTY_5090_FREE_MIB < strict
    # the default run's lease peak plus the measured strict increment is under the strict price
    assert 29_116.0 + A.strict_numerics_extra_bytes(40_962, 127, "gfs_v17", card=RTX5090, numerics="strict") / MIB < strict


def test_the_increment_reproduces_its_measurements():
    """The row's two parts against the 70-SM RTX 5070 Ti probe (store delta and call high-water delta, binary64 less
    binary32, chunk 4096)."""
    row = A.STRICT_RADIATION_ROWS[0]
    threads = 70 * 1_536
    for levels, store_mib in ((127, 1_616.0 - 1_298.0), (55, 670.0 - 530.0)):
        assert row.frame_delta(levels) * threads / MIB == pytest.approx(store_mib, abs=4.0)  # the driver maps the store in 2 MiB pages
    for cells, levels, call_mib in ((20_000, 127, 2_012.8), (40_962, 127, 2_781.0), (65_536, 127, 3_681.5),
                                    (40_962, 55, 1_217.2), (65_536, 55, 1_611.5)):
        arena = (row.extra_bytes(cells, levels, threads) - row.frame_delta(levels) * threads) / MIB
        assert call_mib - 1.0 <= arena <= call_mib * 1.02, (cells, levels, arena, call_mib)
    # the seam calls the radiation on blocks of 65,536 columns: more columns hold no more
    assert row.extra_bytes(163_842, 127, threads) == row.extra_bytes(65_536, 127, threads)


@pytest.mark.parametrize("card", [RTX5090, PRO6000, A.KNOWN_CARDS["b200"], A.KNOWN_CARDS["h100-80gb"]])
@pytest.mark.parametrize("cells, levels", [(40_962, 55), (163_842, 55), (40_962, 127), (163_842, 127), (535_554, 127)])
def test_default_numerics_prices_are_unchanged(card, cells, levels):
    expected = {(40_962, 55): 20_002.4, (163_842, 55): 47_558.8, (40_962, 127): 31_600.0, (163_842, 127): 95_657.8,
                (535_554, 127): 288_139.3}[(cells, levels)]
    for key in ("gfs_v17", None):
        floor = A.arwen_suite_floor_bytes(cells, levels, "gfs_v17", card=card if key else None, numerics="fast")
        assert floor / MIB == pytest.approx(expected, abs=0.1)
    assert A.strict_numerics_extra_bytes(cells, levels, "gfs_v17", card=card, numerics="fast") == 0


def test_the_binary32_key_and_other_suites_take_no_increment():
    assert A.strict_numerics_extra_bytes(40_962, 127, "gfs_v17:binary32", numerics="strict") == 0
    assert A.strict_numerics_extra_bytes(40_962, 127, "tempo_edmf", numerics="strict") == 0
    plain = A.arwen_suite_floor_bytes(40_962, 55, "gfs_v17:binary32", card=RTX5090, numerics="strict")
    assert plain == A.arwen_suite_floor_bytes(40_962, 55, "gfs_v17:binary32", card=RTX5090, numerics="fast")


def test_each_rank_process_on_a_shared_card_carries_its_own_increment():
    one = A.arwen_shared_card_floor_bytes([40_962], 127, "gfs_v17", card=PRO6000, numerics="strict")
    two = A.arwen_shared_card_floor_bytes([20_481, 20_481], 127, "gfs_v17", card=PRO6000, numerics="strict")
    fast_two = A.arwen_shared_card_floor_bytes([20_481, 20_481], 127, "gfs_v17", card=PRO6000, numerics="fast")
    extra = A.strict_numerics_extra_bytes(20_481, 127, "gfs_v17", card=PRO6000, numerics="strict")
    assert two - fast_two == pytest.approx(2 * extra * (1 + A.ROUTE_RUN_MARGIN), abs=2)
    assert one > A.arwen_shared_card_floor_bytes([40_962], 127, "gfs_v17", card=PRO6000, numerics="fast")


def test_mesh_plan_reads_the_process_numerics(monkeypatch):
    card = mesh_point.resolve_card("rtx-5090")
    monkeypatch.setattr(numerics, "_mode", "fast")
    fast = card_fit.predict(40_962, card=card, levels=127, dt_seconds=720, hours=1, cards=1, suite="gfs_v17")
    monkeypatch.setattr(numerics, "_mode", "strict")
    strict = card_fit.predict(40_962, card=card, levels=127, dt_seconds=720, hours=1, cards=1, suite="gfs_v17")
    assert fast["required_free_mib"] <= EMPTY_5090_FREE_MIB < strict["required_free_mib"]


def test_the_completed_120km_l127_shape_is_admitted_on_an_idle_5090():
    """THE BREAKAGE IT PREVENTS (0.7.7 on an idle RTX 5090, 12 Dec 2026): 'needs 31,642.6 MiB free ... this card has
    31,642.6 MiB free of 32,149.8 MiB, short by 0.0 MiB' for the shape that completed on that card."""
    idle_free_mib = 31_642.5
    floor = A.arwen_suite_floor_bytes(40_962, 127, "gfs_v17", card=RTX5090, numerics="fast") / MIB
    assert 29_116.0 < floor < idle_free_mib


def test_the_strict_run_that_ran_out_of_memory_is_refused_at_its_margin():
    """The reproduction (published 0.7.7 + gpuwm 3.0.14, a development machine RTX 5090, GFS 2026-12-12 12Z, 120 km, 127 levels,
    --numerics strict, --memory-margin 0.05): admitted at 26,610.0 MiB predicted + 3,961.8 MiB margin with 31,642.6
    MiB free, then 'Out of memory allocating 582,643,712 bytes (allocated so far: 28,753,733,120 bytes)' at the
    3600 s radiation step, the card at 32,076 MiB."""
    free = 31_642.6
    for margin in (0.05, None):
        ask = A.arwen_suite_floor_bytes(40_962, 127, "gfs_v17", margin, card=RTX5090, numerics="strict") / MIB
        assert ask > free, (margin, ask)
        assert ask > 32_076.0, (margin, ask)
