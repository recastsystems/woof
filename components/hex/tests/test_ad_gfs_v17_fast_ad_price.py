"""The gfs_v17 derivative door's card price under WOOF_GFS_V17_ANALYTICAL_AD=1 (the fast adjoint): CPU only.

The breakage this guards: on the rented machine (2 Dec 2026) the door priced 60 km, 2 steps of adjoint-test with the
switch at 87,562 MiB, admitted it on a 96 GB card (97,887 MiB, 97,252 MiB free), and the run ran out of card memory
at a 97,095 MiB peak after 1,217 s. The 120 km run on the same path peaked at 29,899 MiB.
"""
from __future__ import annotations

from woof.hex.ad import gfs_v17_door as g

KM60 = (163_842, 491_520, 55)     # x1.163842: cells, edges, levels
KM120 = (40_962, 122_880, 55)     # x1.40962
CARD96_TOTAL, CARD96_FREE = 97_887, 97_252
CARD32_TOTAL, CARD32_FREE = 32_607, 32_149
ON = {"WOOF_GFS_V17_ANALYTICAL_AD": "1"}


def price(mesh, steps, total, free, env, chunk=2048):
    cells, edges, levels = mesh
    plan = g.plan_card(cells, edges, levels, free, chunk, None, tangent=True)
    record = g.fast_record_mib(cells, levels, steps, plan["chunk_cols"], total, free, env)
    return plan["need_mib"], record


def test_switch_unset_leaves_the_price_as_it_was():
    for mesh in (KM60, KM120):
        for env in ({}, {"WOOF_GFS_V17_ANALYTICAL_AD": "0"}, {"WOOF_GFS_V17_ANALYTICAL_AD": ""}):
            base, record = price(mesh, 2, CARD96_TOTAL, CARD96_FREE, env)
            assert record == 0
    assert price(KM60, 2, CARD96_TOTAL, CARD96_FREE, {})[0] == g.need_card_mib(*KM60, 2048, False, True)
    # the price the box run printed (0.7.8, before the derivative kernels' thread stacks were priced)
    assert g.need_card_mib(*KM60, 2048, False, False, reverse=False) == 87_562
    assert g.fast_ad_refusal("adjoint-test", "x1.163842", 0, 87_562, 0, CARD96_TOTAL) is None


def test_60km_two_steps_with_the_switch_is_refused_by_name_on_a_96gb_card():
    base, record = price(KM60, 2, CARD96_TOTAL, CARD96_FREE, ON)
    need = base + record
    assert need > 97_095                     # the measured out-of-memory peak
    assert need >= 136_673                   # the builder's measured reverse peak on a 179 GiB card
    msg = g.fast_ad_refusal("adjoint-test", "x1.163842", 3, need, record, CARD96_TOTAL)
    assert msg is not None
    assert f"{need:,} MiB" in msg and f"{CARD96_TOTAL:,} MiB" in msg
    assert "WOOF_GFS_V17_ANALYTICAL_AD" in msg and "Nothing ran" in msg


def test_120km_two_steps_with_the_switch_is_admitted_on_a_96gb_card():
    base, record = price(KM120, 2, CARD96_TOTAL, CARD96_FREE, ON)
    need = base + record
    assert record > 0
    assert 29_899 <= need <= CARD96_FREE     # above the measured peak, inside the card
    assert g.fast_ad_refusal("adjoint-test", "x1.40962", 0, need, record, CARD96_TOTAL) is None


def test_120km_on_a_32gb_card_keeps_the_copy_on_the_host_as_the_window_does():
    base, record = price(KM120, 2, CARD32_TOTAL, CARD32_FREE, ON)
    assert record == 0                       # under 60 GiB the window keeps the copy on the host
    assert base <= CARD32_FREE


def test_the_switches_that_keep_the_copy_on_the_host_drop_it_from_the_price():
    for word in ("WOOF_GFS_V17_KEEP_AD_GPU", "WOOF_GFS_V17_FAST_CKPT"):
        assert price(KM60, 2, CARD96_TOTAL, CARD96_FREE, {**ON, word: "0"})[1] == 0


def test_longer_windows_stay_at_or_above_the_builders_measured_peaks():
    for steps, peak in ((18, 153_684), (60, 159_970)):
        base, record = price(KM60, steps, 183_359, 182_000, ON)
        assert base + record >= peak
