# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 derivative doors' card price carries the Noah-MP adjoint, the derivative kernels' larger thread stacks
and what a seed lane holds (woof.hex.ad.gfs_v17_door NOAHMP_AD, THREAD_STACK and LANE_GRADIENTS).

THE BREAKAGE THIS PREVENTS (published 0.7.8 with gpuwm 3.0.16, ``param-grad --suite gfs_v17``, 240 km x1.10242,
55 levels, 1 step, physics chunks of 2,048 columns): the price, 20,512 MiB, had neither.  Held to 20,571 MiB free, the
door admitted the run and its reverse ran out of card memory in the Noah-MP adjoint; held to 23,515 MiB free it ran
(peak read 21,670 MiB).  On the free card, CuPy's pool in use plus all the card held outside the pool reached
22,212 MiB at a Noah-MP adjoint's launch.  adjoint-test held 22,823, 22,786 and 22,796 MiB with 1, 2 and 3 seed lanes
and 21,878 MiB in its tangent; the old lane allowance (4,849 MiB a lane) cost it its third lane on a 32 GB card."""
from __future__ import annotations

import inspect
import json
import math

import pytest

from woof.hex.ad import gfs_v17_door as g

KM240 = (10242, 30720, 55)
KM120 = (40962, 122880, 55)
KM60 = (163842, 491520, 55)


def test_the_noahmp_adjoint_term_is_gpuwms_own_shapes():
    """The tape and array sizes the price uses are the ones woof's twin allocates (a woof change fails here)."""
    noahmp = pytest.importorskip("woof.ad.gfsv17.noahmp")
    from woof.ad import kernels
    from woof.core import noahmp_gfs as fwd
    m = g.NOAHMP_AD
    sig = inspect.signature(noahmp.NoahmpGFSTwin.adjoint).parameters
    assert sig["max_nodes"].default == m["tape_nodes"]
    assert sig["chunk"].default == m["sweep_columns"]
    assert inspect.signature(noahmp.NoahmpGFSTwin._grid).parameters["threads"].default == m["block"]
    assert kernels._NODE_BYTES["float64"] == m["node_bytes"]
    layout = json.loads((fwd.KDIR / "noahmp_gfs_layout.json").read_text(encoding="utf-8"))
    real = [a for a in layout["drv_args"] if a["kind"] == "array" and a["ctype"] == "real_t"]
    extent = dict(fwd.STATE_FIELDS, albedo_direct_snow_ccpp=2, albedo_diffuse_snow_ccpp=2)   # the twin's own table
    words = sum((extent.get(a["name"]) or 1) if a["rank"] == 2 else 1 for a in real)
    assert all(extent.get(a["name"]) for a in real if a["rank"] == 2)
    assert words == m["column_words"]


def test_the_noahmp_adjoint_is_a_sweeps_tape_and_its_arrays():
    assert g.noahmp_adjoint_mib(1024) == pytest.approx(1024 + 187 * 8 * 11 * 1024 / 2**20)
    assert g.noahmp_adjoint_mib(2048) == pytest.approx(1024 + 187 * 8 * (5 * 2048 + 6 * 1024) / 2**20)
    assert g.noahmp_adjoint_mib(100) == pytest.approx(128 * 32_768 * 32 / 2**20 + 187 * 8 * 11 * 100 / 2**20)
    assert g.noahmp_adjoint_mib(0) == 0


def test_the_stacks_are_the_extra_frame_on_every_resident_thread():
    assert g.thread_stack_mib(261_120) == pytest.approx((16_320 - 11_792) * 261_120 / 2**20)
    assert g.thread_stack_mib(261_120, tangent=True) == pytest.approx((18_448 - 11_792) * 261_120 / 2**20)
    assert g.thread_stack_mib(261_120, tangent=True, reverse=False) == g.thread_stack_mib(261_120, tangent=True)
    assert g.thread_stack_mib(261_120, reverse=False) == 0
    assert g.thread_stack_mib(None) == g.thread_stack_mib(261_120)
    assert g.thread_stack_mib(270_336) > g.thread_stack_mib(261_120) > g.thread_stack_mib(196_608)


def test_a_lane_is_its_gradients_twice():
    cells, edges, levels = KM240
    words = 39 * cells * levels + 4 * cells * (levels + 1) + edges * levels
    assert words * 8 / 2**20 == pytest.approx(198.0, abs=0.1)                # counted at each lane's read
    assert g.lane_card_mib(*KM240) == pytest.approx(2 * words * 8 / 2**20)
    assert g.batch_card_extra_mib(*KM240, 2) >= 198 + 213                   # what the third lane added, in and out
    assert g.batch_card_extra_mib(*KM240, 1) == 0
    assert g.batch_card_extra_mib(*KM240, 3) == math.ceil(2 * g.lane_card_mib(*KM240) * g.MEMORY["margin"])


def test_param_grad_is_priced_over_what_its_reverse_held():
    """From the runs' receipts and the probe of the free card: admitted at 20,571 MiB free and ran out; ran at
    23,515 MiB free with a peak read of 21,670 MiB; 22,212 MiB held at its largest (pool in use and all outside it)."""
    threads = 261_120
    plan = g.plan_card(*KM240, 23_515, None, threads=threads)
    assert plan["chunk_cols"] == 2048 and not plan["offload"]
    need = plan["need_mib"]
    assert need > 20_571                                   # the free memory the reverse ran out in
    assert need >= 22_212                                  # all it held at its largest
    assert need >= 21_670 * g.MEMORY["margin"]             # the peak it read, with the doors' margin
    assert need <= 23_515                                  # an idle 24 GB card, where it ran, is still admitted
    assert need == g.need_card_mib(*KM240, 2048, False, threads=threads)


def test_adjoint_test_is_priced_over_what_it_held_and_keeps_three_lanes_on_a_32gb_card():
    """1, 2 and 3 lanes held 22,823, 22,786 and 22,796 MiB; its tangent 21,878 MiB (the tangent door's phase)."""
    threads = 261_120
    one = g.plan_card(*KM240, 32_149, None, tangent=True, threads=threads)["need_mib"]
    assert one >= 22_823
    assert g.need_card_mib(*KM240, 2048, False, True, reverse=False, threads=threads) >= 21_878
    assert g.choose_ad_batch_lanes(*KM240, 1, None, card_headroom_mib=32_149 - one) >= 3
    assert one + g.batch_card_extra_mib(*KM240, 3) <= 32_149


def test_only_the_reverse_doors_pay_for_the_noahmp_adjoint_and_the_stacks_stay_through_the_dynamics():
    tangent = g.need_card_mib(*KM240, 2048, False, True, reverse=False)
    assert tangent == math.ceil((g.MEMORY["fixed_mib"] + g.thread_stack_mib(None, tangent=True)
                                 + g.MEMORY["physics_mib_per_column"] * 2048) * g.MEMORY["margin"])
    assert g.need_card_mib(*KM240, 2048, False, True) > tangent
    # where the dynamics' reverse is the larger phase, the stacks and what the physics leaves beside it are added
    for mesh, offload in ((KM120, False), (KM60, False), (KM60, True)):
        stacks = (g.thread_stack_mib(None) + g.MEMORY["kept_physics_mib_per_column"] * 2048) * g.MEMORY["margin"]
        plus = g.need_card_mib(*mesh, 2048, offload) - g.need_card_mib(*mesh, 2048, offload, reverse=False)
        assert abs(plus - stacks) <= 1
