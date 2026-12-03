# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 slot gate's higher-precision judgement of a whole pair (woof.ad.gfs_v17.check.pair_in_higher_precision).

THE BREAKAGE THIS PREVENTS, both ways.  On real 60 km columns nearly every ice column has exactly no snow: the
sea-ice forward has a kink at the state along the snow depth, its trace in a 270 K ice-layer temperature is parts
in 1e12, and binary64 differences left the pair "below FD rounding and not pointwise within it" (the door failed
sfc_sice on one word of 2,048 columns).  (a) The right tangent failed.  (b) Nothing in a binary64 difference could
tell it from a wrong one there.  With the forward's own source evaluated in higher precision every word of the pair
is placed: the right tangent passes, a tangent that is neither side's slope at the kink (tie or no tie), or off by
a factor where the forward is smooth, still fails, and a twin that offers no such evaluation is judged exactly as
before.

The pool tests read WOOF_GFSV17_AD_POOL (a reference pool of real columns, ``00_pool_before_get_prs_fv3.nc``'s
layout) and need a card and a C++ compiler with libquadmath; they skip with the reason otherwise.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

POOL = os.environ.get("WOOF_GFSV17_AD_POOL")
SNOW = "water_equivalent_accumulated_snow_depth_over_ice"
TICE = "temperature_in_ice_layer"


# ------------------------------------------------------------------------------------------------ the rule (no card)

#: One gated row judged on its own gates (a slot or a toy, not the installed step: no record of the step is expected).
ROWS_ONLY = {"rows": (), "composed": False}

def _kinked(n=64, seed=1):
    rng = np.random.default_rng(seed)
    s_up, s_dn = rng.uniform(1.0, 2.0, (2, n)), rng.uniform(3.0, 4.0, (2, n))
    return s_up, s_dn, 0.5 * (s_up + s_dn)


def test_a_held_side_passes_and_its_columns_are_counted():
    from woof.ad.gfs_v17.check import pair_in_higher_precision
    fwd, bwd, cen = _kinked()
    j, cols = pair_in_higher_precision(fwd, cen, cen, fwd, bwd)
    assert j["pass"] and j["held_side_at_the_state"] == fwd.size and cols.all()
    j, cols = pair_in_higher_precision(cen, cen, cen, fwd, bwd)             # the centred difference itself
    assert j["pass"] and j["agree"] == fwd.size and not cols.any()


def test_a_tangent_that_is_neither_side_fails_and_no_tie_excuses_it():
    from woof.ad.gfs_v17.check import pair_in_higher_precision
    fwd, bwd, cen = _kinked()
    for t in (0.75 * fwd + 0.25 * bwd, 1.5 * fwd, 1.5 * bwd):
        j, cols = pair_in_higher_precision(t, cen, cen, fwd, bwd)
        assert not j["pass"] and j["corner_off_a_tie"] == t.size and j["corner_on_a_zero_or_tie"] == 0, j
        assert cols.all()


def test_a_factor_on_a_smooth_forward_fails_and_a_right_tangent_gives_the_ratio():
    from woof.ad.gfs_v17.check import pair_in_higher_precision
    rng = np.random.default_rng(2)
    d = rng.standard_normal((3, 40)) * 10.0 ** rng.uniform(-9, -3, (3, 40))
    j, cols = pair_in_higher_precision(d, d * (1 + 1e-10), d, d, d)
    assert j["pass"] and abs(j["ratio_over_smooth_words"] - 1) < 1e-9 and not cols.any()
    j, _ = pair_in_higher_precision(d * (1 + 2e-6), d, d, d, d)             # 2e-6: under the band, over the ratio bar
    assert not j["pass"] and j["ratio_shift"] > 1e-6
    j, _ = pair_in_higher_precision(np.zeros_like(d), d, d, d, d)           # the term is not there at all
    assert not j["pass"] and j["wrong"] == d.size


# ------------------------------------------------------------------------------ the gate on real columns (a card)
def _sea_ice_gate(spoil=None, drop_hp=False):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    if not POOL or not os.path.isfile(POOL):
        pytest.skip("WOOF_GFSV17_AD_POOL not set")
    from woof.ad.gfsv17 import sice_host_probe as SP
    from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable
    try:
        SP.library("binary128")
    except HostProbeUnavailable as e:
        pytest.skip(str(e)[:200])
    from woof.ad.gfs_v17 import columns as C
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.check import deep_copy, slot_gates
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    from woof.core.gfs_state import GfsState

    pool = C.load_pool(POOL)
    t = pool["physics_timestep_initial_air_temperature"]
    bind = B.GfsV17Bindings(int(t.shape[1]), int(t.shape[0]), numerics="strict",
                            radiation_data=os.environ.get("WOOF_GFS_RADIATION_DATA") or ensure_radiation_data_dir(),
                            drag_overrides={}).bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    twins = S.registered_twins(check_pins=True)
    state = GfsState(fields=pool)
    seed = 0
    for scheme, it in G.physics_schedule():
        if scheme in twins:
            seed += 1
            if scheme == "sfc_sice" and it == 1:
                twin = twins[scheme]()
                if drop_hp:
                    twin.forward_difference_hp = None
                if spoil is not None:
                    tl = twin.tl

                    def spoiled(f, d, _tl=tl):
                        moved = bool(cp.any(d(SNOW)))
                        _tl(f, d)
                        if moved:
                            d(TICE)[...] = spoil(d(TICE))
                    twin.tl = spoiled
                r = slot_gates(bind[scheme], twin, deep_copy(pool), ctx, seed=seed, iteration=it)
                return r, C.verdict({"slots": [r]}, expected=ROWS_ONLY)
        ctx.iteration = it
        bind[scheme](state, ctx)
        cp.cuda.Device().synchronize()
    raise AssertionError("sfc_sice pass 1 is not in the schedule")


def test_the_sea_ice_door_places_every_word_of_the_snow_pair_in_higher_precision():
    r, bad = _sea_ice_gate()
    assert not bad, bad
    row = next(p for p in r["pairs"] if p["input"] == SNOW and p["output"] == TICE)
    if "judged_in_higher_precision" in row:                 # the pool, seed and card on which binary64 cannot
        j = row["judged_in_higher_precision"]
        assert j["pass"] and j["wrong"] == 0 and j["corner_off_a_tie"] == 0 and j["held_side_at_the_state"] > 0, j
        assert j["corner_on_a_zero_or_tie"] == 0, j         # no tie is read: nothing is excused as one


def test_a_snow_tangent_that_is_no_side_of_the_kink_fails_the_sea_ice_door():
    # between the held side's slope and the other's at every word of the pair: neither where there is a kink
    r, bad = _sea_ice_gate(spoil=lambda dt: 1.5 * dt)
    assert any(SNOW in b and TICE in b for b in bad), bad
    row = next(p for p in r["pairs"] if p["input"] == SNOW and p["output"] == TICE)
    assert "judged_in_higher_precision" not in row


# ------------------------------------------------------------------- every pair is asked, and a pair needs a judged word
def test_a_pair_in_which_every_word_is_a_switch_has_no_judged_word():
    """The judge passes a pair with no wrong word; a pair whose every word reads as a switch inside the step has
    none whatever its tangent is.  The gate's "below FD rounding" hook asks for a judged word besides."""
    from woof.ad.gfs_v17.check import judged_moving_words
    from woof.ad.gfs_v17.hp_judge import judge_pair
    d = np.random.default_rng(3).standard_normal((4, 64))
    for tangent in (np.zeros_like(d), 2.0 * d):
        j = judge_pair(tangent, d, 1.3 * d, d, d)             # the two centred sizes disagree at every word
        assert j["pass"] and j["switch_inside_the_larger_step"] == d.size, j
        assert judged_moving_words(j) == 0, j
    s_up, s_dn, centred = _kinked()                          # a kink at the state, the tangent on one side of it
    assert judged_moving_words(judge_pair(s_up, centred, centred, s_up, s_dn)) == s_up.size


def test_every_pair_fails_a_tangent_three_parts_in_a_million_too_large_and_passes_the_right_one():
    from woof.ad.gfs_v17.check import every_pair_in_higher_precision
    d = np.random.default_rng(4).standard_normal((4, 64))
    floor = 16 * np.finfo(float).eps * float(np.max(np.abs(d)))
    sides = lambda: (d, d)                                                       # noqa: E731
    assert every_pair_in_higher_precision(d, d, d, sides, None, floor)["pass"]
    assert every_pair_in_higher_precision(d * (1 + 3e-7), d, d, sides, None, floor)["pass"]     # under the bar
    j = every_pair_in_higher_precision(d * (1 + 3e-6), d, d, sides, None, floor)
    assert not j["pass"] and j["wrong"] == d.size and abs(j["ratio_shift"] - 3e-6) < 1e-9, j
    # a word differs and the twin has no one-sided slopes: nothing is judged, nothing is failed
    assert every_pair_in_higher_precision(d * (1 + 3e-6), d, d, None, None, floor) is None
    assert every_pair_in_higher_precision(d * (1 + 3e-6), d, d, lambda: None, None, floor) is None


class _SmoothTwin:
    """y = sin x, a pair binary64 resolves and passes.  ``truth`` scales the higher-precision evaluation: 1 says the
    forward's own source has the tangent's derivative, 1 - 3e-6 says the tangent is 3 parts in 1e6 too large (what
    a binary64 difference carrying its own truncation of that size cannot say)."""
    slot = "toy"
    switches = "toy"
    reads = ("xin",)
    inputs = ("xin",)
    outputs = ("yout",)

    def __init__(self, cp, truth=1.0, slopes=True):
        self.cp, self.truth, self.slopes, self.asked = cp, truth, slopes, 0

    def inputs_for(self, f):
        return self.inputs

    def outputs_for(self, f):
        return self.outputs

    def tl(self, f, d):
        d("yout")[...] = self.cp.cos(f["xin"]) * d("xin")

    def ad(self, f, a):
        a("xin")[...] += self.cp.cos(f["xin"]) * a("yout")
        a("yout")[...] = 0.0

    def forward_difference_hp(self, f, name, v, sizes, side=0):
        if side and not self.slopes:
            raise TypeError("no one-sided slopes")
        self.asked += 1
        x, v = self.cp.asnumpy(f["xin"]), self.cp.asnumpy(v)
        return {h: {"yout": self.truth * np.cos(x) * v} for h in sizes}


def _smooth_gates(cp, twin, n=128):
    from types import SimpleNamespace

    from woof.ad.gfs_v17.check import slot_gates
    pool = {"xin": cp.asarray(np.random.default_rng(5).uniform(0.5, 1.0, n)), "yout": cp.zeros(n),
            "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}

    def binding(state, ctx):
        state.fields["yout"][...] = cp.sin(state.fields["xin"])

    return slot_gates(binding, twin, pool, SimpleNamespace(iteration=0), seed=7)


def _card():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


def test_the_gate_asks_the_higher_precision_about_a_pair_binary64_passes():
    from woof.ad.gfs_v17.columns import verdict
    cp = _card()
    twin = _SmoothTwin(cp)
    r = _smooth_gates(cp, twin)
    assert not verdict({"slots": [r]}, expected=ROWS_ONLY), verdict({"slots": [r]}, expected=ROWS_ONLY)
    assert r["pairs"][0]["best"]["dev"] < 1e-6 and twin.asked >= 1
    assert r["pairs_asked_in_higher_precision"] == 1 and r["pairs"][0]["every_word_in_higher_precision"]["pass"]


def test_a_pair_binary64_passes_fails_when_the_forward_s_own_source_disagrees():
    """THE BREAKAGE: binary64 alone passes this pair (it did, for a SAMF tangent 3 parts in 1e6 too large on real
    columns); the forward's own source in higher precision is asked all the same and fails it."""
    from woof.ad.gfs_v17.columns import verdict
    cp = _card()
    r = _smooth_gates(cp, _SmoothTwin(cp, truth=1.0 - 3e-6))
    assert r["pairs"][0]["best"]["dev"] < 1e-6                       # binary64 said pass
    bad = verdict({"slots": [r]}, expected=ROWS_ONLY)
    assert len(bad) == 1 and "forward's own source evaluated in higher precision" in bad[0], bad
    assert len(r["pairs_failing_in_higher_precision"]) == 1


def test_without_one_sided_slopes_a_differing_word_is_not_judged_and_the_receipt_says_so():
    from woof.ad.gfs_v17.columns import verdict
    cp = _card()
    r = _smooth_gates(cp, _SmoothTwin(cp, truth=1.0 - 3e-6, slopes=False))
    assert not verdict({"slots": [r]}, expected=ROWS_ONLY)                               # as before this rule: binary64 alone
    assert any("one-sided slopes" in x for x in r["higher_precision_unavailable"]), r
