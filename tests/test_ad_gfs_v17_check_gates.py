# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 slot gates (woof.ad.gfs_v17.check.slot_gates) on toy slots with known answers, on a card.

THE BREAKAGE THIS PREVENTS: (1) a correct tangent of small sensitivity failed the 1e-6 bar on the centred
difference's own h^2 truncation (NSST and sea-ice pass 2 read 1.3e-6 and 1.6e-6 on real columns) because no size was
both resolved and free of truncation; (2) a correct held-branch tangent at an input sitting on a switch (a
non-negative field at exactly 0) failed as "below FD rounding and not pointwise", while (3) a tangent that misses a
term must still fail, at a switch and off it; (4) a tangent wrong on PART of the columns passed, because every point
where the difference and the tangent disagree was dropped from the ratio as a "switch point" (the rest agrees, the
pair reads 1.000000); (5) a tangent missing a weak dependence of a large output (1e-7 a unit on a 300 K field)
passed, because the smallest size is below the difference's rounding there and "within rounding at some size" was
enough, though four larger sizes resolve it; (6) an output with GFS HUGE filler words (a surface field over a
surface type the column does not have) had its rounding sized by the 1e36 words, so its pairs were never resolved
and, in the whole-step gate, the field dropped out of the worst ratio without a word.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


class _Twin:
    slot = "toy"
    switches = "toy"
    reads = ("xin",)
    inputs = ("xin",)
    outputs = ("yout",)

    def __init__(self, deriv):
        self.deriv = deriv

    def inputs_for(self, f):
        return self.inputs

    def outputs_for(self, f):
        return self.outputs

    def tl(self, f, d):
        d("yout")[...] = self.deriv(f["xin"]) * d("xin")

    def ad(self, f, a):
        a("xin")[...] += self.deriv(f["xin"]) * a("yout")
        a("yout")[...] = 0.0


def _gates(cp, forward, deriv, x):
    from woof.ad.gfs_v17.check import slot_gates
    n = x.size
    pool = {"xin": cp.asarray(x, dtype=cp.float64), "yout": cp.zeros(n),
            "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}

    def binding(state, ctx):
        f = state.fields
        f["yout"][...] = forward(f["xin"])

    return slot_gates(binding, _Twin(deriv), pool, SimpleNamespace(iteration=0), seed=7)


def _passes(r):
    # the row's own gates only: the toy is no installed step, so no record of the step is expected of it
    from woof.ad.gfs_v17.columns import verdict
    return not verdict({"slots": [r]}, expected={"rows": (), "composed": False})


def test_truncation_alone_does_not_fail_a_correct_tangent():
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 2e10 + cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a), x)
    assert _passes(r), r["pairs"][0]
    assert r["pairs"][0]["best"]["estimate"] == "richardson"


def test_a_tangent_wrong_by_1e_5_still_fails():
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 2e10 + cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a) * (1 + 1e-5), x)
    assert not _passes(r)


def test_held_branch_at_a_kink_passes_and_its_columns_are_counted():
    cp = _cupy()
    x = np.random.default_rng(2).uniform(0.5, 1.0, 256)
    x[::4] = 0.0                                     # a non-negative field exactly at its bound: on the switch
    r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0), lambda a: 3 * (a > 0), x)
    assert _passes(r), r["pairs"][0]
    assert r["switch_columns"] == 64


def test_held_branch_where_every_moving_point_is_on_a_jump_passes():
    cp = _cupy()
    x = np.zeros(128)
    r = _gates(cp, lambda a: cp.where(a > 0, 1.0 + 0.5 * a, 0.25 * a), lambda a: cp.where(a > 0, 0.5, 0.25), x)
    assert _passes(r), r["pairs"][0]


def test_a_tangent_missing_a_term_fails_at_a_kink_and_off_it():
    cp = _cupy()
    x = np.random.default_rng(2).uniform(0.5, 1.0, 256)
    x[::4] = 0.0
    r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0) + 2 * a, lambda a: 3 * (a > 0), x)
    assert not _passes(r)
    xs = np.random.default_rng(3).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 1e-3 * a * a, lambda a: 0.0 * a, xs)
    assert not _passes(r)
    x0 = np.full(128, 0.2)                           # on a jump at a threshold that is not an exact zero
    r = _gates(cp, lambda a: cp.where(a > 0.2, 1.0 + 0.5 * a, 0.25 * a), lambda a: 0.0 * a, x0)
    assert not _passes(r)


def test_an_input_at_exactly_zero_with_a_jump_beside_it_is_a_counted_switch():
    # sea-ice snow at exactly 0: the forward jumps for any snow, and the branch at 0 is the isolated value
    cp = _cupy()
    x = np.random.default_rng(4).uniform(0.5, 1.0, 256)
    x[::8] = 0.0
    fwd = lambda a: cp.where(a > 0, 1.0 + 0.5 * a, cp.where(a < 0, 0.3 * a, 0.0))
    r = _gates(cp, fwd, lambda a: cp.where(a > 0, 0.5, 0.0), x)
    assert _passes(r), r["pairs"][0]
    assert r["switch_columns"] == 32
    # the same jump away from an exact zero is not excused: a tangent missing a term there still fails
    r = _gates(cp, fwd, lambda a: 0.0 * a, x)
    assert not _passes(r)


def test_a_tangent_wrong_on_part_of_the_columns_fails_and_is_not_a_switch_point():
    cp = _cupy()
    from woof.ad.gfs_v17.columns import verdict
    x = np.random.default_rng(5).uniform(0.5, 1.0, 256)
    part = cp.asarray(np.arange(256) % 8 == 0)
    for factor in (0.7, 0.0, 1.0 + 1e-4):            # a wrong term, a missing tangent, a small error: 32 columns each
        r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.exp(a) * cp.where(part, factor, 1.0), x)
        assert not _passes(r), factor
        assert r["pairs"][0]["wrong_words"]["columns"] == 32, (factor, r["pairs"][0]["wrong_words"])
        assert any("differs from a smooth forward" in b for b in verdict({"slots": [r]}))
    # the correct tangent on the same columns: no wrong word, and the pair passes
    r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.exp(a), x)
    assert _passes(r) and "wrong_words" not in r["pairs"][0]


def test_a_small_error_on_one_column_is_counted_and_listed_but_inside_the_bar():
    # 1e-5 on one column of 256 moves the pair's ratio by under the 1e-6 bar: not failed, and never dropped unseen
    cp = _cupy()
    x = np.random.default_rng(5).uniform(0.5, 1.0, 256)
    one = cp.asarray(np.arange(256) == 3)
    r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.exp(a) * cp.where(one, 1.0 + 1e-5, 1.0), x)
    w = r["pairs"][0]["wrong_words"]
    assert w["columns"] == 1 and not w["fails"] and 5e-6 < w["worst_relative_gap"] < 2e-5, w
    assert w["ratio_shift"] < 1e-6
    assert _passes(r) and len(r["pairs_with_counted_wrong_words"]) == 1


def test_a_missing_weak_dependence_fails_though_the_smallest_sizes_are_below_rounding():
    cp = _cupy()
    x = np.random.default_rng(6).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 300.0 + 1e-7 * a, lambda a: 0.0 * a, x)
    assert not _passes(r), r["pairs"][0]
    r = _gates(cp, lambda a: 300.0 + 1e-7 * a, lambda a: 1e-7 + 0.0 * a, x)
    assert _passes(r), r["pairs"][0]


def test_truncation_and_kinks_are_not_called_wrong_words():
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 2e10 + cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a), x)       # truncation at large sizes
    assert "wrong_words" not in r["pairs"][0] and _passes(r)
    y = np.random.default_rng(2).uniform(0.5, 1.0, 256)
    y[::4] = 0.0                                                                           # held branch at a kink
    r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0), lambda a: 3 * (a > 0), y)
    assert "wrong_words" not in r["pairs"][0] and _passes(r)
    assert r["columns_on_a_zero_or_tie"] == {"xin": 64}
    z = np.random.default_rng(3).uniform(0.5, 1.0, 256)                                    # a kink NEAR x, crossed at
    k = 0.3 + 3e-4 * np.arange(256) / 256.0                                                # the two largest sizes only
    r = _gates(cp, lambda a: cp.maximum(a - cp.asarray(z * (1 + k * 1e-3)), 0.0) + a, lambda a: 1.0 + 0.0 * a, z)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]


def test_structure_inside_the_larger_steps_that_is_odd_about_the_point_is_not_a_wrong_word():
    # slope 1 within 3e-5 of the point, a steady 1.0003 secant at the sizes above it, odd about the point so the second
    # difference is zero at every size: the two larger sizes agree with each other and not with the tangent, and the
    # smaller sizes agree with the tangent.  The tangent is right.
    cp = _cupy()
    z = np.random.default_rng(11).uniform(0.5, 1.0, 256)
    zc = None

    def fwd(a):
        s = a - zc
        return a + 3e-4 * cp.sign(s) * cp.maximum(cp.abs(s) - 3e-5, 0.0)

    zc = cp.asarray(z)
    r = _gates(cp, fwd, lambda a: 1.0 + 0.0 * a, z)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]
    # the same forward with a tangent that is neither the slope at the point nor the steady outer one is caught
    r = _gates(cp, fwd, lambda a: 1.001 + 0.0 * a, z)
    assert not _passes(r)


def test_a_kink_beside_a_floor_value_of_a_large_output_is_not_a_wrong_word():
    # a quarter of the words sit at a floor value under a threshold: a response appears on one side only, a million
    # times smaller than the output, and vanishes again at the two smallest sizes.  The held tangent (no response) is
    # one side's slope; the centred difference reads half the other side's, steadily, at four sizes.
    cp = _cupy()
    x = np.random.default_rng(12).uniform(0.5, 1.0, 256)
    x[::4] = 1e-30
    r = _gates(cp, lambda a: 300.0 + cp.where(a > 3e-9, 3e-6 * a, 0.0), lambda a: cp.where(a > 3e-9, 3e-6, 0.0), x)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]
    # a tangent that is neither side's slope there (nor right elsewhere) is still caught
    r = _gates(cp, lambda a: 300.0 + cp.where(a > 3e-9, 3e-6 * a, 0.0), lambda a: 2e-6 + 0.0 * a, x)
    assert not _passes(r)


def test_wrong_words_that_carry_nothing_of_the_pair_are_counted_not_failed():
    # one column whose tangent is 1e-12 of the others' and wrong by half: nothing at the 1e-6 bar can move
    cp = _cupy()
    x = np.random.default_rng(13).uniform(0.5, 1.0, 256)
    tiny = cp.asarray(np.arange(256) == 5)
    fwd = lambda a: cp.where(tiny, 1e-12, 1.0) * cp.exp(a)
    r = _gates(cp, fwd, lambda a: cp.where(tiny, 0.5e-12, 1.0) * cp.exp(a), x)
    w = r["pairs"][0]["wrong_words"]
    assert w["columns"] == 1 and w["worst_relative_gap"] > 0.4 and w["amplitude_share"] < 1e-6 and not w["fails"], w
    assert _passes(r)
    # the same error on a column that carries its share fails
    r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.where(tiny, 0.5, 1.0) * cp.exp(a), x)
    assert not _passes(r) and r["pairs"][0]["wrong_words"]["amplitude_share"] > 1e-3


def test_a_difference_under_the_quantum_of_the_output_is_not_a_wrong_word():
    # a tendency formed as (T_new - T_old) / dt with T = 250: its quantum is eps * 250 / dt whatever its own size.
    # The response (1e-9 a unit) is resolved at the three largest sizes and exactly zero below them.
    cp = _cupy()
    x = np.random.default_rng(14).uniform(0.5, 1.0, 256)
    fwd = lambda a: ((250.0 + 1e-9 * a) - 250.0) / 720.0
    r = _gates(cp, fwd, lambda a: 1e-9 / 720.0 + 0.0 * a, x)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]


def test_a_response_partly_lost_to_rounding_at_the_small_sizes_is_not_a_wrong_word():
    # two parts: one formed against 250 (lost below its quantum at the small sizes), one small and exact.  The large
    # sizes read the whole slope, which the tangent equals; the small sizes read the exact part alone, steadily.
    cp = _cupy()
    x = np.random.default_rng(15).uniform(0.5, 1.0, 256)
    fwd = lambda a: ((250.0 + 1e-9 * a) - 250.0) / 720.0 - 2.5e-13 * a
    slope = 1e-9 / 720.0 - 2.5e-13
    r = _gates(cp, fwd, lambda a: slope + 0.0 * a, x)
    # cleared wherever the two largest sizes resolve the whole slope; the columns whose direction is so small that
    # even those sizes are under the quantum cannot be told from a wrong tangent and stay flagged (a few of 256)
    w = r["pairs"][0].get("wrong_words")
    assert w is None or w["columns"] <= 48, w
    # the tangent of the exact part alone (wrong at the sizes that resolve the whole) is still caught
    r = _gates(cp, lambda a: 1e-9 * a / 720.0 - 2.5e-13 * a, lambda a: -2.5e-13 + 0.0 * a, x)
    assert not _passes(r)


def test_an_isolated_branch_at_full_cover_is_a_counted_tie_not_a_wrong_word():
    # a fraction exactly 1 takes the first value alone; any other fraction blends the two: the blend passes through
    # the point with a slope, the branch at the point has none.  The held tangent (no dependence) is the branch's.
    cp = _cupy()
    x = np.random.default_rng(16).uniform(0.2, 0.9, 256)
    x[::8] = 1.0
    fwd = lambda a: cp.where(a == 1.0, 3.0, a * 3.0 + (1.0 - a) * 5.0)
    r = _gates(cp, fwd, lambda a: cp.where(a == 1.0, 0.0, -2.0), x)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]
    assert r["columns_on_a_zero_or_tie"] == {"xin": 32}


def test_level_ties_are_found_whichever_axis_holds_the_levels():
    cp = _cupy()
    from woof.ad.gfs_v17.check import _ties
    rng = np.random.default_rng(17)
    a = rng.uniform(0.5, 0.9, (6, 3, 8))             # (level, tracer, column)
    a[4, 1, 2] = a[3, 1, 2]                          # two neighbouring levels of one tracer equal in column 2
    b = np.ascontiguousarray(a.transpose(1, 0, 2))   # the same as (tracer, level, column)
    for arr in (a, b):
        assert cp.asnumpy(_ties(cp.asarray(arr))).tolist() == [False, False, True] + [False] * 5


def test_levels_closer_than_the_smallest_probe_are_ties():
    # a limiter reads the ratio of two level differences behind a threshold: where the state's own difference is
    # under the threshold the branch at the point is "no limiter", and any probe sets the ratio by itself: the
    # response is linear along the direction, not linear in it, and no difference can judge the held tangent
    cp = _cupy()
    from woof.ad.gfs_v17.check import _ties
    rng = np.random.default_rng(18)
    a = rng.uniform(0.5, 0.9, (6, 8))
    a[3, 2] = a[2, 2] * (1.0 + 1e-13)                # two levels 1e-13 apart in column 2
    a[5, 6] = 1e-14                                  # a word 1e-14 of the field's scale from zero in column 6
    assert cp.asnumpy(_ties(cp.asarray(a))).tolist() == [False, False, True, False, False, False, True, False]
    b = rng.uniform(0.5, 0.9, (6, 8))
    b[3, 2] = b[2, 2] * (1.0 + 1e-6)                 # levels a millionth apart are no tie: the smallest probes resolve them
    assert not bool(cp.any(_ties(cp.asarray(b))))


def test_filler_words_of_an_output_do_not_unresolve_its_pairs():
    cp = _cupy()
    x = np.random.default_rng(8).uniform(0.5, 1.0, 256)
    absent = cp.asarray(np.arange(256) % 4 == 0)      # columns without this surface type: the output holds HUGE there
    fwd = lambda a: cp.where(absent, 9.99e36, cp.exp(a))
    r = _gates(cp, fwd, lambda a: cp.where(absent, 0.0, cp.exp(a)), x)
    row = r["pairs"][0]
    assert _passes(r) and "best" in row and not row.get("rounding_limited"), row
    assert all(e["resolved"] for e in row["by_size"][:3]), row["by_size"][:3]
    assert "tangent_on_filler_words" not in r
    r = _gates(cp, fwd, lambda a: cp.where(absent, 0.0, cp.exp(a) * (1 + 1e-5)), x)
    assert not _passes(r)
    r = _gates(cp, fwd, lambda a: cp.exp(a), x)       # a tangent written on the filler words is counted
    assert r["tangent_on_filler_words"] == 64


class _Step:
    """The least a whole-step twin is to check.step_gates: one toy slot, recorded and replayed."""
    schedule = (("toy", 0),)

    def __init__(self, forward, twin):
        self.forward, self.twins, self.records, self.shapes = forward, {"toy": twin}, [], {}

    def record(self, state, ctx):
        from woof.ad.gfs_v17.pool import pool_shapes, snapshot
        f = state.fields
        snap = snapshot(f, ("xin",))
        f["yout"][...] = self.forward(f["xin"])
        self.records = [("toy", 0, snap)]
        self.shapes = pool_shapes(f)

    def tl(self, d):
        self.twins["toy"].tl(self.records[0][2], d)
        return d

    def ad(self, a):
        self.twins["toy"].ad(self.records[0][2], a)
        return a


def test_whole_step_gate_judges_a_field_that_holds_filler_words_and_names_what_it_cannot_judge():
    cp = _cupy()
    from woof.ad.gfs_v17.check import step_gates
    n = 256
    x = np.random.default_rng(9).uniform(0.5, 1.0, n)
    absent = cp.asarray(np.arange(n) % 4 == 0)
    fwd = lambda a: cp.where(absent, 9.99e36, cp.exp(a))

    def run(deriv):
        pool = {"xin": cp.asarray(x), "yout": cp.zeros(n),
                "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}
        return step_gates(_Step(fwd, _Twin(deriv)), pool, SimpleNamespace(iteration=0), inputs=["xin"])

    r = run(lambda a: cp.where(absent, 0.0, cp.exp(a)))
    assert "best" in r["fields"][0] and r["tl_vs_fd_worst_dev"] <= 1e-6, r["fields"][0]
    assert not r.get("fields_not_resolved") and not r.get("fields_with_no_tangent_where_the_forward_moves")
    r = run(lambda a: cp.where(absent, 0.0, 1.01 * cp.exp(a)))          # wrong everywhere by 1 %
    assert r["tl_vs_fd_worst_dev"] > 1e-6 or r.get("fields_not_resolved") == ["yout"], r["fields"][0]
    r = run(lambda a: 0.0 * a)                                           # no tangent at all
    assert r.get("fields_with_no_tangent_where_the_forward_moves") == ["yout"]


# -- the dot test's two forms (engine audit P0, check.py:39): a skew error in the adjoint ---------------------------
class _SkewTwin(_Twin):
    """An identity tangent (yout = xin) whose adjoint carries a skew matrix S on top of the identity's transpose."""

    def __init__(self, skew):
        super().__init__(lambda a: 1.0)
        self.skew = skew

    def tl(self, f, d):
        d("yout")[...] = d("xin")

    def ad(self, f, a):
        a("xin")[...] += a("yout") + self.skew @ a("yout")
        a("yout")[...] = 0.0


def test_a_skew_adjoint_error_fails_through_the_independent_pair():
    # <v, (I + S) M v> = <Mv, Mv> for every v when M = I and S is skew: the squares pair reads rounding while the
    # independent pair reads the error; the verdict judges both at the existing 1e-12 bar
    cp = _cupy()
    from woof.ad.gfs_v17.check import slot_gates
    from woof.ad.gfs_v17.columns import verdict
    n = 256
    x = np.random.default_rng(11).uniform(0.5, 1.0, n)
    k = cp.asarray(np.random.default_rng(12).standard_normal((n, n)))

    def run(skew):
        pool = {"xin": cp.asarray(x), "yout": cp.zeros(n),
                "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}

        def binding(state, ctx):
            state.fields["yout"][...] = state.fields["xin"]

        return slot_gates(binding, _SkewTwin(skew), pool, SimpleNamespace(iteration=0), seed=7)

    none = {"rows": (), "composed": False}
    wrong = run(k - k.T)
    assert wrong["tl_vs_fd_worst_dev"] <= 1e-6 and wrong["dot"]["rel"] <= 1e-12, wrong["dot"]
    assert wrong["dot"]["rel_pair"] > 1e-3, wrong["dot"]
    bad = verdict({"slots": [wrong]}, expected=none)
    assert bad and all("independent pair" in b for b in bad), bad
    right = run(cp.zeros((n, n)))
    assert right["dot"]["rel"] <= 1e-12 and right["dot"]["rel_pair"] <= 1e-12, right["dot"]
    assert not verdict({"slots": [right]}, expected=none)
