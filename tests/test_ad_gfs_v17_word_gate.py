# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 word gate (woof.ad.gfs_v17.word_gate) judges each output word with the engine's G3 rule and counts
the switches a word sits on from the forward, never from the tangent's disagreement (CPU only).

THE BREAKAGE THIS PREVENTS: the slot gate's aggregate dropped every point where the finite difference and the tangent
differ as "on a switch", so a tangent wrong in some columns could pass, and it failed Noah-MP whose land columns sit
on switches (water, snow and rain at exactly zero) at every size.  Here a wrong tangent fails word by word, a kink at
the point passes only on the side the tangent holds, and the vectorised rule is gates.taylor_test word for word.
"""
import numpy as np
import pytest

from woof.ad import gates as GA
from woof.ad.gfs_v17 import word_gate as W

H = np.asarray(W.SIZES)


def _eval(f, x0=1.3):
    y0 = np.array([f(x0)])
    jp = np.array([[f(x0 + h) for h in H]])
    jm = np.array([[f(x0 - h) for h in H]])
    return y0, jp, jm


def _one(f, t, tp=None, tm=None, x0=1.3):
    y0, jp, jm = _eval(f, x0)
    t = np.array([t])
    return W.classify_words(y0, jp, jm, t, np.array([t[0] if tp is None else tp]),
                            np.array([t[0] if tm is None else tm]))[0]


def test_vectorised_rule_is_gates_taylor_test():
    rng = np.random.default_rng(3)
    funcs = [lambda x: np.sin(3 * x), lambda x: 2.0 * x, lambda x: max(x - 1.3, 0.0) * 5 + x,
             lambda x: x ** 3 + (1e-9 if x > 1.3 + 1e-5 else 0.0), lambda x: np.exp(x) + 1e-14 * np.sin(1e9 * x)]
    rows = []
    for f in funcs:
        for scale in (1.0, 0.99, 1.02, 0.0):
            y0, jp, jm = _eval(f)
            d = (f(1.3 + 1e-7) - f(1.3 - 1e-7)) / 2e-7 * scale + (rng.standard_normal() * 1e-3 if scale == 0.99 else 0)
            rows.append((y0[0], jp[0], jm[0], d))
    y0 = np.array([r[0] for r in rows]); jp = np.stack([r[1] for r in rows]); jm = np.stack([r[2] for r in rows])
    d = np.array([r[3] for r in rows]); fl = 8 * np.finfo(np.float64).eps * np.abs(y0)
    mine = W.taylor_outcomes(y0, jp, jm, d, fl)
    for k in range(len(rows)):
        ref = GA.taylor_test(y0[k], jp[k], jm[k], list(W.SIZES), d[k], floor=fl[k]).outcome
        assert {"fail-steady": "fail"}.get(mine[k], mine[k]) == ref, (k, mine[k], ref)


def test_right_tangent_passes_wrong_fails():
    f = lambda x: np.sin(3 * x) * np.exp(x)
    d = 3 * np.cos(3 * 1.3) * np.exp(1.3) + np.sin(3 * 1.3) * np.exp(1.3)
    assert _one(f, d) == "taylor"
    assert _one(f, d * 1.001) == "fail"
    assert _one(f, 0.0) == "fail"


def test_kink_at_the_point_passes_on_the_held_side_only():
    f = lambda x: 2.0 * x + 7.0 * max(x - 1.3, 0.0) ** 1 + 0.1 * (x - 1.3) ** 2
    assert _one(f, 2.0) == "held-side"          # the minus side's derivative
    assert _one(f, 9.0) == "held-side"          # the plus side's
    assert _one(f, 5.5) == "fail"               # neither side: the average is not a held branch


def test_flat_side_at_a_bound():
    f = lambda x: max(x - 1.3, 0.0) * 4.0
    assert _one(f, 0.0) == "held-flat-side"
    assert _one(f, 1.0) == "fail"


def test_equality_switch_at_the_point():
    # the branch AT x (x == 1.3 exactly) gives derivative 0; both sides share slope 3
    f = lambda x: 3.0 * (x - 1.3) + 1.0
    assert _one(f, 0.0, tp=3.0, tm=3.0) == "switch-at-point"
    assert _one(f, 0.0, tp=0.0, tm=0.0) == "fail"


def test_rounding_words_are_counted_not_judged():
    f = lambda x: 1.0e3 + 1e-20 * x
    assert _one(f, 1e-20) == "rounding"


@pytest.mark.parametrize("cls", W.PASS + W.COUNTED + W.FAIL)
def test_classes_are_named_once(cls):
    assert W.CLASSES.count(cls) == 1


def test_switch_crossed_by_the_large_sizes_only():
    f = lambda x: 2.0 * x + (1.0 if x > 1.3 + 3e-3 else 0.0)
    assert _one(f, 2.0) in ("first-order", "near-switch")   # linear below the switch: first-order at binary64
    assert _one(f, 2.5) == "fail"
    # a tangent wrong by 1e-4 on a word linear below the switch: the remainder falls at slope 1 with a steady
    # difference (gates: wrong by a steady fraction), whatever the first-order band
    assert _one(f, 2.0 * (1 + 1e-4)) == "fail"
    y0, jp, jm = _eval(f)
    fl = 8 * np.finfo(np.float64).eps * np.abs(y0)
    assert W.taylor_outcomes(y0, jp, jm, np.array([2.0]), fl, binary64=True)[0] == "first-order"


def test_a_curvature_nearer_than_the_ladder_is_judged_at_the_smallest_sizes():
    # smooth, but the curvature radius (1e-8) sits inside the ladder: the ladder sees a kink |x| on both sides
    f = lambda x: 2.0 * x + 3.0 * (np.sqrt((x - 1.3) ** 2 + 1e-16) - 1e-8)
    T = np.asarray(W.TINY)
    y0 = np.array([f(1.3)])
    jp = np.array([[f(1.3 + h) for h in T]])
    jm = np.array([[f(1.3 - h) for h in T]])
    assert W.tiny_verdict(y0, jp, jm, np.array([2.0]))[0]
    assert not W.tiny_verdict(y0, jp, jm, np.array([2.5]))[0]
    assert not W.tiny_verdict(y0, jp, jm, np.array([0.0]))[0]


def test_the_path_integral_confirms_a_tangent_at_a_near_singular_point():
    # GFS Noah-MP's precipitation area fraction (c + l) / (10 c + l): with a trace l of explicit rain, its derivative
    # in convective rain c turns at c ~ l / 10, far inside the sizes differences resolve (here in units of the
    # direction: the door's direction for a dry column is ~1e-7 mm/s, so a trace of 1e-13 mm/s sits at ~1e-6 of it; the path reaches 1e-15)
    L = 1e-6
    y = lambda c: (c + L) / (10 * c + L)
    dy = lambda c: (10 * c + L - 10 * (c + L)) / (10 * c + L) ** 2
    P = np.asarray(W.PATH)
    tl_path = np.array([[dy(s) for s in P]])
    for H in (1e-6, 1e-3):
        assert W.path_check(np.array([y(0.0)]), np.array([y(H)]), H, tl_path, np.array([dy(0.0)]), 1.0)[0]
        assert not W.path_check(np.array([y(0.0)]), np.array([y(H)]), H, tl_path * 1.05, np.array([dy(0.0) * 1.05]), 1.0)[0]
    # a tangent at x that is not the continuation of the path's tangent fails
    assert not W.path_check(np.array([y(0.0)]), np.array([y(1e-3)]), 1e-3, tl_path, np.array([dy(0.0) * 2]), 1.0)[0]
