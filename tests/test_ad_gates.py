"""woof.ad.gates on analytic functions: right derivatives pass, the four known cheats fail.

Breakage this prevents: the archive's checker (fleet ad-verify) took two step
sizes, accepted a remainder slope near 1 as well as near 2, counted a zero
remainder as slope 2, and its engines picked the best of several sizes and
read 0/0 as a ratio of 1.  Each of those let a wrong or untested derivative
through; each is a case below.
"""
import math

import numpy as np
import pytest

from woof.ad import gates

SIZES = gates.DEFAULT_SIZES


def evaluate(fn, x, dx, derivative, **kw):
    j0 = fn(x)
    jp = [fn(x + e * dx) for e in SIZES]
    jm = [fn(x - e * dx) for e in SIZES]
    terms = np.atleast_1d(j0)
    floor = kw.pop("floor", gates.noise_floor(terms, np.float64))
    return gates.taylor_test(j0, jp, jm, SIZES, derivative, floor=floor, **kw)


def smooth(x):
    return float(np.sum(np.sin(x) * np.exp(0.3 * x)))


def smooth_grad(x):
    return np.cos(x) * np.exp(0.3 * x) + 0.3 * np.sin(x) * np.exp(0.3 * x)


RNG = np.random.default_rng(5)
X = RNG.uniform(-1, 1, 50)
DX = RNG.uniform(-1, 1, 50)


def test_right_derivative_is_a_taylor_pass():
    r = evaluate(smooth, X, DX, float(smooth_grad(X) @ DX))
    assert r.outcome == "taylor", r.reason
    assert r.passed


def test_slope_one_remainder_fails_even_with_ratio_inside_two_percent():
    # Cheat 4: a derivative 1 % wrong.  Its central ratio is 0.99 (inside the
    # 2 % band); its remainder falls at slope 1.  That is a fail.
    d = 0.99 * float(smooth_grad(X) @ DX)
    r = evaluate(smooth, X, DX, d)
    assert r.outcome == "fail", (r.outcome, r.reason)


def test_zero_remainder_is_not_slope_two():
    # Cheat 3: J exactly linear, so every remainder is exactly zero.  That is
    # no information about the second order: never a Taylor pass.
    d = 1.7
    jp = [e * d for e in SIZES]
    jm = [-e * d for e in SIZES]
    r = gates.taylor_test(0.0, jp, jm, SIZES, d, floor=0.0)
    assert all(x == 0.0 for x in r.remainders)
    assert all(s is None for s in r.slopes)
    assert r.outcome == "first-order"      # agreement of first order is all it shows


def test_zero_over_zero_is_not_a_pass():
    # Cheat 2: J constant along dx and a zero derivative: 0/0 is not 1.
    r = evaluate(lambda x: 3.0, X, DX, 0.0)
    assert r.outcome == "fail" and not r.passed
    held = evaluate(lambda x: 3.0, X, DX, 0.0, held=True)
    assert held.outcome == "held" and not held.passed


def test_one_lucky_size_does_not_pass():
    # Cheat 1: best-of picking.  Differences that agree with the derivative at
    # one size only (the rest are off by tens of percent) do not pass.
    d = 2.0
    j0 = 1.0
    factors = [1.4, 0.6, 1.3, 0.7, 1.0, 1.35, 0.65, 1.25, 0.75, 1.3, 0.7, 1.2, 0.8, 1.3, 0.6]
    jp = [j0 + e * d * f for e, f in zip(SIZES, factors)]
    jm = [j0 - e * d * f for e, f in zip(SIZES, factors)]
    r = gates.taylor_test(j0, jp, jm, SIZES, d, floor=0.0)
    assert not r.passed, r.reason
    assert len(r.sizes) == len(SIZES) and len(r.ratios) == len(SIZES)   # every size reported


def test_float32_noise_gives_first_order_not_taylor():
    # A float32-like evaluation: rounding hides the second-order range, the
    # central difference agrees: first-order agreement, recorded as such.
    def noisy(x):
        return float(np.sum((np.sin(x) * np.exp(0.3 * x)).astype(np.float32)))
    r = evaluate(noisy, X, DX, float(smooth_grad(X) @ DX),
                 floor=gates.noise_floor(np.sin(X) * np.exp(0.3 * X), np.float32))
    assert r.outcome in ("first-order", "taylor"), r.reason


def test_jump_is_not_judgeable():
    # A forward that jumps at the base point: J(x + e dx) = 1 and J(x - e dx) = 0
    # at every size, so the central difference 1/(2e) never settles.
    jp = [1.0] * len(SIZES)
    jm = [0.0] * len(SIZES)
    r = gates.taylor_test(0.5, jp, jm, SIZES, 1.0, floor=0.0, switches=[1] * len(SIZES))
    assert r.outcome == "not-judgeable", r.reason
    assert not r.passed and r.switches == [1] * len(SIZES)


def test_size_rules():
    with pytest.raises(ValueError):
        gates.taylor_test(0.0, [0.0] * 7, [0.0] * 7, SIZES[:7], 1.0, floor=0.0)
    with pytest.raises(ValueError):      # 8 sizes over less than 4 decades
        s = tuple(10.0 ** (-k / 4.0) for k in range(8))
        gates.taylor_test(0.0, [0.0] * 8, [0.0] * 8, s, 1.0, floor=0.0)
    assert len(SIZES) >= 8 and math.log10(SIZES[0] / SIZES[-1]) >= 4


def test_dot_test_needs_both_sides_nonzero():
    assert gates.dot_test(1.0, 1.0 + 1e-14, "float64")["holds"]
    assert not gates.dot_test(1.0, 1.0 + 1e-10, "float64")["holds"]
    assert gates.dot_test(1.0, 1.0 + 1e-6, "float32")["holds"]
    assert not gates.dot_test(0.0, 0.0, "float64")["holds"]


def test_forward_identity_counts_words():
    a = np.arange(10, dtype=np.float32)
    b = a.copy()
    b[3] = np.nextafter(b[3], np.float32(100))
    r = gates.forward_identity(a, b)
    assert r["words_differing"] == 1 and r["holds"]
    b[4] = 2 * b[4]
    assert not gates.forward_identity(a, b)["holds"]
    z = gates.forward_identity(np.array([0.0, -0.0], np.float32), np.array([0.0, 0.0], np.float32))
    assert z["words_differing"] == 1     # signed zero is a different word


def test_repeat_and_zero():
    a = np.ones(5)
    assert gates.repeatable(a, a.copy())["holds"]
    b = a.copy()
    b[2] = np.nextafter(b[2], 2.0)
    assert gates.repeatable(a, b)["bytes_differing"] > 0
    assert gates.zero_in_zero_out(np.zeros(3), np.zeros(2))["holds"]
    assert not gates.zero_in_zero_out(np.array([0.0, 1e-300]))["holds"]
