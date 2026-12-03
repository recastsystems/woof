# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 door's switch-only rule (woof.ad.gfs_v17.check.switch_only), CPU only.

THE BREAKAGE THIS PREVENTS, both ways: (a) a pair whose tangent is rightly zero (the forward is bit-for-bit unchanged at
the small sizes and moves only when the largest size carries an input across a threshold, as rain past the
non-stationary drag's 1e-5 m source threshold on a pool where rain is zero) failing the verdict as a missing tangent;
(b) a pair whose tangent is wrongly zero (the forward moves at every size, or at the smallest) passing as a switch.
"""
from woof.ad.gfs_v17.check import switch_only

SIZES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def _moved(h, points=7541):
    return {"h": h, "ratio": float("inf"), "ratio_off_switch": None, "switch_columns": 316,
            "switch_points": points, "resolved": False}


def _zero(h):
    return {"h": h, "both_zero": True}


def test_jump_at_the_largest_size_only_is_switch_only():
    rows = [_moved(SIZES[0])] + [_zero(h) for h in SIZES[1:]]
    assert switch_only(rows, 0.0)


def test_jump_at_the_two_largest_sizes_is_switch_only():
    rows = [_moved(SIZES[0]), _moved(SIZES[1])] + [_zero(h) for h in SIZES[2:]]
    assert switch_only(rows, 0.0)


def test_missing_smooth_derivative_is_not():
    """A derivative the tangent misses moves the finite difference at every size."""
    assert not switch_only([_moved(h) for h in SIZES], 0.0)


def test_movement_at_the_smallest_size_is_not():
    rows = [_moved(SIZES[0])] + [_zero(h) for h in SIZES[1:-1]] + [_moved(SIZES[-1])]
    assert not switch_only(rows, 0.0)


def test_too_few_zero_sizes_below_is_not():
    rows = [_moved(h) for h in SIZES[:4]] + [_zero(h) for h in SIZES[4:]]
    assert not switch_only(rows, 0.0)


def test_a_nonzero_tangent_is_never_switch_only():
    rows = [_moved(SIZES[0])] + [_zero(h) for h in SIZES[1:]]
    assert not switch_only(rows, 1e-20)


def test_movement_within_rounding_is_not_a_switch():
    """No switch point at any moved size: the rounding-limited rule judges it, not this one."""
    rows = [_moved(SIZES[0], points=0)] + [_zero(h) for h in SIZES[1:]]
    assert not switch_only(rows, 0.0)


def test_all_zero_is_not_a_switch():
    assert not switch_only([_zero(h) for h in SIZES], 0.0)
