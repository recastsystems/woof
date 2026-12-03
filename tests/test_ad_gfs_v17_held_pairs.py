# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 slot gates' declared held list (CPU only, NumPy arrays).

THE BREAKAGE THIS PREVENTS: the SAMF chain reads surface pressure only through level indices, so its exact tangent is
zero; the door failed it ("below FD rounding and not pointwise within it at any size") because a size where the
difference is exactly zero never counted, while the columns that crossed a level at the larger sizes were not counted
as switch columns.  The rule must pass that pair and still fail a zero tangent that misses a real dependence.
"""
import numpy as np

from woof.ad.gfs_v17.check import _held_pair, _integral
from woof.ad.gfs_v17.columns import verdict

SIZES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def _fds(moving, value=1.0, integral=None):
    """fds[h]['y'] with the difference nonzero in the first moving[i] columns at the i-th size."""
    out = {}
    for h, n in zip(SIZES, moving):
        fd = np.zeros((3, 50))
        fd[:, :n] = value / (2 * h)
        out[h] = {"y": (fd, np.ones_like(fd), integral)}
    return out


def test_held_input_crossings_that_shrink_pass_and_are_counted():
    row = {}
    ok, cols = _held_pair(row, True, False, SIZES, _fds([30, 12, 3, 0, 0, 0]), "y")
    assert ok and len(cols) == 30
    assert row["held"]["columns_on_switch_any_size"] == 30


def test_held_input_moving_the_same_columns_at_every_size_fails():
    # a real dependence the zero tangent misses: the difference stays put as the step shrinks
    row = {}
    ok, _ = _held_pair(row, True, False, SIZES, _fds([20] * 6, value=1e-3), "y")
    assert ok is False and "misses" in row["held"]["why"]


def test_held_input_count_that_grows_as_the_step_shrinks_fails():
    ok, _ = _held_pair({}, True, False, SIZES, _fds([3, 5, 2, 1, 0, 0]), "y")
    assert ok is False


def test_discrete_output_needs_whole_numbers():
    ok, cols = _held_pair({}, False, True, SIZES, _fds([7] * 6, integral=True), "y")
    assert ok and len(cols) == 7
    ok, _ = _held_pair({}, False, True, SIZES, _fds([7] * 6, integral=False), "y")
    assert ok is False


def test_forward_that_never_moves_is_left_to_the_ordinary_rows():
    assert _held_pair({}, True, False, SIZES, _fds([0] * 6), "y") == (None, ())


def test_integral():
    assert _integral(np.array([1.0, 55.0, 1e10]))
    assert not _integral(np.array([1.0, 1.5]))
    assert not _integral(np.array([np.nan]))


def test_verdict_fails_a_failing_held_pair():
    # the row's own gates only (a toy row, not the installed step: no record of the step is expected of it)
    rows_only = {"rows": (), "composed": False}
    slot = {"slot": "s", "tl_vs_fd_worst_dev": 1e-9, "dot": {"rel": 0.0, "rel_pair": 0.0},
            "held_pairs_failing": ["p -> y: why"]}
    assert verdict({"slots": [slot]}, expected=rows_only)
    slot.pop("held_pairs_failing")
    assert not verdict({"slots": [slot]}, expected=rows_only)
