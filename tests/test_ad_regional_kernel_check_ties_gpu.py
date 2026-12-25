# SPDX-License-Identifier: Apache-2.0
"""The per-kernel check differences the hail duration only where it has a derivative.

The hail duration of a column is the longest of its 3 x 3 neighbours' previous durations plus a step.  Durations are
whole steps, so neighbours tie: at a tie the longest of them has no derivative (a kink), and a central difference
along white noise reads the mean of the tied directions' largest and smallest, while the tangent-linear takes one of
them.  At 192 x 192 x 50 the check read -0.445 of the tangent-linear at every size and failed the kernel
(docs/adjoint.md, 'Single-precision derivative'); the derivative itself is right wherever the longest is one
neighbour.  The check now leaves the tied columns out and says how many.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu


def _capture(olddur):
    import cupy as cp
    from woof.core.kernels import get_kernel
    ny, nx = olddur.shape
    ones = cp.ones((ny, nx), cp.float32)
    pre = (ones, ones.copy(), cp.asarray(olddur, dtype=cp.float32), cp.zeros((ny, nx), cp.float32), np.int32(nx),
           np.int32(ny), np.float32(15.0), np.int32(0), np.int32(0))
    return {"kind": "raw", "launch": get_kernel("hail", "hail_duration"), "module": "hail",
            "meta": {"grid": ((nx * ny + 127) // 128,), "block": (128,)}, "outputs": [3], "floats": [0, 1, 2, 3],
            "pre_args": pre, "keys": {}}


def _check(olddur):
    from woof.ad.regional import gates
    from woof.ad.regional.families.dycore_core.handlers import JVP_HANDLERS
    return gates.kernel_difference_tests({"hail_duration": _capture(olddur)}, JVP_HANDLERS,
                                         precision="f64")["hail_duration"]


@requires_gpu
def test_durations_in_whole_steps_tie_and_the_check_leaves_the_ties_out():
    rng = np.random.default_rng(5)
    olddur = 15.0 * rng.integers(0, 4, size=(48, 48))           # whole steps: ties in most 3 x 3 neighbourhoods
    row = _check(olddur)
    assert row["outcome"] == "pass", row
    assert row["kinks"] > 0, row


@requires_gpu
def test_durations_with_no_ties_pass_with_no_column_left_out():
    rng = np.random.default_rng(6)
    olddur = 15.0 * rng.permutation(48 * 48).reshape(48, 48)    # whole steps, every one different
    row = _check(olddur)
    assert row["outcome"] == "pass", row
    assert row.get("kinks", 0) == 0, row
