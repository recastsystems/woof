# SPDX-License-Identifier: Apache-2.0
"""The per-kernel check differences the rain fallout only where its whole substep count holds.

``thompson_rain_sediment_levels_64_with_presence`` splits the step into as many whole substeps as a column's fastest
fall over its level depth needs.  When a move of the start changes that number (or the top level rain falls from),
the column's rain jumps; a central difference across the jump reads it as slope, and the derivative, which holds the
numbers, as the forecast does between jumps, was failed for it (0.95 to 0.98 at 192 x 192 x 50, docs/adjoint.md).
With levels tens of metres deep at the ground and dt 15 s many columns switch; with dt 0.5 s none can, and the same
kernel passes at 1.000.  The check now leaves out, at each size, the columns whose numbers changed, and counts them.
"""
from __future__ import annotations

import numpy as np

from conftest import requires_gpu

NAME = "thompson_rain_sediment_levels_64_with_presence"


def _check(dt):
    import cupy as cp
    from woof.core.kernels import get_kernel
    from woof.ad.regional import gates
    from woof.ad.regional.families.thompson_mp.handlers import JVP_HANDLERS
    nz, ny, nx = 50, 192, 192
    rng = np.random.default_rng(3)
    z = np.linspace(0, 1, nz)[:, None, None]
    dz = (np.linspace(40.0, 600.0, nz)[:, None, None] * np.ones((1, ny, nx))).astype(np.float32)
    t = (300.0 - 70.0 * z + rng.normal(0, 0.3, (nz, ny, nx))).astype(np.float32)
    p = (100000.0 * np.exp(-2.2 * z) + rng.normal(0, 5, (nz, ny, nx))).astype(np.float32)
    qv = (0.016 * np.exp(-4 * z) + 1e-5).astype(np.float32) * np.ones((1, ny, nx), np.float32)
    rain = (rng.random((1, ny, nx)) < 0.6) * np.exp(-((z - 0.3) / 0.15) ** 2)
    qr = (rain * 10 ** rng.uniform(-5.5, -2.5, (nz, ny, nx))).astype(np.float32)
    qr[qr < 1e-9] = 0.0
    nr = np.where(qr > 0, qr * 10 ** rng.uniform(6.5, 8.5, (nz, ny, nx)), 0.0).astype(np.float32)
    rho = 0.622 * p / (287.04 * t * (np.maximum(qv, 1e-10) + 0.622))
    carried = np.where(qr > 1e-12, rho, 0.0).astype(np.float32)
    pre = tuple(cp.asarray(a) for a in (qr, nr, t, p, qv, carried, dz)) + (
        cp.zeros((ny, nx), cp.float32), cp.zeros((ny, nx), cp.float32), np.int32(1), np.float32(dt), np.int32(nz),
        np.int32(ny), np.int32(nx))
    capture = {"kind": "raw", "launch": get_kernel("thompson", NAME), "module": "thompson",
               "meta": {"grid": ((nx * ny + 7) // 8,), "block": (8, 64)}, "outputs": [0, 1, 7, 8],
               "floats": [0, 1, 2, 3, 4, 6, 7, 8], "pre_args": pre, "keys": {}}
    return gates.kernel_difference_tests({NAME: capture}, JVP_HANDLERS, precision="f64")[NAME]


@requires_gpu
def test_columns_whose_substeps_change_are_left_out_and_the_fallout_passes():
    row = _check(15.0)          # before: "not judged", ratios 68, 31, -2.8, 346, 755 ... (jumps read as slope)
    assert row["outcome"] == "pass", row
    assert max(row["switched"]) > 0, row


@requires_gpu
def test_with_one_substep_everywhere_no_column_is_left_out():
    row = _check(0.5)
    assert row["outcome"] == "pass", row
    assert max(row["switched"]) == 0, row
