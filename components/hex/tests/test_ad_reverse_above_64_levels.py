# SPDX-License-Identifier: Apache-2.0
"""The column reverses of the dynamics answer above 64 levels.

THE BREAKAGE THIS PREVENTS (up to 0.7.15): three of them (weight of the moist air, vertical transport, coefficients of the sound waves)
returned at once above 64 levels and left a zero, so a gradient on 65 levels or more lacked those parts without a word."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

KERNELS = Path(__file__).resolve().parents[1] / "../../woof/hex/ad/compiled/kernels/mpas_dycore_fast_gather_2_ad.cu"


def test_no_reverse_has_a_level_limit_of_its_own():
    assert re.findall(r"nlev > \d\d+", KERNELS.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("levels", [59, 64, 65, 127])
def test_the_reverse_of_the_moist_air_weight_is_its_transpose(levels):
    cp = pytest.importorskip("cupy")
    try:
        cards = cp.cuda.runtime.getDeviceCount()
    except Exception:
        cards = 0
    if not cards:
        pytest.skip("needs a CUDA card")
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as FG
    rng, cells, kinds = np.random.default_rng(1), 40, 3
    q = (rng.random((kinds, levels, cells)) * 1e-2).astype(np.float32)
    dq = rng.standard_normal(q.shape)
    y_total, y_cqw = rng.standard_normal((2, levels, cells))
    y_cqw[0] = 0.0

    def forward(water):
        total = water.sum(axis=0)
        return total, np.concatenate([np.ones((1, cells)), 1.0 / (1.0 + 0.5 * (total[1:] + total[:-1]))])

    h = 1e-6
    up, down = forward(q.astype(np.float64) + h * dq), forward(q.astype(np.float64) - h * dq)
    want = sum(float((y * (a - b)).sum()) for y, a, b in zip((y_total, y_cqw), up, down)) / (2 * h)
    out = cp.zeros(q.shape, cp.float64)
    module = cp.RawModule(code=KERNELS.read_text(encoding="utf-8"), options=FG._compile_opts("f64", FG._bucket_nlev(levels)),
                          backend="nvrtc")
    grid, block = FG._g1d(cells)
    module.get_function("fast_moist_cell_coeffs_ad")(grid, block, (
        np.int32(levels), np.int32(cells), np.int32(kinds), cp.asarray(q), cp.asarray(y_total), cp.asarray(y_cqw), out))
    assert float((cp.asnumpy(out) * dq).sum()) == pytest.approx(want, rel=1e-6)
