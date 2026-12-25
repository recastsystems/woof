"""The kernel of the strongest 10 m wind on a card: every cell's running maximum, float32, against the host's."""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex import wind_max

pytestmark = pytest.mark.gpu


def test_the_kernel_holds_the_largest_speed_of_every_step():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no card")
    rng = np.random.default_rng(20261216)
    n, extent = 100_003, 100_010                      # not a whole number of blocks, and words past the computed cells
    wind = wind_max.for_arwen(cp, n_cells=n, n_out=extent)
    expected = np.zeros(extent, np.float32)
    for _ in range(4):
        u, v = (rng.normal(0, 12, extent).astype(np.float32) for _ in range(2))
        wind.update(cp.asarray(u), cp.asarray(v))
        expected[:n] = np.maximum(expected[:n], np.hypot(u[:n], v[:n]))
    assert wind.error is None
    words = wind.take(lead_seconds=3600.0)[wind_max.NAME]
    np.testing.assert_allclose(words, expected, rtol=3e-7)
    assert not words[n:].any() and not cp.asnumpy(wind.most).any()
