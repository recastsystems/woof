"""woof.ad.compact on a card: ascending, repeatable indices, and scatter_add is gather's adjoint.

Breakage this prevents: an active-column list in a different order on another
run or card would make a compacted adjoint unrepeatable, and a scatter that is
not the exact adjoint of the gather would make every compacted gradient wrong
while the uncompacted one stays right.  (The archive's compiled compaction
library needed an nvcc no newer than the driver and failed to load at home;
these are CuPy built-ins.)
"""
import numpy as np

from conftest import requires_gpu


@requires_gpu
def test_active_index_is_ascending_and_repeatable():
    import cupy as cp
    from woof.ad import compact
    rng = np.random.default_rng(4)
    for n in (1, 255, 257, 100_003):
        for mask in (rng.random(n) < 0.3, np.zeros(n, bool), np.ones(n, bool)):
            m = cp.asarray(mask.astype(np.uint8))
            first = compact.active_index(m)
            second = compact.active_index(m)
            assert first.get().tolist() == np.flatnonzero(mask).tolist()
            assert first.get().tobytes() == second.get().tobytes()


@requires_gpu
def test_scatter_add_is_the_adjoint_of_gather():
    import cupy as cp
    from woof.ad import compact
    rng = np.random.default_rng(5)
    n, nz = 4097, 40
    mask = rng.random(n) < 0.25
    index = compact.active_index(cp.asarray(mask.astype(np.uint8)))
    x = cp.asarray(rng.standard_normal((nz, n)))
    a = cp.asarray(rng.standard_normal((nz, int(index.size))))
    lhs = float(cp.sum(compact.gather(x, index) * a))
    g = cp.zeros_like(x)
    compact.scatter_add(g, index, a)
    rhs = float(cp.sum(x * g))
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))
    g2 = cp.zeros_like(x)
    compact.scatter_add(g2, index, a)
    assert g.get().tobytes() == g2.get().tobytes()
    assert float(cp.abs(g[:, ~cp.asarray(mask)]).max()) == 0.0
