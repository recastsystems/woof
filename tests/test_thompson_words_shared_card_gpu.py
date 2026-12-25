"""Two ranks on one card read the Thompson tables and the step length the other rank wrote, not the memory before it.

THE BREAKAGE THIS PREVENTS (mp_physics = 28, a card named twice in ``[devices]``): vapour 0.47 g/kg and temperature 0.63 K
off one card after two steps; with nothing delayed, three of four runs differed from the first step on.
"""
import pytest

pytestmark = pytest.mark.gpu
cp = pytest.importorskip("cupy")

from woof.core import thompson_f32  # noqa: E402


@pytest.fixture
def busy():
    """Queue about a second of work on the current stream."""
    spin = cp.ElementwiseKernel("float32 x, int32 n", "float32 y",
                                "y = x; for (int k = 0; k < n; ++k) y = sinf(y) + 1.0f;", "gpuwm_test_spin")
    x = cp.ones(4_000_000, cp.float32)
    spin(x, 1)
    cp.cuda.Device().synchronize()
    return lambda: spin(x, 20_000)


def test_the_second_rank_waits_for_the_tables(busy):
    table = cp.arange(200_000, dtype=cp.float64) + 1.0
    cp.cuda.Device().synchronize()
    first, second = cp.cuda.Stream(), cp.cuda.Stream()
    with first:
        busy()
        thompson_f32._binary32_table(table)
    with second:
        read = thompson_f32._binary32_table(table) + 0.0
        second.synchronize()
        assert bool((read == table.astype(cp.float32)).all())


def test_the_second_rank_waits_for_the_step_length(busy):
    first, second = cp.cuda.Stream(), cp.cuda.Stream()
    for dt in (1.0, 2.0):
        with first:
            busy()
            with thompson_f32.graph_step(dt, ()) as word:
                word.copy()
        with second:
            with thompson_f32.graph_step(dt, ()) as word:
                read = word.copy()
            second.synchronize()
            assert float(read[0]) == dt
