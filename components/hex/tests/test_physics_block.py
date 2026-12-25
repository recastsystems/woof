"""The column schemes of a default run borrow one block of card memory (woof.hex.physics_block)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex import physics_block


class Pool:
    def free_all_blocks(self):
        pass


@pytest.fixture
def card(monkeypatch):
    """A stand-in for CuPy whose current stream the test moves."""
    stream = NS(ptr=7, is_capturing=lambda: False)
    cp = NS(__name__="cupy", empty=lambda n, dtype=np.uint8: np.zeros(n, dtype=dtype),
            get_default_memory_pool=lambda: Pool(),
            cuda=NS(Device=lambda: NS(id=0), get_current_stream=lambda: stream))
    monkeypatch.setattr("woof.hex.mpasphys.binary32_source.form", lambda numerics=None: "fast")
    monkeypatch.delenv(physics_block.KNOB, raising=False)
    physics_block.release()
    yield cp, stream
    physics_block.release()


def test_schemes_that_run_in_turn_hold_the_larger_area_not_the_sum(card):
    cp, _ = card
    with physics_block.work_area(cp, "MYNN-EDMF", 40 << 20) as lease:
        first = lease.take(40 << 20)
    with physics_block.work_area(cp, "TEMPO") as lease:
        a, b = lease.array((1 << 20,), np.float32), lease.array((3, 5), np.int32)
        assert a.nbytes == 4 << 20 and b.shape == (3, 5) and not np.shares_memory(a, b)
        assert np.shares_memory(first, a)
    [row] = physics_block.receipt()
    assert row["capacity_bytes"] == 40 << 20 and row["overflow_bytes"] == 0


def test_two_schemes_at_once_are_refused(card):
    cp, _ = card
    with physics_block.work_area(cp, "MYNN-EDMF", 1 << 20):
        with pytest.raises(RuntimeError, match="MYNN-EDMF"):
            with physics_block.work_area(cp, "TEMPO"):
                pass


def test_each_stream_has_its_own_block(card):
    cp, stream = card
    with physics_block.work_area(cp, "MYNN-EDMF", 1 << 20) as lease:
        mine = lease.take(1 << 20)
        stream.ptr = 8
        with physics_block.work_area(cp, "MYNN-EDMF", 1 << 20) as other:
            assert not np.shares_memory(mine, other.take(1 << 20))
        stream.ptr = 7


def test_radiation_borrows_only_what_another_scheme_already_holds(card):
    cp, _ = card
    with physics_block.radiation(cp, 1 << 20) as block:
        assert block is None                          # no scheme of this run keeps an area: the batch comes from the pool
    with physics_block.work_area(cp, "MYNN-EDMF", 2 << 20):
        pass
    with physics_block.radiation(cp, 5 << 20) as block:
        from woof.core.transient_block import scratch_lease
        lease, owned = scratch_lease("rrtmg_sw")
        assert owned and lease.take(5 << 20).nbytes == 5 << 20 and block.capacity == 5 << 20
    assert block.active is None                       # closed with the scope, so the next scheme is not refused


@pytest.mark.parametrize("form, knob, on", [("fast", None, True), ("fast", "0", False), ("fast64", None, False),
                                            ("strict", None, False), ("strict", "1", False)])
def test_other_forms_keep_their_own_areas(monkeypatch, form, knob, on):
    monkeypatch.setattr("woof.hex.mpasphys.binary32_source.form", lambda numerics=None: form)
    monkeypatch.delenv(physics_block.KNOB, raising=False)
    if knob is not None:
        monkeypatch.setenv(physics_block.KNOB, knob)
    assert physics_block.enabled() is on


def test_one_kernel_solver_takes_a_quarter_of_the_shortwave_batch():
    """The ordinary pair's per-g-point work arrays are the batch's largest item, and the one-kernel solver has none."""
    from woof.hex.mpasphys import rrtmg_sw_v842 as sw
    pair, one = sw._solver_bytes(2816, 60, False), sw._solver_bytes(2816, 60, True)
    assert pair - one == sw._pair_bytes(2816, 60) == 4 * 2816 * 112 * (22 * 61 + 1)
    assert 0 < one < pair / 2
