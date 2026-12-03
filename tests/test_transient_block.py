"""The transient block: leases carve from offset 0, one lease at a time, and
the block grows to the high-water mark at the next lease (CPU, numpy)."""
import numpy as np
import pytest

from woof.core.transient_block import TransientBlock, borrowing, current_block


def test_two_leases_share_the_same_bytes_in_turn():
    block = TransientBlock(np)
    first = block.lease("mynn_pbl", need=4096)
    a = first.array((256,), np.float32)
    first.close()
    second = block.lease("rrtmg_sw")
    b = second.take(1024)
    second.close()
    assert a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
    assert block.capacity >= 4096 and block.grows == 1


def test_a_second_scheme_cannot_lease_an_open_block():
    block = TransientBlock(np)
    held = block.lease("mynn_pbl", need=64)
    with pytest.raises(RuntimeError, match="two schemes would write the same bytes"):
        block.lease("rrtmg_sw")
    held.close()
    block.lease("rrtmg_sw").close()


def test_a_stale_lease_of_the_same_scheme_is_closed_not_refused():
    block = TransientBlock(np)
    block.lease("mynn_pbl", need=64)          # an exception path never closed it
    block.lease("mynn_pbl", need=64).close()


def test_overflow_comes_from_the_pool_and_grows_the_block_next_time():
    block = TransientBlock(np)
    lease = block.lease("rrtmg_sw")
    lease.take(3 << 20)
    lease.close()
    assert block.overflow_bytes == 3 << 20 and block.capacity == 0
    block.lease("mynn_pbl").close()
    assert block.capacity >= 3 << 20 and block.grows == 1


def test_borrowing_scope_is_per_call():
    block = TransientBlock(np)
    assert current_block() is None
    with borrowing(block):
        assert current_block() is block
    assert current_block() is None


def test_an_engine_window_is_shared_by_mcica_and_the_engine_and_closed_by_the_adapter():
    from woof.core.transient_block import close_window, open_window, scratch_lease
    block = TransientBlock(np)
    with borrowing(block):
        window = open_window("rrtmg_sw_window")
        lease, owned = scratch_lease("rrtmg_sw")
        assert lease is window and not owned        # the engine never closes it
        first = window.take(1024)
        second = lease.take(1024)
        assert second.__array_interface__["data"][0] != first.__array_interface__["data"][0]
        close_window(window)
        mynn = block.lease("mynn_pbl")              # the block is free again
        mynn.close()
        lease, owned = scratch_lease("rrtmg_lw")    # no window: a lease of its own
        assert owned
        lease.close()
    assert current_block() is None
