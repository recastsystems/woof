"""The MYNN-EDMF resident-arena choice counts this process's idle CuPy pool bytes (bl_mynnedmf_v611.arena_memory)."""
from types import SimpleNamespace

import pytest

from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as mynn

GIB = 1 << 30


def fake_cp(free, total, idle):
    pool = SimpleNamespace(free_bytes=lambda: idle)
    runtime = SimpleNamespace(memGetInfo=lambda: (free, total))
    return SimpleNamespace(cuda=SimpleNamespace(runtime=runtime), get_default_memory_pool=lambda: pool)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_MYNNEDMF_IDLE_POOL", raising=False)
    monkeypatch.delenv("WOOF_HEX_MEMBER_MEMORY", raising=False)
    monkeypatch.delenv("WOOF_HEX_MYNNEDMF_RESIDENT_MB", raising=False)


def test_idle_pool_bytes_count_toward_the_whole_arena():
    # The measured shape: a 32 GB card, ~9.5 GiB free at the driver, the 2 GiB arena idle in the pool.
    cp = fake_cp(free=int(9.5 * GIB), total=32 * GIB, idle=2 * GIB)
    batch = 2 * GIB - (1 << 20)
    assert mynn.resident_arena_bytes(batch, mynn.card_memory(cp)) == mynn.RESIDENT_ARENA_BYTES
    assert mynn.arena_memory(cp) == (int(11.5 * GIB), 32 * GIB)
    assert mynn.resident_arena_bytes(batch, mynn.arena_memory(cp, None, batch)) == batch


def test_idle_bytes_count_only_up_to_the_arena():
    cp = fake_cp(free=6 * GIB, total=32 * GIB, idle=10 * GIB)
    batch = 2 * GIB
    assert mynn.arena_memory(cp, None, batch) == (8 * GIB, 32 * GIB)
    assert mynn.resident_arena_bytes(batch, mynn.arena_memory(cp, None, batch)) == mynn.RESIDENT_ARENA_BYTES


def test_reading_passed_in_gets_the_idle_bytes_once():
    cp = fake_cp(free=5 * GIB, total=32 * GIB, idle=3 * GIB)
    assert mynn.arena_memory(cp, (7 * GIB, 32 * GIB)) == (10 * GIB, 32 * GIB)


@pytest.mark.parametrize("env", [("WOOF_HEX_MYNNEDMF_IDLE_POOL", "0"), ("WOOF_HEX_MEMBER_MEMORY", "shared-card")])
def test_switch_and_shared_card_keep_the_driver_count(monkeypatch, env):
    monkeypatch.setenv(*env)
    cp = fake_cp(free=int(9.5 * GIB), total=32 * GIB, idle=2 * GIB)
    assert mynn.arena_memory(cp) == (int(9.5 * GIB), 32 * GIB)


def test_no_device_reading_stays_none():
    broken = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=None)))
    assert mynn.arena_memory(broken) is None


def test_out_of_memory_falls_back_to_the_bounded_workspace():
    class OOM(Exception):
        pass

    class Workspace:
        def fill(self, value):
            pass

    sizes = []

    def zeros(n, dtype=None):
        sizes.append(n)
        if n > mynn.RESIDENT_ARENA_BYTES:
            raise OOM()
        return Workspace()

    cp = SimpleNamespace(zeros=zeros, uint8="u1", cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=OOM)))
    launched = []

    def kernel(grid, block, args):
        launched.append((int(args[0]), int(args[1])))

    stride, ncols = 1 << 20, 2048
    mynn._launch_arena_batches(cp, kernel, (), None, ncols, ncols, 4, stride, resident_bytes=ncols * stride)
    assert sizes[0] == ncols * stride and sizes[-1] <= mynn.RESIDENT_ARENA_BYTES
    assert sorted(c for first, count in launched for c in range(first, first + count)) == list(range(ncols))
