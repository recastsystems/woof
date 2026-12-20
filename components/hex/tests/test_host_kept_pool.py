"""host_parallel.run_blocks on a kept pool of host threads: same bytes, every block done, nested calls safe."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from woof.hex import host_parallel as hp


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(hp, "MIN_PARALLEL_ELEMENTS", 16)
    monkeypatch.setattr(hp, "MIN_BLOCK_COLUMNS", 8)
    monkeypatch.setenv("WOOF_HEX_HOST_COPY_THREADS", "4")
    monkeypatch.delenv("WOOF_HEX_HOST_POOL", raising=False)


@pytest.mark.parametrize("pool", ["1", "0"])
def test_copy_into_writes_the_same_bytes(small, monkeypatch, pool):
    monkeypatch.setenv("WOOF_HEX_HOST_POOL", pool)
    source = np.random.default_rng(3).standard_normal((7, 1001)).astype(np.float32)
    source.view(np.uint32)[0, :5] = [0x7FC00001, 0x7FC12345, 0x00000001, 0x80000000, 0xFF800000]
    target = np.empty_like(source)
    hp.copy_into(target, source)
    assert target.tobytes() == source.tobytes()
    assert hp.transposed_copy(source, (1, 0)).tobytes() == np.transpose(source).copy().tobytes()


def test_the_pool_is_kept_across_calls(small):
    hp._POOLS.clear()
    names = set()

    def record(block):
        names.add(threading.current_thread().name)

    hp.run_blocks(record, 256, elements=256)
    first = dict(hp._POOLS)
    hp.run_blocks(record, 256, elements=256)
    assert hp._POOLS == first and list(first) == [4]
    assert names and all(name.startswith("hex-host-copy") for name in names)


def test_switch_off_keeps_no_pool(small, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HOST_POOL", "0")
    hp._POOLS.clear()
    hp.run_blocks(lambda block: None, 256, elements=256)
    assert hp._POOLS == {}


def test_every_block_finishes_before_the_first_failure_is_raised(small):
    done = []
    gate = threading.Event()
    starts = [block.start for block in hp.column_blocks(256, 4)]
    assert len(starts) > 3

    def work(block):
        if block.start == starts[0]:
            gate.wait(5)
            raise RuntimeError("first block")
        if block.start == starts[1]:
            gate.set()
            raise KeyError("second block")
        done.append(block.start)

    with pytest.raises(RuntimeError, match="first block"):
        hp.run_blocks(work, 256, elements=256)
    assert sorted(done) == starts[2:]


def test_a_nested_call_from_a_pool_thread_completes(small):
    out = np.zeros((4, 512), dtype=np.float32)
    source = np.arange(out.size, dtype=np.float32).reshape(out.shape)

    def outer(block):
        hp.copy_into(out[:, block], source[:, block].copy())

    finished = threading.Event()

    def run():
        hp.run_blocks(outer, 512, elements=out.size)
        finished.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(20)
    assert finished.is_set()
    assert out.tobytes() == source.tobytes()
