# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 window gives back the pinned host memory of its reverse's tape when the reverse ends
(woof.hex.ad.compiled.tape.release_pinned_pool, woof.hex.ad.gfs_v17_window._gives_back_pinned_tape).

THE BREAKAGE THIS PREVENTS (a benchmark run, 18 Dec 2026, a 96 GB card on a host of 63,760 MiB, no swap):
param-grad --suite gfs_v17 at 60 km x1.163842, 1 step. The reverse spilled about 25 GB of its tape into pinned host
memory (the tape keeps 15 per cent of the card's free memory on the card) and finished; the slabs stayed held for
reuse, and the check's first comparison forward, which needs no tape, added its anonymous memory on top of them. The
kernel ended the run 11 s after its last gradient line: anon-rss 36,394,404 kB, shmem-rss 25,708,128 kB.
"""
from __future__ import annotations

import weakref

import numpy as np
import pytest

pytest.importorskip("cupy")  # the tape imports it; no card is used

from woof.hex.ad import gfs_v17_window as W  # noqa: E402
from woof.hex.ad.compiled import tape as T  # noqa: E402


class _Event:
    def __init__(self):
        self.synced = 0

    def synchronize(self):
        self.synced += 1


class _PinnedPool:
    def __init__(self):
        self.freed = 0

    def free_all_blocks(self):
        self.freed += 1


def test_the_reuse_list_is_emptied_its_copies_waited_for_and_cupys_cached_pinned_blocks_freed(monkeypatch):
    pool = _PinnedPool()
    monkeypatch.setattr(T.cp, "get_default_pinned_memory_pool", lambda: pool)
    one, two = _Event(), _Event()
    slabs = [np.zeros(1000, np.uint8), np.zeros(24, np.uint8), np.zeros(8, np.uint8)]
    refs = [weakref.ref(s) for s in slabs]
    monkeypatch.setattr(T, "_PINNED_POOL", [(0, one, slabs[0]), (0, [two, None], slabs[1]), slabs[2]])
    del slabs
    assert T.pinned_pool_bytes() == 1032
    assert T.release_pinned_pool() == 1032
    assert T._PINNED_POOL == [] and T.pinned_pool_bytes() == 0
    assert one.synced == 1 and two.synced == 1 and pool.freed == 1
    # nothing the release held keeps a slab alive, the last one included: CuPy frees only blocks nobody refers to
    assert all(r() is None for r in refs)
    assert T.release_pinned_pool() == 0 and pool.freed == 2


class _Reverses:
    """Two reverses as the window has them: run_ad_many may call run_ad (a batch of one)."""

    def __init__(self):
        self.held_during = []

    @W._gives_back_pinned_tape
    def run_ad(self, seed, fail=False):
        self.held_during.append(self.__dict__.get("_reverse_depth"))
        if fail:
            raise MemoryError("out of card memory")
        return seed

    @W._gives_back_pinned_tape
    def run_ad_many(self, seeds):
        return [self.run_ad(s) for s in seeds]


def test_the_outermost_reverse_gives_the_pinned_tape_back_when_it_ends_or_fails(monkeypatch):
    released = []
    monkeypatch.setattr(T, "release_pinned_pool", lambda: released.append(1) or 4096)
    r = _Reverses()
    assert r.run_ad("a") == "a" and len(released) == 1
    assert r.run_ad_many(["b", "c", "d"]) == ["b", "c", "d"]
    assert len(released) == 2                    # once, when the batch ended: its seeds' reverses reuse the slabs
    assert r.held_during == [1, 2, 2, 2] and r._reverse_depth == 0
    with pytest.raises(MemoryError):
        r.run_ad("e", fail=True)
    assert len(released) == 3 and r._reverse_depth == 0 and r.pinned_released_bytes == 4096


def test_the_window_s_reverses_are_the_ones_that_give_it_back():
    for name in ("run_ad", "run_ad_many"):
        method = getattr(W.Window, name)
        assert method.__wrapped__.__qualname__ == f"Window.{name}"
        assert method.__code__ is not method.__wrapped__.__code__
