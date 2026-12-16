"""--max-vram-gib bounds the card, not CuPy's pool (WOOF-RDA 1.2.5).

On an RTX 5090 the analysis holds 9.7 GiB outside CuPy's pool (context, modules, the driver's per-thread kernel stack),
so a budget that bounded the pool only filled the card with tape and the first adjoint sweep ran out of memory
(125,667 cells at 29 and at 22 GiB, 16 Dec 2026). These tests drive the engine's own placement and enforcement code
with a stand-in pool and card reading; no card is used.
"""
from __future__ import annotations

import types
from unittest import mock

import pytest

pytest.importorskip("cupy")
pytest.importorskip("woof.hex")

from woof_rda.engines.fourdvar import hbm_adjoint_engine as H  # noqa: E402

GIB = 1024 ** 3


class _Pool:
    def __init__(self, used, total):
        self.used, self.total, self.freed = int(used * GIB), int(total * GIB), 0

    def used_bytes(self):
        return self.used

    def total_bytes(self):
        return self.total

    def free_all_blocks(self):
        self.freed += 1
        self.total = self.used


def _engine(budget_gib, cells, frac=0.90):
    eng = object.__new__(H.HbmFirstCompiledAdjointEngine)
    eng.max_vram_bytes = int(budget_gib * GIB)
    eng.hbm_snap_cap_bytes = int(budget_gib * GIB * frac)
    eng.strict_hbm = False
    eng._scratch_cells = cells
    eng._arena_alloc = lambda *a, **k: None
    eng.hbm_snap_hits = eng.hbm_snap_bytes_total = 0
    return eng


def _cp(pool, card_gib, outside_gib):
    used = pool.total + int(outside_gib * GIB)
    runtime = types.SimpleNamespace(memGetInfo=lambda: (int(card_gib * GIB) - used, int(card_gib * GIB)))
    memory = types.SimpleNamespace(OutOfMemoryError=MemoryError)
    return types.SimpleNamespace(get_default_memory_pool=lambda: pool, ndarray=object, ascontiguousarray=lambda a: a,
                                 cuda=types.SimpleNamespace(runtime=runtime, memory=memory))


class _Arr:
    def __init__(self, gib):
        self.nbytes, self.shape, self.dtype = int(gib * GIB), (1,), "float32"
        self.flags = types.SimpleNamespace(c_contiguous=True)

    def copy(self):
        return "on the card"


def _place(eng, pool, card, outside, gib=0.1):
    with mock.patch.object(H, "cp", _cp(pool, card, outside)):
        return eng._copy_to_hbm(_Arr(gib))


def test_a_snapshot_spills_when_the_card_is_full_outside_the_pool():
    # the failed run: budget 29 GiB, 17 GiB live in the pool, 9.7 GiB outside it, one step's scratch still to come
    assert _place(_engine(29.0, 125_667), _Pool(17.0, 19.0), 31.84, 9.7) is None
    # the same pool with nothing outside it has room
    assert _place(_engine(29.0, 125_667), _Pool(17.0, 19.0), 31.84, 0.0) == "on the card"


def test_a_96gb_card_at_its_default_budget_keeps_its_tape_on_the_card():
    assert _place(_engine(88.0, 148_218), _Pool(70.0, 72.0), 95.6, 10.4) == "on the card"


def test_cached_blocks_go_back_when_the_card_is_over_the_budget():
    eng, pool = _engine(29.0, 125_667), _Pool(17.0, 21.0)
    with mock.patch.object(H, "cp", _cp(pool, 31.84, 9.7)):
        eng._outside_pool_bytes()
        eng._enforce_vram_budget()
    assert pool.freed == 1 and pool.total == pool.used
