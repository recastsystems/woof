# SPDX-License-Identifier: Apache-2.0
"""TEMPO's kept-tape sweep over columns of like length (woof.hex.ad.tempo_sweep): the words of woof's own sweep, in
fewer and fuller launches, inside the card's room."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.ad import gfs_v17_coupled as C
from woof.hex.ad import tempo_sweep as S

phase2 = pytest.importorskip("woof.ad.tempo_gfs.phase2")
runtime = pytest.importorskip("woof.ad.tempo_gfs.runtime")
NZ, NCOL = 4, 1500


class _OutOfMemory(RuntimeError):
    pass


class _Cp:
    """numpy under cupy's names, on a card with ``left`` bytes free."""

    def __init__(self, left):
        self.cuda = NS(runtime=NS(memGetInfo=lambda: (left, left)), memory=NS(OutOfMemoryError=_OutOfMemory))
        self.get_default_memory_pool = lambda: NS(free_bytes=lambda: 0, get_limit=lambda: 0, used_bytes=lambda: 0)
        self.asnumpy = np.asarray

    def __getattr__(self, name):
        return getattr(np, name)


class _Twin:
    """A linear column twin with a tape as long as the column's own count, which refuses a tile its buffer is short
    for as the real one does (it would launch again)."""
    col_bytes = work_bytes = 64

    def __init__(self, fails_above=None):
        rng = np.random.default_rng(2)
        self.ops = rng.integers(100, 100_000, NCOL)
        self.a = rng.standard_normal((len(runtime.IN_FIELDS) * NZ, NCOL))
        self.b = rng.standard_normal((len(runtime.OUT_FIELDS) * NZ + len(runtime.OUT_SURFACE), NCOL))
        self._slab_ops = self._slab_nb = self._slab_np = 0
        self.tiles, self.fails_above = [], fails_above

    def record(self, fields, ctx, cols, keep=True):
        cols = np.asarray(cols)
        n = self.ops[cols]
        counts = np.stack([n + len(runtime.IN_FIELDS) * NZ + 1, 0 * n, 0 * n, 0 * n, n // 2, n], axis=1)
        if keep:
            if self.fails_above is not None and len(cols) > self.fails_above:
                raise _OutOfMemory("no room")
            self.tiles.append(cols.copy())
            if self._slab_ops:
                assert self._slab_ops >= n.max() and self._slab_nb >= (n // 2).max() and self._slab_np >= n.max()
        return {"counts": counts, "cols": cols, "nout": self.b.shape[0]}

    def adj(self, rec, yb):
        c = rec["cols"]
        return self.a[:, c] * (self.b[:, c] * yb).sum(axis=0)

    def tl(self, rec, xd):
        c = rec["cols"]
        return self.b[:, c] * (self.a[:, c] * xd).sum(axis=0)


def _phase2(monkeypatch, *, left=10**12, **kw):
    cp = _Cp(left)
    monkeypatch.setattr(S, "_cp", lambda: cp)
    monkeypatch.setattr(C, "_cp", lambda: cp)
    return NS(tw=_Twin(**kw), ctx=None, tile=64, release=lambda: None)


def _inputs(adjoint, seeded=None):
    rng = np.random.default_rng(5)
    f = {k: rng.standard_normal((NZ, NCOL)) for k in runtime.IN_FIELDS}
    x = {k: rng.standard_normal((NZ, NCOL)) for k in (runtime.OUT_FIELDS if adjoint else runtime.IN_FIELDS)}
    if adjoint:
        x["sfc"] = {k: rng.standard_normal(NCOL) for k in runtime.OUT_SURFACE}
        if seeded is not None:
            mask = np.isin(np.arange(NCOL), seeded)
            x = {k: ({a: b * mask for a, b in v.items()} if k == "sfc" else v * mask) for k, v in x.items()}
    return f, x


def _same(a, b):
    flat = lambda d: {**{k: v for k, v in d.items() if k != "sfc"}, **d.get("sfc", {})}
    a, b = flat(a), flat(b)
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k


@pytest.mark.parametrize("adjoint", [True, False])
def test_the_like_length_sweep_gives_the_words_of_the_twin_s_own(monkeypatch, adjoint):
    p = _phase2(monkeypatch)
    f, x = _inputs(adjoint)
    own = phase2.TempoPhase2._sweep(p, f, x, adjoint)
    p.tw.tiles.clear()
    _same(S.sweep(p, f, x, adjoint, widest=400), own)
    assert [len(t) for t in p.tw.tiles] == [400, 400, 400, 300]
    assert sorted(np.concatenate(p.tw.tiles)) == list(range(NCOL))
    longest = [p.tw.ops[t].max() for t in p.tw.tiles]
    assert longest == sorted(longest, reverse=True) and p.tile == 64


def test_the_adjoint_leaves_out_the_columns_no_seed_reaches(monkeypatch):
    p = _phase2(monkeypatch)
    f, x = _inputs(True, seeded=[3, 700, 1499])
    own = phase2.TempoPhase2._sweep(p, f, x, True)
    p.tw.tiles.clear()
    _same(S.sweep(p, f, x, True), own)
    assert sorted(np.concatenate(p.tw.tiles)) == [3, 700, 1499]
    f, x = _inputs(True, seeded=[])
    p.tw.tiles.clear()
    assert all((v == 0).all() for v in S.sweep(p, f, x, True).values()) and p.tw.tiles == []


def test_a_tile_is_as_wide_as_the_card_s_room_holds_at_its_longest_column():
    ops = np.array([1000, 900, 500, 400, 300, 10, 10, 10])
    tiles = S.tiles_of(ops, ops // 2, ops, fixed=100, left=3 * S.column_bytes(1000, 500, 1000, 100)[1], widest=4)
    assert tiles[0] == slice(0, 3) and tiles[-1].stop == len(ops)
    assert all(a.stop == b.start for a, b in zip(tiles, tiles[1:])) and max(t.stop - t.start for t in tiles) <= 4
    assert S.tiles_of(ops, ops, ops, fixed=0, left=1) == [slice(i, i + 1) for i in range(8)]


def test_a_tile_that_finds_no_room_is_taken_again_in_half_tiles(monkeypatch):
    p = _phase2(monkeypatch, fails_above=100)
    f, x = _inputs(True)
    p.tw.fails_above = None
    own = phase2.TempoPhase2._sweep(p, f, x, True)
    p.tw.fails_above = 100
    p.tw.tiles.clear()
    _same(S.sweep(p, f, x, True, widest=400), own)
    assert max(len(t) for t in p.tw.tiles) == 100 and sorted(np.concatenate(p.tw.tiles)) == list(range(NCOL))
    p.tw.fails_above = 1
    with pytest.raises(_OutOfMemory):
        S.sweep(p, f, x, True)


def test_only_the_generated_twin_takes_the_sweep():
    """The binary32 analytical twin sizes its own arena and keeps its own sweep."""
    p = NS(tw=_Twin(), tile=512)
    assert S.install(p) is p and callable(p._sweep)
    other = NS(tw=NS(record=None, adj=None, tl=None), tile=163842)
    assert not hasattr(S.install(other), "_sweep")


def test_every_kernel_of_the_twin_is_launched_one_column_a_block():
    """The 8.6 to 8.9 build of the twin loses operations where one warp's columns branch apart, and every launch is
    as long as its warp's slowest column.  The columns covered are those woof asked for."""
    seen = []
    twin = NS(**{name: (lambda grid, block, args, _n=name, **kw: seen.append((_n, grid, block, args))) for name in S.KERNELS})
    S.one_thread_blocks(S.one_thread_blocks(twin))
    for name in S.KERNELS:
        getattr(twin, name)((16,), (32,), ("a",))
    assert seen == [(name, (512,), (1,), ("a",)) for name in S.KERNELS]
    assert runtime.AD_BLOCK >= 1     # woof's own build word is left alone: its ready-made images stay usable


def test_the_twin_s_kernel_names_are_gpuwm_s():
    """A kernel woof renames or adds would be launched 32 columns a block again without a word."""
    import inspect
    import re
    names = set(re.findall(r"self\.(_kern_\w+) = ", inspect.getsource(runtime.TempoGfsTwin)))
    assert names == set(S.KERNELS)
