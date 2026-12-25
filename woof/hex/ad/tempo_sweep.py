# SPDX-License-Identifier: Apache-2.0
"""TEMPO's kept-tape sweep over columns of like length.

``TempoPhase2._sweep`` (woof.ad.tempo_gfs) records and reverses the columns in the mesh's order, 512 at a time.  A
launch lasts as long as its longest column, a quiet column records a fraction of a deep one's operations, and the
tape buffer is as long as the longest column for every column of the tile.  :func:`sweep` counts each column's
operations first (one wide launch that keeps nothing), then takes the columns longest first, as many at a time as the
card has room for at that length.  Every column's own words are those of the tile it would have had: a column's record,
tangent and adjoint read no other column.

:func:`one_thread_blocks` launches the twin's kernels with one column a block.  Its columns take different branches, so
32 of them in one warp wait for each other at every branch; 8,192 columns of a 120 km globe took 17 s to record and
reverse in woof's own tiles and blocks, and 2 to 3 s this way.

The adjoint leaves out the columns no seed reaches (their adjoint is zero): near the end of a window that is most of
the globe for a regional measure."""
from __future__ import annotations

import numpy as np

#: the widest tile: past the columns a card runs at once a wider one saves nothing
WIDEST = 8192
#: the share of the free card memory a tile may take
SHARE = 0.75
#: woof's record takes its one-launch path while the tile's buffer is within this
SLAB_BYTES = 11 * 1024**3
#: the generated twin's kernels that run a column a thread
KERNELS = ("_kern_record", "_kern_radii", "_kern_prune_mark", "_kern_prune_compact", "_kern_tl", "_kern_adj",
           "_kern_tl_dd", "_kern_adj_dd")


def _cp():
    import cupy as cp
    return cp


def _free_bytes(cp) -> int:
    pool = cp.get_default_memory_pool()
    left = int(cp.cuda.runtime.memGetInfo()[0]) + int(pool.free_bytes())
    most = int(pool.get_limit())
    return min(left, most - int(pool.used_bytes())) if most else left


def takes(phase2) -> bool:
    """Whether ``phase2``'s twin is the generated one, whose buffers this sweep sizes."""
    tw = getattr(phase2, "tw", None)
    return all(hasattr(tw, n) for n in ("_slab_ops", "_slab_nb", "_slab_np", "record", "adj", "tl", "col_bytes",
                                        "work_bytes"))


def column_bytes(ops, nb, np_, fixed: int):
    """(buffer, all) bytes of a column of ``ops`` operations, ``nb`` second parents and ``np_`` partials: its place in
    the recording buffer, and with the compacted tape (at most as long), the marks, the two sums and the work area."""
    raw = 4 * ops + 4 * nb + 8 * np_
    return raw, 2 * raw + 21 * ops + fixed


def tiles_of(ops, nb, np_, *, fixed: int, left: int, widest: int = WIDEST) -> list:
    """``[(order's slice), ...]`` over the columns sorted longest first: the first column of a tile is its longest, and
    the tile is as wide as ``left`` bytes hold at that length (:func:`column_bytes`), one column at least."""
    out, at, n = [], 0, len(ops)
    b_most = np.maximum.accumulate(np.asarray(nb)[::-1])[::-1] if n else []
    p_most = np.maximum.accumulate(np.asarray(np_)[::-1])[::-1] if n else []
    while at < n:
        raw, whole = column_bytes(int(ops[at]), int(b_most[at]), int(p_most[at]), fixed)
        wide = max(1, min(widest, int(left // max(whole, 1)), int(SLAB_BYTES // max(raw, 1))))
        out.append(slice(at, min(n, at + wide)))
        at += wide
    return out


def counts_of(phase2, fields, cols):
    """(ops, second parents, partials) of each column of ``cols``, from launches that keep no tape."""
    from .gfs_v17_coupled import in_wide_tiles
    from woof.ad.tempo_gfs.runtime import IN_FIELDS
    tw = phase2.tw

    def run():
        got = [tw.record(fields, phase2.ctx, cols[c0:c0 + phase2.tile], keep=False)["counts"]
               for c0 in range(0, len(cols), phase2.tile)]
        return np.concatenate([np.asarray(c) for c in got])
    c = in_wide_tiles(phase2, WIDEST, run).astype(np.int64)
    from woof.ad.tempo_gfs.runtime import IN_FIELDS
    nin = len(IN_FIELDS) * int(fields["t"].shape[0])
    return np.maximum(c[:, 0] - (nin + 1), 0), c[:, 4], c[:, 5]


def sweep(phase2, f, x: dict, adjoint: bool, *, widest: int = WIDEST) -> dict:
    """``TempoPhase2._sweep`` (same arguments, same words) over columns of like length."""
    from woof.ad.tempo_gfs import runtime as R
    cp = _cp()
    tw = phase2.tw
    nz, ncol = f["t"].shape
    fields = {k: cp.ascontiguousarray(f[k]) for k in R.IN_FIELDS}
    names, surface = (R.IN_FIELDS if adjoint else R.OUT_FIELDS), R.OUT_SURFACE
    res = {k: cp.zeros((nz, ncol), dtype=cp.float64) for k in names}
    if adjoint:
        reached = cp.zeros(ncol, dtype=bool)
        for k in R.OUT_FIELDS:
            reached |= (x[k] != 0).any(axis=0)
        for k in surface:
            if k in x["sfc"]:
                reached |= x["sfc"][k] != 0
        cols = np.flatnonzero(cp.asnumpy(reached)).astype(np.int32)
    else:
        res["sfc"] = {k: cp.zeros(ncol, dtype=cp.float64) for k in surface}
        cols = np.arange(ncol, dtype=np.int32)
    if not len(cols):
        return res
    ops, nb, np_ = counts_of(phase2, fields, cols)
    order = np.argsort(-ops, kind="stable")
    cols, ops, nb, np_ = cols[order], ops[order], nb[order], np_[order]
    fixed = int(tw.col_bytes) + int(tw.work_bytes) + 12 * len(R.OUT_FIELDS) * nz + 24 * len(R.IN_FIELDS) * nz
    at = 0
    while at < len(cols):
        phase2.release()
        left = int(SHARE * _free_bytes(cp))
        try:
            for s in tiles_of(ops[at:], nb[at:], np_[at:], fixed=fixed, left=left, widest=widest):
                s = slice(at, at + s.stop - s.start)
                tw._slab_ops, tw._slab_nb, tw._slab_np = (int(v[s].max()) + 32 for v in (ops, nb, np_))
                _one(phase2, R, cp, fields, x, res, cols[s], adjoint)
                at = s.stop
        except cp.cuda.memory.OutOfMemoryError:
            if widest <= 32:
                raise
            # what is left of the columns, in tiles half as wide as the one that found no room
            widest = max(32, (s.stop - s.start) // 2)
    phase2.release()
    return res


def _one(phase2, R, cp, fields, x, res, cols, adjoint) -> None:
    """One tile of :func:`sweep`: record, then the tangent or the adjoint, into ``res`` at the tile's columns."""
    tw, nz = phase2.tw, fields["t"].shape[0]
    at = cp.asarray(cols)
    rec = tw.record(fields, phase2.ctx, cols)
    if adjoint:
        yb = cp.zeros((rec["nout"], len(cols)), dtype=cp.float64)
        for m, k in enumerate(R.OUT_FIELDS):
            yb[m * nz:(m + 1) * nz] = x[k][:, at]
        for m, k in enumerate(R.OUT_SURFACE):
            if k in x["sfc"]:
                yb[len(R.OUT_FIELDS) * nz + m] = x["sfc"][k][at]
        xb = tw.adj(rec, yb)
        for j, k in enumerate(R.IN_FIELDS):
            res[k][:, at] = xb[j * nz:(j + 1) * nz]
        return
    yd = tw.tl(rec, cp.ascontiguousarray(cp.concatenate([x[k][:, at] for k in R.IN_FIELDS], axis=0)))
    for m, k in enumerate(R.OUT_FIELDS):
        res[k][:, at] = yd[m * nz:(m + 1) * nz]
    for m, k in enumerate(R.OUT_SURFACE):
        res["sfc"][k][at] = yd[len(R.OUT_FIELDS) * nz + m]


class _OneThreadBlocks:
    """A kernel launched as ``grid`` times ``block`` blocks of one thread."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __call__(self, grid, block, args, **kw):
        return self.kernel((int(grid[0]) * int(block[0]),), (1,), args, **kw)

    def __getattr__(self, name):
        return getattr(self.kernel, name)


_RUNTIMES: dict = {}


def shared_runtime(nz: int):
    """gfs_v17's TEMPO tables on this card, one copy: the window's phase two and its radiation's radii read the same
    934 MiB (TEMPO v3.2.5 without hail awareness, the GFS constants), and each used to load its own."""
    from woof.core.tempo_mixed import use_mixed
    from woof.core.tempo_runtime import TempoRuntime, fast_float_selected
    from woof.hex.table_store import ensure_tempo_tables
    tables = ensure_tempo_tables()
    key = (int(_cp().cuda.Device().id), int(nz), str(tables), bool(use_mixed("auto")),
           bool(fast_float_selected("v3.2.5")))
    if key not in _RUNTIMES:
        _RUNTIMES[key] = TempoRuntime(table_dir=tables, nz_max=int(nz), hailaware=False, version="v3.2.5",
                                      precision="auto", host_constants="gfs", max_work_bytes=256 << 20)
    return _RUNTIMES[key]


def one_thread_blocks(twin):
    """Launch every kernel of the generated column twin with one column a block; the build is as shipped.

    THE BREAKAGE THIS PREVENTS (hex 0.7.12 with gpuwm 3.0.17, a 24 GB card of compute capability 8.9, 120 km, GFS
    2026-12-16 12Z): that card's build of the twin goes wrong where columns of one warp take different branches.  The
    reverse of the first microphysics call stopped with "tape overflow in 27 columns" or an illegal memory access, and
    the launches that did run recorded fewer operations than an unoptimised build (195,304 against 208,493 in the
    longest column).  With one column a block the counts, the tangent and the adjoint are those of the cards whose build
    is sound, word for word."""
    for name in KERNELS:
        kernel = getattr(twin, name, None)
        if kernel is not None and not isinstance(kernel, _OneThreadBlocks):
            setattr(twin, name, _OneThreadBlocks(kernel))
    return twin


def install(phase2):
    """Give ``phase2`` this sweep in place of its own and one column a block, where its twin is the generated one."""
    if takes(phase2):
        one_thread_blocks(phase2.tw)
        phase2._sweep = lambda f, x, adjoint: sweep(phase2, f, x, adjoint)
    return phase2
