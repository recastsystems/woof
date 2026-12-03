"""Active-column compaction: run a kernel only where a mask is on.

A column scheme that is idle in most columns (convection, frozen hydrometeors)
wastes most of an adjoint's tape on columns whose derivative is zero.  These
three operations gather the active columns into a dense block, and scatter an
adjoint back, deterministically:

  active_index(mask)        ascending indices of the nonzero entries (the same
                            list every run, whatever the card)
  gather(x, index, axis)    x restricted to those columns
  scatter_add(g, index, a)  g[..., index] += a, the adjoint of gather

The indices are unique, so the scatter has no two writers to one word and is
bit-repeatable.  CuPy built-ins only: no compiler, no shared library.
"""
from __future__ import annotations

__all__ = ["active_index", "gather", "scatter_add"]


def active_index(mask):
    """Ascending int64 indices of the nonzero entries of a 1-D mask."""
    import cupy as cp
    m = cp.asarray(mask)
    if m.ndim != 1:
        raise ValueError(f"the mask must be 1-D (one entry per column), got shape {m.shape}")
    return cp.flatnonzero(m).astype(cp.int64)


def gather(x, index, axis: int = -1):
    """``x`` restricted to the columns in ``index`` along ``axis``."""
    import cupy as cp
    return cp.take(cp.asarray(x), index, axis=axis)


def scatter_add(g, index, a, axis: int = -1):
    """Add ``a`` (the adjoint of a gathered array) into ``g`` at ``index`` along ``axis``, in place."""
    import cupy as cp
    g = cp.asarray(g)
    a = cp.asarray(a)
    gm = cp.moveaxis(g, axis, -1)
    am = cp.moveaxis(a, axis, -1)
    if gm.shape[:-1] != am.shape[:-1] or am.shape[-1] != int(index.size):
        raise ValueError(f"shapes do not match: g {g.shape}, a {a.shape}, {int(index.size)} indices")
    gm[..., index] += am     # unique indices: one writer per word
    return g
