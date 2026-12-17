"""WOOF-RDA: scatter-adds that sum in one fixed order, so the reverse sweeps give the same bits on every run.

The adjoints of the observation operators, the control transform and the surface physics add many sources into one
target (several edges into one cell, several observations into one model point, several cells into one coarse-grid
point). Done with float atomics (``atomicAdd`` in a kernel, ``cupy.add.at``), those sums came out in whatever order
the card's threads arrived, so two identical runs gave gradients that differed in the last bits, and the line search
of a 4D-Var turned that into different analyses (two identical full storm stages ended 14.6 % apart in final J).

Here every target is summed by one thread, over its sources in ascending source order (``csr_gather``). The order
comes from the static index arrays alone (mesh tables, observation positions), so a plan is built once per index set
and reused. On the same card, build and inputs the result is the same word for word every run.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import cupy as cp
import numpy as np

_SRC = r"""
#define DET_GATHER(NAME, T)                                                                                       \
extern "C" __global__ void NAME(                                                                                  \
    const int n_rows, const int n_uniq,                                                                           \
    const int* __restrict__ off, const long long* __restrict__ uniq, const int* __restrict__ src,                 \
    const T* __restrict__ wa, const T* __restrict__ va, const long long va_row, const long long va_col,         \
    const T* __restrict__ wb, const T* __restrict__ vb, const long long vb_row, const long long vb_col,         \
    T* __restrict__ out, const long long out_row, const long long out_col)                                       \
{                                                                                                                 \
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;                                         \
    if (t >= (long long)n_rows * n_uniq) return;                                                                  \
    const long long r = t / n_uniq;                                                                               \
    const int u = (int)(t - r * n_uniq);                                                                          \
    const T* a = va + r * va_row;                                                                                 \
    T s = (T)0;                                                                                                   \
    const int p0 = off[u], p1 = off[u + 1];                                                                       \
    if (vb == nullptr) {                                                                                          \
        if (wa == nullptr) { for (int p = p0; p < p1; ++p) s += a[(long long)src[p] * va_col]; }                  \
        else { for (int p = p0; p < p1; ++p) s += wa[p] * a[(long long)src[p] * va_col]; }                        \
    } else {                                                                                                      \
        const T* b = vb + r * vb_row;                                                                             \
        for (int p = p0; p < p1; ++p) {                                                                           \
            const long long q = src[p];                                                                           \
            s += wa[p] * a[q * va_col] + wb[p] * b[q * vb_col];                                                   \
        }                                                                                                         \
    }                                                                                                             \
    T* o = out + r * out_row + uniq[u] * out_col;                                                                 \
    *o = *o + s;                                                                                                  \
}
DET_GATHER(det_csr_gather_f32, float)
DET_GATHER(det_csr_gather_f64, double)
"""

_MOD: Optional[cp.RawModule] = None


def _mod() -> cp.RawModule:
    global _MOD
    if _MOD is None:
        # No fast-math and no contraction: the sums are plain adds in a fixed order.
        _MOD = cp.RawModule(code=_SRC, options=("--std=c++17", "--fmad=false"))
    return _MOD


def _i32(a: cp.ndarray) -> cp.ndarray:
    return cp.ascontiguousarray(a, dtype=cp.int32)


class GatherPlan:
    """Targets and their sources in a fixed order, from one static index array.

    ``targets[i]`` is the target of entry ``i`` and ``sources[i]`` the source it reads (default ``i``). Entries of one
    target are kept in ascending entry order. ``weights`` (optional, one per entry, by name) are stored in plan order.
    """

    def __init__(self, targets: cp.ndarray, sources: Optional[cp.ndarray] = None) -> None:
        t = cp.ascontiguousarray(targets).ravel().astype(cp.int64)
        n = int(t.size)
        if n >= 2 ** 31:
            raise ValueError(f"GatherPlan: {n} entries is more than an int32 index holds")
        self.n_entries = n
        if n == 0:
            self.n_uniq = 0
            self.off = cp.zeros((1,), dtype=cp.int32)
            self.uniq = cp.zeros((0,), dtype=cp.int64)
            self.src = cp.zeros((0,), dtype=cp.int32)
            self._order = cp.zeros((0,), dtype=cp.int64)
            self._w = {}
            return
        if bool(cp.any(t < 0)):
            raise ValueError("GatherPlan: negative target index")
        # One key per entry, unique, so the order does not depend on how the sort treats ties.
        key = t * np.int64(n) + cp.arange(n, dtype=cp.int64)
        key = cp.sort(key)
        order = key % np.int64(n)
        ts = key // np.int64(n)
        del key
        head = cp.empty((n,), dtype=cp.bool_)
        head[0] = True
        head[1:] = ts[1:] != ts[:-1]
        starts = cp.flatnonzero(head)
        self.n_uniq = int(starts.size)
        self.off = _i32(cp.concatenate([starts, cp.asarray([n], dtype=starts.dtype)]))
        self.uniq = cp.ascontiguousarray(ts[starts])
        src = order if sources is None else cp.ascontiguousarray(sources).ravel().astype(cp.int64)[order]
        self.src = _i32(src)
        self._order = order
        self._w = {}

    def weight(self, name: str, w_entries: cp.ndarray, dtype=cp.float32) -> cp.ndarray:
        """The per-entry weight ``w_entries`` (one per entry, in entry order) in plan order, kept under ``name``."""
        got = self._w.get(name)
        if got is None:
            w = cp.ascontiguousarray(w_entries).ravel().astype(dtype)
            if int(w.size) != self.n_entries:
                raise ValueError(f"GatherPlan.weight {name}: {w.size} weights for {self.n_entries} entries")
            got = cp.ascontiguousarray(w[self._order]) if self.n_entries else w
            self._w[name] = got
        return got

    def nbytes(self) -> int:
        return int(self.off.nbytes + self.uniq.nbytes + self.src.nbytes + self._order.nbytes
                   + sum(int(w.nbytes) for w in self._w.values()))

    def gather(
        self,
        out: cp.ndarray,
        va: cp.ndarray,
        *,
        wa: Optional[cp.ndarray] = None,
        vb: Optional[cp.ndarray] = None,
        wb: Optional[cp.ndarray] = None,
        n_rows: int = 1,
        va_strides: Tuple[int, int] = (0, 1),
        vb_strides: Tuple[int, int] = (0, 1),
        out_strides: Tuple[int, int] = (0, 1),
    ) -> None:
        """``out[r*out_row + uniq[u]*out_col] += sum_p wa[p]*va[r*va_row + src[p]*va_col] (+ wb[p]*vb[...])``.

        Strides are in elements. ``out``, ``va`` and ``vb`` are passed by their data pointers (views included).
        """
        if self.n_uniq == 0 or n_rows <= 0:
            return
        dt = out.dtype
        if dt not in (cp.float32, cp.float64) or va.dtype != dt or (vb is not None and vb.dtype != dt):
            raise TypeError(f"GatherPlan.gather: dtypes out={out.dtype} va={va.dtype} vb={None if vb is None else vb.dtype}")
        if (vb is None) != (wb is None) or (vb is not None and wa is None):
            raise ValueError("GatherPlan.gather: vb needs wa and wb")
        k = _mod().get_function("det_csr_gather_f32" if dt == cp.float32 else "det_csr_gather_f64")
        total = int(n_rows) * self.n_uniq
        tpb = 256
        null = np.uint64(0)
        k(
            ((total + tpb - 1) // tpb,), (tpb,),
            (
                np.int32(n_rows), np.int32(self.n_uniq), self.off, self.uniq, self.src,
                null if wa is None else wa, va, np.int64(va_strides[0]), np.int64(va_strides[1]),
                null if wb is None else wb, null if vb is None else vb, np.int64(vb_strides[0]), np.int64(vb_strides[1]),
                out, np.int64(out_strides[0]), np.int64(out_strides[1]),
            ),
        )


def _elem_strides(a: cp.ndarray) -> Tuple[int, ...]:
    return tuple(int(s) // a.itemsize for s in a.strides)


class AddPlan:
    """The fixed-order plan of ``add_at(dst, idx, vals)`` for one index and one ``dst`` layout (shape and strides),
    reused for every ``dst`` of that layout (several fields read at the same observation cells, say).

    ``idx`` is one integer array or a tuple of them, indexing the leading axes of ``dst``: one per axis, or one fewer
    (then each index picks a whole last-axis row). ``vals`` is broadcast to the index shape (plus that last axis).
    """

    def __init__(self, dst: cp.ndarray, idx: Union[cp.ndarray, Sequence[cp.ndarray]]) -> None:
        ix = [cp.asarray(i) for i in idx] if isinstance(idx, (tuple, list)) else [cp.asarray(idx)]
        if len(ix) > dst.ndim:
            raise IndexError("add_at: more index arrays than dst axes")
        if len(ix) < dst.ndim - 1:
            raise IndexError("add_at: index every axis of dst, or every axis but the last")
        shape = tuple(np.broadcast_shapes(*[i.shape for i in ix])) if len(ix) > 1 else tuple(ix[0].shape)
        st = _elem_strides(dst)
        flat = cp.zeros(shape, dtype=cp.int64)
        for ax, i in enumerate(ix):
            ii = cp.broadcast_to(i, shape).astype(cp.int64)
            ii = cp.where(ii < 0, ii + dst.shape[ax], ii)
            flat = flat + ii * np.int64(st[ax])
        self.layout = (tuple(dst.shape), tuple(dst.strides))
        self.shape = shape
        self.rows = len(ix) < dst.ndim
        self.st = st
        self.plan = GatherPlan(flat.ravel())

    def add(self, dst: cp.ndarray, vals) -> None:
        if (tuple(dst.shape), tuple(dst.strides)) != self.layout:
            raise ValueError(f"AddPlan.add: dst {dst.shape}/{dst.strides} is not the planned layout {self.layout}")
        if not self.rows:
            v = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(vals, dtype=dst.dtype), self.shape)).ravel()
            if v.size:
                self.plan.gather(dst, v)
            return
        # one row of the last axis per index: rows of the gather run along that axis
        t = int(dst.shape[-1])
        n = int(np.prod(self.shape)) if self.shape else 1
        v = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(vals, dtype=dst.dtype), self.shape + (t,))).reshape(n, t)
        if v.size:
            self.plan.gather(dst, v, n_rows=t, va_strides=(1, t), out_strides=(self.st[-1], 1))


def add_at(dst: cp.ndarray, idx: Union[cp.ndarray, Sequence[cp.ndarray]], vals) -> None:
    """``cupy.add.at(dst, idx, vals)`` with one fixed summation order (no atomics). The plan is built for this call;
    use ``add_at_each`` (or keep an ``AddPlan``) where one index serves several fields."""
    AddPlan(dst, idx).add(dst, vals)


def add_at_each(idx: Union[cp.ndarray, Sequence[cp.ndarray]], *pairs) -> None:
    """``add_at(dst, idx, vals)`` for each ``(dst, vals)`` pair, with one plan per distinct ``dst`` layout."""
    plans = {}
    for dst, vals in pairs:
        key = (tuple(dst.shape), tuple(dst.strides))
        p = plans.get(key)
        if p is None:
            p = plans[key] = AddPlan(dst, idx)
        p.add(dst, vals)


class EdgeCellTranspose:
    """The transpose of a per-edge read of its two cells: ``out[k, c] += sum over edges e with c0[e]==c or c1[e]==c``
    of ``w_side[e] * val[k, e]``, in ascending (edge, side) order. One plan per mesh (``c0``, ``c1`` static)."""

    def __init__(
        self, c0: cp.ndarray, c1: cp.ndarray, n_edges: Optional[int] = None,
        keep0: Optional[cp.ndarray] = None, keep1: Optional[cp.ndarray] = None,
    ) -> None:
        """``keep0`` / ``keep1`` (per edge, nonzero = kept) drop the sides that are always multiplied by zero, such as
        an edge end outside a regional mesh (mapped to cell 0 with weight 0): left in, they would all land on one
        cell and that cell's one thread would sum thousands of zeros."""
        c0 = cp.asarray(c0).ravel()
        c1 = cp.asarray(c1).ravel()
        ne = int(c0.size) if n_edges is None else int(n_edges)
        self.n_edges = ne
        # entry 2e is (e, side 0), entry 2e+1 is (e, side 1)
        tg = cp.empty((2 * ne,), dtype=cp.int64)
        tg[0::2] = c0[:ne]
        tg[1::2] = c1[:ne]
        src = cp.repeat(cp.arange(ne, dtype=cp.int64), 2)
        ent = None
        if keep0 is not None or keep1 is not None:
            k = cp.ones((2 * ne,), dtype=cp.bool_)
            if keep0 is not None:
                k[0::2] = cp.asarray(keep0).ravel()[:ne] != 0
            if keep1 is not None:
                k[1::2] = cp.asarray(keep1).ravel()[:ne] != 0
            ent = cp.flatnonzero(k)
            tg, src = tg[ent], src[ent]
        self._ent = ent
        self.plan = GatherPlan(tg, src)
        self._key = _ptr_key(c0, c1, keep0, keep1) + (ne,)

    def matches(self, c0: cp.ndarray, c1: cp.ndarray, n_edges: int, keep0=None, keep1=None) -> bool:
        return self._key == _ptr_key(c0, c1, keep0, keep1) + (int(n_edges),)

    def side_weights(self, name: str, w0: Optional[cp.ndarray], w1: Optional[cp.ndarray]) -> cp.ndarray:
        """Per-entry weights from per-edge ``w0`` (side 0) and ``w1`` (side 1); ``None`` means 1."""
        got = self.plan._w.get(name)
        if got is not None:
            return got
        ne = self.n_edges
        w = cp.empty((2 * ne,), dtype=cp.float32)
        w[0::2] = 1.0 if w0 is None else cp.asarray(w0, dtype=cp.float32).ravel()[:ne]
        w[1::2] = 1.0 if w1 is None else cp.asarray(w1, dtype=cp.float32).ravel()[:ne]
        return self.plan.weight(name, w if self._ent is None else w[self._ent])

    def apply(self, out: cp.ndarray, val: cp.ndarray, w: Optional[cp.ndarray], n_rows: int) -> None:
        """``out`` (rows, >= max cell + 1) and ``val`` (rows, >= n_edges), each with a unit last-axis stride."""
        if n_rows <= 0:
            return
        so, sv = _elem_strides(out), _elem_strides(val)
        if so[-1] != 1 or sv[-1] != 1:
            raise ValueError("EdgeCellTranspose.apply: last axis must have unit stride")
        self.plan.gather(
            out, val, wa=w, n_rows=n_rows,
            va_strides=(sv[0] if val.ndim > 1 else 0, 1),
            out_strides=(so[0] if out.ndim > 1 else 0, 1),
        )


def _ptr_key(*arrays) -> Tuple[int, ...]:
    return tuple(0 if a is None else int(a.data.ptr) for a in arrays)


def edge_cell_transpose(owner, c0: cp.ndarray, c1: cp.ndarray, n_edges: int, keep0=None, keep1=None) -> EdgeCellTranspose:
    """The ``EdgeCellTranspose`` of ``(c0, c1)`` kept on ``owner`` (a model or a physics module)."""
    t = getattr(owner, "_det_edge_cell", None)
    if t is None or not t.matches(c0, c1, n_edges, keep0, keep1):
        t = EdgeCellTranspose(c0, c1, n_edges, keep0, keep1)
        owner._det_edge_cell = t
    return t


def edges_to_cells(model, val_ke: cp.ndarray, w0: cp.ndarray, w1: cp.ndarray, out_kc: cp.ndarray, name: str) -> None:
    """``out_kc[k, c] += sum_e w_side[e] * val_ke[k, e]`` over the model's ``coe_c0_d`` / ``coe_c1_d`` (the transpose
    of ``w0[e]*x[k, c0[e]] + w1[e]*x[k, c1[e]]``), in a fixed order. ``val_ke`` and ``out_kc`` are 1-D or 2-D.
    The sides where the model's ``w0_e_d`` / ``w1_e_d`` vanish (edge ends outside the mesh) are left out: every
    weight given here carries that factor (the projection tables are ``w0 * ex0`` and so on)."""
    t = edge_cell_transpose(model, model.coe_c0_d, model.coe_c1_d, int(model.n_edges), model.w0_e_d, model.w1_e_d)
    rows = 1 if val_ke.ndim == 1 else int(val_ke.shape[0])
    t.apply(out_kc, val_ke, t.side_weights(name, w0, w1), rows)


class EdgeOnCellTranspose:
    """The transpose of a per-cell read of its edges through ``eoc`` (nCells, maxEdges): for each edge, the sum over
    the (cell, slot) pairs that read it, in ascending (cell, slot) order. ``n_targets`` edges (the pad edge included)."""

    def __init__(self, eoc: cp.ndarray, n_targets: int, keep: Optional[cp.ndarray] = None) -> None:
        """``keep`` (nCells, maxEdges; nonzero = kept) drops the slots that are always multiplied by zero: a cell with
        fewer edges than maxEdges has its spare slots mapped to edge 0 with weight 0, and left in, every hexagon's
        spare slots would land on edge 0, summed by one thread (54 ms a call on a 129,042-cell mesh)."""
        eoc = cp.ascontiguousarray(eoc)
        self.n_cells, self.max_edges = int(eoc.shape[0]), int(eoc.shape[1])
        self.n_targets = int(n_targets)
        flat = eoc.ravel()
        slots = cp.arange(flat.size, dtype=cp.int64)
        if keep is not None:
            slots = cp.flatnonzero(cp.asarray(keep).ravel() != 0)
        self.slots = slots
        self.plan = GatherPlan(flat[slots], slots)          # source = slot c*maxEdges + j
        self.cell = _i32(self.plan.src.astype(cp.int64) // np.int64(self.max_edges))
        self._key = _ptr_key(eoc, keep) + (self.n_cells, self.max_edges, self.n_targets)

    def matches(self, eoc: cp.ndarray, n_targets: int, keep=None) -> bool:
        return self._key == _ptr_key(eoc, keep) + (int(eoc.shape[0]), int(eoc.shape[1]), int(n_targets))

    def _slot_weight(self, name: str, w: cp.ndarray) -> cp.ndarray:
        got = self.plan._w.get(name)
        if got is None:
            got = self.plan.weight(name, cp.ascontiguousarray(w).ravel()[self.slots])
        return got

    def apply_uv(self, we: cp.ndarray, wn: cp.ndarray, gu: cp.ndarray, gv: cp.ndarray, out: cp.ndarray, n_rows: int) -> None:
        """``out[k, e] += sum we[c, j]*gu[k, c] + wn[c, j]*gv[k, c]`` over the slots (c, j) that read edge e."""
        if n_rows <= 0:
            return
        wa = self._slot_weight("we", we)
        wb = self._slot_weight("wn", wn)
        su, sv, so = _elem_strides(gu), _elem_strides(gv), _elem_strides(out)
        if su[-1] != 1 or sv[-1] != 1 or so[-1] != 1:
            raise ValueError("EdgeOnCellTranspose.apply_uv: last axis must have unit stride")
        p = self.plan
        k = _mod().get_function("det_csr_gather_f32")
        total = int(n_rows) * p.n_uniq
        tpb = 256
        k(
            ((total + tpb - 1) // tpb,), (tpb,),
            (
                np.int32(n_rows), np.int32(p.n_uniq), p.off, p.uniq, self.cell,
                wa, gu, np.int64(su[0] if gu.ndim > 1 else 0), np.int64(1),
                wb, gv, np.int64(sv[0] if gv.ndim > 1 else 0), np.int64(1),
                out, np.int64(so[0] if out.ndim > 1 else 0), np.int64(1),
            ),
        )


def edge_on_cell_transpose(model) -> EdgeOnCellTranspose:
    """The ``EdgeOnCellTranspose`` of the model's ``eoc_d`` kept on the model, without the slots whose two weights
    ``we_d`` and ``wn_d`` are both zero (a cell's spare slots)."""
    t = getattr(model, "_det_edge_on_cell", None)
    keep = getattr(model, "_det_eoc_keep", None)
    if keep is None:
        keep = model._det_eoc_keep = ((model.we_d != 0) | (model.wn_d != 0)).astype(cp.int8)
    if t is None or not t.matches(model.eoc_d, int(model.n_edges_pad), keep):
        t = EdgeOnCellTranspose(model.eoc_d, int(model.n_edges_pad), keep)
        model._det_edge_on_cell = t
    return t


class FixedTranspose:
    """A static scatter-add, rows independent: ``out[r, targets[i]] += sum_i wa[i]*va[r, sources[i]]
    (+ wb[i]*vb[r, sources[i]])`` over the entries ``i`` of each target in ascending entry order.

    ``targets``, ``sources`` and the per-entry weights (``wa``, optional ``wb``) are fixed for the life of the plan
    (mesh tables, interpolation stencils, a sparse operator's rows); ``keep`` (per entry, nonzero = kept) drops entries
    that are always multiplied by zero, such as a cell's spare edge slots. Weights are kept per dtype, so float32 and
    float64 runs use the same plan. ``n_targets`` is the size of the target axis (the output's columns)."""

    def __init__(self, targets, sources, wa=None, wb=None, *, keep=None, n_targets: Optional[int] = None) -> None:
        t = cp.asarray(targets).ravel()
        s = cp.asarray(sources).ravel()
        if int(t.size) != int(s.size):
            raise ValueError(f"FixedTranspose: {t.size} targets for {s.size} sources")
        a = None if wa is None else cp.asarray(wa).ravel()
        b = None if wb is None else cp.asarray(wb).ravel()
        if keep is not None:
            ent = cp.flatnonzero(cp.asarray(keep).ravel() != 0)
            t, s = t[ent], s[ent]
            a = None if a is None else a[ent]
            b = None if b is None else b[ent]
        self.n_targets = int(n_targets) if n_targets is not None else (int(t.max()) + 1 if t.size else 0)
        self.plan = GatherPlan(t, s)
        self._wa, self._wb = a, b

    def _weights(self, dt):
        name = np.dtype(dt).name
        wa = None if self._wa is None else self.plan.weight("a." + name, self._wa, dtype=dt)
        wb = None if self._wb is None else self.plan.weight("b." + name, self._wb, dtype=dt)
        return wa, wb

    def apply(self, out: cp.ndarray, va: cp.ndarray, vb: Optional[cp.ndarray] = None) -> None:
        """``out`` (rows, n_targets) or (n_targets,) += the transpose of ``va`` (rows, sources) (and ``vb``); every
        array with a unit last-axis stride (views included)."""
        if vb is not None and (self._wa is None or self._wb is None):
            raise ValueError("FixedTranspose.apply: vb needs a plan with two weights")
        rows = 1 if out.ndim == 1 else int(out.shape[0])
        so, sa = _elem_strides(out), _elem_strides(va)
        sb = _elem_strides(vb) if vb is not None else (0, 1)
        if so[-1] != 1 or sa[-1] != 1 or sb[-1] != 1:
            raise ValueError("FixedTranspose.apply: last axis must have unit stride")
        wa, wb = self._weights(out.dtype)
        self.plan.gather(
            out, va, wa=wa, vb=vb, wb=(wb if vb is not None else None), n_rows=rows,
            va_strides=(sa[0] if va.ndim > 1 else 0, 1),
            vb_strides=(sb[0] if vb is not None and vb.ndim > 1 else 0, 1),
            out_strides=(so[0] if out.ndim > 1 else 0, 1),
        )


def edge_sides_transpose(c0, c1, w0, w1, n_cells: Optional[int] = None) -> FixedTranspose:
    """The ``FixedTranspose`` of ``x_edge[k, e] = w0[e]*x[k, c0[e]] + w1[e]*x[k, c1[e]]``: each cell sums its
    (edge, side) entries in ascending order; sides with zero weight (an end outside the partition) are left out."""
    c0 = cp.asarray(c0).ravel()
    c1 = cp.asarray(c1).ravel()
    ne = int(c0.size)
    tg = cp.empty((2 * ne,), dtype=cp.int64)
    tg[0::2] = c0
    tg[1::2] = c1
    w = cp.empty((2 * ne,), dtype=cp.float64)
    w[0::2] = cp.asarray(w0, dtype=cp.float64).ravel()
    w[1::2] = cp.asarray(w1, dtype=cp.float64).ravel()
    src = cp.repeat(cp.arange(ne, dtype=cp.int64), 2)
    return FixedTranspose(tg, src, w, keep=(w != 0), n_targets=n_cells)


def csr_rows_transpose(mat) -> FixedTranspose:
    """``out[k, i] += sum_j M[i, j] * x[k, j]`` for a fixed SciPy sparse ``M`` (that is ``(M @ x.T).T``), each row
    summed over its stored entries in ascending column order: a sparse product whose order is fixed (the cuSPARSE
    algorithm cupyx picks does not promise one)."""
    m = mat.tocsr(copy=True)
    m.sum_duplicates()
    m.sort_indices()
    rows = np.repeat(np.arange(m.shape[0], dtype=np.int64), np.diff(m.indptr))
    return FixedTranspose(
        cp.asarray(rows), cp.asarray(m.indices.astype(np.int64)), cp.asarray(np.asarray(m.data, dtype=np.float64)),
        n_targets=int(m.shape[0]),
    )


class BilinearCoarseTranspose:
    """The transpose of a bilinear read of a coarse (ny, nx, nz) grid at each cell (``syn_c2m_fwd_f32``): each coarse
    point sums its cells' (nCells, nz) cotangents in a fixed order. ``iy0``/``ix0`` the lower corner of each cell,
    ``wy1``/``wx1`` its fractions; the upper corner is clamped to the grid as in the forward kernel."""

    def __init__(self, iy0, ix0, wy1, wx1, ny: int, nx: int) -> None:
        iy0 = np.asarray(cp.asnumpy(iy0), dtype=np.int64)
        ix0 = np.asarray(cp.asnumpy(ix0), dtype=np.int64)
        y1 = np.where(iy0 + 1 < ny, iy0 + 1, iy0)
        x1 = np.where(ix0 + 1 < nx, ix0 + 1, ix0)
        n = int(iy0.size)
        nodes = np.stack([iy0 * nx + ix0, iy0 * nx + x1, y1 * nx + ix0, y1 * nx + x1], axis=1)
        fy = cp.asarray(wy1, dtype=cp.float32).ravel()
        fx = cp.asarray(wx1, dtype=cp.float32).ravel()
        one = np.float32(1.0)
        w4 = cp.stack([(one - fy) * (one - fx), (one - fy) * fx, fy * (one - fx), fy * fx], axis=1)
        self.n_cells = n
        self.plan = GatherPlan(cp.asarray(nodes.ravel()), cp.repeat(cp.arange(n, dtype=cp.int64), 4))
        self.w = self.plan.weight("bilinear", w4)

    def apply(self, adj_cnz: cp.ndarray, adj_c: cp.ndarray) -> None:
        """``adj_c`` (ny, nx, nz) += the transpose applied to ``adj_cnz`` (nCells, nz); both C-contiguous."""
        nz = int(adj_c.shape[-1])
        if not adj_c.flags.c_contiguous:
            raise ValueError("BilinearCoarseTranspose.apply: adj_c must be C-contiguous")
        a = cp.ascontiguousarray(adj_cnz, dtype=cp.float32)
        if int(a.shape[0]) != self.n_cells or int(a.shape[1]) != nz:
            raise ValueError(f"BilinearCoarseTranspose.apply: adj_cnz {a.shape} for {self.n_cells} cells, nz {nz}")
        self.plan.gather(adj_c, a, wa=self.w, n_rows=nz, va_strides=(1, nz), out_strides=(1, nz))
