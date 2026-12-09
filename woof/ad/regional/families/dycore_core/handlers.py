# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's dycore kernels (dycore.cu, diagnostics.cu, coriolis_map.cu, face_mass.cu, held_heating.cu, surface_w.cu, openbc.cu, rk_bookkeeping.cu, tendency_coupling.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""Reverse-Mode Adjoint (VJP) & Exact JVP Module for WOOF-ArWen Regional (woof).

Family 1: dycore_core (25 kernels)

Exports:
    HANDLERS: dict[str, Callable]
        func_name -> bwd_handler(meta_launch, pre_args, cotangents_out, grads_in)
    JVP_HANDLERS: dict[str, Callable]
        func_name -> jvp_handler(meta_launch, pre_args, tangents_in) -> dict[int, cp.ndarray]

All backward kernels are deterministic (ZERO floating-point atomicAdd, Gate 4 = 0 diff bytes)
and accumulate in FP64 into grads_in with exact INOUT / partial-overwrite pass-through semantics.
"""
from __future__ import annotations

import pathlib
from typing import Any, Callable

import cupy as cp
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_BWD_MOD = None
_JVP_MOD = None


def _get_bwd_kernel(name: str):
    global _BWD_MOD
    if _BWD_MOD is None:
        src = (_HERE / "kernels_bwd.cu").read_text(encoding="utf-8")
        _BWD_MOD = cp.RawModule(code=src, options=("--std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"))
        _BWD_MOD.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.ad.regional:kernels_bwd", source=src, options=("--std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"), module=_BWD_MOD)
    return _BWD_MOD.get_function(name)


def _get_jvp_kernel(name: str):
    global _JVP_MOD
    if _JVP_MOD is None:
        src = (_HERE / "kernels_jvp.cu").read_text(encoding="utf-8")
        _JVP_MOD = cp.RawModule(code=src, options=("--std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"))
        _JVP_MOD.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.ad.regional:kernels_jvp", source=src, options=("--std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"), module=_JVP_MOD)
    return _JVP_MOD.get_function(name)


def _cot(cotangents_out: dict[int, cp.ndarray], idx: int, like: cp.ndarray) -> cp.ndarray:
    arr = cotangents_out.get(idx)
    if arr is None:
        return cp.zeros(like.shape, dtype=cp.float64)
    return cp.ascontiguousarray(arr, dtype=cp.float64)


def _ensure_grad(grads_in: dict[int, cp.ndarray], idx: int, like: cp.ndarray) -> cp.ndarray:
    arr = grads_in.get(idx)
    if arr is None:
        arr = cp.zeros(like.shape, dtype=cp.float64)
        grads_in[idx] = arr
    elif arr.dtype != cp.float64 or not arr.flags.c_contiguous:
        raise TypeError(f"grads_in[{idx}] must be C-contiguous float64, got {arr.dtype} contig={arr.flags.c_contiguous}")
    return arr


def _tan(tangents_in: dict[int, cp.ndarray], idx: int, like: cp.ndarray) -> cp.ndarray:
    arr = tangents_in.get(idx)
    if arr is None:
        return cp.zeros(like.shape, dtype=cp.float64)
    return cp.ascontiguousarray(arr, dtype=cp.float64)


def _null_ptr() -> cp.ndarray:
    """Zero-size placeholder when a pointer is guarded by a flag; never dereferenced."""
    return cp.empty((1,), dtype=cp.float64)


def _cdiv(n: int, b: int = 256) -> int:
    return (int(n) + b - 1) // b


# =============================================================================
# Pointer-table helpers (rk_copy_words, rk_zero_words, glue_add_arrays, mp_ring_copy)
# =============================================================================
def _unpack_word_table(table_arg: Any, nrows: int) -> np.ndarray:
    """Unpack RKWordTable / GlueWordTable (64x3 uint64) into shape (nrows, 3) uint64."""
    if isinstance(table_arg, cp.ndarray):
        host = cp.asnumpy(table_arg)
    else:
        host = np.asarray(table_arg)
    rows = host.view(np.uint64).reshape(-1, 3)
    return rows[:nrows]


def _resolve_ptr_table_mode(meta_launch: dict, pre_args: tuple, cotangents_out: dict, grads_in: dict):
    """Support both:
    (a) pointer-map mode: meta_launch has 'ptr_cotangents' / 'ptr_grads', or cot/grads keyed by ptr
    (b) expanded-arg mode: pre_args has resolved cp.ndarrays whose data.ptr matches table pointers
        (or meta_launch['ptr_to_arg_idx'] maps ptr -> arg_idx).
    """
    ptr_to_idx = dict(meta_launch.get("ptr_to_arg_idx", {}))
    for i, a in enumerate(pre_args):
        if isinstance(a, cp.ndarray) and i not in (0,):
            ptr_to_idx.setdefault(int(a.data.ptr), i)
    ptr_cot = meta_launch.get("ptr_cotangents")
    ptr_grad = meta_launch.get("ptr_grads")
    return ptr_to_idx, ptr_cot, ptr_grad


class _WordTableIO:
    """The arrays of a word-table launch (rk_copy_words, rk_zero_words, glue_add_arrays), addressed by the table's
    pointers in either mode of :func:`_resolve_ptr_table_mode`: by argument index (expanded-argument mode), or by
    pointer through ``meta_launch['ptr_cotangents'] / ['ptr_grads'] / ['ptr_tangents']`` (pointer-only mode).

    THE BREAKAGE THIS PREVENTS (audit of the 3.0.9 regional families): each of the three launches writes only the
    first ``n`` words of its destination.  The rules derived from them dropped the rest: the reverse of an add
    passed back only ``cot[:n]`` (a seed on a destination word past ``n`` read 1 in the tangent and 0 in the
    reverse), the copy and zero reverses dropped the whole destination, their tangents started from zeros instead
    of the destination's own tangent, and in pointer-only mode the tangent returned nothing while the reverse
    moved a cotangent.  Now both modes and both directions keep every untouched word as the identity."""

    def __init__(self, meta_launch, pre_args, cotangents_out=None, grads_in=None, tangents_in=None):
        self.ptr_to_idx, self.ptr_cot, self.ptr_grad = _resolve_ptr_table_mode(
            meta_launch, pre_args, cotangents_out or {}, grads_in or {})
        self.ptr_tan = meta_launch.get("ptr_tangents")
        self.pre_args = pre_args
        self.cot, self.grads, self.tans = cotangents_out, grads_in, tangents_in

    def known(self, ptr: int) -> bool:
        """Whether the tangent can address this array (its input tangent and its output)."""
        if self.ptr_tan is not None:
            return ptr in self.ptr_tan
        return ptr in self.ptr_to_idx

    def cotangent(self, ptr: int):
        """The destination's whole output cotangent (a copy the caller may change), or None."""
        if self.ptr_cot is not None or self.ptr_grad is not None:
            c = (self.ptr_cot or {}).get(ptr)
            return None if c is None else cp.array(c, dtype=cp.float64).ravel()
        i = self.ptr_to_idx.get(ptr)
        return None if i is None else _cot(self.cot, i, self.pre_args[i]).ravel().copy()

    def grad(self, ptr: int):
        """The flat gradient buffer the reverse accumulates into for this array, or None."""
        if self.ptr_cot is not None or self.ptr_grad is not None:
            g = (self.ptr_grad or {}).get(ptr)
            return None if g is None else g.reshape(-1)
        i = self.ptr_to_idx.get(ptr)
        return None if i is None else _ensure_grad(self.grads, i, self.pre_args[i]).reshape(-1)

    def tangent(self, ptr: int):
        """The array's input tangent (a flat copy), or None when the array is not addressable."""
        if self.ptr_tan is not None:
            t = self.ptr_tan.get(ptr)
            if t is not None:
                return cp.array(t, dtype=cp.float64).ravel()
            return None
        i = self.ptr_to_idx.get(ptr)
        return None if i is None else _tan(self.tans, i, self.pre_args[i]).ravel().copy()

    def out_key(self, ptr: int):
        """Where the tangent's output for this array goes: its argument index, or the pointer in pointer-only mode."""
        return ptr if self.ptr_tan is not None else self.ptr_to_idx[ptr]

    def shape(self, ptr: int):
        if self.ptr_tan is not None:
            return self.ptr_tan[ptr].shape
        return self.pre_args[self.ptr_to_idx[ptr]].shape


def _word_rows(meta_launch, pre_args):
    grid = meta_launch.get("grid", (1, 1))
    nrows = int(grid[1]) if len(grid) > 1 else int(meta_launch.get("nrows", 0))
    rows = _unpack_word_table(pre_args[0], nrows)
    return [(int(r[0]), int(r[1]), int(r[2])) for r in rows]


def _bwd_word_table(kind: str, meta_launch, pre_args, cotangents_out, grads_in):
    """Reverse of the rows of one word-table launch, taken in reverse order on a working cotangent per destination
    (rows of one launch may share a destination): ``copy`` dst[:n] = src[:n], ``zero`` dst[:n] = 0, ``add``
    dst[:n] += src[:n].  Words past ``n`` pass through; the working cotangent goes back to the destination once."""
    io = _WordTableIO(meta_launch, pre_args, cotangents_out, grads_in)
    work: dict[int, cp.ndarray] = {}
    for src_p, dst_p, n in reversed(_word_rows(meta_launch, pre_args)):
        if dst_p not in work:
            c = io.cotangent(dst_p)
            if c is None:
                continue
            work[dst_p] = c
        w = work[dst_p]
        if n <= 0:
            continue
        if kind != "zero":
            g_src = io.grad(src_p) if src_p != 0 else None
            if g_src is not None:
                g_src[:n] += w[:n]
        if kind != "add":
            w[:n] = 0.0
    for dst_p, w in work.items():
        g = io.grad(dst_p)
        if g is not None:
            g += w


def _jvp_word_table(kind: str, meta_launch, pre_args, tangents_in):
    """Tangent of the rows of one word-table launch, in order, on a working tangent per destination that starts
    from the destination's own tangent (words past ``n`` keep it)."""
    io = _WordTableIO(meta_launch, pre_args, tangents_in=tangents_in)
    work: dict[int, cp.ndarray] = {}
    for src_p, dst_p, n in _word_rows(meta_launch, pre_args):
        if not io.known(dst_p):
            continue
        if dst_p not in work:
            t = io.tangent(dst_p)
            work[dst_p] = t if t is not None else cp.zeros(int(np.prod(io.shape(dst_p))), cp.float64)
        if n <= 0:
            continue
        w = work[dst_p]
        if kind == "zero":
            w[:n] = 0.0
            continue
        t_src = io.tangent(src_p) if src_p != 0 else None
        if t_src is None:
            t_src = cp.zeros(n, cp.float64)
        if kind == "copy":
            w[:n] = t_src[:n]
        else:
            w[:n] += t_src[:n]
    return {io.out_key(p): w.reshape(io.shape(p)) for p, w in work.items()}


def _bwd_rk_copy_words(meta_launch, pre_args, cotangents_out, grads_in):
    """Forward: dst_r[0:n] = src_r[0:n].  Backward: grad_src_r[0:n] += cot_dst_r[0:n]; dst words past n pass
    their cotangent through; the overwritten words' cotangent stops."""
    _bwd_word_table("copy", meta_launch, pre_args, cotangents_out, grads_in)


def _jvp_rk_copy_words(meta_launch, pre_args, tangents_in):
    return _jvp_word_table("copy", meta_launch, pre_args, tangents_in)


def _bwd_rk_zero_words(meta_launch, pre_args, cotangents_out, grads_in):
    """Forward: dst_r[0:n] = 0.  Backward: dst words past n pass their cotangent through; the rest stops."""
    _bwd_word_table("zero", meta_launch, pre_args, cotangents_out, grads_in)


def _jvp_rk_zero_words(meta_launch, pre_args, tangents_in):
    return _jvp_word_table("zero", meta_launch, pre_args, tangents_in)


def _bwd_glue_add_arrays(meta_launch, pre_args, cotangents_out, grads_in):
    """Forward: dst_r[0:n] += src_r[0:n] (INOUT on dst_r).  Backward: grad_src_r[0:n] += cot_dst_r[0:n]; the whole
    destination cotangent passes through once (a zero-length add included)."""
    _bwd_word_table("add", meta_launch, pre_args, cotangents_out, grads_in)


def _jvp_glue_add_arrays(meta_launch, pre_args, tangents_in):
    return _jvp_word_table("add", meta_launch, pre_args, tangents_in)


def _bwd_mp_ring_copy(meta_launch, pre_args, cotangents_out, grads_in):
    """Forward:
      direction == 0 (buf != 0): buf[k] = arr[ring] (overwrites buf)
      direction == 1 (buf != 0): arr[ring] = buf[k] (partial overwrite of arr)
      buf == 0:                  arr[ring] = 0      (partial overwrite of arr)
    Backward: exact transpose + straight pass-through for untouched interior of arr!
    """
    table_arg = pre_args[0]
    nrows = int(pre_args[1])
    direction = int(pre_args[2])
    tbl = (cp.asnumpy(table_arg) if isinstance(table_arg, cp.ndarray) else np.asarray(table_arg)).reshape(-1, 9)

    ptr_to_idx = dict(meta_launch.get("ptr_to_arg_idx", {}))
    for i in range(3, len(pre_args)):
        if isinstance(pre_args[i], cp.ndarray):
            ptr_to_idx.setdefault(int(pre_args[i].data.ptr), i)
    ptr_cot = meta_launch.get("ptr_cotangents")
    ptr_grad = meta_launch.get("ptr_grads")

    # Track unique arrays that are partially overwritten (direction == 1 or buf == 0)
    overwritten_arrs: dict[int, cp.ndarray] = {}  # arr_key -> mutable copy of cot_arr with ring zeroed

    def _get_cot(ptr):
        if ptr_cot is not None:
            return ptr_cot.get(ptr)
        idx = ptr_to_idx.get(ptr)
        if idx is None:
            return None
        return _cot(cotangents_out, idx, pre_args[idx])

    def _get_grad(ptr):
        if ptr_grad is not None:
            return ptr_grad.get(ptr)
        idx = ptr_to_idx.get(ptr)
        if idx is None:
            return None
        return _ensure_grad(grads_in, idx, pre_args[idx])

    for r in range(nrows):
        arr_p, buf_p, nlev, j0, nj, i0, ni, nx, plane = [int(v) for v in tbl[r]]
        ny = plane // nx
        if buf_p == 0 or direction == 1:
            if arr_p not in overwritten_arrs:
                ca = _get_cot(arr_p)
                if ca is not None:
                    overwritten_arrs[arr_p] = ca.copy()
            ca_orig = _get_cot(arr_p)
            if ca_orig is not None:
                view_orig = ca_orig.reshape(nlev, ny, nx)
                if buf_p != 0:
                    gb = _get_grad(buf_p)
                    if gb is not None:
                        gb.reshape(nlev, nj, ni)[:] += view_orig[:, j0:j0 + nj, i0:i0 + ni]
                overwritten_arrs[arr_p].reshape(nlev, ny, nx)[:, j0:j0 + nj, i0:i0 + ni] = 0.0
        else:
            # direction == 0: gather arr -> buf (buf overwritten)
            cb = _get_cot(buf_p)
            ga = _get_grad(arr_p)
            if cb is not None and ga is not None:
                ga.reshape(nlev, ny, nx)[:, j0:j0 + nj, i0:i0 + ni] += cb.reshape(nlev, nj, ni)
            _get_grad(buf_p)  # ensure buf grad entry exists (0 pass-through)

    # Pass through untouched interior of every partially-overwritten arr
    for arr_p, rem_cot in overwritten_arrs.items():
        ga = _get_grad(arr_p)
        if ga is not None:
            ga += rem_cot


def _jvp_mp_ring_copy(meta_launch, pre_args, tangents_in):
    table_arg = pre_args[0]
    nrows = int(pre_args[1])
    direction = int(pre_args[2])
    tbl = (cp.asnumpy(table_arg) if isinstance(table_arg, cp.ndarray) else np.asarray(table_arg)).reshape(-1, 9)
    ptr_to_idx = dict(meta_launch.get("ptr_to_arg_idx", {}))
    for i in range(3, len(pre_args)):
        if isinstance(pre_args[i], cp.ndarray):
            ptr_to_idx.setdefault(int(pre_args[i].data.ptr), i)

    out: dict[int, cp.ndarray] = {}
    for r in range(nrows):
        arr_p, buf_p, nlev, j0, nj, i0, ni, nx, plane = [int(v) for v in tbl[r]]
        ny = plane // nx
        ai = ptr_to_idx.get(arr_p)
        bi = ptr_to_idx.get(buf_p) if buf_p != 0 else None
        if buf_p == 0 or direction == 1:
            if ai is not None:
                if ai not in out:
                    out[ai] = _tan(tangents_in, ai, pre_args[ai]).copy()
                if buf_p == 0:
                    out[ai].reshape(nlev, ny, nx)[:, j0:j0 + nj, i0:i0 + ni] = 0.0
                elif bi is not None:
                    tb = _tan(tangents_in, bi, pre_args[bi]).reshape(nlev, nj, ni)
                    out[ai].reshape(nlev, ny, nx)[:, j0:j0 + nj, i0:i0 + ni] = tb
        else:
            if ai is not None and bi is not None:
                ta = _tan(tangents_in, ai, pre_args[ai]).reshape(nlev, ny, nx)
                db = cp.empty(pre_args[bi].shape, dtype=cp.float64)
                db.reshape(nlev, nj, ni)[:] = ta[:, j0:j0 + nj, i0:i0 + ni]
                out[bi] = db
    return out


# =============================================================================
# 2. diagnostics.cu :: calc_p_alpha
# =============================================================================
def _bwd_calc_p_alpha(meta_launch, pre_args, cotangents_out, grads_in):
    (thp, php, mup, thb, phb, dphbr, alb, rdnw, c1h, c2h, c3h, c4h,
     c3f, c4f, dc3f, dc4f, mub, qv, p_top, hypso, moist, base3d,
     nz, ny, nx, j0, i0, nyw, nxw, p, al, alt) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    moist_i = int(moist)
    full_win = (int(j0) == 0 and int(i0) == 0 and int(nyw) == ny_i and int(nxw) == nx_i)

    cot_p = _cot(cotangents_out, 29, p)
    cot_al = _cot(cotangents_out, 30, al)
    cot_alt = _cot(cotangents_out, 31, alt)

    g_thp = _ensure_grad(grads_in, 0, thp)
    g_php = _ensure_grad(grads_in, 1, php)
    g_mup = _ensure_grad(grads_in, 2, mup)
    g_qv = _ensure_grad(grads_in, 17, qv) if moist_i else _null_ptr()

    g_p_pass = _ensure_grad(grads_in, 29, p) if not full_win else np.uint64(0)
    g_al_pass = _ensure_grad(grads_in, 30, al) if not full_win else np.uint64(0)
    g_alt_pass = _ensure_grad(grads_in, 31, alt) if not full_win else np.uint64(0)

    _get_bwd_kernel("calc_p_alpha_bwd")(
        (_cdiv(ny_i * nx_i),), (256,),
        (thp, php, mup, thb, phb, dphbr, alb, rdnw, c1h, c2h, c3h, c4h,
         c3f, c4f, dc3f, dc4f, mub, qv,
         np.float32(p_top), np.int32(hypso), np.int32(moist_i), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         np.int32(j0), np.int32(i0), np.int32(nyw), np.int32(nxw),
         cot_p, cot_al, cot_alt,
         g_thp, g_php, g_mup, g_qv, g_p_pass, g_al_pass, g_alt_pass))


def _jvp_calc_p_alpha(meta_launch, pre_args, tangents_in):
    (thp, php, mup, thb, phb, dphbr, alb, rdnw, c1h, c2h, c3h, c4h,
     c3f, c4f, dc3f, dc4f, mub, qv, p_top, hypso, moist, base3d,
     nz, ny, nx, j0, i0, nyw, nxw, p, al, alt) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    moist_i = int(moist)
    d_p = cp.empty(p.shape, dtype=cp.float64)
    d_al = cp.empty(al.shape, dtype=cp.float64)
    d_alt = cp.empty(alt.shape, dtype=cp.float64)
    _get_jvp_kernel("calc_p_alpha_jvp")(
        (_cdiv(ny_i * nx_i),), (256,),
        (thp, php, mup, thb, phb, dphbr, alb, rdnw, c1h, c2h, c3h, c4h,
         c3f, c4f, dc3f, dc4f, mub, qv,
         np.float32(p_top), np.int32(hypso), np.int32(moist_i), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         np.int32(j0), np.int32(i0), np.int32(nyw), np.int32(nxw),
         _tan(tangents_in, 0, thp), _tan(tangents_in, 1, php), _tan(tangents_in, 2, mup),
         _tan(tangents_in, 17, qv) if moist_i else _null_ptr(),
         _tan(tangents_in, 29, p), _tan(tangents_in, 30, al), _tan(tangents_in, 31, alt),
         d_p, d_al, d_alt))
    return {29: d_p, 30: d_al, 31: d_alt}


# =============================================================================
# 3. face_mass.cu :: average_mass_faces
# =============================================================================
def _bwd_average_mass_faces(meta_launch, pre_args, cotangents_out, grads_in):
    mu, out, ny, nx, yface = pre_args
    ny_i, nx_i = int(ny), int(nx)
    cot_out = _cot(cotangents_out, 1, out)
    g_mu = _ensure_grad(grads_in, 0, mu)
    _get_bwd_kernel("average_mass_faces_bwd")(
        (_cdiv(ny_i * nx_i),), (256,),
        (cot_out, g_mu, np.int32(ny_i), np.int32(nx_i), np.int32(yface)))


def _jvp_average_mass_faces(meta_launch, pre_args, tangents_in):
    mu, out, ny, nx, yface = pre_args
    ny_i, nx_i, yf = int(ny), int(nx), int(yface)
    d_out = cp.empty(out.shape, dtype=cp.float64)
    total = (nx_i + (0 if yf else 1)) * (ny_i + (1 if yf else 0))
    _get_jvp_kernel("average_mass_faces_jvp")(
        (_cdiv(total),), (256,),
        (_tan(tangents_in, 0, mu), d_out, np.int32(ny_i), np.int32(nx_i), np.int32(yf)))
    return {1: d_out}


# =============================================================================
# 4. bandwidth_glue.cu :: glue_total_theta
# =============================================================================
def _bwd_glue_total_theta(meta_launch, pre_args, cotangents_out, grads_in):
    thb, thp, dst, n, ncol, full = pre_args
    n_i, ncol_i, full_i = int(n), int(ncol), int(full)
    cot_dst = _cot(cotangents_out, 2, dst)
    g_thp = _ensure_grad(grads_in, 1, thp)
    _get_bwd_kernel("glue_total_theta_bwd_thp")(
        (_cdiv(n_i),), (256,), (cot_dst, g_thp, np.uint64(n_i)))
    if 0 in grads_in:
        g_thb = _ensure_grad(grads_in, 0, thb)
        nthreads = n_i if full_i else (n_i // ncol_i)
        _get_bwd_kernel("glue_total_theta_bwd_thb")(
            (_cdiv(nthreads),), (256,),
            (cot_dst, g_thb, np.uint64(n_i), np.int32(ncol_i), np.int32(full_i)))


def _jvp_glue_total_theta(meta_launch, pre_args, tangents_in):
    thb, thp, dst, n, ncol, full = pre_args
    n_i, ncol_i, full_i = int(n), int(ncol), int(full)
    d_dst = cp.empty(dst.shape, dtype=cp.float64)
    _get_jvp_kernel("glue_total_theta_jvp")(
        (_cdiv(n_i),), (256,),
        (_tan(tangents_in, 0, thb), _tan(tangents_in, 1, thp), d_dst,
         np.uint64(n_i), np.int32(ncol_i), np.int32(full_i)))
    return {2: d_dst}


# =============================================================================
# 5. held_heating.cu :: add_held_heating
# =============================================================================
def _bwd_add_held_heating(meta_launch, pre_args, cotangents_out, grads_in):
    rth, hd, mub, mup, c1, c2, msft, n, ncol, mapped = pre_args
    n_i, ncol_i = int(n), int(ncol)
    cot_rth = _cot(cotangents_out, 0, rth)
    g_rth = _ensure_grad(grads_in, 0, rth)
    g_hd = _ensure_grad(grads_in, 1, hd)
    g_mup = _ensure_grad(grads_in, 3, mup)
    _get_bwd_kernel("add_held_heating_bwd")(
        (_cdiv(ncol_i),), (256,),
        (hd, mub, mup, c1, c2, msft, cot_rth, g_rth, g_hd, g_mup,
         np.uint64(n_i), np.int32(ncol_i), np.int32(mapped)))


def _jvp_add_held_heating(meta_launch, pre_args, tangents_in):
    rth, hd, mub, mup, c1, c2, msft, n, ncol, mapped = pre_args
    n_i = int(n)
    d_rth = cp.empty(rth.shape, dtype=cp.float64)
    _get_jvp_kernel("add_held_heating_jvp")(
        (_cdiv(n_i),), (256,),
        (hd, mub, mup, c1, c2, msft,
         _tan(tangents_in, 0, rth), _tan(tangents_in, 1, hd), _tan(tangents_in, 3, mup),
         d_rth, np.uint64(n_i), np.int32(ncol), np.int32(mapped)))
    return {0: d_rth}


# =============================================================================
# 6. openbc.cu :: w_damp
# =============================================================================
def _bwd_w_damp(meta_launch, pre_args, cotangents_out, grads_in):
    rw_t, ww, w, mup, mub2d, c1f, c2f, rdnw, dt, w_damp_on, w_crit_cfl, nz, ny, nx = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    cot_rw_t = _cot(cotangents_out, 0, rw_t)
    g_rw_t = _ensure_grad(grads_in, 0, rw_t)
    g_ww = _ensure_grad(grads_in, 1, ww)
    _ensure_grad(grads_in, 2, w)  # w enters only through copysignf(1, w) -> 0 derivative a.e.
    g_mup = _ensure_grad(grads_in, 3, mup)
    _get_bwd_kernel("w_damp_bwd")(
        (_cdiv(ny_i * nx_i),), (256,),
        (ww, w, mup, mub2d, c1f, c2f, rdnw,
         np.float32(dt), np.float32(w_damp_on), np.float32(w_crit_cfl),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_rw_t, g_rw_t, g_ww, g_mup))


def _jvp_w_damp(meta_launch, pre_args, tangents_in):
    rw_t, ww, w, mup, mub2d, c1f, c2f, rdnw, dt, w_damp_on, w_crit_cfl, nz, ny, nx = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    d_rw_t = cp.empty(rw_t.shape, dtype=cp.float64)
    total = (nz_i + 1) * ny_i * nx_i
    _get_jvp_kernel("w_damp_jvp")(
        (_cdiv(total),), (256,),
        (ww, w, mup, mub2d, c1f, c2f, rdnw,
         np.float32(dt), np.float32(w_damp_on), np.float32(w_crit_cfl),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, rw_t), _tan(tangents_in, 1, ww), _tan(tangents_in, 3, mup),
         d_rw_t))
    return {0: d_rw_t}


# =============================================================================
# 7. surface_w.cu :: set_surface_w (partial overwrite of w[0,:,:], pass-through k>=1!)
# =============================================================================
def _bwd_set_surface_w(meta_launch, pre_args, cotangents_out, grads_in):
    u, v, ht, msft, w, cf1, cf2, cf3, half_rdx, half_rdy, mapped, bx, by, ny, nx = pre_args
    ny_i, nx_i = int(ny), int(nx)
    nz_i = int(w.shape[0]) - 1
    cot_w = _cot(cotangents_out, 4, w)
    g_u = _ensure_grad(grads_in, 0, u)
    g_v = _ensure_grad(grads_in, 1, v)
    g_w = _ensure_grad(grads_in, 4, w)

    _get_bwd_kernel("set_surface_w_bwd_u")(
        (_cdiv(3 * ny_i * (nx_i + 1)),), (256,),
        (ht, msft, cot_w, g_u,
         np.float32(cf1), np.float32(cf2), np.float32(cf3), np.float32(half_rdx),
         np.int32(mapped), np.int32(bx), np.int32(by), np.int32(ny_i), np.int32(nx_i)))
    _get_bwd_kernel("set_surface_w_bwd_v")(
        (_cdiv(3 * (ny_i + 1) * nx_i),), (256,),
        (ht, msft, cot_w, g_v,
         np.float32(cf1), np.float32(cf2), np.float32(cf3), np.float32(half_rdy),
         np.int32(mapped), np.int32(bx), np.int32(by), np.int32(ny_i), np.int32(nx_i)))
    _get_bwd_kernel("set_surface_w_bwd_w_pass")(
        (_cdiv(nz_i * ny_i * nx_i),), (256,),
        (cot_w, g_w, np.int32(nz_i), np.int32(ny_i), np.int32(nx_i)))


def _jvp_set_surface_w(meta_launch, pre_args, tangents_in):
    u, v, ht, msft, w, cf1, cf2, cf3, half_rdx, half_rdy, mapped, bx, by, ny, nx = pre_args
    ny_i, nx_i = int(ny), int(nx)
    nz_i = int(w.shape[0]) - 1
    d_w = cp.empty(w.shape, dtype=cp.float64)
    _get_jvp_kernel("set_surface_w_jvp")(
        (_cdiv((nz_i + 1) * ny_i * nx_i),), (256,),
        (ht, msft, np.float32(cf1), np.float32(cf2), np.float32(cf3),
         np.float32(half_rdx), np.float32(half_rdy),
         np.int32(mapped), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, u), _tan(tangents_in, 1, v), _tan(tangents_in, 4, w),
         d_w))
    return {4: d_w}


# =============================================================================
# 8. tendency_coupling.py :: couple_mass_rates & couple_faces
# =============================================================================
def _bwd_couple_mass_rates(meta_launch, pre_args, cotangents_out, grads_in):
    c1h, c2h, mut, msft = pre_args[0:4]
    ins = pre_args[4:10]
    outs = pre_args[10:16]
    present = int(pre_args[16])
    wanted = int(pre_args[17])
    nslot = int(pre_args[18])
    theta_slot = int(pre_args[19])
    du, dv, mass_u, mass_v = pre_args[20:24]
    momentum = int(pre_args[24])
    mask_ring = int(pre_args[25])
    has_msf = int(pre_args[26])
    nz_i, ny_i, nx_i = int(pre_args[27]), int(pre_args[28]), int(pre_args[29])

    cots = []
    gins = []
    for s in range(6):
        active_out = (s < nslot) and bool((wanted >> s) & 1)
        active_in = active_out and bool((present >> s) & 1)
        cots.append(_cot(cotangents_out, 10 + s, outs[s]) if active_out else _null_ptr())
        gins.append(_ensure_grad(grads_in, 4 + s, ins[s]) if active_in else _null_ptr())

    cot_mu = _cot(cotangents_out, 22, mass_u) if momentum else _null_ptr()
    cot_mv = _cot(cotangents_out, 23, mass_v) if momentum else _null_ptr()
    g_du = _ensure_grad(grads_in, 20, du) if momentum else _null_ptr()
    g_dv = _ensure_grad(grads_in, 21, dv) if momentum else _null_ptr()
    g_mut = _ensure_grad(grads_in, 2, mut)

    _get_bwd_kernel("couple_mass_rates_bwd")(
        (_cdiv(ny_i * nx_i),), (256,),
        (c1h, c2h, mut, msft,
         *ins, *cots, *gins,
         np.uint32(present), np.uint32(wanted), np.int32(nslot), np.int32(theta_slot),
         du, dv, cot_mu, cot_mv, g_du, g_dv, g_mut,
         np.int32(momentum), np.int32(mask_ring), np.int32(has_msf),
         np.int64(nz_i), np.int64(ny_i), np.int64(nx_i)))


def _jvp_couple_mass_rates(meta_launch, pre_args, tangents_in):
    c1h, c2h, mut, msft = pre_args[0:4]
    ins = pre_args[4:10]
    outs = pre_args[10:16]
    present = int(pre_args[16])
    wanted = int(pre_args[17])
    nslot = int(pre_args[18])
    theta_slot = int(pre_args[19])
    du, dv, mass_u, mass_v = pre_args[20:24]
    momentum = int(pre_args[24])
    mask_ring = int(pre_args[25])
    has_msf = int(pre_args[26])
    nz_i, ny_i, nx_i = int(pre_args[27]), int(pre_args[28]), int(pre_args[29])

    dins = []
    douts = []
    res = {}
    for s in range(6):
        active_out = (s < nslot) and bool((wanted >> s) & 1)
        active_in = active_out and bool((present >> s) & 1)
        dins.append(_tan(tangents_in, 4 + s, ins[s]) if active_in else _null_ptr())
        if active_out:
            d = cp.empty(outs[s].shape, dtype=cp.float64)
            douts.append(d)
            res[10 + s] = d
        else:
            douts.append(_null_ptr())

    if momentum:
        d_du = _tan(tangents_in, 20, du)
        d_dv = _tan(tangents_in, 21, dv)
        d_mu = cp.empty(mass_u.shape, dtype=cp.float64)
        d_mv = cp.empty(mass_v.shape, dtype=cp.float64)
        res[22] = d_mu
        res[23] = d_mv
    else:
        d_du = d_dv = d_mu = d_mv = _null_ptr()

    _get_jvp_kernel("couple_mass_rates_jvp")(
        (_cdiv(nz_i * ny_i * nx_i),), (256,),
        (c1h, c2h, mut, msft, *ins, _tan(tangents_in, 2, mut),
         *dins, *douts,
         np.uint32(present), np.uint32(wanted), np.int32(nslot), np.int32(theta_slot),
         du, dv, d_du, d_dv, d_mu, d_mv,
         np.int32(momentum), np.int32(mask_ring), np.int32(has_msf),
         np.int64(nz_i), np.int64(ny_i), np.int64(nx_i)))
    return res


def _bwd_couple_faces(meta_launch, pre_args, cotangents_out, grads_in):
    mass_u, mass_v, msfu, msfv, ru, rv, mask_ring, open_x, open_y, has_msf, nz, ny, nx = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    cot_ru = _cot(cotangents_out, 4, ru)
    cot_rv = _cot(cotangents_out, 5, rv)
    g_mu = _ensure_grad(grads_in, 0, mass_u)
    g_mv = _ensure_grad(grads_in, 1, mass_v)
    _get_bwd_kernel("couple_faces_bwd")(
        (_cdiv(nz_i * ny_i * nx_i),), (256,),
        (msfu, msfv, cot_ru, cot_rv, g_mu, g_mv,
         np.int32(mask_ring), np.int32(open_x), np.int32(open_y), np.int32(has_msf),
         np.int64(nz_i), np.int64(ny_i), np.int64(nx_i)))


def _jvp_couple_faces(meta_launch, pre_args, tangents_in):
    mass_u, mass_v, msfu, msfv, ru, rv, mask_ring, open_x, open_y, has_msf, nz, ny, nx = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    d_ru = cp.empty(ru.shape, dtype=cp.float64)
    d_rv = cp.empty(rv.shape, dtype=cp.float64)
    total = ru.size + rv.size
    _get_jvp_kernel("couple_faces_jvp")(
        (_cdiv(total),), (256,),
        (msfu, msfv, _tan(tangents_in, 0, mass_u), _tan(tangents_in, 1, mass_v),
         d_ru, d_rv,
         np.int32(mask_ring), np.int32(open_x), np.int32(open_y), np.int32(has_msf),
         np.int64(nz_i), np.int64(ny_i), np.int64(nx_i)))
    return {4: d_ru, 5: d_rv}


# =============================================================================
# 9. dycore.cu :: slow_buoyancy
# =============================================================================
def _bwd_slow_buoyancy(meta_launch, pre_args, cotangents_out, grads_in):
    (rw_t, p, pb, mup, mub2d, qv, qc, qr, qi, qs, qg, qh,
     rdn, rdnw, c1f, c2f, msft, moist_mode, has_msf, base3d, nz, ny, nx) = pre_args
    mm, nz_i, ny_i, nx_i = int(moist_mode), int(nz), int(ny), int(nx)
    cot_rw_t = _cot(cotangents_out, 0, rw_t)
    g_rw_t = _ensure_grad(grads_in, 0, rw_t)
    g_p = _ensure_grad(grads_in, 1, p)
    g_mup = _ensure_grad(grads_in, 3, mup)
    g_qv = _ensure_grad(grads_in, 5, qv) if mm >= 1 else _null_ptr()
    g_qc = _ensure_grad(grads_in, 6, qc) if mm >= 1 else _null_ptr()
    g_qr = _ensure_grad(grads_in, 7, qr) if mm >= 1 else _null_ptr()
    g_qi = _ensure_grad(grads_in, 8, qi) if mm >= 2 else _null_ptr()
    g_qs = _ensure_grad(grads_in, 9, qs) if mm >= 2 else _null_ptr()
    g_qg = _ensure_grad(grads_in, 10, qg) if mm >= 2 else _null_ptr()
    g_qh = _ensure_grad(grads_in, 11, qh) if mm == 3 else _null_ptr()
    _get_bwd_kernel("slow_buoyancy_bwd")(
        (_cdiv(ny_i * nx_i),), (256,),
        (p, pb, mup, mub2d, qv, qc, qr, qi, qs, qg, qh,
         rdn, rdnw, c1f, c2f, msft,
         np.int32(mm), np.int32(has_msf), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_rw_t, g_rw_t, g_p, g_mup,
         g_qv, g_qc, g_qr, g_qi, g_qs, g_qg, g_qh))


def _jvp_slow_buoyancy(meta_launch, pre_args, tangents_in):
    (rw_t, p, pb, mup, mub2d, qv, qc, qr, qi, qs, qg, qh,
     rdn, rdnw, c1f, c2f, msft, moist_mode, has_msf, base3d, nz, ny, nx) = pre_args
    mm, nz_i, ny_i, nx_i = int(moist_mode), int(nz), int(ny), int(nx)
    d_rw_t = cp.empty(rw_t.shape, dtype=cp.float64)
    _get_jvp_kernel("slow_buoyancy_jvp")(
        (_cdiv((nz_i + 1) * ny_i * nx_i),), (256,),
        (p, pb, mup, mub2d, qv, qc, qr, qi, qs, qg, qh,
         rdn, rdnw, c1f, c2f, msft,
         np.int32(mm), np.int32(has_msf), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, rw_t), _tan(tangents_in, 1, p), _tan(tangents_in, 3, mup),
         _tan(tangents_in, 5, qv) if mm >= 1 else _null_ptr(),
         _tan(tangents_in, 6, qc) if mm >= 1 else _null_ptr(),
         _tan(tangents_in, 7, qr) if mm >= 1 else _null_ptr(),
         _tan(tangents_in, 8, qi) if mm >= 2 else _null_ptr(),
         _tan(tangents_in, 9, qs) if mm >= 2 else _null_ptr(),
         _tan(tangents_in, 10, qg) if mm >= 2 else _null_ptr(),
         _tan(tangents_in, 11, qh) if mm == 3 else _null_ptr(),
         d_rw_t))
    return {0: d_rw_t}


# =============================================================================
# 10. dycore.cu :: small_step_init_column & small_step_finish_column
# =============================================================================
def _bwd_small_step_init_column(meta_launch, pre_args, cotangents_out, grads_in):
    (w_pp, th_pp, ph_pp, mu_pp, al_pp, p_pp, p_pp_old,
     w0, w, thp0, thp, php0, php, p, alt, mup0, mup,
     mub2d, thb, c1h, c2h, c1f, c2f, rdnw, msft,
     has_msf, base3d, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    _get_bwd_kernel("small_step_init_column_bwd")(
        (_cdiv(ny_i * nx_i),), (256,),
        (w0, w, thp0, thp, php0, php, p, alt, mup0, mup,
         mub2d, thb, c1h, c2h, c1f, c2f, rdnw, msft,
         np.int32(has_msf), np.int32(base3d), np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _cot(cotangents_out, 0, w_pp), _cot(cotangents_out, 1, th_pp),
         _cot(cotangents_out, 2, ph_pp), _cot(cotangents_out, 3, mu_pp),
         _cot(cotangents_out, 4, al_pp), _cot(cotangents_out, 5, p_pp),
         _cot(cotangents_out, 6, p_pp_old),
         _ensure_grad(grads_in, 7, w0), _ensure_grad(grads_in, 8, w),
         _ensure_grad(grads_in, 9, thp0), _ensure_grad(grads_in, 10, thp),
         _ensure_grad(grads_in, 11, php0), _ensure_grad(grads_in, 12, php),
         _ensure_grad(grads_in, 13, p), _ensure_grad(grads_in, 14, alt),
         _ensure_grad(grads_in, 15, mup0), _ensure_grad(grads_in, 16, mup)))


def _jvp_small_step_init_column(meta_launch, pre_args, tangents_in):
    (w_pp, th_pp, ph_pp, mu_pp, al_pp, p_pp, p_pp_old,
     w0, w, thp0, thp, php0, php, p, alt, mup0, mup,
     mub2d, thb, c1h, c2h, c1f, c2f, rdnw, msft,
     has_msf, base3d, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    outs = [cp.empty(pre_args[i].shape, dtype=cp.float64) for i in range(7)]
    _get_jvp_kernel("small_step_init_column_jvp")(
        (_cdiv(ny_i * nx_i),), (256,),
        (w0, w, thp0, thp, php0, php, p, alt, mup0, mup,
         mub2d, thb, c1h, c2h, c1f, c2f, rdnw, msft,
         np.int32(has_msf), np.int32(base3d), np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 7, w0), _tan(tangents_in, 8, w),
         _tan(tangents_in, 9, thp0), _tan(tangents_in, 10, thp),
         _tan(tangents_in, 11, php0), _tan(tangents_in, 12, php),
         _tan(tangents_in, 13, p), _tan(tangents_in, 14, alt),
         _tan(tangents_in, 15, mup0), _tan(tangents_in, 16, mup),
         *outs))
    return {i: outs[i] for i in range(7)}


def _bwd_small_step_finish_column(meta_launch, pre_args, cotangents_out, grads_in):
    (w, thp, php, mup, w_pp, th_pp, ph_pp, mu_pp,
     mub2d, thb, c1h, c2h, c1f, c2f, msft, h_diabatic,
     hdiab_dt, remove_hdiab, has_msf, base3d, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    rm = int(remove_hdiab)
    g_hdiab = _ensure_grad(grads_in, 15, h_diabatic) if rm else _null_ptr()
    _get_bwd_kernel("small_step_finish_column_bwd")(
        (_cdiv(ny_i * nx_i),), (256,),
        (w, thp, mup, w_pp, th_pp, mu_pp, mub2d, thb, c1h, c2h, c1f, c2f, msft, h_diabatic,
         np.float32(hdiab_dt), np.int32(rm), np.int32(has_msf), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _cot(cotangents_out, 0, w), _cot(cotangents_out, 1, thp),
         _cot(cotangents_out, 2, php), _cot(cotangents_out, 3, mup),
         _ensure_grad(grads_in, 0, w), _ensure_grad(grads_in, 1, thp),
         _ensure_grad(grads_in, 2, php), _ensure_grad(grads_in, 3, mup),
         _ensure_grad(grads_in, 4, w_pp), _ensure_grad(grads_in, 5, th_pp),
         _ensure_grad(grads_in, 6, ph_pp), _ensure_grad(grads_in, 7, mu_pp),
         g_hdiab))


def _jvp_small_step_finish_column(meta_launch, pre_args, tangents_in):
    (w, thp, php, mup, w_pp, th_pp, ph_pp, mu_pp,
     mub2d, thb, c1h, c2h, c1f, c2f, msft, h_diabatic,
     hdiab_dt, remove_hdiab, has_msf, base3d, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    rm = int(remove_hdiab)
    outs = [cp.empty(pre_args[i].shape, dtype=cp.float64) for i in range(4)]
    _get_jvp_kernel("small_step_finish_column_jvp")(
        (_cdiv(ny_i * nx_i),), (256,),
        (w, thp, mup, w_pp, th_pp, mu_pp, mub2d, thb, c1h, c2h, c1f, c2f, msft, h_diabatic,
         np.float32(hdiab_dt), np.int32(rm), np.int32(has_msf), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, w), _tan(tangents_in, 1, thp),
         _tan(tangents_in, 2, php), _tan(tangents_in, 3, mup),
         _tan(tangents_in, 4, w_pp), _tan(tangents_in, 5, th_pp),
         _tan(tangents_in, 6, ph_pp), _tan(tangents_in, 7, mu_pp),
         _tan(tangents_in, 15, h_diabatic) if rm else _null_ptr(),
         *outs))
    return {i: outs[i] for i in range(4)}


# =============================================================================
# 11. dycore.cu :: small_step_init_uv & small_step_finish_uv
# =============================================================================
def _bwd_small_step_init_uv(meta_launch, pre_args, cotangents_out, grads_in):
    (u_pp, v_pp, u0, v0, u, v, mup0, mup, mub2d,
     c1h, c2h, msfu, msfv, has_msf, bx, by, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    cot_u_pp = _cot(cotangents_out, 0, u_pp)
    cot_v_pp = _cot(cotangents_out, 1, v_pp)
    _get_bwd_kernel("small_step_init_uv_bwd_vel")(
        (_cdiv(nz_i * (ny_i + 1) * (nx_i + 1)),), (256,),
        (mup0, mup, mub2d, c1h, c2h, msfu, msfv,
         np.int32(has_msf), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_u_pp, cot_v_pp,
         _ensure_grad(grads_in, 2, u0), _ensure_grad(grads_in, 3, v0),
         _ensure_grad(grads_in, 4, u), _ensure_grad(grads_in, 5, v)))
    _get_bwd_kernel("small_step_init_uv_bwd_mu")(
        (_cdiv(ny_i * nx_i),), (256,),
        (u0, v0, u, v, c1h, msfu, msfv,
         np.int32(has_msf), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_u_pp, cot_v_pp,
         _ensure_grad(grads_in, 6, mup0), _ensure_grad(grads_in, 7, mup)))


def _jvp_small_step_init_uv(meta_launch, pre_args, tangents_in):
    (u_pp, v_pp, u0, v0, u, v, mup0, mup, mub2d,
     c1h, c2h, msfu, msfv, has_msf, bx, by, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    d_u_pp = cp.empty(u_pp.shape, dtype=cp.float64)
    d_v_pp = cp.empty(v_pp.shape, dtype=cp.float64)
    _get_jvp_kernel("small_step_init_uv_jvp")(
        (_cdiv(nz_i * (ny_i + 1) * (nx_i + 1)),), (256,),
        (u0, v0, u, v, mup0, mup, mub2d, c1h, c2h, msfu, msfv,
         np.int32(has_msf), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 2, u0), _tan(tangents_in, 3, v0),
         _tan(tangents_in, 4, u), _tan(tangents_in, 5, v),
         _tan(tangents_in, 6, mup0), _tan(tangents_in, 7, mup),
         d_u_pp, d_v_pp))
    return {0: d_u_pp, 1: d_v_pp}


def _bwd_small_step_finish_uv(meta_launch, pre_args, cotangents_out, grads_in):
    (u, v, u_pp, v_pp, mup, mu_pp, mub2d,
     c1h, c2h, msfu, msfv, has_msf, bx, by, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    cot_u = _cot(cotangents_out, 0, u)
    cot_v = _cot(cotangents_out, 1, v)
    _get_bwd_kernel("small_step_finish_uv_bwd_vel")(
        (_cdiv(nz_i * (ny_i + 1) * (nx_i + 1)),), (256,),
        (mup, mu_pp, mub2d, c1h, c2h, msfu, msfv,
         np.int32(has_msf), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_u, cot_v,
         _ensure_grad(grads_in, 0, u), _ensure_grad(grads_in, 1, v),
         _ensure_grad(grads_in, 2, u_pp), _ensure_grad(grads_in, 3, v_pp)))
    _get_bwd_kernel("small_step_finish_uv_bwd_mu")(
        (_cdiv(ny_i * nx_i),), (256,),
        (u, v, u_pp, v_pp, mup, mu_pp, mub2d, c1h, c2h, msfu, msfv,
         np.int32(has_msf), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_u, cot_v,
         _ensure_grad(grads_in, 4, mup), _ensure_grad(grads_in, 5, mu_pp)))


def _jvp_small_step_finish_uv(meta_launch, pre_args, tangents_in):
    (u, v, u_pp, v_pp, mup, mu_pp, mub2d,
     c1h, c2h, msfu, msfv, has_msf, bx, by, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    d_u = cp.empty(u.shape, dtype=cp.float64)
    d_v = cp.empty(v.shape, dtype=cp.float64)
    _get_jvp_kernel("small_step_finish_uv_jvp")(
        (_cdiv(nz_i * (ny_i + 1) * (nx_i + 1)),), (256,),
        (u, v, u_pp, v_pp, mup, mu_pp, mub2d, c1h, c2h, msfu, msfv,
         np.int32(has_msf), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, u), _tan(tangents_in, 1, v),
         _tan(tangents_in, 2, u_pp), _tan(tangents_in, 3, v_pp),
         _tan(tangents_in, 4, mup), _tan(tangents_in, 5, mu_pp),
         d_u, d_v))
    return {0: d_u, 1: d_v}


# =============================================================================
# 12. dycore.cu :: slow_pgf
# =============================================================================
def _bwd_slow_pgf(meta_launch, pre_args, cotangents_out, grads_in):
    (ru_t, rv_t, p, pb, al, alt, php, phb, mup, mub2d,
     c1h, c2h, rdnw, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1,
     cqu, cqv, use_cq, rdx, rdy, half_rdx, half_rdy, bx, by, base3d,
     nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    ucq = int(use_cq)
    cot_ru_t = _cot(cotangents_out, 0, ru_t)
    cot_rv_t = _cot(cotangents_out, 1, rv_t)
    g_cqu = _ensure_grad(grads_in, 21, cqu) if ucq else _null_ptr()
    g_cqv = _ensure_grad(grads_in, 22, cqv) if ucq else _null_ptr()

    _get_bwd_kernel("slow_pgf_bwd_face")(
        (_cdiv(nz_i * (ny_i + 1) * (nx_i + 1)),), (256,),
        (p, pb, al, alt, php, phb, mup, mub2d, c1h, c2h, rdnw, fnm, fnp,
         np.float32(cf1), np.float32(cf2), np.float32(cf3),
         np.int32(top_lid), np.float32(cfn), np.float32(cfn1),
         np.int32(ucq), np.float32(rdx), np.float32(rdy),
         np.float32(half_rdx), np.float32(half_rdy),
         np.int32(bx), np.int32(by), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_ru_t, cot_rv_t,
         _ensure_grad(grads_in, 0, ru_t), _ensure_grad(grads_in, 1, rv_t),
         g_cqu, g_cqv))
    _get_bwd_kernel("slow_pgf_bwd_col")(
        (_cdiv(ny_i * nx_i),), (256,),
        (p, pb, al, alt, php, phb, mup, mub2d, c1h, c2h, rdnw, fnm, fnp,
         np.float32(cf1), np.float32(cf2), np.float32(cf3),
         np.int32(top_lid), np.float32(cfn), np.float32(cfn1),
         cqu, cqv, np.int32(ucq), np.float32(rdx), np.float32(rdy),
         np.float32(half_rdx), np.float32(half_rdy),
         np.int32(bx), np.int32(by), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_ru_t, cot_rv_t,
         _ensure_grad(grads_in, 2, p), _ensure_grad(grads_in, 4, al),
         _ensure_grad(grads_in, 5, alt), _ensure_grad(grads_in, 6, php),
         _ensure_grad(grads_in, 8, mup)))


def _jvp_slow_pgf(meta_launch, pre_args, tangents_in):
    (ru_t, rv_t, p, pb, al, alt, php, phb, mup, mub2d,
     c1h, c2h, rdnw, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1,
     cqu, cqv, use_cq, rdx, rdy, half_rdx, half_rdy, bx, by, base3d,
     nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    ucq = int(use_cq)
    d_ru_t = cp.empty(ru_t.shape, dtype=cp.float64)
    d_rv_t = cp.empty(rv_t.shape, dtype=cp.float64)
    _get_jvp_kernel("slow_pgf_jvp")(
        (_cdiv(nz_i * (ny_i + 1) * (nx_i + 1)),), (256,),
        (p, pb, al, alt, php, phb, mup, mub2d, c1h, c2h, rdnw, fnm, fnp,
         np.float32(cf1), np.float32(cf2), np.float32(cf3),
         np.int32(top_lid), np.float32(cfn), np.float32(cfn1),
         cqu, cqv, np.int32(ucq), np.float32(rdx), np.float32(rdy),
         np.float32(half_rdx), np.float32(half_rdy),
         np.int32(bx), np.int32(by), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, ru_t), _tan(tangents_in, 1, rv_t),
         _tan(tangents_in, 2, p), _tan(tangents_in, 4, al),
         _tan(tangents_in, 5, alt), _tan(tangents_in, 6, php), _tan(tangents_in, 8, mup),
         _tan(tangents_in, 21, cqu) if ucq else _null_ptr(),
         _tan(tangents_in, 22, cqv) if ucq else _null_ptr(),
         d_ru_t, d_rv_t))
    return {0: d_ru_t, 1: d_rv_t}


# =============================================================================
# 13. dycore.cu :: slow_geopotential
# =============================================================================
def _bwd_slow_geopotential(meta_launch, pre_args, cotangents_out, grads_in):
    (rph_t, ww, w, u, v, php, phb, mup, mub2d, rdnw, fnm, fnp,
     c1f, c2f, cfn, cfn1, msft, msfu, msfv, qrdx, qrdy,
     has_msf, bx, by, specified, order, add_vertical, base3d,
     nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    cot_rph_t = _cot(cotangents_out, 0, rph_t)
    g_rph_t = _ensure_grad(grads_in, 0, rph_t)
    g_ww = _ensure_grad(grads_in, 1, ww)
    g_w = _ensure_grad(grads_in, 2, w)
    g_u = _ensure_grad(grads_in, 3, u)
    g_v = _ensure_grad(grads_in, 4, v)
    g_php = _ensure_grad(grads_in, 5, php)
    g_mup = _ensure_grad(grads_in, 7, mup)

    _get_bwd_kernel("slow_geopotential_bwd_vert")(
        (_cdiv(ny_i * nx_i),), (256,),
        (ww, w, php, phb, mup, mub2d, rdnw, fnm, fnp, c1f, c2f, msft,
         np.int32(has_msf), np.int32(add_vertical), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_rph_t, g_rph_t, g_ww, g_w, g_php, g_mup))
    _get_bwd_kernel("slow_geopotential_bwd_php")(
        (_cdiv(nz_i * ny_i * nx_i),), (256,),
        (u, v, mup, mub2d, c1f, c2f, np.float32(cfn), np.float32(cfn1),
         msft, msfu, msfv, np.float32(qrdx), np.float32(qrdy),
         np.int32(has_msf), np.int32(bx), np.int32(by), np.int32(specified), np.int32(order),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_rph_t, g_php))
    _get_bwd_kernel("slow_geopotential_bwd_u")(
        (_cdiv(nz_i * ny_i * (nx_i + 1)),), (256,),
        (php, phb, mup, mub2d, c1f, c2f, np.float32(cfn), np.float32(cfn1),
         msft, msfu, np.float32(qrdx),
         np.int32(has_msf), np.int32(bx), np.int32(specified), np.int32(order), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_rph_t, g_u))
    _get_bwd_kernel("slow_geopotential_bwd_v")(
        (_cdiv(nz_i * (ny_i + 1) * nx_i),), (256,),
        (php, phb, mup, mub2d, c1f, c2f, np.float32(cfn), np.float32(cfn1),
         msft, msfv, np.float32(qrdy),
         np.int32(has_msf), np.int32(by), np.int32(specified), np.int32(order), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_rph_t, g_v))
    _get_bwd_kernel("slow_geopotential_bwd_mup")(
        (_cdiv(ny_i * nx_i),), (256,),
        (u, v, php, phb, c1f, np.float32(cfn), np.float32(cfn1),
         msft, msfu, msfv, np.float32(qrdx), np.float32(qrdy),
         np.int32(has_msf), np.int32(bx), np.int32(by), np.int32(specified),
         np.int32(order), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_rph_t, g_mup))


def _jvp_slow_geopotential(meta_launch, pre_args, tangents_in):
    (rph_t, ww, w, u, v, php, phb, mup, mub2d, rdnw, fnm, fnp,
     c1f, c2f, cfn, cfn1, msft, msfu, msfv, qrdx, qrdy,
     has_msf, bx, by, specified, order, add_vertical, base3d,
     nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    d_rph_t = cp.empty(rph_t.shape, dtype=cp.float64)
    _get_jvp_kernel("slow_geopotential_jvp")(
        (_cdiv((nz_i + 1) * ny_i * nx_i),), (256,),
        (ww, w, u, v, php, phb, mup, mub2d, rdnw, fnm, fnp, c1f, c2f,
         np.float32(cfn), np.float32(cfn1), msft, msfu, msfv,
         np.float32(qrdx), np.float32(qrdy),
         np.int32(has_msf), np.int32(bx), np.int32(by), np.int32(specified),
         np.int32(order), np.int32(add_vertical), np.int32(base3d),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, rph_t), _tan(tangents_in, 1, ww), _tan(tangents_in, 2, w),
         _tan(tangents_in, 3, u), _tan(tangents_in, 4, v),
         _tan(tangents_in, 5, php), _tan(tangents_in, 7, mup),
         d_rph_t))
    return {0: d_rph_t}


# =============================================================================
# 14. coriolis_map.cu :: coriolis_curvature
# =============================================================================
def _bwd_coriolis_curvature(meta_launch, pre_args, cotangents_out, grads_in):
    (ru, rv, u, v, w, mut, msft, msfu, msfv, f, e, sina, cosa,
     c1f, c2f, fzm, fzp, rdx, rdy, ru_t, rv_t, rw_t,
     bx, by, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    cot_ru_t = _cot(cotangents_out, 19, ru_t)
    cot_rv_t = _cot(cotangents_out, 20, rv_t)
    cot_rw_t = _cot(cotangents_out, 21, rw_t)

    g_vxgm = cp.empty((nz_i, ny_i, nx_i), dtype=cp.float64)
    _get_bwd_kernel("coriolis_bwd_vxgm")(
        (_cdiv(nz_i * ny_i * nx_i),), (256,),
        (ru, rv, np.int32(bx), np.int32(by), np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_ru_t, cot_rv_t, g_vxgm))
    _get_bwd_kernel("coriolis_bwd_w_mut")(
        (_cdiv(ny_i * nx_i),), (256,),
        (u, v, w, mut, msft, e, sina, cosa, c1f, c2f,
         np.int32(bx), np.int32(by), np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         cot_ru_t, cot_rv_t, cot_rw_t,
         _ensure_grad(grads_in, 4, w), _ensure_grad(grads_in, 5, mut),
         _ensure_grad(grads_in, 21, rw_t)))
    _get_bwd_kernel("coriolis_bwd_u_ru")(
        (_cdiv(nz_i * ny_i * (nx_i + 1)),), (256,),
        (ru, u, v, w, mut, msft, msfu, msfv, f, e, cosa, c1f, c2f, fzm, fzp,
         np.float32(rdx), np.float32(rdy), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         g_vxgm, cot_ru_t, cot_rv_t, cot_rw_t,
         _ensure_grad(grads_in, 0, ru), _ensure_grad(grads_in, 2, u),
         _ensure_grad(grads_in, 19, ru_t)))
    _get_bwd_kernel("coriolis_bwd_v_rv")(
        (_cdiv(nz_i * (ny_i + 1) * nx_i),), (256,),
        (rv, u, v, w, mut, msft, msfu, msfv, f, e, sina, c1f, c2f, fzm, fzp,
         np.float32(rdx), np.float32(rdy), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         g_vxgm, cot_ru_t, cot_rv_t, cot_rw_t,
         _ensure_grad(grads_in, 1, rv), _ensure_grad(grads_in, 3, v),
         _ensure_grad(grads_in, 20, rv_t)))


def _jvp_coriolis_curvature(meta_launch, pre_args, tangents_in):
    (ru, rv, u, v, w, mut, msft, msfu, msfv, f, e, sina, cosa,
     c1f, c2f, fzm, fzp, rdx, rdy, ru_t, rv_t, rw_t,
     bx, by, nz, ny, nx) = pre_args
    nz_i, ny_i, nx_i = int(nz), int(ny), int(nx)
    d_ru_t = cp.empty(ru_t.shape, dtype=cp.float64)
    d_rv_t = cp.empty(rv_t.shape, dtype=cp.float64)
    d_rw_t = cp.empty(rw_t.shape, dtype=cp.float64)
    _get_jvp_kernel("coriolis_curvature_jvp")(
        (_cdiv((nz_i + 1) * (ny_i + 1) * (nx_i + 1)),), (256,),
        (ru, rv, u, v, w, mut, msft, msfu, msfv, f, e, sina, cosa, c1f, c2f, fzm, fzp,
         np.float32(rdx), np.float32(rdy), np.int32(bx), np.int32(by),
         np.int32(nz_i), np.int32(ny_i), np.int32(nx_i),
         _tan(tangents_in, 0, ru), _tan(tangents_in, 1, rv),
         _tan(tangents_in, 2, u), _tan(tangents_in, 3, v),
         _tan(tangents_in, 4, w), _tan(tangents_in, 5, mut),
         _tan(tangents_in, 19, ru_t), _tan(tangents_in, 20, rv_t), _tan(tangents_in, 21, rw_t),
         d_ru_t, d_rv_t, d_rw_t))
    return {19: d_ru_t, 20: d_rv_t, 21: d_rw_t}


# =============================================================================
# 15. microphysics_validation.cu :: microphysics_validate_outputs (read-only no-op)
# =============================================================================
def _bwd_microphysics_validate_outputs(meta_launch, pre_args, cotangents_out, grads_in):
    # Read-only finite/range check into uint32 bitmask; zero float outputs mutated.
    for i in range(9):
        if i in grads_in:
            continue
        # Do not modify grads_in; if caller requested grad for float inputs, zero contribution.
    return


def _jvp_microphysics_validate_outputs(meta_launch, pre_args, tangents_in):
    return {}


# =============================================================================
# 16. hail.cu :: hail_prepare, hail_duration, hail_psd, hailcast_columns_wrf39
# =============================================================================
def _bwd_hail_prepare(meta_launch, pre_args, cotangents_out, grads_in):
    theta, p, alt, qv, phb, php, w, t, z, rho, mask, nx, ny, nz, base_profile = pre_args
    nx_i, ny_i, nz_i = int(nx), int(ny), int(nz)
    _ensure_grad(grads_in, 6, w)  # step function mask(w>=10) -> 0 derivative a.e.
    _get_bwd_kernel("hail_prepare_bwd")(
        (_cdiv(nx_i * ny_i),), (256,),
        (theta, p, alt, qv, np.int32(nx_i), np.int32(ny_i), np.int32(nz_i),
         _cot(cotangents_out, 7, t), _cot(cotangents_out, 8, z), _cot(cotangents_out, 9, rho),
         _ensure_grad(grads_in, 0, theta), _ensure_grad(grads_in, 1, p),
         _ensure_grad(grads_in, 2, alt), _ensure_grad(grads_in, 3, qv),
         _ensure_grad(grads_in, 5, php)))


def _jvp_hail_prepare(meta_launch, pre_args, tangents_in):
    theta, p, alt, qv, phb, php, w, t, z, rho, mask, nx, ny, nz, base_profile = pre_args
    nx_i, ny_i, nz_i = int(nx), int(ny), int(nz)
    d_t = cp.empty(t.shape, dtype=cp.float64)
    d_z = cp.empty(z.shape, dtype=cp.float64)
    d_rho = cp.empty(rho.shape, dtype=cp.float64)
    d_mask = cp.zeros(mask.shape, dtype=cp.float64)
    _get_jvp_kernel("hail_prepare_jvp")(
        (_cdiv(nx_i * ny_i),), (256,),
        (theta, p, alt, qv, np.int32(nx_i), np.int32(ny_i), np.int32(nz_i),
         _tan(tangents_in, 0, theta), _tan(tangents_in, 1, p),
         _tan(tangents_in, 2, alt), _tan(tangents_in, 3, qv), _tan(tangents_in, 5, php),
         d_t, d_z, d_rho))
    return {7: d_t, 8: d_z, 9: d_rho, 10: d_mask}


def _bwd_hail_duration(meta_launch, pre_args, cotangents_out, grads_in):
    mask, oldmask, olddur, dur, nx, ny, dt, px, py = pre_args
    nx_i, ny_i = int(nx), int(ny)
    _ensure_grad(grads_in, 0, mask)
    _ensure_grad(grads_in, 1, oldmask)
    g_olddur = _ensure_grad(grads_in, 2, olddur)
    _get_bwd_kernel("hail_duration_bwd")(
        (_cdiv(nx_i * ny_i),), (256,),
        (mask, oldmask, olddur, np.int32(nx_i), np.int32(ny_i), np.int32(px), np.int32(py),
         _cot(cotangents_out, 3, dur), g_olddur))


def _jvp_hail_duration(meta_launch, pre_args, tangents_in):
    mask, oldmask, olddur, dur, nx, ny, dt, px, py = pre_args
    nx_i, ny_i = int(nx), int(ny)
    d_dur = cp.empty(dur.shape, dtype=cp.float64)
    _get_jvp_kernel("hail_duration_jvp")(
        (_cdiv(nx_i * ny_i),), (256,),
        (mask, oldmask, olddur, np.int32(nx_i), np.int32(ny_i), np.int32(px), np.int32(py),
         _tan(tangents_in, 2, olddur), d_dur))
    return {3: d_dur}


def _bwd_hail_psd(meta_launch, pre_args, cotangents_out, grads_in):
    (rho, qg, ng, vg, qh, nh, vh, lowest, column, runlowest, runcolumn,
     nx, ny, nz, num_g, vol_g, num_h, vol_h, thompson,
     dens_g, dens_h, alpha_g, alpha_h, intercept, intercept_h) = pre_args
    nx_i, ny_i, nz_i = int(nx), int(ny), int(nz)
    ng_f, vg_f, nh_f, vh_f = int(num_g), int(vol_g), int(num_h), int(vol_h)
    hail_on = bool(nh_f or float(intercept_h) > 0.0)

    _get_bwd_kernel("hail_psd_bwd")(
        (_cdiv(nx_i * ny_i),), (256,),
        (rho, qg, ng, vg, qh, nh, vh, lowest, column, runlowest, runcolumn,
         np.int32(nx_i), np.int32(ny_i), np.int32(nz_i),
         np.int32(ng_f), np.int32(vg_f), np.int32(nh_f), np.int32(vh_f), np.int32(thompson),
         np.float32(dens_g), np.float32(dens_h), np.float32(alpha_g), np.float32(alpha_h),
         np.float32(intercept), np.float32(intercept_h),
         _cot(cotangents_out, 7, lowest), _cot(cotangents_out, 8, column),
         _cot(cotangents_out, 9, runlowest), _cot(cotangents_out, 10, runcolumn),
         _ensure_grad(grads_in, 0, rho), _ensure_grad(grads_in, 1, qg),
         _ensure_grad(grads_in, 2, ng) if ng_f else _null_ptr(),
         _ensure_grad(grads_in, 3, vg) if vg_f else _null_ptr(),
         _ensure_grad(grads_in, 4, qh) if hail_on else _null_ptr(),
         _ensure_grad(grads_in, 5, nh) if nh_f else _null_ptr(),
         _ensure_grad(grads_in, 6, vh) if (hail_on and vh_f) else _null_ptr(),
         _ensure_grad(grads_in, 7, lowest), _ensure_grad(grads_in, 8, column),
         _ensure_grad(grads_in, 9, runlowest), _ensure_grad(grads_in, 10, runcolumn)))


def _jvp_hail_psd(meta_launch, pre_args, tangents_in):
    (rho, qg, ng, vg, qh, nh, vh, lowest, column, runlowest, runcolumn,
     nx, ny, nz, num_g, vol_g, num_h, vol_h, thompson,
     dens_g, dens_h, alpha_g, alpha_h, intercept, intercept_h) = pre_args
    nx_i, ny_i, nz_i = int(nx), int(ny), int(nz)
    ng_f, vg_f, nh_f, vh_f = int(num_g), int(vol_g), int(num_h), int(vol_h)
    hail_on = bool(nh_f or float(intercept_h) > 0.0)
    outs = [cp.empty(pre_args[i].shape, dtype=cp.float64) for i in (7, 8, 9, 10)]
    _get_jvp_kernel("hail_psd_jvp")(
        (_cdiv(nx_i * ny_i),), (256,),
        (rho, qg, ng, vg, qh, nh, vh, lowest, column, runlowest, runcolumn,
         np.int32(nx_i), np.int32(ny_i), np.int32(nz_i),
         np.int32(ng_f), np.int32(vg_f), np.int32(nh_f), np.int32(vh_f), np.int32(thompson),
         np.float32(dens_g), np.float32(dens_h), np.float32(alpha_g), np.float32(alpha_h),
         np.float32(intercept), np.float32(intercept_h),
         _tan(tangents_in, 0, rho), _tan(tangents_in, 1, qg),
         _tan(tangents_in, 2, ng) if ng_f else _null_ptr(),
         _tan(tangents_in, 3, vg) if vg_f else _null_ptr(),
         _tan(tangents_in, 4, qh) if hail_on else _null_ptr(),
         _tan(tangents_in, 5, nh) if nh_f else _null_ptr(),
         _tan(tangents_in, 6, vh) if (hail_on and vh_f) else _null_ptr(),
         _tan(tangents_in, 7, lowest), _tan(tangents_in, 8, column),
         _tan(tangents_in, 9, runlowest), _tan(tangents_in, 10, runcolumn),
         *outs))
    return {7: outs[0], 8: outs[1], 9: outs[2], 10: outs[3]}


def _bwd_hailcast_columns_wrf39(meta_launch, pre_args, cotangents_out, grads_in):
    """Post-step HAILCAST diagnostic (unused by prognostic state).
    Columns with dur <= 900 s are untouched -> straight cotangent pass-through for outputs 13..21.
    """
    dur = pre_args[12]
    nx_i, ny_i = int(pre_args[22]), int(pre_args[23])
    kern = _get_bwd_kernel("hailcast_columns_wrf39_bwd_pass")
    for oi in range(13, 22):
        if oi in cotangents_out or oi in grads_in:
            cot = _cot(cotangents_out, oi, pre_args[oi])
            g_o = _ensure_grad(grads_in, oi, pre_args[oi])
            kern((_cdiv(nx_i * ny_i),), (256,), (dur, cot, g_o, np.int32(nx_i), np.int32(ny_i)))
    for ii in range(13):
        if ii in grads_in:
            continue


def _jvp_hailcast_columns_wrf39(meta_launch, pre_args, tangents_in):
    dur = pre_args[12]
    mask = (dur <= 900.0).astype(cp.float64)
    return {oi: _tan(tangents_in, oi, pre_args[oi]) * mask for oi in range(13, 22)}


# =============================================================================
# Public Handler Registries (ALL 25 dycore_core kernels)
# =============================================================================
HANDLERS: dict[str, Callable] = {
    "rk_copy_words": _bwd_rk_copy_words,
    "rk_zero_words": _bwd_rk_zero_words,
    "calc_p_alpha": _bwd_calc_p_alpha,
    "average_mass_faces": _bwd_average_mass_faces,
    "glue_total_theta": _bwd_glue_total_theta,
    "glue_add_arrays": _bwd_glue_add_arrays,
    "slow_pgf": _bwd_slow_pgf,
    "slow_buoyancy": _bwd_slow_buoyancy,
    "slow_geopotential": _bwd_slow_geopotential,
    "small_step_init_uv": _bwd_small_step_init_uv,
    "small_step_init_column": _bwd_small_step_init_column,
    "small_step_finish_uv": _bwd_small_step_finish_uv,
    "small_step_finish_column": _bwd_small_step_finish_column,
    "coriolis_curvature": _bwd_coriolis_curvature,
    "add_held_heating": _bwd_add_held_heating,
    "w_damp": _bwd_w_damp,
    "set_surface_w": _bwd_set_surface_w,
    "couple_mass_rates": _bwd_couple_mass_rates,
    "couple_faces": _bwd_couple_faces,
    "mp_ring_copy": _bwd_mp_ring_copy,
    "microphysics_validate_outputs": _bwd_microphysics_validate_outputs,
    "hail_prepare": _bwd_hail_prepare,
    "hail_duration": _bwd_hail_duration,
    "hail_psd": _bwd_hail_psd,
    "hailcast_columns_wrf39": _bwd_hailcast_columns_wrf39,
}

JVP_HANDLERS: dict[str, Callable] = {
    "rk_copy_words": _jvp_rk_copy_words,
    "rk_zero_words": _jvp_rk_zero_words,
    "calc_p_alpha": _jvp_calc_p_alpha,
    "average_mass_faces": _jvp_average_mass_faces,
    "glue_total_theta": _jvp_glue_total_theta,
    "glue_add_arrays": _jvp_glue_add_arrays,
    "slow_pgf": _jvp_slow_pgf,
    "slow_buoyancy": _jvp_slow_buoyancy,
    "slow_geopotential": _jvp_slow_geopotential,
    "small_step_init_uv": _jvp_small_step_init_uv,
    "small_step_init_column": _jvp_small_step_init_column,
    "small_step_finish_uv": _jvp_small_step_finish_uv,
    "small_step_finish_column": _jvp_small_step_finish_column,
    "coriolis_curvature": _jvp_coriolis_curvature,
    "add_held_heating": _jvp_add_held_heating,
    "w_damp": _jvp_w_damp,
    "set_surface_w": _jvp_set_surface_w,
    "couple_mass_rates": _jvp_couple_mass_rates,
    "couple_faces": _jvp_couple_faces,
    "mp_ring_copy": _jvp_mp_ring_copy,
    "microphysics_validate_outputs": _jvp_microphysics_validate_outputs,
    "hail_prepare": _jvp_hail_prepare,
    "hail_duration": _jvp_hail_duration,
    "hail_psd": _jvp_hail_psd,
    "hailcast_columns_wrf39": _jvp_hailcast_columns_wrf39,
}
