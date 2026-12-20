# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL: a one-step compiled reverse whose recorded primal inputs stay on the card (opt-in, off by default).

Used only by the regional moist compiled model (:mod:`woof.hex.ad.compiled.regional`, ``--compiled-model
regional-moist``). It is :class:`woof.hex.ad.compiled.engine.NativeCompiledAdjointEngine` in its logical-buffer
("offload") mode with three changes:

* the snapshots of a launch's primal inputs are copies on the card (up to ``card_cache_frac`` of ``max_vram_bytes``),
  not host copies; with ``strict_card`` a snapshot that does not fit stops the step by name (MemoryError) instead of
  going to the host;
* a dynamic input that the launch's rule does not read (not in its ``active_in_indices``) is kept as its identity
  only, not copied;
* :meth:`reset_step` clears one finished step and keeps the rules, the mesh tables and the memory pool, so the
  model records and reverses one step at a time with the same engine.

The rules themselves are hex's (``mpas_dycore_ad`` and the gather reverses of ``mpas_v841_fast_gather``): nothing
here changes a derivative. With ``dycore_kernels="hoisted"`` (``--compiled-dycore-kernels hoisted``, EXPERIMENTAL)
the engine's three calls carry the level-hoisted binary32 reverses here too: a dynamic input the launch's reverse
does not read (``PRIMAL_READ_INDICES``) keeps its identity only, and a launch with a hoisted reverse runs it before
the gather reverse is tried; with the default "stock" the three calls are inert. The dry global route of ``--reverse compiled --dycore-only`` does not use this engine.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from . import engine as _engine
from .engine import NOOP_KERNELS, NativeCompiledAdjointEngine, _BufToken, _DiskSnap, _FWD_BRANCH_OUT_INDICES
from .forward_forms import canonical_kernel
from .kernels import mpas_v841_fast_gather as fast_gather

#: kernels whose taped rules read only shapes, never primal values. The engine at this release names none
#: (``engine.LINEAR_NO_PRIMAL_KERNELS`` does not exist yet), so every taped rule gets its saved inputs.
LINEAR_NO_PRIMAL_KERNELS: frozenset[str] = frozenset(getattr(_engine, "LINEAR_NO_PRIMAL_KERNELS", frozenset()))


@dataclass(slots=True)
class _CardSnap:
    arr: cp.ndarray
    shape: tuple[int, ...]
    token: _BufToken
    flat_root: bool


class CardTapeStepEngine(NativeCompiledAdjointEngine):
    """The compiled reverse of one recorded step with its primal snapshots kept on the card."""

    def __init__(self, *args: Any, card_cache_frac: float = 0.90, strict_card: bool = False, **kwargs: Any) -> None:
        if not 0 < card_cache_frac <= 1:
            raise ValueError("card_cache_frac must be in (0, 1]")
        if strict_card and (not kwargs.get("offload_intermediates") or kwargs.get("offload_dir")):
            raise ValueError("strict_card needs offload_intermediates=True (the logical-buffer tape) and no "
                             "offload_dir")
        super().__init__(*args, **kwargs)
        self.strict_card = bool(strict_card)
        self.max_vram_bytes = int(kwargs.get("max_vram_bytes", 8 * 1024**3))
        self._budget_check_counter = 0
        self.card_snap_cap_bytes = (int(self.max_vram_bytes * float(card_cache_frac))
                                    if (self.offload_intermediates and self.max_vram_bytes > 0) else 0)
        self.card_snap_hits = 0
        self.card_snap_bytes_total = 0
        self.host_snap_spills = 0
        self.host_snap_bytes_total = 0

    def _enforce_budget(self) -> None:
        pool = cp.get_default_memory_pool()
        if pool.total_bytes() > self.max_vram_bytes:
            pool.free_all_blocks()
        if self.strict_card and pool.used_bytes() > self.max_vram_bytes:
            raise MemoryError(f"compiled reverse: one step holds {pool.used_bytes():,} bytes on the card, above its "
                              f"budget of {self.max_vram_bytes:,} bytes")

    def _copy_to_card(self, arr: cp.ndarray) -> cp.ndarray | None:
        nb = int(arr.nbytes)
        pool = cp.get_default_memory_pool()
        if int(pool.used_bytes()) + nb <= self.card_snap_cap_bytes:
            try:
                copy = arr.copy()
            except cp.cuda.memory.OutOfMemoryError:
                if self.strict_card:
                    raise
                pool.free_all_blocks()
            else:
                self.card_snap_hits += 1
                self.card_snap_bytes_total += nb
                return copy
        if self.strict_card:
            raise MemoryError(f"compiled reverse: a snapshot of {nb:,} bytes does not fit beside the "
                              f"{pool.used_bytes():,} bytes held (capture limit {self.card_snap_cap_bytes:,} bytes)")
        return None

    def _capture_host_snapshot(self, arr: cp.ndarray, tok: _BufToken) -> Any:
        if tok.bid in self._static_bids:
            return arr
        cached = self._host_val_by_bid.get(tok.bid)
        if isinstance(cached, _CardSnap):
            if tok == cached.token:
                return cached
            if cached.flat_root and tok.dtype == cached.token.dtype and tok.size and arr.flags.c_contiguous:
                # a contiguous view of a saved whole buffer has the packed layout of arr.copy(); a strided view
                # needs its own packed copy (the rules take raw pointers)
                offset = tok.elem_off * arr.itemsize
                if 0 <= offset and offset + arr.nbytes <= cached.arr.nbytes:
                    view = cp.ndarray(tok.shape, dtype=tok.dtype, memptr=cached.arr.data + offset,
                                      strides=tok.strides)
                    return _CardSnap(view, tok.shape, tok, False)
        elif (cached is not None and tok.elem_off == 0 and tok.shape == cached.shape
              and tok.dtype == cached.dtype and arr.flags.c_contiguous):
            return cached
        nb = int(arr.nbytes)
        copy = self._copy_to_card(arr)
        if copy is not None:
            full_root = tok.elem_off == 0 and tok.size == tok.root_size and arr.flags.c_contiguous
            val: Any = _CardSnap(copy, tok.shape, tok, full_root)
            if cached is None or full_root:
                self._host_val_by_bid[tok.bid] = val
            return val
        snap = cp.asnumpy(arr)
        if self._offload_dir is not None and snap.nbytes >= 4 * 1024**2:
            self._spill_seq += 1
            path = Path(self._offload_dir) / f"s{self._spill_seq:06d}.bin"
            np.ascontiguousarray(snap).tofile(path)
            val = _DiskSnap(path=str(path), shape=tuple(snap.shape), dtype=snap.dtype)
        else:
            val = snap
        self.host_snap_spills += 1
        self.host_snap_bytes_total += nb
        if tok.elem_off == 0 and tok.size == tok.root_size and arr.flags.c_contiguous:
            self._host_val_by_bid[tok.bid] = val
        return val

    def record_putmask_edge(self, arr: cp.ndarray, keep_mask: cp.ndarray) -> None:
        if not self.strict_card:
            return super().record_putmask_edge(arr, keep_mask)
        tok = self._tok(arr)
        self._host_val_by_bid.pop(tok.bid, None)
        mask = self._copy_to_card(keep_mask)

        def reverse_mask():
            grad = self.grad_view(tok, create=False)
            if grad is not None:
                grad *= mask

        self.record_custom_op("cp::putmask", reverse_mask, snapshot_ids=(), auto_restore=False)

    def reverse_all(self) -> None:
        if not self.offload_intermediates or self._keep_offload_descriptors:
            return super().reverse_all()
        self.active = False
        self._host_val_by_bid.clear()
        # pop, so each launch's card captures go as soon as its reverse returns
        while self._offload_ops:
            self._offload_ops.pop()()

    def reset_step(self) -> None:
        """Clear a finished step; the rules, the mesh tables and the memory pool stay."""
        if not self.strict_card:
            if self._offload_dir or self._keep_offload_descriptors:
                raise RuntimeError("reset_step cannot recycle disk or retained snapshots")
            # The base engine owns the host snapshot and token caches. A completed
            # reverse pops the launch closures before those buffers may be reused.
            super().reset_step()
            self.card_snap_hits = self.card_snap_bytes_total = self._budget_check_counter = 0
            self.hoisted_hits = 0
            return
        if self.active or self.tl_active or self._offload_ops:
            raise RuntimeError("reset_step needs a finished strict_card step")
        for finalizer in self._finalizers:
            finalizer.detach()
        self._finalizers.clear()
        self._keepalive.clear()
        self._root_by_ptr.clear()
        self._grad_by_root.clear()
        self._tl_by_root.clear()
        self._protected_grad_roots.clear()
        self._ptr_ranges.clear()
        self._written_ptrs.clear()
        self._last_2d_written.clear()
        self._live_ptr_to_bid.clear()
        self._static_bids.clear()
        self._static_gpu_by_bid.clear()
        self._host_val_by_bid.clear()
        self._temp_arr_to_tok.clear()
        self._next_bid = 1
        self.recorded_kernels.clear()
        self.unhandled_kernels.clear()
        self.kernel_bwd_ms.clear()
        self.kernel_bwd_calls.clear()
        self.fast_gather_hits = self.wengert_hits = 0
        self.hoisted_hits = 0
        self.card_snap_hits = self.card_snap_bytes_total = 0
        self.host_snap_spills = self.host_snap_bytes_total = 0
        self._budget_check_counter = 0
        self._kept_on_card.clear()
        self.unfollowed_pointer_tables.clear()

    def _capture_ptr_table_rows(self, kname: str, kargs_list: list[Any]) -> dict[int, tuple[Any, list[Any]]]:
        """The rows behind a launch's pointer-table arguments, stacked and kept on the card (as
        NativeCompiledAdjointEngine._pointer_table_rows, which keeps them on the host)."""
        if not self.pointer_tables:
            return {}
        tables = self._pointer_tables_of(kname, kargs_list)
        if not tables:
            return {}
        out: dict[int, tuple[Any, list[Any]]] = {}
        pool = cp.get_default_memory_pool()
        for ii, ptrs, shape in tables:
            n = int(np.prod(shape))
            strides = tuple(4 * int(np.prod(shape[d + 1:])) for d in range(len(shape)))
            vals = cp.empty((len(ptrs),) + shape, dtype=cp.float32)
            targets: list[Any] = []
            for s, p in enumerate(ptrs):
                mem = cp.cuda.UnownedMemory(p, 4 * n, kargs_list[ii])
                vals[s] = cp.ndarray(shape, dtype=cp.float32, memptr=cp.cuda.MemoryPointer(mem, 0))
                bid = self._live_ptr_to_bid.get(p)
                targets.append(None if bid is None or bid in self._static_bids else _BufToken(
                    bid=bid, elem_off=0, shape=shape, dtype=np.dtype(np.float32), strides=strides, root_size=n,
                    size=n))
            nb = int(vals.nbytes)
            if int(pool.used_bytes()) <= self.card_snap_cap_bytes:
                self.card_snap_hits += 1
                self.card_snap_bytes_total += nb
                out[ii] = (vals, targets)
            elif self.strict_card:
                del vals
                raise MemoryError(f"compiled reverse: a pointer-table snapshot of {nb:,} bytes does not fit beside "
                                  f"the {pool.used_bytes():,} bytes held (capture limit "
                                  f"{self.card_snap_cap_bytes:,} bytes)")
            else:
                host_vals = cp.asnumpy(vals)
                del vals
                self.host_snap_spills += 1
                self.host_snap_bytes_total += nb
                out[ii] = (host_vals, targets)
        return out

    def record_cuda_launch(self, kernel_fn, kname: str, grid, block, kargs, kwargs: dict[str, Any]):
        # the regional solve validator reads the prognostics and sets an integer flag only: it runs as itself
        if kname == "solve_region_validate_v841":
            return kernel_fn(grid, block, kargs, **kwargs)
        if not self.offload_intermediates:
            return super().record_cuda_launch(kernel_fn, kname, grid, block, kargs, kwargs)
        if self.tl_active and not self._in_hook:
            return self.run_cuda_tl_launch(kernel_fn, kname, grid, block, kargs, kwargs)
        if not self.active or self._in_hook:
            return kernel_fn(grid, block, kargs, **kwargs)
        self._in_hook = True
        try:
            if kname in NOOP_KERNELS:
                return kernel_fn(grid, block, kargs, **kwargs)
            kname = canonical_kernel(kname)
            entry = self.registry.get(kname)
            if entry is None:
                self.unhandled_kernels.append(kname)
                return kernel_fn(grid, block, kargs, **kwargs)

            kargs_list = list(kargs)
            if kname == "tendency_w_to_omega" and len(kargs_list) > 13 and isinstance(kargs_list[13], cp.ndarray):
                out_tok = self._tok(kargs_list[13])
                if out_tok.bid not in self._written_ptrs:
                    src_tok = self._last_2d_written.get(out_tok.shape)
                    if isinstance(src_tok, _BufToken) and src_tok.bid != out_tok.bid:
                        self.record_copy_edge(src_tok, out_tok)

            in_set = set(entry.active_in_indices)
            out_idxs = list(entry.active_out_indices)
            out_set = set(out_idxs)
            no_primal = self.use_fast_gather and kname in LINEAR_NO_PRIMAL_KERNELS
            taped = kname in fast_gather.GATHER_OFF
            toks: dict[int, _BufToken] = {}
            saved_args: list[Any] = []
            array_args = frozenset(i for i, a in enumerate(kargs_list) if isinstance(a, cp.ndarray))
            # --compiled-dycore-kernels hoisted: the inputs this launch's reverse reads (None, the default: as before)
            reads = self._primal_reads(kname)
            for i, a in enumerate(kargs_list):
                if isinstance(a, cp.ndarray):
                    tk = self._tok(a)
                    toks[i] = tk
                    is_dynamic = (tk.bid in self._written_ptrs) or (tk.bid in self._protected_grad_roots)
                    if tk.bid in self._static_bids:
                        saved_args.append(a)
                    elif (not is_dynamic) and (i not in out_set):
                        saved_args.append(self._capture_host_snapshot(a, tk))
                    elif reads is not None and i not in reads:
                        saved_args.append(self._pruned_input(a, tk))
                    elif (taped or (i in in_set)) and not no_primal:
                        saved_args.append(self._capture_host_snapshot(a, tk))
                    else:
                        saved_args.append(tk)
                else:
                    saved_args.append(a)

            ptr_rows_off = self._capture_ptr_table_rows(kname, kargs_list)
            out_rows_off = ([(ii, ptrs, shape) for ii, ptrs, shape, _t in self._pointer_out_tables_of(kname, kargs_list)]
                            if self.pointer_tables else [])

            res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
            for oi in out_idxs:
                if oi in toks:
                    tk = toks[oi]
                    self._written_ptrs.add(tk.bid)
                    self._host_val_by_bid.pop(tk.bid, None)
                    if len(tk.shape) == 2:
                        self._last_2d_written[tk.shape] = tk

            branch_outs = _FWD_BRANCH_OUT_INDICES.get(kname)
            fwd_out_snaps: dict[int, Any] = {}
            if branch_outs is not None:
                for oi in branch_outs:
                    if oi in toks:
                        fwd_out_snaps[oi] = self._capture_host_snapshot(kargs_list[oi], toks[oi])

            meta = self._build_meta(grid, block, kargs_list, kwargs)
            self.recorded_kernels.append(kname)
            self._budget_check_counter += 1
            if ((self._budget_check_counter & 15) == 0
                    and int(cp.get_default_memory_pool().total_bytes()) > self.max_vram_bytes):
                self._enforce_budget()

            def _rev():
                cots: dict[int, cp.ndarray] = {}
                for oi in out_idxs:
                    if oi in toks:
                        c_arr = self.take_and_zero_grad(toks[oi])
                        if c_arr is not None:
                            cots[oi] = c_arr
                for ii, ptrs, shape in out_rows_off:
                    stacked = self._take_row_grads(ptrs, shape)
                    if stacked is not None:
                        cots[ii] = stacked
                if not cots:
                    saved_args.clear()
                    fwd_out_snaps.clear()
                    ptr_rows_off.clear()
                    return
                t_k0 = time.perf_counter() if self.profile_kernels else 0.0
                tmp_refs: list[cp.ndarray] = []
                rev_args: list[Any] = []
                fwd_outs_dev: dict[int, cp.ndarray] | None = None
                try:
                    for i, sa in enumerate(saved_args):
                        if isinstance(sa, _CardSnap):
                            self._temp_arr_to_tok[id(sa.arr)] = toks[i]
                            rev_args.append(sa.arr)
                        elif isinstance(sa, _DiskSnap):
                            tmp = cp.asarray(np.fromfile(sa.path, dtype=sa.dtype).reshape(sa.shape))
                            self._temp_arr_to_tok[id(tmp)] = toks[i]
                            tmp_refs.append(tmp)
                            rev_args.append(tmp)
                        elif isinstance(sa, np.ndarray):
                            tmp = cp.asarray(sa)
                            self._temp_arr_to_tok[id(tmp)] = toks[i]
                            tmp_refs.append(tmp)
                            rev_args.append(tmp)
                        elif isinstance(sa, _engine._PoisonedInput):   # prune_poison, the table's test only
                            tmp = self._poisoned_array(sa)
                            tmp_refs.append(tmp)
                            rev_args.append(tmp)
                        else:
                            rev_args.append(sa)
                    for ii, (vals, _targets) in ptr_rows_off.items():
                        if isinstance(vals, cp.ndarray):
                            rev_args[ii] = vals
                        else:
                            tmp = cp.asarray(vals)
                            tmp_refs.append(tmp)
                            rev_args[ii] = tmp
                    if fwd_out_snaps:
                        fwd_outs_dev = {}
                        for oi, fsa in fwd_out_snaps.items():
                            if isinstance(fsa, _CardSnap):
                                fwd_outs_dev[oi] = fsa.arr
                            elif isinstance(fsa, _DiskSnap):
                                ftmp = cp.asarray(np.fromfile(fsa.path, dtype=fsa.dtype).reshape(fsa.shape))
                                tmp_refs.append(ftmp)
                                fwd_outs_dev[oi] = ftmp
                            elif isinstance(fsa, np.ndarray):
                                ftmp = cp.asarray(fsa)
                                tmp_refs.append(ftmp)
                                fwd_outs_dev[oi] = ftmp
                            else:
                                fwd_outs_dev[oi] = fsa
                    if self._hoisted_bwd(kname, rev_args, cots, t_k0):   # hoisted (opt-in); False by default
                        return
                    if self.use_fast_gather and fast_gather.dispatch_fast_gather_bwd(
                            kname, rev_args, cots, self.add_grad, self.grad_view,
                            fwd_outputs=fwd_outs_dev, mesh_cache=self.mesh_cache, grad_dtype=self._grad_dtype,
                            ptr_rows=({ii: (rev_args[ii], tgts) for ii, (_v, tgts) in ptr_rows_off.items()}
                                      if ptr_rows_off else None),
                            primal_precision=self.precision, assume_geometry_static=True):
                        self.fast_gather_hits += 1
                        if self.profile_kernels:
                            cp.cuda.Stream.null.synchronize()
                            self.kernel_bwd_ms[f"fast::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                            self.kernel_bwd_calls[f"fast::{kname}"] += 1
                        return
                    self.wengert_hits += 1
                    inputs_dev = {i: a for i, a in enumerate(rev_args) if isinstance(a, cp.ndarray)}
                    if kname in LINEAR_NO_PRIMAL_KERNELS:
                        for i in entry.active_in_indices:
                            if i < len(rev_args) and isinstance(rev_args[i], _BufToken):
                                tmp = cp.zeros(rev_args[i].shape, dtype=rev_args[i].dtype)
                                self._temp_arr_to_tok[id(tmp)] = rev_args[i]
                                tmp_refs.append(tmp)
                                inputs_dev[i] = tmp
                    missing = [i for i in entry.active_in_indices
                               if i < len(rev_args) and i not in inputs_dev and i in array_args]
                    if missing:
                        raise RuntimeError(f"{kname}: no gather rule, and its taped rule needs saved inputs "
                                           f"{missing} that the step tape did not keep")
                    bwd_extra = {"fwd_outputs": fwd_outs_dev} if fwd_outs_dev is not None else {}
                    if self.precision == "f64":
                        grads_dev = entry.bwd(inputs_dev, cots, meta, precision="f64", **bwd_extra)
                    else:
                        cot_f32 = {oi: c.astype(cp.float32, copy=False) for oi, c in cots.items()}
                        grads_dev = entry.bwd(inputs_dev, cot_f32, meta, **bwd_extra)
                    for ii, g_val in grads_dev.items():
                        if ii in ptr_rows_off and g_val is not None:
                            for s, tok in enumerate(ptr_rows_off[ii][1]):
                                if tok is not None:
                                    self.add_grad(tok, g_val[s])
                        elif ii in toks and g_val is not None:
                            self.add_grad(toks[ii], g_val)
                    if self.profile_kernels:
                        cp.cuda.Stream.null.synchronize()
                        self.kernel_bwd_ms[f"tape::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                        self.kernel_bwd_calls[f"tape::{kname}"] += 1
                finally:
                    self._temp_arr_to_tok.clear()
                    tmp_refs.clear()
                    saved_args.clear()
                    fwd_out_snaps.clear()
                    ptr_rows_off.clear()
                    self._budget_check_counter += 1
                    if int(cp.get_default_memory_pool().total_bytes()) > self.max_vram_bytes:
                        self._enforce_budget()

            self.record_custom_op(f"cuda::{kname}", _rev, snapshot_ids=(), auto_restore=False)
            return res
        finally:
            self._in_hook = False
