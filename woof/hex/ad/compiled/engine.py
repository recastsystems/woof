# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL compiled reverse (opt-in, off by default): tangent and adjoint of the dry v841 dynamical core step.

Covers ``woof.hex.cuda_driver.CudaDryDycoreDriver.step_device`` (dynamics and scalar transport, no physics) on one
card. The forward kernels are the forecast's own, launched unchanged; the engine records each launch through an
``ObservingKernelCache`` given to the dycore it builds, and runs the compiled derivative rule of each kernel backward.

Properties:
  - No global patching of cupy, woof or hexcore: the observer is an ``ObservingKernelCache`` (a subclass of
    woof.hex.cuda_backend.runtime.KernelCache) given to the dycore this engine runs, and an ``ObservingCupyProxy``
    put on that one dycore's ``cp`` only inside ``observing(...)``; leaving the block (normally or by an exception)
    gives the dycore its own ``cp`` back.
  - Nothing outlives the engine: its tape, buffers, mesh tables and the compiled rules' modules are released by
    ``close()`` (also on leaving ``with``); only one engine is open at a time.
  - NVRTC only (through CuPy); no pointer of a compiled rule carries a restrict qualifier.
  - The v841 chunked, hoisted and element kernels run backward through mesh-transpose gather kernels
    (``mpas_v841_fast_gather_ad.cu``) without a tape or atomics, accumulating in double precision.
  - ``run_dycore_whole_step_tl`` is the compiled tangent of whole steps, for the dot test
    ``<TL dx, w> == <dx, AD w>``; ``run_dycore_revolve_adjoint`` checkpoints at step boundaries.
"""
from __future__ import annotations

import contextlib
import gc
import os
import shutil
import tempfile
import time
import weakref
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence, Iterator

import cupy as cp
import numpy as np

from ...cuda_backend import runtime as hrt
from .forward_forms import canonical_kernel, unfused_forward
from .tape import StepTape
from .kernels import mpas_dycore_ad
from .kernels import mpas_v841_fast_gather as fast_gather
from .kernels import det_scatter_parallel as _det_scatter

#: the arithmetic of the tangent and of the taped rules: f32 (single), or f64 (true double)
PRECISIONS = ("f32", "f64")
#: gradient accumulation dtype for compiled reverse: f64 (strict default), f32 (opt-in pure FP32), or auto (f32 on 1:64 FP64 cards when precision=='f32')
GRAD_PRECISIONS = ("f64", "f32", "auto")


def resolve_grad_precision(grad_precision: str | None = None, *, precision: str = "f32") -> str:
    """Resolve gradient accumulation precision ('f64' or 'f32').

    Default is strictly 'f64' unless opted in via ``grad_precision`` or ``HEX_AD_GRAD_PREC``.
    When ``grad_precision == 'auto'``, uses 'f32' if ``precision == 'f32'`` on low-FP64-rate
    GPUs (``cudaDevAttrSingleToDoublePrecisionPerfRatio >= 16``, e.g. sm_120 / sm_103), else 'f64'.
    """
    gp = (os.environ.get("HEX_AD_GRAD_PREC", "f64") if grad_precision is None else str(grad_precision)).strip().lower()
    if not gp:
        gp = "f64"
    if gp not in GRAD_PRECISIONS:
        raise ValueError(f"grad_precision {gp!r}: one of {', '.join(GRAD_PRECISIONS)}")
    if gp == "f64":
        return "f64"
    if gp == "f32":
        return "f32"
    if str(precision) == "f64":
        return "f64"
    try:
        dev = int(cp.cuda.runtime.getDevice())
        ratio = int(cp.cuda.runtime.deviceGetAttribute(
            cp.cuda.runtime.cudaDevAttrSingleToDoublePrecisionPerfRatio, dev
        ))
        return "f32" if ratio >= 16 else "f64"
    except Exception:
        return "f64"

#: Kernel arguments that are a table of device pointers to float32 rows, each row an array some earlier launch
#: wrote: kernel -> {argument index: the rows' shape, from the launch's own arguments}. With ``pointer_tables`` the
#: engine follows the table to its rows: their tangents go in, their values are kept for the reverse, and the
#: reverse's gradient goes back to each row. THE BREAKAGE THIS PREVENTS: ``couple_cells_v841_f32`` takes the species
#: tendencies through such a table (one row a species); the table is integer words, so the tangent of every species
#: tendency was dropped there and the reverse gave them no gradient: the derivative of a step missed the physics'
#: moisture and tracer tendencies altogether while the dot test (tangent against adjoint) still agreed, and the
#: reverse read the rows through pointers kept from the forward (an illegal address once a row had been freed).
_POINTER_TABLE_ROWS: dict[str, dict[int, Callable[[list], tuple[int, ...]]]] = {
    "couple_cells_v841_f32": {8: lambda kargs: (int(kargs[0]), int(kargs[1]))},
}


#: The same for a table of OUTPUT rows: the kernel writes each row through the table. With ``pointer_tables`` the
#: rule is handed a stacked buffer in the table's place, the rows' tangents it returns are stored for each row,
#: and the reverse takes each row's gradient and hands the rule the stack. THE BREAKAGE THIS PREVENTS:
#: ``prep_mass_v841_f32`` writes the species it hands the physics (vapour, cloud water, ice, ...) through such a
#: table, so the physics of the coupled gfs_v17 step saw a zero tangent in every moisture input and its adjoint with
#: respect to them was dropped at the hand-over: the step's derivative had no path from the moisture state into
#: the physics, in the tangent and the adjoint alike.
_POINTER_TABLE_OUT_ROWS: dict[str, dict[int, Callable[[list], tuple[int, ...]]]] = {
    "prep_mass_v841_f32": {12: lambda kargs: (int(kargs[0]), int(kargs[1]))},
}


def pointer_table_row(ptr: int, nbytes: int, roots: dict[int, int]) -> tuple[int, int] | None:
    """The buffer a table's row pointer lies in: (the buffer's own pointer, the row's byte offset in it), or None.

    ``roots`` maps each known buffer's pointer to its size in bytes; the row is ``nbytes`` long and must lie whole
    inside one buffer."""
    size = roots.get(ptr)
    if size is not None:
        return (ptr, 0) if nbytes <= size else None
    for rptr, size in roots.items():
        if rptr <= ptr and ptr + nbytes <= rptr + size:
            return rptr, ptr - rptr
    return None


#: the one open engine (the compiled rules' mesh tables and modules belong to it until it closes)
_OPEN_ENGINE: "weakref.ref[NativeCompiledAdjointEngine] | None" = None


def release_module_state() -> None:
    """Drop every compiled module, kernel cache, scratch buffer and mesh table of the compiled rules."""
    mpas_dycore_ad.release_module_state()
    fast_gather.release_module_state()
    _det_scatter.release_module_state()

NOOP_KERNELS: set[str] = {
    "validate_prep_v841_f32",
    "validate_wsm6_surface_v841_f32",
    "validate_density_v841",
    "validate_finite_array_v841_f32",
    "validate_recovered_v841_f32",
    "solve_region_validate_v841",   # writes only an int flag (a finite/positive check)
    # the horizontal mixing's static scaling and geometry: their inputs are the mesh alone (its density function, its
    # cells, edges, lengths and areas), so what they write is a constant of the mesh and carries no derivative
    "mixing_scaling_f32",
    "w_filter_geometry_v841_f32",
    "rrtmgp_validate_call",
    "rrtmgp_mcica_maxran",
    "rls_radconst",
    "rls_calc_coszen_hrang",
    "sas_tables",
    "noahmp_take_rows",
}

# Pure linear/constant kernels whose zero-tape fast-gather reverse NEVER reads
# forward dynamic floating-point values (saves ~60% host RAM & PCIe traffic in offload mode).
LINEAR_NO_PRIMAL_KERNELS: set[str] = {
    "mass_flux_divergence_chunk_v841_f32",
    "finish_chunk_v841_f32",
    "tangential_velocity_hoist_v841_f32",
    "pv_cell_chunk_v841_f32",
    "cell_diagnostics_chunk_v841_f32",
    "vertex_diagnostics_v841_f32",
    "pv_edge_base_f32",
    "vertical_u_finish_f32",
    "recover_edges_f32",
    "recover_interfaces_f32",
    "add_inplace_f32",
    "external_tendency_f32",
    "add_pair_inplace_f32",
    "density_tendency_f32",
    "split_flux_first_v841_f32",
    "split_flux_add_v841_f32",
    "split_flux_finish_v841_f32",
    "acoustic_prepare_v841",
    "enforce_rw_endpoints_v841_f32",
    "transport_target_density_elem_v841",
    "transport_interpolate_target_v841",
    "acoustic_cofrz_v841",
}


#: kernels whose tangent and gather reverse take the limiter's clamp, positivity and flux-sign branches from the
#: forward's own float output (these argument indices), never from a recomputation. THE BREAKAGE THIS PREVENTS (real 60 km launch
#: arguments, 2026-11-26): recomputed in double, those branches differed from the float forward's at about 10,500 of
#: 54.07M elements per limiter output, so the gradient was not the forward's there.
_FWD_BRANCH_OUT_INDICES: dict[str, tuple[int, ...]] = {
    "fct_horizontal_low_order_scale_elem_v841": (12, 13),
    "fct_finish_elem_v841": (14,),
    "fct_vertical_low_order_v841": (10,),
}


def _root_array(a: cp.ndarray) -> cp.ndarray:
    r = a
    seen: set[int] = set()
    while isinstance(r.base, cp.ndarray) and id(r.base) not in seen:
        seen.add(id(r))
        r = r.base
    return r


def _safe_tuple(x) -> tuple[int, ...]:
    if isinstance(x, (tuple, list)):
        return tuple(int(v) for v in x)
    return (int(x),) if x is not None else (1,)


@dataclass(frozen=True)
class _BufToken:
    """Lightweight GPU-memory-free identity token for a CuPy ndarray view."""
    bid: int
    elem_off: int
    shape: tuple[int, ...]
    dtype: Any
    strides: tuple[int, ...]
    root_size: int
    size: int


@dataclass(frozen=True)
class _DiskSnap:
    """A large primal snapshot (4 MiB and up) written raw to the spill folder, read back bit for bit."""
    path: str
    shape: tuple[int, ...]
    dtype: Any


class ObservingCupyProxy:
    """Instance-local opt-in proxy for `dycore.cp` (ZERO global cupy monkey-patching!).

    Forwards every attribute/function untouched to `cupy`, while recording explicit
    buffer-copy (`cp.array(..., copy=True)`, `cp.copy`) and zero-clamp (`cp.putmask`)
    edges for the single `dycore` instance that owns this proxy.
    """

    def __init__(self, real_cp: Any, engine: NativeCompiledAdjointEngine | None = None):
        object.__setattr__(self, "_real_cp", real_cp)
        object.__setattr__(self, "_engine", engine)

    @property
    def engine(self) -> NativeCompiledAdjointEngine | None:
        return object.__getattribute__(self, "_engine")

    @engine.setter
    def engine(self, val: NativeCompiledAdjointEngine | None) -> None:
        object.__setattr__(self, "_engine", val)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_real_cp"), name)

    def array(self, obj, *args, **kwargs):
        real_cp = object.__getattribute__(self, "_real_cp")
        eng = object.__getattribute__(self, "_engine")
        out = real_cp.array(obj, *args, **kwargs)
        if eng is not None and not eng._in_hook and isinstance(obj, cp.ndarray) and isinstance(out, cp.ndarray):
            if int(obj.data.ptr) != int(out.data.ptr) and obj.dtype in (cp.float32, cp.float64):
                if eng.active:
                    eng.record_copy_edge(obj, out)
                elif eng.tl_active:
                    eng.tl_copy_edge(obj, out)
        return out

    def copy(self, a, *args, **kwargs):
        real_cp = object.__getattribute__(self, "_real_cp")
        eng = object.__getattribute__(self, "_engine")
        out = real_cp.copy(a, *args, **kwargs)
        if eng is not None and not eng._in_hook and isinstance(a, cp.ndarray) and isinstance(out, cp.ndarray):
            if int(a.data.ptr) != int(out.data.ptr) and a.dtype in (cp.float32, cp.float64):
                if eng.active:
                    eng.record_copy_edge(a, out)
                elif eng.tl_active:
                    eng.tl_copy_edge(a, out)
        return out

    def putmask(self, a, mask, values):
        real_cp = object.__getattribute__(self, "_real_cp")
        eng = object.__getattribute__(self, "_engine")
        if eng is not None and not eng._in_hook and isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64):
            keep_mask = ~cp.asarray(mask, dtype=cp.bool_)
            res = real_cp.putmask(a, mask, values)
            if eng.active:
                eng.record_putmask_edge(a, keep_mask)
            elif eng.tl_active:
                eng.tl_putmask_edge(a, keep_mask)
            return res
        return real_cp.putmask(a, mask, values)


class NativeCompiledAdjointEngine:
    """Zero-monkey-patching compiled-CUDA reverse-mode & forward-mode TL engine."""

    def __init__(
        self,
        registry: dict[str, Any] | None = None,
        *,
        max_vram_bytes: int = 8 * 1024**3,
        use_fast_gather: bool = True,
        cells_on_edge: cp.ndarray | None = None,
        edges_on_cell: cp.ndarray | None = None,
        n_edges_on_cell: cp.ndarray | None = None,
        max_edges: int = 0,
        edges_on_vertex: cp.ndarray | None = None,
        vertex_degree: int = 0,
        profile_kernels: bool = False,
        offload_intermediates: bool = False,
        offload_dir: str | None = None,
        precision: str = "f32",
        grad_precision: str | None = None,
        prune_dead_snapshots: bool | None = None,
        mesh_cache: fast_gather.MeshTransposeCache | None = None,
        allow_multi_rank: bool = False,
        offload_inputs: bool = False,
        pointer_tables: bool = False,
    ):
        global _OPEN_ENGINE
        self.allow_multi_rank = bool(allow_multi_rank)
        other = _OPEN_ENGINE() if _OPEN_ENGINE is not None else None
        if not self.allow_multi_rank and other is not None and not other.closed:
            # THE BREAKAGE THIS PREVENTS: two open engines share the compiled rules' mesh tables, and the second
            # would read the first one's mesh in its reverse sweep.
            raise RuntimeError("a compiled adjoint engine is already open in this process: close it first")
        if precision not in PRECISIONS:
            raise ValueError(f"precision {precision!r}: one of {', '.join(PRECISIONS)}")
        self.closed = False
        # f32: the tangent in single precision; f64: the tangent and the taped rules in double (the true-double step)
        self.precision = str(precision)
        self.grad_precision = resolve_grad_precision(grad_precision, precision=self.precision)
        self._grad_dtype = cp.float32 if self.grad_precision == "f32" else cp.float64
        self._grad_itemsize = 4 if self.grad_precision == "f32" else 8
        if prune_dead_snapshots is None:
            self.prune_dead_snapshots = os.environ.get("HEX_AD_PRUNE_SNAPS", "0").strip() in ("1", "true", "True")
        else:
            self.prune_dead_snapshots = bool(prune_dead_snapshots)
        self.registry = registry if registry is not None else mpas_dycore_ad.load_registry()
        self.offload_intermediates = bool(offload_intermediates)
        if self.offload_intermediates and not use_fast_gather:
            # THE BREAKAGE THIS PREVENTS (120 km, 2026-11-26): the per-kernel taped rules read every primal input of
            # a launch, and host offload keeps only the ones the gather rules read, so the taped rule of the first
            # chunked kernel stopped on KeyError 22 (a missing saved argument) in the middle of the reverse sweep.
            raise ValueError("the per-kernel taped rules (use_fast_gather=False) do not run with host offload "
                             "(offload_intermediates=True): offload keeps only the inputs the gather rules read")
        # opt-in, with host offload: every input of a launch that is not marked static goes to the host too (once
        # per buffer until a kernel writes it), integer and boolean arrays included, so the taped forward keeps no
        # array on the card but the static ones. THE BREAKAGE THIS PREVENTS: host offload kept every input that no
        # recorded kernel had written (an array made by an untaped operation, an integer or boolean mask) alive on
        # the card by reference, and the taped forward of one 60 km gfs_v17 dynamics step ran out of a 32 GB card
        # (1 Dec). Off by default: the plan route's offload is unchanged.
        self.offload_inputs = bool(offload_inputs) and self.offload_intermediates
        # opt-in: follow the pointer-table arguments of _POINTER_TABLE_ROWS to their rows (the coupled gfs_v17 step
        # sets it). Off by default: the routes that hand the same kernels stacked rows are unchanged.
        self.pointer_tables = bool(pointer_tables)
        #: (kernel, argument index) of every pointer-table argument a ruled kernel took that the engine did not
        #: follow to its rows: whatever those rows carry has no tangent and gets no gradient
        self.unfollowed_pointer_tables: set[tuple[str, int]] = set()
        # opt-in: host-offloaded snapshots of 4 MiB and up go to a private folder under offload_dir (removed on close)
        self._offload_dir: str | None = None
        self._spill_seq: int = 0
        if self.offload_intermediates and offload_dir:
            os.makedirs(offload_dir, exist_ok=True)
            self._offload_dir = tempfile.mkdtemp(prefix="hex_ad_spill_", dir=offload_dir)
        self.tape = None if self.offload_intermediates else StepTape(max_vram_bytes=max_vram_bytes)
        self._offload_ops: list[Callable[[], None]] = []
        self._keep_offload_descriptors: bool = False
        self.use_fast_gather = bool(use_fast_gather)
        self.profile_kernels = bool(profile_kernels)
        self._owns_mesh_cache = (mesh_cache is None)
        self.mesh_cache = mesh_cache if mesh_cache is not None else fast_gather.MeshTransposeCache()
        if cells_on_edge is not None:
            self.mesh_cache.active_cells_on_edge = cells_on_edge
        if edges_on_cell is not None:
            self.mesh_cache.active_edges_on_cell = edges_on_cell
        if n_edges_on_cell is not None:
            self.mesh_cache.active_n_edges_on_cell = n_edges_on_cell
        if max_edges:
            self.mesh_cache.active_max_edges = int(max_edges)
        if edges_on_vertex is not None:
            self.mesh_cache.active_edges_on_vertex = edges_on_vertex
        if vertex_degree:
            self.mesh_cache.active_vertex_degree = int(vertex_degree)
        if not self.allow_multi_rank:
            fast_gather.install_mesh_cache(self.mesh_cache)
            _OPEN_ENGINE = weakref.ref(self)

        self.active: bool = False
        self.tl_active: bool = False
        self._in_hook: bool = False
        self._root_by_ptr: dict[int, cp.ndarray] = {}
        self._grad_by_root: dict[int, cp.ndarray] = {}
        self._tl_by_root: dict[int, cp.ndarray] = {}
        self._protected_grad_roots: set[int] = set()
        self._keepalive: list[Any] = []
        self._ptr_ranges: list[tuple[int, int, int]] = []
        self._written_ptrs: set[int] = set()
        self._primal_needed_roots: set[int] = set()
        self._last_2d_written: dict[tuple[int, ...], Any] = {}

        # Host-offload logical-buffer tracking (used ONLY when offload_intermediates=True)
        self._next_bid: int = 1
        self._live_ptr_to_bid: dict[int, int] = {}
        self._static_bids: set[int] = set()
        self._static_gpu_by_bid: dict[int, cp.ndarray] = {}
        self._host_val_by_bid: dict[int, np.ndarray] = {}
        self._temp_arr_to_tok: dict[int, _BufToken] = {}
        self._finalizers: list[Any] = []
        #: offload mode: bytes of the non-static inputs the taped forward keeps on the card by reference, per buffer
        self._kept_on_card: dict[int, int] = {}

        self.recorded_kernels: list[str] = []
        self.unhandled_kernels: list[str] = []
        self.fast_gather_hits: int = 0
        self.wengert_hits: int = 0
        self.kernel_bwd_ms: dict[str, float] = defaultdict(float)
        self.kernel_bwd_calls: dict[str, int] = defaultdict(int)

    def _on_root_freed(self, rptr: int, bid: int) -> None:
        if self._live_ptr_to_bid.get(rptr) == bid:
            del self._live_ptr_to_bid[rptr]

    def mark_static(self, arr: Any) -> None:
        if not self.offload_intermediates or not isinstance(arr, cp.ndarray):
            return
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        bid = self._live_ptr_to_bid.get(rptr)
        if bid is None:
            bid = self._next_bid
            self._next_bid += 1
            self._live_ptr_to_bid[rptr] = bid
        self._static_bids.add(bid)
        self._static_gpu_by_bid[bid] = root
        self._keepalive.append(root)

    def mark_dycore_static(self, dycore: Any) -> None:
        if not self.offload_intermediates:
            return
        atm = dycore.atmosphere
        containers = [
            atm.mesh, atm.vertical, atm.reference, atm.terrain,
            getattr(dycore, "v841_context", None),
            getattr(dycore, "coefficients", None),
            getattr(dycore, "horizontal", None),
        ]
        for obj in containers:
            if obj is None:
                continue
            for attr in dir(obj):
                if attr.startswith("__"):
                    continue
                try:
                    v = getattr(obj, attr)
                except Exception:
                    continue
                if isinstance(v, cp.ndarray):
                    self.mark_static(v)
                elif isinstance(v, dict):
                    for vv in v.values():
                        if isinstance(vv, cp.ndarray):
                            self.mark_static(vv)

    def _tok(self, arr: Any) -> _BufToken:
        if isinstance(arr, _BufToken):
            return arr
        tid = self._temp_arr_to_tok.get(id(arr))
        if tid is not None:
            return tid
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        bid = self._live_ptr_to_bid.get(rptr)
        if bid is None:
            bid = self._next_bid
            self._next_bid += 1
            self._live_ptr_to_bid[rptr] = bid
            if root.dtype not in (cp.float32, cp.float64) and not self.offload_inputs:
                self._static_bids.add(bid)
                self._static_gpu_by_bid[bid] = root
                self._keepalive.append(root)
            else:
                self._finalizers.append(weakref.finalize(root, self._on_root_freed, rptr, bid))
        itemsize = arr.dtype.itemsize
        elem_off = (int(arr.data.ptr) - rptr) // itemsize
        return _BufToken(
            bid=bid, elem_off=elem_off, shape=tuple(arr.shape), dtype=arr.dtype,
            strides=tuple(arr.strides), root_size=int(root.size), size=int(arr.size),
        )

    def _pointer_tables_of(self, kname: str, kargs_list: list):
        """(argument index, the table's row pointers, the rows' shape) for each pointer-table argument of a launch."""
        if not self.pointer_tables:
            return
        ruled = _POINTER_TABLE_ROWS.get(kname, {})
        written = _POINTER_TABLE_OUT_ROWS.get(kname, {})
        for i, a in enumerate(kargs_list):   # a table no rule follows is named, never passed over in silence
            if i not in ruled and i not in written and isinstance(a, cp.ndarray) and a.dtype == cp.uint64:
                self.unfollowed_pointer_tables.add((kname, i))
        for ii, shape_of in ruled.items():
            a = kargs_list[ii] if ii < len(kargs_list) else None
            if isinstance(a, cp.ndarray) and a.dtype == cp.uint64:
                yield ii, [int(p) for p in cp.asnumpy(a).ravel().tolist()], tuple(int(n) for n in shape_of(kargs_list))

    def _pointer_out_tables_of(self, kname: str, kargs_list: list) -> list:
        """(argument index, the row pointers, the rows' shape) for each table of output rows of a launch."""
        out = []
        if not self.pointer_tables:
            return out
        for ii, shape_of in _POINTER_TABLE_OUT_ROWS.get(kname, {}).items():
            a = kargs_list[ii] if ii < len(kargs_list) else None
            if isinstance(a, cp.ndarray) and a.dtype == cp.uint64:
                out.append((ii, [int(p) for p in cp.asnumpy(a).ravel().tolist()],
                            tuple(int(n) for n in shape_of(kargs_list)), a))
        return out

    def _set_row_tl(self, ptr: int, shape: tuple, value, owner) -> None:
        """Tangent run: store (or, with ``value`` None, zero) the tangent of the output row at ``ptr``."""
        n = int(np.prod(shape))
        sizes = {rptr: int(t.size) * 4 for rptr, t in self._tl_by_root.items()}
        hit = pointer_table_row(ptr, 4 * n, sizes)
        if hit is not None:
            seg = self._tl_by_root[hit[0]][hit[1] // 4: hit[1] // 4 + n]
            seg[...] = 0.0 if value is None else value.reshape(-1).astype(seg.dtype, copy=False)
            return
        if value is None:
            return
        row = cp.ndarray(shape, dtype=cp.float32,
                         memptr=cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(ptr, 4 * n, owner), 0))
        self._keepalive.append(row)   # the row's own array is not known here: this view keys its tangent
        self.set_tl(row, value)

    def _take_row_grads(self, ptrs: list, shape: tuple):
        """Reverse run: the gradients of the output rows at ``ptrs``, stacked and taken (zeroed where they were);
        None when no row has one."""
        n = int(np.prod(shape))
        if self.offload_intermediates:
            flats = {rptr: self._grad_by_root[bid] for rptr, bid in self._live_ptr_to_bid.items()
                     if bid in self._grad_by_root}
        else:
            flats = self._grad_by_root
        sizes = {rptr: int(g.size) * 4 for rptr, g in flats.items()}
        out = None
        for s, p in enumerate(ptrs):
            hit = pointer_table_row(p, 4 * n, sizes)
            if hit is None:
                continue
            seg = flats[hit[0]][hit[1] // 4: hit[1] // 4 + n]
            if out is None:
                out = cp.zeros((len(ptrs),) + tuple(shape), dtype=self._grad_dtype)
            out[s] = seg.reshape(shape)
            seg[...] = 0.0
        return out

    def _pointer_table_tangents(self, kname: str, kargs_list: list) -> dict[int, cp.ndarray]:
        """Tangent run: for each pointer-table argument, its rows' tangents stacked (zero where a row has none)."""
        out: dict[int, cp.ndarray] = {}
        for ii, ptrs, shape in self._pointer_tables_of(kname, kargs_list):
            n = int(np.prod(shape))
            sizes = {rptr: int(t.size) * 4 for rptr, t in self._tl_by_root.items()}
            stacked = None
            for s, p in enumerate(ptrs):
                hit = pointer_table_row(p, 4 * n, sizes)
                if hit is None:
                    continue
                t_flat = self._tl_by_root[hit[0]]
                if stacked is None:
                    stacked = cp.zeros((len(ptrs),) + shape, dtype=cp.float32)
                stacked[s] = t_flat[hit[1] // 4: hit[1] // 4 + n].reshape(shape)
            if stacked is not None:
                out[ii] = stacked
        return out

    def _pointer_table_rows(self, kname: str, kargs_list: list) -> dict[int, tuple[Any, list]]:
        """Reverse run, at the launch: for each pointer-table argument, (its rows' values stacked, as they are now,
        and for each row where its gradient goes: the row's own array, its buffer token with host offload, or None
        for a row no recorded launch wrote, a constant)."""
        out: dict[int, tuple[Any, list]] = {}
        for ii, ptrs, shape in self._pointer_tables_of(kname, kargs_list):
            n = int(np.prod(shape))
            strides = tuple(4 * int(np.prod(shape[d + 1:])) for d in range(len(shape)))
            vals = cp.empty((len(ptrs),) + shape, dtype=cp.float32)
            sizes = {rptr: int(r.nbytes) for rptr, r in self._root_by_ptr.items() if r.dtype == cp.float32}
            targets: list[Any] = []
            for s, p in enumerate(ptrs):
                mem = cp.cuda.UnownedMemory(p, 4 * n, kargs_list[ii])
                vals[s] = cp.ndarray(shape, dtype=cp.float32, memptr=cp.cuda.MemoryPointer(mem, 0))
                if self.offload_intermediates:
                    bid = self._live_ptr_to_bid.get(p)
                    targets.append(None if bid is None or bid in self._static_bids else _BufToken(
                        bid=bid, elem_off=0, shape=shape, dtype=np.dtype(np.float32), strides=strides,
                        root_size=n, size=n))
                else:
                    hit = pointer_table_row(p, 4 * n, sizes)
                    targets.append(None if hit is None else
                                   self._root_by_ptr[hit[0]].ravel()[hit[1] // 4: hit[1] // 4 + n].reshape(shape))
            out[ii] = (cp.asnumpy(vals) if self.offload_intermediates else vals, targets)
        return out

    def kept_on_card(self) -> dict[str, int]:
        """What the taped forward holds on the card for its reverse, in bytes: the static arrays (kept alive), and,
        with host offload, the non-static inputs kept by reference (none with offload_inputs)."""
        static = sum(int(r.nbytes) for r in {id(r): r for r in self._static_gpu_by_bid.values()}.values())
        return {"static": static, "inputs_by_reference": sum(self._kept_on_card.values()),
                "pinned": sum(int(r.nbytes) for r in self._root_by_ptr.values()),
                "grads": sum(int(g.nbytes) for g in self._grad_by_root.values())}

    def _capture_host_snapshot(self, arr: cp.ndarray, tok: _BufToken) -> Any:
        if tok.bid in self._static_bids:
            return arr
        # Cache immutable snapshots by bid; invalidated whenever a kernel writes to tok.bid
        cached = self._host_val_by_bid.get(tok.bid)
        if cached is not None and tok.elem_off == 0 and tok.shape == cached.shape:
            return cached
        snap = cp.asnumpy(arr)
        val: Any = snap
        if self._offload_dir is not None and snap.nbytes >= 4 * 1024 * 1024:
            self._spill_seq += 1
            path = os.path.join(self._offload_dir, f"s{self._spill_seq:06d}.bin")
            np.ascontiguousarray(snap).tofile(path)
            val = _DiskSnap(path=path, shape=tuple(snap.shape), dtype=snap.dtype)
        if tok.elem_off == 0 and tok.size == tok.root_size:
            self._host_val_by_bid[tok.bid] = val
        return val

    def protect_state(self, arrays: dict[str, cp.ndarray]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, a in arrays.items():
            if isinstance(a, cp.ndarray):
                if self.offload_intermediates:
                    tok = self._tok(a)
                    self._protected_grad_roots.add(tok.bid)
                    out[k] = tok
                else:
                    self.pin(a)
                    self._protected_grad_roots.add(int(_root_array(a).data.ptr))
                    out[k] = a
        return out

    def pin(self, arr: cp.ndarray) -> cp.ndarray:
        if not isinstance(arr, cp.ndarray):
            return arr
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        if rptr not in self._root_by_ptr:
            self._root_by_ptr[rptr] = root
            self._keepalive.append(root)
            if root.dtype in (cp.float32, cp.float64):
                self._ptr_ranges.append((rptr, rptr + int(root.nbytes), rptr))
                self.tape.register_buffer(rptr, int(root.nbytes), int(root.dtype.itemsize), "")
        if arr is not root:
            self._keepalive.append(arr)
        return arr

    def grad_view(self, arr: Any, *, create: bool = True) -> cp.ndarray | None:
        if self.offload_intermediates:
            if not isinstance(arr, (_BufToken, cp.ndarray)):
                return None
            tok = self._tok(arr)
            if tok.dtype not in (cp.float32, cp.float64):
                return None
            g_flat = self._grad_by_root.get(tok.bid)
            if g_flat is None:
                if not create:
                    return None
                g_flat = cp.zeros(tok.root_size, dtype=self._grad_dtype)
                self._grad_by_root[tok.bid] = g_flat
            itemsize = tok.dtype.itemsize
            g_item = self._grad_itemsize
            g_strides = tuple((s // itemsize) * g_item for s in tok.strides)
            memptr = g_flat.data + tok.elem_off * g_item
            return cp.ndarray(shape=tok.shape, dtype=self._grad_dtype, memptr=memptr, strides=g_strides)
        if not isinstance(arr, cp.ndarray) or arr.dtype not in (cp.float32, cp.float64):
            return None
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        if rptr not in self._root_by_ptr:
            self.pin(arr)
        g_flat = self._grad_by_root.get(rptr)
        if g_flat is None:
            if not create:
                return None
            g_flat = cp.zeros(root.size, dtype=self._grad_dtype)
            self._grad_by_root[rptr] = g_flat
        itemsize = arr.dtype.itemsize
        g_item = self._grad_itemsize
        byte_off = int(arr.data.ptr) - rptr
        elem_off = byte_off // itemsize
        g_strides = tuple((s // itemsize) * g_item for s in arr.strides)
        memptr = g_flat.data + elem_off * g_item
        return cp.ndarray(shape=arr.shape, dtype=self._grad_dtype, memptr=memptr, strides=g_strides)

    def _evict_tl(self, rptr: int, t_id: int) -> None:
        cur = self._tl_by_root.get(rptr)
        if cur is not None and id(cur) == t_id:
            del self._tl_by_root[rptr]
            self._written_ptrs.discard(rptr)

    def tl_view(self, arr: cp.ndarray, *, create: bool = False) -> cp.ndarray | None:
        if not isinstance(arr, cp.ndarray) or arr.dtype not in (cp.float32, cp.float64):
            return None
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        t_flat = self._tl_by_root.get(rptr)
        if t_flat is None:
            if not create:
                return None
            t_flat = cp.zeros(root.size, dtype=cp.float64 if self.precision == "f64" else cp.float32)
            self._tl_by_root[rptr] = t_flat
            self._finalizers.append(weakref.finalize(root, self._evict_tl, rptr, id(t_flat)))
        itemsize = arr.dtype.itemsize
        byte_off = int(arr.data.ptr) - rptr
        elem_off = byte_off // itemsize
        t_item = 8 if self.precision == "f64" else 4
        t_strides = tuple((s // itemsize) * t_item for s in arr.strides)
        memptr = t_flat.data + elem_off * t_item
        return cp.ndarray(shape=arr.shape, dtype=t_flat.dtype, memptr=memptr, strides=t_strides)

    def set_tl(self, arr: cp.ndarray, val: cp.ndarray) -> None:
        tv = self.tl_view(arr, create=True)
        if tv is not None:
            tv[...] = val.astype(tv.dtype, copy=False).reshape(tv.shape)

    def take_and_zero_grad(self, arr: Any) -> cp.ndarray | None:
        if self.offload_intermediates:
            if not isinstance(arr, (_BufToken, cp.ndarray)):
                return None
            tok = self._tok(arr)
            if tok.dtype not in (cp.float32, cp.float64) or tok.bid not in self._grad_by_root:
                return None
            if tok.size == tok.root_size and tok.elem_off == 0 and tok.bid not in self._protected_grad_roots:
                g_flat = self._grad_by_root.pop(tok.bid)
                itemsize = tok.dtype.itemsize
                g_strides = tuple((s // itemsize) * self._grad_itemsize for s in tok.strides)
                return cp.ndarray(shape=tok.shape, dtype=self._grad_dtype, memptr=g_flat.data, strides=g_strides)
            gv = self.grad_view(tok, create=False)
            if gv is None:
                return None
            cot = gv.copy()
            gv[...] = 0.0
            return cot
        if not isinstance(arr, cp.ndarray) or arr.dtype not in (cp.float32, cp.float64):
            return None
        root = _root_array(arr)
        rptr = int(root.data.ptr)
        if rptr not in self._grad_by_root:
            return None
        if arr.size == root.size and int(arr.data.ptr) == rptr and rptr not in self._protected_grad_roots:
            g_flat = self._grad_by_root.pop(rptr)
            itemsize = arr.dtype.itemsize
            g_strides = tuple((s // itemsize) * self._grad_itemsize for s in arr.strides)
            return cp.ndarray(shape=arr.shape, dtype=self._grad_dtype, memptr=g_flat.data, strides=g_strides)
        gv = self.grad_view(arr, create=False)
        if gv is None:
            return None
        cot = gv.copy()
        gv[...] = 0.0
        return cot

    def add_grad(self, arr: Any, delta: cp.ndarray) -> None:
        if not self.offload_intermediates and (not isinstance(arr, cp.ndarray) or arr.dtype not in (cp.float32, cp.float64)):
            return
        gv = self.grad_view(arr, create=True)
        if gv is not None:
            gv += delta.astype(self._grad_dtype, copy=False).reshape(gv.shape)

    def record_custom_op(self, name: str, fn: Callable[[], None],
                         snapshot_ids: tuple[int, ...] = (), auto_restore: bool = True) -> None:
        def _wrapped():
            prev = self._in_hook
            self._in_hook = True
            try:
                fn()
            finally:
                self._in_hook = prev
        if self.offload_intermediates:
            self._offload_ops.append(_wrapped)
        else:
            self.tape.record_op(name, _wrapped, snapshot_ids=snapshot_ids, auto_restore=auto_restore)

    def record_copy_edge(self, src: Any, dst: Any) -> None:
        prev = self._in_hook
        self._in_hook = True
        try:
            if self.offload_intermediates:
                src_tok = self._tok(src)
                dst_tok = self._tok(dst)
                self._written_ptrs.add(dst_tok.bid)
                self._host_val_by_bid.pop(dst_tok.bid, None)
                def _rev():
                    cot = self.take_and_zero_grad(dst_tok)
                    if cot is not None:
                        self.add_grad(src_tok, cot)
                self.record_custom_op("cp::copy", _rev, snapshot_ids=(), auto_restore=False)
            else:
                self.pin(src)
                self.pin(dst)
                self._written_ptrs.add(int(dst.data.ptr))
                def _rev():
                    cot = self.take_and_zero_grad(dst)
                    if cot is not None:
                        self.add_grad(src, cot)
                self.record_custom_op("cp::copy", _rev, snapshot_ids=(), auto_restore=False)
        finally:
            self._in_hook = prev

    def tl_copy_edge(self, src: cp.ndarray, dst: cp.ndarray) -> None:
        prev = self._in_hook
        self._in_hook = True
        try:
            self._written_ptrs.add(int(dst.data.ptr))
            tv = self.tl_view(src, create=False)
            if tv is not None:
                self.set_tl(dst, tv.copy())
        finally:
            self._in_hook = prev

    def record_putmask_edge(self, arr: cp.ndarray, keep_mask: cp.ndarray) -> None:
        prev = self._in_hook
        self._in_hook = True
        try:
            if self.offload_intermediates:
                tok = self._tok(arr)
                self._host_val_by_bid.pop(tok.bid, None)
                km_cpu = cp.asnumpy(keep_mask)
                def _rev():
                    gv = self.grad_view(tok, create=False)
                    if gv is not None:
                        gv *= cp.asarray(km_cpu)
                self.record_custom_op("cp::putmask", _rev, snapshot_ids=(), auto_restore=False)
            else:
                self.pin(arr)
                km = keep_mask.copy()
                def _rev():
                    gv = self.grad_view(arr, create=False)
                    if gv is not None:
                        gv *= km
                self.record_custom_op("cp::putmask", _rev, snapshot_ids=(), auto_restore=False)
        finally:
            self._in_hook = prev

    def tl_putmask_edge(self, arr: cp.ndarray, keep_mask: cp.ndarray) -> None:
        prev = self._in_hook
        self._in_hook = True
        try:
            tv = self.tl_view(arr, create=False)
            if tv is not None:
                tv *= keep_mask
        finally:
            self._in_hook = prev

    def _build_meta(self, grid, block, kargs_list: list[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        arg_specs = []
        for a in kargs_list:
            if isinstance(a, cp.ndarray):
                arg_specs.append({"kind": "ndarray", "shape": list(a.shape), "dtype": str(a.dtype)})
            else:
                dt = type(a).__name__
                val = float(a) if isinstance(a, (float, np.floating)) else int(a)
                arg_specs.append({"kind": "scalar", "dtype": dt, "value": val})
        return {
            "grid": list(_safe_tuple(grid)),
            "block": list(_safe_tuple(block)),
            "shared_mem": int(kwargs.get("shared_mem", 0)),
            "arg_specs": arg_specs,
        }

    def run_cuda_tl_launch(self, kernel_fn, kname: str, grid, block, kargs, kwargs: dict[str, Any]):
        """Live forward-mode compiled-NVRTC TL propagation alongside exact unmodified forward launch."""
        if not self.tl_active or self._in_hook:
            return kernel_fn(grid, block, kargs, **kwargs)
        self._in_hook = True
        try:
            if kname in NOOP_KERNELS:
                return kernel_fn(grid, block, kargs, **kwargs)
            kname = canonical_kernel(kname)   # a re-tiling takes its ruled kernel's rules (forward_forms)
            entry = self.registry.get(kname)
            if entry is None:
                self.unhandled_kernels.append(kname)
                return kernel_fn(grid, block, kargs, **kwargs)

            kargs_list = list(kargs)
            if kname == "tendency_w_to_omega" and len(kargs_list) > 13 and isinstance(kargs_list[13], cp.ndarray):
                out_arr = kargs_list[13]
                if self.tl_view(out_arr, create=False) is None:
                    src_arr = self._last_2d_written.get(out_arr.shape)
                    if isinstance(src_arr, cp.ndarray) and int(src_arr.data.ptr) != int(out_arr.data.ptr):
                        self.tl_copy_edge(src_arr, out_arr)
            meta = self._build_meta(grid, block, kargs_list, kwargs)
            inputs_dev = {i: a for i, a in enumerate(kargs_list) if isinstance(a, cp.ndarray)}
            tangents_dev: dict[int, cp.ndarray] = {}
            any_nz = False
            for ii in entry.active_in_indices:
                if ii < len(kargs_list) and isinstance(kargs_list[ii], cp.ndarray):
                    tv = self.tl_view(kargs_list[ii], create=False)
                    if tv is not None:
                        tangents_dev[ii] = tv
                        any_nz = True
            for ii, stacked in self._pointer_table_tangents(kname, kargs_list).items():
                tangents_dev[ii] = stacked
                any_nz = True
            out_tables = self._pointer_out_tables_of(kname, kargs_list)
            for ii, ptrs, shape, _table in out_tables:   # the rule returns the rows' tangents for a stacked buffer
                inputs_dev[ii] = cp.empty((len(ptrs),) + shape, dtype=cp.float32)

            branch_outs = _FWD_BRANCH_OUT_INDICES.get(kname)
            fwd_outputs = None
            if branch_outs is not None:
                # the forward first (its float outputs decide the branches); in-out inputs kept as they were before it
                if any_nz:
                    for oi in entry.inout_indices:
                        if oi in inputs_dev:
                            inputs_dev[oi] = inputs_dev[oi].copy()
                res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
                fwd_outputs = {oi: kargs_list[oi] for oi in branch_outs
                               if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray)}
            if not any_nz:
                d_outs = {}
            else:
                # only the rules of the branch kernels take the forward's outputs: the analytical rules have no such word
                extra = {"fwd_outputs": fwd_outputs} if fwd_outputs is not None else {}
                if self.precision == "f64":
                    extra["precision"] = "f64"
                d_outs = entry.jvp(inputs_dev, tangents_dev, meta, **extra)
            if branch_outs is None:
                res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
            for oi in entry.active_out_indices:
                if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray):
                    self._written_ptrs.add(int(kargs_list[oi].data.ptr))
                    if kargs_list[oi].ndim == 2:
                        self._last_2d_written[kargs_list[oi].shape] = kargs_list[oi]
                    if oi in d_outs and d_outs[oi] is not None:
                        self.set_tl(kargs_list[oi], d_outs[oi])
                    else:
                        tv_o = self.tl_view(kargs_list[oi], create=False)
                        if tv_o is not None:
                            tv_o[...] = 0.0
            for ii, ptrs, shape, table in out_tables:
                stacked = d_outs.get(ii)
                for s, p in enumerate(ptrs):
                    self._set_row_tl(p, shape, None if stacked is None else stacked[s], table)
            self.recorded_kernels.append(kname)
            return res
        finally:
            self._in_hook = False

    def record_cuda_launch(self, kernel_fn, kname: str, grid, block, kargs, kwargs: dict[str, Any]):
        if self.tl_active and not self._in_hook:
            return self.run_cuda_tl_launch(kernel_fn, kname, grid, block, kargs, kwargs)
        if not self.active or self._in_hook:
            return kernel_fn(grid, block, kargs, **kwargs)
        self._in_hook = True
        try:
            if kname in NOOP_KERNELS:
                return kernel_fn(grid, block, kargs, **kwargs)
            kname = canonical_kernel(kname)   # a re-tiling takes its ruled kernel's rules (forward_forms)

            entry = self.registry.get(kname)
            if entry is None:
                self.unhandled_kernels.append(kname)
                return kernel_fn(grid, block, kargs, **kwargs)

            kargs_list = list(kargs)
            if self.offload_intermediates:
                if kname == "tendency_w_to_omega" and len(kargs_list) > 13 and isinstance(kargs_list[13], cp.ndarray):
                    out_tok = self._tok(kargs_list[13])
                    if out_tok.bid not in self._written_ptrs:
                        src_tok = self._last_2d_written.get(out_tok.shape)
                        if isinstance(src_tok, _BufToken) and src_tok.bid != out_tok.bid:
                            self.record_copy_edge(src_tok, out_tok)

                in_set = set(entry.active_in_indices)
                out_idxs = list(entry.active_out_indices)
                out_set = set(out_idxs)
                skip_dynamic_primal = self.use_fast_gather and (kname in LINEAR_NO_PRIMAL_KERNELS)
                # a kernel that runs its taped rule keeps every dynamic argument as it was before the launch
                taped = kname in fast_gather.GATHER_OFF or kname not in _gather_kernels()
                toks: dict[int, _BufToken] = {}
                saved_args: list[Any] = []
                # which arguments are arrays, for the reverse: the reverse must not hold the launch's own argument
                # list. THE BREAKAGE THIS PREVENTS: the reverse closure read kargs_list, so every array any recorded
                # launch took stayed on the card until the tape was dropped and host offload freed nothing (a 60 km
                # step's taped forward ran out of a 32 GB card with 21 GB of it also written to files).
                array_args = frozenset(i for i, a in enumerate(kargs_list) if isinstance(a, cp.ndarray))
                for i, a in enumerate(kargs_list):
                    if isinstance(a, cp.ndarray):
                        tk = self._tok(a)
                        toks[i] = tk
                        is_dynamic = (tk.bid in self._written_ptrs) or (tk.bid in self._protected_grad_roots)
                        if tk.bid in self._static_bids:
                            saved_args.append(a)
                        elif (not is_dynamic) and (i not in out_set):
                            # an input no recorded kernel has written: by reference on the card, or with
                            # offload_inputs a host copy of it (the reverse reads the same words)
                            saved_args.append(self._capture_host_snapshot(a, tk) if self.offload_inputs else a)
                            if not self.offload_inputs:
                                self._kept_on_card[tk.bid] = int(_root_array(a).nbytes)
                        elif (taped or (i in in_set)) and not skip_dynamic_primal:
                            saved_args.append(self._capture_host_snapshot(a, tk))
                        else:
                            saved_args.append(tk)
                    else:
                        saved_args.append(a)
                ptr_rows_off = self._pointer_table_rows(kname, kargs_list)
                out_rows_off = [(ii, ptrs, shape) for ii, ptrs, shape, _t in self._pointer_out_tables_of(kname, kargs_list)]

                res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
                for oi in out_idxs:
                    if oi in toks:
                        tk = toks[oi]
                        self._written_ptrs.add(tk.bid)
                        self._host_val_by_bid.pop(tk.bid, None)
                        if len(tk.shape) == 2:
                            self._last_2d_written[tk.shape] = tk

                branch_outs_off = _FWD_BRANCH_OUT_INDICES.get(kname)
                fwd_out_snaps_off: dict[int, Any] = {}
                if branch_outs_off is not None:   # the forward's float outputs, for the branches of the reverse
                    for oi in branch_outs_off:
                        if oi in toks:
                            fwd_out_snaps_off[oi] = self._capture_host_snapshot(kargs_list[oi], toks[oi])

                meta = self._build_meta(grid, block, kargs_list, kwargs)
                self.recorded_kernels.append(kname)

                def _rev_offload():
                    cots: dict[int, cp.ndarray] = {}
                    for oi in out_idxs:
                        if oi in toks:
                            c_arr = self.take_and_zero_grad(toks[oi])
                            if c_arr is not None:
                                cots[oi] = c_arr
                    for ii, ptrs, shape in out_rows_off:   # the gradients of the rows written through a table
                        stacked = self._take_row_grads(ptrs, shape)
                        if stacked is not None:
                            cots[ii] = stacked
                    if not cots:
                        return
                    t_k0 = time.perf_counter() if self.profile_kernels else 0.0
                    tmp_refs: list[cp.ndarray] = []
                    rev_args: list[Any] = []
                    fwd_outs_dev: dict[int, cp.ndarray] | None = None
                    try:
                        for i, sa in enumerate(saved_args):
                            if isinstance(sa, _DiskSnap):
                                tmp = cp.asarray(np.fromfile(sa.path, dtype=sa.dtype).reshape(sa.shape))
                                self._temp_arr_to_tok[id(tmp)] = toks[i]
                                tmp_refs.append(tmp)
                                rev_args.append(tmp)
                            elif isinstance(sa, np.ndarray):
                                tmp = cp.asarray(sa)
                                self._temp_arr_to_tok[id(tmp)] = toks[i]
                                tmp_refs.append(tmp)
                                rev_args.append(tmp)
                            else:
                                rev_args.append(sa)
                        for ii, (vals, _targets) in ptr_rows_off.items():   # the rows' values, not their pointers
                            tmp = cp.asarray(vals)
                            tmp_refs.append(tmp)
                            rev_args[ii] = tmp
                        if fwd_out_snaps_off:
                            fwd_outs_dev = {}
                            for oi, fsa in fwd_out_snaps_off.items():
                                if isinstance(fsa, _DiskSnap):
                                    ftmp = cp.asarray(np.fromfile(fsa.path, dtype=fsa.dtype).reshape(fsa.shape))
                                elif isinstance(fsa, np.ndarray):
                                    ftmp = cp.asarray(fsa)
                                else:
                                    ftmp = fsa
                                tmp_refs.append(ftmp)
                                fwd_outs_dev[oi] = ftmp
                        if self.use_fast_gather and fast_gather.dispatch_fast_gather_bwd(
                            kname, rev_args, cots, self.add_grad, self.grad_view, fwd_outputs=fwd_outs_dev, mesh_cache=self.mesh_cache, grad_dtype=self._grad_dtype, ptr_rows=({ii: (rev_args[ii], tgts) for ii, (_v, tgts) in ptr_rows_off.items()} if ptr_rows_off else None), primal_precision=self.precision, assume_geometry_static=True,
                        ):
                            self.fast_gather_hits += 1
                            if self.profile_kernels:
                                cp.cuda.Stream.null.synchronize()
                                self.kernel_bwd_ms[f"fast::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                                self.kernel_bwd_calls[f"fast::{kname}"] += 1
                            return
                        self.wengert_hits += 1
                        inputs_dev = {i: a for i, a in enumerate(rev_args) if isinstance(a, cp.ndarray)}
                        if kname in LINEAR_NO_PRIMAL_KERNELS:
                            # a linear kernel's taped rule reads the shapes of its arguments, never their values, so
                            # an argument kept as a buffer token stands in as zeros. THE BREAKAGE THIS PREVENTS:
                            # external_tendency_f32 (linear, no gather reverse) stopped the reverse on "needs saved
                            # inputs [1, 2] that host offload did not keep".
                            for i in entry.active_in_indices:
                                if i < len(rev_args) and isinstance(rev_args[i], _BufToken):
                                    tmp = cp.zeros(rev_args[i].shape, dtype=rev_args[i].dtype)
                                    self._temp_arr_to_tok[id(tmp)] = rev_args[i]
                                    tmp_refs.append(tmp)
                                    inputs_dev[i] = tmp
                        missing = [i for i in entry.active_in_indices if i < len(rev_args) and i not in inputs_dev
                                   and i in array_args]
                        if missing:   # a kernel with no gather rule needs inputs host offload did not keep
                            raise RuntimeError(f"{kname}: no gather rule, and its taped rule needs saved inputs "
                                               f"{missing} that host offload did not keep")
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
                        if not self._keep_offload_descriptors:
                            saved_args.clear()
                            fwd_out_snaps_off.clear()
                            ptr_rows_off.clear()

                self.record_custom_op(f"cuda::{kname}", _rev_offload, snapshot_ids=(), auto_restore=False)
                return res

            if kname == "tendency_w_to_omega" and len(kargs_list) > 13 and isinstance(kargs_list[13], cp.ndarray):
                out_arr = kargs_list[13]
                if int(out_arr.data.ptr) not in self._written_ptrs:
                    src_arr = self._last_2d_written.get(out_arr.shape)
                    if src_arr is not None and int(src_arr.data.ptr) != int(out_arr.data.ptr):
                        self.record_copy_edge(src_arr, out_arr)
            in_set = set(entry.active_in_indices)
            out_idxs = list(entry.active_out_indices)

            # Snapshot ONLY mutated buffers that are in-out or already known live (skip fresh write-only outputs!)
            needs_snap: list[tuple[int, int]] = []
            snapped_ptrs: set[int] = set()
            for oi in out_idxs:
                if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray):
                    a = kargs_list[oi]
                    ptr = int(a.data.ptr)
                    rptr = int(_root_array(a).data.ptr)
                    if ptr not in snapped_ptrs and a.nbytes > 0:
                        if (oi in in_set) or (rptr in self._root_by_ptr) or (rptr in self._protected_grad_roots):
                            snapped_ptrs.add(ptr)
                            needs_snap.append((ptr, int(a.nbytes)))

            for a in kargs_list:
                if isinstance(a, cp.ndarray):
                    self.pin(a)

            sids = [self.tape.snapshot_before_write(ptr, nb) for ptr, nb in needs_snap]

            ptr_rows = self._pointer_table_rows(kname, kargs_list)
            out_rows = [(ii, ptrs, shape) for ii, ptrs, shape, _t in self._pointer_out_tables_of(kname, kargs_list)]

            # Launch the EXACT unmodified upstream CUDA kernel (0 B forward diff!)
            res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
            for oi in out_idxs:
                if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray):
                    self._written_ptrs.add(int(kargs_list[oi].data.ptr))
                    if kargs_list[oi].ndim == 2:
                        self._last_2d_written[kargs_list[oi].shape] = kargs_list[oi]

            branch_outs = _FWD_BRANCH_OUT_INDICES.get(kname)
            fwd_out_snaps: dict[int, cp.ndarray] | None = None
            if branch_outs is not None:   # the forward's float outputs, for the branches of the reverse
                fwd_out_snaps = {oi: kargs_list[oi].copy() for oi in branch_outs
                                 if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray)}

            meta = self._build_meta(grid, block, kargs_list, kwargs)
            self.recorded_kernels.append(kname)

            def _rev():
                cots: dict[int, cp.ndarray] = {}
                for oi in out_idxs:
                    if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray):
                        c_arr = self.take_and_zero_grad(kargs_list[oi])
                        if c_arr is not None:
                            cots[oi] = c_arr
                for ii, ptrs, shape in out_rows:   # the gradients of the rows written through a table
                    stacked = self._take_row_grads(ptrs, shape)
                    if stacked is not None:
                        cots[ii] = stacked
                if not cots:
                    return

                t_k0 = time.perf_counter() if self.profile_kernels else 0.0
                if self.use_fast_gather and fast_gather.dispatch_fast_gather_bwd(
                        kname, kargs_list, cots, self.add_grad, self.grad_view, fwd_outputs=fwd_out_snaps, mesh_cache=self.mesh_cache, grad_dtype=self._grad_dtype, ptr_rows=ptr_rows, primal_precision=self.precision, assume_geometry_static=True):
                    self.fast_gather_hits += 1
                    if self.profile_kernels:
                        cp.cuda.Stream.null.synchronize()
                        self.kernel_bwd_ms[f"fast::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                        self.kernel_bwd_calls[f"fast::{kname}"] += 1
                    return

                self.wengert_hits += 1
                inputs_dev = {i: a for i, a in enumerate(kargs_list) if isinstance(a, cp.ndarray)}
                for ii, (vals, _targets) in ptr_rows.items():   # the rows' values, not their pointers
                    inputs_dev[ii] = vals
                bwd_extra = {"fwd_outputs": fwd_out_snaps} if fwd_out_snaps is not None else {}
                if self.precision == "f64":
                    grads_dev = entry.bwd(inputs_dev, cots, meta, precision="f64", **bwd_extra)
                else:
                    cot_f32 = {oi: c.astype(cp.float32, copy=False) for oi, c in cots.items()}
                    grads_dev = entry.bwd(inputs_dev, cot_f32, meta, **bwd_extra)
                for ii, g_val in grads_dev.items():
                    if ii in ptr_rows and g_val is not None:
                        for s, row in enumerate(ptr_rows[ii][1]):
                            if row is not None:
                                self.add_grad(row, g_val[s])
                    elif ii < len(kargs_list) and isinstance(kargs_list[ii], cp.ndarray) and g_val is not None:
                        self.add_grad(kargs_list[ii], g_val)
                if self.profile_kernels:
                    cp.cuda.Stream.null.synchronize()
                    self.kernel_bwd_ms[f"tape::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                    self.kernel_bwd_calls[f"tape::{kname}"] += 1

            self.record_custom_op(f"cuda::{kname}", _rev, snapshot_ids=tuple(sids), auto_restore=True)
            return res
        finally:
            self._in_hook = False

    def reverse_all(self) -> None:
        self.active = False
        if self.offload_intermediates:
            self._host_val_by_bid.clear()
            for fn in reversed(self._offload_ops):
                fn()
            self._offload_ops.clear()
        else:
            self.tape.reverse_all()

    def reverse_many(self, seed_fns: Sequence[Callable[[], None]], read_fn: Callable[[int], Any]) -> list[Any]:
        """Run the reverse sweep for multiple independent seeds over one recorded forward tape.

        In host-offload mode each seed runs sequentially over the retained ``_offload_ops`` (clearing
        ``_grad_by_root`` between seeds, so peak card memory matches a single seed and spill files stay
        alive until ``close()``). On the card ``StepTape``, all lanes run in lockstep with private
        ``_grad_by_root`` maps so snapshots are restored and freed once. A single seed takes the exact
        ``reverse_all()`` path for bitwise parity.
        """
        n = len(seed_fns)
        if n == 0:
            self.active = False
            self._offload_ops.clear()
            if self.tape is not None:
                self.tape.reset()
            return []
        if n == 1:
            seed_fns[0]()
            self.reverse_all()
            return [read_fn(0)]
        self.active = False
        if self.offload_intermediates:
            self._host_val_by_bid.clear()
            results: list[Any] = []
            try:
                for lane, seed_fn in enumerate(seed_fns):
                    # Keep offload op descriptors intact until the final lane finishes reading them.
                    self._keep_offload_descriptors = (lane < n - 1)
                    self._grad_by_root.clear()
                    seed_fn()
                    for fn in reversed(self._offload_ops):
                        fn()
                    results.append(read_fn(lane))
                    self._grad_by_root.clear()
            finally:
                self._keep_offload_descriptors = False
                self._offload_ops.clear()
                self._grad_by_root.clear()
            return results
        lane_grads: list[dict[int, cp.ndarray]] = [{} for _ in range(n)]
        saved_grads = self._grad_by_root
        try:
            for lane, seed_fn in enumerate(seed_fns):
                self._grad_by_root = lane_grads[lane]
                seed_fn()

            def _set_lane(lane: int) -> None:
                self._grad_by_root = lane_grads[lane]

            self.tape.reverse_many(n, _set_lane)
            results = []
            for lane in range(n):
                self._grad_by_root = lane_grads[lane]
                results.append(read_fn(lane))
                lane_grads[lane].clear()
            return results
        finally:
            self._grad_by_root = saved_grads
            self._grad_by_root.clear()

    def __enter__(self) -> "NativeCompiledAdjointEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """End the engine: its tape, buffers, mesh tables, the compiled rules' modules and kernel caches go."""
        global _OPEN_ENGINE
        if self.closed:
            return
        self.closed = True
        self.active = False
        self.tl_active = False
        if self.tape is not None:
            try:
                self.tape.close()
            except Exception:
                pass
        self._offload_ops.clear()
        self._root_by_ptr.clear()
        self._grad_by_root.clear()
        self._tl_by_root.clear()
        self._protected_grad_roots.clear()
        self._keepalive.clear()
        self._ptr_ranges.clear()
        self._written_ptrs.clear()
        self._primal_needed_roots.clear()
        self._last_2d_written.clear()
        self._live_ptr_to_bid.clear()
        self._static_bids.clear()
        self._static_gpu_by_bid.clear()
        self._host_val_by_bid.clear()
        self._temp_arr_to_tok.clear()
        self._kept_on_card.clear()
        for f in self._finalizers:
            f.detach()
        self._finalizers.clear()
        if self._offload_dir is not None:
            shutil.rmtree(self._offload_dir, ignore_errors=True)
            self._offload_dir = None
        self.registry = {}
        self.mesh_cache = None
        if _OPEN_ENGINE is not None and _OPEN_ENGINE() is self:
            _OPEN_ENGINE = None
        if not self.allow_multi_rank and self._owns_mesh_cache:
            release_module_state()
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()


class ObservingKernelCache(hrt.KernelCache):
    """Opt-in subclass of woof.hex.cuda_backend.runtime.KernelCache.

    Passes kernel launches through `engine.record_cuda_launch` ONLY for models constructed
    with this cache instance: ZERO global monkey-patching of cupy, hexcore, or woof!
    """

    def __init__(self, engine: NativeCompiledAdjointEngine | None = None, **kwargs):
        super().__init__(**kwargs)
        self.engine = engine

    def _observe(self, kernel_key: str, kernel: Any, name: str = "", module_key: str = "") -> Any:
        cache_ref = self

        class _NativeObservedKernel:
            def __call__(self_k, grid, block, args, **kw):
                eng = cache_ref.engine
                if eng is not None and (eng.active or eng.tl_active) and not eng._in_hook:
                    return eng.record_cuda_launch(kernel, name, grid, block, args, kw)
                return kernel(grid, block, args, **kw)

            def __getattr__(self_k, item):
                return getattr(kernel, item)

        return _NativeObservedKernel()


# ---------------------------------------------------------------------------
# Step-boundary state snapshot / restore, whole-step TL, & Revolve multi-step AD
# ---------------------------------------------------------------------------
SAVED_KEYS = (
    "theta_m", "exner", "density_perturbation", "rho_theta_perturbation",
    "pressure_perturbation", "normal_velocity", "vertical_velocity",
)


_GATHER_KERNELS = None


def _gather_kernels() -> frozenset:
    """fast_gather.gather_kernels(), read once."""
    global _GATHER_KERNELS
    if _GATHER_KERNELS is None:
        _GATHER_KERNELS = fast_gather.gather_kernels()
    return _GATHER_KERNELS


def snapshot_dycore_state(dycore) -> dict[str, np.ndarray]:
    st = dycore.atmosphere.state
    sv = dycore.atmosphere.saved
    out = {}
    for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
        a = getattr(st, k)
        out[k] = cp.asnumpy(a).copy() if isinstance(a, cp.ndarray) else np.asarray(a).copy()
    for k in SAVED_KEYS:
        a = getattr(sv, k)
        out[f"saved.{k}"] = cp.asnumpy(a).copy() if isinstance(a, cp.ndarray) else np.asarray(a).copy()
    out["_time_seconds"] = np.array([float(st.time_seconds)], dtype=np.float64)
    return out


def restore_dycore_state(dycore, snap: dict[str, np.ndarray], *, rebuild_saved: bool = True) -> None:
    st = dycore.atmosphere.state
    sv = dycore.atmosphere.saved
    for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
        cur = getattr(st, k)
        if isinstance(cur, cp.ndarray):
            cur[...] = cp.asarray(snap[k], dtype=cur.dtype)
        else:
            setattr(st, k, cp.asarray(snap[k]))
    st.time_seconds = float(snap["_time_seconds"][0])
    if rebuild_saved or f"saved.{SAVED_KEYS[0]}" not in snap:
        dycore.atmosphere.saved = dycore._rebuild_saved_diagnostics()
    else:
        for k in SAVED_KEYS:
            cur = getattr(sv, k)
            if isinstance(cur, cp.ndarray):
                cur[...] = cp.asarray(snap[f"saved.{k}"], dtype=cur.dtype)
            else:
                setattr(sv, k, cp.asarray(snap[f"saved.{k}"]))


def dycore_state_arrays(dycore, include_saved: bool = False) -> dict[str, cp.ndarray]:
    st = dycore.atmosphere.state
    out = {k: getattr(st, k) for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
    if include_saved:
        sv = dycore.atmosphere.saved
        for k in SAVED_KEYS:
            out[f"saved.{k}"] = getattr(sv, k)
    return out


@contextlib.contextmanager
def observing(dycore, obs_cache: "ObservingKernelCache", eng: NativeCompiledAdjointEngine) -> Iterator[None]:
    """Route ``dycore``'s launches and buffer copies to ``eng`` inside the block only.

    On leaving the block, normally or by an exception, ``dycore.cp`` is the object it was before and the cache
    carries no engine: nothing of the engine stays on the dycore."""
    original_cp = dycore.cp
    if isinstance(original_cp, ObservingCupyProxy):
        raise RuntimeError("this dycore is already observed by a compiled adjoint engine")
    dycore.cp = ObservingCupyProxy(original_cp, eng)
    # the horizontal operator holds its own array module, and the forecast's horizontal mixing copies the
    # pressure-gradient tendency with it before the momentum filter adds to the copy (cuda_horizontal_v841.
    # compute_dry_mixing_tendencies_v841). THE BREAKAGE THIS PREVENTS: that copy was made outside the observed
    # module, so the filtered momentum tendency started with no tangent and handed no gradient back to the
    # pressure gradient it was copied from.
    horizontal = getattr(dycore, "horizontal", None)
    horizontal_cp = getattr(horizontal, "cp", None)
    observe_horizontal = horizontal_cp is not None and not isinstance(horizontal_cp, ObservingCupyProxy)
    if observe_horizontal:
        horizontal.cp = ObservingCupyProxy(horizontal_cp, eng)
    obs_cache.engine = eng
    try:
        with unfused_forward():   # the step's separate kernels, which have rules (forward_forms)
            yield
    finally:
        eng.active = False
        eng.tl_active = False
        obs_cache.engine = None
        dycore.cp = original_cp
        if observe_horizontal:
            horizontal.cp = horizontal_cp


def run_dycore_whole_step_tl(
    dycore,
    obs_cache: ObservingKernelCache,
    base_snap: dict[str, np.ndarray],
    dx_map: dict[str, np.ndarray],
    *,
    n_steps: int = 1,
    registry: dict[str, Any] | None = None,
    precision: str = "f64",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The compiled tangent over 1..N dycore steps (precision f64, the default, or f32)."""
    with NativeCompiledAdjointEngine(registry=registry, use_fast_gather=False, precision=precision) as eng:
        return _whole_step_tl(eng, dycore, obs_cache, base_snap, dx_map, n_steps)


def _whole_step_tl(eng, dycore, obs_cache, base_snap, dx_map, n_steps):
    restore_dycore_state(dycore, base_snap)

    in_refs = dycore_state_arrays(dycore)
    for k, dx_np in dx_map.items():
        if k in in_refs:
            eng.set_tl(in_refs[k], cp.asarray(dx_np, dtype=cp.float64 if eng.precision == "f64" else cp.float32))

    with observing(dycore, obs_cache, eng):
        eng.tl_active = True
        t0 = time.perf_counter()
        dycore.atmosphere.saved = dycore._rebuild_saved_diagnostics()
        for _ in range(n_steps):
            res = dycore.step_device()
            dycore.atmosphere = res.atmosphere
        cp.cuda.Stream.null.synchronize()
        tl_ms = (time.perf_counter() - t0) * 1000.0
        eng.tl_active = False

    out_refs = dycore_state_arrays(dycore)
    dy_out: dict[str, np.ndarray] = {}
    for k, arr in out_refs.items():
        tv = eng.tl_view(arr, create=False)
        dy_out[k] = cp.asnumpy(tv).astype(np.float64) if tv is not None else np.zeros(arr.shape, dtype=np.float64)

    info = {
        "n_steps": n_steps,
        "tl_ms": round(tl_ms, 2),
        "n_recorded_kernels": len(eng.recorded_kernels),
        "unique_kernels": len(set(eng.recorded_kernels)),
        "unhandled_kernels": list(eng.unhandled_kernels),
    }
    return dy_out, info


def run_dycore_uncheckpointed_adjoint(
    dycore,
    obs_cache: ObservingKernelCache,
    base_snap: dict[str, np.ndarray],
    n_steps: int,
    seed_cot: dict[str, np.ndarray],
    *,
    registry: dict[str, Any] | None = None,
    use_fast_gather: bool = True,
    max_vram_bytes: int = 4 * 1024**3,
    profile_kernels: bool = False,
    rebuild_saved_on_entry: bool = True,
    return_saved_grads: bool = False,
    offload_intermediates: bool = False,
    offload_dir: str | None = None,
    precision: str = "f32",
    grad_precision: str | None = None,
    prune_dead_snapshots: bool | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Single-tape uncheckpointed multi-step reverse for woof hex dycore (also 1-step AD)."""
    m = dycore.atmosphere.mesh
    _mkey = (int(m.cells_on_edge.data.ptr), int(m.edges_on_cell.data.ptr))
    _cached_pair = getattr(dycore, "_compiled_ad_mesh_cache", None)
    if _cached_pair is not None and _cached_pair[0] == _mkey:
        _mc = _cached_pair[1]
    else:
        _mc = fast_gather.MeshTransposeCache()
        setattr(dycore, "_compiled_ad_mesh_cache", (_mkey, _mc))
    with NativeCompiledAdjointEngine(
        mesh_cache=_mc,
        registry=registry,
        max_vram_bytes=max_vram_bytes,
        use_fast_gather=use_fast_gather,
        cells_on_edge=m.cells_on_edge,
        edges_on_cell=m.edges_on_cell,
        n_edges_on_cell=m.n_edges_on_cell,
        max_edges=int(m.edges_on_cell.shape[1]),
        edges_on_vertex=m.edges_on_vertex,
        vertex_degree=int(m.edges_on_vertex.shape[1]),
        profile_kernels=profile_kernels,
        offload_intermediates=offload_intermediates,
        offload_dir=offload_dir,
        precision=precision,
        grad_precision=grad_precision,
        prune_dead_snapshots=prune_dead_snapshots,
    ) as eng:
        return _uncheckpointed(eng, dycore, obs_cache, base_snap, n_steps, seed_cot, profile_kernels,
                               rebuild_saved_on_entry, return_saved_grads)


def _uncheckpointed(eng, dycore, obs_cache, base_snap, n_steps, seed_cot, profile_kernels,
                    rebuild_saved_on_entry, return_saved_grads):
    restore_dycore_state(dycore, base_snap, rebuild_saved=rebuild_saved_on_entry)
    eng.mark_dycore_static(dycore)
    in_refs = dycore_state_arrays(dycore, include_saved=(not rebuild_saved_on_entry))
    in_handles = eng.protect_state(in_refs)

    with observing(dycore, obs_cache, eng):
        eng.active = True
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        if rebuild_saved_on_entry:
            dycore.atmosphere.saved = dycore._rebuild_saved_diagnostics()
        for _ in range(n_steps):
            res = dycore.step_device()
            dycore.atmosphere = res.atmosphere
        cp.cuda.Stream.null.synchronize()
        t_rec_fwd_ms = (time.perf_counter() - t0) * 1000.0
        eng.active = False

    out_refs = dycore_state_arrays(dycore, include_saved=True)
    for k, w_np in seed_cot.items():
        if k in out_refs and np.any(w_np != 0.0):
            eng.add_grad(out_refs[k], cp.asarray(w_np, dtype=eng._grad_dtype))

    t1 = time.perf_counter()
    eng.reverse_all()
    cp.cuda.Stream.null.synchronize()
    t_bwd_ms = (time.perf_counter() - t1) * 1000.0

    grads: dict[str, np.ndarray] = {}
    n_nan = 0
    out_keys = list(in_refs.keys()) if return_saved_grads else ["rho", "rho_theta", "rho_u", "rho_w", "scalars"]
    for k in out_keys:
        arr = in_refs[k]
        gv = eng.grad_view(in_handles[k], create=False)
        g_np = cp.asnumpy(gv).astype(np.float64, copy=False) if gv is not None else np.zeros(arr.shape, dtype=np.float64)
        n_nan += int(np.isnan(g_np).sum())
        grads[k] = g_np

    info = {
        "n_steps": n_steps,
        "rec_fwd_ms": round(t_rec_fwd_ms, 2),
        "bwd_ms": round(t_bwd_ms, 2),
        "n_recorded_kernels": len(eng.recorded_kernels),
        "unique_kernels": len(set(eng.recorded_kernels)),
        "fast_gather_hits": eng.fast_gather_hits,
        "wengert_hits": eng.wengert_hits,
        "unhandled_kernels": list(eng.unhandled_kernels),
        "n_nan": n_nan,
        "peak_pool_bytes": int(cp.get_default_memory_pool().total_bytes()),
        "grad_precision": eng.grad_precision,
        "prune_dead_snapshots": eng.prune_dead_snapshots,
        "tape_peak_vram_bytes": int(eng.tape.peak_vram_bytes) if eng.tape is not None else 0,
        "tape_peak_host_bytes": int(eng.tape.peak_host_bytes) if eng.tape is not None else 0,
    }
    if profile_kernels:
        info["top_bwd_kernels_ms"] = sorted(
            [(k, round(v, 2), eng.kernel_bwd_calls[k]) for k, v in eng.kernel_bwd_ms.items()],
            key=lambda x: -x[1],
        )[:20]
    return grads, info


def run_dycore_revolve_adjoint(
    dycore,
    obs_cache: ObservingKernelCache,
    base_snap: dict[str, np.ndarray],
    n_steps: int,
    seed_cot: dict[str, np.ndarray],
    *,
    registry: dict[str, Any] | None = None,
    use_fast_gather: bool = True,
    max_vram_bytes: int = 12 * 1024**3,
    offload_intermediates: bool = False,
    offload_dir: str | None = None,
    precision: str = "f32",
    grad_precision: str | None = None,
    prune_dead_snapshots: bool | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Step-boundary checkpointed multi-step reverse of the dycore (each step's reverse re-records that step)."""
    restore_dycore_state(dycore, base_snap, rebuild_saved=True)
    snaps = [snapshot_dycore_state(dycore)]
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        res = dycore.step_device()
        dycore.atmosphere = res.atmosphere
        cp.cuda.Stream.null.synchronize()
        snaps.append(snapshot_dycore_state(dycore))
    t_fwd = time.perf_counter() - t0

    cur_cot = {k: v.astype(np.float64, copy=True) for k, v in seed_cot.items()}
    t1 = time.perf_counter()
    total_fast = 0
    total_wengert = 0
    unhandled: list[str] = []
    n_nan = 0

    for s in range(n_steps - 1, -1, -1):
        is_first = (s == 0)
        g_step, info_s = run_dycore_uncheckpointed_adjoint(
            dycore, obs_cache, snaps[s], 1, cur_cot,
            registry=registry, use_fast_gather=use_fast_gather,
            max_vram_bytes=max_vram_bytes,
            rebuild_saved_on_entry=is_first,
            return_saved_grads=(not is_first),
            offload_intermediates=offload_intermediates,
            offload_dir=offload_dir,
            precision=precision,
            grad_precision=grad_precision,
            prune_dead_snapshots=prune_dead_snapshots,
        )
        total_fast += info_s["fast_gather_hits"]
        total_wengert += info_s["wengert_hits"]
        unhandled.extend(info_s["unhandled_kernels"])
        n_nan += info_s["n_nan"]
        cur_cot = g_step

    t_bwd = time.perf_counter() - t1
    return cur_cot, {
        "n_steps": n_steps,
        "t_fwd_ms": round(t_fwd * 1000.0, 2),
        "t_bwd_ms": round(t_bwd * 1000.0, 2),
        "fast_gather_hits": total_fast,
        "wengert_hits": total_wengert,
        "unhandled_kernels": unhandled,
        "n_nan": n_nan,
    }
