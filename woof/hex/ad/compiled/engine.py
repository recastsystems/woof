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
import inspect
import logging
import math
import os
import shutil
import sys
import tempfile
import time
import weakref
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence, Iterator

import cupy as cp
import numpy as np

from ...cuda_backend import runtime as hrt
from .step_parts import StepParts
from .forward_forms import canonical_kernel, unfused_forward
from .tape import StepTape
from .kernels import mpas_dycore_ad
from .kernels import mpas_v841_fast_gather as fast_gather
from .kernels import mpas_v841_hoisted as hoisted
from .kernels import det_scatter_parallel as _det_scatter

_log = logging.getLogger(__name__)

#: the arithmetic of the tangent and of the taped rules: f32 (single), or f64 (true double)
PRECISIONS = ("f32", "f64")
#: gradient accumulation dtype for compiled reverse: f64 (strict default), f32 (opt-in pure FP32), or auto (f32 on 1:64 FP64 cards when precision=='f32')
GRAD_PRECISIONS = ("f64", "f32", "auto")
#: the reverses of the dynamical-core kernels: "stock" (the default: the gather reverses, unchanged) or "hoisted"
#: (EXPERIMENTAL, opt-in: the level-hoisted binary32 reverses of ``kernels/mpas_v841_hoisted`` for the ten kernels
#: it covers, and with host offload only the primal inputs in its ``PRIMAL_READ_INDICES`` copied to the host). Hoisted
#: needs precision f32 and gradient type f32, and is not bit-repeatable (it adds with atomics).
DYCORE_KERNELS = ("stock", "hoisted")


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


#: Opt-in, experimental: host offload copies only the primal inputs each gather reverse reads
#: (``fast_gather.PRIMAL_READ_INDICES``). Off unless set to 1 (or ``dead_tape_prune=True``).
DEAD_TAPE_PRUNE_ENV = "WOOF_HEX_AD_DEAD_TAPE_PRUNE"
#: Opt-in, experimental: with host offload, primal snapshots go to one card-resident arena of this many GiB instead of
#: host memory ("auto": 55 % of free card memory on a card of 40 GiB or more). Unset or 0: no arena.
TAPE_ARENA_GIB_ENV = "WOOF_HEX_AD_TAPE_ARENA_GIB"
_TAPE_ARENA_ALIGN = 256
_TAPE_ARENA_AUTO_MIN_TOTAL_BYTES = 40 * 1024**3
_TAPE_ARENA_AUTO_MIN_FREE_BYTES = 16 * 1024**3
_TAPE_ARENA_AUTO_FREE_FRAC = 0.55


def resolve_dead_tape_prune(dead_tape_prune: bool | None = None) -> bool:
    """Whether host offload copies only the primal inputs the gather reverses read (off by default)."""
    if dead_tape_prune is not None:
        return bool(dead_tape_prune)
    raw = os.environ.get(DEAD_TAPE_PRUNE_ENV, "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{DEAD_TAPE_PRUNE_ENV}={raw!r}: expected 0/1 or false/true")


def _gib_to_bytes(val: float, what: str) -> int:
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{what}: expected a finite non-negative number of GiB")
    return (int(val * (1024**3)) // _TAPE_ARENA_ALIGN) * _TAPE_ARENA_ALIGN


def resolve_tape_arena(
    tape_arena_gib: float | str | None = None,
    *,
    max_vram_bytes: int = 0,
    offload_intermediates: bool = False,
) -> tuple[int, str]:
    """The card-resident snapshot arena in bytes (0: none) and one line saying why. Off unless asked for."""
    if not offload_intermediates:
        return 0, "no tape arena: the card tape is in use (host offload is off)"
    raw: Any = tape_arena_gib
    if raw is None:
        raw = os.environ.get(TAPE_ARENA_GIB_ENV, "").strip()
        if not raw:
            return 0, f"no tape arena: {TAPE_ARENA_GIB_ENV} is not set"
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        try:
            free_b, total_b = (int(v) for v in cp.cuda.runtime.memGetInfo())
        except Exception as exc:   # no card to ask
            return 0, f"no tape arena: card memory could not be read ({type(exc).__name__})"
        if total_b < _TAPE_ARENA_AUTO_MIN_TOTAL_BYTES or free_b < _TAPE_ARENA_AUTO_MIN_FREE_BYTES:
            return 0, (f"no tape arena: auto sizing needs a card of 40 GiB or more with 16 GiB free; this card has "
                       f"{total_b / 1024**3:.1f} GiB, {free_b / 1024**3:.1f} GiB free; set a size in GiB to force one")
        auto_b = int(free_b * _TAPE_ARENA_AUTO_FREE_FRAC)
        if max_vram_bytes > 0:
            auto_b = min(auto_b, int(max_vram_bytes))
        nb = (max(0, auto_b) // _TAPE_ARENA_ALIGN) * _TAPE_ARENA_ALIGN
        return nb, f"tape arena {nb / 1024**3:.2f} GiB (auto)"
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{TAPE_ARENA_GIB_ENV}={raw!r}: expected a number of GiB or 'auto'") from exc
    nb = _gib_to_bytes(val, f"{TAPE_ARENA_GIB_ENV}={raw!r}")
    if nb == 0:
        return 0, "no tape arena: size 0"
    return nb, f"tape arena {nb / 1024**3:.2f} GiB (asked for)"


def resolve_tape_arena_bytes(
    tape_arena_gib: float | str | None = None,
    *,
    max_vram_bytes: int = 0,
    offload_intermediates: bool = False,
) -> int:
    """The card-resident snapshot arena in bytes (0: none); see ``resolve_tape_arena``."""
    return resolve_tape_arena(tape_arena_gib, max_vram_bytes=max_vram_bytes,
                              offload_intermediates=offload_intermediates)[0]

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
    hoisted.release_module_state()
    _det_scatter.release_module_state()
    import sys
    _tc = sys.modules.get(f"{__package__}.tape_codec")
    if _tc is not None:
        _tc.release_module_state()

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

#: kernels whose tangent and gather reverse take the limiter's clamp, positivity and flux-sign branches from the
#: forward's own float output (these argument indices), never from a recomputation. THE BREAKAGE THIS PREVENTS (real 60 km launch
#: arguments, 2026-11-26): recomputed in double, those branches differed from the float forward's at about 10,500 of
#: 54.07M elements per limiter output, so the gradient was not the forward's there.
_FWD_BRANCH_OUT_INDICES: dict[str, tuple[int, ...]] = {
    "fct_horizontal_low_order_scale_elem_v841": (12, 13),
    "fct_finish_elem_v841": (14,),
    "fct_vertical_low_order_v841": (10,),
}

_COMPRESSION_HOST_NOTED = False


def _note_compression_not_on_host(tape_compression: str | None) -> None:
    """One line a process when a compressed tape is asked for on an engine whose snapshots go to the host (host offload
    and the card tape arena take the host route): those snapshots stay exact, uncompressed. THE BREAKAGE THIS
    PREVENTS: HEX_AD_TAPE_COMPRESSION set on such a run changed nothing and said nothing."""
    global _COMPRESSION_HOST_NOTED
    asked = os.environ.get("HEX_AD_TAPE_COMPRESSION", "") if tape_compression is None else str(tape_compression)
    if _COMPRESSION_HOST_NOTED or asked.strip().lower() in ("", "none"):
        return
    _COMPRESSION_HOST_NOTED = True
    print(f"woof.hex.ad.compiled: tape compression {asked.strip()} applies to the card tape; this engine keeps its "
          "snapshots on the host (host offload), and those stay exact and uncompressed", file=sys.stderr, flush=True)


#: kernels whose reverse rules divide by near-zero flux-limiter denominators (FCT monotonic
#: limiters on dry/zero-tracer cells), where lossy snapshot quantization amplifies 1/(P + eps)^2
#: into large gradient errors. Their snapshots (~6.7% of a global 60 km step tape) stay lossless
#: automatically when StepTape compression is enabled.
_LOSSLESS_TAPE_KERNEL_PREFIXES: tuple[str, ...] = ("fct_",)


#: kernels whose binary32 tangent rule is run in binary64 (the launch's float inputs and tangents widened, the result
#: stored back in the engine's tangent) while the forward kernel and the reverse are untouched. The reverse rules of
#: these kernels already form their coefficients in binary64 from the float inputs; the binary32 tangent forms the
#: same coefficient as a difference of two nearly equal float products, so the two disagree by far more than one
#: rounding and the tangent is not the transpose of the reverse. THE BREAKAGE THIS PREVENTS (gfs_v17 window, 240 km,
#: GFS 2024-05-21 00Z, default path, 3 Dec 2026): theta_vertical_flux_f32's derivative with respect to the current
#: vertical mass flux rw is (interpolated theta) - (interpolated saved theta), two values of about 300 K whose
#: difference is the step's theta change (0.01 to 1 K); in binary32 the interpolants' rounding (about 2e-5 K) made
#: the tangent off by up to 8e-4 at level 25 of the column with the largest ice-number sensitivity, and the door's
#: end-of-window ice-number pair read -195.53 roundings (bar 4) with every other pair inside the bar.
#: The same cancellation SPLIT OVER TWO LAUNCHES (the v8.4.1 large step with the RK correction in the cell loop,
#: cuda_driver.py theta flux): theta_edge_flux_hoist_f32 / theta_edge_flux_f32 (launched with rk_step 1) give
#: d flux / d ru = the edge theta, about 300 K times the edge length, and theta_finish_corrected(_chunk)_v841_f32
#: subtracts (ru_saved - ru) times the saved edge theta; the derivative that matters is their difference (the step's
#: theta change at the edge). The finish rule is listed here, and the edge-flux rules are listed here and in
#: TANGENT_BINARY64_OUTPUT_KERNELS, so the edge-flux tangent is formed, stored and read in binary64. THE BREAKAGE THIS
#: PREVENTS: see TANGENT_BINARY64_OUTPUT_KERNELS.
TANGENT_BINARY64_KERNELS: frozenset[str] = frozenset({
    "theta_vertical_flux_f32",
    "theta_edge_flux_hoist_f32",
    "theta_edge_flux_f32",
    "theta_finish_corrected_chunk_v841_f32",
    "theta_finish_corrected_v841_f32",
})

#: kernels whose OUTPUT tangent buffers are kept in binary64 between launches (their own tangent rule runs in binary64
#: and the rules that read those buffers are in TANGENT_BINARY64_KERNELS; a binary32 rule that reads one gets it
#: rounded to binary32, as before). The forward and the reverse are untouched. THE BREAKAGE THIS PREVENTS: the
#: edge-flux tangent ru' x (edge theta) was rounded to binary32, at about 300 K x edge length, between the edge-flux
#: launch and the corrected finish launch, which then cancels it against (saved edge theta) x ru', so every launch
#: read alone was the transpose of its reverse but the two together were not: +549.35 roundings (bar 4) on the
#: two-launch pair of tests/test_ad_tangent_binary64_edge_flux.py with the buffer in binary32, -0.54 with it in
#: binary64 (4 Dec 2026).
TANGENT_BINARY64_OUTPUT_KERNELS: frozenset[str] = frozenset({
    "theta_edge_flux_hoist_f32",
    "theta_edge_flux_f32",
})

#: Rules that keep the binary32 tangent even in an engine whose tangent is binary64 (tangent_precision "f64"): the
#: scalar transport and its flux limiter (every kernel generated from mpas_transport_v841). These rules work out the
#: forward's values again to choose their branches (the limiter's clamps to 0 and 1, the monotone edge values). In
#: binary64 a value that the binary32 forward rounded onto a branch point (a limiter ratio of exactly 1) can land on
#: the other side, so the binary64 rule takes another branch than the forward, and than the reverse, which follows the
#: binary32 forward. THE BREAKAGE THIS PREVENTS (240 km, GFS 2024-05-21 00Z, default path, 1 step, 4 Dec 2026): with
#: these rules in binary64 the start-of-window TKE pair read 1,897.39 roundings (bar 4); with them in binary32 it read
#: -0.34 and every other pair stayed inside the bar.
TANGENT_BINARY32_KERNELS: frozenset[str] = frozenset({
    "transport_edge_values", "transport_vertical_flux", "fct_minmax_source", "fct_scale", "fct_limit_horizontal",
    "fct_limit_vertical", "fct_vertical_low_order_v841", "transport_interpolate_target_v841",
    "transport_standard_finish_v841", "transport_target_density_v841", "transport_edge_values_mono_v841",
    "fct_edge_residual_v841", "fct_horizontal_low_order_v841", "fct_finish_v841", "transport_edge_values_hoist_v841",
    "transport_standard_finish_elem_v841", "transport_target_density_elem_v841",
    "transport_edge_values_mono_hoist_v841", "fct_minmax_source_elem_v841", "fct_edge_residual_elem_v841",
    "fct_horizontal_low_order_scale_elem_v841", "fct_limit_horizontal_elem_v841", "fct_limit_vertical_elem_v841",
    "fct_finish_elem_v841",
})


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


@dataclass(slots=True)
class _HbmSnap:
    """HBM-resident primal snapshot view carved from ``_TapeBumpArena``."""
    arr: cp.ndarray
    shape: tuple[int, ...]
    token: _BufToken
    flat_root: bool


class _TapeBumpArena:
    """256-byte aligned bump-pointer HBM snapshot arena with O(1) ``reset()`` and graceful spill fallback."""

    __slots__ = (
        "capacity_bytes",
        "_buf",
        "_arena_off",
        "peak_bytes",
        "alloc_hits",
        "alloc_bytes_total",
        "fallback_spills",
        "oom_disabled",
    )

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes: int = (max(0, int(capacity_bytes)) // _TAPE_ARENA_ALIGN) * _TAPE_ARENA_ALIGN
        self._buf: Any = None
        self._arena_off: int = 0
        self.peak_bytes: int = 0
        self.alloc_hits: int = 0
        self.alloc_bytes_total: int = 0
        self.fallback_spills: int = 0
        self.oom_disabled: bool = False

    def _ensure_slab(self) -> bool:
        if self._buf is not None:
            return True
        if self.capacity_bytes <= 0 or self.oom_disabled:
            return False
        oom_exc = getattr(getattr(getattr(cp, "cuda", None), "memory", None), "OutOfMemoryError", MemoryError)
        try:
            self._buf = cp.empty((self.capacity_bytes,), dtype=cp.uint8)
            return True
        except (oom_exc, MemoryError):
            self._buf = None
            self.capacity_bytes = 0
            self.oom_disabled = True
            return False

    def alloc_copy(self, arr: cp.ndarray) -> cp.ndarray | None:
        """Copy ``arr`` into the next 256-byte aligned slice of the arena, or return ``None`` to spill."""
        if self.capacity_bytes <= 0 or self.oom_disabled:
            return None
        src = arr if arr.flags.c_contiguous else cp.ascontiguousarray(arr)
        nb = int(src.nbytes)
        if nb == 0:
            self.alloc_hits += 1
            return cp.empty(src.shape, dtype=src.dtype)
        aligned_off = (self._arena_off + _TAPE_ARENA_ALIGN - 1) & ~(_TAPE_ARENA_ALIGN - 1)
        end_off = aligned_off + nb
        if end_off > self.capacity_bytes:
            self.fallback_spills += 1
            return None
        if not self._ensure_slab():
            self.fallback_spills += 1
            return None
        raw = self._buf[aligned_off:end_off]
        dst = raw.view(src.dtype).reshape(src.shape)
        cuda_mod = getattr(cp, "cuda", None)
        rt = getattr(cuda_mod, "runtime", None) if cuda_mod is not None else None
        if (
            rt is not None
            and hasattr(rt, "memcpyAsync")
            and hasattr(rt, "memcpyDeviceToDevice")
            and hasattr(cuda_mod, "get_current_stream")
        ):
            rt.memcpyAsync(
                int(dst.data.ptr),
                int(src.data.ptr),
                nb,
                rt.memcpyDeviceToDevice,
                cuda_mod.get_current_stream().ptr,
            )
        else:
            dst[...] = src
        self._arena_off = end_off
        if end_off > self.peak_bytes:
            self.peak_bytes = end_off
        self.alloc_hits += 1
        self.alloc_bytes_total += nb
        return dst

    def reset(self) -> None:
        """Reset bump pointer to 0 in O(1) without freeing or reallocating the HBM slab."""
        self._arena_off = 0

    def release(self) -> None:
        """Release the backing HBM slab when closing the engine."""
        self._buf = None
        self._arena_off = 0


@dataclass(frozen=True)
class _DiskSnap:
    """A large primal snapshot (4 MiB and up) written raw to the spill folder, read back bit for bit."""
    path: str
    shape: tuple[int, ...]
    dtype: Any


@dataclass(frozen=True)
class _PoisonedInput:
    """``prune_poison`` (a test of ``PRIMAL_READ_INDICES``): an input the table says the reverse does not read, given to
    the reverse as an array of NaN of its shape, so a reverse that reads it puts NaN in the gradient."""
    tok: _BufToken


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

    # the opt-in dead-tape and arena state, off, for an engine a caller assembles without __init__ (tests of single
    # methods do): THE BREAKAGE THIS PREVENTS: reverse_many and close read _tape_arena on such an engine and stopped
    # with AttributeError
    _tape_arena: Any = None
    dead_tape_prune: bool = False
    tape_arena_note: str = ""
    hbm_snap_hits: int = 0
    hbm_snap_bytes_total: int = 0
    host_snap_spills: int = 0
    host_snap_bytes_total: int = 0
    _dead_tape_gather_kernels: frozenset = frozenset()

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
        tangent_precision: str | None = None,
        dycore_kernels: str = "stock",
        prune_poison: bool = False,
        freeze_fct_limiter_ad: bool = False,
        dead_tape_prune: bool | None = None,
        tape_arena_gib: float | str | None = None,
        tape_compression: str | None = None,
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
        # the tangent of a binary32 engine: "f32" (each rule in binary32 apart from TANGENT_BINARY64_KERNELS) or "f64"
        # (every rule that has a binary64 form runs it and keeps the tangent buffers it writes in binary64, apart from
        # TANGENT_BINARY32_KERNELS; a rule run in binary32 reads its tangents rounded to binary32). A binary64
        # engine's tangent is binary64 throughout.
        tp = "f64" if self.precision == "f64" else str(tangent_precision or "f32")
        if tp not in PRECISIONS:
            raise ValueError(f"tangent_precision {tangent_precision!r}: one of {', '.join(PRECISIONS)}")
        self.tangent_precision = tp
        self._tl_f64_form: dict[str, bool] = {}
        self.grad_precision = resolve_grad_precision(grad_precision, precision=self.precision)
        self._grad_dtype = cp.float32 if self.grad_precision == "f32" else cp.float64
        self._grad_itemsize = 4 if self.grad_precision == "f32" else 8
        if dycore_kernels not in DYCORE_KERNELS:
            raise ValueError(f"dycore_kernels {dycore_kernels!r}: one of {', '.join(DYCORE_KERNELS)}")
        if dycore_kernels == "hoisted" and (self.precision != "f32" or self.grad_precision != "f32"
                                            or not use_fast_gather):
            # THE BREAKAGE THIS PREVENTS: the hoisted reverses are binary32 kernels that add into binary32 gradients;
            # with any other gradient type they decline every launch, so the option would run the stock reverse
            # while the run said it ran the hoisted one.
            raise ValueError("dycore_kernels 'hoisted' needs precision f32 and gradient type f32 (the hoisted "
                             f"reverses are binary32 only); this engine has precision {self.precision}, gradient "
                             f"type {self.grad_precision}" + ("" if use_fast_gather else ", and no gather reverses"))
        self.dycore_kernels = str(dycore_kernels)
        #: test of PRIMAL_READ_INDICES: each input the table leaves out reaches the reverse as NaN (hoisted, host offload)
        self.prune_poison = bool(prune_poison)
        self._hoisted = (hoisted.HoistedDycoreKernels(is_temporary=lambda a: id(a) in self._temp_arr_to_tok)
                         if self.dycore_kernels == "hoisted" else None)
        self.hoisted_hits: int = 0
        #: host offload: bytes copied to the host for the reverse, and the inputs (and bytes) the table let it skip
        self.snapshot_bytes: int = 0
        self.pruned_inputs: int = 0
        self.pruned_bytes: int = 0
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
        self.tape = None if self.offload_intermediates else StepTape(
            max_vram_bytes=max_vram_bytes, compression=tape_compression
        )
        if self.offload_intermediates:
            _note_compression_not_on_host(tape_compression)
        self._offload_ops: list[Callable[[], None]] = []
        self._keep_offload_descriptors: bool = False
        self.use_fast_gather = bool(use_fast_gather)
        self.freeze_fct_limiter_ad = bool(freeze_fct_limiter_ad)
        if self.freeze_fct_limiter_ad and not self.use_fast_gather:
            raise ValueError("freeze_fct_limiter_ad=True requires use_fast_gather=True")
        if dead_tape_prune and not self.use_fast_gather:
            # the read-index table is the gather reverses' table: the taped rules read every input (asked for by
            # argument; the environment switch leaves an engine without the gather reverses, such as the tangent's, as
            # it was)
            raise ValueError("dead_tape_prune=True requires use_fast_gather=True")
        # opt-in, experimental (WOOF_HEX_AD_DEAD_TAPE_PRUNE=1): with host offload and the gather reverses, a dynamic
        # input that fast_gather.PRIMAL_READ_INDICES says the reverse does not read keeps its identity only
        self.dead_tape_prune = resolve_dead_tape_prune(dead_tape_prune) and self.use_fast_gather
        #: kernels taped under dead_tape_prune that have no row in PRIMAL_READ_INDICES (every input kept, no saving)
        self.dead_tape_unlisted: set[str] = set()
        self._dead_tape_gather_kernels = fast_gather.gather_kernels() if self.dead_tape_prune else frozenset()
        self.max_vram_bytes = int(max_vram_bytes)
        # opt-in, experimental (WOOF_HEX_AD_TAPE_ARENA_GIB): host-offload snapshots in one card-resident arena
        arena_bytes, self.tape_arena_note = resolve_tape_arena(
            tape_arena_gib,
            max_vram_bytes=self.max_vram_bytes,
            offload_intermediates=self.offload_intermediates,
        )
        self._tape_arena: _TapeBumpArena | None = _TapeBumpArena(arena_bytes) if arena_bytes > 0 else None
        if self.offload_intermediates and (tape_arena_gib is not None or os.environ.get(TAPE_ARENA_GIB_ENV, "").strip()):
            _log.warning("compiled reverse: %s", self.tape_arena_note)
        self.hbm_snap_hits: int = 0
        self.hbm_snap_bytes_total: int = 0
        self.host_snap_spills: int = 0
        self.host_snap_bytes_total: int = 0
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
        # set only while a TANGENT_BINARY64_OUTPUT_KERNELS launch stores its output tangents
        self._tl_store64: bool = False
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
        #: a step reversed in parts, each recorded by a forward of its own (step_parts); None: the step in one
        self.parts: StepParts | None = None
        self._parts_from: tuple[int, dict[int, int]] = (1, {})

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
        if self.parts is not None and self.active:
            self.parts.touched(bid)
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
        if self.parts is not None and not self.parts.keeping():   # another part's: its size, or nothing
            self.parts.keeps(tok.bid, tok.elem_off, tok.shape, tok.strides, int(arr.nbytes))
            return tok
        # Cache immutable snapshots by bid; invalidated whenever a kernel writes to tok.bid
        cached = self._host_val_by_bid.get(tok.bid)
        if isinstance(cached, _HbmSnap):
            if tok == cached.token:
                return cached
            if cached.flat_root and tok.dtype == cached.token.dtype and tok.size and arr.flags.c_contiguous:
                offset = tok.elem_off * arr.itemsize
                if 0 <= offset and offset + arr.nbytes <= cached.arr.nbytes:
                    raw_u8 = cached.arr.view(cp.uint8).ravel()[offset: offset + arr.nbytes]
                    return _HbmSnap(raw_u8.view(tok.dtype).reshape(tok.shape), tok.shape, tok, False)
        elif cached is not None and tok.elem_off == 0 and tok.shape == cached.shape:
            return cached
        nb = int(arr.nbytes)
        if self._tape_arena is not None:   # opt-in card arena (WOOF_HEX_AD_TAPE_ARENA_GIB); full: the host as before
            arena_copy = self._tape_arena.alloc_copy(arr)
            if arena_copy is not None:
                full_root = tok.elem_off == 0 and tok.size == tok.root_size and arr.flags.c_contiguous
                hval = _HbmSnap(arena_copy, tok.shape, tok, full_root)
                self.hbm_snap_hits += 1
                self.hbm_snap_bytes_total += nb
                if cached is None or full_root:
                    self._host_val_by_bid[tok.bid] = hval
                return hval
        snap = cp.asnumpy(arr)
        self.snapshot_bytes += int(snap.nbytes)
        self.host_snap_spills += 1
        self.host_snap_bytes_total += nb
        val: Any = snap
        if self._offload_dir is not None and snap.nbytes >= 4 * 1024 * 1024:
            self._spill_seq += 1
            path = os.path.join(self._offload_dir, f"s{self._spill_seq:06d}.bin")
            np.ascontiguousarray(snap).tofile(path)
            val = _DiskSnap(path=path, shape=tuple(snap.shape), dtype=snap.dtype)
        if tok.elem_off == 0 and tok.size == tok.root_size:
            self._host_val_by_bid[tok.bid] = val
        return val

    def keep_on_card(self, nbytes: int) -> None:
        """Host offload: what the reverse reads stays on the card up to ``nbytes``, the rest goes to the host as before."""
        if self.offload_intermediates and self._tape_arena is None and nbytes > 0:
            self._tape_arena = _TapeBumpArena(nbytes)

    def begin_parts(self) -> None:
        """Host offload: the step that follows is reversed in parts (step_parts). Called once the arrays that never
        change are marked; :meth:`rewind` then goes before every forward of the step."""
        self._parts_from = (self._next_bid, dict(self._live_ptr_to_bid))
        self.parts = StepParts(self._next_bid)

    def rewind(self, part: tuple[int, int] | None, measured: list | None = None) -> None:
        """Back to where the step's forward starts, keeping the gradients: its buffers are numbered again from the
        same number, so each has the number it had in the forward before."""
        for f in self._finalizers:
            f.detach()
        self._finalizers.clear()
        self._next_bid, live = self._parts_from[0], self._parts_from[1]
        self._live_ptr_to_bid = dict(live)
        self._protected_grad_roots.clear()
        self._written_ptrs.clear()
        self._last_2d_written.clear()
        self._host_val_by_bid.clear()
        self._temp_arr_to_tok.clear()
        self._kept_on_card.clear()
        self._offload_ops.clear()
        if self._tape_arena is not None:
            self._tape_arena.reset()
        self.parts.start(part, measured)

    def _elsewhere(self) -> bool:
        """Whether the launch being recorded belongs to another part of the step than the one kept now."""
        return self.parts is not None and not self.parts.keeping()

    def _wrote(self, bid: int) -> None:
        self._host_val_by_bid.pop(bid, None)
        if self.parts is not None:
            self.parts.wrote(bid)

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
                self.tape.register_buffer(rptr, int(root.nbytes), int(root.dtype.itemsize), "", dtype=root.dtype)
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
        wide = self.precision == "f64" or (create and self._tl_store64)
        if t_flat is None or (wide and t_flat.dtype != cp.float64):
            if t_flat is None and not create:
                return None
            # a binary64 output buffer (TANGENT_BINARY64_OUTPUT_KERNELS) widens the root's tangent, keeping its words
            new = cp.zeros(root.size, dtype=cp.float64 if wide else cp.float32)
            if t_flat is not None:
                new[...] = t_flat
            t_flat = new
            self._tl_by_root[rptr] = t_flat
            self._finalizers.append(weakref.finalize(root, self._evict_tl, rptr, id(t_flat)))
        itemsize = arr.dtype.itemsize
        byte_off = int(arr.data.ptr) - rptr
        elem_off = byte_off // itemsize
        t_item = t_flat.dtype.itemsize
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
            if self.parts is None or self.parts.takes(name):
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
                self._wrote(dst_tok.bid)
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
                self._wrote(tok.bid)
                km_cpu = None if self._elsewhere() else cp.asnumpy(keep_mask)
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

    def _tl_rule_wide(self, kname: str, entry) -> bool:
        """True when this launch's tangent rule runs in binary64 (see tangent_precision)."""
        if self.precision == "f64" or kname in TANGENT_BINARY64_KERNELS:
            return True
        if self.tangent_precision != "f64" or kname in TANGENT_BINARY32_KERNELS:
            return False
        has = self._tl_f64_form.get(kname)
        if has is None:
            try:
                has = "precision" in inspect.signature(entry.jvp).parameters
            except (TypeError, ValueError):
                has = False
            self._tl_f64_form[kname] = has
        return has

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
            wide = self._tl_rule_wide(kname, entry)
            for ii in entry.active_in_indices:
                if ii < len(kargs_list) and isinstance(kargs_list[ii], cp.ndarray):
                    tv = self.tl_view(kargs_list[ii], create=False)
                    if tv is not None:
                        # a binary32 rule reads a binary64 tangent buffer rounded to binary32
                        tangents_dev[ii] = tv if (wide or tv.dtype == cp.float32) else tv.astype(cp.float32)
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
                if wide:
                    extra["precision"] = "f64"
                d_outs = entry.jvp(inputs_dev, tangents_dev, meta, **extra)
            if branch_outs is None:
                res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
            self._tl_store64 = kname in TANGENT_BINARY64_OUTPUT_KERNELS or (wide and self.tangent_precision == "f64")
            try:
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
            finally:
                self._tl_store64 = False
            for ii, ptrs, shape, table in out_tables:
                stacked = d_outs.get(ii)
                for s, p in enumerate(ptrs):
                    self._set_row_tl(p, shape, None if stacked is None else stacked[s], table)
            self.recorded_kernels.append(kname)
            return res
        finally:
            self._in_hook = False

    # dycore_kernels "hoisted" (opt-in). An engine subclass with its own host-offload recording takes the option with
    # three calls: ``reads = self._primal_reads(kname)``; for a dynamic input whose index is not in ``reads`` (when
    # ``reads`` is not None) it saves ``self._pruned_input(a, tok)`` instead of a host snapshot, and turns a saved
    # ``_PoisonedInput`` back into ``self._poisoned_array(sa)`` in the reverse; and in the reverse it calls
    # ``self._hoisted_bwd(...)`` before ``fast_gather.dispatch_fast_gather_bwd``. With the option off all three are
    # inert (None, never reached, False).
    def _primal_reads(self, kname: str, kargs_list: Sequence[Any] = ()) -> frozenset[int] | None:
        """The inputs of ``kname`` whose values its reverse reads (None: keep every input as before). The hoisted
        table under dycore_kernels "hoisted"; the gather table under dead_tape_prune (opt-in) for the rest."""
        if self._hoisted is not None:
            reads = hoisted.PRIMAL_READ_INDICES.get(kname)
            if reads is not None or not self.dead_tape_prune:
                return reads
        if not (self.dead_tape_prune and self.use_fast_gather):
            return None
        reads = fast_gather.resolve_primal_read_indices(kname, kargs_list,
                                                        freeze_fct_limiter_ad=self.freeze_fct_limiter_ad)
        if reads is None:
            if kname in self._dead_tape_gather_kernels and kname not in fast_gather.GATHER_OFF:
                # THE BREAKAGE THIS PREVENTS: a gather reverse with no row would keep every input without a word, so
                # a run asked to prune could run as slow as the default; it stops here with the kernel's name
                raise RuntimeError(f"{DEAD_TAPE_PRUNE_ENV}=1: kernel {kname!r} has a gather reverse and no row in "
                                   f"PRIMAL_READ_INDICES; its reverse's primal reads must be listed first")
            if kname not in self.dead_tape_unlisted:
                # a kernel with no gather reverse (a taped or model rule reads every input): kept whole, said once and
                # listed in the run's info as dead_tape_unlisted_kernels
                self.dead_tape_unlisted.add(kname)
                _log.warning("compiled reverse, dead-tape pruning: %s has no gather reverse; every input of it is "
                             "kept", kname)
        return reads

    def _pruned_input(self, a: cp.ndarray, tok: _BufToken) -> Any:
        """What host offload saves for an input the reverse does not read: its identity (or, under ``prune_poison``,
        a marker that becomes an array of NaN in the reverse)."""
        self.pruned_inputs += 1
        self.pruned_bytes += int(a.nbytes)
        return _PoisonedInput(tok) if self.prune_poison else tok

    def _poisoned_array(self, sa: _PoisonedInput) -> cp.ndarray:
        tmp = cp.full(sa.tok.shape, np.nan, dtype=sa.tok.dtype)
        self._temp_arr_to_tok[id(tmp)] = sa.tok
        return tmp

    def _hoisted_bwd(self, kname: str, rev_args: list, cots: dict[int, cp.ndarray], t_k0: float) -> bool:
        """The hoisted reverse of one recorded launch (dycore_kernels "hoisted"); False to run the gather reverse."""
        if self._hoisted is None or not self._hoisted.dispatch(kname, rev_args, cots, self.add_grad, self.grad_view,
                                                               grad_dtype=self._grad_dtype):
            return False
        self.hoisted_hits += 1
        if self.profile_kernels:
            cp.cuda.Stream.null.synchronize()
            self.kernel_bwd_ms[f"hoist::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
            self.kernel_bwd_calls[f"hoist::{kname}"] += 1
        return True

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

                out_idxs = list(entry.active_out_indices)
                out_set = set(out_idxs)
                toks: dict[int, _BufToken] = {}
                saved_args: list[Any] = []
                reads = self._primal_reads(kname, kargs_list)
                # Keep identities for the gradient store and values for the reverse rule. Even a linear gather
                # can inspect the device of an input or an output before accumulating into its gradient view.
                for i, a in enumerate(kargs_list):
                    if isinstance(a, cp.ndarray):
                        tk = self._tok(a)
                        toks[i] = tk
                        is_dynamic = (tk.bid in self._written_ptrs) or (tk.bid in self._protected_grad_roots)
                        if tk.bid in self._static_bids:
                            saved_args.append(a)
                        elif not self.offload_inputs and not is_dynamic and i not in out_set:
                            saved_args.append(a)
                            self._kept_on_card[tk.bid] = int(_root_array(a).nbytes)
                        elif reads is not None and i not in reads:
                            saved_args.append(self._pruned_input(a, tk))
                        else:
                            saved_args.append(self._capture_host_snapshot(a, tk))
                    else:
                        saved_args.append(a)
                elsewhere = self._elsewhere()
                ptr_rows_off = {} if elsewhere else self._pointer_table_rows(kname, kargs_list)
                out_rows_off = [] if elsewhere else [
                    (ii, ptrs, shape) for ii, ptrs, shape, _t in self._pointer_out_tables_of(kname, kargs_list)]

                res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
                for oi in out_idxs:
                    if oi in toks:
                        tk = toks[oi]
                        self._written_ptrs.add(tk.bid)
                        self._wrote(tk.bid)
                        if len(tk.shape) == 2:
                            self._last_2d_written[tk.shape] = tk

                skip_branch_off = (
                    self.dead_tape_prune
                    and self.freeze_fct_limiter_ad
                    and (kname in fast_gather.FROZEN_FCT_SKIP_BRANCH_OUTS)
                )
                branch_outs_off = None if skip_branch_off else _FWD_BRANCH_OUT_INDICES.get(kname)
                fwd_out_snaps_off: dict[int, Any] = {}
                if branch_outs_off is not None:   # the forward's float outputs, for the branches of the reverse
                    for oi in branch_outs_off:
                        if oi in toks:
                            fwd_out_snaps_off[oi] = self._capture_host_snapshot(kargs_list[oi], toks[oi])

                meta = self._build_meta(grid, block, kargs_list, kwargs)
                if not elsewhere:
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
                            if isinstance(sa, _HbmSnap):
                                tmp = sa.arr
                                self._temp_arr_to_tok[id(tmp)] = toks[i]
                                rev_args.append(tmp)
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
                            elif isinstance(sa, _PoisonedInput):
                                tmp = self._poisoned_array(sa)
                                tmp_refs.append(tmp)
                                rev_args.append(tmp)
                            else:
                                rev_args.append(sa)
                        ptr_rows_dev = {}
                        for ii, (vals, targets) in ptr_rows_off.items():
                            stacked = cp.asarray(vals)
                            rev_args[ii] = stacked
                            rows = []
                            for s, tok in enumerate(targets):
                                row = None
                                if tok is not None:
                                    row = stacked[s]
                                    self._temp_arr_to_tok[id(row)] = tok
                                rows.append(row)
                            ptr_rows_dev[ii] = (stacked, rows)
                        if fwd_out_snaps_off:
                            fwd_outs_dev = {}
                            for oi, fsa in fwd_out_snaps_off.items():
                                if isinstance(fsa, _HbmSnap):
                                    fwd_outs_dev[oi] = fsa.arr
                                    continue
                                elif isinstance(fsa, _DiskSnap):
                                    ftmp = cp.asarray(np.fromfile(fsa.path, dtype=fsa.dtype).reshape(fsa.shape))
                                elif isinstance(fsa, np.ndarray):
                                    ftmp = cp.asarray(fsa)
                                else:
                                    ftmp = fsa
                                tmp_refs.append(ftmp)
                                fwd_outs_dev[oi] = ftmp
                        pruned_at = [i for i, sa in enumerate(saved_args) if isinstance(sa, _BufToken)]
                        try:
                            if self._hoisted_bwd(kname, rev_args, cots, t_k0):
                                return
                            gathered = self.use_fast_gather and fast_gather.dispatch_fast_gather_bwd(
                                kname, rev_args, cots, self.add_grad, self.grad_view, fwd_outputs=fwd_outs_dev, mesh_cache=self.mesh_cache, grad_dtype=self._grad_dtype, ptr_rows=ptr_rows_dev, primal_precision=self.precision, assume_geometry_static=True, freeze_fct_limiter_ad=self.freeze_fct_limiter_ad,
                            )
                        except (TypeError, ValueError, AttributeError) as exc:
                            if not pruned_at:
                                raise
                            # THE BREAKAGE THIS PREVENTS: a read-index row that leaves out an input its reverse reads
                            # hands the reverse an identity token where a value belongs; name the row, not just the type
                            raise RuntimeError(
                                f"{kname}: its reverse read a primal input the read-index table said it does not "
                                f"read (inputs kept as identity only: {pruned_at}); PRIMAL_READ_INDICES is "
                                f"incomplete for this kernel") from exc
                        if gathered:
                            self.fast_gather_hits += 1
                            if self.profile_kernels:
                                cp.cuda.Stream.null.synchronize()
                                self.kernel_bwd_ms[f"fast::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                                self.kernel_bwd_calls[f"fast::{kname}"] += 1
                            return
                        self.wengert_hits += 1
                        inputs_dev = {i: a for i, a in enumerate(rev_args) if isinstance(a, cp.ndarray)}
                        missing = [i for i in entry.active_in_indices if i < len(rev_args) and i not in inputs_dev
                                   and i in toks]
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
            needs_snap: list[tuple[int, int, Any]] = []
            snapped_ptrs: set[int] = set()
            for oi in out_idxs:
                if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray):
                    a = kargs_list[oi]
                    ptr = int(a.data.ptr)
                    rptr = int(_root_array(a).data.ptr)
                    if ptr not in snapped_ptrs and a.nbytes > 0:
                        if (oi in in_set) or (rptr in self._root_by_ptr) or (rptr in self._protected_grad_roots):
                            snapped_ptrs.add(ptr)
                            needs_snap.append((ptr, int(a.nbytes), a.dtype))

            for a in kargs_list:
                if isinstance(a, cp.ndarray):
                    self.pin(a)

            allow_compress = not kname.startswith(_LOSSLESS_TAPE_KERNEL_PREFIXES)
            sids = [
                self.tape.snapshot_before_write(ptr, nb, dtype=dt, compress=allow_compress)
                for ptr, nb, dt in needs_snap
            ]

            ptr_rows = self._pointer_table_rows(kname, kargs_list)
            out_rows = [(ii, ptrs, shape) for ii, ptrs, shape, _t in self._pointer_out_tables_of(kname, kargs_list)]

            # Launch the EXACT unmodified upstream CUDA kernel (0 B forward diff!)
            res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
            for oi in out_idxs:
                if oi < len(kargs_list) and isinstance(kargs_list[oi], cp.ndarray):
                    self._written_ptrs.add(int(kargs_list[oi].data.ptr))
                    if kargs_list[oi].ndim == 2:
                        self._last_2d_written[kargs_list[oi].shape] = kargs_list[oi]

            skip_branch = (
                self.dead_tape_prune
                and self.freeze_fct_limiter_ad
                and (kname in fast_gather.FROZEN_FCT_SKIP_BRANCH_OUTS)
            )
            branch_outs = None if skip_branch else _FWD_BRANCH_OUT_INDICES.get(kname)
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
                if self._hoisted_bwd(kname, kargs_list, cots, t_k0):
                    return
                if self.use_fast_gather and fast_gather.dispatch_fast_gather_bwd(
                        kname, kargs_list, cots, self.add_grad, self.grad_view, fwd_outputs=fwd_out_snaps, mesh_cache=self.mesh_cache, grad_dtype=self._grad_dtype, ptr_rows=ptr_rows, primal_precision=self.precision, assume_geometry_static=True, freeze_fct_limiter_ad=self.freeze_fct_limiter_ad):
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
            while self._offload_ops:
                self._offload_ops.pop()()
            if self._tape_arena is not None and not self._keep_offload_descriptors:
                self._tape_arena.reset()
        else:
            self.tape.reverse_all()

    def reset_step(self) -> None:
        """Reset per-step tape state in O(1), preserving registry, mesh cache, and pre-allocated HBM arena."""
        if self.active or self.tl_active or self._offload_ops:
            raise RuntimeError("reset_step requires a completed reverse sweep")
        if self.tape is not None:
            self.tape.reset()
        if self._tape_arena is not None:
            self._tape_arena.reset()
        for f in self._finalizers:
            f.detach()
        self._finalizers.clear()
        self._keepalive.clear()
        self._root_by_ptr.clear()
        self._grad_by_root.clear()
        self._tl_by_root.clear()
        self._protected_grad_roots.clear()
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
        self._next_bid = 1
        self.recorded_kernels.clear()
        self.unhandled_kernels.clear()
        self.kernel_bwd_ms.clear()
        self.kernel_bwd_calls.clear()
        self.fast_gather_hits = 0
        self.wengert_hits = 0
        self.hbm_snap_hits = 0
        self.hbm_snap_bytes_total = 0
        self.host_snap_spills = 0
        self.host_snap_bytes_total = 0
        self.unfollowed_pointer_tables.clear()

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
                if self._tape_arena is not None:
                    self._tape_arena.reset()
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
        if self._tape_arena is not None:
            self._tape_arena.release()
            self._tape_arena = None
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
        self.parts = None
        if self._hoisted is not None:
            self._hoisted.close()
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
    dycore_kernels: str = "stock",
    prune_poison: bool = False,
    freeze_fct_limiter_ad: bool = False,
    dead_tape_prune: bool | None = None,
    tape_arena_gib: float | str | None = None,
    tape_compression: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Single-tape uncheckpointed multi-step reverse for woof hex dycore (also 1-step AD).

    ``dycore_kernels="hoisted"`` (EXPERIMENTAL, opt-in; needs precision and grad_precision f32) runs the hoisted
    binary32 reverses of ``kernels/mpas_v841_hoisted``; ``prune_poison`` is its table's test (see the engine)."""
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
        dycore_kernels=dycore_kernels,
        prune_poison=prune_poison,
        freeze_fct_limiter_ad=freeze_fct_limiter_ad,
        dead_tape_prune=dead_tape_prune,
        tape_arena_gib=tape_arena_gib,
        tape_compression=tape_compression,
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
    if eng.tape is not None and eng.tape.compression != "none":   # opt-in; the default's info is unchanged
        info.update({"tape_compression": eng.tape.compression,
                     "tape_raw_bytes": int(eng.tape.raw_bytes_captured),
                     "tape_stored_bytes": int(eng.tape.stored_bytes_captured),
                     "tape_compression_ratio": round(eng.tape.compression_ratio, 4),
                     "tape_snapshots_compressed": int(eng.tape.n_snapshots_compressed),
                     "tape_snapshots_lossless": int(eng.tape.n_snapshots_lossless)})
    if eng.dead_tape_prune or eng._tape_arena is not None:   # opt-in; the default's info is unchanged
        info.update({"dead_tape_prune": eng.dead_tape_prune,
                     "dead_tape_unlisted_kernels": sorted(eng.dead_tape_unlisted),
                     "snapshot_bytes": eng.snapshot_bytes, "pruned_inputs": eng.pruned_inputs,
                     "pruned_bytes": eng.pruned_bytes,
                     "hbm_snap_hits": eng.hbm_snap_hits, "hbm_snap_bytes_total": eng.hbm_snap_bytes_total,
                     "host_snap_spills": eng.host_snap_spills, "host_snap_bytes_total": eng.host_snap_bytes_total,
                     "tape_arena_note": eng.tape_arena_note,
                     "tape_arena_capacity_bytes": eng._tape_arena.capacity_bytes if eng._tape_arena else 0,
                     "tape_arena_peak_bytes": eng._tape_arena.peak_bytes if eng._tape_arena else 0,
                     "tape_arena_fallback_spills": eng._tape_arena.fallback_spills if eng._tape_arena else 0})
    if eng.dycore_kernels != "stock":   # the default's info is unchanged
        info.update({"dycore_kernels": eng.dycore_kernels, "hoisted_hits": eng.hoisted_hits,
                     "hoisted_hits_by_kernel": dict(sorted(eng._hoisted.hits.items())),
                     "snapshot_bytes": eng.snapshot_bytes, "pruned_inputs": eng.pruned_inputs,
                     "pruned_bytes": eng.pruned_bytes})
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
    dycore_kernels: str = "stock",
    freeze_fct_limiter_ad: bool = False,
    dead_tape_prune: bool | None = None,
    tape_arena_gib: float | str | None = None,
    tape_compression: str | None = None,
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
    total_hoisted = 0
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
            dycore_kernels=dycore_kernels,
            freeze_fct_limiter_ad=freeze_fct_limiter_ad,
            dead_tape_prune=dead_tape_prune,
            tape_arena_gib=tape_arena_gib,
            tape_compression=tape_compression,
        )
        total_hoisted += info_s.get("hoisted_hits", 0)
        total_fast += info_s["fast_gather_hits"]
        total_wengert += info_s["wengert_hits"]
        unhandled.extend(info_s["unhandled_kernels"])
        n_nan += info_s["n_nan"]
        cur_cot = g_step

    t_bwd = time.perf_counter() - t1
    extra = {"dycore_kernels": dycore_kernels, "hoisted_hits": total_hoisted} if dycore_kernels != "stock" else {}
    return cur_cot, {
        **extra,
        "n_steps": n_steps,
        "t_fwd_ms": round(t_fwd * 1000.0, 2),
        "t_bwd_ms": round(t_bwd * 1000.0, 2),
        "fast_gather_hits": total_fast,
        "wengert_hits": total_wengert,
        "unhandled_kernels": unhandled,
        "n_nan": n_nan,
    }
