"""Opt-in fast regional v8.4.1 runtime hooks (activated ONLY when ``GPUWM_FWD_SPEED=1``).

Kept outside ``REGIONAL_KERNEL_SOURCES`` and ``woof/hex/mpasphys/`` so the frozen
regional kernel-set digest (``d132d620``), ``SELF_MANAGED_GARBAGE_MODULES``, and
the graph-identity gate remain 100% byte-unchanged when ``GPUWM_FWD_SPEED`` is off.
"""
from __future__ import annotations

import os
import threading
import types
from typing import Any

import numpy as np

from .cuda_regional_forecast_v841 import N_RELAX_ZONE, scalar_pull_times
from .limited_rings import pull_kernel
from .turbo_controls import fast_dycore_enabled, fast_part_expected, fast_part_taken, fwd_speed_enabled

MODULE_KEY = "hexcore.cuda_regional_forecast_fast_v841"

_RING_COPY_SOURCE = r"""
extern "C" __global__ void regional_ring_gather_f32(
    const int ntracers, const int nlev, const int ncells, const int nsup,
    const long long * __restrict__ support_idx,
    const float * __restrict__ src,
    float * __restrict__ dst)
{
    const long long total = (long long)ntracers * (long long)nlev * (long long)nsup;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int j = (int)(idx % nsup);
    const long long rem = idx / nsup;
    const int k = (int)(rem % nlev);
    const int s = (int)(rem / nlev);
    const long long g = support_idx[j];
    dst[idx] = src[((long long)s * nlev + k) * ncells + g];
}

extern "C" __global__ void regional_ring_scatter_f32(
    const int ntracers, const int nlev, const int ncells, const int nsup, const int nnudged,
    const long long * __restrict__ nudged_global,
    const long long * __restrict__ nudged_local,
    const float * __restrict__ src,
    float * __restrict__ dst)
{
    const long long total = (long long)ntracers * (long long)nlev * (long long)nnudged;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int j = (int)(idx % nnudged);
    const long long rem = idx / nnudged;
    const int k = (int)(rem % nlev);
    const int s = (int)(rem / nlev);
    const long long g = nudged_global[j];
    const long long l = nudged_local[j];
    dst[((long long)s * nlev + k) * ncells + g] = src[((long long)s * nlev + k) * nsup + l];
}
"""

_FAST_SKIP_SCRUB_MODULES: frozenset[str] = frozenset(
    {
        "hexcore.cuda_solve_region_fast_v841",
        "hexcore.cuda_regional_forecast_fast_v841",
        "hexcore.cuda_acoustic_fast_v841.v4",
        "hexcore.cuda_acoustic_fast_v841.v5",
        "hexcore.cuda_acoustic_fast_v841.v6",
        "hexcore.cuda_acoustic_fast_v841.fused_col.v1",
        "hexcore.cuda_acoustic_fast_v841.l59_split.v2",
        "hexcore.cuda_acoustic_fast_v841.coeffs.v1",
        "hexcore.cuda_dycore_fast_v841.v4",
        "hexcore.cuda_dycore_fast_v841.v5",
        "hexcore.cuda_dycore_fast_v841.v6",
        "hexcore.cuda_dycore_fast_v841.wind_fp32.v1",
        "hexcore.cuda_transport_fast_v841.v2",
        "hexcore.cuda_transport_fast_v841.target.v1",
    }
)

_AUDITED_HYB8_PREFIXES: tuple[str, ...] = (
    "hexcore.cuda_transport_fast_v841.hyb4.nt",
    "hexcore.cuda_transport_fast_v841.hyb8.rk12.nt",
    "hexcore.cuda_transport_fast_v841.hyb8.fct.nt",
    "hexcore.cuda_transport_fast_v841.hyb8.fct_split.nt",
)


def _is_audited_hyb8_module(module_key: str) -> bool:
    for prefix in _AUDITED_HYB8_PREFIXES:
        if module_key.startswith(prefix):
            tail = module_key[len(prefix):]
            return tail.isdigit() and 1 <= int(tail) <= 16
    return False


_SCRUB_REQUIRED_FAST_KERNELS: frozenset[str] = frozenset(
    {
        # rho_edge_fast_v841 averages two unit-density garbage cells -> 1.0 instead of edge pool 0.0.
        "rho_edge_fast_v841",
        # recover_cells_fast_v841 divides 1.0 by 1.0 in the garbage cell; the theta_m pool holds 0.0 there, and the
        # theta fluxes of the two specified-zone rows read it into the heating rate Grell-Freitas and Tiedtke take. A plain run
        # zeroes that rate in rings 1-7 first; WOOF_HEX_MPAS_LB1=0 and exact mode with fast numerics do not.
        "recover_cells_fast_v841",
    }
)


def _should_skip_fast_scrub(module_key: Any, kernel_name: str | None = None) -> bool:
    if not (fwd_speed_enabled() and fast_dycore_enabled()):
        return False
    if kernel_name is not None and kernel_name in _SCRUB_REQUIRED_FAST_KERNELS:
        return False
    s = str(module_key)
    return s in _FAST_SKIP_SCRUB_MODULES or _is_audited_hyb8_module(s)


def _get_ring_kernels(reg: Any) -> tuple[Any, Any] | None:
    cache = getattr(getattr(reg, "kernels", None), "cache", None)
    if cache is None or not hasattr(cache, "raw_kernel"):
        return None
    pair = getattr(cache, "_fast_ring_copy_kernels", None)
    if pair is None:
        kg = cache.raw_kernel("regional_ring_gather_f32", _RING_COPY_SOURCE, module_key=MODULE_KEY)
        ks = cache.raw_kernel("regional_ring_scatter_f32", _RING_COPY_SOURCE, module_key=MODULE_KEY)
        pair = (kg, ks)
        cache._fast_ring_copy_kernels = pair
    return pair


#: Per-thread default stream handle (cudaStreamPerThread): one value names a different stream in every host thread.
_PER_THREAD_STREAM = 2
#: Scratch buffers kept per owner and attribute: one per (stream, shape, dtype), oldest dropped beyond this.
_SCRATCH_SLOTS = 4


def _stream_token(cp: Any) -> tuple[int, int]:
    """The current stream, with the host thread added for the per-thread default stream (one handle, many streams)."""
    cuda = getattr(cp, "cuda", None)
    get_stream = getattr(cuda, "get_current_stream", None)
    if callable(get_stream):
        try:
            ptr = int(get_stream().ptr)
        except Exception:
            return (0, 0)
        return (ptr, threading.get_ident() if ptr == _PER_THREAD_STREAM else 0)
    return (0, 0)


def _stream_capturing(cp: Any) -> bool:
    try:
        return bool(cp.cuda.get_current_stream().is_capturing())
    except Exception:
        return False


def _is_c_contiguous_array(arr: Any, *, dtype: Any, ndim: int) -> bool:
    if getattr(arr, "ndim", None) != ndim:
        return False
    if getattr(arr, "dtype", None) != np.dtype(dtype):
        return False
    flags = getattr(arr, "flags", None)
    return bool(flags is not None and getattr(flags, "c_contiguous", False))


def _can_use_ring_raw_kernels(scalars: Any, plan: dict[str, Any], nnudged: int) -> bool:
    if not _is_c_contiguous_array(scalars, dtype=np.float32, ndim=3):
        return False
    if not _is_c_contiguous_array(plan.get("support"), dtype=np.int64, ndim=1):
        return False
    if nnudged > 0:
        if not _is_c_contiguous_array(plan.get("nudged_global"), dtype=np.int64, ndim=1):
            return False
        if not _is_c_contiguous_array(plan.get("nudged_local64"), dtype=np.int64, ndim=1):
            return False
    return True


def _scratch_slot(owner: Any, attr: str, cp: Any, shape: tuple[int, ...], dtype: Any, make: Any) -> Any:
    """One uninitialized scratch buffer per (stream, shape, dtype) on ``owner.attr``, at most ``_SCRATCH_SLOTS``.

    Keyed by shape, so a run that alternates two shapes on one stream reuses two buffers instead of allocating
    (and keeping) a new one at every change; the oldest slot is dropped when a fifth key arrives. The scalar
    boundary stage runs outside stream capture, so a dropped buffer is referenced by no captured graph; if a
    capture is ever active here, the dropped buffer is kept alive on the owner instead (bounded by the slots).
    """
    key = (_stream_token(cp), tuple(int(n) for n in shape), np.dtype(dtype))
    store = getattr(owner, attr, None)
    if not isinstance(store, dict):
        store = {}
        setattr(owner, attr, store)
    buf = store.get(key)
    if buf is None:
        while len(store) >= _SCRATCH_SLOTS:
            dropped = store.pop(next(iter(store)))
            if _stream_capturing(cp):
                kept = getattr(owner, "_fast_capture_kept_scratch", None)
                if not isinstance(kept, list):
                    kept = []
                    owner._fast_capture_kept_scratch = kept
                kept.append(dropped)
                del kept[:-_SCRATCH_SLOTS]
        buf = make()
        store[key] = buf
    return buf


def _reuse_buffer(owner: Any, attr: str, cp: Any, template: Any) -> Any:
    """Reuse a stream+shape-scoped uninitialized buffer matching ``template.shape`` and ``template.dtype``."""
    return _scratch_slot(owner, attr, cp, tuple(template.shape), template.dtype, lambda: cp.empty_like(template))


def _reuse_shaped_buffer(owner: Any, attr: str, cp: Any, shape: tuple[int, ...], dtype: Any) -> Any:
    return _scratch_slot(owner, attr, cp, tuple(shape), dtype, lambda: cp.empty(shape, dtype=dtype))


def _bdy_adjust_scalars_fast(self: Any, scalars: Any, rk_step: int) -> None:
    """Fast scalar boundary stage reusing a stream-scoped uninitialized ``updates`` buffer when ``GPUWM_FWD_SPEED=1``."""
    dt_rk, at = scalar_pull_times(self, rk_step)
    if self._ring_scalars_on() and hasattr(self.driving, "state_at_support"):
        driving, support = self.driving.state_at_support("scalars", self.clock, at)
        if support is not None:
            self._bdy_adjust_scalars_ring(scalars, driving, dt_rk)
            return
        del driving, support
    driving = self.driving.state_at("scalars", self.clock, at)
    masks = self.masks
    mesh = self.atmosphere.mesh
    ntracers = self._driven_tracer_count(scalars)
    ncells = int(scalars.shape[-1])
    nedges = int(mesh.n_edges)
    ten_dt = np.float32(np.float32(10.0) * np.float32(self.outer_dt))
    if fwd_speed_enabled():
        updates = _reuse_buffer(self, "_fast_scalar_updates", self.cp, scalars)
    else:
        updates = self.cp.zeros_like(scalars)
    self.kernels.launch(
        pull_kernel(),
        max(ntracers * self.nlev * (masks.n_relax_cells + masks.n_spec_cells), 1),
        (
            np.int32(ntracers), np.int32(self.nlev), np.int32(ncells),
            np.int32(nedges), np.int32(mesh.max_edges),
            np.int32(masks.n_relax_cells), np.int32(masks.n_spec_cells),
            ten_dt, np.float32(dt_rk), np.float32(N_RELAX_ZONE),
            masks.relax_cells, masks.spec_cells, masks.bdy_mask_cell,
            self.mesh_scaling_cell, mesh.n_edges_on_cell,
            mesh.edges_on_cell, mesh.cells_on_edge,
            mesh.edge_sign_on_cell, mesh.dv_edge,
            self.context.inv_dc_edge, scalars, driving, updates,
        ),
    )
    self.kernels.launch(
        "regional_bdy_adjust_scalars_copyback_v841",
        max(ntracers * self.nlev * masks.n_nudged_cells, 1),
        (
            np.int32(ntracers), np.int32(self.nlev), np.int32(ncells),
            np.int32(masks.n_nudged_cells), masks.nudged_cells,
            updates, scalars,
        ),
    )


def _bdy_adjust_scalars_ring_fast(self: Any, scalars: Any, driving: Any, dt_rk: Any) -> None:
    """Fast compact-ring scalar boundary stage with layout-validated direct CUDA gather/scatter when ``GPUWM_FWD_SPEED=1``."""
    cp = self.cp
    masks = self.masks
    mesh = self.atmosphere.mesh
    ntracers = self._driven_tracer_count(scalars)
    ncells = int(scalars.shape[-1])
    plan = self._ring_plan(ncells)
    nsup = plan["nsupport"]
    if int(driving.shape[-1]) != nsup or int(driving.shape[0]) < ntracers:
        raise RuntimeError(
            f"compact driving scalars {tuple(driving.shape)} do not match {ntracers} tracers on {nsup} cells"
        )
    ten_dt = np.float32(np.float32(10.0) * np.float32(self.outer_dt))
    fast_on = fwd_speed_enabled()
    ring_kernels = _get_ring_kernels(self) if fast_on else None
    use_raw = (
        ring_kernels is not None
        and _can_use_ring_raw_kernels(scalars, plan, int(masks.n_nudged_cells))
    )
    if use_raw:
        k_gather, k_scatter = ring_kernels
        fast_part_taken("the boundary ring copy kernels")
        target_shape = (ntracers, int(self.nlev), int(nsup))
        local = _reuse_shaped_buffer(self, "_fast_ring_local", cp, target_shape, scalars.dtype)
        updates = _reuse_buffer(self, "_fast_ring_updates", cp, local)
        total_g = ntracers * int(self.nlev) * int(nsup)
        if total_g > 0:
            k_gather(((total_g + 255) // 256,), (256,), (
                np.int32(ntracers), np.int32(self.nlev), np.int32(ncells), np.int32(nsup),
                plan["support"], scalars, local,
            ))
    else:
        local = cp.ascontiguousarray(scalars[:ntracers, :, plan["support"]])
        if fast_on:
            from .turbo_controls import fast_part_not_taken
            fast_part_not_taken("the boundary ring copy kernels", "this run has no kernel cache" if ring_kernels is None
                                else "the scalar or ring arrays are not contiguous float32/int64")
            updates = _reuse_buffer(self, "_fast_ring_updates", cp, local)
        else:
            updates = cp.zeros_like(local)
        k_scatter = None
    self.kernels.launch(
        pull_kernel(),
        max(ntracers * self.nlev * (masks.n_relax_cells + masks.n_spec_cells), 1),
        (
            np.int32(ntracers), np.int32(self.nlev), np.int32(nsup),
            np.int32(int(mesh.n_edges)), np.int32(mesh.max_edges),
            np.int32(masks.n_relax_cells), np.int32(masks.n_spec_cells),
            ten_dt, np.float32(dt_rk), np.float32(N_RELAX_ZONE),
            plan["relax"], plan["spec"], plan["bdy_mask_cell"],
            plan["mesh_scaling_cell"], plan["n_edges_on_cell"],
            plan["edges_on_cell"], plan["cells_on_edge"],
            plan["edge_sign_on_cell"], mesh.dv_edge,
            self.context.inv_dc_edge, local, driving, updates,
        ),
    )
    if not use_raw:
        del local
    if masks.n_nudged_cells:
        if k_scatter is not None:
            total_s = ntracers * int(self.nlev) * int(masks.n_nudged_cells)
            k_scatter(((total_s + 255) // 256,), (256,), (
                np.int32(ntracers), np.int32(self.nlev), np.int32(ncells),
                np.int32(nsup), np.int32(masks.n_nudged_cells),
                plan["nudged_global"], plan["nudged_local64"], updates, scalars,
            ))
        else:
            scalars[:ntracers, :, plan["nudged_global"]] = updates[:, :, plan["nudged_local64"]]


def install_fast_regional_methods(dycore: Any) -> None:
    """Bind fast-forward regional garbage-scrub bypass and scalar-boundary helpers onto ``dycore.regional_v841``."""
    if not fwd_speed_enabled():
        return
    regional = getattr(dycore, "regional_v841", None)
    if regional is None or getattr(regional, "_fast_regional_v841_attached", False):
        return
    discipline = getattr(regional, "discipline", None)
    if discipline is not None:
        orig_scrub = discipline.scrub

        def _fast_scrub(name: str, args: tuple[Any, ...], *, module_key: str | None = None) -> None:
            if _should_skip_fast_scrub(module_key, name):
                return
            orig_scrub(name, args, module_key=module_key)

        _fast_scrub._skips_fast_modules = True  # type: ignore[attr-defined]
        _fast_scrub._will_skip_acoustic_fast = (  # type: ignore[attr-defined]
            lambda: _should_skip_fast_scrub("hexcore.cuda_acoustic_fast_v841.v6")
        )
        discipline.scrub = _fast_scrub
        cache = getattr(dycore, "cache", None)
        if cache is not None and getattr(cache, "post_launch", None) == orig_scrub:
            cache.post_launch = _fast_scrub
        reg_kernels = getattr(regional, "kernels", None)
        reg_cache = getattr(reg_kernels, "_cache", None)
        if reg_cache is not None and getattr(reg_cache, "post_launch", None) == orig_scrub:
            reg_cache.post_launch = _fast_scrub
    regional._bdy_adjust_scalars_ring = types.MethodType(_bdy_adjust_scalars_ring_fast, regional)
    fast_part_expected("the boundary ring copy kernels")
    # Preserve multi-card samehost post-transport "D" halo exchange wrapper (conus3km 8-card P0)!
    # When _samehost_exchange_first is already installed on regional.bdy_adjust_scalars, do NOT
    # clobber it (ring-mode adjust still dispatches into the upgraded _bdy_adjust_scalars_ring).
    if not getattr(getattr(regional, "bdy_adjust_scalars", None), "_samehost_exchange_first", False):
        regional.bdy_adjust_scalars = types.MethodType(_bdy_adjust_scalars_fast, regional)
    regional._fast_regional_v841_attached = True


def install_fast_native_dycore(dycore: Any) -> None:
    """Attach opt-in fast driver, regional hooks, and subcycle graphs on native MPAS runs when ``GPUWM_FWD_SPEED=1``."""
    if not fwd_speed_enabled():
        return
    from .cuda_driver_fast_v841 import install_fast_driver_methods, runs_its_fork
    if runs_its_fork(dycore):
        # An rrfs_* suite keeps the dynamics of its fork; its kernels with a GNU powf compile in binary32
        # (cuda_driver_fast_v841.install_fast_driver_methods says so and binds nothing).
        return install_fast_driver_methods(dycore)
    from .cuda_horizontal_fast_v841 import install_fast_horizontal_methods

    install_fast_driver_methods(dycore)
    horizontal = getattr(dycore, "horizontal", None)
    if horizontal is not None and os.environ.get("WOOF_HEX_FAST_REGIONAL_HORIZ", "1") != "0":
        install_fast_horizontal_methods(horizontal)
    install_fast_regional_methods(dycore)
    _graph_env = os.environ.get("WOOF_HEX_CUDA_GRAPHS", "auto").strip().lower()
    _ncells = int(getattr(dycore, "ncells", 0) or 0)
    # On massive domains (>250k cells on this card, e.g. r1100 559k cells), kernels are 100% GPU-bound
    # while SubcycleGraphs pins ~10+ GiB of capture-stream temporaries; skip in auto mode.  A rank counts its own
    # cells: it replays the subcycle between its halo rounds (cuda_subcycle_graphs._Segments).
    _want_graphs = (_graph_env not in ("0", "off", "false", "no")) and not (
        _graph_env == "auto" and _ncells > 250_000
    )
    if _want_graphs:
        from .cuda_subcycle_graphs import attach_subcycle_graphs

        attach_subcycle_graphs(dycore)
    else:
        from .turbo_controls import fast_part_not_taken
        fast_part_not_taken("the replayed dynamics graph", (
            f"WOOF_HEX_CUDA_GRAPHS={_graph_env}" if _graph_env in ("0", "off", "false", "no") else
            f"{_ncells:,} cells: above 250,000 its fixed inputs take over 10 GiB and the card is already busy throughout"))
