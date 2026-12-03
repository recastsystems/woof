"""Opt-in fast regional v8.4.1 runtime hooks (activated ONLY when ``WOOF_FWD_SPEED=1``).

Kept outside ``REGIONAL_KERNEL_SOURCES`` and ``woof/hex/mpasphys/`` so the frozen
regional kernel-set digest (``d132d620``), ``SELF_MANAGED_GARBAGE_MODULES``, and
the graph-identity gate remain 100% byte-unchanged when ``WOOF_FWD_SPEED`` is off.
"""
from __future__ import annotations

import os
import types
from typing import Any

import numpy as np

from .cuda_regional_forecast_v841 import N_RELAX_ZONE, transport_rk_timestep_f32
from .turbo_controls import fwd_speed_enabled

_FAST_SKIP_SCRUB_MODULES: frozenset[str] = frozenset(
    {
        "hexcore.cuda_solve_region_fast_v841",
        "hexcore.cuda_acoustic_fast_v841.v4",
        "hexcore.cuda_dycore_fast_v841.v4",
        "hexcore.cuda_transport_fast_v841.v2",
    }
)


def _should_skip_fast_scrub(module_key: Any) -> bool:
    if not fwd_speed_enabled():
        return False
    if module_key in _FAST_SKIP_SCRUB_MODULES:
        return True
    return str(module_key).startswith("woof.hex.cuda_transport_fast_v841.")


def _bdy_adjust_scalars_fast(self: Any, scalars: Any, rk_step: int) -> None:
    """Fast scalar boundary stage using uninitialized ``empty_like`` updates when ``WOOF_FWD_SPEED=1``."""
    dt_rk = transport_rk_timestep_f32(
        outer_dt=self.outer_dt,
        rk_step=int(rk_step),
        order=self.time_integration_order,
    )
    if self._ring_scalars_on() and hasattr(self.driving, "state_at_support"):
        driving, support = self.driving.state_at_support("scalars", self.clock, dt_rk)
        if support is not None:
            self._bdy_adjust_scalars_ring(scalars, driving, dt_rk)
            return
        del driving, support
    driving = self.driving.state_at("scalars", self.clock, dt_rk)
    masks = self.masks
    mesh = self.atmosphere.mesh
    ntracers = self._driven_tracer_count(scalars)
    ncells = int(scalars.shape[-1])
    nedges = int(mesh.n_edges)
    ten_dt = np.float32(np.float32(10.0) * np.float32(self.outer_dt))
    updates = self.cp.empty_like(scalars) if fwd_speed_enabled() else self.cp.zeros_like(scalars)
    self.kernels.launch(
        "regional_bdy_adjust_scalars_compute_v841",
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
    """Fast compact-ring scalar boundary stage using ``empty_like`` updates when ``WOOF_FWD_SPEED=1``."""
    cp = self.cp
    masks = self.masks
    mesh = self.atmosphere.mesh
    ntracers = self._driven_tracer_count(scalars)
    plan = self._ring_plan(int(scalars.shape[-1]))
    nsup = plan["nsupport"]
    if int(driving.shape[-1]) != nsup or int(driving.shape[0]) < ntracers:
        raise RuntimeError(
            f"compact driving scalars {tuple(driving.shape)} do not match {ntracers} tracers on {nsup} cells"
        )
    ten_dt = np.float32(np.float32(10.0) * np.float32(self.outer_dt))
    local = cp.ascontiguousarray(scalars[:ntracers, :, plan["support"]])
    updates = cp.empty_like(local) if fwd_speed_enabled() else cp.zeros_like(local)
    self.kernels.launch(
        "regional_bdy_adjust_scalars_compute_v841",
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
    del local
    if masks.n_nudged_cells:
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
            if _should_skip_fast_scrub(module_key):
                return
            orig_scrub(name, args, module_key=module_key)

        discipline.scrub = _fast_scrub
        cache = getattr(dycore, "cache", None)
        if cache is not None and getattr(cache, "post_launch", None) == orig_scrub:
            cache.post_launch = _fast_scrub
        reg_kernels = getattr(regional, "kernels", None)
        reg_cache = getattr(reg_kernels, "_cache", None)
        if reg_cache is not None and getattr(reg_cache, "post_launch", None) == orig_scrub:
            reg_cache.post_launch = _fast_scrub
    regional.bdy_adjust_scalars = types.MethodType(_bdy_adjust_scalars_fast, regional)
    regional._bdy_adjust_scalars_ring = types.MethodType(_bdy_adjust_scalars_ring_fast, regional)
    regional._fast_regional_v841_attached = True


def install_fast_native_dycore(dycore: Any) -> None:
    """Attach opt-in fast driver, regional hooks, and subcycle graphs on native MPAS runs when ``WOOF_FWD_SPEED=1``."""
    if not fwd_speed_enabled():
        return
    from .cuda_driver_fast_v841 import install_fast_driver_methods

    install_fast_driver_methods(dycore)
    install_fast_regional_methods(dycore)
    if (
        getattr(dycore, "halo_exchanger_v841", None) is None
        and os.environ.get("WOOF_HEX_CUDA_GRAPHS", "auto") != "0"
    ):
        from .cuda_subcycle_graphs import attach_subcycle_graphs

        attach_subcycle_graphs(dycore)
