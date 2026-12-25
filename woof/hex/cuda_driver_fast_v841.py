"""Opt-in fast MPAS-A v8.4.1 dycore step methods (bound only when fast_dycore_enabled()).

Leaves ``woof.hex.cuda_driver`` byte-unchanged when ``GPUWM_FWD_SPEED`` is off.
"""
from __future__ import annotations

import functools
import os
import re
import time
import types
from dataclasses import fields
from typing import Any

import numpy as np

from .turbo_controls import fast_part_taken
# The acoustic sub-step is read through its module at every use, as cuda_driver's own loop reads it: that attribute is
# where --local-timestep puts its own sub-step (cuda_driver_lts.attach).  THE BREAKAGE THIS FIXES (0.7.15): this loop held
# a copy of the name, so a globe on --local-timestep went on with the fixed sub-step and stopped in its first step with
# "divergence damping ran without a preceding local-timestep acoustic sub-step".
from . import cuda_driver as _driver_module
from .cuda_driver import (
    CUDA_LAYOUT_CONTRACT,
    CUDA_V841_AUTHORITY_NONCLAIMS,
    CUDA_V841_IMPLEMENTED_UNLINKED_EVIDENCE,
    ConfigurationRefusal,
    CudaAcousticForcing,
    CudaAcousticState,
    CudaDeviceStepResult,
    CudaDryDycoreDriver,
    CudaV841GfDynamicsTendencies,
    CudaV841PhysicsStepCandidate,
    CudaV841PhysicsStepReceipt,
    CudaV841StepReceipt,
    DeviceAtmosphere,
    DevicePrognosticState,
    DeviceSavedDiagnostics,
    RKSchedule,
    SPLIT_FLUX_REDUCTION,
    TransferStats,
    V841_CUDA_SOURCE,
    V841_MOIST_DYNAMICS_NEGATIVE_QV_POLICY,
    V841_MOIST_DYNAMICS_SOURCE,
    V841_MOIST_DYNAMICS_SOURCE_SHA256,
    _CudaDynamicsSubcycleResult,
    _CudaV841MoistDynamicsCoefficients,
    _StateLevelsWitness,
    _acoustic_v841_module,
    _forecast_checks_active,
    _sum_transfer_stats,
    _v841_physics_cadences,
    _v841_physics_receipt_lane,
    accumulate_split_flux_cuda_v841,
    advance_scalar_transport_cuda_v841,
    arwen_model_row,
    canonical_sha256,
    convert_w_tendency_to_omega_cuda,
    diagnostics_lifetime_lean,
    finish_split_flux_cuda_v841,
    short_lifetimes_enabled,
)

def _fast_halo_exchanger_admitted(exchanger: Any | None) -> bool:
    """Admit only None or ordinary partition HaloExchanger / SameHostHaloExchanger."""
    if exchanger is None:
        return True
    from .cuda_subcycle_graphs import rank_exchanger
    from .partition_executor_v841 import HaloExchanger
    from .partition_samehost_v841 import SameHostHaloExchanger

    return type(rank_exchanger(exchanger)) in (SameHostHaloExchanger, HaloExchanger)


def fast_tendencies_refusal(driver: Any) -> str | None:
    """Why this driver keeps the separate momentum and theta tendency kernels under fast numerics, or None.

    THE BREAKAGE THIS PREVENTS (0.7.15): the fast tendencies compute the theta and w edge fluxes in one kernel of
    another name.  A local-time-step class reads the third stage's theta flux where the separate kernel is launched, so
    with fast numerics the default every moving region and every zoom globe on local time steps stopped in its first
    step with "the third-stage theta edge flux was not observed before recovery"."""

    if driver.v841_context is None:
        return "no v8.4.1 dynamics context"
    if driver.config.config_horiz_mixing == "3d_smagorinsky":
        return "config_horiz_mixing is 3d_smagorinsky"
    if getattr(driver, "lts_theta_correction_in_edge_flux", False):
        return "a local-time-step class reads its theta flux from the separate kernel"
    return None


def _fast_transport_rounds_ok(hx: Any | None, ntracers: int) -> bool:
    """Whether the fast scalar transport makes exactly the limiter rounds this exchanger declares; one card has none."""

    if hx is None:
        return True
    if not _fast_halo_exchanger_admitted(hx):
        return False
    if getattr(hx, "begin_species_pass", None) is not None:
        return False
    declared = getattr(hx, "fct_scale_parts", None)
    if not isinstance(declared, int) or isinstance(declared, bool) or declared < 1:
        return False
    from .cuda_transport_v841 import limiter_species_per_pass
    from .cuda_transport_fast_v841 import _PACK_CHUNK_MAX

    try:
        per_pass = limiter_species_per_pass(ntracers, hx)
    except ValueError:
        return False
    if per_pass < 1 or per_pass > _PACK_CHUNK_MAX:
        return False
    return len(range(0, ntracers, per_pass)) == declared


def _fast_transport_preflight_ok(
    driver: Any,
    *,
    scalar_schedule: Any,
    outer_scalars: Any,
    scalar_source: Any | None,
) -> bool:
    """Preflight all multi-card & single-card fast transport invariants before Round D1."""
    if (
        driver.regional_v841 is not None
        or not driver.config.config_monotonic
        or driver.config.config_positive_definite
        or int(driver.config.config_time_integration_order) not in (2, 3)
        or len(scalar_schedule.stages) != 3
        or outer_scalars.ndim != 3
        or int(outer_scalars.shape[0]) < 2
        or outer_scalars.dtype != np.float32
        or not bool(outer_scalars.flags.c_contiguous)
    ):
        return False
    if scalar_source is not None:
        if (
            tuple(scalar_source.shape) != tuple(outer_scalars.shape)
            or scalar_source.dtype != np.float32
            or not bool(scalar_source.flags.c_contiguous)
            or type(scalar_source) is not type(outer_scalars)
            or getattr(scalar_source, "device", None) != getattr(outer_scalars, "device", None)
        ):
            return False
    return _fast_transport_rounds_ok(driver.halo_exchanger_v841, int(outer_scalars.shape[0]))


def _density_after_sources(self) -> bool:
    """GPUWM_HEX_FAST_B_OVERLAP on a rank: the sub-step forms its density tendency, the first reader of the physics
    sources, last of what precedes its first stage, so that the sources can travel meanwhile."""
    from .cuda_listed_columns_v841 import admitted, switched_on
    from .turbo_controls import fast_dycore_enabled
    return (switched_on() and self.halo_exchanger_v841 is not None and fast_dycore_enabled()
            and self.les_dissipation is None and admitted(self.halo_exchanger_v841))


def _advance_dynamics_subcycle_v841(
    self,
    state: DevicePrognosticState,
    *,
    time_level_one: DeviceSavedDiagnostics,
    initial_diagnostics: Any = None,
    schedule: RKSchedule,
    outer_dt: float,
    validation_flag: Any,
    physics_tendencies: Any | None = None,
    moist_coefficients: _CudaV841MoistDynamicsCoefficients | None = None,
    physics_stage_callback: Any | None = None,
    acoustic_output_callback: Any | None = None,
    dynamics_substep: int = 1,
    final_diagnostics: bool = True,
    is_final_subcycle: bool = False,
    keep_final_theta_m: bool = True,
    split_flux_accum: list[Any] | None = None,
) -> _CudaDynamicsSubcycleResult:
    from .cuda_dycore_fast_v841 import invalidate_mass_divergence_cache
    prev_mdiv_scope = getattr(self.horizontal, "_fast_mdiv_scope_active", False)
    self.horizontal._fast_mdiv_scope_active = True
    try:
        return _advance_dynamics_subcycle_v841_body(
            self,
            state,
            time_level_one=time_level_one,
            initial_diagnostics=initial_diagnostics,
            schedule=schedule,
            outer_dt=outer_dt,
            validation_flag=validation_flag,
            physics_tendencies=physics_tendencies,
            moist_coefficients=moist_coefficients,
            physics_stage_callback=physics_stage_callback,
            acoustic_output_callback=acoustic_output_callback,
            dynamics_substep=dynamics_substep,
            final_diagnostics=final_diagnostics,
            is_final_subcycle=is_final_subcycle,
            keep_final_theta_m=keep_final_theta_m,
            split_flux_accum=split_flux_accum,
        )
    finally:
        self.horizontal._fast_mdiv_scope_active = prev_mdiv_scope
        if not prev_mdiv_scope:
            invalidate_mass_divergence_cache(self.horizontal)


def _advance_dynamics_subcycle_v841_body(
    self,
    state: DevicePrognosticState,
    *,
    time_level_one: DeviceSavedDiagnostics,
    initial_diagnostics: Any = None,
    schedule: RKSchedule,
    outer_dt: float,
    validation_flag: Any,
    physics_tendencies: Any | None = None,
    moist_coefficients: _CudaV841MoistDynamicsCoefficients | None = None,
    physics_stage_callback: Any | None = None,
    acoustic_output_callback: Any | None = None,
    dynamics_substep: int = 1,
    final_diagnostics: bool = True,
    is_final_subcycle: bool = False,
    keep_final_theta_m: bool = True,
    split_flux_accum: list[Any] | None = None,
) -> _CudaDynamicsSubcycleResult:
    """Advance one native chained v8.4.1 dynamics subcycle on device.

    ``initial_diagnostics=None`` forms the substep-start solve here, from
    this substep's own inputs (``state`` and ``time_level_one``), instead
    of receiving a set the caller holds for the whole substep.
    ``final_diagnostics=False`` skips the stage-3 solve whose only reader
    was the next substep's start; the result then carries
    ``diagnostics=None``.  The caller that passes both
    (``_step_device_v841`` under ``diagnostics_lifetime_lean()``) forms
    each set from the same arrays and kernels as before, so every value
    a stage reads is the same word -- only when the set exists changes.
    """
    column_flag = self._column_flag_v841(validation_flag)

    if self.v841_context is None:
        raise RuntimeError("v8.4.1 device context is missing")
    if not getattr(self, "_fast_caches_warmed", False):
        # The fast dycore's per-driver caches (the minimum-level table read back once, the helper launches, the
        # mixing scale) are filled on the first fast step, as the subcycle graphs fill them before capture; a mesh
        # above the graph size (40,962 cells) otherwise refilled them on the host every step. The same words.
        from .turbo_controls import fast_dycore_enabled as _fast_dycore_on
        if _fast_dycore_on():
            from .cuda_dycore_fast_v841 import warm_fast_dycore_caches
            warm_fast_dycore_caches(self)
            self._fast_caches_warmed = True
    if (physics_tendencies is not None or physics_stage_callback is not None) and moist_coefficients is None:
        # Full physics without the moist coefficients would run the dry
        # pressure-gradient/buoyancy forms under a moist state.  The other
        # half of the old pairing law (coefficients only WITH physics) is
        # retired: native atm_srk3 (mpas_atm_time_integration.F:2125-2139)
        # forms them on every step whatever the physics suite, so the
        # physics-off global path and the regional lane both carry them.
        raise ValueError(
            "full-physics tendencies require native moist coefficients"
        )
    if moist_coefficients is not None:
        moist_coefficients.validate(
            cp=self.cp,
            n_vert_levels=self.nlev,
            n_cells=self.ncells,
            n_edges=self.nedges,
        )
    if schedule.full_timestep != outer_dt or schedule.dynamics_splits < 1:   # 0.7.3: any positive split count
        raise ValueError("v8.4.1 CUDA subcycle requires the outer schedule and a positive split count")
    # Memory lane (WOOF_HEX_MEM_ACOUSTIC, default on): every working array
    # below is released at its last reader instead of at the end of the
    # stage or the subcycle.  No arithmetic launch moves or changes; the
    # moment a block returns to the pool does, and one copy launch per
    # acoustic sub-step goes (damping_reference_in_state).
    short_lifetimes = short_lifetimes_enabled()
    # The damping reference can be the acoustic state's own rtheta_pp_old
    # only where acoustic_prepare_v841 is the last writer of it before the
    # damping: the closed global sub-step on one card.  The regional,
    # fused, LTS-rebound and multi-card sub-steps keep the captured copy.
    damping_reference_in_state = (
        short_lifetimes
        and self.regional_v841 is None
        and self.halo_exchanger_v841 is None
        and _driver_module.advance_acoustic_step_cuda_v841
        is _acoustic_v841_module.advance_acoustic_step_cuda_v841
    )
    witness = None
    if self._shares_start_levels():
        # mem/state-levels: the subcycle-start level is bound, not copied.
        # Inside this method every read goes through saved_*/current_*
        # (``state`` and ``time_level_one`` are not touched again), and
        # no operation below writes through them -- each helper allocates
        # its own output, the acoustic solver owns CudaAcousticState, and
        # the recovery kernels read saved_* and write fresh candidates.
        # The caller reads only rho and scalars of a subcycle input after
        # the call (transport's old density), and nothing here writes
        # those.  The private images were five prognostic plus seven
        # diagnostic arrays per subcycle (3.3 KB per column; retained for
        # the graph's life when subcycle graphs are on).
        saved_state = self._bind_state(state)
        saved_diag = self._bind_saved(time_level_one)
        if (_StateLevelsWitness.enabled()
                and getattr(self, "subcycle_graphs", None) is None):
            witness = _StateLevelsWitness(
                self.cp, "subcycle start level",
                rho=state.rho, rho_theta=state.rho_theta,
                rho_u=state.rho_u, rho_w=state.rho_w, scalars=state.scalars,
                **{f"saved.{f.name}": getattr(time_level_one, f.name)
                   for f in fields(time_level_one)},
            )
    else:
        saved_state = self._copy_state(state, share_scalars=True)
        saved_diag = self._copy_saved(time_level_one)
    # RK stage 1 begins at the substep-start state, so current_* and saved_*
    # are the same field values.  Stage 1 READS both handles and writes
    # through neither -- every tendency helper below allocates its own
    # output, the acoustic solver works on CudaAcousticState, and the loop
    # body REBINDS current_state/current_diag to the recovered candidate
    # before stage 2 reads them.  A private image here was a second copy of
    # a read-only field set: five prognostic arrays plus seven diagnostic
    # arrays, allocated once per dynamics subcycle and never written.
    current_state = saved_state
    current_diag = saved_diag
    if initial_diagnostics is None:
        # The substep-start solve, with the arguments the caller's
        # step-start solve used (outer state, time-level-one velocity,
        # rk_step=3) on substep 1, and on later substeps the same arrays
        # the previous substep's stage-3 solve read: its recovered state
        # and diagnostics ARE this substep's state and time_level_one.
        initial_diagnostics = self.horizontal.solve_diagnostics(
            state.rho,
            state.rho_u,
            dt=outer_dt,
            apvm_upwinding=self.config.config_apvm_upwinding,
            normal_velocity=time_level_one.normal_velocity,
            rk_step=3,
        )
    diagnostics = initial_diagnostics
    initial_diagnostics = None
    cached_v = diagnostics.tangential_velocity
    cp = self.cp
    final_modified_theta_dynamics_rate = None

    from .turbo_controls import fwd_speed_enabled as _fwd_coeffs
    if _fwd_coeffs() and self.v841_context is not None:
        from .cuda_acoustic_fast_v841 import compute_vertical_implicit_coefficients_fast_v841
        coefficients = compute_vertical_implicit_coefficients_fast_v841(
            dts=schedule.stages[0].acoustic_timestep,
            context=self.v841_context,
            zz=self.atmosphere.vertical.zz,
            cqw=cp.ones_like(saved_state.rho) if moist_coefficients is None else moist_coefficients.cqw,
            exner=saved_diag.exner,
            theta=saved_diag.theta_m,
            rho_base=self.atmosphere.reference.rho_base,
            rho_theta_base=self.atmosphere.reference.rho_theta_base,
            exner_base=self.atmosphere.reference.exner_base,
            rho_theta_perturbation=saved_diag.rho_theta_perturbation,
            qtot=cp.zeros_like(saved_state.rho) if moist_coefficients is None else moist_coefficients.qtot,
            rdzw=self.atmosphere.vertical.rdzw,
            fzm=self.atmosphere.vertical.fzm,
            fzp=self.atmosphere.vertical.fzp,
            rdzu=self.atmosphere.vertical.rdzu,
            n_cells_solve=(None if self.regional_v841 is None else int(self.regional_v841.n_cells_solve)),
            validation_flag=column_flag,
            kernel_cache=self.cache,
        )
    else:
        coefficients = self._vertical_coefficients(
            saved_state,
            schedule.stages[0].acoustic_timestep,
            saved_diag.theta_m,
            saved_diag.rho_theta_perturbation,
            exner=saved_diag.exner,
            validation_flag=column_flag,
            cqw=None if moist_coefficients is None else moist_coefficients.cqw,
            qtot=None if moist_coefficients is None else moist_coefficients.qtot,
        )
    if moist_coefficients is None:
        cqu = cp.ones_like(saved_state.rho_u)
        dpdz = self._scale(saved_diag.density_perturbation, -9.80616)
    else:
        cqu = moist_coefficients.cqu
        dpdz = self._moist_dpdz_v841(
            saved_diag.density_perturbation,
            moist_coefficients.qtot,
            column_flag,
        )
    if self.les_dissipation is not None:
        if physics_stage_callback is not None:
            physics_tendencies = physics_stage_callback(
                rk_step=1, dynamics_substep=dynamics_substep,
                state=current_state, saved=current_diag, diagnostics=diagnostics)
        if physics_tendencies is None or moist_coefficients is None:
            raise RuntimeError("LES requires scalar tendency and mass-loading carriers")
        self.les_dissipation.begin(self, saved_state, saved_diag, diagnostics,
            moist_coefficients, physics_tendencies, dynamics_substep,
            self.les_dissipation.winds)
    saved_euler_ru = self.horizontal.pressure_gradient_euler_tendency(
        saved_diag.pressure_perturbation,
        dpdz,
        cqu,
        self.atmosphere.vertical.zz,
        self.atmosphere.vertical.zxu,
    )
    from .turbo_controls import fast_dycore_enabled as _fast_dycore_init
    _late_density = _density_after_sources(self)

    def _fast_density_tendencies():
        from .cuda_dycore_fast_v841 import launch_density_tendency_pair_fast
        return launch_density_tendency_pair_fast(
            self.horizontal,
            saved_state.rho_u,
            saved_state.rho_w,
            self.atmosphere.vertical.rdzw,
            physics_tendency=(None if physics_tendencies is None else physics_tendencies.rho),
            separate_saved=(self.regional_v841 is not None),
        )

    if _late_density:
        # The sources may still travel: the density tendency, their first reader, is formed after their fence, below
        # the mixing tendencies and the acoustic coefficients, which read the sub-step's start alone.
        tend_rho_dynamics = tend_rho_saved = None
    elif _fast_dycore_init():
        tend_rho_dynamics, tend_rho_saved = _fast_density_tendencies()
    else:
        tend_rho_dynamics = self.horizontal.density_tendency(
            saved_state.rho_u,
            saved_state.rho_w,
            self.atmosphere.vertical.rdzw,
        )
        tend_rho_saved = (
            tend_rho_dynamics
            if physics_tendencies is None
            else self.horizontal.density_tendency(
                saved_state.rho_u,
                saved_state.rho_w,
                self.atmosphere.vertical.rdzw,
                physics_tendency=physics_tendencies.rho,
            )
        )
        if self.regional_v841 is not None:
            # atm_compute_dyn_tend_work F:6455-6466 writes tend_rho only at
            # rk_step==1, so the pool carries stage 1's values AND every
            # regional adjustment applied to them into stages 2 and 3, where
            # the regional stages adjust the already-adjusted array again.
            # The CUDA subcycle already forms tend_rho once per subcycle, so
            # the native quirk is inherited; the private image only keeps the
            # in-place regional mutation out of tend_rho_dynamics.
            tend_rho_saved = cp.array(tend_rho_saved, copy=True)
    if moist_coefficients is None:
        saved_euler_rw = cp.empty_like(saved_state.rho_w)
        self._launch(
            "euler_w_f32",
            self.ncells * (self.nlev + 1),
            (
                np.int32(self.nlev),
                np.int32(self.ncells),
                saved_diag.pressure_perturbation,
                dpdz,
                self.atmosphere.vertical.rdzu,
                self.atmosphere.vertical.fzm,
                self.atmosphere.vertical.fzp,
                saved_euler_rw,
            ),
        )
    else:
        saved_euler_rw = self._moist_euler_w_v841(
            saved_diag.pressure_perturbation,
            dpdz,
            moist_coefficients.cqw,
            column_flag,
        )
    saved_euler_theta = None
    if self.les_dissipation is not None:
        saved_euler_ru, mixing_w, saved_euler_theta = self.les_dissipation.tendencies(
            saved_euler_ru, physics_tendencies)
        # Native F:6784 subtracts the pressure/buoyancy term directly
        # from the LES pool, retaining its rounding and signed zero.
        saved_euler_rw = self._moist_euler_w_v841(
            saved_diag.pressure_perturbation, dpdz, moist_coefficients.cqw,
            column_flag, mixing_seed=mixing_w)
    if short_lifetimes:
        # LES rebuilds the w tendency with its mixing seed, so dpdz must
        # survive that final pressure-term read as well.
        dpdz = None
    if self.mixing_config_v841 is not None:
        # Native computes the horizontal-mixing Euler tendencies once per
        # dynamics substep at rk_step==1 from the substep-start state
        # (mpas_atm_time_integration.F:6329,6585,6725,6885) and reuses
        # them for RK2/RK3.  ``diagnostics`` here is the substep-start
        # solve (tangential velocity, divergence, vorticity, rho_edge).
        saved_mixing = self.horizontal.compute_dry_mixing_tendencies_v841(
            saved_diag.normal_velocity,
            diagnostics.tangential_velocity,
            saved_diag.vertical_velocity,
            saved_diag.theta_m,
            diagnostics.h_edge,
            diagnostics.divergence,
            diagnostics.vorticity,
            dt=outer_dt,
            config=self.mixing_config_v841,
            cam_damping_levels=getattr(self.config,"config_number_cam_damping_levels",4),
            n_cells_solve=None if self.regional_v841 is None else self.regional_v841.n_cells_solve,
            initial_u_tendency=saved_euler_ru,
            retain_scratch=False,
        )
        # The u filter accumulates into the pressure-gradient seed in
        # native order: (pressure + del2) - del4.  Its return is the
        # complete saved pool, so do not add the seed a second time.
        saved_euler_ru = saved_mixing.tend_u_euler
        self._add(saved_euler_rw, saved_mixing.tend_w_euler)
        from .turbo_controls import fast_dycore_enabled as _fast_dycore_th
        saved_euler_theta = (
            saved_mixing.tend_theta_euler
            if _fast_dycore_th()
            else cp.array(saved_mixing.tend_theta_euler, copy=True)
        )
        if getattr(self.config, 'config_scalar_eddy_mix', False):
            # Reuse the final subcycle's RK1 viscosity for the NOAA
            # scalar hook (44c0849 still calls this absent pool kdiff).
            self._scalar_eddy_kdiff = saved_mixing.kdiff
        del saved_mixing
        self.mixing_calls_v841 += 1
    final_flux_u = None
    final_flux_w = None
    final_stage = schedule.stages[-1]

    from .turbo_controls import (
        fast_dycore_enabled as _fast_dycore_ac,
        fwd_speed_enabled as _fwd_speed_ac,
        should_validate as _should_validate_ac,
    )
    _can_fast_recover_method = (
        getattr(self._recover_candidate, "__func__", None)
        is CudaDryDycoreDriver._recover_candidate
    )
    _regional_ok = (self.regional_v841 is None) or _fwd_speed_ac()
    # 0.7.3: a regional run over several cards takes the fast acoustic path with the ordinary exchangers, as the
    # global branch does (it fell back to the slow path without a word).
    _regional_ac_ok = (
        self.regional_v841 is not None
        and _fwd_speed_ac()
        and _fast_halo_exchanger_admitted(self.halo_exchanger_v841)
    )
    _global_ac_ok = (
        self.regional_v841 is None
        and _fast_halo_exchanger_admitted(self.halo_exchanger_v841)
        and short_lifetimes
    )
    _use_fast_acoustic = (
        _fast_dycore_ac()
        and self.v841_context is not None
        and (_global_ac_ok or _regional_ac_ok)
        and not getattr(self, "lts_acoustic_tapped", False)
        and not _acoustic_v841_module.ru_kernel_is_tapped(
            self.cache, (("nlev", self.nlev), ("nedges", self.nedges), ("ncells", self.ncells))
        )
        and _driver_module.advance_acoustic_step_cuda_v841
        is _acoustic_v841_module.advance_acoustic_step_cuda_v841
        and _can_fast_recover_method
    )
    if _fast_dycore_ac() and not _use_fast_acoustic:
        from .turbo_controls import fast_part_not_taken as _not_taken_ac
        _not_taken_ac("the fast acoustic step", (
            "no v8.4.1 dynamics context" if self.v841_context is None else
            "rate classes (a moving region, local time steps) exchange inside the acoustic steps" if not _fast_halo_exchanger_admitted(self.halo_exchanger_v841) else
            "the run keeps every substep array (long lifetimes)" if self.regional_v841 is None and not short_lifetimes else
            "local time stepping reads the acoustic steps" if getattr(self, "lts_acoustic_tapped", False) else
            "a caller replaced one of its kernels or methods"))
    _fast_ac_pack = None
    _pending_final_damp = None
    if _use_fast_acoustic:
        from .cuda_acoustic_fast_v841 import build_subcycle_edge_pack_v841
        fast_part_taken("the fast acoustic step")
        _fast_ac_pack = build_subcycle_edge_pack_v841(
            self.atmosphere.mesh, self.v841_context,
            theta_m=saved_diag.theta_m, zz=self.atmosphere.vertical.zz,
            exner=saved_diag.exner, cqu=cqu, zxu=self.atmosphere.vertical.zxu,
            spec_zone_mask_edge=self.horizontal.mesh.spec_zone_mask_edge,
            n_cells_solve=(self.horizontal.ncells if self.regional_v841 is None else int(self.regional_v841.n_cells_solve)),
            cells_on_edge_sentinel=(None if self.regional_v841 is None else self.regional_v841.cells_on_edge_sentinel),
            kernel_cache=self.cache,
        )
    if _late_density:
        self.halo_exchanger_v841.finish_open_round()
        tend_rho_dynamics, tend_rho_saved = _fast_density_tendencies()
    del _fast_density_tendencies
    for stage in schedule.stages:
        # mpas_atm_time_integration.F:2140-2176: assemble sources at the
        # first callback and hold them through every RK/dynamics substep.
        # The callback retains outer time-level-one theta/scalars and
        # native halo/projection results. Density physics is zero.
        if physics_stage_callback is not None:
            physics_tendencies = physics_stage_callback(
                rk_step=stage.stage, dynamics_substep=dynamics_substep,
                state=current_state, saved=current_diag,
                diagnostics=diagnostics,
            )
            if physics_tendencies is None:
                raise RuntimeError("active MPAS RK callback returned no sources")
        if stage.stage == 2 and self.config.config_time_integration_order == 3:
            coefficients = self._vertical_coefficients(
                current_state,
                stage.acoustic_timestep,
                current_diag.theta_m,
                current_diag.rho_theta_perturbation,
                exner=saved_diag.exner,
                validation_flag=column_flag,
                cqw=None if moist_coefficients is None else moist_coefficients.cqw,
                qtot=None if moist_coefficients is None else moist_coefficients.qtot,
            )
        _slow_why = fast_tendencies_refusal(self)
        _use_fast_slow = _fast_dycore_ac() and _slow_why is None
        if _fast_dycore_ac() and not _use_fast_slow:
            from .turbo_controls import fast_part_not_taken as _not_taken_slow
            _not_taken_slow("the fast momentum and theta tendencies", _slow_why)
        from .cuda_dycore_fast_v841 import get_cached_mass_divergence as _get_mdiv
        _cached_mdiv = _get_mdiv(self.horizontal, current_state.rho_u) if _use_fast_slow else None
        mass_divergence = (
            _cached_mdiv
            if _cached_mdiv is not None
            else self.horizontal.mass_flux_divergence(current_state.rho_u)
        )
        eddy_levels = int(getattr(self.config, "config_rayleigh_damp_eddy_levels", 0) or 0)
        _fuse_ru_add = (
            _use_fast_slow
            and eddy_levels <= 0
            and self.held_suarez_momentum is None
        )
        if _use_fast_slow:
            from .cuda_dycore_fast_v841 import launch_vertical_u_and_momentum_fast
            fast_part_taken("the fast momentum and theta tendencies")
            tend_ru = launch_vertical_u_and_momentum_fast(
                self,
                current_diag.normal_velocity,
                current_state.rho_w,
                diagnostics.h_edge,
                diagnostics.pv_edge,
                diagnostics.kinetic_energy,
                mass_divergence,
                saved_euler_ru=saved_euler_ru if _fuse_ru_add else None,
                phys_ru=(physics_tendencies.rho_u if (physics_tendencies is not None and _fuse_ru_add) else None),
            )
        else:
            tend_ru = self._vertical_u(
                current_diag.normal_velocity, current_state.rho_w
            )
            tend_ru = self._vector_momentum(
                current_diag.normal_velocity,
                diagnostics.h_edge,
                diagnostics.pv_edge,
                diagnostics.kinetic_energy,
                mass_divergence,
                initial_tendency=tend_ru,
            )
        del mass_divergence
        if self.config.config_rayleigh_damp_u:
            from .cuda_upper_damping_v841 import apply_rayleigh_u_cuda
            apply_rayleigh_u_cuda(tend_ru,diagnostics.h_edge,current_diag.normal_velocity,
                levels=getattr(self.config,"config_number_rayleigh_damp_u_levels",6),
                days=getattr(self.config,"config_rayleigh_damp_u_timescale_days",5.0),
                solved=None if self.regional_v841 is None else self.regional_v841.n_edges_solve,
                cache=self.cache)
        if eddy_levels>0:
            from .cuda_upper_damping_v841 import apply_rayleigh_eddy_cuda
            apply_rayleigh_eddy_cuda(tend_ru,diagnostics.h_edge,current_diag.normal_velocity,
                diagnostics.tangential_velocity,bands=self._eddy_sponge_bands_v841(),levels=eddy_levels,
                days=float(self.config.config_rayleigh_damp_eddy_timescale_days))
        if short_lifetimes:
            diagnostics = None
        if not _fuse_ru_add:
            if physics_tendencies is not None:
                self._add_pair(tend_ru, saved_euler_ru, physics_tendencies.rho_u)
            else:
                self._add(tend_ru, saved_euler_ru)
        if self.held_suarez_momentum is not None:
            self.held_suarez_momentum.apply(
                tend_ru, current_state.rho_u,
                current_diag.pressure_perturbation)
        diabatic_theta = getattr(physics_tendencies, "diabatic_theta", None)
        _fuse_theta_add = (
            _use_fast_slow
            and not (physics_tendencies is not None and stage.stage == 3)
        )
        if _use_fast_slow:
            from .cuda_dycore_fast_v841 import launch_theta_w_and_omega_fast
            tend_rt, tend_omega = launch_theta_w_and_omega_fast(
                self,
                current_state, current_diag, saved_state, saved_diag,
                stage=stage.stage,
                tend_ru=tend_ru,
                saved_euler_theta=saved_euler_theta,
                phys_theta=None if physics_tendencies is None else physics_tendencies.rho_theta,
                saved_euler_rw=saved_euler_rw,
                fuse_theta_add=_fuse_theta_add,
                diabatic_theta=diabatic_theta if _fuse_theta_add else None,
            )
        else:
            tend_rt = self._theta_tendency(
                current_state,
                current_diag.theta_m,
                saved_state,
                saved_diag.theta_m,
                stage.stage,
            )
        if physics_tendencies is not None and stage.stage == 3:
            final_modified_theta_dynamics_rate = cp.empty_like(tend_rt)
            self._launch_physics_driver(
                "modified_theta_dynamics_rate_v841_f32",
                self.ncells,
                (
                    np.int32(self.nlev),
                    np.int32(self.ncells),
                    tend_rt,
                    tend_rho_saved if self.regional_v841 is not None else tend_rho_dynamics,
                    current_state.rho,
                    current_diag.theta_m,
                    final_modified_theta_dynamics_rate,
                    column_flag,
                ),
            )
        if not _fuse_theta_add:
            if diabatic_theta is not None and _use_fast_slow:
                from .cuda_dycore_fast_v841 import launch_add_diabatic_and_pair_fast
                launch_add_diabatic_and_pair_fast(
                    self, current_state.rho, diabatic_theta,
                    saved_euler_theta,
                    None if physics_tendencies is None else physics_tendencies.rho_theta,
                    tend_rt,
                )
            else:
                if diabatic_theta is not None:
                    self._launch_physics_driver(
                        "add_lagged_diabatic_theta_v842_f32", self.ncells,
                        (np.int32(self.nlev), np.int32(self.ncells),
                         current_state.rho, diabatic_theta, tend_rt),
                    )
                if saved_euler_theta is not None:
                    if physics_tendencies is not None:
                        self._add_pair(tend_rt, saved_euler_theta, physics_tendencies.rho_theta)
                    else:
                        self._add(tend_rt, saved_euler_theta)
                elif physics_tendencies is not None:
                    self._add(tend_rt, physics_tendencies.rho_theta)
        if not _use_fast_slow:
            tend_rw = self._w_tendency(
                current_state, current_diag.vertical_velocity
            )
            self._add(tend_rw, saved_euler_rw)
            tend_omega = convert_w_tendency_to_omega_cuda(
                self.atmosphere.mesh,
                tend_rw,
                tend_ru,
                fzm=self.atmosphere.vertical.fzm,
                fzp=self.atmosphere.vertical.fzp,
                zz=self.atmosphere.vertical.zz,
                zb_cell=self.atmosphere.terrain.zb_cell,
                zb3_cell=self.atmosphere.terrain.zb3_cell,
                kernel_cache=self.cache,
            )
            del tend_rw
        if self.regional_v841 is not None:
            # atm_srk3:2300-2351 -- the specified-zone tendency
            # assignment and the relaxation-zone Rayleigh/Laplacian
            # stages, against the SHARED tend_rho pool and the omega
            # tendency (not tend_rw), exactly as driver.py:2734-2782.
            self.regional_v841.adjust_dynamics_tendencies(
                tend_ru=tend_ru,
                tend_rho=tend_rho_saved,
                tend_rt=tend_rt,
                tend_omega=tend_omega,
                rho_u=current_state.rho_u,
                theta_m=current_diag.theta_m,
                rho_zz=current_state.rho,
                rk_step=stage.stage,
            )
            if diabatic_theta is not None:
                # SG2 on a limited-area run: native zeroes the carry in
                # the specified zone here (F:7949), so the stage-3
                # recovery below subtracts nothing in those cells.
                self._zero_speczone_lagged_heating(diabatic_theta)
        if _use_fast_acoustic:
            from .cuda_acoustic_fast_v841 import advance_acoustic_stage_fast_v841
            forcing = CudaAcousticForcing(
                rho_zz=current_state.rho, theta_m=saved_diag.theta_m,
                zz=self.atmosphere.vertical.zz, exner=saved_diag.exner,
                cqu=cqu, zxu=self.atmosphere.vertical.zxu, dss=self.atmosphere.vertical.dss,
                tend_ru=tend_ru, tend_rho=tend_rho_saved, tend_rt=tend_rt, tend_rw=tend_omega,
                w=current_diag.vertical_velocity, rw=current_state.rho_w, rw_save=saved_state.rho_w,
            )
            diagnostics = None
            _len_disp = float(self.config.config_len_disp)
            _dlen = float(self.horizontal.mesh.nominal_min_dc) if _len_disp == 0.0 else _len_disp
            _dbase = np.float32(2.0) * np.float32(float(self.config.config_smdiv)) * np.float32(_dlen)
            _dcoeff = float(np.float32(_dbase * (np.float32(1.0) / np.float32(float(stage.acoustic_timestep)))))
            _defer_fd = (
                self.v841_context is not None
                and self.nlev >= 3
                and _regional_ok
                and getattr(self._recover_candidate, '__func__', None)
                is CudaDryDycoreDriver._recover_candidate
            )
            acoustic, _pending_final_damp = advance_acoustic_stage_fast_v841(
                self.atmosphere.mesh, self.v841_context, forcing, coefficients,
                edge_pack=_fast_ac_pack,
                acoustic_steps=stage.acoustic_steps,
                stage=stage.stage,
                defer_final_damp=_defer_fd,
                dts=stage.acoustic_timestep,
                damp_coeff=_dcoeff,
                fzm=self.atmosphere.vertical.fzm, fzp=self.atmosphere.vertical.fzp,
                rdzw=self.atmosphere.vertical.rdzw,
                spec_zone_mask_cell=(None if self.regional_v841 is None else self.regional_v841.spec_zone_mask_cell),
                n_cells_solve=(None if self.regional_v841 is None else int(self.regional_v841.n_cells_solve)),
                halo_exchange=self.halo_exchanger_v841,
                kernel_cache=self.cache,
            )
            interior_work = None; rtheta_pp_old = None
        else:
            acoustic = CudaAcousticState.zeros(self.nlev, self.ncells, self.nedges)
            forcing = CudaAcousticForcing(
                rho_zz=current_state.rho,
                theta_m=saved_diag.theta_m,
                zz=self.atmosphere.vertical.zz,
                exner=saved_diag.exner,
                cqu=cqu,
                zxu=self.atmosphere.vertical.zxu,
                dss=self.atmosphere.vertical.dss,
                tend_ru=tend_ru,
                tend_rho=tend_rho_saved,
                tend_rt=tend_rt,
                tend_rw=tend_omega,
                w=current_diag.vertical_velocity,
                rw=current_state.rho_w,
                rw_save=saved_state.rho_w,
            )
            # Only cached_v survives this stage's diagnostic solve inputs.
            diagnostics = None
            # A driver whose acoustic momentum update the local-time-step interface taps
            # (cuda_fullstep_lts_scalars.tap_acoustic_momentum) keeps the separate damping and the tapped kernel.
            # The fused pair is one card's: it damps against the acoustic state's own rtheta_pp_old, which
            # damping_reference_in_state admits only without a halo exchanger (several cards keep the separate damping
            # and its Round C exchange).
            _fuse_damp_ru = (
                not getattr(self, "lts_acoustic_tapped", False)
                and self.halo_exchanger_v841 is None
                and damping_reference_in_state
                and os.environ.get("WOOF_HEX_FUSED_DAMP_RU", "1") != "0"
                and (
                    (self.regional_v841 is None and _driver_module.advance_acoustic_step_cuda_v841 is _acoustic_v841_module.advance_acoustic_step_cuda_v841)
                    or self.regional_v841 is not None
                )
            )
            _fused_damp_spec = None
            if _fuse_damp_ru:
                _len_disp = float(self.config.config_len_disp)
                _dlen = float(self.horizontal.mesh.nominal_min_dc) if _len_disp == 0.0 else _len_disp
                _dbase = np.float32(2.0) * np.float32(float(self.config.config_smdiv)) * np.float32(_dlen)
                _dcoeff = np.float32(_dbase * (np.float32(1.0) / np.float32(float(stage.acoustic_timestep))))
                _dsolve = self.horizontal.ncells if self.regional_v841 is None else int(self.regional_v841.n_cells_solve)
                _fused_damp_spec = (saved_diag.theta_m, self.horizontal.mesh.spec_zone_mask_edge, float(_dcoeff), _dsolve)
            for small_step in range(1, stage.acoustic_steps + 1):
                # native mpas_atm_time_integration.F:3959 / :3968 -- the damping
                # reference is zeroed on the first sub-step and otherwise holds
                # rtheta_pp as it stood BEFORE this sub-step's advance.
                if damping_reference_in_state:
                    # acoustic_prepare_v841, inside the sub-step below, writes
                    # acoustic.rtheta_pp_old = 0 on sub-step 1 and otherwise
                    # = rtheta_pp as it stood before this sub-step's advance
                    # (acoustic_ru_v841 before it only reads rtheta_pp), and
                    # no later kernel of the sub-step writes it: the same
                    # words capture_rtheta_pp_old copied into a fresh array
                    # every sub-step.  The damping reads that field instead.
                    rtheta_pp_old = None
                else:
                    rtheta_pp_old = self.horizontal.capture_rtheta_pp_old(
                        acoustic.rtheta_pp,
                        small_step=small_step,
                    )
                if self.regional_v841 is None:
                    acoustic = _driver_module.advance_acoustic_step_cuda_v841(
                        self.atmosphere.mesh,
                        acoustic,
                        forcing,
                        coefficients,
                        context=self.v841_context,
                        dts=stage.acoustic_timestep,
                        small_step=small_step,
                        fzm=self.atmosphere.vertical.fzm,
                        fzp=self.atmosphere.vertical.fzp,
                        rdzw=self.atmosphere.vertical.rdzw,
                        in_place=True,
                        kernel_cache=self.cache,
                        **({"fused_damp": _fused_damp_spec} if _fuse_damp_ru and small_step > 1 else {}),
                    )
                else:
                    # The same substep with L5's three specified-zone-aware
                    # entrypoints substituted: the pgrad masking (F:3909),
                    # the rs/ts skip and the implicit-solve skip
                    # (F:4093-4103).  The shared kernels it still launches
                    # are byte-unchanged.
                    from .cuda_regional_forecast_v841 import (
                        advance_acoustic_step_regional_cuda_v841,
                    )

                    acoustic = advance_acoustic_step_regional_cuda_v841(
                        self.regional_v841,
                        self.atmosphere.mesh,
                        acoustic,
                        forcing,
                        coefficients,
                        context=self.v841_context,
                        dts=stage.acoustic_timestep,
                        small_step=small_step,
                        fzm=self.atmosphere.vertical.fzm,
                        fzp=self.atmosphere.vertical.fzp,
                        rdzw=self.atmosphere.vertical.rdzw,
                        **({"fused_damp": _fused_damp_spec} if _fuse_damp_ru and small_step > 1 else {}),
                    )
                if damping_reference_in_state:
                    rtheta_pp_old = acoustic.rtheta_pp_old
                interior_mask = getattr(self.halo_exchanger_v841, "interior_edge_mask", None)
                if self.halo_exchanger_v841 is not None:
                    # Round C: between the advance and the damping, because the
                    # damping at an owned cut edge reads THIS sub-step's ring-1
                    # rtheta_pp, which only its owner computes exactly (the
                    # ring-1 column's divergence reads ring-2 edges outside the
                    # K=2 cone).  ru_p moves in the same frame so the peer
                    # damps owner-truth momentum.
                    interior_work = None
                    if interior_mask is not None:
                        def interior_work():
                            self.horizontal.divergence_damping_3d(
                                acoustic.ru_p, saved_diag.theta_m,
                                acoustic.rtheta_pp, rtheta_pp_old,
                                native_stored_inverse=True,
                                dts=stage.acoustic_timestep,
                                config_smdiv=self.config.config_smdiv,
                                config_len_disp=self.config.config_len_disp,
                                in_place=True, _partition_edges=(interior_mask, 1),
                                **({} if self.regional_v841 is None else
                                   {"n_cells_solve": self.regional_v841.n_cells_solve}),
                            )
                    if interior_work is None:
                        self.halo_exchanger_v841.round_acoustic(acoustic)
                    else:
                        self.halo_exchanger_v841.round_acoustic(acoustic, interior_work=interior_work)
                # native :2395-2406 -- "complete update of horizontal momentum by
                # including 3d divergence damping at the end of the acoustic
                # step".  The authority's call carries no branch and no config
                # flag, so this one carries none either: config_smdiv alone sets
                # the strength (Registry.xml:264 default 0.1) and a zero
                # coefficient is the only way to switch the term off, which is
                # exactly how native behaves.
                if _fuse_damp_ru and small_step < stage.acoustic_steps:
                    continue
                acoustic.ru_p = self.horizontal.divergence_damping_3d(
                    acoustic.ru_p,
                    saved_diag.theta_m,
                    acoustic.rtheta_pp,
                    rtheta_pp_old,
                    native_stored_inverse=True,
                    dts=stage.acoustic_timestep,
                    config_smdiv=self.config.config_smdiv,
                    config_len_disp=self.config.config_len_disp,
                    in_place=True,
                    **({} if interior_mask is None else {"_partition_edges": (interior_mask, 0)}),
                    # atm_divergence_damping_3d F:4183 scales the update by
                    # (1 - specZoneMaskEdge), which the shared kernel already
                    # carries; the regional lane only has to name the SOLVE
                    # cell count, because the kernel's two-cell early-out
                    # compares against it and the padded garbage cell sits at
                    # exactly that index (driver.py:2875-2898).
                    **(
                        {}
                        if self.regional_v841 is None
                        else {
                            "n_cells_solve": self.regional_v841.n_cells_solve
                        }
                    ),
                )
            # All acoustic tendency reads are queued on this rank stream.
            # Retire their owners before allocating the recovered endpoint.
        forcing = None
        interior_work = None; rtheta_pp_old = None
        del tend_ru, tend_rt, tend_omega, rtheta_pp_old
        if short_lifetimes and stage is final_stage:
            # After the final stage's acoustic sub-steps nothing reads the
            # implicit coefficients, the dry cqu, dpdz or the two density
            # tendencies again.  The saved Euler tendencies stay: they are
            # live to the return (tests/mpasdiag_forecast_v842.py observes
            # them in the returning frame for the PV budget).
            coefficients = None
            cqu = None
            dpdz = None
            tend_rho_saved = None
            tend_rho_dynamics = None
        stage_scalars = current_state.scalars
        if short_lifetimes:
            # The stage's input candidate was last read by the forcing of
            # the sub-steps above (rho_zz, w, rw); the recovery reads the
            # subcycle-start images, the acoustic state and the scalar
            # block, which stage_scalars keeps.  In stages 2 and 3 this
            # releases the previous stage's recovered candidate before the
            # new one is allocated; in stage 1 it aliases saved_* and
            # frees nothing.
            current_state = current_diag = None
        _can_consume_ac = (
            short_lifetimes
            and getattr(self._recover_candidate, '__func__', None)
            is CudaDryDycoreDriver._recover_candidate
        )
        _use_fast_recover = (
            _fast_dycore_ac()
            and self.v841_context is not None
            and self.nlev >= 3
            and _regional_ok
            and getattr(self._recover_candidate, '__func__', None)
            is CudaDryDycoreDriver._recover_candidate
        )
        _hx = self.halo_exchanger_v841
        _stage_cb_safe = (
            physics_stage_callback is None
            or bool(getattr(physics_stage_callback, "_trim_round_b_safe", False))
            or (
                type(getattr(physics_stage_callback, "__self__", None)).__name__ == "ResidentNativeCoupling"
                and getattr(getattr(physics_stage_callback, "__func__", None), "__name__", None) == "stage"
            )
        )
        _trim_b_ok = (
            _hx is not None
            and bool(getattr(_hx, "trim_round_b", False))
            and self.regional_v841 is None
            and self.les_dissipation is None
            and acoustic_output_callback is None
            and _stage_cb_safe
            and not bool(getattr(self.config, "config_scalar_eddy_mix", False))
        )
        _b_role = "full"
        if _trim_b_ok:
            if stage.stage == 1:
                _b_role = "rk1"
            elif stage.stage == 2:
                _b_role = "rk2"
            elif stage.stage == 3:
                _b_role = (
                    "rk3_final"
                    if (is_final_subcycle and not final_diagnostics)
                    else "rk3_subcycle"
                )
        _listed, _rest = None, []
        if _use_fast_recover:
            from .cuda_dycore_fast_v841 import recover_candidate_fast
            _rec_extents = self._rank_owned_extents_v841()
            # When Round B trims unchanged exner/pressure_perturbation on RK1/2, nothing
            # scatters into them so binding directly to read-only saved_diag skips 12 copies/step.
            _copy_unchanged = (_hx is not None) and (_b_role not in ("rk1", "rk2"))
            _write_ru_p_back = stage.stage == 3 and acoustic_output_callback is not None
            if _hx is not None and not _write_ru_p_back:
                # GPUWM_HEX_FAST_B_OVERLAP=1: what no neighbour waits for is formed while Round B travels.
                from .cuda_listed_columns_v841 import listed_columns, switched_on
                if switched_on():
                    _listed = listed_columns(_hx, self.atmosphere.mesh, self.regional_v841)
            current_state, current_diag, flux_u, flux_w = recover_candidate_fast(
                self,
                saved_state,
                saved_diag,
                acoustic,
                stage.stage,
                stage.acoustic_steps,
                stage_scalars,
                validation_flag,
                diabatic_theta=diabatic_theta,
                large_timestep=stage.large_timestep,
                consume_acoustic=_can_consume_ac,
                pending_final_damp=_pending_final_damp if _use_fast_acoustic else None,
                write_ru_p_back=_write_ru_p_back,
                owned_cells=None if _rec_extents is None else _rec_extents[0],
                owned_edges=None if _rec_extents is None else _rec_extents[1],
                check_valid=_should_validate_ac(),
                copy_unchanged_diag=_copy_unchanged,
                listed=_listed,
                rest=_rest,
            )
            _pending_final_damp = None
        else:
            _pending_final_damp = None
            current_state, current_diag, flux_u, flux_w = self._recover_candidate(
                saved_state,
                saved_diag,
                acoustic,
                stage.stage,
                stage.acoustic_steps,
                stage_scalars,
                diabatic_theta=diabatic_theta, large_timestep=stage.large_timestep,
                consume_acoustic=_can_consume_ac,
            )
        stage_scalars = None
        if stage.stage == 3 and acoustic_output_callback is not None:
            acoustic_output_callback(ru_p=acoustic.ru_p, rw_p=acoustic.rw_p)
        acoustic = None
        if short_lifetimes and stage is final_stage:
            saved_state = None
            saved_diag = None
        if not _use_fast_recover:
            self._validate_recovered_stage_v841(current_state, current_diag, validation_flag)
        if self.halo_exchanger_v841 is not None:
            # Round B: the recovered state and saved diagnostics become owner
            # truth on the halo BEFORE solve_diagnostics reads ring-1 rho.
            _b_work = None
            _b_called = None
            if (
                stage.stage == 3
                and split_flux_accum is not None
                and _fast_halo_exchanger_admitted(self.halo_exchanger_v841)
                and hasattr(self.halo_exchanger_v841, "link")
            ):
                from .cuda_transport_fast_v841 import _transport_inline_overlap_admitted
                if _transport_inline_overlap_admitted(self.halo_exchanger_v841):
                    _b_called = [0]

                    def _b_flux_work(_fu=flux_u, _fw=flux_w, _acc=split_flux_accum, _c=_b_called) -> None:
                        if _c[0] != 0:
                            raise RuntimeError(
                                f"round_stage_entry interior_work invoked {_c[0] + 1} times (expected 1)"
                            )
                        _c[0] = 1
                        _acc[0] = accumulate_split_flux_cuda_v841(_fu, _acc[0], kernel_cache=self.cache)
                        _acc[1] = accumulate_split_flux_cuda_v841(_fw, _acc[1], kernel_cache=self.cache)
                        _acc[2] = True

                    _b_work = _b_flux_work
            if _rest:
                # The rest of the recovery comes before the flux sums, which read its fluxes.
                if _b_work is None:
                    _b_called = [0]

                def _b_rest_work(_form=_rest.pop(), _then=_b_work, _c=_b_called) -> None:
                    _form()
                    if _then is None:
                        _c[0] += 1
                    else:
                        _then()

                _b_work = _b_rest_work
                del _b_rest_work   # it holds the acoustic arrays; the round below lets go of it
            if _b_role != "full" or _b_work is not None:
                try:
                    self.halo_exchanger_v841.round_stage_entry(
                        current_state,
                        current_diag,
                        role=_b_role,
                        order=int(self.config.config_time_integration_order),
                        keep_theta_m=bool(keep_final_theta_m),
                        interior_work=_b_work,
                    )
                finally:
                    del _b_work
                if _b_called is not None and _b_called[0] != 1:
                    raise RuntimeError(
                        f"round_stage_entry interior_work invoked {_b_called[0]} times (expected 1)"
                    )
            else:
                self.halo_exchanger_v841.round_stage_entry(
                    current_state, current_diag
                )
        if stage.stage == 3:
            final_flux_u = flux_u
            final_flux_w = flux_w
        elif short_lifetimes:
            # A non-final stage's recovered mass fluxes have no reader;
            # release them before this stage's solve diagnostics allocate
            # rather than after.
            flux_u = flux_w = None
        if stage.stage == 3 and not final_diagnostics:
            # Nothing in this substep reads the stage-3 solve; the next
            # substep forms its own start solve from the same arrays.
            self._apply_configured_w_boundary(current_diag.vertical_velocity)
            cached_v = None
            continue
        diagnostics = self.horizontal.solve_diagnostics(
            current_state.rho,
            current_state.rho_u,
            dt=outer_dt,
            apvm_upwinding=self.config.config_apvm_upwinding,
            normal_velocity=current_diag.normal_velocity,
            cached_tangential_velocity=cached_v,
            rk_step=stage.stage,
        )
        self._apply_configured_w_boundary(current_diag.vertical_velocity)
        cached_v = diagnostics.tangential_velocity
        if stage.stage != 3:
            del flux_u, flux_w

    if final_flux_u is None or final_flux_w is None:
        raise RuntimeError("v8.4.1 dynamics subcycle did not reach its third RK stage")
    if witness is not None:
        witness.check("the subcycle returned")
    return _CudaDynamicsSubcycleResult(
        state=current_state,
        saved=current_diag,
        diagnostics=diagnostics,
        mass_flux_u=final_flux_u,
        mass_flux_w=final_flux_w,
        modified_theta_dynamics_rate=final_modified_theta_dynamics_rate,
        stage_physics_tendencies=physics_tendencies,
    )


def _step_device_v841(
    self, physics_tendencies: Any | None = None, *,
    physics_stage_callback: Any | None = None,
    physics_post_transport_callback: Any | None = None,
    physics_mass_loading_count: int | None = None,
    acoustic_output_callback: Any | None = None,
) -> CudaDeviceStepResult | CudaV841PhysicsStepCandidate:
    """Run resident v8.4.1 fields with one final four-byte safety check."""

    if self.v841_context is None:
        raise RuntimeError("v8.4.1 device context is missing")
    from .config_v841 import V841MpasColumnPhysicsConfig

    full_physics = isinstance(self.config, V841MpasColumnPhysicsConfig)
    physics_lane = None
    phase_one_provenance = None
    if full_physics and physics_tendencies is None:
        raise ConfigurationRefusal(
            "held_physics_tendencies",
            None,
            "the full-physics lane must compute and validate phase one before RK",
            "step_device_with_physics(CudaHeldMpasPhysicsTendenciesV841)",
        )
    if not full_physics and physics_tendencies is not None:
        raise ConfigurationRefusal(
            "held_physics_tendencies",
            "provided",
            "a dry v8.4.1 config cannot be relabelled by supplying physics arrays",
            "V841MpasColumnPhysicsConfig()",
        )
    cp = self.cp
    validation_flag = cp.zeros((1,), dtype=cp.int32)
    column_flag = self._column_flag_v841(validation_flag)
    if self.regional_v841 is not None:
        # driver.py:3085-3089 -- mpas_atm_core.F:735-781 reads lbc_in and
        # re-forms the boundary tendencies at the start of any step whose
        # clock reached an interval end, before any dynamics.
        self.regional_v841.begin_step(self.atmosphere.state)
    step_witness = None
    shares_start_levels = self._shares_start_levels()
    if shares_start_levels:
        # mem/state-levels: native MPAS keeps two time levels; the
        # private image of time level 1 here was a third.  Nothing in the
        # step writes the resident level in place: the subcycles read it
        # (see _advance_dynamics_subcycle_v841), transport reads the old
        # scalars and density and writes fresh stage blocks, the
        # post-transport callbacks write the CANDIDATE (current/carried,
        # recovered fresh) and read outer_state, and the step publishes a
        # new atmosphere rather than filling the resident one.  The one
        # in-place writer of a start-level array is the scalar clamp (and
        # the post-transport scalar fill) when transport does NOT rebind
        # .scalars, so the scalar block keeps its private image exactly
        # then.
        #
        # With subcycle graphs attached the resident level can be the
        # graph's own result buffers, which the first subcycle's replay
        # overwrites.  Every read of the start level up to that replay
        # happens first (the step-start solve, the moist coefficients,
        # and the graph's staging copy of the subcycle inputs, all on
        # this stream), and after it the step reads only outer_saved.rho
        # (transport's old density) and the scalar block.  So with graphs
        # the density alone keeps its private image; rho_theta, rho_u,
        # rho_w and the seven time-level-1 diagnostics are bound.
        graphs = getattr(self, "subcycle_graphs", None)
        transport_rebinds_scalars = (
            bool(self.config.config_scalar_advection)
            and int(self.atmosphere.state.scalars.shape[0]) > 0
        )
        outer_saved = self._bind_state(
            self.atmosphere.state,
            copy_scalars=not transport_rebinds_scalars,
            copy_rho=graphs is not None,
        )
        time_level_one = self._bind_saved(self.atmosphere.saved)
        if graphs is None and _StateLevelsWitness.enabled():
            resident_state = self.atmosphere.state
            resident_saved = self.atmosphere.saved
            step_witness = _StateLevelsWitness(
                cp, "resident time level 1",
                rho=resident_state.rho, rho_theta=resident_state.rho_theta,
                rho_u=resident_state.rho_u, rho_w=resident_state.rho_w,
                scalars=resident_state.scalars,
                **{f"saved.{f.name}": getattr(resident_saved, f.name)
                   for f in fields(resident_saved)},
            )
    else:
        outer_saved = self._copy_state(self.atmosphere.state)
        time_level_one = self._copy_saved(self.atmosphere.saved)
    if self.regional_v841 is not None:
        self.regional_v841.bind_state_rho(outer_saved.rho)
    physics_contract_sha256 = None
    scalar_names: tuple[str, ...] = ()
    moist_coefficients = None
    if full_physics:
        from .cuda_physics_v841 import (
            CUDA_PHYSICS_V841_CONTRACT_SHA256,
            CudaHeldMpasPhysicsTendenciesV841,
            CudaPhaseOneExecutionProvenanceV841,
        )

        if not isinstance(
            physics_tendencies, CudaHeldMpasPhysicsTendenciesV841
        ):
            raise TypeError(
                "full physics requires CudaHeldMpasPhysicsTendenciesV841"
            )
        if physics_tendencies.contract_sha256 != (
            CUDA_PHYSICS_V841_CONTRACT_SHA256
        ):
            raise ValueError("held physics contract digest changed")
        # The row the RUN selected, not the frozen lane's: the scalar
        # block's own width decides which declared row this is, and the
        # dynamics, the preparation and the seam all read the same one.
        run_row = arwen_model_row(self.config)
        if int(outer_saved.scalars.shape[0]) != run_row.n_species():
            raise ValueError(
                f"{run_row.scheme_name!r} declares "
                f"{run_row.n_species()} scalars and the state carries "
                f"{int(outer_saved.scalars.shape[0])}"
            )
        physics_tendencies.validate(
            n_vert_levels=self.nlev,
            n_cells=self.ncells,
            n_edges=self.nedges,
            n_scalars=run_row.n_species(),
        )
        if float(physics_tendencies.time_seconds) != float(
            outer_saved.time_seconds
        ):
            raise ValueError(
                "held physics time must equal the candidate start exactly: "
                f"{physics_tendencies.time_seconds} != {outer_saved.time_seconds}"
            )
        phase_one_provenance = physics_tendencies.execution_provenance
        if not isinstance(
            phase_one_provenance, CudaPhaseOneExecutionProvenanceV841
        ):
            raise TypeError("held physics lost typed phase-one provenance")
        physics_lane = _v841_physics_receipt_lane(
            self.config, phase_one_provenance
        )
        physics_contract_sha256 = CUDA_PHYSICS_V841_CONTRACT_SHA256
        scalar_names = run_row.names()
        moist_coefficients = self._compute_moist_dynamics_coefficients_v841(
            outer_saved.scalars,
            scalar_names=scalar_names,
            validation_flag=column_flag,
        )
    outer_dt = float(self.config.config_dt)
    dynamics_splits = int(self.config.config_dynamics_split_steps)
    dynamics_schedule = RKSchedule.from_mpas(
        outer_dt,
        order=self.config.config_time_integration_order,
        acoustic_substeps=self.config.config_number_of_sub_steps,
        dynamics_splits=dynamics_splits,
    )
    scalar_schedule = RKSchedule.from_mpas(
        outer_dt,
        order=self.config.config_time_integration_order,
        acoustic_substeps=self.config.config_number_of_sub_steps,
        dynamics_splits=1,
    )
    lean_diagnostics = diagnostics_lifetime_lean()
    diagnostics = None
    if not lean_diagnostics:
        diagnostics = self.horizontal.solve_diagnostics(
            outer_saved.rho,
            outer_saved.rho_u,
            dt=outer_dt,
            apvm_upwinding=self.config.config_apvm_upwinding,
            normal_velocity=time_level_one.normal_velocity,
            rk_step=3,
        )
    # A limited-area MPAS suite run (the post-transport callback with its
    # Registry mass-loading count) loads the air with every moist species
    # exactly as the global suite route does (atm_compute_moist_coefficients,
    # mpas_atm_time_integration.F:2125-2139, has no limited-area branch).
    # The regional qv-only path below stays for the dycore's own regional
    # runs, which carry one species.  THE BREAKAGE THIS PREVENTS: with
    # Thompson's condensate the regional path would weigh qv alone.
    regional_suite_loading = (
        self.regional_v841 is not None
        and physics_mass_loading_count is not None
    )
    if (
        self.regional_v841 is not None
        and not regional_suite_loading
        and moist_coefficients is None
        and bool(getattr(self.config, "config_moist_physics", False))
    ):
        # driver.py:3090-3105 -- formed once per outer step from the
        # step-start scalars and reused by every dynamics subcycle.
        moist_coefficients = self.regional_v841.moist_coefficients(
            outer_saved.scalars
        )
    if (self.regional_v841 is None or regional_suite_loading) and moist_coefficients is None:
        # Native atm_srk3 calls atm_compute_moist_coefficients on EVERY
        # step (mpas_atm_time_integration.F:2125-2139), physics suite
        # 'none' included: qtot/cqw/cqu enter dpdz, the Euler w and u
        # pressure terms, the implicit coefficients and the acoustic
        # pressure gradient.  Without them a physics-off run carrying
        # water vapour integrated the dry equations against native's
        # moist ones.  With physics off native's Registry activates only
        # moist-group species (qc..qg need a scheme package; number
        # concentrations need Thompson, which is the physics config), so
        # every carried species loads the air.  On a dry state qtot=0,
        # cqu=cqw=1 and every product/divide is exact: dry bits are kept.
        moist_coefficients = self._compute_moist_dynamics_coefficients_v841(
            outer_saved.scalars,
            scalar_names=None,
            # Registry moist group ends before Thompson number carriers;
            # mpas_atm_time_integration.F:2125-2139, Registry.xml:1705-1747.
            n_mass_loading=(int(outer_saved.scalars.shape[0])
                if physics_mass_loading_count is None
                else int(physics_mass_loading_count)),
            validation_flag=column_flag,
        )
    current = outer_saved
    carried = time_level_one
    _subcycle_stage_cb = physics_stage_callback
    from .turbo_controls import fwd_speed_enabled as _fwd_dyc_hoist
    if (
        _fwd_dyc_hoist()
        and getattr(self, "subcycle_graphs", None) is not None
        and _subcycle_stage_cb is not None
        and physics_tendencies is None
        and self.les_dissipation is None
    ):
        _cb_self = getattr(_subcycle_stage_cb, "__self__", None)
        if _cb_self is not None and getattr(_cb_self, "iau", None) is None:
            if diagnostics is not None:
                _diag_for_cb = diagnostics
            else:
                from types import SimpleNamespace as _SNS
                _, _rho_edge_cb, _ = self.horizontal._edge_state(
                    current.rho, current.rho_u, carried.normal_velocity
                )
                _diag_for_cb = _SNS(h_edge=_rho_edge_cb)
            if _density_after_sources(self) and getattr(_cb_self, "budget", None) is None:
                # The sources' own round may leave its fence to the first sub-step (samehost_v842.exchange_sources).
                self.halo_exchanger_v841.open_round = []
            physics_tendencies = _subcycle_stage_cb(
                rk_step=1,
                dynamics_substep=1,
                state=current,
                saved=carried,
                diagnostics=_diag_for_cb,
            )
            _subcycle_stage_cb = None
    split_flux_u_sum = None
    split_flux_w_sum = None
    final_modified_theta_dynamics_rate = None
    for _subcycle in range(dynamics_splits):
        if self.regional_v841 is not None:
            # The in-step offset of every driving interpolation is
            # dt_dynamics*(substep-1) + rk_timestep (F:491-551 through
            # regional_v841.dynamics_time_offset); the substep index is
            # one-based, as in driver.py's loop.
            self.regional_v841.begin_dynamics_substep(_subcycle + 1)
        final_modified_theta_dynamics_rate = None
        _is_last_sub = (_subcycle == dynamics_splits - 1)
        _has_hx = self.halo_exchanger_v841 is not None
        _flux_accum_box = [split_flux_u_sum, split_flux_w_sum, False] if _has_hx else None
        # Only pass halo-specific kwargs on multi-card runs so single-card CUDA graph keys stay invariant (M5).
        _post_cb_issues_p = bool(getattr(physics_post_transport_callback, "_issues_round_p_first", False))
        _halo_sub_kwargs = (
            {
                "is_final_subcycle": _is_last_sub,
                "keep_final_theta_m": bool(full_physics or not _post_cb_issues_p),
                "split_flux_accum": _flux_accum_box,
            }
            if _has_hx
            else {}
        )
        result = self._advance_dynamics_subcycle_v841(
            current,
            time_level_one=carried,
            initial_diagnostics=diagnostics,
            schedule=dynamics_schedule,
            outer_dt=outer_dt,
            validation_flag=validation_flag,
            physics_tendencies=physics_tendencies,
            moist_coefficients=moist_coefficients,
            physics_stage_callback=_subcycle_stage_cb,
            dynamics_substep=_subcycle + 1,
            **_halo_sub_kwargs,
            **({"acoustic_output_callback": acoustic_output_callback}
               if acoustic_output_callback is not None and
               _is_last_sub else {}),
            # Lean: each substep forms its start solve and skips its
            # unread stage-3 solve, so no diagnostics set is held here
            # across a substep, the scalar transport or the physics.
            **({"final_diagnostics": False} if lean_diagnostics and not (
                getattr(self.config, "config_scalar_eddy_mix", False) and
                _is_last_sub) else {}),
        )
        if _subcycle_stage_cb is not None:
            physics_tendencies = result.stage_physics_tendencies
        current = result.state
        carried = result.saved
        diagnostics = result.diagnostics
        final_modified_theta_dynamics_rate = (
            result.modified_theta_dynamics_rate
        )
        if _flux_accum_box is not None and _flux_accum_box[2]:
            split_flux_u_sum, split_flux_w_sum = _flux_accum_box[0], _flux_accum_box[1]
            _flux_accum_box.clear()
        else:
            split_flux_u_sum = accumulate_split_flux_cuda_v841(
                result.mass_flux_u,
                split_flux_u_sum,
                kernel_cache=self.cache,
            )
            split_flux_w_sum = accumulate_split_flux_cuda_v841(
                result.mass_flux_w,
                split_flux_w_sum,
                kernel_cache=self.cache,
            )
        _flux_accum_box = None
        del result
    if split_flux_u_sum is None or split_flux_w_sum is None:
        raise RuntimeError("v8.4.1 dynamics subcycle loop did not execute")
    _eddy_h_edge = (
        diagnostics.h_edge
        if (getattr(self.config, "config_scalar_eddy_mix", False) and diagnostics is not None)
        else None
    )
    if shares_start_levels:
        # mem/state-levels: the dynamics-only arrays die with the last
        # subcycle instead of riding through transport, the ordinary
        # step's memory peak.  Nothing below reads them: transport takes
        # outer_saved, current, the split fluxes and the physics scalar
        # source; the post-transport callback takes current, carried and
        # outer_saved; the receipts take times and shapes.  Dropping a
        # reference changes no arithmetic.  The solve diagnostics are
        # 5.5 KB per column, the moist coefficients 1.1, the time-level-1
        # diagnostics 2.0 when they were a private image.  Same scope as
        # the bindings: the regional lane classifies device blocks by
        # address, so freeing earlier stays out of it until a regional
        # deck proves it.
        diagnostics = moist_coefficients = time_level_one = None
        if physics_stage_callback is not None:
            release = getattr(getattr(physics_stage_callback, "__self__", None),
                              "release_dynamics_sources", None)
            if release is not None:
                physics_tendencies = release()
    if step_witness is not None:
        step_witness.check("transport")
    split_flux_u = finish_split_flux_cuda_v841(
        split_flux_u_sum, dynamics_splits, kernel_cache=self.cache
    )
    split_flux_w = finish_split_flux_cuda_v841(
        split_flux_w_sum, dynamics_splits, kernel_cache=self.cache
    )

    del split_flux_u_sum, split_flux_w_sum
    scalar_stage_timesteps = None
    if (
        self.config.config_scalar_advection
        and current.scalars.shape[0] > 0
    ):
        if getattr(self.config, "config_scalar_eddy_mix", False):
            self._scalar_eddy_rho_edge = _eddy_h_edge
        _eddy_h_edge = None
        scalar_source = self._scalar_eddy_source(outer_saved.scalars,
            None if physics_tendencies is None else physics_tendencies.scalars)
        from .turbo_controls import (
            fast_dycore_enabled as _fast_dycore_enabled,
            fwd_speed_enabled as _fwd_speed_tr,
            should_validate as _should_validate_tr,
        )
        _regional_tr_carriers_ok = (
            outer_saved.scalars.ndim == 3
            and outer_saved.scalars.shape[0] >= 2
            and outer_saved.scalars.dtype == np.float32
            and bool(outer_saved.scalars.flags.c_contiguous)
            and (
                scalar_source is None
                or (
                    tuple(scalar_source.shape) == tuple(outer_saved.scalars.shape)
                    and scalar_source.dtype == np.float32
                    and bool(scalar_source.flags.c_contiguous)
                    and type(scalar_source) is type(outer_saved.scalars)
                    and getattr(scalar_source, "device", None) == getattr(outer_saved.scalars, "device", None)
                )
            )
        )
        # Scalar sub-steps (woof.hex.scalar_substep): a step whose scalar Courant bound passes 1 moves
        # its scalars in N sub-steps of dt/N; at or under 1 this loop runs once with the step's own arrays.
        from .scalar_substep import plan as _ss_plan
        _ss = _ss_plan(self, split_flux_w, outer_saved.rho, current.rho, scalar_schedule, uh=split_flux_u)
        _ss_old = outer_saved.scalars
        for _ss_index in range(_ss.count):
            _ss_rho0, _ss_rho1, _ss_schedule = _ss.window(_ss_index, outer_saved.rho, current.rho, scalar_schedule)
            if (
                _fast_dycore_enabled()
                and self.regional_v841 is not None
                and _fwd_speed_tr()
                and _fast_transport_rounds_ok(self.halo_exchanger_v841, int(_ss_old.shape[0]))
                and self.config.config_monotonic
                and not self.config.config_positive_definite
                and len(_ss_schedule.stages) == 3
                and _regional_tr_carriers_ok
            ):
                from .cuda_transport_fast_v841 import advance_scalars_rk3_regional_fast_v841
                fast_part_taken("the fast scalar transport")
                _tr_extents = self._rank_owned_extents_v841()
                scalar_stage = advance_scalars_rk3_regional_fast_v841(
                    self.regional_v841,
                    self.atmosphere.mesh,
                    self.v841_context,
                    _ss_old,
                    _ss_rho0,
                    _ss_rho1,
                    split_flux_u,
                    split_flux_w,
                    _ss_schedule.stages,
                    coefficients=self.coefficients,
                    fzm=self.atmosphere.vertical.fzm,
                    fzp=self.atmosphere.vertical.fzp,
                    rdzw=self.atmosphere.vertical.rdzw,
                    config_time_integration_order=self.config.config_time_integration_order,
                    config_coef_3rd_order=self.config.config_coef_3rd_order,
                    scalar_tendency=scalar_source,
                    validation_flag=column_flag,
                    owned_flag=validation_flag,
                    owned_cells=None if _tr_extents is None else _tr_extents[0],
                    halo_exchange=self.halo_exchanger_v841,
                    kernel_cache=self.cache,
                )
            elif (
                _fast_dycore_enabled()
                and _fast_transport_preflight_ok(
                    self,
                    scalar_schedule=_ss_schedule,
                    outer_scalars=_ss_old,
                    scalar_source=scalar_source,
                )
            ):
                from .cuda_transport_fast_v841 import advance_scalars_rk3_fast_v841
                fast_part_taken("the fast scalar transport")
                _tr_extents = self._rank_owned_extents_v841()
                scalar_stage = advance_scalars_rk3_fast_v841(
                    self.atmosphere.mesh,
                    self.v841_context,
                    _ss_old,
                    _ss_rho0,
                    _ss_rho1,
                    split_flux_u,
                    split_flux_w,
                    _ss_schedule.stages,
                    coefficients=self.coefficients,
                    fzm=self.atmosphere.vertical.fzm,
                    fzp=self.atmosphere.vertical.fzp,
                    rdzw=self.atmosphere.vertical.rdzw,
                    config_time_integration_order=self.config.config_time_integration_order,
                    config_coef_3rd_order=self.config.config_coef_3rd_order,
                    scalar_tendency=scalar_source,
                    validation_flag=validation_flag,
                    column_flag=column_flag,
                    owned_cells=None if _tr_extents is None else _tr_extents[0],
                    check_finite=_should_validate_tr(),
                    halo_exchange=self.halo_exchanger_v841,
                    kernel_cache=self.cache,
                )
            else:
                if _fast_dycore_enabled():
                    from .turbo_controls import fast_part_not_taken as _not_taken_tr
                    _not_taken_tr("the fast scalar transport", (
                        "the run is not monotonic with three transport stages" if not self.config.config_monotonic
                        or self.config.config_positive_definite or len(_ss_schedule.stages) != 3 else
                        "fewer than two species, rate classes (a moving region, local time steps), or an array layout it does not take"))
                scalar_stage = cp.array(_ss_old, copy=True)
                _skip_d1_fb = bool(getattr(self.halo_exchanger_v841, "skip_d1", False))
                for stage in _ss_schedule.stages:
                    if self.halo_exchanger_v841 is not None and not (_skip_d1_fb and stage.stage == 1):
                        # Round D: the six-species stage block becomes owner truth
                        # before the stage's edge fluxes read it at ring<=2.
                        self.halo_exchanger_v841.round_transport(scalar_stage)
                    if self.regional_v841 is not None:
                        # driver.py:3186-3257: the regional split transport, with
                        # the mask-4/5 first-order edge downgrade and the
                        # specified-zone cell skip of F:4764-4861, then the
                        # per-stage boundary adjust of atm_srk3:2688-2717.
                        from .cuda_regional_forecast_v841 import (
                            advance_scalars_regional_cuda_v841,
                        )

                        # Native takes the limited routine on the last stage when
                        # EITHER switch is on (mpas_atm_time_integration.F:2953,
                        # "rk_step < 3 .or. (.not. config_monotonic .and. .not.
                        # config_positive_definite)" selects the unlimited one),
                        # as the global path does (cuda_transport_v841).  Testing
                        # config_monotonic alone left a regional run with
                        # positive_definite=True and monotonic off unlimited
                        # while its receipt recorded the switch as on.
                        if (
                            self.config.config_monotonic
                            or self.config.config_positive_definite
                        ) and stage.stage == 3:
                            transported = advance_scalar_transport_cuda_v841(
                                self.atmosphere.mesh, self.v841_context,
                                _ss_old, scalar_stage, _ss_rho0,
                                _ss_rho1, split_flux_u, split_flux_w, stage.large_timestep,
                                rk_step=3, config_scalar_advection=True,
                                config_monotonic=bool(self.config.config_monotonic),
                                config_positive_definite=bool(self.config.config_positive_definite),
                                config_split_dynamics_transport=True,
                                config_time_integration_order=self.config.config_time_integration_order,
                                config_scalar_adv_order=3, config_scalar_vadv_order=3,
                                config_coef_3rd_order=self.config.config_coef_3rd_order,
                                coefficients=self.coefficients, fzm=self.atmosphere.vertical.fzm,
                                fzp=self.atmosphere.vertical.fzp, rdzw=self.atmosphere.vertical.rdzw,
                                validation_flag=column_flag, indices_prevalidated=True,
                                rho_old_prevalidated=True, kernel_cache=self.cache,
                                config_apply_lbcs=True,
                                bdy_mask_cell=self.regional_v841.bdy_mask_cell,
                                bdy_mask_edge=self.regional_v841.bdy_mask_edge,
                                garbage_cell=int(self.regional_v841.padded.garbage_cell),
                                bind_density_pool=self.regional_v841.bind_state_rho,
                                # Round E on N ranks, as on the global path: the
                                # limiter reads both endpoint cells' scale factors
                                # at owned seam edges.  One card has no exchanger.
                                halo_exchange=self.halo_exchanger_v841,
                                **({} if scalar_source is None else {"scalar_tendency": scalar_source}),
                            )
                            scalar_stage = transported.scalars
                            self.regional_v841.bdy_adjust_scalars(scalar_stage, stage.stage)
                            self._validate_finite_scalars_v841(scalar_stage, validation_flag)
                            continue
                        scalar_stage, _target = advance_scalars_regional_cuda_v841(
                            self.regional_v841,
                            self.atmosphere.mesh,
                            self.v841_context,
                            _ss_old,
                            scalar_stage,
                            _ss_rho0,
                            _ss_rho1,
                            split_flux_u,
                            split_flux_w,
                            stage.large_timestep,
                            coefficients=self.coefficients,
                            fzm=self.atmosphere.vertical.fzm,
                            fzp=self.atmosphere.vertical.fzp,
                            rdzw=self.atmosphere.vertical.rdzw,
                            rk_step=stage.stage,
                            config_time_integration_order=self.config.config_time_integration_order,
                            config_coef_3rd_order=(
                                self.config.config_coef_3rd_order
                            ),
                            validation_flag=column_flag,
                            scalar_tendency=scalar_source,
                        )
                        self.regional_v841.bdy_adjust_scalars(
                            scalar_stage, stage.stage
                        )
                        self._validate_finite_scalars_v841(scalar_stage, validation_flag)
                        continue
                    transported = advance_scalar_transport_cuda_v841(
                        self.atmosphere.mesh,
                        self.v841_context,
                        _ss_old,
                        scalar_stage,
                        _ss_rho0,
                        _ss_rho1,
                        split_flux_u,
                        split_flux_w,
                        stage.large_timestep,
                        rk_step=stage.stage,
                        config_scalar_advection=True,
                        config_monotonic=self.config.config_monotonic,
                        config_positive_definite=self.config.config_positive_definite,
                        config_split_dynamics_transport=True,
                        config_time_integration_order=self.config.config_time_integration_order,
                        coefficients=self.coefficients,
                        fzm=self.atmosphere.vertical.fzm,
                        fzp=self.atmosphere.vertical.fzp,
                        rdzw=self.atmosphere.vertical.rdzw,
                        config_scalar_adv_order=3,
                        config_scalar_vadv_order=3,
                        config_coef_3rd_order=self.config.config_coef_3rd_order,
                        validation_flag=column_flag,
                        indices_prevalidated=True,
                        rho_old_prevalidated=True,
                        kernel_cache=self.cache,
                        halo_exchange=self.halo_exchanger_v841,
                        **(
                            {}
                            if scalar_source is None
                            else {"scalar_tendency": scalar_source}
                        ),
                    )
                    scalar_stage = transported.scalars
                    self._validate_finite_scalars_v841(scalar_stage, validation_flag)
            if self.halo_exchanger_v841 is not None and _ss_index + 1 < _ss.count:
                # The next pass reads the old level directly for limiter bounds.
                self.halo_exchanger_v841.round_transport(scalar_stage)
            _ss_old = scalar_stage
        _ss.close()
        if self.halo_exchanger_v841 is not None:
            if bool(getattr(self.halo_exchanger_v841, "skip_final_d", False)):
                if not (
                    physics_post_transport_callback is not None
                    and bool(getattr(physics_post_transport_callback, "_issues_round_p_first", False))
                ):
                    from .partition_executor_v841 import ExecutorError
                    raise ExecutorError(
                        "skip_final_d=True requires an immediate-Round-P post_transport callback"
                    )
            else:
                # Final D round: the last stage's transported scalars become
                # owner truth on the halo BEFORE phase-2 consumes the halo columns.
                self.halo_exchanger_v841.round_transport(scalar_stage)
        current.scalars = scalar_stage
        scalar_stage_timesteps = tuple(
            stage.large_timestep for stage in scalar_schedule.stages
        )
    if physics_post_transport_callback is not None:
        # Native unclamped transport handoff, dry-theta recovery, clamp,
        # microphysics and returned diagnostics; time_integration.F:2770-2816.
        physics_post_transport_callback(
            state=current, saved=carried, outer_state=outer_saved,
            modified_theta_dynamics_rate=final_modified_theta_dynamics_rate,
        )
    if (self.regional_v841 is None and not full_physics
            and physics_post_transport_callback is None):
        # atm_srk3 F:2799-2800 (DO_PHYSICS builds, every suite): negative
        # mixing ratios of every species are set to zero after transport.
        # A where-assignment, not max(): -0.0 and NaN keep native's bits.
        cp.putmask(current.scalars, current.scalars < 0, 0)
    if self.regional_v841 is not None:
        # driver.py:3259-3301, in this order: the clamp (atm_srk3:2798-2800),
        # then the specified-zone resets and the F:8238 perturbation write
        # and bdy_set_scalars, all reading the PRE-advance clock, then the
        # clock advance last. With a post-transport callback the clamp has
        # already run inside it, before microphysics, as native's
        # mpas_atm_time_integration.F:2818 does; a second clamp after TEMPO
        # is not native's (model audit D8, 15 Nov), so it runs only when no
        # callback ran, as cuda_driver_rrfs.py already does.
        if (self.config.config_moist_physics
                and physics_post_transport_callback is None):
            self.regional_v841.clamp_negative_scalars(current.scalars)
        self.regional_v841.reset_speczone_values(
            theta_m=carried.theta_m,
            rho_theta=current.rho_theta,
            rho_theta_perturbation=carried.rho_theta_perturbation,
            scalars=current.scalars,
        )
        self.regional_v841.advance_clock(outer_dt)

    gf_rate_arrays = None
    if full_physics:
        if final_modified_theta_dynamics_rate is None:
            raise RuntimeError(
                "full-physics split loop did not capture final RK dynamics heating"
            )
        rthdynten = cp.empty_like(current.rho)
        rqvdynten = cp.empty_like(current.rho)
        self._launch_physics_driver(
            "gf_dry_theta_dynamics_rate_v841_f32",
            self.ncells,
            (
                np.int32(self.nlev),
                np.int32(self.ncells),
                np.float32(np.float32(461.6) / np.float32(287.0)),
                final_modified_theta_dynamics_rate,
                carried.theta_m,
                current.scalars[0],
                rthdynten,
                rqvdynten,
                column_flag,
            ),
        )
        gf_rate_arrays = (rthdynten, rqvdynten)

    if step_witness is not None:
        step_witness.check("publish")
        step_witness = None
    deferred = getattr(self, "deferred_validation_v841", None)
    if deferred is not None:
        # A one-card full-step LTS class step (cuda_fullstep_lts_active.FullStepLtsActive): the flag is
        # read with every other class step's at the macro boundary (flush_deferred_validation_v841), so the
        # host is not held here until the card drains the step.  Breakage the deferral prevents
        # (HEX-LTS-REGRESSION-2026-10-27): this four-byte read was a device synchronize in every class step,
        # so the card idled through each step's host tail and the next class's first launches (85.5 %
        # busy on the 96 -> 3 km zoom globe against 96.5 % for the fixed step).  Nothing between the step
        # and the macro boundary is written out; a set flag refuses the macro, before any frame.
        deferred.append((validation_flag, float(outer_saved.time_seconds)))
        validation_value = 0
        validation_seconds = 0.0
    elif _forecast_checks_active():
        # Inside an MPAS-physics forecast loop (runtime_v842), the word goes through deferred_checks_v842,
        # as cuda_driver_rrfs has done since cb2ae586: reduced on the device now, copied to pinned memory
        # at the step's flush, inspected when it lands.  The forecast still stops with this
        # FloatingPointError at most one step later and before any output (before_output/prefer_earlier).
        # THE COST THIS ENDS (rrfs review 2026-10-29, conus3km 8 cards): the shared driver serves the
        # 44c0849 RRFS row and MPAS-A v8.4.2, and it read this word with a blocking copy every step, so each
        # rank's host waited for its card to drain the whole step (dycore + TEMPO tail) before it could queue
        # the next step's outer physics and post its halo rounds; HB15 ran 863.8 ms/step at 77.6 % busy
        # against 688.4 ms for the old pin, whose RRFS driver defers the same word.  Outside a forecast
        # (replays, referee helpers, the ArWen route) the word is read at once, with the ranges, as before.
        from .mpasphys.deferred_checks_v842 import defer
        refused_clock = float(outer_saved.time_seconds)
        defer(validation_flag,
              lambda value: ("v8.4.1 CUDA validation flag refused the outer step before publish: "
                             f"flag={value}, time_seconds={refused_clock}"),
              error=FloatingPointError)
        validation_value = 0
        validation_seconds = 0.0
    else:
        from .turbo_controls import defer_validation_word as _defer_word
        if _defer_word(
            validation_flag,
            site="hexcore.dycore_step_validation",
            message=(
                "v8.4.1 CUDA validation flag refused the outer step before publish: "
                f"time_seconds={float(outer_saved.time_seconds)}"
            ),
            error_cls=FloatingPointError,
        ):
            validation_value = 0
            validation_seconds = 0.0
        else:
            validation_started = time.perf_counter()
            validation_value = int(cp.asnumpy(validation_flag)[0])
            validation_seconds = time.perf_counter() - validation_started
    if validation_value != 0:
        invalid_ranges = {}
        for name in ("rho", "rho_theta", "rho_u", "scalars"):
            values = getattr(current, name)
            invalid_ranges[name] = {
                "min": float(cp.nanmin(values).item()),
                "max": float(cp.nanmax(values).item()),
                "nonfinite": int(cp.count_nonzero(~cp.isfinite(values)).item()),
            }
        raise FloatingPointError(
            "v8.4.1 CUDA validation flag refused the outer step before publish: "
            f"flag={validation_value}, time_seconds={outer_saved.time_seconds}, "
            f"candidate_ranges={invalid_ranges}"
        )
    validation_transfer = TransferStats(
        int(validation_flag.nbytes), validation_seconds
    )
    current.time_seconds = outer_saved.time_seconds + outer_dt
    dynamics_tendencies = None
    if full_physics:
        assert gf_rate_arrays is not None
        dynamics_tendencies = CudaV841GfDynamicsTendencies(
            rthdynten=gf_rate_arrays[0],
            rqvdynten=gf_rate_arrays[1],
            time_seconds=current.time_seconds,
        )
        dynamics_tendencies.validate(
            cp=cp, n_vert_levels=self.nlev, n_cells=self.ncells
        )
    result_atmosphere = DeviceAtmosphere(
        self.atmosphere.mesh,
        current,
        self.atmosphere.vertical,
        self.atmosphere.reference,
        carried,
        self.atmosphere.terrain,
        self.atmosphere.h2d,
    )
    compile_manifest = self.cache.compile_manifest()
    dynamics_stage_timesteps = tuple(
        stage.large_timestep for stage in dynamics_schedule.stages
    )
    if full_physics:
        assert physics_tendencies is not None
        assert physics_contract_sha256 is not None
        assert dynamics_tendencies is not None
        held_validation = physics_tendencies.validation_d2h
        assert phase_one_provenance is not None
        gwdo_validation = phase_one_provenance.gwdo_validation_d2h
        candidate_d2h = _sum_transfer_stats(
            held_validation,
            validation_transfer,
            gwdo_validation,
        )
        assert physics_lane is not None
        receipt = CudaV841PhysicsStepReceipt(
            evidence=physics_lane["candidate_evidence"],
            configuration=dict(self.configuration),
            configuration_sha256=self.configuration_sha256,
            authority_ruler=None,
            authority_ruler_sha256=None,
            frozen_source=V841_CUDA_SOURCE,
            t0_diagnostics_source=self.t0_diagnostics_source,
            stage_acoustic_steps=tuple(
                stage.acoustic_steps for stage in dynamics_schedule.stages
            ),
            start_time_seconds=outer_saved.time_seconds,
            end_time_seconds=current.time_seconds,
            h2d=self.h2d,
            d2h=candidate_d2h,
            compile_manifest=compile_manifest,
            compile_manifest_sha256=canonical_sha256(compile_manifest),
            layout_contract=dict(CUDA_LAYOUT_CONTRACT),
            source_release="v8.4.1",
            dynamics_split_steps=dynamics_splits,
            dynamics_timestep_seconds=outer_dt / dynamics_splits,
            dynamics_stage_timesteps=dynamics_stage_timesteps,
            scalar_transport_stage_timesteps=scalar_stage_timesteps,
            split_flux_reduction=SPLIT_FLUX_REDUCTION,
            authority_nonclaims=physics_lane["authority_nonclaims"],
            bulk_physics_contract_sha256=physics_contract_sha256,
            bulk_physics_tendencies_applied=True,
            physics_components=physics_lane["physics_components"],
            physics_cadences_seconds=_v841_physics_cadences(self.config),
            gwd_scheme=physics_lane["gwd_scheme"],
            gwd_evidence=(
                None
                if physics_lane["gwd_evidence"] is None
                else dict(physics_lane["gwd_evidence"])
            ),
            phase_one_execution_provenance=phase_one_provenance,
            gwdo_validation_d2h=gwdo_validation,
            scalar_order=scalar_names,
            held_tendency_time_seconds=float(
                physics_tendencies.time_seconds
            ),
            held_tendency_validation_d2h=held_validation,
            dycore_validation_d2h=validation_transfer,
            phase2_validation_d2h=None,
            final_commit_validation_d2h=None,
            moist_dynamics_coefficients_applied=True,
            moist_dynamics_scalar_order=arwen_model_row(self.config).names(),
            moist_dynamics_negative_qv_policy=(
                V841_MOIST_DYNAMICS_NEGATIVE_QV_POLICY
            ),
            moist_dynamics_source=V841_MOIST_DYNAMICS_SOURCE,
            moist_dynamics_source_sha256=(
                V841_MOIST_DYNAMICS_SOURCE_SHA256
            ),
            post_wsm6_h_diabatic_reapplied=False,
            composite_committed=False,
            final_authority_claim=False,
        )
        candidate = CudaV841PhysicsStepCandidate(
            atmosphere=result_atmosphere,
            dynamics_tendencies=dynamics_tendencies,
            receipt=receipt,
        )
        self._pending_v841_physics_candidate = candidate
        return candidate

    receipt = CudaV841StepReceipt(
        evidence=CUDA_V841_IMPLEMENTED_UNLINKED_EVIDENCE,
        configuration=dict(self.configuration),
        configuration_sha256=self.configuration_sha256,
        authority_ruler=None,
        authority_ruler_sha256=None,
        frozen_source=V841_CUDA_SOURCE,
        t0_diagnostics_source=self.t0_diagnostics_source,
        stage_acoustic_steps=tuple(
            stage.acoustic_steps for stage in dynamics_schedule.stages
        ),
        start_time_seconds=outer_saved.time_seconds,
        end_time_seconds=current.time_seconds,
        h2d=self.h2d,
        d2h=validation_transfer,
        compile_manifest=compile_manifest,
        compile_manifest_sha256=canonical_sha256(compile_manifest),
        layout_contract=dict(CUDA_LAYOUT_CONTRACT),
        source_release="v8.4.1",
        dynamics_split_steps=dynamics_splits,
        dynamics_timestep_seconds=outer_dt / dynamics_splits,
        dynamics_stage_timesteps=dynamics_stage_timesteps,
        scalar_transport_stage_timesteps=scalar_stage_timesteps,
        split_flux_reduction=SPLIT_FLUX_REDUCTION,
        authority_nonclaims=CUDA_V841_AUTHORITY_NONCLAIMS,
    )
    return CudaDeviceStepResult(result_atmosphere, receipt)


#: Kernels of the pinned dycore units that evaluate a binary64 powf or cosf/sinf. Their files are part of the admitted
#: kernel set and are never edited; a default run compiles their text in binary32 under a key of its own, and with them
#: every other kernel of the same text.
_BINARY64_KERNELS = frozenset(("recover_cells_f32", "reference_wind_edge_v841_f32", "mixing_scaling_f32"))
_DEFINES_ONE = re.compile(r"\bvoid\s+(?:" + "|".join(sorted(_BINARY64_KERNELS)) + r")\s*\(")

#: Why an rrfs_* suite does not take the fast dynamics.
FORK_KEEPS_ITS_DYNAMICS = ("this suite runs the dynamics of its reference, NOAA's fork of MPAS 8.3.1, which have one "
                           "form; they compute in binary32")


@functools.lru_cache(maxsize=32)
def holds_a_binary64_kernel(source: str) -> bool:
    """Whether ``source`` defines one of :data:`_BINARY64_KERNELS` and holds the GNU powf replica, which the engine's
    binary32 pass cannot read (woof.hex.cuda_driver's text and the GNU mesh scaling's)."""
    return "mpas_native_powf_positive(" in source and _DEFINES_ONE.search(source) is not None


def runs_its_fork(driver: Any) -> bool:
    """Whether ``driver`` runs the dynamics of an rrfs_* suite, NOAA's fork of MPAS 8.3.1."""
    from .config_rrfs import RRFSDryDycoreConfig
    return isinstance(getattr(driver, "config", None), RRFSDryDycoreConfig)


def _compile_in_binary32(cache: Any) -> None:
    """Have ``cache`` compile every kernel of a text that defines one of :data:`_BINARY64_KERNELS` from that text's
    binary32 form (mpasphys.binary32_source).

    THE BREAKAGE THIS PREVENTS (0.7.15's candidate, hrrrv5 on a zoom globe): the other kernels of woof.hex.cuda_driver
    were compiled from the text as written. The engine's binary32 pass (woof.fp32) cannot read its GNU powf replica,
    so it compiled the whole text as written, and the run said that euler_w_f32, vertical_u_flux_f32 and
    vertical_u_finish_f32 stay in binary64. Under the fast options none of them holds a binary64 instruction, and their
    instructions from the binary32 text are the same; the replica sat in the image unlaunched."""
    if cache is None or getattr(cache, "_binary32_kernels", False):
        return
    from .mpasphys.binary32_source import default_text
    original = cache.raw_kernel

    def raw_kernel(name, source, *, module_key, options=()):
        if name in _BINARY64_KERNELS or (isinstance(source, str) and holds_a_binary64_kernel(source)):
            text = default_text(source)
            if text is not source:
                return original(name, text, module_key=module_key + ".binary32", options=options)
        return original(name, source, module_key=module_key, options=options)

    cache.raw_kernel = raw_kernel
    cache._binary32_kernels = True


def install_fast_driver_methods(driver: CudaDryDycoreDriver) -> None:
    """Bind the fast v8.4.1 dycore methods, a default run's, onto a live driver instance."""
    if getattr(driver, "_fast_driver_v841_attached", False):
        return
    for owner in (driver, getattr(driver, "horizontal", None)):
        for name in ("cache", "kernel_cache"):
            _compile_in_binary32(getattr(owner, name, None))
    if runs_its_fork(driver):
        # THE BREAKAGE THIS PREVENTS (0.7.15's candidate): the methods below are MPAS 8.4's. Bound over the 8.3.1 fork
        # they took the place of its own mixing, and an rrfs_* suite stopped in its first step asking for weights that
        # only 8.4's mixing has. The fork's kernels that hold a GNU powf take their binary32 text above.
        from .turbo_controls import fast_part_not_taken
        fast_part_not_taken("the fast dynamics", FORK_KEEPS_ITS_DYNAMICS)
        driver._fast_driver_v841_attached = True
        return
    driver._advance_dynamics_subcycle_v841 = types.MethodType(_advance_dynamics_subcycle_v841, driver)
    driver._step_device_v841 = types.MethodType(_step_device_v841, driver)
    driver._fast_driver_v841_attached = True
