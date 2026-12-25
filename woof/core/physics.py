"""WRF-ordered non-timesplit physics driver.

The driver calls radiation, MM5 surface layer, Noah LSM, YSU PBL, and
cumulus in WRF order before RK3.  Physical tendencies are computed once,
converted from A-grid uncoupled rates to the dry-mass-coupled ARW
slow-tendency form, and held fixed across all three RK stages.  This follows
WRF v4.6.1
``solve_em.F``, ``module_first_rk_step_part1.F``,
``module_em.F:calculate_phy_tend`` and
``module_physics_addtendc.F:phy_bl_ten``.

``radt_minutes``, ``cudt_minutes``, and ``bldt`` use WRF minutes and zero
means every model step.  Each slot follows its own WRF driver predicate:
radiation uses the default-offset ``MOD(ITIMESTEP, STEPRA) == 1`` calendar,
while cumulus and surface/PBL use ``MOD(ITIMESTEP, STEP*) == 0``.  Every
driver also calls on the first step and when its interval is one step.

Cumulus results that carry ``nca_seconds`` additionally follow WRF's
Kain-Fritsch driver persistence (Task 6b): each column holds its stored
tendencies, RAINCV, and PRATEC while its NCA timer has time remaining
(``module_cu_kfeta.F:410-440``), RAINC accumulates ``PRATEC*DT`` on every
model step, and the timer decrements by DT per step with the stored
tendencies cleared near expiry (``solve_em.F:3558-3571`` ->
``module_physics_addtendc.F:2139-2231``).
"""

from __future__ import annotations
from woof.core.ad_seams import seam as _ad_seam
from woof.core.launch_observer import observed_elementwise as _observed_elementwise

import math
import sys
import weakref
from collections import abc as _abc
from dataclasses import dataclass, field
from functools import lru_cache
from fractions import Fraction
from typing import Mapping

import numpy as np

from woof.correct_mode import (CUMULUS_DRY_MASS_POWER, CUMULUS_HOLD_SCHEMES,
                                CUMULUS_VAPOUR_DRY_MASS_POWER, SAS_CUMULUS_SCHEMES)
from woof.wrf_exact import ENABLED as WRF_EXACT

from woof.core.mp_column_schemes import (SIX_MASS_TABLE_SCHEMES,
                                         TABLE_SCHEMES)
from woof.config import (BOULAC_PBL_SCHEME, ETA_LAYER_TKE_FIELDS, consumes_advective_forcing, P3_MP_PHYSICS, COLUMN_KERNEL_CU_SCHEMES,
                          CU_SCHEMES, RA_LW_PHYSICS_ACCEPTED, RA_SW_PHYSICS_ACCEPTED, EEPS_PBL_SCHEME, GBM_PBL_SCHEME, MYJ_PBL_SCHEME,
                          MYJ_SFCLAY_SCHEME,
                          MYNN_SFCLAY_SCHEME,
                          NOAHMP_OPTION_IDENTITY,
                          QNSE_PBL_SCHEME, QNSE_SFCLAY_SCHEME, qnse_mfshconv_active,

                          NOAHMP_OPTION_VALUES,
                          NOAHMP_OPTIONS_WITHOUT_CONSUMER,
                          MRF_PBL_SCHEME, KEPS_PBL_SCHEME, SASE_PBL_SCHEME, UW_PBL_SCHEME, RunConfig,
                          mynn_mixed_number_species,
                          mynn_mixscalars_active,
                          mynn_mixscalars_driver_value,
                          radiation_enabled, radiation_scheme_ids,
                          soil_layer_count)
from woof.core import constants as c, joined_planes
from woof.core.column_cumulus import column_kernel_spec
from woof.core.domain_step import domain_itimestep
from woof.io.history_layout import _OUTPUT_FIELDS, _SASE_FLUX_DIAG_OUTPUT
# Configuration-only predicates and name tables live in the
# runtime-free inventory module so the VRAM estimator (and every
# other caller that must stay importable without cupy) can ask them
# without paying for this module's body.  Re-exported here so every
# existing `from woof.core.physics import ...` keeps resolving.
from woof.core.physics_inventory import (
    UnroutedPhysicsSelectorError, resolve_physics_slot,
    LAND_SURFACE_SFCDIAGS_SCHEMES, sase_switch_value,
    PHYSICS_SLOT_DISPATCH,
    TEMF_PBL_STATE_3D, TEMF_PBL_STATE_2D, TEMF_SFCLAY_STATE_2D,
    TEMF_SFCLAY_INOUT, TEMF_SFCLAY_OUTPUTS,
    GBMPBL_STATE_3D,
    EEPS_PBL_STATE_3D,
    BOULAC_COLD_START, BOULAC_STATE_3D,
    MYJ_PBL_STATE_3D, MYJ_SFCLAY_FIELDS_2D,
    MFSHCONV_OUTPUTS_3D, MFSHCONV_STATE_3D, QNSE_TKE_COLD_START,
    PBL_RQI_MICROPHYSICS,
    UWPBL_DIAGNOSTICS_2D, UWPBL_DIAGNOSTICS_FULL, UWPBL_HELD_3D,
    UWPBL_STATE_2D, UWPBL_STATE_FULL, MRF_PBL_DIAGNOSTICS_2D,
    KEPS_DIAGNOSTICS_3D, KEPS_FIELDS,
    PBL_SHARED_FORCING, pbl_raw_rate_names,
    SURFACE_ENERGY_ACCUMULATORS,
    PBL_HISTORY_RATES,
    pbl_history_rates,
    CUMULUS_HISTORY_RATES, CUMULUS_HISTORY_SPECIES, history_tendency_rows,
    scm_forcing_fields,
    radiation_boundary_flux_names,
    _HMIX_K_DIAG_NAMES,
    hmix_k_diag_names,
    inactive_les_tendency_components, held_zero_cumulus_components,
    microphysics_scratch_slots,
    physics_driver_required,
    physics_enabled,
    physics_retains_ysu_output,
    physics_reuses_pbl_composition,
)
from woof.core import (cumulus_clock, health_ledger, noah_forcing,
                        noah_sfcdiags, pbl_budget, surface_humidity, tendency_coupling)
from woof.core.noah import (_F2D as NOAH_FIELDS_2D,
                             _F3D as NOAH_FIELDS_3D,
                             launch_noah, load_tables, noah_chklowq_myj,
                             pack_params)
from woof.core.microphysics import (
    MicrophysicsDiagnostics,
    validate_surface_diagnostics,
)
from woof.core.mynn_sfclay import (
    MYNN_SURFACE_OUTPUTS,
    MynnSurfaceResult,
    launch_mynn_surface_layer,
    seed_mynn_surface_first_step,
)
from woof.core.mynn_pbl_v61 import (mynn_sfclay_cold_start,
                                     pbl_fixes_active as _mynn_v61_pbl,
                                     sfclay_fixes_active as _mynn_v61_sfclay)
from woof.core.noahmp_runtime import (
    NOAHMP_DIAGNOSTICS_2D,
    NOAHMP_STATE_2D,
    NOAHMP_STATE_INT_2D,
    NOAHMP_STATE_SNOW_3D,
    NOAHMP_STATE_SNOWSOIL_3D,
    NSNOW as NOAHMP_NSNOW,
    NoahmpRuntimeParameters,
    NoahmpSolarGeometry,
    classify_noahmp_surface,
    guard_noahmp_glacier_columns,
    noahmp_cold_start,
    noahmp_lsm_step,
)
from woof.core.ruc_runtime import (
    RUC_DIAGNOSTICS_2D,
    RUC_FRACTIONAL_SEAICE_FIELDS,
    RUC_STATE_2D,
    RUC_STATE_3D,
    RucRuntimeParameters,
    ruc_cold_start,
    ruc_lsm_step,
)
from woof.core.slab import SlabParameters, launch_slab
from woof.core.surface_forcing import (
    SURFACE_PRECIPITATION_FIELDS,
    SurfacePrecipitationForcing,
)
from woof.core.mynn_pbl_runtime import (
    MYNN_PBL_DIAGNOSTICS_2D,
    MYNN_PBL_DIAGNOSTICS_INT_2D,
    MYNN_PBL_STATE_3D,
    mynn_pbl_step,
    validate_mynn_tendencies,
)
from woof.core.mynn_pbl_scratch import resolve_mynn_tile_column_chunk
from woof.core.sase import (launch_bulk_richardson_zi,
                             launch_diff_flux_diag,
                             launch_implicit_vertical_diffusion,
                             launch_moist_n2, launch_n2,
                             launch_plume_vent_flux, launch_sase_step,
                             launch_scalar_mix, launch_vent_deposit,
                             launch_vent_deposit_scale,
                             launch_vent_flux_diag)
from woof.core.sfclay import (SFCLAY_OUTPUTS, SFClayResult,
                               launch_sfclay, sfclay)
from woof.core.radiation_carriers import (
    CARRIER_SOURCE_ANALYTIC_GEOMETRY,
    CARRIER_SOURCE_DECLARED_CONSTANT,
    CARRIER_SOURCE_EXTERNAL_ARRAY,
    CARRIER_SOURCE_RADIATION_SCHEME,
    CARRIER_SOURCE_UNWRITTEN,
    SURFACE_RADIATION_POLICY_REQUIRED,
    CarrierContract, CarrierContractError, adaptive_step, consumer_carriers)
# CuPy, or None on a machine without it (woof.core.state): planning a physics selection imports this module and
# touches no card, so CuPy is needed only where the card is used.
from woof.core.state import DTYPE, DomainState, cp
# NumPy-only authority module: the SASE closure constants are single-
# sourced from it exactly as woof.core.sase does (no CPU-import cost).
from woof.verify.sase_ref import (C_K as SASE_C_K,
                                   CP_AIR as SASE_CP_AIR,
                                   E_MIN as SASE_E_MIN,
                                   prandtl_blend as sase_prandtl_blend)
from woof.core.myjpbl import (MYJ_PBL_INOUT, QNSE_PBL_INOUT,
                               myj_pbl_step, qnse_pbl_step,
                               validate_myj_pbl_outputs,
                               validate_qnse_pbl_outputs)
from woof.core.myjsfc import (MYJ_SFCLAY_INOUT, MYJ_SFCLAY_OUTPUTS,
                               launch_myj_sfclay)
from woof.core.sf_gfs import (GFS_SEA_CARRIERS, GFS_SFCLAY_OUTPUTS,
                               launch_gfs_sfclay)

from woof.core.physics_inventory import PX_SFCLAY_SEA, PX_SFCLAY_STATE
from woof.core.pxsfclay import launch_pxsfclay, launch_pxsfclay_seaice
from woof.core.shinhong import (SHINHONG_PASSENGER_OUTPUTS,
                                 SHINHONG_TKE_FLOOR,
                                 invalid_shinhong_outputs, launch_shinhong,
                                 invalid_shinhong480_outputs,
                                 launch_shinhong_480,
                                 repair_shinhong_passenger_outputs)
from woof.core.ysu import launch_ysu, validate_ysu_outputs
from woof.ingest.soil import NOAH_LAYER_THICKNESS_M


#: THE DECLARED CONSTANT downward longwave, in W m-2.  It is a number a
#: caller may TYPE.  It is not a measurement, it is not a scheme, and no
#: default hands it out: :func:`initialize_physics` takes ``glw`` with no
#: default at all, and :func:`_resolve_initial_glw` names this constant
#: for the two branches that have no longwave scheme to write one.
#:
#: DEFINED ONE LAYER DOWN, in :mod:`woof.physics_compat`, and re-exported
#: here rather than the other way round.  The config-load refusals that
#: quote the number -- ``constant_longwave_refusal`` and
#: ``radiation_off_land_surface_refusal`` -- sit there beside
#: ``CONSTANT_DOWNWARD_LONGWAVE_ACK``, the token that declares it, and
#: they have to be able to state the number without importing a CUDA
#: engine to read it.  The standalone RW-WPS preprocessing wheel is where
#: that became essential: it stages ``woof/physics_compat.py`` and
#: forbids ``woof/core/physics.py``, so a refusal that reached up here
#: for the constant raised ImportError instead of refusing.  One number,
#: one definition, owned by the layer that can ship on its own; the
#: provenance of the value is written at that definition.
#:
#: WHY 300.0 AND NOT SOMETHING BETTER.  The value is unchanged so that the
#: idealised single-column cases that have always used it keep the
#: trajectories their receipts were written against
#: (``docs/internal/plans/2026-07-14-gpuwm-phase3.md``: "constant
#: GLW=300 W/m^2 on a vegetated land column").  Making it a better number
#: would silently move every one of them; making it explicit does not move
#: any of them.
from woof.physics_compat import DECLARED_CONSTANT_GLW_WM2

#: The fill of a GLW buffer that a longwave scheme owns but has not yet
#: written (provenance "scheme") under strict WRF arithmetic, in W m-2.
#: WRF's own word for that state: the Registry allocates GLW as 0.0 and
#: wrf.exe's t=0 history frame publishes 0.0.  Nothing integrates it (the
#: radiation call of step 1 overwrites the field before any surface scheme
#: reads it); the one place it reaches is the initial history frame, which
#: under GPUWM_WRF_EXACT=1 therefore carries WRF's word.  2.9.0 wrote 300
#: at every point there, so a strict run differed from WRF at t=0 in every
#: GLW word.  Default runs keep 2.9.0's t=0 word.
SCHEME_GLW_UNWRITTEN_FILL_WM2 = 0.0

_WSM6_MINOR_DT_SECONDS = np.float32(120.0)
_FP32_SIGNIFICAND_SCALE = 1 << 24
_FP32_ONE_BITS = 0x3F800000
_MICROPHYSICS_DIAGNOSTIC_LABELS = {
    "rainnc": "RAINNC", "rainncv": "RAINNCV", "sr": "SR",
    "snownc": "SNOWNC", "snowncv": "SNOWNCV",
    "graupelnc": "GRAUPELNC", "graupelncv": "GRAUPELNCV",
    "hailnc": "HAILNC", "hailncv": "HAILNCV",
}
_MICROPHYSICS_VALIDATION_NAMES = tuple(_MICROPHYSICS_DIAGNOSTIC_LABELS)


def _wsm6_minor_loop_count(dt: float) -> int:
    """WSM6's minor-loop count for a model step (WRF ``loops``)."""
    delt = np.float32(dt)
    return max(int(np.floor(np.float32(
        delt / _WSM6_MINOR_DT_SECONDS + np.float32(0.5)))), 1)


def _wsm6_sr_roundoff_limit(
        dt: float, step_scalings: int = 0) -> tuple[np.float32, int, int]:
    """Return WRF WSM6's proven positive-sum SR roundoff envelope.

    WRF v4.6.1 forms ``SR=(SNOWNCV+GRAUPELNCV)/(RAINNCV+1e-12)``.
    The frozen numerator and total-precipitation denominator contain the
    same nonnegative components but associate their binary32 additions
    differently, so an all-frozen column may finish a few ULPs above one.

    For ``L`` WSM6 minor loops, each loop's total uses three additions, the
    snow pair uses one, each carrying accumulation uses ``L-1`` additions,
    and the final numerator and division use one rounding each.  With
    binary32 unit roundoff ``u=2^-24`` and
    ``gamma_n=n*u/(1-n*u)``, the positive-sum bound is

      B = (1+u)^3 (1+gamma_(L-1))
          / ((1-gamma_3) (1-gamma_(L-1))).

    ``step_scalings`` covers the unit-scale multiplicative operations a
    kernel applies to BOTH sides of the quotient after each step's sums.
    WSM6 and WDM6 both scale every accumulation step as WRF does,
    ``fallsum*delz/denr*dtcld*1000`` (wsm6.cu:501-515, wdm6.cu:737-751,
    and WRF module_mp_wsm6.F): four roundings on each accumulated term.
    Each such rounding moves the numerator up by at most ``(1+u)`` and the
    denominator down by at most ``(1-u)``, so the bound widens by exactly
    ``((1+u)/(1-u))^step_scalings``.  ``step_scalings=0`` prices a kernel
    that accumulates pre-scaled sediment returns, which WSM6 did until its
    2.9.0 WRF word-for-word rewrite (6cedadcb6); the envelope kept that
    stale zero, so a default forecast died at 4 ULPs over 1 against a
    3-ULP grant (SR=1.00000048, dt=90 s, one minor loop).

    The integer arithmetic below evaluates ``floor((B-1)/ULP(1))`` exactly,
    selecting the largest representable binary32 value no greater than the
    analytic bound.  It therefore admits only WRF expression-order roundoff
    and never clips or otherwise changes the scheme's SR field.  The
    ``+1e-12`` denominator is monotone and keeps any quotient near one in the
    normal range.
    """
    loops = _wsm6_minor_loop_count(dt)
    accumulation_adds = loops - 1
    scale = _FP32_SIGNIFICAND_SCALE
    if 2 * accumulation_adds >= scale:
        raise ValueError(
            "WSM6 minor-loop count is too large for the proven FP32 SR "
            f"roundoff envelope: loops={loops}")

    # Exact rational form of B after substituting u=1/scale.
    # (1+u)^s/(1-u)^s = (scale+1)^s/(scale-1)^s carries the per-step
    # scaling roundings; s=0 reproduces the historic WSM6 integers.
    numerator = ((scale + 1) ** (3 + step_scalings) * (scale - 3))
    denominator = (scale ** 2 * (scale - 6)
                   * (scale - 2 * accumulation_adds)
                   * (scale - 1) ** step_scalings)
    if numerator >= 2 * denominator:
        raise ValueError(
            "WSM6 FP32 SR roundoff bound reaches 2.0, where ULP(1) "
            f"linearity no longer applies: loops={loops}")
    scaled_delta = (numerator - denominator) * scale
    scaled_ulp = 2 * denominator
    max_ulps = scaled_delta // scaled_ulp
    upper_bits = _FP32_ONE_BITS + max_ulps
    upper = np.asarray(upper_bits, dtype=np.uint32).view(np.float32)[()]
    return upper, int(max_ulps), loops


def _my2_sr_roundoff_limit() -> tuple[np.float32, int]:
    """Milbrandt-Yau's positive-sum SR roundoff envelope (dt-independent).

    milbrandt2.cu:2327-2340 (transcribing WRF's mp_milbrandt2mom_driver
    :3676-3690) forms the SAME positive-sum quotient as WSM6 -- frozen
    components over a total that re-sums those components in a different
    association order -- but once per call from the driver's nine rate
    terms rather than accumulated across minor loops:

      rncv = fl(r1+r2+f1+f2+sn1+sn2+sn3+pe1+pe2) * m   (8 adds, 1 mult)
      num  = fl(fl(fl(sn1+sn2)*m) + fl(fl(pe1+pe2)*m)) + fl(sn3*m)

    Worst case: numerator paths carry at most (1+u)^4 (pair add, scale,
    two combining adds), the denominator at least (1-u)^9 (eight adds and
    the scale), and the division one more (1+u), so

      B = (1+u)^5 / (1-u)^9.

    The ``+1e-12`` denominator is monotone exactly as in WSM6's form.  The
    integer arithmetic evaluates ``floor((B-1)/ULP(1))`` exactly, the same
    selection rule as :func:`_wsm6_sr_roundoff_limit`.
    """
    scale = _FP32_SIGNIFICAND_SCALE
    numerator = (scale + 1) ** 5 * scale ** 4
    denominator = (scale - 1) ** 9
    scaled_delta = (numerator - denominator) * scale
    scaled_ulp = 2 * denominator
    max_ulps = scaled_delta // scaled_ulp
    upper_bits = _FP32_ONE_BITS + max_ulps
    upper = np.asarray(upper_bits, dtype=np.uint32).view(np.float32)[()]
    return upper, int(max_ulps)


def _wsm7_sr_roundoff_limit(dt: float) -> tuple[np.float32, int, int]:
    """WSM7/WDM7 hail-expression SR envelope (mp_physics=24/26).

    kernels/wsm7.cu and kernels/wdm7.cu:763-802 form WRF's
    ``sr = (tstepsnow + tstepgraup + tstephail) / (rainncv + 1e-12)``
    (module_mp_wsm7.F:921-922, module_mp_wdm7.F:1029-1066): per
    minor loop the total ``(((f1+f2)+f3)+f4)+fc`` takes FOUR additions
    and the snow pair ``f2+fc`` one, every return is scaled as
    ``((x*delz/denr)*dtcld)*1000`` (four roundings on each side of the
    quotient), each of the four accumulators carries ``L-1`` additions,
    the numerator combines three accumulators (two additions) and the
    division rounds once.  With binary32 unit roundoff ``u`` and
    ``gamma_n = n*u/(1-n*u)``::

      B = (1+u)^4 ((1+u)/(1-u))^4 (1+gamma_(L-1))
          / ((1-gamma_4) (1-gamma_(L-1)))

    Hail adds one rounding to the total sum and one to the final frozen
    sum compared with WSM6/WDM6. For one minor loop B admits 8 ULPs
    above one, versus 7 for their two-frozen-accumulator expression.
    The four scaling roundings alone do not describe this difference.

    The integer arithmetic below evaluates this bound exactly as
    ``floor((B-1)/ULP(1))``, the selection rule of
    :func:`_wsm6_sr_roundoff_limit`.  It admits WRF expression-order
    roundoff only and never clips the scheme's SR field.
    """
    loops = _wsm6_minor_loop_count(dt)
    accumulation_adds = loops - 1
    scale = _FP32_SIGNIFICAND_SCALE
    if 2 * accumulation_adds >= scale:
        raise ValueError(
            "WSM7 minor-loop count is too large for the proven FP32 SR "
            f"roundoff envelope: loops={loops}")
    numerator = (scale + 1) ** 8 * (scale - 4)
    denominator = (scale ** 3 * (scale - 1) ** 4 * (scale - 8)
                   * (scale - 2 * accumulation_adds))
    if numerator >= 2 * denominator:
        raise ValueError(
            "WSM7 FP32 SR roundoff bound reaches 2.0, where ULP(1) "
            f"linearity no longer applies: loops={loops}")
    scaled_delta = (numerator - denominator) * scale
    scaled_ulp = 2 * denominator
    max_ulps = scaled_delta // scaled_ulp
    upper_bits = _FP32_ONE_BITS + max_ulps
    upper = np.asarray(upper_bits, dtype=np.uint32).view(np.float32)[()]
    return upper, int(max_ulps), loops


#: The positive-sum SR expression family (1.9.1 D2).  Audit of every
#: kernel that writes SR (``grep 'sr\[' woof/core/kernels/*.cu``):
#:
#: * wsm6.cu:519 and wdm6.cu:754 form the IDENTICAL expression
#:   ``sr = (snowncv + graupelncv) / (rainncv + 1e-12)`` accumulated
#:   across the same ``floor(dt/120+0.5)`` minor-loop split, and both
#:   scale every accumulation step as WRF does
#:   (``fallsum*delz/denr*dtcld*1000``, four roundings per side:
#:   wsm6.cu:501-515, wdm6.cu:737-751), priced by the ``step_scalings``
#:   term.  1.9.0 granted the envelope to mp=6 only, so WDM6's own
#:   WRF-expression-order SR killed a healthy run at its first
#:   frozen-dominated column.  2.9.0 rewrote WSM6 to WRF's accumulation
#:   but left mp=6 at zero scalings (the pre-scaled kernel's bound), so
#:   a default hex forecast died at 4 ULPs over 1 against 3 allowed.
#: * milbrandt2.cu:2340 (mp=9) forms the same positive-sum quotient once
#:   per call; :func:`_my2_sr_roundoff_limit` derives its envelope.
#: * morrison.cu (mp=10, the WRF v4.6.1 transcription) is NOT a member:
#:   WRF's ``SR = SNOWRT/(PRECRT+1E-12)`` sums SIGNED fallout components,
#:   so no roundoff envelope bounds it (WRF itself returns SR < 0 and
#:   SR > 1 on stress columns).  woof.core.morrison.bound_snow_ratio
#:   holds the forecast path's SR to [0, 1] before it reaches this check,
#:   so Morrison keeps the tight ``upper=1.0``.
#: * nssl2_driver_support.cu:1266 (mp=18) sits outside the range check by
#:   the scheme's canonical-scratch contract (accept_microphysics).
_SR_EXPRESSION_FAMILY_STEP_SCALINGS = {6: 4, 16: 4}

# Three frozen accumulators and five fallout components, rather than the
# two/four expression above. Stock WDM7 can round SR above one in an
# all-frozen column; the old zero-ULP validator aborted healthy forecasts.
_SR_HAIL_EXPRESSION_FAMILY = frozenset((24, 26))


def _sr_roundoff_envelope(
        mp_physics: int, dt: float) -> tuple[np.float32, int, int]:
    """(upper, max_ulps, minor_loops) for the scheme's SR validator.

    Keyed on expression-family membership (see
    :data:`_SR_EXPRESSION_FAMILY_STEP_SCALINGS` and
    :data:`_SR_HAIL_EXPRESSION_FAMILY`), not on one scheme id:
    every kernel that forms SR with WSM6's positive-sum expression owns
    the proven roundoff envelope, and everything else keeps the tight
    ``[0, 1]`` range.
    """
    from woof.physics_registry import column_microphysics_binding
    binding = column_microphysics_binding(mp_physics)
    if binding is not None and 'sr_sum_additions' in binding:
        numerator_adds, denominator_adds = binding['sr_sum_additions']
        # Nonnegative sum paths plus the final division. This admits only
        # expression-order rounding in an all-frozen SR quotient, without
        # clipping the field or admitting a physical snow fraction above one.
        scale = _FP32_SIGNIFICAND_SCALE
        num = (scale + 1) ** (numerator_adds + 1) * scale ** denominator_adds
        den = (scale - 1) ** denominator_adds * scale ** (numerator_adds + 1)
        max_ulps = ((num - den) * scale) // (2 * den)
        bits = _FP32_ONE_BITS + max_ulps
        upper = np.asarray(bits, dtype=np.uint32).view(np.float32)[()]
        return upper, int(max_ulps), 0
    step_scalings = _SR_EXPRESSION_FAMILY_STEP_SCALINGS.get(mp_physics)
    if step_scalings is not None:
        return _wsm6_sr_roundoff_limit(dt, step_scalings)
    if mp_physics == 9:
        upper, max_ulps = _my2_sr_roundoff_limit()
        return upper, max_ulps, 0
    if mp_physics in _SR_HAIL_EXPRESSION_FAMILY:
        return _wsm7_sr_roundoff_limit(dt)
    return np.float32(1.0), 0, 0


#: The snow ratio's upper bound under default numerics.
#: THE BREAKAGE IT PREVENTS (3.0.15 under woof hex, 15 km at 127 levels on 16 cards): TEMPO keeps the exact 1.0 above,
#: and its frozen fraction is a quotient of two sums taken in different orders, so an all-frozen column can round a few
#: ULPs over one. The range check then ended the forecast at 11,160 s, on a value that names no failure of the state.
#: Under default numerics the check is a bug detector, not a proof of rounding order: anything within a thousandth of one
#: is one. Strict numerics keeps each scheme's proved envelope. Negative and non-finite values stop both.
_SR_DEFAULT_UPPER = np.float32(1.001)


def _sr_upper(envelope: np.float32) -> np.float32:
    """The bound the validator holds SR to: the scheme's envelope, or :data:`_SR_DEFAULT_UPPER` under default numerics."""
    from woof.core.regional_speed import strict_requested
    if strict_requested():
        return envelope
    return max(np.float32(envelope), _SR_DEFAULT_UPPER)




def resolve_physics_dispatch(cfg) -> dict[str, str | None]:
    """Selector name -> runner method for every surface/LSM/PBL slot."""
    # sf_ocean_physics joined the table with the ocean mixed layer (2.9.1);
    # a configuration object that predates it (a test double, an older
    # restored config) has the ocean model off.  Every other selector must
    # be present.
    return {selector: resolve_physics_slot(
                selector, getattr(cfg, selector) if selector != "sf_ocean_physics"
                else getattr(cfg, selector, 0))
            for selector in PHYSICS_SLOT_DISPATCH}



#: von Karman constant (WRF share/module_model_constants.F ``karman``),
#: consumed by the SASE flux-consistent lower-boundary e source.
KARMAN = 0.4

#: MYJ's cold-start TKE_MYJ: WRF's ``epsq2``, the value MYJPBLINIT's
#: non-restart block writes into the whole column
#: (module_bl_myjpbl.F:1725, share/module_model_constants.F:92 "initial
#: TKE").  A literal rather than an import of
#: :data:`woof.verify.myj_ref.EPSQ2` because core must not depend on the
#: verification tree (the Shin-Hong precedent in
#: :mod:`woof.core.state`); the two are gated equal in
#: ``tests/test_myj_port.py``.
MYJ_TKE_COLD_START = 0.2

#: SPLIT SUBGRID-FLUX DIAGNOSTIC row table (cfg.sase_flux_diag): the
#: implicit-solve scalar rows that carry a recorded K_v flux, mapped to
#: their buffer key and their UNIT factor.  ``1.0`` keeps the row's own
#: units, so the qv row is recorded in kg m-2 s-1 directly; CP_AIR turns
#: a theta row [K kg m-2 s-1] into a heat flux [W m-2] -- the exact
#: inverse of the model's own theta-row convention, whose surface
#: deposit is dt*HFX/(rho1*CP_AIR*thick_0).  Both POSITIVE UPWARD.  The
#: qc/qi rows are deliberately absent: the registered question is the
#: vapour and heat budget, and each extra row costs another
#: (nz+1, ny, nx) plane per frame.
_SASE_FLUX_DIAG_ROWS = {"dqv": ("fqv_diff", 1.0),
                        "dtheta": ("fth_diff", float(SASE_CP_AIR))}

#: Cumulus schemes whose only condensate tendencies are cloud water and,
#: where the moist package carries QI, cloud ice: original Tiedtke (6) and
#: New Tiedtke (``module_cu_ntiedtke.F:514-524``) and Grell 3D, whose G3DRV writes
#: RQCCUTEN and RQICUTEN and no rain or snow category
#: (``module_cu_g3.F:541-572``).
_CUMULUS_QC_QI_SCHEMES = frozenset({5, 6, 14, 16, 93, 94})


def _cumulus_optional_tendency_components(
        cfg: RunConfig) -> tuple[str, ...]:
    """Canonical KF moisture categories for the configured MP phase mode.

    NEW TIEDTKE BRANCHES OUT BEFORE THE PHASE LOGIC.  This function applied
    Kain-Fritsch's category rules to every non-zero ``cu_physics``, and at
    16 that would ask the scheme for ``rqr`` -- and, on a separate-ice-snow
    package, ``rqs`` -- which it does not produce.  ``cu_ntiedtke_post_run``
    forms exactly six tendency fields (``module_cu_ntiedtke.F:514-524``):
    theta, qv, qc, qi, u and v.  There is no separate rain or snow
    category, so the optional set is ``rqi`` and nothing else, and only
    where the moist package carries QI at all.

    The ice predicate is the tree's existing one rather than a new list:
    ``PBL_RQI_MICROPHYSICS`` already answers "does this package carry QI",
    and asking it twice in two different ways is how the two answers drift.

    AN EARLY RETURN, DELIBERATELY, AND THIS IS THE ONE SITE OF THE SEVEN
    THAT SITS ON A PATH GRELL-FREITAS EXECUTES (review).  The body
    below applies Kain-Fritsch's category rules to EVERY non-zero
    ``cu_physics``, so ``cu_physics = 3`` is getting ``rqr`` today.  That
    is the KF-logic-for-everyone shape catalogued in section 10 and it is
    DELIBERATE UNTOUCHED SCOPE, not an oversight: restructuring this into
    a per-scheme dispatch is tidier and is exactly how the 3 path would
    acquire an accidental difference while New Tiedtke was being landed.
    Improving Grell-Freitas underneath a live campaign is the owner's decision,
    not a side effect of this port.

    Branching above the existing body leaves the 1 and 3 paths textually
    untouched, so GF's inertness here is visible by inspection -- and is
    measured anyway, because a formula and the thing it describes agreeing
    proves they agree, not that either is right.
    """
    if not cfg.cu_physics:
        return ()
    if cfg.cu_physics in COLUMN_KERNEL_CU_SCHEMES:
        return ()
    if cfg.cu_physics == 7 or cfg.cu_physics in _CUMULUS_QC_QI_SCHEMES:
        return ("rqi",) if cfg.mp_physics in PBL_RQI_MICROPHYSICS else ()
    from woof.core.column_cumulus import COLUMN_CUMULUS_SCHEMES
    if cfg.cu_physics in COLUMN_CUMULUS_SCHEMES:
        # The column-table schemes form WRF's six SAS tendencies (theta,
        # qv, qc, qi, u, v; module_cu_nsas.F:267-303): no rain or snow
        # category, and qi only where the package carries QI.
        return ("rqi",) if cfg.mp_physics in PBL_RQI_MICROPHYSICS else ()
    if cfg.cu_physics == 99:
        # The previous Kain-Fritsch folds by F_QR/F_QI/F_QS from the moist
        # package (module_cu_kf.F:297-325), not by KF-eta's phase mode.
        from woof.core.kf import kf_old_tendency_components

        return kf_old_tendency_components(cfg.mp_physics)
    from woof.core.kf import KFPhaseMode, kf_phase_mode_for_microphysics

    phase_mode = kf_phase_mode_for_microphysics(cfg.mp_physics)
    components = ["rqr"]
    if phase_mode == KFPhaseMode.SEPARATE_ICE_SNOW:
        components.extend(("rqi", "rqs"))
    elif phase_mode == KFPhaseMode.SEPARATE_SNOW:
        components.append("rqs")
    if (cfg.cu_physics == 3 and "rqi" not in components
            and cfg.mp_physics in PBL_RQI_MICROPHYSICS):
        # Grell-Freitas hands its ice rate to every package that carries QI;
        # KF's phase rule names it only where snow is separate too.  THE
        # BREAKAGE: under P3, ISHMAEL, Ferrier-Aligo and mp 15 the held rate
        # was in the checkpoint and in no fresh driver, so a resume stopped
        # with "restart payload arrays do not cover this seam (... extra
        # ['driver/cumulus_tendencies/rqi'])".
        components.append("rqi")
    return tuple(components)


def _pbl_optional_tendency_components(cfg: RunConfig) -> tuple[str, ...]:
    """Canonical optional YSU categories for the configured moist state.

    The set is "every scheme whose moist package carries QI", because that is
    what makes WRF's ``F_QI`` true and therefore what makes
    ``module_first_rk_step_part1.F:1112`` (``CALL pbl_driver``) hand
    ``moist(...,P_QI), F_QI=F_QI`` (:1199) to the PBL driver.  ``mp_physics=28`` belongs by
    ``Registry/Registry.EM_COMMON:3036``, which declares the ``thompsonaero``
    package as ``moist:qv,qc,qr,qi,qs,qg`` -- the identical moist inventory
    ``thompson`` (:3024) declares.  Gated by
    ``tests/test_physics.py::test_the_pbl_rqi_budget_admits_28``.

    ``mp_physics=50`` (P3) belongs too: ``Registry.EM_COMMON:3038`` declares
    the ``p3_1category`` package as ``moist:qv,qc,qr,qi``, so ``F_QI`` is
    true even though P3 carries no snow or graupel -- the predicate is about
    QI's presence in the moist array, not about the frozen inventory.
    """
    ice = (("rqi",)
           if cfg.bl_pbl_physics and cfg.mp_physics in PBL_RQI_MICROPHYSICS
           else ())
    from woof.core.physics_inventory import PBL_OPTIONAL_TENDENCIES
    return ice + PBL_OPTIONAL_TENDENCIES.get(cfg.bl_pbl_physics, ())


def microphysics_cold_start(state: DomainState, cfg: RunConfig) -> dict:
    """WRF ``mp_init``: the microphysics scheme's ONE-TIME per-domain setup.

    ``phys/module_physics_init.F:1635`` calls ``mp_init`` from ``phy_init``,
    and ``mp_init``'s ``CASE (THOMPSONAERO)`` arm (``:4522-4538``) calls
    ``thompson_init``.  This is the seam :func:`initialize_physics` reaches
    it through; the work itself lives in
    :func:`woof.core.microphysics.microphysics_init`, which returns ``{}``
    for every scheme with no domain-construction step.

    NAMED ``*_cold_start`` deliberately, matching :func:`ruc_cold_start` and
    :func:`noahmp_cold_start`: it is the third one-time, per-domain scheme
    initialisation ``initialize_physics`` performs, and it is the same KIND
    of thing -- not a tendency, not idempotent in general, run once before
    the first step where ``module_physics_init.F`` runs it.

    The name is also essential for ``tools/health_field_census.py``, which
    replaces every ``*_cold_start`` in this module with a no-op so its
    host-array (NumPy-bound) sweep never executes a kernel.  That
    substitution is sound here for exactly the reason the census records for
    the other two: this writes only into ``nwfa``/``nifa``/``nwfa2d``, which
    ``DomainState`` has already allocated, and creates no ``fields`` key, so
    the descriptor inventory is identical with and without it.

    The inner call is resolved through the MODULE rather than a from-import
    so it stays observable: ``tests/test_physics.py`` counts it across a real
    multi-step integration to prove the once-per-domain property.
    """
    from woof.core import microphysics as _microphysics

    return _microphysics.microphysics_init(state, cfg)


def microphysics_scheme_sr_available(mp_physics: int) -> bool:
    """Whether the configured scheme produces WRF's SR (frozen fraction).

    WRF's first-RK surface call supplies the SCHEME's own SR to the land
    surface model for every precipitating scheme that computes one, and runs
    Noah with ``FRPCPN=.true.`` when it does.  ``mp_physics=0`` has no scheme
    and therefore no SR, and woof falls back to WRF's own no-SR proxy
    (``T(kts) <= 273.15``).

    ``mp_physics=28`` produces SR exactly as ``mp_physics=8`` does:
    ``phys/module_microphysics_driver.F``'s ``CASE (THOMPSONAERO)`` arm
    (:1029) binds ``SR=SR`` into ``mp_gt_driver`` at :1091, the same argument
    ``CASE (THOMPSON)`` binds at :1259.  Before this predicate existed the
    three land-surface runners spelled the set ``(1, 6, 8, 10, 18)``, so an
    mp=28 domain silently substituted the temperature proxy AND ran Noah with
    ``frpcpn=False``.  Gated by ``tests/test_physics.py::
    test_the_land_surface_seam_takes_28s_own_sr_not_a_temperature_proxy``.

    Kessler (1) is deliberately included even though it produces SR = 0
    everywhere: WRF's Kessler is warm-rain by construction, so the zero is
    the scheme's answer and falling back to air temperature would freeze cold
    rain the scheme says is liquid.

    ``mp_physics=3`` (WSM3) binds ``SR=sr`` in its driver arm
    (module_microphysics_driver.F:2245) and forms it as
    ``snowncv/(rainncv+1.e-12)`` (module_mp_wsm3.F:621).

    ``mp_physics=50`` and ``51`` (P3) belong for the same reason mp=28 does: its WRF
    driver arm binds ``SR=SR`` (module_microphysics_driver.F:1592) and the
    wrapper computes it as the solid-to-total precipitation ratio
    ``pcprt_sol/(pcprt_liq+pcprt_sol+1.e-12)`` (module_mp_p3.F:898).

    ``mp_physics=5`` (Ferrier-Aligo) belongs as well: its driver arm binds
    ``SR=SR`` (module_microphysics_driver.F:2618) and EGCP01DRV sets it to
    the frozen share of the surface precipitation
    (module_mp_fer_hires.F:970-974).
    """
    if int(mp_physics) in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 18, 24, 26, 27, 28, 29, 30, 38, 40, 50, 51, 52, 53, 56, 95) + TABLE_SCHEMES:
        return True
    from woof.microphysics_schemes import scheme as _named_scheme
    named = _named_scheme(mp_physics)
    return bool(named is not None and named.sr_available)


def _composed_optional_tendency_components(
        cfg: RunConfig) -> tuple[str, ...]:
    """Union of optional moisture categories entering the RK target."""
    members = (set(_pbl_optional_tendency_components(cfg))
               | set(_cumulus_optional_tendency_components(cfg)))
    return tuple(name for name in ("rqr", "rqi", "rqs") if name in members)


def _as_2d(value, shape, name: str, *, dtype=DTYPE) -> cp.ndarray:
    array = cp.asarray(value, dtype=dtype)
    try:
        array = cp.broadcast_to(array, shape)
    except ValueError as exc:
        raise ValueError(f"{name} shape {array.shape} is not broadcastable "
                         f"to surface shape {shape}") from exc
    return cp.ascontiguousarray(array)


def _as_soil(value, shape, name: str, *, layers: int) -> cp.ndarray:
    """Broadcast a soil input onto ``(layers, ny, nx)``.

    ``layers`` is required.  It used to default to 4, which meant a caller
    that forgot it silently allocated Noah's geometry for whichever scheme
    was selected.  Every call site resolves it from
    :func:`woof.config.soil_layer_count`.
    """
    array = cp.asarray(value, dtype=DTYPE)
    if array.shape == (layers,):
        array = array[:, None, None]
    try:
        array = cp.broadcast_to(array, (layers, *shape))
    except ValueError as exc:
        raise ValueError(f"{name} shape {array.shape} is not broadcastable "
                         f"to soil shape {(layers, *shape)}") from exc
    return cp.ascontiguousarray(array)


def _model_clock_dt(cfg) -> float:
    """WRF's model-clock ``dt`` for clock-defined cumulus arithmetic.

    KF's driver formulas (0.5*DT hold boundary, NINT(NCA/DT) expiry,
    RAINC += PRATEC*DT) are defined on the model clock; the reference case
    compatibility integrator advances internal substeps
    (``cfg.clock_dt > cfg.dt``), the same idiom handled by
    ``lateral_boundary_clock_dt`` and the clock-scaled diff_6th factor.
    """
    clock_dt = float(getattr(cfg, "clock_dt", 0.0) or 0.0)
    return clock_dt if clock_dt > 0.0 else float(cfg.dt)


def _physics_interval_seconds(minutes: float, dt: float) -> float:
    """WRF STEPBL/STEPRA rounding: max(nint(minutes*60/dt), 1)."""
    if minutes <= 0.0:
        return float(dt)
    steps = max(int(np.floor(minutes * 60.0 / dt + 0.5)), 1)
    return steps * float(dt)


def _physics_period_seconds(minutes: float, cfg) -> float:
    """The requested adaptive period or WRF's fixed-clock rounded interval."""
    if bool(getattr(cfg, "use_adaptive_time_step", False)) and minutes > 0.0:
        return float(Fraction(str(minutes)) * 60)
    return _physics_interval_seconds(minutes, _model_clock_dt(cfg))


def _physics_interval_steps(minutes: float, dt: float | Fraction) -> int:
    """WRF ``MAX(NINT(minutes*60/dt), 1)`` interval in model steps.

    Integer-tick generalization (Phase-5 architecture section C): an
    exact-rational ``fractions.Fraction`` dt divides EXACTLY and rounds
    the exact quotient as Fortran NINT does (half away from zero), so
    ``cudt = 5`` at a 45 s step is 7 steps, as wrf.exe runs it; the
    loader says so (:func:`woof.experiment.wrf_physics_cadences`).  A
    float dt keeps WRF's REAL rounding (phys/module_physics_init.F
    STEPRA/STEPCU) bitwise for every frozen single-domain profile;
    ``woof.core.clock.resolve_clock`` asserts both paths agree per
    domain (F14 single timing authority).
    """
    if minutes <= 0.0:
        return 1
    if isinstance(dt, Fraction):
        steps = Fraction(str(minutes)) * 60 / dt
        return max(int(steps + Fraction(1, 2)), 1)
    return max(int(np.floor(minutes * 60.0 / dt + 0.5)), 1)


def _radiation_step_due(itimestep: int, stepra: int,
                        radt_minutes: float, ra_call_offset: int = 0) -> bool:
    """WRF radiation fixed-step predicate, including its call phase.

    WRF v4.7.1 ``module_radiation_driver.F:1113-1130``. Adaptive timing
    overrides this predicate, as in the native driver.
    """
    return (itimestep == 1 or radt_minutes == 0.0 or stepra == 1
            or itimestep % stepra == 1 + ra_call_offset)


def _cumulus_step_due(itimestep: int, stepcu: int,
                       cudt_minutes: float) -> bool:
    """WRF cumulus fixed-step predicate (driver lines 832-849)."""
    return (itimestep == 1 or cudt_minutes == 0.0 or stepcu == 1
            or itimestep % stepcu == 0)


def satmedmf_held_scalar_names(cfg, state) -> tuple[str, ...]:
    """Extra-scalar rates CCPP TKE-EDMF holds across a positive bldt.

    Empty at bldt=0 (every step replaces them before any read, so they are
    rebuilt, not carried) and for every other PBL.  Otherwise tke_edmf and
    each transported species outside qv/qc/qr/qi and the passive tracers,
    exactly the dictionary ``PhysicsDriver._run_satmedmf`` returns.  The
    restart manifest carries these names (woof/io/restart.py).
    """
    if int(getattr(cfg, "bl_pbl_physics", 0) or 0) != 901 or float(cfg.bldt) == 0.0:
        return ()
    from woof.core.moist import extra_moist_species
    from woof.core.passive_tracer_contract import TRACER_NAMES
    skip = ("qv", "qc", "qr", "qi", "tke_edmf") + tuple(TRACER_NAMES)
    return ("tke_edmf",) + tuple(name for name in extra_moist_species(state)
                                 if name not in skip)


def _surface_pbl_step_due(itimestep: int, stepbl: int,
                          bldt_minutes: float,
                          due_override: bool | None = None) -> bool:
    """Shared WRF surface/PBL fixed-step predicate, which is modulo zero."""
    if due_override is not None:
        return bool(due_override)
    return (itimestep == 1 or bldt_minutes == 0.0 or stepbl == 1
            or itimestep % stepbl == 0)


def _validated_array(value, shape: tuple[int, ...], name: str) -> cp.ndarray:
    """Validate one scheme output and return a contiguous FP32 device view.

    The finite check runs through :func:`woof.core.health_ledger.check_finite`
    so that a caller who has installed a ledger keeps the reduction and loses
    only the blocking read.  It matters more here than the count of sites
    suggests: this is the per-ARRAY validator, and a radiation- or
    cumulus-due step walks it a dozen times, so a due step was a dozen
    pipeline drains that the whole-step profile never saw because it never
    profiled a due step.
    """
    array = cp.asarray(value, dtype=DTYPE)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not health_ledger.check_finite(
            array, site=f"validated:{name}",
            message=f"{name} contains a non-finite value"):
        raise FloatingPointError(f"{name} contains a non-finite value")
    return cp.ascontiguousarray(array)


def _trusted_canonical_array(
        value, target, shape: tuple[int, ...], name: str) -> cp.ndarray:
    """Validate a native scheme-owned alias without a device reduction."""
    if value is not target:
        raise ValueError(f"{name} must be the canonical PhysicsDriver array")
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    if value.dtype != DTYPE:
        raise TypeError(f"{name} must be float32, got {value.dtype}")
    if not value.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    return value


@_ad_seam('physics._checked_array')
def _checked_array(value, shape: tuple[int, ...], name: str) -> cp.ndarray:
    """Copy one scheme output into an owned, contiguous FP32 device array."""
    return _validated_array(value, shape, name).copy()


def _native_microphysics_diagnostics(
        result: MicrophysicsDiagnostics,
        targets: MicrophysicsDiagnostics,
        slots: Mapping[str, str],
        shape: tuple[int, ...]) -> bool:
    """Whether a scheme returned the driver's exact canonical FP32 arrays."""
    for name in _MICROPHYSICS_VALIDATION_NAMES:
        value = getattr(result, name)
        if name not in slots:
            if value is not None:
                return False
            continue
        target = getattr(targets, name)
        if (value is not target or not isinstance(value, cp.ndarray)
                or value.shape != shape or value.dtype != DTYPE
                or not value.flags.c_contiguous):
            return False
    return True


def _validate_native_microphysics(
        result: MicrophysicsDiagnostics,
        slots: Mapping[str, str],
        sr_upper: np.float32,
        status: cp.ndarray,
        labels: Mapping[str, str] | None = None, *,
        native_signed_sr_ratio: bool = False) -> tuple[str | None, bool, bool]:
    """Validate canonical scheme outputs with one kernel and one readback.

    ``labels`` opts the readback into :mod:`woof.core.health_ledger`: it is
    the caller's display names, and supplying them is what lets this site
    build the refusal the CALLER would have built, at a drain, without a
    blocking copy here.  All three returned values are error-only -- nothing
    downstream of a healthy step reads them -- which is why deferring them
    cannot move a forecast byte.
    """
    from woof.core import health_ledger

    sr = result.sr
    active = sum(
        1 << bit for bit, name in enumerate(_MICROPHYSICS_VALIDATION_NAMES)
        if name in slots)
    if native_signed_sr_ratio:
        active |= 1 << 31
    values = tuple(
        getattr(result, name) if name in slots else sr
        for name in _MICROPHYSICS_VALIDATION_NAMES)

    def _first(flags: int) -> str | None:
        return next(
            (name for bit, name in enumerate(_MICROPHYSICS_VALIDATION_NAMES)
             if flags & (1 << bit)),
            None)

    def _describe(flags: int) -> None:
        name = _first(flags)
        note = health_ledger.deferred_note()
        if name is not None:
            raise FloatingPointError(
                f"microphysics {labels[name]} contains a non-finite "
                f"value{note}")
        # Read only on the way out: the field as it is at this drain, which a later step may have rewritten.
        low, high = float(cp.min(sr).item()), float(cp.max(sr).item())
        flat = int((cp.argmin(sr) if low < 0.0 else cp.argmax(sr)).item())
        index = tuple(int(at) for at in np.unravel_index(flat, sr.shape))
        raise ValueError(
            "microphysics SR is outside its validated range "
            f"[0, {float(sr_upper):.9g}]: now min={low:.9g}, max={high:.9g}, index={index}{note}")

    flags = validate_surface_diagnostics(
        values, active, sr_upper, status,
        describe=None if labels is None else _describe)
    return _first(flags), bool(flags & (1 << 16)), bool(flags & (1 << 17))


def _specified_mass_mask(array: cp.ndarray) -> None:
    """WRF add_a2a physical-boundary exclusion (one mass cell, all four
    sides).  WRF applies it whenever ``specified .or. nested``
    (module_physics_addtendc.F:2312-2319) -- both coupler call sites gate
    on that same OR; the periodic_x channel exemption (:2320-2321) is an
    explicit non-goal (woof has no channel mode)."""
    array[..., 0, :] = 0.0
    array[..., -1, :] = 0.0
    array[..., :, 0] = 0.0
    array[..., :, -1] = 0.0



def sase_surface_rho1(*, p1, t1, qv1):
    """Lowest-level moist air density rho1 = p1/(Rd*T1*(1 + EP_1*qv1)).

    THE shared surface density of the SASE lower-boundary seams
    (S3-11b): the identical FP32 expression factored out of
    :func:`sase_surface_e_source` (bitwise -- same operations, same
    order) so the driver computes it ONCE per due step and threads the
    one field to BOTH consumers: the surface e source and the S3-11a/b
    surface scalar-flux deposit (the theta/qv rows of the implicit
    vertical solve).  The S3-11a report obligation: the deposit and
    the e source must ride the SAME moist rho1 -- a deposit at a
    different density would silently rescale HFX/QFX against the e
    source's own buoyancy bookkeeping of the same fluxes.
    EP_1 = Rv/Rd - 1 (WRF ``ep_1``).  Strictly positive for physical
    inputs (p1 > 0, t1 > 0, qv1 >= 0) -- the authority deposit's
    rho1 > 0 contract.
    """
    ep1 = DTYPE(c.RVOVRD - 1.0)
    return p1 / (DTYPE(c.RD) * t1 * (DTYPE(1.0) + ep1 * qv1))


def sase_surface_e_source(*, ust, hfx, qfx, theta1, qv1, p1, t1, dz1,
                          rho1=None):
    """Flux-consistent lower-boundary SASE subgrid-energy production.

    Plan Task 6 / spec section 5 form, per surface cell, in m2 s-3::

        e_sfc_source = u*^3 / (kappa * 0.5*dz1) + max(B_s, 0)
        B_s  = (g / theta1) * (HFX/(rho*cp) + EP_1 * theta1 * QFX/rho)
        rho  = p1 / (Rd * t1 * (1 + EP_1 * qv1)),  EP_1 = Rv/Rd - 1

    The shear term is the neutral surface-layer production
    ``u*^3/(kappa z)`` evaluated at the lowest half level ``z = dz1/2``
    (always >= 0).  The buoyancy term is the surface kinematic
    virtual-heat-flux production ``(g/theta)*w'thv'_s`` with WRF's EP_1
    moisture factor, applied CONSERVATIVELY: only a positive (unstable)
    surface buoyancy flux produces e here -- a stable surface layer
    never drains e through this source (the interior stability-length
    dissipation owns that sink), so the source is non-negative by
    construction and the E_MIN floor cannot be undercut.  Inputs are
    (ny, nx) surface fields from the live post-SFCLAY state
    (UST/HFX/QFX) and the lowest atmosphere level (theta, qv, T, the
    surface interface pressure, and the lowest layer thickness).  This
    is the named seam the smoke gate introspects.

    ``rho1`` (S3-11b): the precomputed :func:`sase_surface_rho1` field
    may be threaded in so the driver's ONE density serves this source
    and the surface scalar-flux deposit alike (the S3-11a
    rho-consistency obligation); ``None`` computes the identical
    expression internally (bitwise -- the same factored function).
    """
    if rho1 is None:
        rho1 = sase_surface_rho1(p1=p1, t1=t1, qv1=qv1)
    ep1 = DTYPE(c.RVOVRD - 1.0)
    wtv = hfx / (rho1 * DTYPE(c.CP)) + ep1 * theta1 * qfx / rho1
    buoyancy = cp.maximum((DTYPE(c.G) / theta1) * wtv, DTYPE(0.0))
    shear = ust * ust * ust / (DTYPE(KARMAN) * DTYPE(0.5) * dz1)
    return shear + buoyancy


def couple_sase_w_tendency(state: DomainState, cfg: RunConfig,
                           dw: cp.ndarray) -> cp.ndarray:
    """Mass-couple the A-grid (half-level) SASE w rate to the rw_t form.

    The slow w tendency forces the coupled W = C_f(mu)*w/msft, so the
    physical rate couples with the FULL-level column mass
    ``c1f*mut + c2f`` and divides by the mass-point map factor --
    mirroring :func:`couple_ysu_tendencies`' rk_addtend_dry convention
    on the w stagger.  The half-level rate averages to interior full
    levels; the surface and model-top rows stay zero (the kinematic
    surface BC ``set_w_surface`` owns w[0], and no PBL-slot scheme
    forces either boundary row).  Specified and nested domains zero the
    physical-boundary cells exactly like the mass-point mask, which
    fires for both (WRF's add_a2a bounds); this row was specified-only
    while SASE could not run on a nest.
    """
    nz, ny, nx = state.p.shape
    full = cp.zeros((nz + 1, ny, nx), dtype=DTYPE)
    full[1:nz] = DTYPE(0.5) * (dw[:-1] + dw[1:])
    chf = (state.c1f[:, None, None] * state.total_mu()[None]
           + state.c2f[:, None, None])
    rw = chf * full
    if cfg.specified or cfg.nested:
        _specified_mass_mask(rw)
    if state.has_msf and not WRF_EXACT:
        rw = rw / state.msft[None]
    return cp.ascontiguousarray(rw)


#: Producer inputs the closure reads whose value must be STRICTLY
#: POSITIVE for its arithmetic to mean anything: the friction velocity
#: divides the surface energy source, the first-layer thickness divides
#: that source's flux convergence, and pressure and temperature enter a
#: density.  A zero or negative value in any of them is a degenerate
#: INPUT, not a closure failure, and the refusal has to say which.
_SASE_POSITIVE_PRODUCER_INPUTS = frozenset({"ust", "dz1", "p1", "t1"})

#: The same question asked of YSU's producers, answered from YSU's own
#: divisions rather than by analogy.  ``ust`` cubes into the Prandtl
#: shape factor's denominator (kernels/ysu_default.cu:535) and collapses the
#: velocity scale that divides the countergradient factor (ysu_default.cu:314,
#: 320); ``psih`` is the bare divisor of the stability parameter
#: (ysu_default.cu:300); ``znt`` divides the over-water critical Richardson
#: number (ysu_default.cu:402); ``dz1`` sets the first mass level, which the
#: entrainment depth divides by (ysu_default.cu:507); and ``p1``/``dp1`` are the
#: surface density and the first layer's mass, the latter being the
#: divisor of the surface heat source that begins the heat solve
#: (ysu_default.cu:641).  Each is a degenerate INPUT at zero, not a scheme fault.
_YSU_POSITIVE_PRODUCER_INPUTS = frozenset(
    {"ust", "znt", "psih", "dz1", "p1", "dp1"})


def _producer_forensics(
        producer_inputs: Mapping[str, cp.ndarray],
        positive: frozenset[str]) -> list[str]:
    """Name every producer input that was ALREADY degenerate, with counts.

    Called only after a rate has already failed, so its cost never
    touches the healthy path.  ``value <= 0`` is False at NaN by IEEE
    rule, so a NaN cell is reported once as non-finite rather than
    twice.  ``positive`` is the caller's own set of inputs that must be
    strictly positive, because which divisions exist is a fact about the
    consuming scheme and not something this helper can assume.
    """
    notes: list[str] = []
    for name, value in producer_inputs.items():
        if value is None:
            continue
        parts: list[str] = []
        nonfinite = int(cp.count_nonzero(~cp.isfinite(value)).item())
        if nonfinite:
            parts.append(f"{nonfinite} non-finite")
        if name in positive:
            nonpositive = int(cp.count_nonzero(value <= 0).item())
            if nonpositive:
                parts.append(f"{nonpositive} <= 0")
        if parts:
            notes.append(f"{name} ({', '.join(parts)})")
    return notes


def validate_sase_tendencies(
        rates: Mapping[str, cp.ndarray], *,
        grid_id: int | None = None,
        producer_inputs: Mapping[str, cp.ndarray] | None = None) -> None:
    """Reject non-finite SASE rates before they join the RK stack.

    FORENSIC FORM, matching the guard the other PBL-slot schemes carry
    and going one step past it.  A non-finite PBL tendency is almost
    never a fact about the tendency: it is the IMAGE of something the
    producer handed the closure -- a zero friction velocity out of the
    surface layer, a non-finite surface heat flux, a collapsed first
    layer.  The rate's name alone sends a reader to the wrong file.  So
    the refusal names the DOMAIN the rate came from and, when the caller
    hands over the producer's inputs, which of THOSE were already
    degenerate before the closure touched them -- and says so explicitly
    when none of them were, because "the closure's own arithmetic
    produced this" is the other half of the diagnosis and the one the
    reader must not have to infer from silence.

    The healthy path is unchanged: one finiteness reduction per rate,
    exactly as before, and no forensic work until one of them fails.
    """
    for name, value in rates.items():
        if bool(cp.isfinite(value).all()):
            continue
        where = "" if grid_id is None else f" on domain {grid_id}"
        detail = ""
        if producer_inputs is not None:
            notes = _producer_forensics(
                producer_inputs, _SASE_POSITIVE_PRODUCER_INPUTS)
            detail = (
                "; producer inputs already degenerate: " + ", ".join(notes)
                if notes else
                "; every producer input was finite and in range, so the "
                "closure's own arithmetic produced it")
        raise FloatingPointError(
            f"SASE returned non-finite {name} tendency{where}{detail}")



def ysu_reused_output_plan(shape3):
    """YSU's reused output buffers for WOOF_REGIONAL_YSU_REUSE: (name, shape, int32 view) in ``_YSU_OUTPUTS``
    order, which the launcher checks (kpbl right after hpbl). Before, the 2-D floats came first and kpbl and
    cloudflg last, and every fast-mode step with YSU stopped at the launcher's check."""
    from woof.core.ysu import _YSU_3D_FLOAT_OUTPUTS, _YSU_OUTPUTS

    shape2 = tuple(shape3[1:])
    return [(name, tuple(shape3) if name in _YSU_3D_FLOAT_OUTPUTS else shape2, name in ("kpbl", "cloudflg"))
            for name in _YSU_OUTPUTS]

class _YsuProducerInputs(_abc.Mapping):
    """YSU's producer-input view, materialized only when it is read.

    Every member is a view onto a field another component already owns,
    except ``dp1`` -- the first layer's pressure thickness -- which is a
    subtraction.  The guard reads this mapping only after a rate has
    already failed, so binding it costs one object per PBL step and the
    subtraction never runs on a healthy one.
    """

    __slots__ = ("_f", "_atmosphere")

    #: Surface-layer/LSM coupling fields, then the first-layer geometry.
    _NAMES = ("ust", "hfx", "qfx", "wspd", "br", "znt", "psim", "psih",
              "dz1", "p1", "dp1")

    def __init__(self, fields, atmosphere) -> None:
        self._f = fields
        self._atmosphere = atmosphere

    def __getitem__(self, key: str) -> cp.ndarray:
        f, atmosphere = self._f, self._atmosphere
        if key in ("ust", "hfx", "qfx", "wspd", "br", "znt"):
            return f[key]
        # WRF's PBL driver binds YSU's PSIM/PSIH to the full similarity
        # denominators, which the driver holds as fm/fh.
        if key == "psim":
            return f["fm"]
        if key == "psih":
            return f["fh"]
        if key == "dz1":
            return atmosphere["dz"][0]
        if key == "p1":
            return atmosphere["p_interface"][0]
        if key == "dp1":
            return atmosphere["p_interface"][0] - atmosphere["p_interface"][1]
        raise KeyError(key)

    def __iter__(self):
        return iter(self._NAMES)

    def __len__(self) -> int:
        return len(self._NAMES)


def validate_ysu_tendencies(
        ysu: Mapping[str, cp.ndarray], *,
        status: cp.ndarray | None = None,
        grid_id: int | None = None,
        producer_inputs: Mapping[str, cp.ndarray] | None = None) -> None:
    """Reject non-finite YSU output without modifying finite tendencies.

    FORENSIC FORM, the same one ``validate_sase_tendencies`` already
    carries, and for a reason this scheme learned from a field report
    rather than from theory.  A user on 1.5.2 lost an ERA5 run on its
    FIRST step to ``non-finite dtheta``, and that name is a false lead:
    the kernel writes ``dtheta`` from one solve whose only surface term
    is HFX (kernels/ysu_default.cu:641), so a non-finite HFX handed IN is
    reported as a dtheta produced OUT.  1.5 million fuzzed columns of
    finite, extreme, degenerate input never produce a non-finite rate at
    all, so when one appears an input is overwhelmingly the cause.  The
    output name alone therefore sent the reader to the PBL scheme when
    the defect was in the surface layer that fed it.  Naming the
    degenerate INPUTS is what closes that gap, and it costs nothing
    until a rate has already failed.

    WHICH output carries the poison depends on surface stability.  The
    input-poisoning sweep that found ``hfx`` was run before the sm_120
    DAZ work, so it was re-run against the shipping kernel on both
    branches, poisoning each of the 22 fixture-supplied inputs in turn:

    - STABLE (``br > 0``): the sweep's result holds exactly.  ``wstar3``
      is a literal zero (kernels/ysu_default.cu:311), so the surface buoyancy
      flux reaches nothing but ``rhs[0]`` (:641), and ``hfx`` is the
      UNIQUE input whose corruption surfaces as ``dtheta`` and nothing
      else.  That is the shape the field report described.
    - UNSTABLE (``br <= 0``): NO input has that signature.  The buoyancy
      flux sets the convective velocity scale (:307), which sets the
      mixed-layer diffusivity for momentum and moisture as well as heat,
      so a non-finite ``hfx`` poisons the whole column and the refusal
      names ``du``, first in launcher order.

    The producer detail below names ``hfx`` either way, which is the
    half the reader actually needs; only the output label moves.  Both
    branches are pinned in tests/test_ysu.py.

    ``status`` keeps the native single-readback path; the forensic work
    runs only on the failing branch of either path.
    """

    def _refuse(name: str) -> None:
        where = "" if grid_id is None else f" on domain {grid_id}"
        detail = ""
        if producer_inputs is not None:
            notes = _producer_forensics(
                producer_inputs, _YSU_POSITIVE_PRODUCER_INPUTS)
            detail = (
                "; producer inputs already degenerate: " + ", ".join(notes)
                if notes else
                "; every producer input was finite and in range, so the "
                "scheme's own arithmetic produced it")
        raise FloatingPointError(
            f"YSU returned non-finite {name} tendency{where}{detail}")

    if status is not None:
        invalid = validate_ysu_outputs(ysu, status, refuse=_refuse)
        if invalid is not None:
            _refuse(invalid)
        return
    for name, value in ysu.items():
        if not bool(cp.isfinite(value).all()):
            _refuse(name)


class _RadiationIceState:
    """The state with ``qi`` the sum of the ice classes; every other name reads and writes the state itself."""

    _own = ("_state", "qi", "qi2", "qi3", "_registered_mass_slots")

    def __init__(self, state, total) -> None:
        for name, value in zip(self._own, (state, total, None, None, ())):
            object.__setattr__(self, name, value)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_state"), name)

    def __setattr__(self, name, value) -> None:
        setattr(self._state, name, value)


def radiation_total_ice(atmosphere, state):
    """WRF module_radiation_driver.F:1284-1304: for radiation alone, whichever scheme runs, ``qi`` is the sum of a
    scheme's ice classes (P3 with two, Jensen ISHMAEL with three). A one-class state is returned as it came."""
    if getattr(state, "qi2", None) is None:
        return atmosphere, state
    from woof.core.physics_inventory import registered_ice_mass_for_radiation
    total = registered_ice_mass_for_radiation(state)
    return dict(atmosphere, qi=total), _RadiationIceState(state, total)


@_ad_seam('physics._radiation_theta_total')
def _radiation_theta_total(longwave, shortwave):
    """Keep the total; strict mode publishes the stock SW residual.

    module_radiation_driver.F:2870 stores total minus saved longwave,
    after rounding the total. The native shortwave lane can differ by a
    word even when the total heating is already exact.
    """
    total = longwave + shortwave
    if WRF_EXACT:
        shortwave[...] = total - longwave
    return total


def _radiation_driver_total(cfg, rthraten_total, longwave, shortwave, shape):
    """The RTHRATEN total the driver holds: the scheme's own, where kept.

    A scheme that keeps its pre-subtraction total (rthraten_total) has
    already replaced shortwave with the rounded residual, so LW plus
    that residual need not give the total back.  theta_m runs, and strict
    mode on dry theta too, take the kept total; the default dry-theta path
    keeps its established sum.
    """
    if rthraten_total is not None and (cfg.use_theta_m or WRF_EXACT):
        return _checked_array(rthraten_total, shape, "radiation total rthraten")
    return _radiation_theta_total(longwave, shortwave)


@dataclass
class RadiationResult:
    """Uncoupled LW/SW radiation heating plus surface radiative fluxes.

    ``rthratenlw`` and ``rthratensw`` follow WRF's separate mass-grid
    potential-temperature rates in K s-1.  The driver validates, copies, and
    holds both for diagnostics, then dry-mass-couples their sum.
    """

    rthratenlw: cp.ndarray
    rthratensw: cp.ndarray
    swdown: cp.ndarray
    glw: cp.ndarray
    # WRF radiation-driver carriers.  GSW is absorbed surface shortwave
    # evaluated with radiation-time albedo; COSZEN includes radconst's
    # half-radiation-interval hour-angle offset.  Optional defaults retain the
    # attachment API for schemes whose surface consumer needs neither.
    gsw: cp.ndarray | None = None
    coszen: cp.ndarray | None = None
    # OLR is WRF's top-of-atmosphere UPWARD longwave flux in W m-2
    # (Registry.EM_COMMON:1839, "TOA OUTGOING LONG WAVE"), the same number
    # RRTMG_LWRAD publishes from ``TOTUFLUX`` at the top level
    # (module_ra_rrtm.F:2296).  Optional because it is a property of the
    # LONGWAVE scheme, not of radiation being on: a shortwave-only pair and
    # the surface-flux analytic proxy have no top-of-atmosphere flux to
    # report, and publishing a zero for them would be a measured-looking
    # number no scheme computed.  A scheme that declares ``publishes_olr``
    # must supply it on every call; see ``PhysicsDriver._run_radiation``.
    olr: cp.ndarray | None = None
    # SWDDIR/SWDDIF, the surface direct and diffuse shortwave, from a
    # shortwave scheme that computes them (RRTMG's swdkdir/swdkdif; RTE+
    # RRTMGP's direct beam).  None from the others, for which the radiation
    # driver's own Ruiz-Arias split applies (module_radiation_driver.F:
    # 2882-2914).  SWDDIR is produced only for BEP+BEM (sf_urban_physics =
    # 3); SWDDIF for BEP+BEM and when the domain's slope_rad asks for it
    # (woof.core.topo_radiation.request_surface_diffuse).
    swddir: cp.ndarray | None = None
    swddif: cp.ndarray | None = None
    # CLDFRA, the cloud fraction this radiation call radiated through
    # (Registry.EM_COMMON:1699, ``irh``: WRF writes it to history and
    # restart).  (nz, ny, nx), 0-1: the driver's icloud=1 cal_cldfra1
    # field after the MYNN subgrid-cloud merge, the array WRF's radiation
    # driver leaves in grid%cldfra.  None from a scheme that computes no
    # cloud fraction (Dudhia alone, the analytic proxy); a scheme that
    # declares ``publishes_cldfra`` must supply it on every call.
    cldfra: cp.ndarray | None = None
    flux_diagnostics: dict[str, cp.ndarray] | None = None
    aod5503d: cp.ndarray | None = None
    aerosol2d: dict | None = None
    aodtot: cp.ndarray | None = None
    boundary_fluxes: Mapping[str, cp.ndarray] | None = None
    # The native driver retains the rounded total before publishing SW as
    # total minus LW. Reconstructing that total from the residual can lose
    # a word, so a producer may carry it separately.
    rthraten_total: cp.ndarray | None = None
    spectral_surface: dict[str, cp.ndarray] | None = None


@dataclass
class CumulusResult:
    """WRF-named rates, rain outputs, and the per-column hold duration.

    Two driver contracts share this container.  A result WITHOUT
    ``nca_seconds`` keeps the Task-1 attachment contract: the rates
    replace the held cumulus tendencies wholesale and ``rainc`` is a
    per-due-call RAINC increment consumed once.  A result WITH
    ``nca_seconds`` (the production KF adapter) must also carry
    ``pratec``, WRF's persistent convective rain rate in mm s-1
    (module_cu_kfeta.F:2504): the driver then applies WRF's per-column
    NCA persistence, ``rainc`` is a scheme-level diagnostic the driver
    does not consume, and RAINC accumulates ``pratec*dt`` every step.

    A result with ``persistent_pratec=True`` replaces rates on due calls,
    keeps momentum, and accumulates PRATEC*DT every model-clock step
    without a KF NCA hold. This is the WRF SAS driver contract.

    Frozen tendencies may be supplied only when the state owns the matching
    prognostic category.  A custom warm-rain attachment must perform its own
    source-defined, latent-energy-consistent phase closure into QC/QR and omit
    ``rqicuten``/``rqscuten``; the driver cannot reconstruct that temperature
    adjustment from already diagnosed rates.
    """

    rthcuten: cp.ndarray
    rqvcuten: cp.ndarray
    rqccuten: cp.ndarray | None = None
    rqicuten: cp.ndarray | None = None
    rqrcuten: cp.ndarray | None = None
    rqscuten: cp.ndarray | None = None
    rainc: cp.ndarray | None = None
    nca_seconds: cp.ndarray | None = None
    pratec: cp.ndarray | None = None
    persistent_pratec: bool = field(default=False, kw_only=True)
    # An optional per-model-step WRF RAINCV word. A producer supplying it
    # also owns advance_rain_clock, so the driver need not reconstruct it
    # by dividing by DT and multiplying by DT. Existing producers omit it.
    raincv: cp.ndarray | None = field(default=None, kw_only=True)
    # Native WRF bottom-to-top, one-based levels, including cold sentinels.
    cloud_base: cp.ndarray | None = field(default=None, kw_only=True)
    cloud_top: cp.ndarray | None = field(default=None, kw_only=True)
    # MOMENTUM, added for New Tiedtke and OPTIONAL so that every existing
    # adapter is unaffected.  Grell-Freitas and Kain-Fritsch as adapted
    # here return neither, so both stay None and the coupling below
    # returns exactly the zeros it always did -- inertness by
    # construction rather than by care, which is what the four
    # pre-extension baselines gate (docs/ntiedtke/PHASE2-BASELINES.md).
    #
    # New Tiedtke is the first cumulus scheme in this tree that produces
    # them: cu_ntiedtke.F90:55 sets lmfdudv = .true. as a PARAMETER, so
    # its momentum update is not a runtime option.  A scheme supplying one
    # of the pair and not the other is refused rather than silently
    # half-applied.
    rucuten: cp.ndarray | None = None
    rvcuten: cp.ndarray | None = None
    # Actual producer records that remain unused by the prognostic species.
    # Output-only: a diagnostic ice rate cannot create an ice state slot.
    history_rates: Mapping[str, cp.ndarray] | None = None
    scalar_tendencies: Mapping[str, cp.ndarray] | None = None

    cloud_fields: Mapping[str, cp.ndarray] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if (self.rucuten is None) != (self.rvcuten is None):
            raise ValueError(
                "CumulusResult carries one momentum tendency and not the "
                "other; WRF's cumulus momentum is a pair (lmfdudv guards "
                "both) and applying half of it is not a physical state")


class _NativeKFCumulusResult(CumulusResult):
    """Transient receipt for outputs owned by the exact production KF."""

    __slots__ = ("_owner",)

    def __init__(self, *, owner, **values):
        super().__init__(**values)
        self._owner = owner


_KF_VALIDATION_FIELDS = (
    "rthcuten", "rqvcuten", "rqccuten", "rqicuten",
    "rqrcuten", "rqscuten", "nca_seconds", "pratec",
)
_KF_VALIDATION_LABELS = (
    "cumulus rthcuten", "cumulus rqvcuten", "cumulus rqccuten",
    "cumulus rqicuten", "cumulus rqrcuten", "cumulus rqscuten",
    "cumulus nca_seconds", "cumulus PRATEC",
)


def _is_native_kf_result(
        result: CumulusResult, cumulus_callable, state: DomainState,
        cfg: RunConfig, shape: tuple[int, int, int]) -> bool:
    """Whether KF output provenance and metadata admit batched validation."""
    from woof.core.kf import (
        KFPhaseMode,
        KainFritsch,
        KFCumulusPotential,
        kf_old_species_for_microphysics,
        kf_phase_mode_for_microphysics,
    )

    scheme = int(cfg.cu_physics)
    producer = KFCumulusPotential if scheme == 10 else KainFritsch
    if (scheme not in (1, 10, 99)
            or type(cumulus_callable) is not producer
            or type(result) is not _NativeKFCumulusResult
            or result._owner is not cumulus_callable):
        return False
    try:
        if scheme == 10:
            # CuP publishes views of its packed held outputs. The exact
            # producer and owner receipt permit the same read-only, fused
            # finite validation as KF; the persistent driver still copies
            # every eligible rate before the next launch.
            separate_ice = getattr(state, "qi", None) is not None
            separate_snow = getattr(state, "qs", None) is not None
            if (result.rqrcuten is not None) != (getattr(state, "qr", None) is not None):
                return False
        elif scheme == 99:
            if cumulus_callable.scheme != 99:
                return False
            species = kf_old_species_for_microphysics(cfg.mp_physics)
            separate_ice, separate_snow = species.f_qi, species.f_qs
            if (result.rqrcuten is not None) != species.f_qr:
                return False
        else:
            phase_mode = kf_phase_mode_for_microphysics(cfg.mp_physics)
            separate_ice = phase_mode == KFPhaseMode.SEPARATE_ICE_SNOW
            separate_snow = phase_mode in (
                KFPhaseMode.SEPARATE_SNOW, KFPhaseMode.SEPARATE_ICE_SNOW)
    except (TypeError, ValueError):
        return False
    if ((result.rqicuten is not None) != separate_ice
            or (result.rqscuten is not None) != separate_snow
            or (getattr(state, "qi", None) is not None) != separate_ice
            or (getattr(state, "qs", None) is not None) != separate_snow):
        return False
    for name in _KF_VALIDATION_FIELDS[:6]:
        value = getattr(result, name)
        if value is None:
            if name in ("rqicuten", "rqscuten") or (
                    scheme in (10, 99) and name == "rqrcuten"):
                continue
            return False
        if (type(value) is not cp.ndarray or value.shape != shape
                or value.dtype != DTYPE or not value.flags.c_contiguous):
            return False
    surface_shape = shape[1:]
    for name in _KF_VALIDATION_FIELDS[6:]:
        value = getattr(result, name)
        if (type(value) is not cp.ndarray or value.shape != surface_shape
                or value.dtype != DTYPE or not value.flags.c_contiguous):
            return False
    return True


def _validate_native_kf_result(
        result: _NativeKFCumulusResult, state: DomainState) -> None:
    """Validate native KF arrays with one ordered device status record."""
    from woof.core.kf import validate_kf_outputs

    values = []
    active = 0
    placeholder = result.rthcuten
    for bit, name in enumerate(_KF_VALIDATION_FIELDS):
        value = getattr(result, name)
        if value is None:
            values.append(placeholder)
        else:
            values.append(value)
            active |= 1 << bit
    def _describe(flags: int) -> None:
        from woof.core import health_ledger

        for bit, label in enumerate(_KF_VALIDATION_LABELS):
            if flags & (1 << bit):
                raise FloatingPointError(
                    f"{label} contains a non-finite value"
                    + health_ledger.deferred_note())

    invalid = validate_kf_outputs(
        tuple(values), active,
        state.scratch(
            (1,), "physics_validation_status").view(cp.uint32),
        describe=_describe)
    for bit, label in enumerate(_KF_VALIDATION_LABELS):
        if invalid & (1 << bit):
            raise FloatingPointError(
                f"{label} contains a non-finite value")


def _held_zero_tendency_views(state, components):
    """One backing for structurally zero held components, never active rates.

    Radiation and held KF have components with no producer, and an inactive
    LES PBL or cumulus stack has no producer at all. Consumers only read these
    arrays (expiry may clear zero to zero). Keep the logical restart and
    streaming arrays as contiguous prefixes of one zero backing. Active and
    composed tendencies each keep their own storage.
    """
    nz, ny, nx = state.p.shape
    shapes = {name: ((nz, ny, nx + 1) if name == "ru" else
                     (nz, ny + 1, nx) if name == "rv" else (nz, ny, nx))
              for name in components}
    if not shapes:
        return {}
    shape = max(shapes.values(), key=math.prod)
    backing = cp.zeros(shape, dtype=DTYPE)
    flat = backing.reshape(-1)
    return {name: flat[:math.prod(extents)].reshape(extents)
            for name, extents in shapes.items()}


@dataclass
class PhysicsTendencies:
    """Held ARW slow tendencies plus coupled moist-scalar tendencies.

    Strict mode (``GPUWM_WRF_EXACT=1``) keeps ``ru``/``rv``/``rtheta`` in
    WRF's undivided coupled form, the words update_phy_ten adds into
    ``*_tendf``; the dycore folds them into its held tendency and takes
    rk_addtend_dry's one map-factor division over the sum
    (:func:`woof.core.dycore.prepare_fixed_tendencies`).
    """

    ru: cp.ndarray
    rv: cp.ndarray
    rtheta: cp.ndarray
    rqv: cp.ndarray
    rqc: cp.ndarray
    rqr: cp.ndarray | None = None
    rqi: cp.ndarray | None = None
    rqs: cp.ndarray | None = None
    rw: cp.ndarray | None = None

    @classmethod
    def zeros(
            cls, state: DomainState, *,
            optional_components: tuple[str, ...] = (),
            shared_zero_components: tuple[str, ...] = (),
            ) -> "PhysicsTendencies":
        nz, ny, nx = state.p.shape

        unknown = set(optional_components) - {"rqr", "rqi", "rqs", "rw"}
        if unknown:
            raise ValueError(f"unknown optional tendency components {unknown}")
        if set(shared_zero_components) - {"ru", "rv", "rtheta", "rqv", "rqc"}:
            raise ValueError("only structurally zero held components may share")
        shared = _held_zero_tendency_views(state, shared_zero_components)
        def zero(name, shape):
            return shared[name] if name in shared else cp.zeros(shape, dtype=DTYPE)
        result = cls(zero("ru", (nz, ny, nx + 1)),
                     zero("rv", (nz, ny + 1, nx)), zero("rtheta", (nz, ny, nx)),
                     zero("rqv", (nz, ny, nx)), zero("rqc", (nz, ny, nx)))
        for name in optional_components:
            shape = (nz + 1, ny, nx) if name == "rw" else (nz, ny, nx)
            setattr(result, name, cp.zeros(shape, dtype=DTYPE))
        return result

    def materialize(self, components: tuple[str, ...]) -> None:
        """Keep config-defined held categories present from time zero."""
        for name in components:
            if getattr(self, name) is None:
                value = (cp.zeros((self.rqc.shape[0] + 1,) + self.rqc.shape[1:],
                                  dtype=self.rqc.dtype)
                         if name == "rw" else cp.zeros_like(self.rqc))
                setattr(self, name, value)

    @_ad_seam('physics.PhysicsTendencies.add_to_slow')
    def add_to_slow(self, state: DomainState) -> None:
        """Add the held forward tendencies to the current RK slow slot."""
        state.ru_t += self.ru
        state.rv_t += self.rv
        state.rth_t += self.rtheta
        # Optional held z-face momentum, serialized in the same coupled
        # representation as ru/rv. Schemes without it retain None.
        rw = self.rw
        if rw is not None:
            state.rw_t += rw

    def scalar_for(self, name: str) -> cp.ndarray | None:
        base = {"qv": self.rqv, "qc": self.rqc, "qr": self.rqr,
                "qi": self.rqi, "qs": self.rqs}.get(name)
        if base is not None:
            return base
        if name == "qt":
            # Eta Ferrier (mp=95).  WRF runs ETAMPNEW with
            # adv_moist_cond = .false. (module_physics_init.F:4491), and
            # module_physics_addtendc.F then adds every condensate
            # tendency a PBL or cumulus scheme returns to the TOTAL
            # condensate scalar qt as well (:295-309, :350-364 and the
            # cumulus arms), because qt is the field the column physics
            # reads; the per-species moist tendencies alone would be
            # overwritten by the next microphysics call.  woof applies
            # the same sum: the held condensate tendencies, in WRF's add
            # order (cloud water, rain, ice, snow).
            parts = [t for t in (self.rqc, self.rqr, self.rqi, self.rqs)
                     if t is not None]
            if not parts:
                return None
            total = parts[0].copy()
            for t in parts[1:]:
                total += t
            return total
        # ``extra_scalars`` is deliberately a PLAIN attribute, never a
        # dataclass field: its restart component manifest stays unchanged,
        # and the held value is restart-REBUILT under the enforced
        # bl_mynn_mixscalars=1 => bldt=0 invariant (every compute()
        # replaces it before any read).  Producers: the MYNN mixscalars
        # lane (Stage B, stock nc/ni/nwfa/nifa), and a later wave can add
        # further species.  Empty/absent on every other path, so every
        # existing trajectory reads exactly what it read before.
        extra = getattr(self, "extra_scalars", None)
        return None if extra is None else extra.get(name)


def _mynn_wrapper_mixes_scalars(cfg: RunConfig) -> bool:
    """Whether the MYNN wrapper itself runs ``scalar_pblmix``'s diff4d.

    It stages the mp=28 qn family (woof.core.mynn_pbl_runtime
    MYNN_MIXSCALARS_QN) and solves it in its column pieces; every other
    microphysics' scalars go through the shared post-PBL arm
    (PhysicsDriver._scalar_pblmix_rates) on the EXCH_H MYNN wrote.
    """
    return int(cfg.mp_physics) == 28


def _couple_momentum_to_faces(state: DomainState, cfg: RunConfig,
                              mass_u: cp.ndarray, mass_v: cp.ndarray, *, outputs=None
                              ) -> tuple[cp.ndarray, cp.ndarray]:
    """Mass-coupled A-grid momentum rates onto C-grid faces.

    WRF ``phy_bl_ten`` uses ``add_a2c_u``/``add_a2c_v`` for momentum
    (module_physics_addtendc.F:2412-2419, :2466-2473), and
    ``rk_addtend_dry`` then divides by the staggered map factor.

    LIFTED OUT OF :func:`couple_ysu_tendencies` RATHER THAN COPIED, because
    the map-factor block below carries a correction that was MEASURED --
    128x96x49, full physics, one step, ``pbl_tendencies/rv`` the last of
    158 carriers still differing between 1 GPU and 4 -- and a second copy
    of a hard-won fix is how it comes back. Cumulus momentum is the second
    caller; ``ru``/``rv`` were zeros for every non-PBL path until New
    Tiedtke, which is the first scheme in this tree with ``lmfdudv``.
    """
    if tendency_coupling.ready(state, mass_u, mass_v):
        # Everything below as one launch, operation for operation, the
        # closure included (woof.core.tendency_coupling).
        return tendency_coupling.couple_faces(
            state, mass_u, mass_v, mask_ring=bool(cfg.specified or cfg.nested),
            open_x=bool(cfg.open_x), open_y=bool(cfg.open_y), outputs=outputs)
    # Periodic halo semantics: face f lies between cells f-1 and f; the
    # final staggered face duplicates face zero.
    ru = 0.5 * (mass_u + cp.roll(mass_u, 1, axis=2))
    ru = cp.concatenate([ru, ru[:, :, :1]], axis=2)
    rv = 0.5 * (mass_v + cp.roll(mass_v, 1, axis=1))
    rv = cp.concatenate([rv, rv[:, :1, :]], axis=1)

    # WRF's boundary-forced loop bounds omit the normal velocity faces for
    # specified .OR. nested domains.  woof has no halo cells, so zero
    # those slots.
    if cfg.specified or cfg.nested:
        ru[..., 0, :] = 0.0
        ru[..., -1, :] = 0.0
        ru[..., :, 0] = 0.0
        ru[..., :, -1] = 0.0
        rv[..., 0, :] = 0.0
        rv[..., -1, :] = 0.0
        rv[..., :, 0] = 0.0
        rv[..., :, -1] = 0.0
    else:
        if cfg.open_x:
            ru[:, :, 0] = 0.0
            ru[:, :, -1] = 0.0
        if cfg.open_y:
            rv[:, 0, :] = 0.0
            rv[:, -1, :] = 0.0

    if state.has_msf and not WRF_EXACT:
        ru = ru / state.msfu[None]
        rv = rv / state.msfv[None]
        # AND THE DIVISION UNDOES THE DUPLICATION MADE ABOVE.
        # ``msfu``/``msfv`` are staggered STATICS and their own alias slot
        # was never closed: on a window of a larger analysis it holds the
        # map factor one column/row OUTSIDE the window, not face zero's.  So
        # ``ru[..., nx] = ru[..., 0] / msfu[..., nx]`` while
        # ``ru[..., 0] = ru[..., 0] / msfu[..., 0]``, and the periodic
        # identity this function states in its own comment stops holding
        # right here.  Restoring it is what makes the coupled momentum
        # tendency survive a decomposition: a tiled run re-derives the alias
        # slot from face 0 (tilestream/spec.py:34-52) and the monolithic run
        # must agree with it.  MEASURED, 128x96x49, full physics, one step:
        # driver/pbl_tendencies/rv was the last of 158 carriers still
        # differing 1 GPU vs 4; with this it is exact.
        #
        # Closing the tendency rather than the map factor is deliberate.
        # ru/rv are CARRIERS, so a rank's copy is refreshed by the halo
        # exchange every step and this write is inert there; the map factors
        # are setup arrays that no exchange refreshes, and rewriting a
        # tile's outermost map-factor column would corrupt the outer edge of
        # its halo ring permanently.
        if not (cfg.specified or cfg.nested or cfg.open_x):
            ru[..., -1] = ru[..., 0]
        if not (cfg.specified or cfg.nested or cfg.open_y):
            rv[..., -1, :] = rv[..., 0, :]
    return ru, rv


def couple_ysu_tendencies(state: DomainState, cfg: RunConfig,
                          ysu: Mapping[str, cp.ndarray], *, out=None) -> PhysicsTendencies:
    """Mass-couple and A-grid-to-C-grid interpolate YSU rates.

    WRF ``calculate_phy_tend`` first multiplies every A-grid PBL rate by
    ``c1h*mut+c2h``.  ``phy_bl_ten`` then uses ``add_a2c_u/v`` for momentum
    and ``add_a2a`` for theta/moisture.  Finally ``rk_addtend_dry`` divides
    the forward momentum/scalar tendencies by their map factor before they
    join the working slow slot.  Moist scalar tendencies remain in coupled
    form for ``rk_update_scalar``.
    """
    dqi = ysu.get("dqi")
    mut = state.total_mu()
    if tendency_coupling.ready(
            state, ysu["du"], ysu["dv"], ysu["dtheta"], ysu["dqv"],
            ysu["dqc"], *(() if dqi is None else (dqi,)), mut=mut):
        # The mass coupling, ring mask and theta map-factor division below
        # as one launch (woof.core.tendency_coupling); the faces go through
        # the shared helper as before.
        (rtheta, rqv, rqc, rqi), mass_u, mass_v = (
            tendency_coupling.couple_mass(
                state, mut,
                [(ysu["dtheta"], True), (ysu["dqv"], True),
                 (ysu["dqc"], True), (dqi, dqi is not None)],
                theta_slot=0, mask_ring=bool(cfg.specified or cfg.nested),
                momentum=(ysu["du"], ysu["dv"]),
                outputs=(None if out is None else
                         (out.rtheta, out.rqv, out.rqc, out.rqi))))
        ru, rv = _couple_momentum_to_faces(
            state, cfg, mass_u, mass_v,
            outputs=None if out is None else (out.ru, out.rv))
        return PhysicsTendencies(ru, rv, rtheta, rqv, rqc, rqi=rqi)
    chm = (state.c1h[:, None, None] * state.total_mu()[None]
           + state.c2h[:, None, None])
    ru, rv = _couple_momentum_to_faces(state, cfg, chm * ysu["du"],
                                       chm * ysu["dv"])
    rtheta = chm * ysu["dtheta"]
    rqv = chm * ysu["dqv"]
    rqc = chm * ysu["dqc"]
    # WRF phy_bl_ten adds RQIBLTEN exactly when the moist set carries ice
    # (module_physics_addtendc.F, IF(F_QI) branch); schemes that mix ice
    # return dqi and it couples like the other moist scalars.
    rqi = None if dqi is None else chm * dqi

    # WRF's boundary-forced loop bounds omit the physical outer cell and
    # normal velocity faces for specified .OR. nested domains
    # (module_physics_addtendc.F:2312-2319 add_a2a, :2412-2419 add_a2c_u,
    # :2466-2473 add_a2c_v).  woof has no halo cells, so zero those slots.
    # add_a2a's scalar masking stays here; the momentum half moved into
    # _couple_momentum_to_faces with the faces it applies to.
    if cfg.specified or cfg.nested:
        _specified_mass_mask(rtheta)
        _specified_mass_mask(rqv)
        _specified_mass_mask(rqc)
        if rqi is not None:
            _specified_mass_mask(rqi)

    if state.has_msf and not WRF_EXACT:
        rtheta = rtheta / state.msft[None]
    return PhysicsTendencies(cp.ascontiguousarray(ru),
                             cp.ascontiguousarray(rv),
                             cp.ascontiguousarray(rtheta),
                             cp.ascontiguousarray(rqv),
                             cp.ascontiguousarray(rqc),
                             rqi=(None if rqi is None
                                  else cp.ascontiguousarray(rqi)))


@_ad_seam('physics.couple_column_tendencies')
def couple_column_tendencies(
        state: DomainState, cfg: RunConfig, *, rtheta: cp.ndarray | None = None,
        rqv: cp.ndarray | None = None, rqc: cp.ndarray | None = None,
        rqr: cp.ndarray | None = None, rqi: cp.ndarray | None = None,
        rqs: cp.ndarray | None = None, ru: cp.ndarray | None = None,
        rv: cp.ndarray | None = None,
        shared_zero_components: tuple[str, ...] = ()) -> PhysicsTendencies:
    """Dry-mass-couple mass-grid radiation/cumulus physical rates.

    Theta joins the dry slow-tendency stack and therefore receives WRF's
    mass-point map-factor division.  Moist species stay mass-coupled for
    ``rk_update_scalar``, matching :func:`couple_ysu_tendencies`.

    ``ru``/``rv`` are A-GRID momentum rates and are optional.  Omitted --
    which is every caller before New Tiedtke -- the returned stacks are the
    same zeros this function has always produced, so the extension is inert
    for Grell-Freitas and Kain-Fritsch by construction.  Supplied, they go
    through :func:`_couple_momentum_to_faces`, the SAME path YSU's momentum
    takes, so the C-grid interpolation and the measured map-factor alias
    closure are shared rather than reproduced.
    """
    nz, ny, nx = state.p.shape
    shape = (nz, ny, nx)
    mut = state.total_mu()
    rates = (rtheta, rqv, rqc, rqr, rqi, rqs)
    inputs = dict(zip(("rtheta", "rqv", "rqc", "rqr", "rqi", "rqs"), rates),
                  ru=ru, rv=rv)
    if any(name not in {"ru", "rv", "rqv", "rqc"} or inputs[name] is not None
           for name in shared_zero_components):
        raise ValueError("cannot share an active or optional tendency component")
    shared = _held_zero_tendency_views(state, shared_zero_components)
    def zero(name, extents):
        return shared[name] if name in shared else cp.zeros(extents, dtype=DTYPE)
    if tendency_coupling.ready(
            state, *(a for a in rates + (ru, rv) if a is not None), mut=mut):
        # The coupling, ring mask and theta map-factor division below as one
        # launch (woof.core.tendency_coupling); theta, qv and qc keep their
        # coupled zero stacks when absent, qr, qi and qs stay None.
        (theta, qv, qc, qr, qi, qs), mass_u, mass_v = (
            tendency_coupling.couple_mass(
                state, mut,
                [(rate, (index < 3 or rate is not None)
                        and ("rtheta", "rqv", "rqc", "rqr", "rqi", "rqs")[index] not in shared)
                 for index, rate in enumerate(rates)],
                theta_slot=0, mask_ring=bool(cfg.specified or cfg.nested),
                momentum=None if ru is None else (ru, rv)))
        qv = shared.get("rqv", qv)
        qc = shared.get("rqc", qc)
        if ru is None:
            face_u = zero("ru", (nz, ny, nx + 1))
            face_v = zero("rv", (nz, ny + 1, nx))
        else:
            face_u, face_v = _couple_momentum_to_faces(state, cfg, mass_u,
                                                       mass_v)
        return PhysicsTendencies(face_u, face_v, theta, qv, qc, qr, qi, qs)
    zero_mass = cp.zeros(shape, dtype=DTYPE)
    chm = (state.c1h[:, None, None] * state.total_mu()[None]
           + state.c2h[:, None, None])

    theta = zero_mass.copy() if rtheta is None else chm * rtheta
    qv = (shared["rqv"] if "rqv" in shared else zero_mass.copy()) if rqv is None else chm * rqv
    qc = (shared["rqc"] if "rqc" in shared else zero_mass.copy()) if rqc is None else chm * rqc
    qr = None if rqr is None else chm * rqr
    qi = None if rqi is None else chm * rqi
    qs = None if rqs is None else chm * rqs
    # WRF add_a2a fires for specified .OR. nested
    # (module_physics_addtendc.F:2312-2319).
    if cfg.specified or cfg.nested:
        for array in (theta, qv, qc):
            _specified_mass_mask(array)
        for array in (qr, qi, qs):
            if array is not None:
                _specified_mass_mask(array)
    if ru is None:
        face_u = zero("ru", (nz, ny, nx + 1))
        face_v = zero("rv", (nz, ny + 1, nx))
    else:
        face_u, face_v = _couple_momentum_to_faces(state, cfg, chm * ru,
                                                   chm * rv)
    if state.has_msf and not WRF_EXACT:
        theta = theta / state.msft[None]
    return PhysicsTendencies(
        cp.ascontiguousarray(face_u),
        cp.ascontiguousarray(face_v),
        cp.ascontiguousarray(theta), cp.ascontiguousarray(qv),
        cp.ascontiguousarray(qc),
        None if qr is None else cp.ascontiguousarray(qr),
        None if qi is None else cp.ascontiguousarray(qi),
        None if qs is None else cp.ascontiguousarray(qs))


@_ad_seam('physics._physics_exner')
def _physics_exner(pressure, *, out=None):
    """Use the existing default power, or scalar WRF power in strict mode.

    CuPy's power moved PI3D by one word and then T3D, T8W and cloud
    fraction before the first RRTMG call. Reuse WOOF's existing float32
    power routine. The live Fortran expression and first-call input dumps
    are reproduced by tools/wrf_exact_localize/thermodynamics_repro.py.
    """
    if not WRF_EXACT:
        result = (pressure / DTYPE(c.P0)) ** DTYPE(c.RCP)
        if out is not None:
            out[...] = result
            return out
        return result
    if type(pressure).__module__.split(".")[0] == "cupy":
        from woof.core.kernels import get_kernel
        pressure = cp.ascontiguousarray(pressure, dtype=DTYPE)
        if out is None:
            out = cp.empty_like(pressure)
        if (out.shape != pressure.shape or out.dtype != DTYPE
                or not out.flags.c_contiguous):
            raise ValueError("physics Exner destination must be contiguous float32 with the pressure shape")
        n = int(pressure.size)
        if n:
            get_kernel("physics_exner", "physics_exner")(
                ((n+127)//128,), (128,), (np.uint64(n), pressure, out))
        return out
    ratio = pressure / DTYPE(c.P0)
    from woof.core.noahmp_libm import powf_array
    result = np.asarray(powf_array(np.asarray(ratio, np.float32), DTYPE(c.RCP)), np.float32)
    if out is not None:
        out[...] = result
        return out
    return result
#: phy_prep's mass-point chain in one launch per call (see
#: _prepare_atmosphere_fused).  Each statement is one CuPy ufunc of the
#: unfused chain, in its order: the same float32 operation on the same
#: operands, written as the round-to-nearest intrinsic so the compiler can
#: contract nothing, and compiled by CuPy itself, so it carries the same
#: subnormal flushing as the ufuncs it replaces.
_PHY_PREP_MASS_BODY = """
temperature = __fmul_rn(theta, exner);
float q = 0.0f;
{species}
qtot = q;
float onep = __fadd_rn(1.0f, q);
float c = __fmul_rn(c1h, mu);
c = __fadd_rn(c, c2h);
layer = __fmul_rn(__fmul_rn(onep, c), dnw);
rho = __fdiv_rn(__fadd_rn(1.0f, qv_rho), alt);
"""

#: phy_prep's hydrostatic pressures, one thread per column: p_hyd_w(kte) =
#: p_top, the downward subtraction in the Fortran loop order, then the
#: interface mean -- the per-level CuPy subtract loop of the unfused chain.
_PHY_PREP_COLUMN_BODY = """
const long long ncol = (long long)ny * nx;
pint[(long long)nz * ncol + i] = ptop;
for (int k = nz - 1; k >= 0; --k)
    pint[(long long)k * ncol + i] = __fsub_rn(pint[(long long)(k + 1) * ncol + i],
                                              layer[(long long)k * ncol + i]);
for (int k = 0; k < nz; ++k)
    pres[(long long)k * ncol + i] = __fmul_rn(
        0.5f, __fadd_rn(pint[(long long)k * ncol + i],
                        pint[(long long)(k + 1) * ncol + i]));
"""

_PHY_PREP_KERNELS = {}


def _device_float32(*arrays):
    """True when every array is a float32 array of the device module this
    file runs on.  The CPU shard rebinds this module's ``cp`` to NumPy,
    which has no ElementwiseKernel (and whose arrays a cached CuPy kernel
    refuses): the fused launches then decline and the unfused statements
    run on whatever arrays they were given, as before the fusion."""
    if getattr(cp, "ElementwiseKernel", None) is None:
        return False
    return all(isinstance(a, cp.ndarray) and a.dtype == np.float32
               for a in arrays)


def _phy_prep_mass_kernel(species):
    kernel = _PHY_PREP_KERNELS.get(species)
    if kernel is None:
        names = ", ".join("float32 sp_%s" % name for name in species)
        adds = "\n".join("q = __fadd_rn(q, sp_%s);" % name for name in species)
        kernel = cp.ElementwiseKernel(
            "float32 theta, float32 exner"
            + (", " + names if names else "")
            + ", float32 mu, float32 c1h, float32 c2h, "
              "float32 dnw, float32 qv_rho, float32 alt",
            "float32 temperature, float32 qtot, float32 layer, float32 rho",
            _PHY_PREP_MASS_BODY.replace("{species}", adds),
            "gpuwm_phy_prep_mass_" + ("_".join(species) or "dry"))
        kernel = _observed_elementwise(kernel)
        _PHY_PREP_KERNELS[species] = kernel
    return kernel


def _phy_prep_column_kernel():
    kernel = _PHY_PREP_KERNELS.get("column")
    if kernel is None:
        kernel = cp.ElementwiseKernel(
            "raw float32 layer, float32 ptop, int32 nz, int32 ny, int32 nx",
            "raw float32 pint, raw float32 pres",
            _PHY_PREP_COLUMN_BODY, "gpuwm_phy_prep_column")
        kernel = _observed_elementwise(kernel)
        _PHY_PREP_KERNELS["column"] = kernel
    return kernel


def _compose_three(out, pbl, radiation, cumulus):
    """``out[...] = pbl; out += radiation; out += cumulus`` -- the composed
    RK target's held PBL + radiation + cumulus sum, in that order.

    float32 device operands take one launch: the two adds of the unfused
    statements as round-to-nearest intrinsics in the same order, compiled by
    CuPy like the ufuncs they replace (the copy is exact).  ``out`` may be
    ``pbl`` itself (the bldt = 0 composition reuses the PBL stack); each
    element is read before it is written.  Anything else runs the three
    statements unchanged."""
    arrays = (out, pbl, radiation, cumulus)
    if (_device_float32(*arrays)
            and all(a.shape == out.shape for a in arrays)):
        kernel = _PHY_PREP_KERNELS.get("compose")
        if kernel is None:
            kernel = cp.ElementwiseKernel(
                "float32 a, float32 b, float32 c", "float32 out",
                "out = __fadd_rn(__fadd_rn(a, b), c);",
                "gpuwm_compose_pbl_radiation_cumulus")
            kernel = _observed_elementwise(kernel)
            _PHY_PREP_KERNELS["compose"] = kernel
        kernel(pbl, radiation, cumulus, out)
        return
    out[...] = pbl
    out += radiation
    out += cumulus


def _prepare_atmosphere(state: DomainState) -> dict[str, cp.ndarray]:
    """CuPy transcription of WRF ``phy_prep`` fields used in Phase 3."""
    if getattr(state, "_moving_frame_velocity", None):
        from woof.moving_frame import initialize_moving_frame
        initialize_moving_frame(state)
    supplied = getattr(state, "prepared_physics_atmosphere", None)
    if supplied is not None:
        # A column state that already lives on the physics grid (A-grid
        # winds, height-coordinate pressures: woof/core/
        # mpas_column_batch.py) supplies its own phy_prep product.  The
        # destagger below is C-grid face interpolation and the pressure
        # loop is ARW mass-coordinate arithmetic; neither is defined for
        # such a state, so the carrier hands the driver the same dict this
        # function builds, with every key filled from the caller's own
        # fields.  The ORCHESTRATION (cadence, holds, buckets, scheme
        # calls) above and below this seam is shared, not duplicated.
        return supplied()
    nz, ny, nx = state.p.shape
    fused = _prepare_atmosphere_fused(state)
    if fused is not None:
        return fused
    theta = cp.ascontiguousarray(state.total_theta())
    pressure = state.p
    exner = cp.ascontiguousarray(_physics_exner(pressure))
    temperature = cp.ascontiguousarray(theta * exner)
    u = cp.ascontiguousarray(0.5 * (state.u[:, :, :-1]
                                    + state.u[:, :, 1:]))
    v = cp.ascontiguousarray(0.5 * (state.v[:, :-1, :]
                                    + state.v[:, 1:, :]))
    if getattr(state, "_moving_frame_velocity", None):
        from woof.moving_frame import ground_relative_components
        u, v = ground_relative_components(state, u, v)

    phb = state.phb
    phb3 = phb[:, None, None] if phb.ndim == 1 else phb
    z_interface = cp.ascontiguousarray((phb3 + state.php) / DTYPE(c.G))
    dz = cp.ascontiguousarray(z_interface[1:] - z_interface[:-1])

    # WRF feeds its physics driver families the HYDROSTATIC pressures
    # p_hyd/p_hyd_w built in phy_prep, monotone by construction
    # (module_big_step_utilities_em.F:4943-4970): p_hyd_w(kte) = p_top,
    # p_hyd_w(k) = p_hyd_w(k+1) - (1+qtot)*(c1(k)*MUT+c2(k))*dnw(k)
    # integrated downward with qtot summing every moist MASS species,
    # and p_hyd = the interface mean.  Radiation, surface, PBL, cumulus,
    # and shallow-cu all receive these (first_rk_step_part1.F:279, :632,
    # :1129, :1379, :1578); microphysics and diffusion keep the EOS
    # pressure (solve_em.F:3724), so ``state.p`` -- and the exner/
    # temperature computed from it above, WRF's pi_phy/t_phy -- stay
    # untouched.  Feeding the EOS p here instead wired RRTMG's McICA
    # pmid-monotonicity stop to a field WRF never guards (native-dt
    # investigation, 2026-07-16).
    qtot = state.scratch((nz, ny, nx), "physics_qtot")
    qtot[...] = 0.0
    for name in ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qi2", "qi3"):
        species = getattr(state, name, None)
        if species is not None:
            qtot += species
    layer = ((DTYPE(1.0) + qtot)
             * (state.c1h[:, None, None] * state.total_mu()[None]
                + state.c2h[:, None, None])
             * state.dnw[:, None, None])
    p_interface = cp.empty((nz + 1, ny, nx), dtype=DTYPE)
    p_interface[nz] = state.p_top
    # Sequential downward integration in the Fortran's loop order.
    for k in range(nz - 1, -1, -1):
        cp.subtract(p_interface[k + 1], layer[k], out=p_interface[k])
    pressure = 0.5 * (p_interface[:-1] + p_interface[1:])

    qv = (state.qv if state.qv is not None
          else state.scratch((nz, ny, nx), "physics_dry_qv"))
    qc = (state.qc if state.qc is not None
          else state.scratch((nz, ny, nx), "physics_dry_qc"))
    # Morrison states carry prognostic cloud ice; the PBL/radiation seams
    # must see it (the qi=0 feed was the audit's "YSU qi seam" finding).
    if getattr(state, "qi", None) is not None:
        # The first class alone: WRF's PBL and cumulus read moist(P_QI)
        # (first_rk_step_part1.F:1073,1257); radiation_total_ice adds the
        # other classes for radiation only.
        qi = state.qi
    else:
        qi = state.scratch((nz, ny, nx), "physics_qi")
        qi[...] = 0.0
    if getattr(state, "qs", None) is not None:
        qs = state.qs
    else:
        qs = state.scratch((nz, ny, nx), "physics_qs")
        qs[...] = 0.0
    # WRF phy_prep's physics density is (1 + qv) / ALT
    # (module_big_step_utilities_em.F:4856), not the virtual-temperature
    # ideal-gas reconstruction.  MYNN's surface layer consumes this exact
    # field in its flux coefficients.
    if WRF_EXACT:
        # phy_prep rounds the reciprocal before the moist-density product.
        rho = cp.ascontiguousarray((DTYPE(1.0) / state.alt) * (DTYPE(1.0) + qv))
    else:
        rho = cp.ascontiguousarray((DTYPE(1.0) + qv) / state.alt)
    return {"theta": theta, "temperature": temperature, "pressure": pressure,
            "p_interface": p_interface, "exner": exner, "u": u, "v": v,
            "z_interface": z_interface, "dz": dz, "qv": qv, "qc": qc,
            "qi": qi, "qs": qs, "rho": rho}


@lru_cache(maxsize=1)
def _phy_prep_destagger_uv_kernel():
    """Fused FP32 u/v face-to-mass average (1 launch, 0 intermediate buffers)."""
    body = (
        "const size_t ny_s = static_cast<size_t>(ny);"
        "const size_t nx_s = static_cast<size_t>(nx);"
        "const size_t plane = ny_s * nx_s;"
        "const size_t idx = static_cast<size_t>(i);"
        "const size_t k = idx / plane;"
        "const size_t rem = idx - k * plane;"
        "const size_t j = rem / nx_s;"
        "const size_t ix = rem - j * nx_s;"
        "const size_t u_idx = (k * ny_s + j) * (nx_s + 1) + ix;"
        "const size_t v_idx = (k * (ny_s + 1) + j) * nx_s + ix;"
        "u_out[idx] = 0.5f * (u_in[u_idx] + u_in[u_idx + 1]);"
        "v_out[idx] = 0.5f * (v_in[v_idx] + v_in[v_idx + nx_s]);"
    )
    return cp.ElementwiseKernel(
        "raw float32 u_in, raw float32 v_in, int32 ny, int32 nx",
        "raw float32 u_out, raw float32 v_out",
        body,
        "gpuwm_phy_prep_destagger_uv",
    )


@lru_cache(maxsize=2)
def _phy_prep_heights_kernel(phb_is_3d: bool):
    """Fused FP32 z_interface = (phb + php) / G and dz = z[k+1] - z[k] (1 launch)."""
    if phb_is_3d:
        phb_cur = "phb[idx]"
        phb_nxt = "phb[idx + plane_s]"
    else:
        phb_cur = "phb[k]"
        phb_nxt = "phb[k + 1]"
    body = (
        "const size_t idx = static_cast<size_t>(i);"
        "const size_t plane_s = static_cast<size_t>(plane);"
        "const size_t k = idx / plane_s;"
        f"const float z_cur = ({phb_cur} + php[idx]) / grav;"
        "z_iface[idx] = z_cur;"
        "if (k < static_cast<size_t>(nz)) {"
        f"    const float z_top = ({phb_nxt} + php[idx + plane_s]) / grav;"
        "    dz_out[idx] = z_top - z_cur;"
        "}"
    )
    return cp.ElementwiseKernel(
        "raw float32 phb, raw float32 php, float32 grav, int32 nz, uint64 plane",
        "raw float32 z_iface, raw float32 dz_out",
        body,
        f"gpuwm_phy_prep_heights_{'3d' if phb_is_3d else '1d'}",
    )


@_ad_seam('physics._prepare_atmosphere_fused')
def _prepare_atmosphere_fused(state: DomainState):
    """:func:`_prepare_atmosphere` with its mass-point chain in one launch
    and its hydrostatic-pressure loop in one column launch, or ``None``
    when an input is not a float32 device array (the unfused chain then
    runs unchanged).

    Same fields, same words: every fused statement is one ufunc of the
    unfused chain on the same float32 operands in the same order
    (_PHY_PREP_MASS_BODY, _PHY_PREP_COLUMN_BODY), and the Exner function,
    the face winds and the interface heights stay the CuPy operations they
    were.  Total theta and total mu come from the state's own
    ``total_theta()`` / ``total_mu()``, exactly as the unfused chain reads
    them, so a state that defines them differently (the compiled-WRF
    phy_prep oracle's state carries WRF's T + 300 and no thb/thp) gets the
    same fused words as the unfused chain would give it.  The two launches
    replace 15 full-field ufuncs, the qtot fill, and the 1 + nz launches
    of the pressure loop."""
    if np.dtype(DTYPE) != np.float32 or getattr(cp, "ElementwiseKernel", None) is None:
        return None
    if WRF_EXACT:
        # Strict numerics rounds phy_prep differently (_physics_exner's
        # scalar WRF power, the reciprocal-first rho); the fused body is the
        # default arithmetic only, so strict runs keep the unfused chain.
        return None
    nz, ny, nx = state.p.shape
    species = tuple(name for name in ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qi2", "qi3")
                    if getattr(state, name, None) is not None)
    if not _device_float32(state.p, state.c1h, state.c2h, state.dnw,
                           state.alt, *(getattr(state, n) for n in species)):
        return None
    theta = cp.ascontiguousarray(state.total_theta())
    mu = state.total_mu()
    if (not _device_float32(theta, mu) or theta.shape != (nz, ny, nx)
            or mu.shape != (ny, nx)):
        return None
    pressure_eos = state.p
    exner = cp.ascontiguousarray(_physics_exner(pressure_eos))
    from woof.core import launch_observer as _lo, regional_speed as _rs
    use_prep_fast = (
        _rs.phy_prep_reuse_enabled()
        and _lo.OBSERVER is None
        and _device_float32(state.u, state.v, state.phb, state.php)
        and state.u.shape == (nz, ny, nx + 1)
        and state.v.shape == (nz, ny + 1, nx)
        and state.php.shape == (nz + 1, ny, nx)
        and state.phb.shape in ((nz + 1,), (nz + 1, ny, nx))
    )
    if use_prep_fast:
        u = cp.empty((nz, ny, nx), dtype=DTYPE)
        v = cp.empty((nz, ny, nx), dtype=DTYPE)
        _phy_prep_destagger_uv_kernel()(
            state.u, state.v, np.int32(ny), np.int32(nx), u, v,
            size=nz * ny * nx)
        if getattr(state, "_moving_frame_velocity", None):
            from woof.moving_frame import ground_relative_components
            u, v = ground_relative_components(state, u, v)
        z_interface = cp.empty((nz + 1, ny, nx), dtype=DTYPE)
        dz = cp.empty((nz, ny, nx), dtype=DTYPE)
        _phy_prep_heights_kernel(state.phb.ndim == 3)(
            state.phb, state.php, np.float32(c.G),
            np.int32(nz), np.uint64(ny * nx), z_interface, dz,
            size=(nz + 1) * ny * nx)
    else:
        u = cp.ascontiguousarray(0.5 * (state.u[:, :, :-1]
                                        + state.u[:, :, 1:]))
        v = cp.ascontiguousarray(0.5 * (state.v[:, :-1, :]
                                        + state.v[:, 1:, :]))
        if getattr(state, "_moving_frame_velocity", None):
            from woof.moving_frame import ground_relative_components
            u, v = ground_relative_components(state, u, v)
        phb = state.phb
        phb3 = phb[:, None, None] if phb.ndim == 1 else phb
        z_interface = cp.ascontiguousarray((phb3 + state.php) / DTYPE(c.G))
        dz = cp.ascontiguousarray(z_interface[1:] - z_interface[:-1])

    qtot = state.scratch((nz, ny, nx), "physics_qtot")
    qv = (state.qv if state.qv is not None
          else state.scratch((nz, ny, nx), "physics_dry_qv"))
    temperature = cp.empty((nz, ny, nx), dtype=DTYPE)
    layer = (state.scratch((nz, ny, nx), "physics_prep_layer")
             if use_prep_fast else cp.empty((nz, ny, nx), dtype=DTYPE))
    rho = cp.empty((nz, ny, nx), dtype=DTYPE)
    _phy_prep_mass_kernel(species)(
        theta, exner, *(getattr(state, n) for n in species),
        mu, state.c1h[:, None, None], state.c2h[:, None, None],
        state.dnw[:, None, None], qv, state.alt,
        temperature, qtot, layer, rho)
    p_interface = cp.empty((nz + 1, ny, nx), dtype=DTYPE)
    pressure = cp.empty((nz, ny, nx), dtype=DTYPE)
    _phy_prep_column_kernel()(
        layer, np.float32(state.p_top), np.int32(nz), np.int32(ny),
        np.int32(nx), p_interface, pressure, size=ny * nx)
    if not use_prep_fast:
        del layer

    qc = (state.qc if state.qc is not None
          else state.scratch((nz, ny, nx), "physics_dry_qc"))
    if getattr(state, "qi", None) is not None:
        qi = state.qi
    else:
        qi = state.scratch((nz, ny, nx), "physics_qi")
        qi[...] = 0.0
    if getattr(state, "qs", None) is not None:
        qs = state.qs
    else:
        qs = state.scratch((nz, ny, nx), "physics_qs")
        qs[...] = 0.0
    return {"theta": theta, "temperature": temperature, "pressure": pressure,
            "p_interface": p_interface, "exner": exner, "u": u, "v": v,
            "z_interface": z_interface, "dz": dz, "qv": qv, "qc": qc,
            "qi": qi, "qs": qs, "rho": rho}


#: WRF ``mp_init`` receipts, by driver.  See
#: :attr:`PhysicsDriver.microphysics_init_receipt`: this is a side table
#: rather than an instance attribute ON PURPOSE.
#:
#: ``woof/io/restart.py::_driver_manifest`` walks ``vars(driver)`` and
#: REFUSES to write a checkpoint containing any driver attribute it has not
#: classified as serialized or rebuilt -- a deliberate exhaustiveness gate on
#: driver state, and a good one.  The mp_init receipt is not driver state: it
#: is construction metadata that ``initialize_physics`` reproduces on every
#: resume, and WRF itself keeps no analogue of it on the grid.  Parking it
#: here keeps that gate exhaustive over the things it exists to protect
#: instead of forcing a classification entry in a file this package does not
#: own.  (An integration request is filed to add
#: ``"microphysics_init_receipt"`` to ``DRIVER_REBUILT_ATTRS``; when it lands
#: this may become a plain instance attribute with no behavioural change.)
#:
#: Weak-keyed, so a discarded driver's receipt is collected with it.
_MICROPHYSICS_INIT_RECEIPTS: "weakref.WeakKeyDictionary" = \
    weakref.WeakKeyDictionary()


class PhysicsDriver:
    """Persistent surface state, diagnostics, scheduler, and held tendencies."""

    # SPP is off unless __init__ reads it from the config.  A driver built
    # around __init__ (a test double, a partly restored driver) otherwise
    # failed in compute() reading flags that only __init__ set.
    _spp_flags: dict = {}
    spp_patterns: dict = {}
    # The SFIRE coupler exists only at ifire 2 (build_physics_driver); a
    # driver built around __init__ has none, the same as a fire-off run.
    fire = None

    @property
    def microphysics_init_receipt(self) -> dict[str, object]:
        """What WRF's ``mp_init`` did for this domain, as a receipt.

        ``{}`` for every scheme with no domain-construction step, and for a
        driver built directly rather than through :func:`initialize_physics`.
        For ``mp_physics = 28`` it is
        ``{"thompson_aerosol_profile": {"ccn": bool, "in": bool}}`` -- which
        of ``thompson_init``'s two INDEPENDENT presence-gated fills ran
        (``module_mp_thompson.F:493`` for CCN, ``:531`` for IN).  A receipt
        of ``{"ccn": False, "in": False}`` is the normal, correct answer on
        an aerosol-bearing domain.

        WHAT IT DOES NOT MEAN, on a RESUME.  woof's restart order is
        prepare -> ``initialize_physics`` -> ``restore_restart``
        (``woof/runtime.py``'s docstring for the integration loop), so a
        resumed mp=28 domain is still all-zero aerosol when this runs and
        the receipt will say both fills happened -- and then
        ``restore_restart`` overwrites ``nwfa``/``nifa``/``nwfa2d`` with the
        checkpointed fields.  The resumed forecast therefore integrates the
        CHECKPOINTED aerosol, not the synthetic profile; the receipt is a
        record of what the init path did, not of what the run ends up with.
        Gated by ``tests/test_physics.py::
        test_a_resumed_mp28_domain_keeps_its_checkpointed_aerosol``.
        """
        return _MICROPHYSICS_INIT_RECEIPTS.get(self, {})
    #: SASE state, declared on the CLASS so it answers on any instance.
    #:
    #: ``__init__`` sets all four for a real driver.  Several tests build
    #: a deliberately partial driver to exercise one seam in isolation,
    #: and the dispatch path reads ``sase_active`` on every PBL step --
    #: a class default is what lets those doubles keep working and,
    #: more to the point, means the hot path can never raise
    #: AttributeError on a driver someone assembled another way.  False
    #: and None are the correct answers for a driver that has no
    #: closure attached.
    sase_active: bool = False
    sase_flux_diag: dict[str, cp.ndarray] | None = None
    last_sase_ledger: dict[str, float] | None = None
    sase_nan_guard_fires: int = 0

    #: Where this domain's downward longwave comes from, as one of
    #: ``"scheme"`` (a longwave scheme computes it every radiation call),
    #: ``"declared"`` (the caller typed a constant or handed a field),
    #: or ``"unused"`` (nothing reads it and nothing publishes it).
    #: :func:`initialize_physics` sets it; the class default answers for a
    #: driver assembled directly, whose GLW buffer its builder owns.
    #:
    #: Read by :func:`woof.runtime.resolved_config_report`, so a run that
    #: is integrating a CONSTANT downward longwave says so in its receipt
    #: instead of publishing a GLW row that looks like a measurement.
    glw_provenance: str = "declared"
    #: :class:`woof.core.topo_radiation.TopoShortwave` when this domain
    #: runs WRF's slope_rad (initialize_physics attaches it); ``None``
    #: keeps every other domain's radiation and land calls untouched.
    topo_shortwave: object | None = None
    #: :class:`woof.core.cloud_shadow3d.CloudShadow3D` under
    #: ``cloud_shadow_3d = 1``; ``None`` leaves every radiation call as is.
    cloud_shadow3d: object | None = None
    #: :class:`woof.core.terrain_drag.TerrainDrag` when this domain runs
    #: WRF's topo_wind or gwd_opt (initialize_physics attaches it); ``None``
    #: keeps every other domain's PBL call untouched.
    terrain_drag: object | None = None
    wind_farm: object | None = None

    #: CLASS DEFAULTS for the three bookkeeping slots the hot path reads
    #: every step, on exactly the argument the ``sase_active`` default
    #: above is written on: a driver someone assembled another way -- a
    #: test double, a probe -- must not raise AttributeError inside
    #: ``compute``, and a plain attribute read is what keeps the hot path
    #: cheap.  ``__init__`` sets all three, so a real driver never uses
    #: these.
    #:
    #: ``carriers`` defaults to None rather than to a contract, and the
    #: consumer seam REFUSES on None.  A shared mutable class default
    #: would be one contract for every driver in the process, and a
    #: silently-created empty one would let a driver assembled without a
    #: contract consume whatever its buffers held -- which is the defect
    #: the contract exists to close, reintroduced through the back door.
    noah_mosaic = None
    noah_ua_phys = False
    lake = None
    cam_ozone = None
    o3rad = None
    carriers = None
    surface_moisture_ledger = None
    carriers_need_producer_refresh = False
    #: The urban canopy model (``sf_urban_physics > 0``): its per-domain
    #: :class:`woof.core.urban_state.UrbanState` and the
    #: :class:`woof.core.urban_driver.UrbanCoupler` that runs it.  None on
    #: every run without one, which is the default path: every urban branch
    #: in this class is a single ``is not None`` test.  initialize_physics
    #: sets them; ``_urban_cfg`` is the RunConfig the DA refresh hands the
    #: coupler, since that caller has a state and no config.
    urban = None
    urban_coupler = None
    _urban_cfg = None
    surface_energy_diag = False
    #: Whether the last radiation call handed over SWDDIR/SWDDIF itself.
    _swdd_from_scheme = False

    def __init__(self, state: DomainState, cfg: RunConfig,
                 fields: dict[str, cp.ndarray], sfclay_result: SFClayResult,
                 noah_params, radiation=None, cumulus=None,
                 noahmp_params=None, noahmp_geometry=None,
                 ruc_params=None, glw_provenance="declared",
                 carriers=None):
        self.state = state
        # Run metadata is rebound from statics and the simulation epoch on resume.
        self.native_diagnostic_epoch = None
        self.native_diagnostic_lat = None
        self.native_diagnostic_lon = None
        self.refl_config = cfg
        self._cumulus_momentum_cfg = cfg if cfg.cu_physics == 11 else None
        self.surface_energy_diag = bool(cfg.surface_energy_diag)
        self._spp_flags = {
            key: int(getattr(cfg, f"spp_{key}"))
            for key in ("conv", "pbl", "lsm")}
        self._spp_shapes = {
            "conv": (4, cfg.ny, cfg.nx),
            "pbl": (cfg.nz, cfg.ny, cfg.nx),
            "lsm": (soil_layer_count(cfg), cfg.ny, cfg.nx)}
        self.spp_patterns = {}
        self.cam_ozone = None
        self.fire = None
        self.hydro = None
        # Preparation binds these run-local helpers; they are rebuilt on resume.
        self.hydro_cost = None
        self.hydro_parent_geometry = None
        self.fire_tendencies = (PhysicsTendencies.zeros(state)
                                if int(getattr(cfg, "ifire", 0)) == 2 else None)
        # WRF's slope_rad carrier; initialize_physics attaches it where
        # WRF would adjust the surface shortwave (restart: rebuilt).
        self.topo_shortwave = None
        # The slanted-sun shadow stage (cloud_shadow_3d = 1); holds geography
        # only, attached by initialize_physics (restart: rebuilt).
        self.cloud_shadow3d = None
        # WRF's topo_wind / gwd_opt; initialize_physics attaches it where
        # either is on (restart: rebuilt from the prepared statics).
        self.terrain_drag = None
        # WRF v4.8.0 kim_tofd: the VAR plane SFCLAYREV's form drag reads;
        # initialize_physics attaches it (restart: rebuilt from the statics).
        self.sfclay_varf = None
        self.fog_settling = None
        self.wind_farm = None
        self.wind_farm_detection = None
        # WRF's swint_opt = 1 carrier (woof.core.swint); initialize_physics
        # attaches it where the config asks for it (restart: rebuilt; its
        # eleven state fields ride ``fields``).
        self.swint = None
        self.farms = None
        self.lake = None
        self.o3rad = None
        self.fields = fields
        # start_em initializes P_HYD from the initial total pressure. Later
        # phy_prep writes the hydrostatic pressure consumed by this step's
        # physics. Retain that producer value for history and checkpoints.
        self.fields["p_hyd"] = cp.ascontiguousarray(state.p.astype(DTYPE, copy=True))
        for name in SURFACE_ENERGY_ACCUMULATORS:
            self.fields[name] = cp.zeros(state.p.shape[1:], dtype=DTYPE)
        if cfg.diag_print == 2:
            self.fields.setdefault("sfcevp", cp.zeros(state.p.shape[1:], dtype=DTYPE))
        # Native-file restoration replaces the prescribed SCM controls.
        # Other surface layers carry these only in strict recording mode.
        for name in scm_forcing_fields(cfg):
            self.fields[name] = cp.zeros((), dtype=DTYPE)
        if cfg.sf_sfclay_physics == 89:
            self.fields["exch_temf"] = cp.zeros(state.p.shape[1:], dtype=DTYPE)
        # Retain the held SSTSK carrier when the skin producer is disabled.
        # REFD_MAX likewise retains its initial state without NWP diagnostics.
        self.fields.setdefault("sstsk", cp.zeros(state.p.shape[1:], dtype=DTYPE))
        if cfg.nwp_diagnostics == 0 and not cfg.gsd_diagnostics:
            self.fields["refd_max"] = cp.zeros(state.p.shape[1:], dtype=DTYPE)
        if cfg.bl_pbl_physics:
            self.pbl_history_rates = pbl_history_rates(cfg)
            for name in self.pbl_history_rates:
                self.fields[name] = cp.zeros(state.p.shape, dtype=DTYPE)
        if cfg.cu_physics and history_tendency_rows(cfg):
            for name in CUMULUS_HISTORY_RATES:
                self.fields[name] = cp.zeros(state.p.shape, dtype=DTYPE)
        self.tmn_start_time = None
        self.surface_analysis = None
        if cfg.tmn_update == 1:
            from woof.core.tmn_update import initialize
            initialize(fields, cfg.lagday)
        # Where this domain's downward longwave came from; see the class
        # attribute above.  A driver assembled directly owns its own GLW
        # buffer, so the default says so.
        self.glw_provenance = glw_provenance
        self.sfclay_result = sfclay_result
        from woof.tc.surface import create_surface
        self.tc_surface = create_surface(cfg, fields)
        self.mynn_sfclay_result = (
            MynnSurfaceResult(**{
                name: fields[name] for name in MYNN_SURFACE_OUTPUTS
            })
            if cfg.sf_sfclay_physics == MYNN_SFCLAY_SCHEME else None
        )
        self.mynn_sfclay_sea_result = (
            MynnSurfaceResult(**{
                name: fields[f"{name}_sea"]
                for name in MYNN_SURFACE_OUTPUTS
            })
            if (cfg.sf_sfclay_physics == MYNN_SFCLAY_SCHEME
                and (cfg.sf_surface_physics == 3 or (cfg.sf_surface_physics in (2, 4, 7) and cfg.fractional_seaice))) else None
        )
        self.noah_params = noah_params
        self.noah_mosaic = None
        # Noah-MP's parameter bundle and solar geometry are separate
        # attributes rather than extra members of ``noah_params``, because
        # restart identity dispatches on the scheme value through
        # LAND_SURFACE_PARAMETER_SOURCES and must be able to say which
        # bundle a checkpoint ran with.
        self.noahmp_params = noahmp_params
        self.noahmp_geometry = noahmp_geometry
        self.noahmp_soil_thickness_m = NOAH_LAYER_THICKNESS_M
        self.last_noahmp_census: dict[str, int] | None = None
        # One advisory per run for the Shin-Hong passenger repair
        # (task #206); the repair itself applies on every step that
        # needs it.
        self._shinhong_passenger_advisory = False
        # One advisory per run for the Shin-Hong ENTRY heal (the
        # upstream half of the same defect class: state.e_sgs arriving
        # below WRF's shinhonginit floor, or non-finite); the heal
        # itself applies on every step that needs it.
        self._shinhong_entry_advisory = False
        #: The construction-time surface classification receipt --
        #: which source decided XLAND and the per-class column counts.
        #: initialize_physics fills it right after construction; a
        #: hand-built driver keeps the empty dict.
        self.surface_classification: dict = {}
        #: The lake-state analysis receipt (development branch): which source
        #: initialized the lake columns.  initialize_physics fills it; a
        #: hand-built driver keeps None.
        self.lake_initialization_receipt = None
        if int(cfg.sf_surface_physics) == 4:
            if noahmp_params is None:
                raise ValueError(
                    "sf_surface_physics=4 requires the Noah-MP parameter "
                    "bundle; initialize_physics builds it")
            if noahmp_geometry is None:
                raise ValueError(
                    "sf_surface_physics=4 requires a NoahmpSolarGeometry: "
                    "the LSM reads COSZ, XLAT, JULIAN and YR, and woof's "
                    "surface seam carries none of them.  Pass "
                    "latitude_deg/longitude_deg/start_time to "
                    "initialize_physics.")
        elif noahmp_params is not None or noahmp_geometry is not None:
            raise ValueError(
                "Noah-MP parameters/geometry cannot be attached to "
                f"sf_surface_physics={cfg.sf_surface_physics}")
        # RUC's bundle is its own attribute for the same reason Noah-MP's is:
        # restart identity dispatches on the scheme value and must be able to
        # name which table set a checkpoint ran with.
        self.ruc_params = ruc_params
        self.column_surface_params = None
        self.last_ruc_census: dict[str, int] | None = None
        # The slab scheme's bundle (geometry, ifsnow, constants), built here
        # from the configuration so every way of assembling a driver has it;
        # restart identity binds it through LAND_SURFACE_PARAMETER_SOURCES.
        self.slab_params = (SlabParameters.from_config(cfg)
                            if int(cfg.sf_surface_physics) == 1 else None)
        if int(cfg.sf_surface_physics) == 3:
            if ruc_params is None:
                raise ValueError(
                    "sf_surface_physics=3 requires the RUC parameter "
                    "bundle; initialize_physics builds it")
        elif ruc_params is not None:
            raise ValueError(
                "RUC parameters cannot be attached to "
                f"sf_surface_physics={cfg.sf_surface_physics}")
        self.radiation_callable = radiation
        from woof.eclipse_windows import EclipseRadiation
        self.eclipse = EclipseRadiation.for_run(cfg, radiation)
        self.cumulus_callable = cumulus
        # Producers declare their retained fields as rows before any carrier
        # inventory is built. A later scheme call only writes these buffers.
        for row in getattr(cumulus, "held_state_rows", ()):
            name = row["name"]
            shape = (tuple(state.p.shape) if row["shape"] == "mass"
                     else tuple(state.p.shape[1:]))
            dtype = cp.dtype(row["dtype"])
            if name not in self.fields:
                self.fields[name] = cp.full(shape, row["initial"], dtype=dtype)
            elif self.fields[name].shape != shape or self.fields[name].dtype != dtype:
                raise ValueError(f"held cumulus field {name} must be {dtype} with shape {shape}")
        self.ra_physics = cfg.ra_physics
        self.ra_lw_physics, self.ra_sw_physics = radiation_scheme_ids(cfg)
        self.radiation_active = bool(
            self.ra_lw_physics or self.ra_sw_physics)
        # History output is a consumer of native direct/diffuse radiation.
        # Allocate for every SW scheme. Schemes without a split leave it absent
        # from history and the solar door records an Erbs decomposition.
        if self.ra_sw_physics:
            for name in ("swddir", "swddif", "swddni"):
                if name not in self.fields:
                    self.fields[name] = cp.zeros(
                        state.p.shape[1:], dtype=DTYPE)
        if 99 in (self.ra_lw_physics,self.ra_sw_physics):
            from woof.core.gfdleta import GFDLEtaRadiation
            self.fields.update(GFDLEtaRadiation.retained_fields(*state.p.shape))
            # GFDLETAINIT sets emissivity to one for this radiation package.
            self.fields['emiss'].fill(1.0)

        self.cu_physics = cfg.cu_physics
        self.mp_physics = cfg.mp_physics
        # Positive-sum SR envelopes follow each kernel's expression:
        # WSM6/WDM6 have two frozen accumulators, WSM7/WDM7 add hail,
        # and Milbrandt-Yau forms its rate quotient once per call.
        (self._sr_roundoff_upper, self._sr_roundoff_max_ulps,
         self._wsm6_minor_loops) = _sr_roundoff_envelope(
            self.mp_physics, cfg.dt)
        self.surface_enabled = bool(
            cfg.sf_sfclay_physics or cfg.sf_surface_physics
            or cfg.bl_pbl_physics or cfg.sf_ocean_physics)
        # Fail at construction, not on the first due surface step, if a
        # selector value has no scheme routed to it.  compute() re-resolves
        # from the cfg it is handed, so this attribute is a receipt rather
        # than the dispatch authority.
        self.scheme_dispatch = resolve_physics_dispatch(cfg)
        cumulus_components = _cumulus_optional_tendency_components(cfg)
        pbl_components = _pbl_optional_tendency_components(cfg)
        composed_components = _composed_optional_tendency_components(cfg)
        pbl_initial_components = (
            composed_components if physics_reuses_pbl_composition(cfg)
            else pbl_components)
        inactive_components = inactive_les_tendency_components(cfg)
        self.pbl_tendencies = PhysicsTendencies.zeros(
            state, optional_components=pbl_initial_components +
            (("rw",) if cfg.bl_pbl_physics == SASE_PBL_SCHEME else ()),
            shared_zero_components=inactive_components)
        self.radiation_tendencies = PhysicsTendencies.zeros(
            state, shared_zero_components=("ru", "rv", "rqv", "rqc"))
        self.cumulus_tendencies = PhysicsTendencies.zeros(
            state, optional_components=cumulus_components,
            shared_zero_components=held_zero_cumulus_components(cfg))
        self.shallow_tendencies = None
        # Rebuilt per-driver CUDA scratch; retained CAM state lives in fields.
        self._cam_workspace = None
        self.rthratenlw = cp.zeros(state.p.shape, dtype=DTYPE)
        self.rthratensw = cp.zeros(state.p.shape, dtype=DTYPE)
        # Output-only total. Strict history reads the canonical retained
        # producer below, rather than reconstructing it from its rounded split.
        # Radiation off: no producer, no row (2.9.1's inventory), and no
        # diag/rthraten checkpoint member.
        self.rthraten = (cp.zeros(state.p.shape, dtype=DTYPE)
                         if self.radiation_active else None)
        # Stock RTHRATEN is coupled at a step boundary, then phy_prep_part2
        # decouples it with carried MUTS before the next radiation/PBL/CU.
        self._wrf_rthraten = (cp.zeros(state.p.shape, dtype=DTYPE)
                              if WRF_EXACT and self.radiation_active else None)
        self._wrf_rthraten_coupled = True
        # GF forcing lanes (WRF GFDRV's RTHFTEN/RQVFTEN/RTHBLTEN/RQVBLTEN
        # inputs).  The dynamics pair is DYNAMICS-owned: whichever
        # integrator runs supplies it.  On the ARW path that is the
        # dycore's own export, bound here to the state buffers
        # ``rthften``/``rqvften`` it writes in place at RK stage 1 of every
        # step (woof/core/dycore.py::capture_advective_theta_forcing and
        # woof/core/moist.py::_capture_advective_qv_forcing); a host
        # driver that integrates its OWN dynamics -- the MPAS column-batch
        # seam, whose state is not a DomainState and carries neither
        # attribute -- overwrites these two attributes with its own
        # persistent buffers after construction.  ``None`` still means "no
        # dynamics forcing exporter" and the GF adapter feeds zeros exactly
        # as before, which is what a cumulus scheme outside
        # CUMULUS_ADVECTIVE_FORCING_SCHEMES gets.  The PBL pair is retained by
        # _couple_pbl_slot from whichever scheme holds the PBL slot --
        # YSU, MYJ, MYNN, Shin-Hong or SASE all hand it the same raw
        # dtheta/dqv rates; WRF semantics: RTHBLTEN/RQVBLTEN persist
        # between PBL calls, so retention of the last computed rates IS
        # the WRF contract.  gf_dx_column optionally carries a
        # per-column dx ([ny, nx], metres) for meshes where one scalar dx
        # is a lie; None keeps cfg.dx.
        self.gf_rthdynten: cp.ndarray | None = getattr(
            state, "rthften", None)
        self.gf_rqvdynten: cp.ndarray | None = getattr(
            state, "rqvften", None)
        # Own these buffers from construction: a tile's inventory must be
        # complete before its first PBL call, and gather/restore must keep
        # writing the same arrays that its cumulus adapter reads.
        self.gf_rthblten: cp.ndarray | None = (
            cp.zeros(state.p.shape, dtype=DTYPE)
            if consumes_advective_forcing(cfg) else None)
        self.gf_rqvblten: cp.ndarray | None = (
            cp.zeros(state.p.shape, dtype=DTYPE)
            if consumes_advective_forcing(cfg) else None)
        # Positive PBL cadence needs its A-grid rates after a grid move.
        # Face-coupled momentum cannot be inverted to recover those rates.
        self.pbl_raw_rates: dict[str, cp.ndarray] = {}
        for name in pbl_raw_rate_names(cfg):
            shared = getattr(self, PBL_SHARED_FORCING.get(name, ""), None)
            self.pbl_raw_rates[name] = (
                shared if shared is not None
                else cp.zeros(state.p.shape, dtype=DTYPE))
        self.gf_dx_column: cp.ndarray | None = None
        # gf_active_column optionally marks the columns the Grell-Freitas
        # adapter runs in ([ny, nx], bool; static, like gf_dx_column);
        # None runs every column.
        self.gf_active_column: cp.ndarray | None = None
        # OLR, WRF's TOA outgoing longwave (Registry.EM_COMMON:1839).  The
        # buffer exists exactly when the attached longwave scheme declares
        # it computes a top-of-atmosphere upward flux, so the variable's
        # presence in a wrfout is the statement "a TOA longwave producer
        # ran", the same way an absent XKMH says no horizontal mixing
        # operator ran.  Zero-valued until the first due radiation call --
        # which is also what WRF publishes in its own t=0 history frame,
        # because OLR is a plain zero-initialised ``misc`` array and the
        # time-0 write precedes the first radiation call.
        #
        # A RESTART IS NOT THE FIRST CALL OF A RUN, so these zeros are
        # overwritten by the checkpoint's own OLR on resume
        # (restart.DRIVER_CHECKPOINT_ONLY_ATTRS).  They were not, and a
        # resumed run published 0 W m-2 into every frame before its first
        # post-restart radiation call -- the only variable of 77 that
        # differed across a restart, on any configuration.
        if getattr(self.radiation_callable, "diagnostics", ()):
            self.radiation_flux_diagnostics = cp.zeros(
                (len(self.radiation_callable.diagnostics),)+state.p.shape[1:],dtype=DTYPE)
        self.olr = (
            cp.zeros(state.p.shape[1:], dtype=DTYPE)
            if self.radiation_active and getattr(
                self.radiation_callable, "publishes_olr", False)
            else None)
        # CLDFRA, the radiation cloud fraction, on OLR's terms: the buffer
        # exists exactly when the attached radiation scheme declares it
        # computes one (``publishes_cldfra``), it is filled in place on
        # every due radiation call and held between calls, it is zero
        # before the first call (WRF's t=0 frame carries the same zero,
        # CLDFRA being a zero-initialised ``misc`` array written before
        # the first radiation step), and a restart carries it
        # (restart.DRIVER_CHECKPOINT_ONLY_ATTRS) so a resumed run's frames
        # before its first post-restart radiation call publish the held
        # field rather than zeros.  Output-only: no physics reads it.
        self.aodtot = (cp.zeros(state.p.shape[1:], dtype=DTYPE)
                       if self.radiation_active and int(cfg.aer_opt) == 1 else None)
        self.cldfra = (
            cp.zeros(state.p.shape, dtype=DTYPE)
            if ((int(cfg.swint_opt) == 2 and int(cfg.icloud) == 3) or (self.radiation_active and
                (int(cfg.icloud) == 3 or getattr(
                    self.radiation_callable, "publishes_cldfra", False))))
            else None)
        self.aod5503d = cp.zeros(state.p.shape,dtype=DTYPE) if (cfg.aer_opt==2 or (cfg.aer_opt==3 and cfg.rrtmg_aer3_source=="wrf_461")) else None
        self.aerosol2d = {key:cp.zeros(state.p.shape[-2:],dtype=DTYPE) for key in ("AOD5502D","ANGEXP2D","AERSSA2D","AERASY2D")} if self.aod5503d is not None else None
        if self.aerosol2d is not None:
            self.fields.update(self.aerosol2d)
        self.tendencies = (
            self.pbl_tendencies
            if (self.fire_tendencies is None and
                (not (radiation_enabled(cfg) or cfg.cu_physics)
                 or physics_reuses_pbl_composition(cfg)))
            else PhysicsTendencies.zeros(
                state, optional_components=composed_components))
        from woof.core.passive_tracer_contract import mixed_tracers
        names = mixed_tracers(cfg)
        if names:
            self.pbl_tendencies.extra_scalars = {
                name: cp.zeros_like(state.p) for name in names}
            self.tendencies.extra_scalars = self.pbl_tendencies.extra_scalars
        held = satmedmf_held_scalar_names(cfg, state)
        if held:
            # Allocated here so a restart reader built before any PBL call
            # knows the inventory and shapes it must restore.
            bank = dict(self.pbl_tendencies.extra_scalars or {}) if names else {}
            bank.update({name: cp.zeros_like(state.p) for name in held})
            self.pbl_tendencies.extra_scalars = bank
            if self.tendencies is not self.pbl_tendencies:
                self.tendencies.extra_scalars = bank
        self.last_ysu: dict[str, cp.ndarray] | None = None
        self.call_counts = {"radiation": 0, "sfclay": 0,
                            "noah": 0, "ysu": 0, "cumulus": 0,
                            "cumulus_history": 0}
        self.ysu_nan_guard_fires = 0
        #: Opt-in :class:`~woof.core.surface_moisture_ledger.
        #: SurfaceMoistureLedger`, or ``None`` on every ordinary run.  The
        #: two branches that read it are the ONLY places it is consulted,
        #: and neither writes a physics field or a restart-carried scratch
        #: buffer, so attaching one cannot move a forecast.  Bound here
        #: rather than left to ``getattr`` so that reading it is a plain
        #: attribute access on the hot path.
        self.surface_moisture_ledger = None
        # The urban canopy model; initialize_physics attaches it when
        # sf_urban_physics > 0 (see the class attributes).
        self.urban = None
        self.urban_coupler = None
        self._urban_cfg = None
        self._swdd_from_scheme = False
        #: THE SURFACE-RADIATION CARRIER CONTRACT
        #: (:mod:`woof.core.radiation_carriers`).  Always present, never
        #: opt-in: it is the authority that stands between a land-surface
        #: scheme and a radiative buffer nobody wrote.  ``initialize_physics``
        #: seeds it with each carrier's true origin; the radiation seam, the
        #: analytic COSZEN provider and :meth:`set_forcing` are the only
        #: writers; :meth:`compute` reads it immediately before the LSM call.
        #: A driver assembled directly gets one too -- that is the whole
        #: point of putting the check at consumption rather than at the
        #: config door.
        self.carriers = (
            carriers if carriers is not None
            else CarrierContract(
                getattr(cfg, "surface_radiation_policy",
                        SURFACE_RADIATION_POLICY_REQUIRED)))
        #: True only on a resume from a checkpoint written before the
        #: carrier contract existed, where the provenance and ages of the
        #: carriers are simply not in the file.  The first surface call
        #: after such a resume forces a producer refresh rather than
        #: trusting a rebuilt record; see woof/io/restart.py's
        #: _restore_carriers for why guessing is the worse option.
        self.carriers_need_producer_refresh = False
        # SASE claims the PBL slot when selected.  The ``sase`` count key
        # and every SASE attribute exist ONLY when it is active, so every
        # other configuration's driver header stays byte-identical.
        self.sase_active = cfg.bl_pbl_physics == SASE_PBL_SCHEME
        self.last_sase_ledger: dict[str, float] | None = None
        self.sase_nan_guard_fires = 0
        #: Set by woof.core.adaptive_clock when the run uses a live dt;
        #: None on every fixed-clock run, which is the state `compute`
        #: reads as "decide radiation the ordinary way".  Declared here
        #: rather than attached from outside so the restart manifest's
        #: source cross-check can see it, and so its absence is a
        #: statement rather than an accident.
        self.radiation_due_override = None
        #: The same, for cumulus.  `_cumulus_step_due` reads
        #: `itimestep % stepcu == 0`, and under an adaptive clock neither
        #: number counts what it says: `itimestep` is reconstructed from
        #: elapsed/cfg.dt and `stepcu` is re-derived from the momentary
        #: dt below.  woof.core.adaptive_clock decides on elapsed model
        #: time and puts the answer here.  None on every fixed-clock run.
        self.cumulus_due_override = None
        #: The adaptive clock's exact surface/PBL deadline. None keeps
        #: the fixed-step WRF predicate unchanged.
        self.surface_pbl_due_override = None
        if cfg.bl_pbl_physics == KEPS_PBL_SCHEME:
            self.keps_itimestep_override = None
        if self.sase_active:
            self.call_counts["sase"] = 0
            # SPLIT SUBGRID-FLUX DIAGNOSTIC (cfg.sase_flux_diag,
            # output-only).  Four z-FACE fields on the mass column,
            # (nz + 1, ny, nx) FP32, registered exactly like W, holding
            # the closure's own vertical subgrid fluxes with the venting
            # channel SEPARATED from the K_v implicit-diffusion channel:
            #
            #   fqv_vent / fqv_diff   water vapour  [kg m-2 s-1]
            #   fth_vent / fth_diff   heat          [W m-2]
            #
            # BOTH POSITIVE UPWARD, both divided by the SAME lowest-level
            # moist density plane the venting deposit divides by, so the
            # two channels are summable face by face and their
            # convergences add up to the model's own scalar increment.
            # DRIVER PERSISTENTS, not step transients: output needs them
            # after the step ends.  Allocated as ZEROS at init because
            # the writer creates a netCDF variable the first time a name
            # appears and Time is unlimited -- a lazily-created field
            # would leave frame 0 backfilled with the netCDF fill value
            # instead of an accurate zero (no SASE step has run at the t=0
            # frame).  Default None: no allocation, one attribute test
            # per step, and output_fields() keeps its historical key set.
            self.sase_flux_diag: dict[str, cp.ndarray] | None = (
                {name: cp.zeros((state.p.shape[0] + 1,) +
                                state.p.shape[1:], dtype=DTYPE)
                 for name in ("fqv_vent", "fqv_diff",
                              "fth_vent", "fth_diff")}
                if cfg.sase_flux_diag else None)
        # HORIZONTAL EDDY-VISCOSITY DIAGNOSTIC (cfg.hmix_k_diag,
        # output-only).  Two (nz, ny, nx) FP32 driver persistents named
        # for whichever producer this run actually has -- see
        # _HMIX_K_DIAG_NAMES.  Zeros at init, for the flux diagnostic's
        # reason: the writer creates a netCDF variable the first time a
        # name appears, so a lazily created field would leave frame 0
        # backfilled with the fill value rather than an accurate zero.
        # None when the key is off OR when the run HAS no horizontal
        # mixing producer -- see hmix_k_diag_names for why the
        # no-producer case publishes nothing rather than zeros.
        names = hmix_k_diag_names(cfg)
        self.hmix_k_diag: dict[str, cp.ndarray] | None = (
            {name: cp.zeros(state.p.shape, dtype=DTYPE) for name in names}
            if cfg.hmix_k_diag and names else None)
        self.bldt_seconds = _physics_interval_seconds(cfg.bldt, cfg.dt)
        self.stepbl = max(int(round(self.bldt_seconds / cfg.dt)), 1)
        # Preserve the positive Phase-3 ``radt`` spelling while making the
        # explicit Phase-4 name authoritative for all new configurations.
        self.radt_minutes = (cfg.radt if cfg.radt > 0.0
                             else cfg.radt_minutes)
        self.cudt_minutes = cfg.cudt_minutes
        # Noah option selectors. The kernel already branches on all three;
        # carrying them here is the configuration path that was missing.
        self.noah_usemonalb = bool(cfg.usemonalb)
        self.noah_rdlai2d = bool(cfg.rdlai2d)
        self.noah_opt_thcnd = int(cfg.opt_thcnd)
        # lsm's ``myj`` argument (module_surface_driver.F:1899-1900): the
        # Eta (MYJ) or QNSE surface layer.  It selects the CHKLOWQ arm
        # (woof.core.noah.noah_chklowq_myj).
        self.noah_myj = int(cfg.sf_sfclay_physics) in (MYJ_SFCLAY_SCHEME, 4)
        # seaice_noah's model step (the surface driver hands it DT where it
        # hands lsm DTBL) and its seaice_albedo_default.
        self.noah_seaice_dt = float(cfg.dt)
        self.noah_seaice_albedo_default = float(cfg.seaice_albedo_default)
        self._noah_seaice_checked = False
        self.noah_ua_phys = bool(cfg.ua_phys)
        self.stepra = _physics_interval_steps(self.radt_minutes, cfg.dt)
        self.stepcu = _physics_interval_steps(self.cudt_minutes, cfg.dt)
        if cfg.use_adaptive_time_step:
            self.radt_seconds = _physics_period_seconds(self.radt_minutes, cfg)
            self.cudt_seconds = _physics_period_seconds(self.cudt_minutes, cfg)
        else:
            self.radt_seconds = self.stepra * float(cfg.dt)
            self.cudt_seconds = self.stepcu * float(cfg.dt)
        surface_shape = state.mup.shape

        def zero_surface():
            return cp.zeros(surface_shape, dtype=DTYPE)

        micro_slots = dict(microphysics_scratch_slots(cfg.mp_physics))
        if micro_slots:
            # The scheme kernels update these carrying scratch arrays only
            # after every pre-RK PhysicsDriver consumer has finished.  The
            # driver therefore keeps views of the canonical accumulators,
            # not a second copied set.
            micro = {name: state.scratch(surface_shape, slot)
                     for name, slot in micro_slots.items()}
            self.microphysics = MicrophysicsDiagnostics(
                rainnc=micro["rainnc"], rainncv=micro["rainncv"],
                sr=micro["sr"], snownc=micro.get("snownc"),
                snowncv=micro.get("snowncv"),
                graupelnc=micro.get("graupelnc"),
                graupelncv=micro.get("graupelncv"),
                hailnc=micro.get("hailnc"), hailncv=micro.get("hailncv"))
        else:
            # mp_physics=0 has no canonical scratch accumulators.  Retain
            # the historical all-zero diagnostic object for output plumbing.
            self.microphysics = MicrophysicsDiagnostics(
                rainnc=zero_surface(), rainncv=zero_surface(),
                sr=zero_surface())
        # Correct mode, finding WB1 (woof/core/thompson_cloud_booking.py):
        # the settled-cloud total is a carried accumulator like RAINNC, so it
        # is allocated with them, here, and not on the first booking call.
        # Breakage this prevents: a tile-streamed correct-mode Thompson run
        # built its store from the initialized state, the first tile step
        # then created the pair, and the scatter back refused ("inventories
        # disagree; only in source ['scratch/mp_cloudnc',
        # 'scratch/mp_cloudncv']", tests/test_cam_ozone.py nested legacy
        # consumer on test host A); a checkpoint or frame taken before the first
        # microphysics call also lacked the pair.
        from woof.correct_mode import key_in_scope
        if (getattr(cfg, "thompson_cloud_surface_booking", False) is True
                and key_in_scope("thompson_cloud_surface_booking",
                                 {"mp_physics": cfg.mp_physics})):
            from woof.core.thompson_cloud_booking import (CLOUDNC_SLOT,
                                                           CLOUDNCV_SLOT)
            state.scratch(surface_shape, CLOUDNC_SLOT)
            state.scratch(surface_shape, CLOUDNCV_SLOT)
        self.microphysics_updates = 0
        # One output-frame handoff.  The state-owned refl_10cm scratch array
        # is aliased here only between an output-due microphysics call and
        # _write_case_output's single consumption.  Restart classifies this
        # ephemeral reference as rebuild-on-resume (PROVENANCE.md D2).
        self.refl_10cm = None
        self._pending_rainbl = zero_surface()
        self.rainc = (state.scratch(state.mup.shape, "cu_rainc")
                      if cfg.cu_physics else None)
        # Host mirror of an exceptional in-flight KF expiry transition.
        # The device mask remains authoritative for direct/synthetic callers;
        # this flag lets the normal compute-entry recovery path avoid probing
        # a mask that the prior step already finalized.
        self._cu_expiry_pending = False
        if cfg.cu_physics:
            # WRF KF driver persistence (Task 6b).  kf_init seeds
            # NCA = -100 so every column is eligible on the first call
            # (module_cu_kfeta.F:3152-3156); PRATEC/RAINCV and the stored
            # per-column rates live on the grid between scheme calls
            # (module_cumulus_driver.F:779-785 and 1661).  All of this is
            # Task 8 restart state.
            nz = state.p.shape[0]
            self.cu_nca = state.scratch(surface_shape, "cu_nca")
            self.cu_nca[...] = DTYPE(-100.0)
            self.cu_pratec = state.scratch(surface_shape, "cu_pratec")
            self.cu_pratec[...] = 0.0
            self.cu_raincv = state.scratch(surface_shape, "cu_raincv")
            self.cu_raincv[...] = 0.0
            # _advance_cumulus_clock identifies columns whose held rates
            # expire on this step.  The current RK target is composed first;
            # then the raw/held copies are cleared before post-RK Morrison,
            # matching solve_em's advance_ppt -> microphysics order.
            self.cu_expiring = state.scratch(surface_shape, "cu_expiring")
            self.cu_expiring[...] = DTYPE(0.0)
            self.cu_rates = {
                name: state.scratch((nz, *surface_shape), f"cu_{name}")
                for name in ("rthcuten", "rqvcuten", "rqccuten",
                             "rqicuten", "rqrcuten", "rqscuten")
                + (("rucuten", "rvcuten") if cfg.cu_physics == 11 else ())}
            for array in self.cu_rates.values():
                array[...] = 0.0
        else:
            self.cu_nca = None
            self.cu_pratec = None
            self.cu_raincv = None
            self.cu_expiring = None
            self.cu_rates = None
        if self.mp_physics == 18:
            # Imported here so physics -> microphysics -> nssl2_runtime does
            # not observe a partially initialized module. The binding owns
            # every selector-reachable callback and reusable device buffer.
            from woof.core.nssl2_contract import (
                require_ported_nssl2_mode,
                resolve_nssl2_mode_for_config,
            )
            from woof.core.nssl2_default_hooks import (
                make_nssl2_production_binding,
            )
            # WRF has one NSSL scheme and four variant selectors
            # (share/module_check_a_mundo.F:3433-3455).  Resolve them into
            # the mode the binding freezes for the life of the domain;
            # validate_run_config has already refused unported combinations.
            nssl2_mode = require_ported_nssl2_mode(
                resolve_nssl2_mode_for_config(cfg))
            self.nssl2_binding = make_nssl2_production_binding(
                state, cfg.dt, mode=nssl2_mode, nssl_cccn=cfg.nssl_cccn,
                shapes=(cfg.nssl_alphah, cfg.nssl_alphahl, cfg.nssl_icdx, cfg.nssl_icdxhl))
            # The variant's absent categories are pinned to exact zero
            # HERE, at domain construction, before the first history or
            # restart write can publish whatever the allocation left --
            # see pin_absent_nssl2_fields for why this is per-step too.
            from woof.core.nssl2_runtime import pin_absent_nssl2_fields
            pin_absent_nssl2_fields(state, nssl2_mode)
        else:
            self.nssl2_binding = None

        if self.eclipse is not None:
            self.eclipse.bind(self)

    @_ad_seam('physics.PhysicsDriver.accept_microphysics')
    def accept_microphysics(self, result: MicrophysicsDiagnostics, *,
                            dt: float | None = None) -> None:
        """Capture one post-RK microphysics result for the next surface call.

        ``dt`` is the step the scheme just ran on.  The WSM6-family SR
        envelope is a function of that step's minor-loop count, and the
        constructor derived it from the step the domain started on; an
        adaptive clock that moves dt across a loop boundary would validate
        the scheme's SR against the wrong loop count.  Given ``dt``, the
        envelope follows it.  ``None`` keeps the constructor's envelope.
        """
        if not isinstance(result, MicrophysicsDiagnostics):
            raise TypeError("microphysics must return MicrophysicsDiagnostics")
        if (dt is not None
                and (self.mp_physics in _SR_EXPRESSION_FAMILY_STEP_SCALINGS
                     or self.mp_physics in _SR_HAIL_EXPRESSION_FAMILY)
                and _wsm6_minor_loop_count(dt) != self._wsm6_minor_loops):
            (self._sr_roundoff_upper, self._sr_roundoff_max_ulps,
             self._wsm6_minor_loops) = _sr_roundoff_envelope(
                self.mp_physics, dt)
        shape = self.state.mup.shape
        sr_upper = _sr_upper(self._sr_roundoff_upper)

        slots = dict(microphysics_scratch_slots(self.mp_physics))
        labels = _MICROPHYSICS_DIAGNOSTIC_LABELS
        if slots:
            required = {"rainnc", "rainncv", "sr"}
            if self.mp_physics == 18:
                # NSSL owns every frozen-category accumulator/increment in
                # its named contract.  Missing one would silently retain a
                # stale canonical scratch field across physics calls.
                required.update(slots)
            native = (
                self.mp_physics != 18
                and _native_microphysics_diagnostics(
                    result, self.microphysics, slots, shape))
            if native:
                validated = {
                    name: getattr(result, name) for name in slots}
                invalid, below, above = _validate_native_microphysics(
                    result, slots, sr_upper,
                    self.state.scratch(
                        (1,), "physics_validation_status").view(cp.uint32),
                    labels, native_signed_sr_ratio=self.mp_physics == 11)
                if invalid is not None:
                    raise FloatingPointError(
                        f"microphysics {labels[invalid]} contains a "
                        "non-finite value")
            else:
                validated = {}
                for name in labels:
                    value = getattr(result, name)
                    if name not in slots:
                        if value is not None:
                            raise ValueError(
                                f"microphysics {labels[name]} is not produced "
                                f"by mp_physics={self.mp_physics}")
                        continue
                    if value is None:
                        if name in required:
                            raise ValueError(
                                f"microphysics {labels[name]} may not be None")
                        # Existing WSM6/Morrison attachments may omit their
                        # optional frozen-category diagnostics; the canonical
                        # zero-filled slot remains for those schemes.
                        continue
                    target = getattr(self.microphysics, name)
                    if self.mp_physics == 18:
                        validated[name] = _trusted_canonical_array(
                            value, target, shape,
                            f"microphysics {labels[name]}")
                    else:
                        validated[name] = _validated_array(
                            value, shape, f"microphysics {labels[name]}")
            sr = validated["sr"]
            if self.mp_physics not in (11, 18):
                if not native:
                    below = bool(cp.any(sr < DTYPE(0.0)))
                    above = bool(
                        cp.any(sr > DTYPE(sr_upper)))
                if below or above:
                    sr_min = float(cp.min(sr).item())
                    sr_max = float(cp.max(sr).item())
                    flat = int(
                        (cp.argmin(sr) if below else cp.argmax(sr)).item())
                    index = tuple(
                        int(value) for value in np.unravel_index(flat, sr.shape))
                    raise ValueError(
                        "microphysics SR is outside its validated range: "
                        f"min={sr_min:.9g}, max={sr_max:.9g}, index={index}, "
                        f"allowed=[0, {float(sr_upper):.9g}], "
                        f"roundoff_ulps={self._sr_roundoff_max_ulps}, "
                        f"shape={sr.shape}, accepted_updates="
                        f"{self.microphysics_updates}")
            for name, array in validated.items():
                target = getattr(self.microphysics, name)
                if array is not target:
                    target[...] = array
            accepted = self.microphysics
        else:
            def optional(value, name):
                return (None if value is None else
                        _checked_array(value, shape, f"microphysics {name}"))

            # No configured scheme can later mutate a scratch accumulator;
            # keep the legacy attachment contract for direct callers.
            accepted = MicrophysicsDiagnostics(
                rainnc=_checked_array(result.rainnc, shape,
                                      "microphysics RAINNC"),
                rainncv=_checked_array(result.rainncv, shape,
                                       "microphysics RAINNCV"),
                sr=_checked_array(result.sr, shape, "microphysics SR"),
                snownc=optional(result.snownc, "SNOWNC"),
                snowncv=optional(result.snowncv, "SNOWNCV"),
                graupelnc=optional(result.graupelnc, "GRAUPELNC"),
                graupelncv=optional(result.graupelncv, "GRAUPELNCV"),
                hailnc=optional(result.hailnc, "HAILNC"),
                hailncv=optional(result.hailncv, "HAILNCV"))
            self.microphysics = accepted
        if not slots and (bool(cp.any(accepted.sr < DTYPE(0.0))) or bool(
                cp.any(accepted.sr > DTYPE(1.0)))):
            raise ValueError("microphysics SR must be within [0, 1]")
        self._pending_rainbl += cp.maximum(
            accepted.rainncv, DTYPE(0.0))
        f = getattr(self, "fields", {})
        if "surface_rainncv" in f:
            f["surface_rainncv"] += cp.maximum(
                accepted.rainncv, DTYPE(0.0))
            for diagnostic, carrier in (
                    (accepted.snowncv, "surface_snowncv"),
                    (accepted.graupelncv, "surface_graupelncv"),
                    (accepted.hailncv, "surface_hailncv")):
                if diagnostic is not None:
                    f[carrier] += cp.maximum(diagnostic, DTYPE(0.0))
        self.microphysics_updates += 1

    def attach_surface_moisture_ledger(self, ledger) -> None:
        """Attach a ledger and seed it with the carriers' INITIAL provenance.

        Seeding matters more than it looks.  A run whose longwave is a
        declared constant never calls ``_stamp_carriers``, so without this
        the ledger would show the carrier as never-written and a reader
        could not tell "no longwave scheme, value declared at t=0" from
        "longwave scheme attached but somehow never ran".  Those are
        different defects and the ledger has to separate them.
        """
        ledger.note_carrier(
            "glw", source=f"initial:{self.glw_provenance}", model_time=0.0,
            value=float(self.fields["glw"].reshape(-1)[0]))
        for name in ("swdown", "gsw", "coszen"):
            array = self.fields.get(name)
            if array is None:
                continue
            ledger.note_carrier(
                name, source="initial:allocated", model_time=0.0,
                value=float(array.reshape(-1)[0]))
        self.surface_moisture_ledger = ledger

    def _stamp_carriers(self, state: DomainState, cfg: RunConfig) -> None:
        """Tell an attached ledger which carriers this call just rewrote.

        The SOURCE recorded is the scheme pair that produced the value, not
        the buffer it landed in, because "GLW is 300" and "GLW is 300
        because nothing computes it" are the two cases the ledger exists to
        tell apart.  A carrier absent from ``self.fields`` is absent from
        the record rather than recorded as zero.
        """
        ledger = self.surface_moisture_ledger
        now = float(state.elapsed_seconds)
        source = (f"ra_lw_physics={int(cfg.ra_lw_physics)},"
                  f"ra_sw_physics={int(cfg.ra_sw_physics)}")
        for name in ("glw", "swdown", "gsw", "coszen"):
            array = self.fields.get(name)
            if array is None:
                continue
            ledger.note_carrier(
                name, source=source, model_time=now,
                value=float(array.reshape(-1)[0]))

    def _with_cumulus_clouds(self, atmosphere):
        """The atmosphere radiation sees with the clouds its convection scheme carries itself (MSKF), if it does."""
        feedback = getattr(self.cumulus_callable, "radiation_feedback", None)
        return atmosphere if feedback is None else dict(atmosphere, cumulus_feedback=feedback)

    @_ad_seam('physics.PhysicsDriver._run_radiation')
    def _run_radiation(self, atmosphere: Mapping[str, cp.ndarray],
                       state: DomainState, cfg: RunConfig) -> None:
        """Invoke and capture one due radiation result."""
        if int(getattr(cfg, "mp_physics", 0) or 0) == 900 and getattr(cfg, "tempo_profile", "") == "gfs_v17":
            # GFS v17 forms TEMPO's radiation radii in its radiation pre-step from the state radiation sees
            # (woof.core.tempo.gfs_radiation_radii); the profile is opt-in, nothing else reaches this line.
            from woof.core.tempo import gfs_radiation_radii
            gfs_radiation_radii(state, cfg, self.fields)
        elif not getattr(self, "call_counts", {}).get("radiation", 0):
            # No microphysics has sized the start's cloud yet (woof.core.start_sizes, WOOF_START_SIZES).
            from woof.core.start_sizes import fill as size_the_start
            size_the_start(state, cfg, atmosphere)
        radiation_fields = self.fields
        cloud_view = None
        atmosphere, state = radiation_total_ice(atmosphere, state)
        radiation_state = state
        atmosphere = self._with_cumulus_clouds(atmosphere)
        if int(cfg.icloud) == 3 or cfg.cu_rad_feedback:
            from woof.core.cloud_fraction import prepare_radiation_clouds
            cloud_view = prepare_radiation_clouds(
                atmosphere, radiation_fields, state, cfg)
            atmosphere = cloud_view.atmosphere
            radiation_fields = cloud_view.fields
            radiation_state = cloud_view.state
        if int(getattr(cfg, "alb_sol", 0)) == 1:
            # The fork's radiation driver updates ALBSOL before shortwave,
            # at the same interval-midpoint sun as legacy RRTMG. RUC owns
            # these live arrays between calls; ALBEDO remains independent.
            from woof.core.solar_albedo import solar_albedo_radiation_call
            from woof.core.swint import calendar_scalars
            geometry = self.radiation_callable
            if any(not hasattr(geometry, name) for name in (
                    "start_time", "latitude_deg", "longitude_deg")):
                raise ValueError(
                    "alb_sol=1 needs the radiation callable's UTC start time, "
                    "latitude_deg and longitude_deg to evaluate local sun angle")
            julian, xtime, gmt = calendar_scalars(
                geometry.start_time, state.elapsed_seconds,
                generation=getattr(cfg, "solar_generation", "wrf_480"))
            minutes = np.float32(cfg.radt if cfg.radt > 0.0
                                 else cfg.radt_minutes)
            initialize = (float(state.elapsed_seconds) == float(
                getattr(state, "domain_start_offset", 0.0) or 0.0))
            if WRF_EXACT:
                # Strict: the fork's own radconst + calc_coszen on the device
                # (solar_albedo_radiation_call, swint_coszen_loc, no clamp),
                # graded word for word by tools/fork_forms_oracle.
                shape = self.fields["albedo"].shape
                solar_albedo_radiation_call(
                    self.fields,
                    cp.asarray(geometry.latitude_deg, dtype=cp.float32).reshape(shape),
                    cp.asarray(geometry.longitude_deg, dtype=cp.float32).reshape(shape),
                    julian, xtime, gmt, minutes, initialize=initialize)
            else:
                from woof.core.solar_albedo import update_solar_albedo_cuda
                from woof.core.rrtmg_legacy import radconst, calc_coszen

                def host(value):
                    return cp.asnumpy(value) if isinstance(value, cp.ndarray) else value
                if getattr(cfg, 'solar_generation', 'wrf_480') != 'wrf_461':
                    from woof.core.solar import solar_geometry_device
                    from datetime import timedelta
                    _ds, cosine, _ha = solar_geometry_device(
                        julian, xtime + minutes * np.float32(0.5), gmt,
                        geometry.latitude_deg, geometry.longitude_deg,
                        generation=getattr(cfg, 'solar_generation', 'wrf_480'),
                        year=(geometry.start_time + timedelta(
                            seconds=float(state.elapsed_seconds))).year)
                else:
                    declin, _ = radconst(julian)
                    cosine = calc_coszen(
                        julian, xtime + minutes * np.float32(0.5), gmt,
                        np.asarray(host(geometry.latitude_deg), np.float32).reshape(-1),
                        np.asarray(host(geometry.longitude_deg), np.float32).reshape(-1),
                        declin, generation='wrf_461')
                update_solar_albedo_cuda(
                    self.fields, cp.asarray(cosine).reshape(self.fields["albedo"].shape),
                    initialize=initialize)
            radiation_fields = dict(radiation_fields, albedo=self.fields["albsol"])
        # A split run's rank computes its owned columns and takes the halo
        # from its neighbours (woof.core.radiation_columns); else as called.
        from woof.core.sparse_radiation import get_controller, sparse_radiation_enabled
        if sparse_radiation_enabled() and hasattr(self.radiation_callable, "computing_columns"):
            ctl = get_controller(self)
            result = ctl.invoke(
                self.radiation_callable,
                atmosphere=atmosphere, fields=radiation_fields, state=radiation_state, cfg=cfg)
        else:
            from woof.core.radiation_columns import call_radiation
            result = call_radiation(
                self.radiation_callable,
                atmosphere=atmosphere, fields=radiation_fields, state=radiation_state, cfg=cfg)
        if not isinstance(result, RadiationResult):
            raise TypeError("radiation callable must return RadiationResult")
        if cloud_view is not None and int(cfg.icloud) == 3:
            result.cldfra = cloud_view.fraction
        if self.cloud_shadow3d is not None:
            # Before anything below stores a surface flux, so the swint fit,
            # the slope stage and the land read the moved shadow.
            result = self.cloud_shadow3d.after_radiation(
                result, atmosphere=atmosphere, fields=radiation_fields,
                state=state, cfg=cfg,
                itimestep=domain_itimestep(state, cfg.dt))
        nz, ny, nx = state.p.shape
        shape = (nz, ny, nx)
        self.rthratenlw = _checked_array(
            result.rthratenlw, shape, "radiation rthratenlw")
        self.rthratensw = _checked_array(
            result.rthratensw, shape, "radiation rthratensw")
        expected_fluxes = radiation_boundary_flux_names(cfg)
        if expected_fluxes:
            if result.boundary_fluxes is None or set(result.boundary_fluxes) != set(expected_fluxes):
                raise ValueError("radiation omitted its declared top/bottom fluxes; "
                                 "history and accumulated radiative energy would be incomplete")
            for name in expected_fluxes:
                self.fields[name][...] = _checked_array(
                    result.boundary_fluxes[name], (ny,nx), "radiation "+name)
        swdown = _checked_array(
            result.swdown, (ny, nx), "radiation SWDOWN")
        glw = _checked_array(result.glw, (ny, nx), "radiation GLW")
        total = _radiation_driver_total(
            cfg, result.rthraten_total, self.rthratenlw, self.rthratensw, shape)
        self.rthraten[...] = total
        if getattr(self, "_wrf_rthraten", None) is not None:
            self._wrf_rthraten[...] = total
            self._wrf_rthraten_coupled = False
        self.radiation_tendencies = couple_column_tendencies(
            state, cfg, rtheta=total,
            shared_zero_components=("ru", "rv", "rqv", "rqc"))
        if "uw_cldfra" in self.fields:
            # WRF's grid%cldfra is written by the radiation driver on due
            # steps and read by the UW PBL on every step (bl_pbl_physics=9
            # allocates this field and nothing else reads it).
            from woof.core.uwpbl import uwpbl_radiation_cloud_fraction
            if cloud_view is not None:
                self.fields["uw_cldfra"][...] = cloud_view.fraction
            else:
                uwpbl_radiation_cloud_fraction(
                    atmosphere, cfg, self.fields["uw_cldfra"], state=state)
        self.fields["swdown"][...] = swdown
        self.fields["glw"][...] = glw
        if result.flux_diagnostics is not None:
            for index, name in enumerate(self.radiation_callable.diagnostics):
                self.radiation_flux_diagnostics[index][...] = _checked_array(result.flux_diagnostics[name], (ny,nx), name)
        if "swddir" in self.fields:
            # BEP+BEM's direct/diffuse split.  A scheme that computes it
            # hands it over; for any other the urban coupler applies the
            # radiation driver's Ruiz-Arias split right after this call,
            # on the same radiation-time sun (UrbanCoupler.update_solar).
            if result.swddir is not None and result.swddif is not None:
                self.fields["swddir"][...] = _checked_array(
                    result.swddir, (ny, nx), "radiation SWDDIR")
                self.fields["swddif"][...] = _checked_array(
                    result.swddif, (ny, nx), "radiation SWDDIF")
                self._swdd_from_scheme = True
            else:
                self._swdd_from_scheme = False
        if self._swdd_from_scheme and result.coszen is not None:
            # Native horizontal beam / the producer's own zenith cosine.
            # Keep the actual scheme split; never call a decomposition native.
            cosine = _checked_array(result.coszen, (ny, nx), "radiation COSZEN")
            if "swddni" not in self.fields:
                self.fields["swddni"] = cp.zeros((ny, nx), dtype=DTYPE)
            cp.divide(self.fields["swddir"], cp.maximum(cosine, 1.0e-6),
                      out=self.fields["swddni"])
            # An elementwise masked store: boolean-mask assignment counts the
            # mask on the host (a D2H read every radiation step, refused
            # inside a graph capture).
            cp.copyto(self.fields["swddni"], DTYPE(0.0), where=cosine <= DTYPE(0.0))
            # FLG has a private solar angle distinct from the driver's
            # COSZEN. Preserve the DNI it actually computed with that angle.
            if (radiation_scheme_ids(cfg)[0] == 7 and result.flux_diagnostics
                    and "SWDDNI" in result.flux_diagnostics):
                self.fields["swddni"][...] = _checked_array(
                    result.flux_diagnostics["SWDDNI"], (ny,nx), "radiation SWDDNI")
        if getattr(self, "column_surface_params", None) is not None and self.ra_sw_physics == 4:
            if result.spectral_surface is None:
                raise ValueError("the column land surface needs SWVISDIR, SWVISDIF, "
                                 "SWNIRDIR and SWNIRDIF; this radiation adapter returns none")
            for key, value in result.spectral_surface.items():
                self.fields[key][...] = _checked_array(value, (ny, nx), key)
        if "gsw" in self.fields:
            if result.gsw is None:
                raise ValueError(
                    "RUC, Grell 3D or a chem process reads "
                    "radiation-time GSW, and the radiation callable "
                    "returned none")
            self.fields["gsw"][...] = _checked_array(
                result.gsw, (ny, nx), "radiation GSW")
        if "coszen" in self.fields:
            if result.coszen is None:
                raise ValueError(
                    "the radiation inventory declares carried COSZEN, "
                    "but the callable omitted the solar angle used by its fluxes")
            self.fields["coszen"][...] = _checked_array(
                result.coszen, (ny, nx), "radiation COSZEN")
        if self.swint is not None:
            # WRF swint_opt = 1, the radiation-step half: fit this call's
            # SWDDIR/SWDOWN against the stored reference at the call's own
            # coszen, store the call as the reference, then evaluate the
            # fit at the current sun (module_radiation_driver.F:2403-2409
            # and :2422-2440; woof.core.swint).  SWDOWN, SWDDIR, SWDDIF,
            # SWDDNI and GSW leave this call as the interpolation's
            # values, exactly as they leave WRF's driver on a radiation
            # step.
            if result.coszen is None:
                raise ValueError(
                    "swint_opt=1 needs the radiation call's COSZEN (the "
                    "interval-midpoint zenith cosine the fit is anchored "
                    "to); this radiation callable returned none")
            self.swint.radiation_step(
                self.fields,
                albedo=radiation_fields["albedo"],
                coszen=_checked_array(result.coszen, (ny, nx),
                                      "radiation COSZEN"),
                swddir=(None if result.swddir is None else _checked_array(
                    result.swddir, (ny, nx), "radiation SWDDIR")),
                elapsed_seconds=float(state.elapsed_seconds))
            self._swdd_from_scheme = True
        # CARRIER CONTRACT.  Stamped HERE rather than at the consumer
        # because this is the one place that knows a carrier was actually
        # RECOMPUTED rather than re-read.  The consumer's freshness
        # question -- "how old is the longwave this surface call is about
        # to eat" -- is answerable only against this timestamp, and the
        # answer has to come from the producer's own call site or it is
        # just a restatement of the buffer's existence.
        now = float(state.elapsed_seconds)
        if self.carriers is None:
            raise CarrierContractError(
                "the radiation seam has no carrier contract to stamp; a "
                "PhysicsDriver assembled outside initialize_physics must "
                "carry one, because provenance recorded nowhere is "
                "provenance lost")
        for name in ("glw", "swdown", "gsw", "coszen"):
            if name not in self.fields:
                continue
            # A DECLARED longwave SURVIVES the radiation call: with
            # ra_lw_physics=0 the shortwave-only adapters return the GLW
            # array they were handed (woof/core/dudhia.py), so the buffer
            # is unchanged and relabelling it "produced by a radiation
            # scheme" would be the exact mislabelling this contract exists
            # to stop.  Its declared source and its timelessness both hold.
            if (name == "glw" and int(cfg.ra_lw_physics) == 0
                    and self.carriers.source("glw") in (
                        CARRIER_SOURCE_DECLARED_CONSTANT,
                        CARRIER_SOURCE_EXTERNAL_ARRAY)):
                continue
            self.carriers.declare(
                name, source=CARRIER_SOURCE_RADIATION_SCHEME,
                model_time=now, step_seconds=adaptive_step(cfg))
        # CARRIER PROVENANCE, ledger half.  Stamped only when a ledger is
        # attached; the contract above is unconditional.
        if self.surface_moisture_ledger is not None:
            self._stamp_carriers(state, cfg)
        if self.olr is not None:
            # Fail closed rather than republish the previous call's flux:
            # the buffer only exists because the attached scheme declared
            # it computes one, so a missing OLR is a broken scheme, not a
            # configuration in which OLR is undefined.
            if result.olr is None:
                raise ValueError(
                    "the attached radiation callable declares publishes_olr "
                    "but returned no OLR (TOA outgoing longwave)")
            self.olr[...] = _checked_array(
                result.olr, (ny, nx), "radiation OLR")
        if self.aod5503d is not None:
            if result.aod5503d is None or result.aerosol2d is None:
                raise ValueError("aer_opt=2 radiation returned no aerosol diagnostics; requested AOD history would retain allocation zeros")
            self.aod5503d[...] = _validated_array(result.aod5503d,(nz,ny,nx),"radiation AOD5503D")
            for key,value in self.aerosol2d.items():
                value[...] = _validated_array(result.aerosol2d[key],(ny,nx),key)
        if self.aodtot is not None:
            if result.aodtot is None:
                raise ValueError("aer_opt=1 radiation returned no AODTOT; zero aerosol would hide a missing interpolation")
            self.aodtot[...] = _checked_array(result.aodtot, (ny, nx), "radiation AODTOT")
        if self.cldfra is not None:
            if result.cldfra is None:
                raise ValueError(
                    "the attached radiation callable declares "
                    "publishes_cldfra but returned no CLDFRA (radiation "
                    "cloud fraction)")
            # Validated view copied straight into the held buffer: one
            # (nz, ny, nx) copy, not _checked_array's extra owned copy.
            self.cldfra[...] = _validated_array(
                result.cldfra, (nz, ny, nx), "radiation CLDFRA")
        # WRF's slope_rad / topo_shading: what the radiation driver leaves
        # for the surface driver (diffuse fraction, solar geometry, shadow
        # mask).  None on every domain that does not turn slope_rad on.
        if self.topo_shortwave is not None:
            self.topo_shortwave.after_radiation(result, state, cfg)

        eclipse = getattr(self, "eclipse", None)
        if eclipse is not None and not getattr(self.radiation_callable,"native_eclipse",False):
            eclipse.capture(self)
            eclipse.apply(self, state, cfg)

    def _run_cumulus(self, atmosphere: Mapping[str, cp.ndarray],
                      state: DomainState, cfg: RunConfig) -> None:
        """Invoke one due cumulus call and capture or hold-merge its result.

        Results carrying ``nca_seconds`` follow WRF's KF driver
        persistence: only columns whose hold expired accept the new
        rates, PRATEC, RAINCV, and NCA -- ``KF_eta_CPS`` skips
        recomputation while ``NCA(I,J) .ge. 0.5*DT``
        (module_cu_kfeta.F:410-412) and zeroes the eligible columns'
        tendencies/RAINCV/PRATEC before each column call (414-440), so
        the batched kernel's outputs for eligible non-triggering columns
        are already zero and discarding the held columns' outputs here
        is the same contract as skipping them.  Results without
        ``nca_seconds`` keep the Task-1 attachment contract.
        """
        bind = getattr(self.cumulus_callable, "bind_driver", None)
        if bind is not None:
            # Optional adapter hook (the update_trigger_history idiom): GF
            # reads the held radiative rates through it.  Idempotent.
            bind(self)
        result = self.cumulus_callable(
            atmosphere=atmosphere, fields=self.fields, state=state, cfg=cfg)
        if not isinstance(result, CumulusResult):
            raise TypeError("cumulus callable must return CumulusResult")
        if getattr(cfg, "physics_order", "wrf") == "gfs_v17":
            self._gfs_deep_momentum = (result.rucuten, result.rvcuten)
        nz, ny, nx = state.p.shape
        if getattr(cfg, "shcu_physics", 0) in (3, 4, 6):
            shallow_raincv = (result.raincv if result.raincv is not None else result.rainc)
            if shallow_raincv is not None:
                self.cu_raincv[...] = shallow_raincv
        shape = (nz, ny, nx)
        native_kf = _is_native_kf_result(
            result, self.cumulus_callable, state, cfg, shape)
        if ('htop' in self.fields and result.cloud_base is not None
                and result.cloud_top is not None):
            base = _checked_array(result.cloud_base, (ny, nx), 'convective cloud base')
            top = _checked_array(result.cloud_top, (ny, nx), 'convective cloud top')
            # Native cumulus drivers assign their bounds on every call.
            # KF skips columns still under NCA; its eligible no-cloud result
            # resets CUTOP=KTS, CUBOT=KTE+1 (module_cu_kfeta.F:438-439).
            if result.nca_seconds is not None:
                eligible = self.cu_nca < DTYPE(0.5) * DTYPE(_model_clock_dt(cfg))
                cp.copyto(self.fields['hbot'], base, where=eligible)
                cp.copyto(self.fields['htop'], top, where=eligible)
            else:
                self.fields['hbot'][...] = base
                self.fields['htop'][...] = top

        from woof.core.gf import is_native_gf_result, validate_native_gf_result

        native_gf = is_native_gf_result(
            result, self.cumulus_callable, state, cfg)
        if native_kf or native_gf:
            if native_kf:
                _validate_native_kf_result(result, state)
            else:
                validate_native_gf_result(result, state)
            # Exact provenance permits read-only use of fresh launch outputs.
            # The branches below copy rates into persistent driver storage
            # and coupling produces independent tendencies on this stream.
            rtheta = result.rthcuten
            rqv = result.rqvcuten
            rqc = result.rqccuten
            rqi = result.rqicuten
            rqr = result.rqrcuten
            rqs = result.rqscuten
        else:
            rtheta = _checked_array(
                result.rthcuten, shape, "cumulus rthcuten")
            rqv = _checked_array(result.rqvcuten, shape, "cumulus rqvcuten")
            rqc = (None if result.rqccuten is None else _checked_array(
                result.rqccuten, shape, "cumulus rqccuten"))
            rqi = (None if result.rqicuten is None else _checked_array(
                result.rqicuten, shape, "cumulus rqicuten"))
            rqr = (None if result.rqrcuten is None else _checked_array(
                result.rqrcuten, shape, "cumulus rqrcuten"))
            rqs = (None if result.rqscuten is None else _checked_array(
                result.rqscuten, shape, "cumulus rqscuten"))
        if (getattr(cfg, "cumulus_dry_mass_coupling", False)
                and cfg.cu_physics in CUMULUS_DRY_MASS_POWER):
            # WB4: with the factor the column loses what it rains, on the
            # dry mass its mixing ratios are carried on.
            frame = atmosphere["qv"] + DTYPE(1.0)
            if CUMULUS_DRY_MASS_POWER[cfg.cu_physics] < 0:
                frame = DTYPE(1.0) / frame
            rqv, rqc, rqi, rqr, rqs = (
                None if rate is None else rate * frame
                for rate in (rqv, rqc, rqi, rqr, rqs))
        elif (getattr(cfg, "cumulus_dry_mass_coupling", False)
                and cfg.cu_physics in CUMULUS_VAPOUR_DRY_MASS_POWER):
            # WB4, Zhang-McFarlane: its cloud water carries the factor
            # already, its vapour carries it twice.
            rqv = rqv / (atmosphere["qv"] + DTYPE(1.0))
        ru, rv = result.rucuten, result.rvcuten
        if getattr(cfg, "cumulus_dry_mass_coupling", False) and cfg.cu_physics in SAS_CUMULUS_SCHEMES:
            # WB4, the Arakawa-Schubert schemes: a layer mass of their own.
            from woof.core.sas_budget import (LAYER_GAS_CONSTANT, SPECIFIC_HUMIDITY_SCHEMES, to_model_layers)
            rtheta, rqv, rqc, rqi, ru, rv = to_model_layers(
                atmosphere, gas_constant=LAYER_GAS_CONSTANT[cfg.cu_physics], rtheta=rtheta, rqv=rqv, rqc=rqc, rqi=rqi, ru=ru, rv=rv,
                change_of_ratio_over=(float(_model_clock_dt(cfg)) * max(1, int(self.stepcu))
                                      if cfg.cu_physics in SPECIFIC_HUMIDITY_SCHEMES else None))
        unsupported = []
        if getattr(state, "qi", None) is None and rqi is not None:
            unsupported.append("rqicuten")
        if getattr(state, "qs", None) is None and rqs is not None:
            unsupported.append("rqscuten")
        if unsupported:
            names = ", ".join(unsupported)
            raise ValueError(
                f"custom cumulus result supplies {names} without matching "
                "state prognostics; supply phase/latent-energy-consistent "
                "folded tendencies and omit unsupported frozen categories")
        if result.nca_seconds is None:
            if result.pratec is not None and not result.persistent_pratec:
                raise ValueError("cumulus pratec requires nca_seconds or persistent_pratec")
            if result.persistent_pratec:
                if result.pratec is None or result.rainc is not None:
                    raise ValueError("persistent_pratec requires a rain rate and no interval increment; both would count rain twice")
                self.cu_pratec[...] = _checked_array(result.pratec, (ny, nx), "cumulus PRATEC")
                self.cu_raincv[...] = (
                    self.cu_pratec * DTYPE(_model_clock_dt(cfg))
                    if result.raincv is None else
                    _checked_array(result.raincv, (ny, nx), "cumulus RAINCV"))
            self.retain_cumulus_history(result, state, validated=native_kf or native_gf)
            news = {
                "rthcuten": rtheta, "rqvcuten": rqv,
                "rqccuten": (cp.zeros(shape, dtype=DTYPE) if rqc is None
                             else rqc),
                "rqicuten": (cp.zeros(shape, dtype=DTYPE) if rqi is None
                             else rqi),
                "rqrcuten": (cp.zeros(shape, dtype=DTYPE) if rqr is None
                             else rqr),
                "rqscuten": (cp.zeros(shape, dtype=DTYPE) if rqs is None
                             else rqs),
            }
            for name, new in news.items():
                self.cu_rates[name][...] = new
            # ru/rv WERE MISSING HERE, and that is the whole of the
            # Phase 2 momentum extension being inert.  CumulusResult
            # carried them, __post_init__ validated them as a pair, the
            # kernel graded them at max_ulp == 0 -- and this call, the
            # last hop, dropped them on the floor.
            #
            # Found by ABLATION, not by any of those checks: a build with
            # the momentum tendencies withheld produced output
            # BIT-IDENTICAL to one with them present, 141 of 141 frames
            # and track.csv.  Nothing that inspects the value can see a
            # value that is never consumed; only removing it and finding
            # no difference can.
            self.cumulus_tendencies = couple_column_tendencies(
                state, cfg, rtheta=rtheta, rqv=rqv,
                rqc=(None if cfg.cu_physics == 99 and cfg.mp_physics == 0
                     else rqc), rqr=rqr,
                rqi=rqi, rqs=rqs, ru=ru, rv=rv,
                shared_zero_components=(("ru", "rv") if cfg.cu_physics == 1
                    and result.rucuten is None and result.rvcuten is None else ()))
            self.cumulus_tendencies.materialize(
                _cumulus_optional_tendency_components(cfg))
            if result.scalar_tendencies:
                from woof.core.cam5_runtime import couple_numbers
                rates = {name: _validated_array(rate, shape, f"cumulus {name}")
                         for name, rate in result.scalar_tendencies.items()}
                self.cumulus_tendencies.extra_scalars = couple_numbers(
                    self, state, cfg, rates)
            if result.rainc is not None:
                increment = (result.rainc if native_gf else _checked_array(
                    result.rainc, (ny, nx), "cumulus RAINC increment"))
                self.rainc += increment
                if 'cuppt' in self.fields:
                    self.fields['cuppt'] += increment / DTYPE(1000.0)
                # Convective rain also wets the surface (RAINBL, WRF
                # module_surface_driver.F:1566) on the legacy contract.
                self._pending_rainbl += cp.maximum(increment, DTYPE(0.0))
                if "surface_rainncv" in getattr(self, "fields", {}):
                    self.fields["surface_raincv"] += cp.maximum(
                        increment, DTYPE(0.0))
            return
        if result.pratec is None:
            raise ValueError(
                "cumulus results with nca_seconds must include pratec")
        if native_kf:
            nca_new = result.nca_seconds
            pratec_new = result.pratec
        else:
            nca_new = _checked_array(
                result.nca_seconds, (ny, nx), "cumulus nca_seconds")
            pratec_new = _checked_array(
                result.pratec, (ny, nx), "cumulus PRATEC")
        # DT in every KF driver formula is WRF's model-clock step, not the
        # internal integration substep (Task 6b audit).
        clock_dt = _model_clock_dt(cfg)
        from woof.core.kf import kf_nca_contract

        # KF-eta skips a column while NCA >= 0.5*DT (module_cu_kfeta.F:410);
        # the previous scheme while NCA > 0.5*DT (module_cu_kf.F:235).
        if kf_nca_contract(getattr(cfg, "cu_physics", 1)).hold_inclusive:
            eligible = self.cu_nca < DTYPE(0.5) * DTYPE(clock_dt)
        else:
            eligible = self.cu_nca <= DTYPE(0.5) * DTYPE(clock_dt)
        news = {
            "rthcuten": rtheta, "rqvcuten": rqv,
            "rqccuten": (cp.zeros(shape, dtype=DTYPE) if rqc is None
                         else rqc),
            "rqicuten": (cp.zeros(shape, dtype=DTYPE) if rqi is None
                         else rqi),
            "rqrcuten": (cp.zeros(shape, dtype=DTYPE) if rqr is None
                         else rqr),
            "rqscuten": (cp.zeros(shape, dtype=DTYPE) if rqs is None
                         else rqs),
        }
        for name, new in news.items():
            cp.copyto(self.cu_rates[name], new, where=eligible[None])
        if result.cloud_fields is not None:
            for name,new in result.cloud_fields.items():
                cp.copyto(self.fields[name],new,where=eligible[None])
        self.retain_cumulus_history(result, state, eligible=eligible, validated=native_kf)
        cp.copyto(self.cu_pratec, pratec_new, where=eligible)
        # RAINCV = DT*PRATEC (module_cu_kfeta.F:2504-2505, 2642-2643).
        raincv_new = (DTYPE(clock_dt) * pratec_new if result.raincv is None
                      else _checked_array(result.raincv, (ny, nx), "cumulus RAINCV"))
        if result.raincv is not None and not callable(getattr(
                self.cumulus_callable, "advance_rain_clock", None)):
            raise ValueError("cumulus RAINCV requires its producer's advance_rain_clock: "
                             "the PRATEC round trip would change its per-step rain word")
        cp.copyto(self.cu_raincv, raincv_new, where=eligible)
        # WRF assigns NCA only when a column triggers (2570, 2573); a
        # stale NCA on an eligible column is <= 0 by construction and the
        # scheme reports 0 for non-triggering columns, so the flat
        # eligible-column assignment is identical under both driver
        # predicates (>= 0.5*DT and > 0).
        cp.copyto(self.cu_nca, nca_new, where=eligible)
        for name, value in (("rucuten", result.rucuten), ("rvcuten", result.rvcuten)):
            if value is not None:
                if name not in self.cu_rates:
                    raise ValueError("held cumulus momentum needs declared persistent rate storage before coupling")
                cp.copyto(self.cu_rates[name], _checked_array(value, shape, "cumulus " + name), where=eligible[None])
        # Held momentum is coupled through the same A-grid to staggered route.
        cumulus_components = _cumulus_optional_tendency_components(cfg)
        # KFSCHEME adds RQCCUTEN only when P_QC is a carried scalar
        # (module_physics_addtendc.F:1138-1143). WRF's mp_physics=0
        # passiveqv package carries only qv (Registry.EM_COMMON:3018).
        # Keep the native raw rate for replay/restart, but do not apply it
        # to woof's always-allocated cloud-water storage in that package.
        self.cumulus_tendencies = couple_column_tendencies(
            state, cfg, rtheta=self.cu_rates["rthcuten"],
            rqv=self.cu_rates["rqvcuten"],
            rqc=(None if cfg.cu_physics == 99 and cfg.mp_physics == 0
                 else self.cu_rates["rqccuten"]),
            rqr=(self.cu_rates["rqrcuten"]
                 if "rqr" in cumulus_components else None),
            rqi=(self.cu_rates["rqicuten"]
                 if "rqi" in cumulus_components else None),
            rqs=(self.cu_rates["rqscuten"]
                 if "rqs" in cumulus_components else None),
            ru=self.cu_rates.get("rucuten"), rv=self.cu_rates.get("rvcuten"),
            shared_zero_components=(("ru", "rv") if cfg.cu_physics == 1 else ()))
        self.cumulus_tendencies.materialize(cumulus_components)

    def _advance_cumulus_clock(self, state: DomainState,
                               cfg: RunConfig) -> None:
        """Per-model-step WRF ``advance_ppt`` for the held KF cumulus state.

        Transcribed from solve_em.F:3558-3571 (one call per model-CLOCK
        step, after the physics tendencies are in play and before the later
        microphysics_driver call at :3689-3720) and
        module_physics_addtendc.F:2139-2145 plus its KFETASCHEME case at
        2196-2231: RAINC accumulates ``PRATEC*DT`` every step; a positive
        NCA has the stored tendencies zeroed once ``NINT(NCA/DT) <= 1``
        and is then decremented by DT.  WRF leaves RAINCV/PRATEC alone at
        expiry (the zeroing at 2216-2217 is commented out), so the rate
        keeps accumulating until the column's next scheme call replaces
        it; ``cumulus_rain_ends_with_hold`` (the default) clears it with the
        tendencies.  Under the compatibility substep integration
        (``cfg.clock_dt > cfg.dt``) the advance runs once per clock step,
        on its final internal substep, with DT = clock_dt; because it runs
        after ``_compose_tendencies``, expiry leaves this step's already
        copied/mass-coupled RK target intact while clearing the persistent
        raw rates before post-RK microphysics.  Thus Morrison does not seed
        number moments from an expired KF rate.  Legacy results never set
        NCA above zero, so this is a no-op for them.
        """
        from woof.core.domain_step import domain_elapsed, domain_epoch
        if cfg.cu_physics == 99:
            from woof.core.cu99_launch import plan_step
            plan = plan_step(elapsed=state.elapsed_seconds, epoch=domain_epoch(state), dt=cfg.dt,
                clock_dt=getattr(cfg, "clock_dt", 0.0),
                cudt_minutes=cfg.cudt_minutes)
            if not plan.advance:
                return
            clock_dt = plan.clock_dt
        else:
            clock_dt = _model_clock_dt(cfg)
            # Only internal substeps (clock_dt > dt) wait for the clock
            # step's end.  Without substeps every step IS a clock step:
            # under an adaptive clock the elapsed time is a sum of unequal
            # steps and is almost never a multiple of the current dt, so
            # the phase test skipped WRF's every-step advance_ppt (RAINC,
            # NCA countdown, KF expiry) on nearly every step.  Fix from
            # jacobbieker/woof pull request 278 (Apache-2.0).
            end = domain_elapsed(state) + float(cfg.dt)
            remainder = abs(math.fmod(end, clock_dt))
            if (clock_dt > float(cfg.dt) and min(
                    remainder, clock_dt - remainder) > 1.0e-6 * clock_dt):
                return
        dt = DTYPE(clock_dt)
        from woof.core.kf import kf_nca_contract

        # NINT(NCA/DT) .le. 1 under KFETASCHEME
        # (module_physics_addtendc.F:2201), .le. 0 under KFSCHEME (:2155).
        expiry_steps = kf_nca_contract(99 if cfg.cu_physics == 99 else 1).expiry_steps
        surface_raincv = (
            getattr(self, "fields", {})["surface_raincv"]
            if "surface_rainncv" in getattr(self, "fields", {})
            else None)
        rain_clock = getattr(getattr(self, "cumulus_callable", None), "advance_rain_clock", None)
        if (getattr(cfg, "cumulus_rain_ends_with_hold", False)
                and cfg.cu_physics in CUMULUS_HOLD_SCHEMES
                and getattr(self, "cu_raincv", None) is not None):
            # RAINCV is the rain of this step: the buckets, the climate means and
            # AFWA read it after the clock, so an ended event's goes one step later.
            health_ledger.masked_clear(
                self.cu_pratec == DTYPE(0.0), self.cu_raincv)
        if 'cuppt' in getattr(self, "fields", {}):
            # advance_ppt's CUPPT (module_physics_addtendc.F:2293): the rain
            # since the last radiation call, which GFDL radiation (99) turns
            # into convective cloud cover.  Ahead of every route below: the
            # fused launch does not carry it, and a card run left it at zero.
            fallen = (self.cu_pratec * dt if rain_clock is None
                      else self.cu_raincv)
            self.fields['cuppt'] += fallen / DTYPE(1000.0)
        if rain_clock is not None:
            self._cu_expiry_pending = True
            rain_clock(rainc=self.rainc, pending_rainbl=self._pending_rainbl,
                       surface_raincv=surface_raincv, nca=self.cu_nca,
                       raincv=self.cu_raincv, expiring=self.cu_expiring, dt=dt)
            cloud_clock = getattr(getattr(self, "cumulus_callable", None), "advance_cloud_clock", None)
            if cloud_clock is not None:
                cloud_clock(nca=self.cu_nca, dt=dt, fields=self.fields)
            self._end_rain_with_hold(cfg)
            self.finish_step()
            return
        held_raincv = self.cu_raincv if cfg.cu_physics == 14 else None
        if cumulus_clock.device_arrays(
                self.rainc, self._pending_rainbl, self.cu_nca,
                self.cu_pratec, self.cu_expiring,
                *(() if surface_raincv is None else (surface_raincv,))):
            # The statements below as one launch, operation for operation
            # (woof.core.cumulus_clock); they were about 13 launches from
            # Python on every step of every cumulus suite.
            self._cu_expiry_pending = True
            cumulus_clock.advance(
                rainc=self.rainc, pending_rainbl=self._pending_rainbl,
                surface_raincv=surface_raincv, nca=self.cu_nca,
                pratec=self.cu_pratec, expiring=self.cu_expiring, dt=dt, raincv=held_raincv, expiry_steps=expiry_steps)
            cloud_clock = getattr(getattr(self, "cumulus_callable", None), "advance_cloud_clock", None)
            if cloud_clock is not None:
                cloud_clock(nca=self.cu_nca, dt=dt, fields=self.fields)
            self._end_rain_with_hold(cfg)
            self.finish_step()
            return
        self.rainc += self.cu_pratec * dt
        # WRF's surface driver adds convective rain to RAINBL every step
        # (module_surface_driver.F:1566, RAINBL += RAINCV + RAINNCV with
        # RAINCV = PRATEC*DT); the microphysics half arrives through
        # accept_microphysics.  Final-review MAJOR: Noah previously never
        # saw KF rain at all.
        surface_increment = (
            cp.maximum(self.cu_pratec, DTYPE(0.0)) * dt
            if held_raincv is None else cp.maximum(held_raincv, DTYPE(0.0)))
        self._pending_rainbl += surface_increment
        # Same predicate as the fused launch above: the land surface's
        # rain carriers are allocated.
        if surface_raincv is not None:
            self.fields["surface_raincv"] += surface_increment
        active = self.cu_nca > DTYPE(0.0)
        # Fortran NINT rounds half away from zero; NCA > 0 in this branch,
        # so floor(x + 0.5) is exact NINT.
        expiring = active & (cp.floor(self.cu_nca / dt + DTYPE(0.5))
                             <= DTYPE(expiry_steps))
        # Set before publishing the device mask so an exception during any
        # subsequent enqueue leaves compute() able to retry finalization.
        self._cu_expiry_pending = True
        self.cu_expiring[...] = expiring
        self.cu_nca[...] = cp.where(active, self.cu_nca - dt, self.cu_nca)
        cloud_clock = getattr(getattr(self, "cumulus_callable", None), "advance_cloud_clock", None)
        if cloud_clock is not None:
            cloud_clock(nca=self.cu_nca, dt=dt, fields=self.fields)
        self._end_rain_with_hold(cfg)
        self.finish_step()

    def _skin_heat_with_rain(self, atmosphere, state, cfg):
        """HFX for the sea skin (sst_skin = 1) with the heat the last step's rain and snow take.  WRF's skin gets none and
        stood 0.15 to 0.25 C too warm in heavy rain (tests/test_sstskin_rain.py); strict numerics keeps it."""
        from woof.core.kernels import get_kernel
        f, fell = self.fields, self.microphysics
        out = cp.empty_like(f["hfx"])
        convective = self.cu_pratec if self.cu_pratec is not None else np.uintp(0)
        get_kernel("sstskin_rain", "sstskin_with_rain_heat")(
            ((out.size + 127) // 128,), (128,),
            (f["xland"], f["hfx"], f["tsk"], cp.ascontiguousarray(atmosphere["temperature"][0]),
             cp.ascontiguousarray(atmosphere["pressure"][0]), cp.ascontiguousarray(state.qv[0]), fell.rainncv, fell.sr,
             convective, out, DTYPE(_model_clock_dt(cfg)), np.int32(out.size)))
        return out

    def _end_rain_with_hold(self, cfg) -> None:
        """WB4: the event whose tendencies end with this step rains no more.

        It has rained its RAINCV*NIC, all the water its tendencies took.
        WRF's PRATEC falls on until the scheme's next call; see
        ``RunConfig.cumulus_rain_ends_with_hold``.  Nothing expires under a
        scheme without a hold, so the clear then writes nothing.
        """
        if not getattr(cfg, "cumulus_rain_ends_with_hold", False):
            return
        mask = self.cu_expiring != DTYPE(0.0)
        health_ledger.masked_clear(mask, self.cu_pratec)

    def finish_step(self) -> None:
        """Finalize a KF expiry after the current RK target was composed.

        WRF's ``advance_ppt`` clears expired ``Q*CUTEN`` before the later
        microphysics driver, so Morrison must see zero raw rain/snow/ice
        rates on the expiry step.  woof advances the timer during its pre-RK
        driver call, after copying the current forcing into ``tendencies``;
        clearing these persistent copies therefore preserves current-step RK
        forcing and changes only Morrison plus the next compose.  No
        volume-rate copy is allocated.

        THE EARLY RETURN IS GONE, ON PURPOSE.  It used to read
        ``bool(self.cu_expiring.any())`` -- a host branch over device data --
        and skip the clears when nothing was expiring.  Two things were wrong
        with that and only one of them was the ~94 us the readback drains:
        the branch made the STEP'S LAUNCH SEQUENCE depend on the values in
        the arrays, so the step could not be captured as a CUDA graph and,
        worse, no host-computable cache key could ever have been correct for
        it.  The clears now run unconditionally through
        :func:`woof.core.health_ledger.masked_clear`, which writes exactly
        what ``cp.where(mask, 0, array)`` wrote -- a select-and-store with no
        arithmetic -- and, on the overwhelmingly common no-expiry step, only
        reads the (ny, nx) mask and writes nothing.  Bit-exact, cheaper than
        the ``cp.where`` it replaces even when it does fire (no full-size
        temporary), and constant-topology.
        """
        if self.cu_expiring is None:
            self._cu_expiry_pending = False
            return
        history = [self.fields[name] for name in CUMULUS_HISTORY_RATES
                   if name in getattr(self, "fields", {})]
        volumes = list(self.cu_rates.values()) + history + [
            array for array in (
                getattr(self.cumulus_tendencies, name)
                for name in ("rtheta", "rqv", "rqc", "rqr", "rqi", "rqs"))
            if array is not None]
        shape = (volumes[0].shape[0], *self.cu_expiring.shape)
        if (len(volumes) <= cumulus_clock.MAX_VOLUMES
                and all(array.shape == shape for array in volumes)
                and cumulus_clock.device_arrays(self.cu_expiring, *volumes)):
            # Every masked clear below and the mask reset as one launch.
            cumulus_clock.clear(self.cu_expiring, volumes)
            self._recouple_held_cumulus_momentum()
            self._cu_expiry_pending = False
            return
        mask = self.cu_expiring[None] != DTYPE(0.0)
        for array in self.cu_rates.values():
            health_ledger.masked_clear(mask, array)
        for array in history:
            health_ledger.masked_clear(mask, array)
        # These are the held, already mass-coupled copies used on the NEXT
        # compose.  The separately composed current-step target is untouched.
        for name in ("rtheta", "rqv", "rqc", "rqr", "rqi", "rqs"):
            array = getattr(self.cumulus_tendencies, name)
            if array is not None:
                health_ledger.masked_clear(mask, array)
        self._recouple_held_cumulus_momentum()
        self.cu_expiring[...] = DTYPE(0.0)
        self._cu_expiry_pending = False

    def _recouple_held_cumulus_momentum(self):
        """Rebuild face rates after clearing expired mass-column momentum."""
        if "rucuten" in self.cu_rates:
            chm=(self.state.c1h[:,None,None]*self.state.total_mu()[None]+self.state.c2h[:,None,None])
            ru,rv=_couple_momentum_to_faces(self.state,self._cumulus_momentum_cfg,
                chm*self.cu_rates["rucuten"],chm*self.cu_rates["rvcuten"])
            self.cumulus_tendencies.ru=ru
            self.cumulus_tendencies.rv=rv

    def recouple_cumulus_tendencies(self, state: DomainState,
                                    cfg: RunConfig) -> None:
        """Rebuild the held coupled cumulus tendencies from the raw rates.

        The nest-relocation preparer restores the raw per-column rates
        (``cu_rates``, aliases of the serialized ``cu_*`` slots) onto a
        rebuilt driver; the COUPLED copies the RK composer reads were
        computed by the OUTGOING driver against its own dry-air mass and
        do not survive the rebuild.  Recoupling against the post-
        transplant child reproduces them: on the strip the rates are
        zero and the coupling is inert, and on the overlap the rates are
        the outgoing child's, coupled with the transplanted (current)
        mass rather than the historical due-call mass -- the same
        approximation WRF's own advance would make one step later, and
        stated here rather than silently absorbed.  Without this call a
        moved nest applies ZERO convective heating on held columns until
        the next due cumulus call, which is up to a full ``cudt``.
        """
        if self.cu_rates is None:
            return
        cumulus_components = _cumulus_optional_tendency_components(cfg)
        self.cumulus_tendencies = couple_column_tendencies(
            state, cfg, rtheta=self.cu_rates["rthcuten"],
            rqv=self.cu_rates["rqvcuten"],
            rqc=(None if cfg.cu_physics == 99 and cfg.mp_physics == 0
                 else self.cu_rates["rqccuten"]),
            rqr=(self.cu_rates["rqrcuten"]
                 if "rqr" in cumulus_components else None),
            rqi=(self.cu_rates["rqicuten"]
                 if "rqi" in cumulus_components else None),
            rqs=(self.cu_rates["rqscuten"]
                 if "rqs" in cumulus_components else None),
            ru=(self.fields["cam_held_rucuten"] if cfg.cu_physics == 7 else self.fields["ksas_rucuten"] if cfg.cu_physics == 14 else self.cu_rates.get("rucuten") if cfg.cu_physics == 11 else None),
            rv=(self.fields["cam_held_rvcuten"] if cfg.cu_physics == 7 else self.fields["ksas_rvcuten"] if cfg.cu_physics == 14 else self.cu_rates.get("rvcuten") if cfg.cu_physics == 11 else None),
            shared_zero_components=(("ru", "rv") if cfg.cu_physics == 1 else ()))
        self.cumulus_tendencies.materialize(cumulus_components)
        if cfg.cu_physics == 7:
            from woof.core.cam5_runtime import couple_numbers, cu_number_rates
            self.cumulus_tendencies.extra_scalars = couple_numbers(
                self, state, cfg, cu_number_rates(self, state, cfg))

    def accumulate_radiation_boundary_fluxes(self, cfg):
        # A driver assembled without __init__ (the carrier-contract
        # partial test drivers) allocates no boundary fluxes.
        names = [name for name in radiation_boundary_flux_names(cfg)
                 if name in self.fields and "ac"+name in self.fields]
        if joined_planes.accumulate([self.fields["ac"+name] for name in names],
                                    [self.fields[name] for name in names], cfg.dt):
            return
        for name in names:
            self.fields["ac"+name] += self.fields[name] * DTYPE(cfg.dt)

    def accumulate_surface_energy(self, cfg):
        # Stock's RUC surface-driver arm (module_surface_driver.F:
        # 3438-3596) never advances these optional energy accumulators.
        # Its own SFCEVP accumulation stays in LSMRUC. Strict history
        # retains the initialized Registry carriers for this selector;
        # the ordinary driver continues to provide its broader diagnostics.
        # Native surface-driver SFCEVP uses the scheduled LSM interval.
        # RUC updates its own SFCEVP inside LSMRUC.
        if cfg.diag_print == 2 and int(cfg.sf_surface_physics) != 3:
            self.fields["sfcevp"] += self.fields["qfx"] * DTYPE(self.bldt_seconds)
        if WRF_EXACT and int(cfg.sf_surface_physics) == 3:
            return
        # module_surface_driver.F:2988-2990,3329-3331,4148-4150.
        # The separate product and in-place sum preserve both FP32 rounds.
        # WRF adds HFX*DT, one model step, at each surface call.  With bldt > 0
        # the call stands for STEPBL steps, so the native total is that many
        # times too small (a tenth of the heat at bldt = 1 min, dt = 6 s).
        # Strict numerics keeps it; otherwise each call adds its own interval,
        # as the land scheme and SFCEVP already do.
        seconds = cfg.dt
        if cfg.bldt > 0:
            from woof.core.nwp_diagnostics import native_window
            if not native_window():
                seconds = self.bldt_seconds
        pairs = [(name, source) for name, source in SURFACE_ENERGY_ACCUMULATORS.items()
                 if name in self.fields]  # partial test drivers allocate none
        if joined_planes.accumulate([self.fields[name] for name, _ in pairs],
                                    [self.fields[source] for _, source in pairs], seconds):
            return
        for name, source in pairs:
            self.fields[name] += self.fields[source] * DTYPE(seconds)

    def finish_history_mass(self, state: DomainState, cfg: RunConfig, *, muts=None) -> None:
        """Uncouple history records and held KF rates at completed acoustic mass.

        Skip the column mass and 3-D weight when neither history records
        nor held KF producer rates exist. The held rates need the native
        transition even when history tendency output is disabled.
        """
        names = []
        if cfg.bl_pbl_physics:
            names += [name for name in getattr(self, "pbl_history_rates", PBL_HISTORY_RATES)
                      if name in self.fields]
        if cfg.cu_physics:
            for name in CUMULUS_HISTORY_RATES:
                if name not in self.fields:
                    continue
                species = CUMULUS_HISTORY_SPECIES.get(name)
                if species is None or getattr(state, species, None) is not None:
                    names.append(name)
        # KF holds these producer rates while NCA is active. WRF carries
        # their mass-coupled words through transport, then decouples them
        # at completed MUTS before microphysics and the next held call.
        held = (list(self.cu_rates.values())
                if cfg.cu_physics == 1 and self.cu_rates is not None else [])
        if not names and not held:
            return
        end_mu = state.total_mu() if muts is None else muts
        weight = (state.c1h[:, None, None] * end_mu[None]
                  + state.c2h[:, None, None])
        for name in names:
            self.fields[name] /= weight
        for rate in held:
            rate /= weight

    def retain_cumulus_history(self, result, state, *, eligible=None, validated=False):
        """Keep native producer records independently of transport forcing."""
        extra = result.history_rates or {}
        unknown = set(extra) - set(CUMULUS_HISTORY_RATES)
        if unknown:
            raise ValueError(f"cumulus history has undeclared records: {sorted(unknown)}")
        for name in CUMULUS_HISTORY_RATES:
            target = self.fields.get(name)
            if target is None:  # a default process carries no tendency rows
                continue
            value = extra.get(name, getattr(result, name))
            if value is not None and not validated:
                value = _checked_array(value, state.p.shape, "cumulus history " + name)
            if eligible is None:
                target[...] = 0.0 if value is None else value
            else:
                cp.copyto(target, DTYPE(0.0) if value is None else value,
                          where=eligible[None])

    def couple_cumulus_history(self, state, cfg):
        # calculate_phy_tend, module_em.F:2208-2257. Only enabled species
        # are mass-coupled. Inactive GF ice remains an actual raw diagnostic.
        if not cfg.cu_physics:
            return
        weight = (state.c1h[:, None, None] * state.total_mu()[None]
                  + state.c2h[:, None, None])
        if cfg.cu_physics == 1 and self.cu_rates is not None:
            for rate in self.cu_rates.values():
                rate *= weight
        for name in CUMULUS_HISTORY_RATES:
            if name not in self.fields:
                continue
            species = CUMULUS_HISTORY_SPECIES.get(name)
            if species is None or getattr(state, species, None) is not None:
                self.fields[name] *= weight
    def recouple_after_relocation(self, state: DomainState,
                                   cfg: RunConfig) -> None:
        """Rebuild held physics on the relocated mass and map factors.

        These are the last producer's physical rates, shifted by the common
        continuation inventory. No scheme runs and no cadence is advanced.
        Momentum uses the ordinary A-grid coupling before face interpolation;
        scaling already averaged face tendencies cannot reproduce it.
        """
        if self.urban is not None:
            # Named follow-up for the relocation owner: carry the urban
            # arrays through the move (WRF re-derives the exposed cells
            # with interp_mask_field on lu_index, Registry.EM_COMMON:
            # 918-947).  Until then the move is refused rather than run on
            # a city that stayed where it was.
            raise ValueError(
                f"sf_urban_physics={self.urban.option} on a moving domain: "
                "the relocation does not carry the urban state arrays, so "
                "the moved nest would run its urban model on the old "
                "footprint's roof/wall/road temperatures and urban "
                "fractions")
        if self.pbl_raw_rates:
            active_rates = self.pbl_raw_rates
            if getattr(state, "qi", None) is None:
                active_rates = {name: value for name, value in active_rates.items() if name != "dqi"}
            self.pbl_tendencies = couple_ysu_tendencies(
                state, cfg, active_rates)
            self.pbl_tendencies.materialize(
                _pbl_optional_tendency_components(cfg))
            if "dw" in self.pbl_raw_rates:
                self.pbl_tendencies.rw = couple_sase_w_tendency(
                    state, cfg, self.pbl_raw_rates["dw"])
        if self.radiation_active:
            self.radiation_tendencies = couple_column_tendencies(
                state, cfg, rtheta=self.rthratenlw + self.rthratensw,
                shared_zero_components=("ru", "rv", "rqv", "rqc"))
        if self.noah_mosaic is not None:
            raise ValueError(
                "the relocation does not carry the mosaic tile arrays; WRF "
                "re-derives them with interp_mask_land_field on lu_index, "
                "Registry.EM_COMMON:1873-1913, so the moved nest would run "
                "the old footprint's tiles")
        self.recouple_cumulus_tendencies(state, cfg)

    @_ad_seam('physics.PhysicsDriver.radiation_theta_forcing')
    def radiation_theta_forcing(self):
        """The stock total during physics, independent of the SW residual."""
        if self._wrf_rthraten is None:
            return self.rthratenlw + self.rthratensw
        if self._wrf_rthraten_coupled:
            from woof.core.dycore import _wrf_muts
            mut = _wrf_muts(self.state)
            if mut is None:
                mut = self.state.total_mu()
            mass = (self.state.c1h[:, None, None] * mut[None]
                    + self.state.c2h[:, None, None])
            return self._wrf_rthraten / mass
        return self._wrf_rthraten

    def _reset_step_tracer_tendencies(self, cfg: RunConfig) -> None:
        if cfg.tracer_opt != 2 and cfg.madwrf_opt != 2:
            return
        from woof.core.passive_tracer_contract import TRACER_NAMES
        extra = getattr(self.pbl_tendencies, "extra_scalars", None) or {}
        for name in TRACER_NAMES:
            if name in extra:
                extra[name].fill(0)

    @_ad_seam('physics.PhysicsDriver._compose_tendencies')
    def _compose_tendencies(self, cfg: RunConfig) -> None:
        """Compose held PBL/radiation/cumulus components in WRF order."""
        if not (self.radiation_active or self.cu_physics or self.fire_tendencies is not None
                or getattr(cfg, "shcu_physics", 0)):
            # This identity path keeps Phase-3 YSU-only runs bit-compatible.
            self.tendencies = self.pbl_tendencies
            return
        pbl = self.pbl_tendencies
        if self.fire_tendencies is None and physics_reuses_pbl_composition(cfg):
            # bldt=0 mechanically replaces pbl immediately before every call
            # to this composer.  Reusing that fresh stack is safe exactly
            # once; positive cadence keeps the separate historical target.
            self.tendencies = pbl
        target = self.tendencies
        # The composed RK target borrows this immutable held component;
        # none of the other current producers adds vertical momentum.
        # In particular a skipped PBL call must not lose it when the
        # scalar/radiation sum uses a separate target.
        target.rw = pbl.rw
        if cfg.tracer_opt == 2 or cfg.madwrf_opt == 2:
            # Tracer rates are zeroed every step, then replaced only when
            # PBL runs. Unlike R*BLTEN, WRF does not hold these across calls.
            target.extra_scalars = getattr(pbl, "extra_scalars", None)
        if target is not pbl and int(cfg.bl_pbl_physics) == 901:
            # CCPP TKE-EDMF at a positive bldt: its held TKE and
            # extra-species rates live on the PBL stack only.  Without this
            # the separate RK target carries none of them and tke_edmf
            # never advances.  The shallow branch below rebuilds the sum
            # from pbl again, so this is the PBL-only value.
            target.extra_scalars = getattr(pbl, "extra_scalars", None)
        # THE SECOND HALF OF THE MOMENTUM DEFECT.  These two lanes were
        # ASSIGNED from the PBL alone while every scalar lane below
        # ACCUMULATES pbl + radiation + cumulus.  So even once
        # _run_cumulus passed ru/rv into couple_column_tendencies, the
        # coupled value was overwritten here and never reached the state.
        #
        # Two layers, and the first fix alone was necessary and not
        # sufficient -- which is precisely what the positive control
        # caught: after wiring the coupling, New Tiedtke's forecast was
        # STILL bit-identical, because of this line.
        #
        # None-safe, following the rqr/rqi/rqs pattern below: Grell-Freitas
        # and Kain-Fritsch produce no momentum, so their contribution is
        # absent rather than zero and adding it unconditionally would
        # raise.
        target.ru[...] = pbl.ru
        target.rv[...] = pbl.rv
        for name in ("ru", "rv"):
            contribution = getattr(self.cumulus_tendencies, name, None)
            if contribution is not None:
                getattr(target, name).__iadd__(contribution)
        for name in ("rtheta", "rqv", "rqc"):
            value = getattr(target, name)
            _compose_three(value, getattr(pbl, name),
                           getattr(self.radiation_tendencies, name),
                           getattr(self.cumulus_tendencies, name))
        for name in ("rqr", "rqi", "rqs"):
            sources = [getattr(component, name) for component in (
                pbl, self.radiation_tendencies, self.cumulus_tendencies)
                if getattr(component, name) is not None]
            if sources:
                value = getattr(target, name)
                if value is None:
                    value = cp.zeros_like(target.rqc)
                    setattr(target, name, value)
                value[...] = sources[0]
                for source in sources[1:]:
                    value += source
            else:
                setattr(target, name, None)
        if cfg.cu_physics == 7 or getattr(cfg, "shcu_physics", 0) in (2, 3, 4, 5, 6):
            shallow = self.shallow_tendencies
            if shallow is not None:
                for name in (("ru", "rv", "rtheta", "rqv", "rqc", "rqi", "rqr")
                             if cfg.shcu_physics == 5 else
                             ("ru", "rv", "rtheta", "rqv", "rqc", "rqi")):
                    value = getattr(shallow, name)
                    if value is not None:
                        if getattr(target, name) is None:
                            setattr(target, name, value.copy())
                        else:
                            getattr(target, name).__iadd__(value)
            extra = {}
            for component in (pbl, self.cumulus_tendencies, shallow):
                for name, rate in (getattr(component, "extra_scalars", None) or {}).items():
                    extra[name] = extra[name] + rate if name in extra else rate
            target.extra_scalars = extra
        # Native fire_tendency already includes dry column mass. phy_fr_ten
        # adds it directly, after the ordinary physics tendency slots.
        if self.fire_tendencies is not None:
            target.rtheta += self.fire_tendencies.rtheta
            target.rqv += self.fire_tendencies.rqv

    @_ad_seam('physics.PhysicsDriver._run_sfclay')
    def _run_sfclay(self, atmosphere: Mapping[str, cp.ndarray],
                    cfg: RunConfig) -> None:
        f = self.fields
        ice_params = self.ruc_params
        if int(cfg.sf_surface_physics) == 7 and cfg.fractional_seaice:
            ice_params = self.pxlsm_params
        from woof.core.noah_fractional_seaice import active, mm5
        if active(cfg):
            from types import SimpleNamespace
            ice_params = SimpleNamespace(xice_threshold=0.02)
            if int(cfg.sf_sfclay_physics) in (1, 91):
                mm5(self, atmosphere, cfg)
                return
        option = int(cfg.sf_sfclay_physics)
        if option not in (1, 5, 91):
            raise UnroutedPhysicsSelectorError(
                "sf_sfclay_physics", option, (1, 5, 91))
        if option == 5:
            if self.mynn_sfclay_result is None:
                raise RuntimeError("MYNN surface result was not initialized")
            if atmosphere["u"].shape[0] < 2:
                raise ValueError("MYNN surface layer requires at least 2 levels")
            itimestep = domain_itimestep(self.state, cfg.dt)
            ice_component = (
                (f["xice"] >= DTYPE(ice_params.xice_threshold))
                & (f["xice"] <= DTYPE(1.0))
                if ice_params is not None else
                cp.zeros_like(f["xice"], dtype=cp.bool_)
            )
            # RUC's admitted identity has FRACTIONAL_SEAICE enabled.  WRF
            # enters MYNN_SEAICE_WRAPPER unconditionally under that switch,
            # even when this particular slab has no active ice cells.
            fractional_ruc = self.mynn_sfclay_sea_result is not None
            if cfg.mynn_sfclay_variant == "mynnsfc_b66187f":
                self._run_mynnsfc_b66187f(
                    atmosphere, cfg, itimestep=itimestep,
                    ice_params=ice_params, ice_component=ice_component,
                    carriers=fractional_ruc)
                return
            tsk_local = f["tsk"]
            if fractional_ruc:
                # module_surface_driver.F:5402-5421, 5465-5482: the second
                # MYNN call starts from the exact inout fields that existed
                # before the ice call.  The ``*_sea`` arrays are therefore
                # hold buffers first and output staging second.
                if not joined_planes.copy([f[f"{name}_sea"] for name in MYNN_SURFACE_OUTPUTS],
                                          [f[name] for name in MYNN_SURFACE_OUTPUTS]):
                    for name in MYNN_SURFACE_OUTPUTS:
                        f[f"{name}_sea"][...] = f[name]
                # get_local_ice_tsk :7158-7204.  Under the pinned
                # tice2tsk_if2cold=.false. identity, MYNN's first call sees
                # the ice component diagnosed from grid-cell TSK and SST.
                # RUC later sees TSK_SAVE instead; those are deliberately
                # different WRF ownership paths, especially on step one.
                sst = cp.maximum(f["tsk_sea"], DTYPE(271.4))
                if itimestep <= 3:
                    warm = sst > DTYPE(273.0)
                    sst = cp.where(
                        warm & (f["xice"] >= DTYPE(0.6)),
                        DTYPE(271.4),
                        cp.where(
                            warm & (f["xice"] >= DTYPE(0.4)),
                            DTYPE(273.0),
                            cp.where(
                                warm & (f["xice"] >= DTYPE(0.2))
                                & (sst > DTYPE(275.0)),
                                DTYPE(275.0),
                                cp.where(
                                    warm & (sst > DTYPE(278.0)),
                                    DTYPE(278.0), sst))))
                f["tsk_sea"][...] = cp.where(
                    ice_component, sst, f["tsk_sea"])
                denominator = cp.where(
                    ice_component, f["xice"], DTYPE(1.0))
                diagnosed_ice = cp.maximum(
                    (f["tsk"]
                     - (DTYPE(1.0) - f["xice"]) * f["tsk_sea"])
                    / denominator,
                    DTYPE(221.4))
                # :6816-6821 of the HRRR v4.1.21 fork (module_surface_driver
                # get_local_ice_tsk), after the TICE_MIN floor: a low ice
                # fraction under a cold blended TSK takes 253.15 K, then
                # 263.15 K below 0.1.  Unreachable at the 0.5 threshold;
                # live under fractional_seaice = 1 (threshold 0.02).
                diagnosed_ice = cp.where(
                    (f["xice"] < DTYPE(0.2)) & (f["tsk"] < DTYPE(253.15)),
                    DTYPE(253.15), diagnosed_ice)
                diagnosed_ice = cp.where(
                    (f["xice"] < DTYPE(0.1)) & (f["tsk"] < DTYPE(263.15)),
                    DTYPE(263.15), diagnosed_ice)
                tsk_local = cp.where(
                    ice_component, diagnosed_ice, f["tsk"]).astype(DTYPE)
            if itimestep == 1 and not mynn_sfclay_cold_start(
                    itimestep, cycling=cfg.cycling,
                    fixes_v61=_mynn_v61_sfclay(cfg)):
                # mynn_fixes_v61 S1 (NCAR/MYNN-SFC f0c1839): a cycled start
                # keeps the input's UST/MOL/QSFC; qstar is still zeroed on
                # step 1, as MYNN-SFC v6.1.0's driver does.
                f["qstar"][...] = DTYPE(0.0)
                if fractional_ruc:
                    f["qstar_sea"][...] = DTYPE(0.0)
            elif itimestep == 1:
                # module_sf_mynn.F:329-337.  SFCLAY_mynn seeds UST/MOL/QSFC
                # and qstar from the lowest model level before the column
                # solver runs; without it MYNN's first step starts from the
                # module_physics_init.F cold-start UST=1e-4 and QSFC=0.
                seed_mynn_surface_first_step(
                    atmosphere["u"][0], atmosphere["v"][0],
                    atmosphere["qv"][0],
                    ust=f["ust"], mol=f["mol"], qsfc=f["qsfc"],
                    qstar=f["qstar"],
                )
                if fractional_ruc:
                    # MYNN_SEAICE_WRAPPER calls SFCLAY_mynn a second time;
                    # its one-based first-step block therefore runs on the
                    # open-water inouts too.
                    seed_mynn_surface_first_step(
                        atmosphere["u"][0], atmosphere["v"][0],
                        atmosphere["qv"][0],
                        ust=f["ust_sea"], mol=f["mol_sea"],
                        qsfc=f["qsfc_sea"], qstar=f["qstar_sea"],
                    )
            inputs = {
                "u1": atmosphere["u"][0],
                "v1": atmosphere["v"][0],
                "t1": atmosphere["temperature"][0],
                "qv1": atmosphere["qv"][0],
                "p1": atmosphere["pressure"][0],
                "rho1": atmosphere["rho"][0],
                "dz1": atmosphere["dz"][0],
                "u2": atmosphere["u"][1],
                "v2": atmosphere["v"][1],
                "dz2": atmosphere["dz"][1],
                "psfc": atmosphere["p_interface"][0],
                # get_local_ice_tsk supplies this diagnosed ice component to
                # MYNN.  RUC separately consumes TSK_SAVE and rebuilds the
                # blended TSK after its call.
                "tsk": tsk_local,
                "pblh": f["pblh"],
                "mavail": f["mavail"],
                "hfx": f["hfx"],
                "qfx": f["qfx"],
                "znt": f["znt"],
                "qsfc": f["qsfc"],
                "ust": f["ust"],
                "xland": f["xland"],
                "snowh": f["snowh"],
            }
            launch_mynn_surface_layer(
                inputs, f["mol"], f["ustm"], self.mynn_sfclay_result,
                dx=self.cell_spacing(cfg),
                itimestep=itimestep,
                isfflx=cfg.isfflx,
                isftcflx=cfg.isftcflx,
                spp_pbl=cfg.spp_pbl,
                pattern_spp_pbl=(self.spp_patterns["pbl"][0]
                                 if cfg.spp_pbl else None),
                variant=cfg.mynn_sfclay_variant,
                ocean_z0=(self.ocean.feedback_z0 if getattr(self, "ocean", None) is not None else None),
                anisotropic=bool(getattr(cfg, "pbl3d_opt", 0)),
            )
            if fractional_ruc:
                # module_surface_driver.F:5441-5506.  Force the second call
                # to open water only on fractional-ice cells and preserve the
                # original grid values elsewhere.
                f["tsk_sea"][...] = cp.where(
                    ice_component,
                    cp.maximum(f["tsk_sea"], DTYPE(271.4)),
                    f["tsk_sea"])
                f["znt_sea"][...] = cp.where(
                    ice_component, DTYPE(1.0e-4), f["znt_sea"])
                sea_inputs = {
                    **inputs,
                    "tsk": cp.where(
                        ice_component, f["tsk_sea"], inputs["tsk"]),
                    "pblh": f["pblh"],
                    "mavail": cp.where(
                        ice_component, DTYPE(1.0), f["mavail"]),
                    "hfx": f["hfx_sea"],
                    "qfx": f["qfx_sea"],
                    "znt": f["znt_sea"],
                    "qsfc": f["qsfc_sea"],
                    "ust": f["ust_sea"],
                    "xland": cp.where(
                        ice_component, DTYPE(2.0), f["xland"]),
                }
                # REGIME is the one shared actual argument in both WRF calls
                # (:5429, :5491), so the second call starts from the first
                # call's value rather than from the pre-wrapper hold set.
                f["regime_sea"][...] = f["regime"]
                launch_mynn_surface_layer(
                    sea_inputs, f["mol_sea"], f["ustm_sea"],
                    self.mynn_sfclay_sea_result,
                    dx=self.cell_spacing(cfg), itimestep=itimestep, isfflx=cfg.isfflx,
                    isftcflx=cfg.isftcflx,
                    spp_pbl=cfg.spp_pbl,
                    pattern_spp_pbl=(self.spp_patterns["pbl"][0]
                                     if cfg.spp_pbl else None),
                    variant=cfg.mynn_sfclay_variant,
                    ocean_z0=(self.ocean.feedback_z0 if getattr(self, "ocean", None) is not None else None),
                    anisotropic=bool(getattr(cfg, "pbl3d_opt", 0)),
                )

                # :5508-5554.  These diagnostics become grid-cell values
                # immediately.  The flux/exchange fields marked "wait" in
                # WRF remain as ice plus staged sea components until RUC's
                # post-LSM reblend at :3543-3562.
                blended_names = (
                    "br", "gz1oz0", "mol", "psih", "psim", "rmol",
                    "ust", "wspd", "zol", "ch", "cd", "cda", "ck",
                    "cka", "q2", "t2", "th2", "u10", "ustm", "v10")
                if not joined_planes.blend([f[name] for name in blended_names],
                                           [f[f"{name}_sea"] for name in blended_names],
                                           f["xice"], ice_component):
                    one_minus_ice = DTYPE(1.0) - f["xice"]
                    for name in blended_names:
                        blended = (
                            f[name] * f["xice"]
                            + one_minus_ice * f[f"{name}_sea"]
                        ).astype(DTYPE)
                        f[name][...] = cp.where(
                            ice_component, blended, f[name])
                # The open-water call's REGIME value is the last writer.
                f["regime"][...] = cp.where(
                    ice_component, f["regime_sea"], f["regime"])
            return
        ice_params = self.ruc_params or getattr(self, "column_surface_params", None)
        launch_sfclay(
            atmosphere["u"][0], atmosphere["v"][0],
            atmosphere["temperature"][0], atmosphere["qv"][0],
            atmosphere["pressure"][0], atmosphere["dz"][0],
            atmosphere["p_interface"][0],
            (cp.where(
                (f["xice"] >= DTYPE(ice_params.xice_threshold))
                & (f["xice"] <= DTYPE(1.0)),
                f["tsk_save"], f["tsk"]).astype(DTYPE)
             if ice_params is not None else f["tsk"]),
            f["pblh"], f["mavail"], f["xland"], f["lakemask"],
            self.sfclay_result, option=option, dx=cfg.dx, dx_field=getattr(self, "gf_dx_column", None),
            isfflx=bool(cfg.isfflx),
            isftcflx=cfg.isftcflx, iz0tlnd=cfg.iz0tlnd,
            **self._sfclay_form_drag(cfg))
        if ice_params is not None:
            ice_component = ((f["xice"] >= DTYPE(ice_params.xice_threshold))
                             & (f["xice"] <= DTYPE(1.0)))
            if int(cfg.sf_surface_physics) == 7 or self.column_surface_params is not None or bool(cp.any(ice_component)):
                # WRF's SFCLAY*_SEAICE_WRAPPER runs the same surface layer
                # over the open-water component and retains these values for
                # module_surface_driver.F:3543-3562's post-LSM blend.
                sea = sfclay(
                    atmosphere["u"][0], atmosphere["v"][0],
                    atmosphere["temperature"][0], atmosphere["qv"][0],
                    atmosphere["pressure"][0], atmosphere["dz"][0],
                    atmosphere["p_interface"][0], f["tsk_sea"],
                    f["znt_sea"], f["pblh"],
                    cp.ones_like(f["mavail"]), cp.full_like(f["xland"], 2.0),
                    qsfc=f["qsfc_sea"], zol=f["zol_sea"],
                    ust=f["ust_sea"], mol=f["mol_sea"],
                    hfx=f["hfx_sea"], qfx=f["qfx_sea"],
                    lakemask=cp.zeros_like(f["lakemask"]),
                    option=option, dx=cfg.dx, dx_field=getattr(self, "gf_dx_column", None),
                    isfflx=bool(cfg.isfflx),
                    isftcflx=cfg.isftcflx, iz0tlnd=cfg.iz0tlnd,
                    # SFCLAYREV_SEAICE_WRAPPER passes var2d too
                    # (WRF v4.8.0 module_surface_driver.F:6237).
                    **self._sfclay_form_drag(cfg))
                for name in (
                        "znt", "ust", "mol", "zol", "flhc", "flqc", "cpm",
                        "cqs2", "chs2", "chs", "qsfc", "qgh", "hfx", "qfx",
                    "lh"):
                    carrier = f"{name}_sea"
                    f[carrier][...] = cp.where(
                        ice_component, getattr(sea, name), f[carrier])

    def _run_mynnsfc_b66187f(self, atmosphere, cfg, *, itimestep,
                             ice_params, ice_component, carriers) -> None:
        """WRF v4.8.0 MYNN-SFC b66187f (``woof.core.mynnsfc_b66187f``).

        ``fractional_seaice = 1`` runs WRF's ``mynn_seaice_wrapper`` from
        ``get_local_ice_tsk``'s ice-component TSK (the same transcription
        the v4.6.1 path uses above, unchanged in 4.8.0); otherwise one
        driver call, as ``module_surface_driver.F:2462-2486``.  When RUC's
        post-LSM ice blend reads the ``*_sea`` carriers without a WRF
        open-water call, they are filled on private CH/CQS/PBLH copies.
        """
        from woof.core.mynnsfc_b66187f import (
            MynnSfcB66187f, run_wrf_surface_layer)
        f = self.fields
        runner = getattr(self, "_mynnsfc_b66187f", None)
        if runner is None or runner.shape != f["xland"].shape:
            runner = MynnSfcB66187f(f["xland"].shape, cfg.dx)
            self._mynnsfc_b66187f = runner
        threshold = (float(ice_params.xice_threshold) if ice_params is not None
                     else (0.02 if cfg.fractional_seaice else 0.5))
        fractional = bool(cfg.fractional_seaice) and carriers
        tsk_local = f["tsk"]
        if fractional:
            # get_local_ice_tsk (module_surface_driver.F, byte-identical in
            # 4.6.1 and 4.8.0) with tice2tsk_if2cold=.false.; f["tsk_sea"]
            # is the SST carrier, as on the v4.6.1 path.
            sst = cp.maximum(f["tsk_sea"], DTYPE(271.4))
            if itimestep <= 3:
                warm = sst > DTYPE(273.0)
                sst = cp.where(
                    warm & (f["xice"] >= DTYPE(0.6)), DTYPE(271.4),
                    cp.where(
                        warm & (f["xice"] >= DTYPE(0.4)), DTYPE(273.0),
                        cp.where(
                            warm & (f["xice"] >= DTYPE(0.2))
                            & (sst > DTYPE(275.0)), DTYPE(275.0),
                            cp.where(warm & (sst > DTYPE(278.0)),
                                     DTYPE(278.0), sst))))
            f["tsk_sea"][...] = cp.where(ice_component, sst, f["tsk_sea"])
            denominator = cp.where(ice_component, f["xice"], DTYPE(1.0))
            diagnosed_ice = cp.maximum(
                (f["tsk"] - (DTYPE(1.0) - f["xice"]) * f["tsk_sea"])
                / denominator, DTYPE(221.4))
            diagnosed_ice = cp.where(
                (f["xice"] < DTYPE(0.2)) & (f["tsk"] < DTYPE(253.15)),
                DTYPE(253.15), diagnosed_ice)
            diagnosed_ice = cp.where(
                (f["xice"] < DTYPE(0.1)) & (f["tsk"] < DTYPE(263.15)),
                DTYPE(263.15), diagnosed_ice)
            tsk_local = cp.ascontiguousarray(cp.where(
                ice_component, diagnosed_ice, f["tsk"]).astype(DTYPE))
        run_wrf_surface_layer(
            f, atmosphere, cfg, itimestep=itimestep,
            xice_threshold=threshold, tsk_local=tsk_local, runner=runner,
            fractional=fractional, seam_carriers=carriers and not fractional,
            pattern_spp_pbl=(self.spp_patterns["pbl"][0]
                             if cfg.spp_pbl else None))
    def _sfclay_form_drag(self, cfg):
        """launch_sfclay's WRF v4.8.0 kim_tofd arguments; empty when off."""
        if self.sfclay_varf is None:
            return {}
        return {"varf": self.sfclay_varf, "tofd_factor": float(cfg.tofd_factor)}

    def _temf_columns(self, atmosphere):
        zi = atmosphere["z_interface"]
        z = cp.ascontiguousarray(DTYPE(0.5) * (zi[:-1] + zi[1:]))
        # phy_prep divides before multiplying, two float32 roundings.
        rho = cp.ascontiguousarray(
            (DTYPE(1.0) / self.state.alt) * (DTYPE(1.0) + atmosphere["qv"]))
        return z, rho

    def _run_ideal_scm_sfclay(self, atmosphere, cfg):
        from woof.core.idealscmsfclay import launch, OUTPUTS
        from woof.core.physics_inventory import SCM_SURFACE_FORCING_FIELDS
        # Native surface_driver passes DT, rather than DTBL, to selector 89
        # (WRF 4.7.1 module_surface_driver.F:2454).
        rho = cp.ascontiguousarray(
            (DTYPE(1.0) / self.state.alt[0])
            * (DTYPE(1.0) + atmosphere["qv"][0]))
        launch(atmosphere["theta"][0], atmosphere["exner"][0], rho,
               self.fields["mavail"],
               {n: self.fields[n] for n in SCM_SURFACE_FORCING_FIELDS},
               {n: self.fields[n] for n in OUTPUTS}, dt=cfg.dt,
               cp_air=float(c.CP), xlv=float(c.XLV))

    def _run_temf_sfclay(self, atmosphere, cfg):
        from woof.core.temf import launch_temf_sfclay
        from woof.config import validate_temf_pairing
        validate_temf_pairing(cfg)
        f = self.fields
        z, rho = self._temf_columns(atmosphere)
        f["temf_tskold"][...] = f["tsk"]
        surface = {
            "u1": atmosphere["u"][0], "v1": atmosphere["v"][0],
            "th1": atmosphere["theta"][0], "qv1": atmosphere["qv"][0],
            "p1": atmosphere["pressure"][0], "pi1": atmosphere["exner"][0],
            "rho1": rho[0], "z1": z[0],
            "ht": cp.ascontiguousarray(self.state.ht),
            "psfc": atmosphere["p_interface"][0], "znt": f["znt"],
            "mavail": f["mavail"], "tsk": f["tsk"],
            "fcor": cp.ascontiguousarray(self.state.f),
            "hd_temf": f["hd_temf"]}
        state = {n: f[n] for n in TEMF_SFCLAY_INOUT if n != "te1"}
        state["te1"] = f["te_temf"][0]
        launch_temf_sfclay(surface, state, {n: f[n] for n in TEMF_SFCLAY_OUTPUTS}, dt=self.bldt_seconds)

    def _run_temf_pbl(self, atmosphere, cfg):
        from woof.core.temf import launch_temf_pbl, PBL_TENDENCIES
        from woof.core.physics_inventory import (
            temf_chunk_columns, temf_workspace_floats)
        f = self.fields
        z, rho = self._temf_columns(atmosphere)
        columns = {"u": atmosphere["u"], "v": atmosphere["v"],
                   "th": atmosphere["theta"], "t": atmosphere["temperature"],
                   "qv": atmosphere["qv"], "qc": atmosphere["qc"],
                   "p": atmosphere["pressure"], "pi": atmosphere["exner"],
                   "rho": rho, "z": z}
        surface = {"znt": f["znt"], "ht": cp.ascontiguousarray(self.state.ht),
                   "hfx": f["hfx"], "qfx": f["qfx"],
                   "tsk": f["temf_tskold"],
                   "fcor": cp.ascontiguousarray(self.state.f)}
        inout = {n: f[n] for n in ("ust", "pblh", "kpbl", "u10", "v10", "t2")}
        shape = atmosphere["theta"].shape
        rates = {n: self.state.scratch(shape, "temf_" + n)
                 for n in PBL_TENDENCIES}
        chunk = temf_chunk_columns(shape[0], cfg.nx * cfg.ny)
        workspace = self.state.scratch(
            (temf_workspace_floats(shape[0], chunk),), "temf_workspace")
        launch_temf_pbl(columns, atmosphere["p_interface"], surface, inout,
                        {n: f[n] for n in TEMF_PBL_STATE_3D},
                        {n: f[n] for n in TEMF_PBL_STATE_2D},
                        rates, dt=self.bldt_seconds, workspace=workspace,
                        air_mass=pbl_budget.air_density_applies(cfg))
        out = dict(zip(("du", "dv", "dtheta", "dqv", "dqc"),
                       (rates[n] for n in PBL_TENDENCIES)))
        self.pbl_tendencies = self._couple_pbl_slot(cfg, out, atmosphere=atmosphere)
        components = (_composed_optional_tendency_components(cfg)
                      if physics_reuses_pbl_composition(cfg)
                      else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(components)
        self.last_ysu = None

    def _run_myj_sfclay(self, atmosphere: Mapping[str, cp.ndarray],
                        cfg: RunConfig) -> None:
        """Run WRF's Eta similarity surface layer (sf_sfclay_physics=2).

        The call cadence and the LSM contract are the MM5 layers': the
        exchange coefficients Noah reads (CHS/CHS2/CQS2/FLHC/FLQC/QGH/CPM
        and RIB) land in the same ``fields`` slots ``_run_sfclay`` fills,
        because that contract is a property of woof's surface seam rather
        than of a scheme.  What is MYJ's -- the viscous sublayer over
        water, the Zilitinkevich thermal roughness over land, the five-pass
        flux iteration and the AKHS/AKMS/THZ0/QZ0/UZ0/VZ0 set the MYJ PBL
        consumes -- lives in :mod:`woof.core.myjsfc` next to its source
        anchors.

        Bindings with their source of truth:

        * ``RIB`` is written to ``fields["br"]``.  That is WRF's own
          binding, not an analogy: the surface driver passes ``br`` as
          MYJSFC's ``RIB`` actual argument
          (module_surface_driver.F:2199,:2217), and ``_run_noah`` copies
          ``br`` into ``rib`` for Noah.
        * ``USTM``/``WSPD``/``CH`` are filled from the driver's own
          post-call block (:2226-2231): ``ustm = ust``, ``wspd =
          max(sqrt(u1^2+v1^2), 0.001)``, ``ch = chs``.
        * ``Z0BASE`` is the background roughness the Zilitinkevich fix
          reads (module_sf_myjsfc.F:733).  WRF passes the Registry's ``Z0``
          (module_surface_driver.F:2215, ``ust,znt,z0,...``): landuse_init's
          table roughness on the first step, then Noah's Z0BRD, which the
          LSM writes back into ``Z0`` every call (module_sf_noahdrv.F:1227).
          So it is the live ``fields["z0"]``, never the working ZNT the sea
          branch overwrites every iteration.  Until 2026-10-29 woof bound a
          static copy of the cold-start ZNT here; on the WRF-JAX CONUS-suite
          case every land column's step-2 thermal roughness then differed
          from WRF's (tools/myj_wrf461_capture, replay receipt).
        * ``PBLH`` is MYJSFC's own TKE scan (:263-277), not MIXLEN's
          (module_bl_myjpbl.F:834).  The two use different interfaces on
          purpose and WRF lets the surface layer's value stand until the
          PBL call replaces it.
        * ``ITIMESTEP`` is one-based, matching WRF's NTSD: the scheme's
          first-step branches seed USTAR, QSFC, THZ0 and QZ0.
        """
        f = self.fields
        itimestep = domain_itimestep(self.state, cfg.dt)
        # WRF hands MYJSFC tke_pbl (module_surface_driver.F:2211): the PBL
        # scheme's own TKE column, MYJ's TKE_MYJ or BouLac's TKE_PBL
        # (woof.config.ETA_LAYER_TKE_FIELDS, the table the pairing law
        # admits the Eta layer under).
        # QNSESFC shares this launch seam but reads QNSE's carried TKE,
        # independently of the Eta layer's admissible PBL table.
        tke_field = ("tke_myj" if int(cfg.sf_sfclay_physics) == QNSE_SFCLAY_SCHEME
                     else ETA_LAYER_TKE_FIELDS[int(cfg.bl_pbl_physics)])
        columns = {"dz": atmosphere["dz"], "tke": f[tke_field]}
        surface = {
            "u1": atmosphere["u"][0], "v1": atmosphere["v"][0],
            "t1": atmosphere["temperature"][0],
            "th1": atmosphere["theta"][0],
            "qv1": atmosphere["qv"][0], "qc1": atmosphere["qc"][0],
            "p1": atmosphere["pressure"][0],
            "psfc": atmosphere["p_interface"][0],
            "tsk": f["tsk"], "xland": f["xland"], "mavail": f["mavail"],
            "z0base": f["z0"],
            # ZINT(KTE+1)=HT (module_sf_myjsfc.F:165): MYJSFC's interface
            # heights start at the terrain height and PBLH/ZSL are their
            # differences, so the float32 words depend on it
            # (tests/test_myjsfc_wrf461_parity.py).
            "ht": cp.ascontiguousarray(self.state.ht, dtype=DTYPE),
        }
        state = {name: f[name] for name in MYJ_SFCLAY_INOUT}
        outputs = {"rib": f["br"]}
        outputs.update({name: f[name] for name in MYJ_SFCLAY_OUTPUTS
                        if name != "rib"})
        from woof.core.noah_fractional_seaice import active, eta
        if active(cfg):
            eta(self, columns, surface, state, outputs, cfg, itimestep)
        else:
            launch_myj_sfclay(columns, surface, state, outputs,
                              itimestep=itimestep, sf_sfclay_physics=int(cfg.sf_sfclay_physics),
                              ocean_z0=self.ocean.feedback_z0 if getattr(self, "ocean", None) is not None else None)
        # module_surface_driver.F:2226-2231, the driver's own post-call
        # block.  Without it USTM/WSPD/CH keep the previous step's values
        # and the LES TKE path reads a stale friction velocity.
        f["ustm"][...] = f["ust"]
        wspd = cp.sqrt(atmosphere["u"][0] * atmosphere["u"][0]
                       + atmosphere["v"][0] * atmosphere["v"][0])
        f["wspd"][...] = cp.maximum(wspd, DTYPE(0.001))
        f["ch"][...] = f["chs"]

    def _run_px_sfclay(self, atmosphere: Mapping[str, cp.ndarray],
                       cfg: RunConfig) -> None:
        """Run WRF's Pleim-Xiu surface layer (sf_sfclay_physics=7).

        ``CASE (PXSFCSCHEME)`` of module_surface_driver.F:2143-2176: PXSFCLAY
        on the lowest model level, or PXSFCLAY_SEAICE_WRAPPER where the run
        carries fractional sea ice. The RUC and PX seams own
        the ``<name>_sea`` carriers and the post-LSM blend
        (woof/core/ruc_runtime.py) and runs them under both of its
        fractional_seaice thresholds, exactly as the MM5 and MYNN arms of
        :meth:`_run_sfclay` do. Other land models run WRF's plain call.

        Bindings with their source of truth:

        * the scheme reads THETA as well as T (module_sf_pxsfclay.F:216),
          ``atmosphere["theta"]``, which the MYJ layer reads too;
        * the INOUT words are the shared surface fields
          (:data:`PX_SFCLAY_STATE`, all in ``SFCLAY_OUTPUTS``); FM, FH,
          USTM, TH2, T2 and Q2 are not written, as in WRF -- Noah's SFCDIAGS
          and the PX/RUC/Noah-MP diagnostics form the 2 m fields from the
          CHS2/CQS2 this layer writes;
        * under RUC the SST the wrapper floors (get_local_ice_tsk) is the
          ``tsk_sea`` carrier, the open-water skin the post-LSM blend reads,
          so it is passed as both; tice2tsk_if2cold is WRF's default
          .false., the identity the MYNN arm pins;
        * ``ITIMESTEP`` is one-based (WRF's NTSD): on step 1 QSFC is the
          saturation value everywhere (:370).
        """
        f = self.fields
        itimestep = domain_itimestep(self.state, cfg.dt)
        inputs = {
            "u1": atmosphere["u"][0], "v1": atmosphere["v"][0],
            "t1": atmosphere["temperature"][0],
            "th1": atmosphere["theta"][0], "qv1": atmosphere["qv"][0],
            "p1": atmosphere["pressure"][0], "dz8w": atmosphere["dz"][0],
            "psfc": atmosphere["p_interface"][0], "tsk": f["tsk"],
            "pblh": f["pblh"], "mavail": f["mavail"], "xland": f["xland"],
        }
        state = {name: f[name] for name in PX_SFCLAY_STATE}
        ice_params = self.ruc_params
        if int(cfg.sf_surface_physics) in (2, 4) and cfg.fractional_seaice:
            from types import SimpleNamespace
            ice_params = SimpleNamespace(xice_threshold=0.02)
        elif int(cfg.sf_surface_physics) == 7 and cfg.fractional_seaice:
            ice_params = self.pxlsm_params
        if ice_params is None:
            launch_pxsfclay(inputs, state, dx=cfg.dx, itimestep=itimestep)
            return
        sea = {name: f[f"{name}_sea"] for name in PX_SFCLAY_SEA}
        launch_pxsfclay_seaice(
            inputs, state, sea, xice=f["xice"], sst=f["tsk_sea"],
            dx=cfg.dx, itimestep=itimestep,
            xice_threshold=float(ice_params.xice_threshold),
            tice2tsk_if2cold=False)

    def _run_gfs_sfclay(self, atmosphere: Mapping[str, cp.ndarray],
                        cfg: RunConfig) -> None:
        """Run WRF's GFS surface layer (sf_sfclay_physics=3).

        module_surface_driver.F:2321-2357: SF_GFS on the lowest model level,
        or, under FRACTIONAL_SEAICE = 1, SF_GFS_SEAICE_WRAPPER.  The seam
        is the MM5 layers' (the exchange fields Noah, RUC and Noah-MP read
        land in the same ``fields`` slots), and the scheme's own state is
        ZNT (Charnock roughness over water) and UST.  SF_GFS writes no MOL,
        ZOL, FM/FH, REGIME or T2/Q2/TH2; those keep what the run allocated,
        exactly as WRF's grid arrays keep theirs.

        The wrapper runs where WRF runs it, FRACTIONAL_SEAICE = 1, which
        woof admits with the RUC seam only (woof.config): ``tsk_sea`` is
        the SST carrier get_local_ice_tsk adjusts and the open-water skin
        temperature RUC's post-LSM reblend reads, and the ``*_sea`` arrays
        are the open-water results that reblend consumes.  Two WRF defects
        in that wrapper are repaired and declared in woof.core.sf_gfs.
        """
        from woof.config import validate_gfs_surface_pairing
        validate_gfs_surface_pairing(cfg)
        f = self.fields
        inputs = {
            "u1": atmosphere["u"][0], "v1": atmosphere["v"][0],
            "t1": atmosphere["temperature"][0], "qv1": atmosphere["qv"][0],
            "p1": atmosphere["pressure"][0],
            "psfc": atmosphere["p_interface"][0],
            "tsk": f["tsk"], "xland": f["xland"],
        }
        state = {"znt": f["znt"], "ust": f["ust"]}
        outputs = {name: f[name] for name in GFS_SFCLAY_OUTPUTS}
        seaice = None
        if ((self.ruc_params is not None or int(cfg.sf_surface_physics) in (2, 4))
                and int(getattr(cfg, "fractional_seaice", 0)) == 1):
            seaice = {name: f[name] for name in GFS_SEA_CARRIERS}
            seaice.update(
                xice=f["xice"], sst=f["tsk_sea"],
                xice_threshold=(float(self.ruc_params.xice_threshold)
                                if self.ruc_params is not None else 0.02),
                # WRF's one-based NTSD: get_local_ice_tsk's first-steps SST
                # ladder reads it (module_surface_driver.F:7167).
                itimestep=domain_itimestep(self.state, cfg.dt))
        launch_gfs_sfclay(inputs, state, outputs,
                          isfflx=int(bool(cfg.isfflx)), seaice=seaice)
        # SF_GFS leaves the ground's moisture availability out of FLQC, which the slab and RUC read with it in.
        pbl_budget.gfs_moisture_exchange(cfg, f)

    def _couple_pbl_slot(self, cfg: RunConfig,
                         rates: Mapping[str, cp.ndarray],
                         state: DomainState | None = None,
                         *, atmosphere: Mapping[str, cp.ndarray] | None = None,
                         ) -> PhysicsTendencies:
        """Mass-couple a PBL slot's raw rates AND retain GF's forcing lanes.

        Every PBL scheme in this driver ends its due call by handing the
        SAME raw A-grid rate set to :func:`couple_ysu_tendencies` -- that
        mapping's ``dtheta``/``dqv`` are WRF's RTHBLTEN/RQVBLTEN
        (K s-1 dry theta, kg kg-1 s-1), whichever scheme filled them.
        WRF's cumulus driver hands those two arrays to GFDRV regardless of
        ``bl_pbl_physics``; the arrays persist between PBL calls, so
        retaining the last computed rates IS the WRF contract.

        THE BREAKAGE THIS SEAM PREVENTS: retention used to live in
        ``_run_ysu`` alone, so a run pairing Grell-Freitas with MYJ, MYNN,
        Shin-Hong or SASE fed the cumulus scheme ZEROS for its
        boundary-layer forcing while a YSU run fed it the real rates --
        the same defect the YSU retention closed, left open for four
        schemes out of five.  Coupling and retention are one call here so
        that a PBL scheme added later cannot be wired up correctly and
        still silently starve the cumulus scheme.
        """
        # The water a moist-mass scheme moved, on the dry mass the coupling below uses (woof.core.pbl_budget).
        if atmosphere is not None and pbl_budget.column_water_applies(cfg):
            pbl_budget.dry_mass_rates(cfg, self.state if state is None else state, atmosphere, rates, self.bldt_seconds)
        # WRF's gwd_opt (woof.core.terrain_drag): the orographic drag joins
        # RUBLTEN/RVBLTEN right after the PBL scheme, in the PBL driver
        # (module_pbl_driver.F:2129-2185), on the same pre-PBL winds and
        # with the PBL height and top level the scheme just wrote -- so it
        # rides the shared slot, under every PBL scheme, before coupling.
        drag = self.terrain_drag
        if drag is not None and drag.gwd_opt:
            self._apply_gwd(drag, cfg, rates, atmosphere)
        # WRF's grav_settling (woof.core.fog_settling): bl_fogdes adds the
        # fog settling flux to RQCBLTEN after the PBL scheme and its drag
        # (module_pbl_driver.F:2195-2205), under every PBL scheme, with the
        # VDFG this step's surface call wrote -- so it rides the shared slot
        # too, and the retained raw rates below include it as WRF's do.
        fog = getattr(self, "fog_settling", None)
        if fog is not None:
            if atmosphere is None:
                raise RuntimeError(
                    f"grav_settling = {fog.grav_settling} reached the PBL "
                    "coupling seam without the step's phy_prep atmosphere; "
                    "bl_fogdes reads its cloud water and layer depths, so "
                    "the PBL scheme's caller must hand it over")
            rates = fog.pbl_rates(rates, atmosphere, self.fields["vdfg"])
        if getattr(cfg, "physics_order", "wrf") == "gfs_v17":
            # GFS v17's running sum (tend_opt_pbl 2, tend_opt_gwd 3): the PBL rates with the
            # drag already in du/dv, read by the deep-convection state below.
            self._gfs_pbl_rates = rates
        # Raw, PRE-coupling, copied into the persistent carrier buffers.
        # Rebinding to a producer's temporary arrays would leave a tile's
        # gather/scatter views pointing at the previous PBL call's storage.
        if self.gf_rthblten is not None:
            self.gf_rthblten[...] = rates["dtheta"]
            self.gf_rqvblten[...] = rates["dqv"]
        for name, target in getattr(self, "pbl_raw_rates", {}).items():
            shared = PBL_SHARED_FORCING.get(name)
            if shared and target is getattr(self, shared, None):
                continue  # the canonical GF/New Tiedtke lane was filled above
            source = rates.get(name)
            target[...] = 0.0 if source is None else source
        active_state = self.state if state is None else state
        # Only the history rates this driver allocated: a default process
        # carries none (physics_inventory.history_tendency_rows), and a
        # partial test driver none either.
        history = [(name, source) for name, source in
                   getattr(self, "pbl_history_rates", PBL_HISTORY_RATES).items()
                   if name in getattr(self, "fields", {})]
        if cfg.bl_pbl_physics and history:
            weight = (active_state.c1h[:, None, None] * active_state.total_mu()[None]
                      + active_state.c2h[:, None, None])
            for name, source in history:
                rate = rates.get(source)
                self.fields[name][...] = 0.0 if rate is None else weight * rate
        # A scheme's zero ice placeholder is not a prognostic ice slot.
        # WRF phy_bl_ten consumes RQIBLTEN only under F_QI. Keeping the
        # placeholder changed the checkpoint manifest after the first call.
        # Only a slot that carries the placeholder is copied without it, so
        # every other slot reaches the coupling as the same mapping.
        active_rates = (rates if (getattr(active_state, "qi", None) is not None
                                  or "dqi" not in rates) else
                        {name: value for name, value in rates.items() if name != "dqi"})
        # A literal zero cadence recomputes every PBL rate before composition.
        # All six coupled outputs are fully overwritten, so the old composed
        # values need no second volume stack. Positive cadence still owns its
        # separate held component, as does relocation into another state.
        previous = getattr(self, "pbl_tendencies", None)
        if (getattr(cp.cuda.runtime, "is_hip", False)
                and previous is not None and active_state is self.state
                and physics_reuses_pbl_composition(cfg)):
            return couple_ysu_tendencies(active_state, cfg, active_rates,
                                         out=previous)
        return couple_ysu_tendencies(active_state, cfg, active_rates)

    def cell_spacing(self, cfg: RunConfig):
        """The spacing a scheme reads: ``cfg.dx``, or the (ny, nx) plane of a host whose cells differ
        (``gf_dx_column``, which the MPAS column seams set from ``len_disp / meshDensity**0.25``).

        THE BREAKAGE THIS PREVENTS: on a 3 km zoom globe every cell of the 96 km background was told it was 3 km
        wide, where the GSL drag suite switches mountain waves and blocking off and MYNN's surface layer has no
        subgrid gust.
        """
        plane = getattr(self, "gf_dx_column", None)
        return cfg.dx if plane is None else plane

    def _apply_gwd(self, drag, cfg: RunConfig,
                   rates: Mapping[str, cp.ndarray],
                   atmosphere: Mapping[str, cp.ndarray] | None) -> None:
        """Add gwd_opt's drag to the PBL slot's A-grid momentum rates."""
        if atmosphere is None:
            raise RuntimeError(
                f"gwd_opt = {drag.gwd_opt} reached the PBL coupling seam "
                "without the step's phy_prep atmosphere; the PBL scheme's "
                "caller must hand it over")
        f = self.fields
        targets = []
        for name in ("du", "dv"):
            rate = rates[name]
            if (rate.dtype != DTYPE or not rate.flags.c_contiguous):
                raise TypeError(
                    f"gwd_opt adds into the PBL slot's {name} in place, which "
                    "must be a C-contiguous float32 array")
            targets.append(rate)
        pblh, kpbl = f["pblh"], f["kpbl"]
        if drag.gwd_opt == 3 and self.sase_active:
            # SASE diagnoses its BL height from bulk Richardson number,
            # but deliberately leaves the surface-layer PBLH at its cold
            # start value.  GSL needs the current height and its one-based
            # upper-bracket level, not that constant and the unwritten
            # KPBL=0.  Diagnose on the same pre-PBL atmosphere the closure
            # consumes, without changing the surface-layer feed.
            from woof.core.terrain_drag import pbl_top_from_height
            pblh = launch_bulk_richardson_zi(
                atmosphere["u"], atmosphere["v"], atmosphere["theta"],
                dz_col=atmosphere["dz"])
            kpbl = pbl_top_from_height(atmosphere["dz"], pblh)
        # module_pbl_driver.F hands gwdo_gsl spp_pbl and pattern_spp_pbl;
        # the scheme perturbs its variances by the pattern's lowest level.
        rstoch = None
        if drag.gwd_opt == 3 and int(cfg.spp_pbl) == 1:
            rstoch = self.spp_patterns["pbl"][0]
        drag.apply_gwd(
            atmosphere, targets[0], targets[1], sina=self.state.sina,
            cosa=self.state.cosa, xland=f["xland"], br=f["br"],
            pblh=pblh, kpbl=kpbl, dx=self.cell_spacing(cfg),
            dt=float(self.bldt_seconds), rstoch=rstoch)

    def _run_myj_pbl(self, atmosphere: Mapping[str, cp.ndarray],
                     cfg: RunConfig) -> None:
        """Run the MYJ PBL (bl_pbl_physics=2).

        MYJ is the one PBL in this driver that performs its own implicit
        vertical diffusion, so the launcher returns finished tendencies and
        the only thing left here is WRF's mass coupling and A-grid-to-C-grid
        interpolation -- which is YSU's seam because it is a property of
        the PBL slot, not of a scheme (the _run_mynn_pbl rationale).

        Scheme-specific bindings, each with its source of truth:

        * ``ELFLX`` is ``fields["lh"]``, exactly as the WRF PBL driver
          binds it (module_pbl_driver.F:1458 ``ELFLX=lh``).  It is the
          latent-heat flux the LAND branch inverts to rebuild QSFC
          (module_bl_myjpbl.F:554-557), which is why a MYJ run wants an
          LSM: with sf_surface_physics=0 nothing writes LH or CHKLOWQ and
          the surface humidity stops evolving.
        * ``TKE_MYJ``/``EL_MYJ`` are ``fields["tke_myj"]``/
          ``fields["el_myj"]``, the scheme's own carried state; the same
          arrays the surface layer's PBLH scan read earlier in this step.
        * ``QCI`` follows WRF's ``PRESENT(QCI)`` arm (:264-273): with ice
          in the moist set the species stack is four rows and RQIBLTEN is
          real, without it three and the row is a published zero.
        * ``AKHS``/``AKMS``/``THZ0``/``QZ0``/``UZ0``/``VZ0`` come from the
          Eta surface layer earlier in this same due step, which is the
          pairing woof.config.validate_myj_pairing enforces.
        """
        f = self.fields
        flqi = atmosphere.get("qi") is not None
        columns = {
            "dz": atmosphere["dz"], "u": atmosphere["u"],
            "v": atmosphere["v"], "t": atmosphere["temperature"],
            "th": atmosphere["theta"], "exner": atmosphere["exner"],
            "qv": atmosphere["qv"], "qc": atmosphere["qc"],
            "qi": atmosphere.get("qi"), "p": atmosphere["pressure"],
        }
        surface = {
            "psfc": atmosphere["p_interface"][0],
            "ust": f["ust"], "tsk": f["tsk"], "chklowq": f["chklowq"],
            "xland": f["xland"], "sice": f["xice"], "snow": f["snow"],
            "akhs": f["akhs"], "akms": f["akms"], "elflx": f["lh"],
            "uz0": f["uz0"], "vz0": f["vz0"], "hfx": f["hfx"], "qfx": f["qfx"],
            # ZINT(KTE+1)=HT (module_bl_myjpbl.F:312): MYJPBL's interface
            # heights start at the terrain height, and the float32 words
            # depend on it (tests/test_myjpbl_wrf461_parity.py).
            "ht": cp.ascontiguousarray(self.state.ht),
        }
        state = {name: f[name] for name in MYJ_PBL_INOUT}
        if self.urban is not None and self.urban.pbl_terms is not None:
            # WRF sends MYJ through its separate urban routine under BEP/BEM
            # (module_pbl_driver.F:1444-1492, module_bl_myjurb.F), which
            # takes QV and CWM only.  Contract: woof.core.urban_driver.
            from woof.core.myjurb import launch_myjurb
            # MYJURB seeds ZINT with HT (module_bl_myjurb.F), as MYJPBL
            # does (module_bl_myjpbl.F:312).
            out = launch_myjurb(columns, surface, state, f["tke_myj"],
                                dtturbl=self.bldt_seconds,
                                bep=self.urban.pbl_terms,
                                frc_urb2d=f["frc_urb2d"],
                                ht=cp.ascontiguousarray(self.state.ht))
            # MYJURB mixes QV and CWM only: RQIBLTEN is the pbl_driver's
            # zeroed row, published as zero and never coupled (no ``dqi``).
            if "rqiblten" not in out:
                out["rqiblten"] = cp.zeros_like(out["rqcblten"])
        else:
            out = myj_pbl_step(columns, surface, state, f["tke_myj"],
                               dtturbl=self.bldt_seconds, flqi=flqi,
                               given_flux=pbl_budget.surface_flux_applies(cfg),
                               dry_rates=pbl_budget.column_water_in_kernel(cfg))
        # Same validation policy as YSU and Shin-Hong, one host reduction
        # per field.  MYJ has no known WRF 0/0 of its own, so unlike
        # Shin-Hong a NaN here is a defect rather than a reproduced quirk;
        # the refusal names the field instead of advancing bad state.
        invalid = validate_myj_pbl_outputs(out)
        if invalid is not None:
            raise FloatingPointError(
                f"MYJ returned non-finite {invalid}")
        f["pblh"][...] = out["pblh"]
        f["kpbl"][...] = out["kpbl"]
        f["mixht"][...] = out["mixht"]
        f["exch_h"][...] = out["exch_h"]
        f["el_myj"][...] = out["el_myj"]
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        # No counterpart to YSU's positive-cadence raw-output retention
        # (the _run_mynn_pbl rationale): the coupling above is the only
        # consumer of the rates, and the diagnostics persist in ``fields``.
        self.last_ysu = None

    def _run_eeps(self, atmosphere: Mapping[str, cp.ndarray],
                  cfg: RunConfig) -> None:
        """Run the EEPS PBL (bl_pbl_physics=16).

        Like MYJ, EEPS does its own implicit vertical diffusion, so the
        launcher returns finished tendencies and this seam is WRF's mass
        coupling and A-to-C interpolation (:meth:`_couple_pbl_slot`).

        Bindings, each from module_pbl_driver.F:1840-1856:

        * ``QR3D``/``QS3D``/``QG3D`` are the state's rain, snow and graupel
          where the moist package carries them; an absent one is WRF's
          ``0.`` (module_bl_eepsilon.F:261-275), given here as the zero
          plane, which the column reads as the same exact 0.  ``QI3D`` is
          the driver's zero plane under a scheme without ice, and RQIBLTEN
          is then not coupled (:meth:`_couple_pbl_slot` drops ``dqi``).
        * ``RTHRATEN`` is the radiation step's held total
          RTHRATENLW + RTHRATENSW, read by the top-down source under
          stratocumulus.
        * ``PEK``/``PEP`` are ``fields["pek_pbl"]``/``fields["pep_pbl"]``
          and ``PEK_ADV``/``PEP_ADV`` the state's transported pair; the
          column reads the advected pair except on ``itimestep == 1``, when
          WRF first copies PEK/PEP into it (module_bl_eepsilon.F:227-230).
        * ``DT`` is ``dtbl``, the PBL cadence (bldt).
        """
        from woof.core.eeps_pbl import eeps_step

        f = self.fields
        st = self.state
        itimestep = domain_itimestep(st, cfg.dt)
        shape = st.p.shape
        zero = None

        def _plane(name):
            nonlocal zero
            array = getattr(st, name, None)
            if array is not None:
                return array
            if zero is None:
                zero = st.scratch(shape, "eeps_zero")
                zero[...] = 0.0
            return zero

        columns = {
            "u": atmosphere["u"], "v": atmosphere["v"],
            "t": atmosphere["temperature"], "qv": atmosphere["qv"],
            "qc": atmosphere["qc"], "qi": atmosphere["qi"],
            "qr": _plane("qr"), "qs": atmosphere["qs"], "qg": _plane("qg"),
            "p": atmosphere["pressure"], "pi": atmosphere["exner"],
            "rho": atmosphere["rho"],
            "rthraten": cp.ascontiguousarray(
                self.rthratenlw + self.rthratensw),
            "dz8w": atmosphere["dz"],
        }
        surface = {
            "psfc": atmosphere["p_interface"][0], "qsfc": f["qsfc"],
            "tsk": f["tsk"], "ust": f["ust"], "rmol": f["rmol"],
            "wspd": f["wspd"], "hfx": f["hfx"], "qfx": f["qfx"],
        }
        carried = {"pek_pbl": f["pek_pbl"], "pep_pbl": f["pep_pbl"],
                   "pek_adv": st.pek_adv, "pep_adv": st.pep_adv}
        out = eeps_step(columns, surface, carried,
                        dt=float(self.bldt_seconds),
                        first_step=(itimestep == 1),
                        air_density=pbl_budget.air_density_applies(cfg))
        # The column writes a fused device status into the shared health
        # ledger. Production steps report at an existing drain, with no
        # per-field reductions or host reads here.
        nz = shape[0]
        f["pblh"][...] = out["pblh"]
        f["kpbl"][...] = out["kpbl"]
        # WRF's EXCH_H/EXCH_M run to kte+1, where EEPS writes 0 (its
        # k_h(1) = 0); the engine's planes stop at kte.
        f["exch_h"][...] = out["exch_h"][:nz]
        f["exch_m"][...] = out["exch_m"][:nz]
        rates = {"du": out["rublten"], "dv": out["rvblten"],
                 "dtheta": out["rthblten"], "dqv": out["rqvblten"],
                 "dqc": out["rqcblten"], "dqi": out["rqiblten"]}
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, rates, atmosphere=atmosphere)
    def _run_qnse_pbl(self, atmosphere: Mapping[str, cp.ndarray],
                      cfg: RunConfig) -> None:
        """Run the QNSE PBL (bl_pbl_physics=4), its mass flux first.

        WRF's ``CASE (QNSEPBLSCHEME)`` (module_pbl_driver.F:1515-1557):
        MFSHCONVPBL when ``mfshconv = 1``, then QNSEPBL, both on the same
        pre-PBL atmosphere, both reading TKE_PBL.  Like MYJ the scheme does
        its own implicit diffusion, so what is left here is MYJ's seam --
        WRF's mass coupling through the shared PBL slot.

        Bindings, each with its source of truth:

        * ``HT`` is ``state.ht``: QNSEPBL seeds its interface heights with
          the terrain height (module_bl_qnsepbl.F:273), as WRF does.
        * ``ELFLX`` is ``fields["lh"]`` and ``HFX`` ``fields["hfx"]``
          (module_pbl_driver.F:1552-1553); HFX builds THSK (:442-451).
        * ``CORF`` is ``state.f``, the stable length's Coriolis parameter
          (:869-870), the binding Shin-Hong's MIXLEN uses.
        * ``TKE_PBL``/``EL_PBL`` are ``fields["tke_myj"]``/
          ``fields["el_myj"]`` -- MYJ's carried columns, the same dummies.
        * ``CWM`` is ``qc`` alone (:1543 ``CWM=qc_curr``): QNSE mixes no
          ice, so no RQIBLTEN reaches the coupling.
        * ``AKHS``/``AKMS``/``THZ0``/``QZ0``/``UZ0``/``VZ0``/``CHKLOWQ``/
          ``CT`` come from the QNSE surface layer earlier in this step,
          the pairing woof.config.validate_qnse_config enforces.
        * EXCH_H/EXCH_M are the carried ``fields`` planes: QNSEPBL rewrites
          levels 1..nz-1 and leaves level 0 as it was (:393-400).
        """
        f = self.fields
        mfshconv = qnse_mfshconv_active(cfg)
        columns = {
            "dz": atmosphere["dz"], "u": atmosphere["u"],
            "v": atmosphere["v"], "t": atmosphere["temperature"],
            "th": atmosphere["theta"], "exner": atmosphere["exner"],
            "qv": atmosphere["qv"], "qc": atmosphere["qc"],
            "p": atmosphere["pressure"], "rho": atmosphere["rho"],
        }
        surface = {
            "ht": cp.ascontiguousarray(self.state.ht, dtype=DTYPE),
            "psfc": atmosphere["p_interface"][0],
            "ust": f["ust"], "chklowq": f["chklowq"], "xland": f["xland"],
            "sice": f["xice"], "snow": f["snow"], "akhs": f["akhs"],
            "akms": f["akms"], "elflx": f["lh"], "hfx": f["hfx"],
            "qfx": f["qfx"], "uz0": f["uz0"], "vz0": f["vz0"],
            "corf": cp.ascontiguousarray(self.state.f, dtype=DTYPE),
        }
        state = {name: f[name] for name in QNSE_PBL_INOUT}
        if mfshconv and getattr(self, "_qnse_tile_top", None) is None:
            self._qnse_tile_top = cp.empty(1, dtype=cp.int32)
        from woof import numerics
        out = qnse_pbl_step(
            columns, surface, state, f["tke_myj"],
            dtturbl=self.bldt_seconds, exch_h=f["exch_h"],
            exch_m=f["exch_m"], mfshconv=mfshconv,
            mf_state=({**{name: f[name] for name in MFSHCONV_STATE_3D},
                       "_tile_top": self._qnse_tile_top}
                      if mfshconv else None),
            mf_outputs=({name: f[name] for name in MFSHCONV_OUTPUTS_3D}
                        if mfshconv else None),
            # WRF carries every updraft of a tile up to the tile's highest
            # one, so RV_UP above a column's own updraft depends on how the
            # grid is cut.  Strict numerics keeps that; by default a column
            # stops at its own top, on one card, tiles and several cards.
            native_tile=numerics.strict_promised(),
            given_flux=pbl_budget.surface_flux_applies(cfg),
            dry_rates=pbl_budget.column_water_in_kernel(cfg))
        invalid = validate_qnse_pbl_outputs(out)
        if invalid is not None:
            raise FloatingPointError(f"QNSE returned non-finite {invalid}")
        f["pblh"][...] = out["pblh"]
        f["kpbl"][...] = out["kpbl"]
        f["el_myj"][...] = out["el_myj"]
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        self.last_ysu = None
    def apply_irrigation(self, cfg, dt, *, rho=None, dz=None, qr=None, ring=0):
        if not cfg.sf_surf_irr_scheme:
            return
        from woof.table_assets import irrigation_calendar_scalars
        from woof.core.kernels import get_kernel
        jul, xt, gmt = irrigation_calendar_scalars(self.irrigation_start_time,
                                         self.state.elapsed_seconds)
        f = self.fields
        ny, nx = f['irrigation'].shape
        # The surface arm never reads qr/rho/dz; use existing device pointers.
        if qr is None:
            qr = rho = dz = f['rainbl']
        args = (f['irrigation'], f['irr_ph_field'], f['rainbl'],
                f['irrigation_channel'], qr, rho, dz,
                np.int32(cfg.sf_surf_irr_scheme), DTYPE(cfg.irr_daily_amount),
                *[np.int32(getattr(cfg, key)) for key in
                  ('irr_start_hour', 'irr_num_hours', 'irr_start_julianday',
                   'irr_end_julianday', 'irr_freq', 'irr_ph')],
                jul, xt, gmt, DTYPE(dt), np.int32(nx), np.int32(ny),
                np.int32(1), np.int32(1), np.int32(ring))
        get_kernel('irrigation', 'irrigation_column')(
            ((nx * ny + 63) // 64,), (64,), args)

    def _run_noah_mosaic(self, atmosphere: Mapping[str, cp.ndarray],
                         cfg: RunConfig, itimestep: int) -> None:
        """WRF's ``lsm_mosaic`` arm (module_surface_driver.F:2662-2776).

        The forcing is prepared exactly as :meth:`_run_noah` prepares it;
        the tile loop, the per-tile Noah column and the area averages are
        :func:`woof.core.noah_mosaic.launch_noah_mosaic`.  The XICE
        threshold is the one the door built the tiles with.
        """
        from woof.core.noah_mosaic import launch_noah_mosaic

        f = self.fields
        # WRF Noah receives the lowest-layer MID pressure from interfaces:
        # SFCPRS = (P8W3D(i,kts+1,j) + P8W3D(i,kts,j)) * 0.5
        # (module_sf_noahdrv.F:795), not the half-level p_phy.
        f["sfcprs"][...] = DTYPE(0.5) * (atmosphere["p_interface"][0]
                                         + atmosphere["p_interface"][1])
        f["sfctmp"][...] = atmosphere["temperature"][0]
        f["qv1"][...] = atmosphere["qv"][0]
        f["dz8w1"][...] = atmosphere["dz"][0]
        f["rib"][...] = f["br"]
        # WRF's first-RK surface call always supplies the scheme SR field to
        # Noah for every supported precipitating scheme.  Kessler explicitly
        # produces SR=0 (liquid rain), so falling back to air temperature for
        # mp_physics=1 incorrectly freezes cold rain.  The membership test is
        # microphysics_scheme_sr_available (which cites the WRF driver arm
        # per scheme) rather than a literal tuple repeated three times.
        use_scheme_sr = microphysics_scheme_sr_available(self.mp_physics)
        f["sr"][...] = (self.microphysics.sr if use_scheme_sr else
                         (atmosphere["temperature"][0] <= DTYPE(273.15)))
        # RAINBL is accumulated explicitly through the named post-RK
        # microphysics contract, then consumed exactly once by the next due
        # surface call.  Externally supplied rainbl remains additive.
        f["rainbl"] += self._pending_rainbl
        if cfg.sf_surf_irr_scheme == 2:
            self.apply_irrigation(cfg, cfg.dt)
        from woof.core.noah_fractional_seaice import active, before_lsm, after_lsm
        if active(cfg): before_lsm(f, itimestep)
        setup = self.noah_mosaic
        launch_noah_mosaic(f, self.noah_params, self.bldt_seconds,
                           NOAH_LAYER_THICKNESS_M,
                           mosaic_cat=setup.mosaic_cat,
                           categories=setup.categories,
                           xice_threshold=setup.xice_threshold,
                           frpcpn=use_scheme_sr,
                           usemonalb=self.noah_usemonalb,
                           rdlai2d=self.noah_rdlai2d,
                           opt_thcnd=self.noah_opt_thcnd,
                    ua_phys=cfg.ua_phys,
                           itimestep=itimestep,
                           urban=(self.urban_coupler.state if int(getattr(cfg, "sf_urban_physics", 0)) == 1 else None),
                           atmosphere=atmosphere,
                           solar=(self.urban_coupler.state.solar if self.urban_coupler is not None else None),
                           use_wudapt_lcz=int(getattr(cfg, "use_wudapt_lcz", 0)),
                           urban_water_balance=getattr(cfg, "urban_water_balance", None))
        self._run_noah_seaice(cfg, use_scheme_sr,
                              xice_threshold=setup.xice_threshold)
        if active(cfg): after_lsm(f)
        f["rainbl"][...] = 0.0
        self._pending_rainbl[...] = 0.0

    def _run_noah_seaice(self, cfg: RunConfig | None, frpcpn: bool, *,
                         xice_threshold: float) -> None:
        """WRF's ``seaice_noah`` (module_surface_driver.F:2917-2929).

        Called after ``lsm`` and after ``lsm_mosaic`` alike, with the model
        time step and the forcing (RAINBL, SR) the land call consumed.  The
        first call of a forecast reads back WRF's one sea-ice fatal (an
        initial snow density above 1); see
        :func:`woof.core.noah.launch_noah_seaice`.
        """
        from woof.core.noah import launch_noah_seaice

        ice_fields = self.fields
        if "ice_volume" in self.fields:
            # Only the owned ocean columns leave the prescribed solver;
            # lake ice keeps its original owner on the same domain.
            ice_fields = dict(self.fields, xice=cp.where(
                self.fields["ice_ocean_mask"] > 0, DTYPE(0), self.fields["xice"]))
        first = not getattr(self, "_noah_seaice_checked", False)
        launch_noah_seaice(ice_fields, self.noah_seaice_dt, frpcpn=frpcpn,
                           xice_threshold=xice_threshold,
                           albedo_default=self.noah_seaice_albedo_default,
                           check_snow_density=first,
                           albedo_opt=getattr(cfg, "seaice_albedo_opt", 0),
                           thickness_opt=getattr(cfg, "seaice_thickness_opt", 0),
                           snowdepth_opt=getattr(cfg, "seaice_snowdepth_opt", 0),
                           thickness_default=getattr(cfg, "seaice_thickness_default", 3.0),
                           snowdepth_min=getattr(cfg, "seaice_snowdepth_min", 0.001),
                           snowdepth_max=getattr(cfg, "seaice_snowdepth_max", 10000000000.0))
        self._noah_seaice_checked = True

    def _run_pxlsm(self, atmosphere, cfg, itimestep):
        from woof.core.pxlsm_runtime import step
        step(self, atmosphere, cfg, itimestep)
    def _run_column_land_surface(self, atmosphere, cfg, itimestep):
        """Run a table-described column record through the shared LSM seam."""
        from datetime import timedelta
        owner = self.column_surface_params
        f, contract, module = self.fields, owner.contract, owner.module
        ncol, nz = int(f["tsk"].size), int(cfg.nz)
        if owner.records is None:
            from woof.core.ssib_records import SurfaceRecords
            owner.records = SurfaceRecords(f, contract,
                                           pending_rainbl=self._pending_rainbl,
                                           resident=True, direct_forcing=True)
        # SSIB takes XLAND and IVGTYP as arguments on every call, so the record
        # follows a lake lakeini handed back to water and a restored land use.
        owner.static[0][...] = f["xland"].reshape(-1)
        owner.static[1][...] = f["ivgtyp"].reshape(-1)
        now = owner.start_time + timedelta(seconds=float(self.state.elapsed_seconds))
        julian = now.timetuple().tm_yday - 1 + (now.hour*3600+now.minute*60+now.second)/86400.0
        owner.records.pack(owner, atmosphere, self.cldfra, nz=nz,
                           julian=julian, dt=self.bldt_seconds)
        module.step_fields(owner, owner.records, nz=nz, itimestep=itimestep,
                           status=f["_ssib_status"])
        # Direct forcing commits precipitation and ice state.
        # SSiB FM/FH are diagnostics. WRF module_pbl_driver.F's YSU call
        # retains the SFCLAY similarity denominators; the SSiB surface CASE
        # writes BR and ZNT but does not replace FM/FH/FHH.
        # Assign into the native target above, since reshaping a strided
        # field for writing could silently update a temporary instead.

    @_ad_seam('physics.PhysicsDriver._run_noah')
    def _run_noah(self, atmosphere: Mapping[str, cp.ndarray],
                  cfg: RunConfig, itimestep: int) -> None:
        if int(getattr(cfg, "sf_surface_mosaic", 0)) == 1:
            if self.noah_mosaic is None:
                raise ValueError(
                    "sf_surface_mosaic=1 but this initialisation door built no "
                    "tile state; it carries no LANDUSEF, so the run would "
                    "silently integrate the dominant category")
            return self._run_noah_mosaic(atmosphere, cfg, itimestep)
        f = self.fields
        # WRF's first-RK surface call always supplies the scheme SR field to
        # Noah for every supported precipitating scheme.  Kessler explicitly
        # produces SR=0 (liquid rain), so falling back to air temperature for
        # mp_physics=1 incorrectly freezes cold rain.  The membership test is
        # microphysics_scheme_sr_available (which cites the WRF driver arm
        # per scheme) rather than a literal tuple repeated three times.
        use_scheme_sr = microphysics_scheme_sr_available(self.mp_physics)
        p_interface = atmosphere["p_interface"]
        sr_scheme = self.microphysics.sr if use_scheme_sr else None
        fused = noah_forcing.device_arrays(
            f["tsk"].shape, p_interface[0], p_interface[1],
            atmosphere["temperature"][0], atmosphere["qv"][0],
            atmosphere["dz"][0], f["br"], self._pending_rainbl, f["sfcprs"],
            f["sfctmp"], f["qv1"], f["dz8w1"], f["rib"], f["sr"],
            f["rainbl"], *(() if sr_scheme is None else (sr_scheme,)))
        if fused:
            # The statements below as one launch, in their order
            # (woof.core.noah_forcing).
            noah_forcing.forcing(
                f, p_if0=p_interface[0], p_if1=p_interface[1],
                temperature0=atmosphere["temperature"][0],
                qv0=atmosphere["qv"][0], dz0=atmosphere["dz"][0],
                sr_scheme=sr_scheme, pending=self._pending_rainbl,
                freezing=DTYPE(273.15))
        else:
            # WRF Noah receives the lowest-layer MID pressure from
            # interfaces: SFCPRS = (P8W3D(i,kts+1,j) + P8W3D(i,kts,j)) * 0.5
            # (module_sf_noahdrv.F:795), not the half-level p_phy.
            f["sfcprs"][...] = DTYPE(0.5) * (atmosphere["p_interface"][0]
                                             + atmosphere["p_interface"][1])
            f["sfctmp"][...] = atmosphere["temperature"][0]
            f["qv1"][...] = atmosphere["qv"][0]
            f["dz8w1"][...] = atmosphere["dz"][0]
            f["rib"][...] = f["br"]
            f["sr"][...] = (self.microphysics.sr if use_scheme_sr else
                            (atmosphere["temperature"][0] <= DTYPE(273.15)))
            # RAINBL is accumulated explicitly through the named post-RK
            # microphysics contract, then consumed exactly once by the next
            # due surface call.  Externally supplied rainbl remains additive.
            f["rainbl"] += self._pending_rainbl
        from woof.core.noah_fractional_seaice import active, before_lsm, after_lsm
        if active(cfg): before_lsm(f, itimestep)
        if cfg.sf_surf_irr_scheme in (1, 2):
            self.apply_irrigation(cfg, cfg.dt)
        coupler = self.urban_coupler
        surface_owner=getattr(self.state,"_surface_fdda_owner",None)
        fasdas=(surface_owner.noah_inputs(atmosphere) if surface_owner is not None
                and surface_owner.fasdas else None)
        launch_noah(f, self.noah_params, self.bldt_seconds,
                    NOAH_LAYER_THICKNESS_M, frpcpn=use_scheme_sr,
                    xice_threshold=(0.02 if cfg.fractional_seaice else 0.5),
                    usemonalb=self.noah_usemonalb,
                    rdlai2d=self.noah_rdlai2d,
                    opt_thcnd=self.noah_opt_thcnd,
                    ua_phys=cfg.ua_phys, itimestep=itimestep, fasdas=fasdas,
                    irrigation_channel=(f["irrigation_channel"]
                                        if cfg.sf_surf_irr_scheme == 1 else None),
                    urban=(None if coupler is None
                           else coupler.noah_kernel_args()))
        if self.noah_myj:
            noah_chklowq_myj(f)
        # Sea ice after lsm, as the surface driver orders them, and before
        # the urban coupling, which reads the surface flux of every column.
        self._run_noah_seaice(cfg, use_scheme_sr,
                              xice_threshold=(0.02 if cfg.fractional_seaice else 0.5))
        if active(cfg): after_lsm(f)
        if coupler is not None:
            # BEFORE rainbl is consumed: the UCM and BEM read RAINBL
            # (module_sf_noahdrv.F:1343, BEP_BEM's rainbl argument).
            coupler.after_lsm(f, atmosphere, cfg, dt=self.bldt_seconds,
                              itimestep=itimestep)
        if fused:
            noah_forcing.rain_clear(f["rainbl"], self._pending_rainbl)
        else:
            f["rainbl"][...] = 0.0
            self._pending_rainbl[...] = 0.0

    def _run_ruc(self, atmosphere: Mapping[str, cp.ndarray],
                 cfg: RunConfig, itimestep: int) -> None:
        """Run the RUC LSM through WRF's own ``CASE (RUCLSMSCHEME)`` arm.

        The RAINBL/SR handling is Noah's, because it is a property of woof's
        LSM seam rather than of a scheme.  Everything else -- the sea-ice
        albedo override, the argument binding, GSW, the CQS/CHS rebuild and
        ``SFCDIAGS_RUCLSM`` -- lives in :mod:`woof.core.ruc_runtime` next to
        its source anchors.

        Note what is NOT here: a call to
        :meth:`_refresh_surface_diagnostics`.  RUC has its own 2-m
        diagnostic and is deliberately absent from
        :data:`LAND_SURFACE_SFCDIAGS_SCHEMES`; borrowing Noah's SFCDIAGS
        would be a different diagnostic under RUC's name.

        Every option knob is read off the configuration here, by name, so the
        registry's citation of this file as their consuming read is true.
        """
        f = self.fields
        use_scheme_sr = microphysics_scheme_sr_available(self.mp_physics)
        f["sr"][...] = (self.microphysics.sr if use_scheme_sr else
                        (atmosphere["temperature"][0] <= DTYPE(273.15)))
        f["rainbl"] += self._pending_rainbl
        if cfg.sf_surf_irr_scheme == 2:
            self.apply_irrigation(cfg, cfg.dt)
        self.last_ruc_census = ruc_lsm_step(
            f, atmosphere, params=self.ruc_params,
            precipitation=SurfacePrecipitationForcing.from_fields(f),
            dt=self.bldt_seconds, itimestep=itimestep,
            mosaic_lu=cfg.mosaic_lu, mosaic_soil=cfg.mosaic_soil,
            lakemodel=cfg.sf_lake_physics,
            ruc_irrigation=cfg.ruc_irrigation,
            ruc_soilprop=cfg.ruc_soilprop,
            ruc_qvg_cold_start=cfg.ruc_qvg_cold_start,
            ruc_2m_diagnostic=cfg.ruc_2m_diagnostic,
            ruc_snow=cfg.ruc_snow,
            ruc_snow_closure=cfg.ruc_snow_closure,
            flag_sm_adj=cfg.flag_sm_adj, spp_lsm=cfg.spp_lsm,
            alb_sol=int(getattr(cfg, "alb_sol", 0)),
            pattern_spp_lsm=(self.spp_patterns.get("lsm")
                             if cfg.spp_lsm else None),
            field_sf=f.get("field_sf"))
        f["rainbl"][...] = 0.0
        self._pending_rainbl[...] = 0.0
        SurfacePrecipitationForcing.from_fields(f).clear()

    def _run_slab(self, atmosphere: Mapping[str, cp.ndarray],
                  cfg: RunConfig, itimestep: int) -> None:
        """Run WRF's five-layer thermal diffusion scheme, ``CASE (SLABSCHEME)``.

        module_surface_driver.F:2543-2583 in its order: CQS2 takes MAVAIL
        (so the 2 m moisture diagnostic sees the moisture availability the
        exchange coefficient FLQC already carries), then SLAB
        (:func:`woof.core.slab.launch_slab`, graded word for word against
        the byte-unmodified module), then SFCDIAGS, which compute() runs for
        every scheme in :data:`LAND_SURFACE_SFCDIAGS_SCHEMES` as soon as
        this returns.  WRF's ``radiation`` argument is ``ra_lw_physics > 0``
        (:1897-1917); with it false the scheme drops its own upward
        longwave from the energy budget.

        Not read, as in WRF: RAINBL.  The slab carries no soil water, and
        its moisture flux is the surface layer's FLQC times the saturation
        deficit at the ground temperature.  ``ifsnow`` is read here, by
        name, so the registry's consuming read is this file.
        """
        f = self.fields
        f["cqs2"] *= f["mavail"]
        params = self.slab_params
        if params is None or params.ifsnow != int(cfg.ifsnow):
            params = self.slab_params = SlabParameters.from_config(cfg)
        zs, dzs = params.device_geometry()
        launch_slab(f, t1=atmosphere["temperature"][0],
                    qv1=atmosphere["qv"][0], p1=atmosphere["pressure"][0],
                    dt=self.bldt_seconds, ifsnow=cfg.ifsnow,
                    radiation=int(self.ra_lw_physics) > 0, zs=zs, dzs=dzs)
        # module_surface_driver.F:2570 uses DTBL here, while the shared
        # ACHFX/ACLHF accumulators use atmospheric DT (:2571-2572).
        f["sfcevp"] += f["qfx"] * DTYPE(self.bldt_seconds)

    def _run_noahmp(self, atmosphere: Mapping[str, cp.ndarray],
                    cfg: RunConfig, itimestep: int) -> None:
        """Run Noah-MP through WRF's own ``noahmplsm`` driver contract.

        The RAINBL/SR handling is Noah's, because it is a property of woof's
        LSM seam rather than of a scheme: precipitation is accumulated through
        the named post-RK microphysics contract and consumed exactly once by
        the next due surface call.  Everything else -- the forcing
        marshalling, the water/sea-ice skips, the per-column parameter
        transfer and the write-back -- lives in
        :mod:`woof.core.noahmp_runtime` next to its source anchors.

        Every option knob is read off the configuration here, by name.  The
        physics registry publishes them and cites this file as their
        consuming read; a default buried in the runtime would make that
        citation false and the run's own receipt would not record which
        identity it used.
        """
        f = self.fields
        use_scheme_sr = microphysics_scheme_sr_available(self.mp_physics)
        f["sr"][...] = (self.microphysics.sr if use_scheme_sr else
                        (atmosphere["temperature"][0] <= DTYPE(273.15)))
        f["rainbl"] += self._pending_rainbl
        if cfg.sf_surf_irr_scheme == 2:
            self.apply_irrigation(cfg, cfg.dt)
        from woof.core.noah_fractional_seaice import active, before_lsm
        if active(cfg): before_lsm(f, itimestep)
        self.last_noahmp_census = noahmp_lsm_step(
            f, atmosphere,
            params=self.noahmp_params, geometry=self.noahmp_geometry,
            precipitation=SurfacePrecipitationForcing.from_fields(f),
            coszen=f["coszen"],
            dt=self.bldt_seconds, dx=cfg.dx,
            dzs=self.noahmp_soil_thickness_m, itimestep=itimestep,
            elapsed_seconds=float(self.state.elapsed_seconds),
            dveg=cfg.dveg, opt_run=cfg.opt_run, opt_crop=cfg.opt_crop,
            opt_irr=cfg.opt_irr, opt_tdrn=cfg.opt_tdrn,
            opt_soil=cfg.opt_soil,
            noahmp_snow_age=cfg.noahmp_snow_age,
            sf_urban_physics=int(getattr(cfg, "sf_urban_physics", 0)))
        if self.urban_coupler is not None:
            # noahmp_urban runs after noahmplsm (module_surface_driver.F:
            # 3184) and before RAINBL is consumed.
            self.urban_coupler.after_lsm(f, atmosphere, cfg,
                                         dt=self.bldt_seconds,
                                         itimestep=itimestep)
        from woof.core.noahmp_runoff_split import carrier_of as _runoff_carrier_of
        if _runoff_carrier_of(cfg)==5:
            from woof.core.noahmp_groundwater_slab import advance
            advance(f,self.noahmp_params,self.noahmp_soil_thickness_m,cfg.wtddt,self.bldt_seconds,itimestep)
        from woof.core.noah_fractional_seaice import prescribed, active, after_lsm
        if prescribed(cfg):
            f["sfcprs"][...] = DTYPE(.5)*(atmosphere["p_interface"][0]+atmosphere["p_interface"][1])
            f["sfctmp"][...] = atmosphere["temperature"][0]
            f["qv1"][...] = atmosphere["qv"][0]
            f["rib"][...] = f["br"]
            self._run_noah_seaice(cfg, use_scheme_sr,
                                  xice_threshold=self.noahmp_params.xice_threshold)
            if active(cfg): after_lsm(f)

        # The remaining knobs are read here so the registry's citation of
        # this file is true for every one of them, and so a future widening
        # is a change in this call rather than in a solver default.  The
        # ones validate_run_config still refuses outside their admitted
        # value get a second line here, at the seam that would consume
        # them.  The knobs in NOAHMP_OPTIONS_WITHOUT_CONSUMER are read and
        # then skipped: the run door admits them with one warning because
        # they reach no woof code at any value, so a raise here would be
        # a second door disagreeing with the first, after the run has
        # started and the first Noah-MP step has already been taken.
        for name, admitted in (
                ("opt_crs", cfg.opt_crs), ("opt_btr", cfg.opt_btr),
                ("opt_sfc", cfg.opt_sfc), ("opt_frz", cfg.opt_frz),
                ("opt_scf", cfg.opt_scf),
                ("opt_inf", cfg.opt_inf), ("opt_rad", cfg.opt_rad),
                ("opt_alb", cfg.opt_alb), ("opt_snf", cfg.opt_snf),
                ("opt_tbot", cfg.opt_tbot), ("opt_stc", cfg.opt_stc),
                ("opt_gla", cfg.opt_gla), ("opt_rsf", cfg.opt_rsf),
                ("opt_tksno", cfg.opt_tksno),
                ("opt_pedo", cfg.opt_pedo), ("opt_irrm", cfg.opt_irrm),
                ("opt_infdv", cfg.opt_infdv)):
            if name in NOAHMP_OPTIONS_WITHOUT_CONSUMER:
                continue
            if int(admitted) not in NOAHMP_OPTION_VALUES.get(
                    name, (int(NOAHMP_OPTION_IDENTITY[name]),)):
                raise ValueError(
                    f"{name}={admitted} reached the Noah-MP runner outside "
                    "its admitted identity")
        from woof.core.noahmp_soil_cadence import validate
        validate(cfg.soiltstep)
        from woof.core.noahmp_output import validate as validate_output_interval
        validate_output_interval(cfg.noahmp_acc_dt)
        f["rainbl"][...] = 0.0
        self._pending_rainbl[...] = 0.0
        SurfacePrecipitationForcing.from_fields(f).clear()

    def refresh_surface_diagnostics_after_analysis(
            self, state: DomainState) -> bool:
        """Rerun the FINAL 2 m provider after an analysis moved the column.

        WHY A DA CYCLE NEEDS THIS.  T2 and Q2 are not prognostic.  They are
        diagnosed once per surface call, from the lowest model level and the
        surface endpoint as they stood at that call.  An analysis that
        changes the lowest-level temperature or moisture therefore leaves
        the PUBLISHED 2 m fields describing the state before the analysis --
        and the next output frame carries them out as though they described
        the state after it.  The error is largest exactly where the analysis
        did the most work, which is the worst possible place for it.

        So the provider reruns HERE, between the analysis and the first
        output frame, and the provider that reruns is the one that owns the
        published value for THIS land-surface scheme: SFCDIAGS for slab
        and Noah (:data:`LAND_SURFACE_SFCDIAGS_SCHEMES`), and nothing for
        RUC or Noah-MP, whose own 2 m diagnostics are computed inside their
        LSM step and cannot be rerun without rerunning the LSM. Each scheme
        is resolved to its runner rather than
        as the selector value, so a scheme renumbering cannot silently
        redirect this at a different LSM.  Returns
        True when a value was republished and False when this configuration
        has no rerunnable provider, so a caller can say which happened
        rather than assume.

        NOT a physics step: no scheme is advanced, no accumulator moves, no
        model second passes.  It republishes a diagnostic from the state
        that is already there.
        """
        if not self.surface_enabled:
            return False
        # Dispatched on the driver's OWN resolved selector map rather than
        # on a RunConfig handed in, because the caller of this method is a
        # DA applier that has a state and no config, and because dispatching
        # on the resolved map is what every other seam in this class does.
        if self.scheme_dispatch["sf_surface_physics"] not in {
                PHYSICS_SLOT_DISPATCH["sf_surface_physics"][scheme]
                for scheme in LAND_SURFACE_SFCDIAGS_SCHEMES}:
            return False
        atmosphere = _prepare_atmosphere(state)
        # PSFC first, for the same reason the ordinary surface call
        # refreshes it first: the diagnostic divides by a density built
        # from it, and an analysis can move the pressure column.
        self.fields["psfc"][...] = atmosphere["p_interface"][0]
        self._refresh_surface_diagnostics(atmosphere)
        if self.urban_coupler is not None:
            # The urban overrides own the published value on city cells, so
            # they are part of the provider that reruns.
            self.urban_coupler.after_surface_diagnostics(
                self.fields, atmosphere, self._urban_cfg)
        surface_humidity.cap_land_q2(
            self.fields["q2"], atmosphere["qv"][0],
            self.fields["xland"], xp=cp)
        return True

    def _refresh_surface_diagnostics(self, atmosphere, *, native_q2=False) -> None:
        """Transcribe WRF v4.6.1 SFCDIAGS for the supported Noah path.

        Noah updates TSK/HFX/QFX/QSFC after SFCLAY has diagnosed T2/Q2/TH2.
        WRF therefore calls SFCDIAGS after the LSM and before the PBL driver
        (module_surface_driver.F:2983-3000; module_sf_sfcdiags.F:45-72).
        UA uses WRF's CHS-ratio branch. The default retains the standard
        non-HWRF flux inversion.

        Fast numerics and the established dry route retain one documented
        divergence, on the lower bound only. Strict moist-theta runs select
        the native unbounded diagnostic for word comparison.  WRF's flux
        inversion ``Q2 = QSFC - QFX/(RHO*CQS2)`` (module_sf_sfcdiags.F:56)
        carries no bound at all, while Noah's own surface value
        ``QSFC = Q1/(1-Q1)`` with ``Q1 = qv(k=1) + QFX/(RHO*CHS)``
        (module_sf_noahlsm.F:795,801) is likewise unbounded.  Under downward
        moisture flux over very cold snow -- the Antarctic-plateau regime,
        where the surface is radiatively colder than the air above it and
        frost deposits -- the correction exceeds the whole vapour content of
        the lowest model level and both go negative.  A mixing ratio cannot
        be negative, and every consumer of Q2 (relative humidity, dewpoint,
        vapour-pressure deficit) needs the log of a positive number, so the
        engine cannot simply publish WRF's arithmetic here.

        WRF authored the remedy itself and left it commented out at
        module_sf_noahdrv.F:1276-1282: "prevent diagnostic ground q (q1) ...
        as happens over snow cover where the cqs2 value also becomes
        irrelevant / by setting cqs2=chs in this situation the 2m q should
        become just qv(k=1)".  Setting ``CQS2 = CHS`` makes the two
        corrections cancel exactly, leaving ``Q2 = qv(k=1)``.  That is what
        this does, and only where the published value would otherwise leave
        the physical range -- so a column whose flux inversion is meaningful
        is bit-for-bit WRF's.  WRF's two OTHER surface-diagnostic
        implementations bound the same quantity for the same reason
        (module_sf_mynn.F:1148, module_sf_sfcdiags_ruclsm.F:125-127).
        """
        f = self.fields
        qv1 = atmosphere["qv"][0]
        if self.noah_ua_phys:
            t1=atmosphere["temperature"][0]
            if noah_sfcdiags.device_arrays(f["tsk"].shape,qv1,t1,f["tsk"]):
                noah_sfcdiags.refresh_ua(f,qv1,t1,rcp=c.RCP)
            else:
                qa=f["cqs2"]>=DTYPE(1.e-5);ta=f["chs2"]>=DTYPE(1.e-5)
                cq=cp.where(qa,f["cqs2"],DTYPE(1.));ch=cp.where(ta,f["chs2"],DTYPE(1.))
                f["q2"][...]=cp.where(qa,f["qsfc"]-f["chs"]/cq*(f["qsfc"]-qv1),f["qsfc"])
                f["t2"][...]=cp.where(ta,f["tsk"]-f["chs"]/ch*(f["tsk"]-t1),f["tsk"])
                f["th2"][...]=f["t2"]*cp.power(DTYPE(c.P0)/f["psfc"],DTYPE(c.RCP))
            return
        constants = dict(rd=DTYPE(c.RD), cp_air=DTYPE(c.CP), p0=DTYPE(c.P0),
                         rcp=DTYPE(c.RCP), active_floor=DTYPE(1.0e-5),
                         native_q2=native_q2)
        # One launch (woof.core.noah_sfcdiags), graded word for word against
        # WRF's SFCDIAGS by tests/test_noah_wrf461_parity.py and
        # tools/noah_wrf461_oracle/sfcdiags_sweep.py.  Q2 there is WRF's
        # flux inversion except where it is not a mixing ratio at all (the
        # bound above): a column whose surface endpoint is negative but whose
        # 2 m value lands inside the range keeps WRF's arithmetic, bit for
        # bit.  Any other carrier runs the same kernel on contiguous copies,
        # so there is one arithmetic: the CuPy expressions this replaced
        # called CUDA's powf for TH2, 2 ULP from WRF's on 6% of pressures.
        if noah_sfcdiags.device_arrays(
                f["tsk"].shape, f["psfc"], f["tsk"], f["cqs2"], f["chs2"],
                f["qsfc"], f["qfx"], f["hfx"], qv1,
                f["q2"], f["t2"], f["th2"]):
            noah_sfcdiags.refresh(f, qv1, **constants)
            return
        noah_sfcdiags.refresh_any(f, qv1, **constants)

    @_ad_seam('physics.PhysicsDriver._run_ysu')
    def _run_ysu(self, atmosphere: Mapping[str, cp.ndarray],
                 cfg: RunConfig) -> None:
        f = self.fields
        # WRF's topo_wind (woof.core.terrain_drag): bl_ysu.F90's
        # ctopo-present arm and the hill-top 10 m blend, which the kernel
        # writes beside the surface layer's U10/V10 and which then replaces
        # them, as WRF's YSU overwrites its intent(inout) u10/v10.  Passed
        # ONLY when topo_wind is on, so every other call is the historical
        # one.
        topo_kw = {}
        drag = self.terrain_drag
        if drag is not None and drag.topo_wind:
            topo_kw = {"topo": (drag.ctopo, drag.ctopo2),
                       "u10_out": cp.empty_like(f["u10"]),
                       "v10_out": cp.empty_like(f["v10"])}
        from woof.core import launch_observer as _lo, regional_speed as _rs
        ysu_out_kw = {}
        if (not WRF_EXACT
                and _rs.ysu_reuse_enabled()
                and _lo.OBSERVER is None
                and not physics_retains_ysu_output(cfg)
                and getattr(cfg, "shcu_physics", 0) != 3):
            reused_out = {}
            for name, shape, as_int in ysu_reused_output_plan(atmosphere["theta"].shape):
                buf = self.state.scratch(shape, f"ysu_out_{name}")
                reused_out[name] = buf.view(cp.int32) if as_int else buf
            ysu_out_kw = {"out": reused_out}
        out = launch_ysu(
            atmosphere["u"], atmosphere["v"], atmosphere["theta"],
            atmosphere["qv"], atmosphere["qc"], atmosphere["qi"],
            atmosphere["pressure"], atmosphere["p_interface"],
            atmosphere["exner"], atmosphere["dz"],
            psfc=atmosphere["p_interface"][0], znt=f["znt"], ust=f["ust"],
            hfx=f["hfx"], qfx=f["qfx"], wspd=f["wspd"], br=f["br"],
            # WRF's PBL driver binds YSU's PSIM/PSIH dummies to the FULL
            # similarity denominators ln(z/z0)-psi, not the raw integrated
            # psi corrections (module_pbl_driver.F:1228 ``PSIM=fm,
            # PSIH=fhh``); YSU reconstructs zol as br*fm^2/fh from them.
            psim=f["fm"], psih=f["fh"], xland=f["xland"],
            u10=f["u10"], v10=f["v10"], dt=self.bldt_seconds,
            rthraten=cp.ascontiguousarray(
                self.radiation_theta_forcing()),
            ysu_topdown_pblmix=cfg.ysu_topdown_pblmix,
            ysu_version=cfg.ysu_version,
            # BEP/BEM's drag, heat and TKE sources (bl_ysu.F90 flag_bep
            # arm).  Passed ONLY when an urban model produced them, so the
            # non-BEP call is the historical one.
            # bl_ysu.F90:1313 takes the urban fraction out of the surface
            # drag, so the fraction travels with the terms.
            **({} if self.urban is None or self.urban.pbl_terms is None
               else {"bep": self.urban.pbl_terms,
                     "frc_urb2d": f["frc_urb2d"]}),
            **topo_kw,
            **ysu_out_kw)
        if topo_kw:
            f["u10"][...] = topo_kw["u10_out"]
            f["v10"][...] = topo_kw["v10_out"]
        try:
            # The forensic set is exactly what the scheme CONSUMES and
            # another component PRODUCED: the surface-layer/LSM coupling
            # fields, and the first-layer geometry the heat solve's
            # surface source divides by.  ``dp1`` is materialized only on
            # the failing branch, inside the guard, so the healthy path
            # allocates nothing.
            validate_ysu_tendencies(
                out, status=self.state.scratch(
                    (1,), "physics_validation_status").view(cp.uint32),
                grid_id=cfg.grid_id,
                producer_inputs=_YsuProducerInputs(f, atmosphere))
        except FloatingPointError:
            self.ysu_nan_guard_fires += 1
            raise
        if getattr(cfg, "shcu_physics", 0) == 3:
            for name in ("wstar", "delta"):
                if name in out:
                    f["shcu_" + name][...] = out[name]
        f["pblh"][...] = out["hpbl"]
        f["kpbl"][...] = out["kpbl"]
        f["exch_h"][...] = out["exch_h"]
        f["exch_m"][...] = out["exch_m"]
        surface_owner = getattr(self.state, "_surface_fdda_owner", None)
        if surface_owner is not None and surface_owner.fasdas:
            surface_owner.update_qnorm(out["dqv"][0], atmosphere["qv"][0], cfg.dt)
        # GF's RTHBLTEN/RQVBLTEN lanes are retained inside the shared
        # coupling seam, so YSU gets them on exactly the same terms as
        # every other scheme in the PBL slot.
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        # All bldt=0 consumers are above.  Positive cadence preserves the
        # historical diagnostic retention byte-for-byte.
        if physics_retains_ysu_output(cfg):
            # Diagnostics retain their existing dict; its raw-rate entries
            # share the canonical carried buffers instead of a second copy.
            out.update(self.pbl_raw_rates)
            self.last_ysu = out
        else:
            self.last_ysu = None

    def _couple_scalar_pblmix(self, cfg: RunConfig,
                              atmosphere: Mapping[str, cp.ndarray]) -> None:
        """WRF's post-PBL ``diff4d`` for the scheme just run, if it mixes here.

        One owner for every PBL scheme the registry row
        ``scalar_diffusion_exchange`` declares: the row names the producer's
        EXCH_H field, the declared no-ops (no PBL, SASE) and the one scheme
        whose wrapper runs the solve itself (MYNN, for the mp=28 family its
        wrapper stages; any other microphysics' scalars are solved here on
        MYNN's EXCH_H).  WRF's diff4d replaces the scalar tendencies a
        scheme wrote for the same species (UW's ice number), so its rates
        overwrite those keys.  Called by each scheme arm after its own
        coupling and before ``materialize``.
        """
        from woof.config import scalar_pblmix_exchange
        tracer_mix = (cfg.tracer_opt == 2 or cfg.madwrf_opt == 2) and cfg.tracer_pblmix > 0
        if cfg.scalar_pblmix != 1 and not tracer_mix:
            return
        row = scalar_pblmix_exchange(cfg)
        if row is None or not row["writes_exch_h"]:
            return
        mixed = {}
        if (cfg.scalar_pblmix == 1
                and not (row["mixes_in_scheme"] and _mynn_wrapper_mixes_scalars(cfg))):
            mixed.update(self._scalar_pblmix_rates(
                cfg, atmosphere, self.fields[row["field"]]))
        if tracer_mix:
            from woof.core.passive_tracer_contract import TRACER_NAMES
            mixed.update(self._scalar_pblmix_rates(
                cfg, atmosphere, self.fields[row["field"]], species=tuple(name for name in TRACER_NAMES if getattr(self.state, name, None) is not None)))
        extra = dict(getattr(self.pbl_tendencies, "extra_scalars", None) or {})
        extra.update(mixed)
        self.pbl_tendencies.extra_scalars = extra

    def _scalar_pblmix_rates(self, cfg: RunConfig,
                             atmosphere: Mapping[str, cp.ndarray],
                             exch_h: cp.ndarray, *, species=None) -> dict[str, cp.ndarray]:
        """WRF ``scalar_pblmix``: ``diff4d`` on the PBL scheme's EXCH_H.

        module_pbl_driver.F:2251-2259 (v4.6.1) runs the same local scalar
        diffusion after any PBL scheme, on that scheme's heat diffusivity;
        it mixes the scheme's scalar members less the ones diff4d skips
        (:data:`woof.config.SCALAR_PBLMIX_SPECIES`: QNC, QNI, QNWFA and
        QNIFA under mp_physics = 28), and
        share/module_check_a_mundo.F:2477-2495 switches it on whenever the
        aerosol-aware scheme takes aerosol IC/BCs.  The solve is the one
        the MYNN arm already runs (woof.core.mynn_scalar_mix), and the
        rates couple through calculate_phy_tend exactly as MYNN's do.
        """
        from woof.config import scalar_pblmix_species
        from woof.core import arwen_plus
        if species is None and arwen_plus.on("ARWEN_PLUS_MYNN") and scalar_pblmix_species(cfg):
            # ARWEN_PLUS (experimental, opt-in): every species from one factored solve.
            from woof.core.arwen_plus_mynn import scalar_pblmix_rates
            return scalar_pblmix_rates(self.state, scalar_pblmix_species(cfg), atmosphere["dz"],
                                       atmosphere["rho"], exch_h, float(self.bldt_seconds),
                                       cfg.specified or cfg.nested)
        from woof.core.mynn_scalar_mix_gpu import scalar_pblmix_columns_cuda

        nz, ny, nx = exch_h.shape
        ncol = ny * nx
        flat = {name: atmosphere[name].reshape(nz, ncol)
                for name in ("dz", "rho")}
        diffusivity = exch_h.reshape(nz, ncol)
        chm = (self.state.c1h[:, None, None]
               * self.state.total_mu()[None]
               + self.state.c2h[:, None, None])
        if species is not None:
            from woof.core.tracer_pblmix import tracer_pblmix_rates
            raw = tracer_pblmix_rates(self.state, atmosphere["dz"],
                                     atmosphere["rho"], exch_h,
                                     self.bldt_seconds)
            extra = {name: chm * rate for name, rate in raw.items()}
            if cfg.specified or cfg.nested:
                for rate in extra.values():
                    _specified_mass_mask(rate)
            return extra
        piece = 32768
        extra: dict[str, cp.ndarray] = {}
        for name in (scalar_pblmix_species(cfg) if species is None else species):
            scalar = getattr(self.state, name, None)
            if scalar is None:
                raise ValueError(
                    f"scalar_pblmix=1 with mp_physics={cfg.mp_physics} needs "
                    f"the scalar field {name}, which this state does not carry")
            source = scalar.reshape(nz, ncol)
            rate = cp.empty((nz, ny, nx), dtype=DTYPE)
            rate_flat = rate.reshape(nz, ncol)
            for lo in range(0, ncol, piece):
                hi = min(lo + piece, ncol)
                _, chunk = scalar_pblmix_columns_cuda(
                    source[:, lo:hi].T, flat["dz"][:, lo:hi].T,
                    flat["rho"][:, lo:hi].T, diffusivity[:, lo:hi].T,
                    DTYPE(self.bldt_seconds))
                rate_flat[:, lo:hi] = chunk.T
            coupled = chm * rate
            if cfg.specified or cfg.nested:
                _specified_mass_mask(coupled)
            extra[name] = coupled
        return extra

    def _run_mynn_pbl(self, atmosphere: Mapping[str, cp.ndarray],
                      cfg: RunConfig) -> None:
        """Run the MYNN EDMF PBL through WRF's own wrapper contract.

        The call cadence, mass coupling and A-grid-to-C-grid interpolation are
        YSU's, because they are properties of WRF's PBL seam rather than of a
        scheme: ``calculate_phy_tend`` multiplies the same way and
        ``phy_bl_ten`` interpolates the same way whichever driver filled
        RUBLTEN.  What is MYNN's -- the specific-humidity conversions, the
        ``initflag`` selection, and the ten carried 3-D state arrays -- lives
        in :mod:`woof.core.mynn_pbl_runtime` next to its source anchors.
        """
        f = self.fields
        itimestep = domain_itimestep(self.state, cfg.dt)
        # Every MYNN identity knob is read off the configuration here, by
        # name, rather than inherited from a default further down.  The
        # physics registry publishes these as knobs and cites this file as
        # their consuming read; a default buried in the solver would make
        # that citation false, and the run's own receipt would not record
        # which identity it used.
        # Stage B (W4 full admission): under an ACTIVE mixscalars key the
        # runtime stages the qn family into the driver.  Active means the
        # microphysics carries the whole family (config.mynn_mixscalars_active:
        # MYNN_QN_FAMILY_SCHEMES).  With a scheme that carries no number
        # species the key is inert exactly as WRF's flag-gated solves are,
        # nothing is staged and the driver runs its key-0 path; a scheme
        # WRF would mix in part never reaches here (the validator refuses
        # it by name, config.MYNN_QN_FLAG_SPECIES).  The validator pins
        # bldt=0 for the active case, so the attribute reads cannot miss.
        qn_scalars = None
        mixing_qn = mynn_mixscalars_active(cfg) or (
            cfg.scalar_pblmix == 1 and _mynn_wrapper_mixes_scalars(cfg))
        if mixing_qn:
            qn_scalars = {name: getattr(self.state, name)
                          for name in ("nc", "ni", "nwfa", "nifa")
                          if hasattr(self.state, name)}
        if getattr(cfg, "pbl3d_opt", 0):
            from woof.core.pbl3d import before_pbl
            before_pbl(self, atmosphere, cfg, itimestep)
        column_chunk = getattr(self.state, "_mynn_rank_column_chunk", None)
        if column_chunk is None and getattr(self.state, "_tile_buffer", False):
            column_chunk = resolve_mynn_tile_column_chunk(int(cfg.nz), walking=True)
        out = mynn_pbl_step(
            atmosphere, f, w=self.state.w, dx=self.cell_spacing(cfg),
            delt=self.bldt_seconds, itimestep=itimestep,
            mp_physics=cfg.mp_physics,
            qn_scalars=qn_scalars,
            # The wrapper solves diff4d only for the mp=28 family it stages;
            # any other scheme's scalars take the post-PBL arm below.
            scalar_pblmix=(cfg.scalar_pblmix
                           if _mynn_wrapper_mixes_scalars(cfg) else 0),
            spp_pbl=cfg.spp_pbl,
            pattern_spp_pbl=(self.spp_patterns.get("pbl")
                             if cfg.spp_pbl else None),
            # The domain state is what makes MYNN's working set a set of
            # priced scratch slots instead of ~46 kB of pool churn per
            # column per step; see woof/core/mynn_pbl_scratch.py.
            state=self.state,
            # Resident ranks bind their admitted width once. Reused streamed
            # buffers keep their smaller workspace; other states use the
            # run's resident policy.
            column_chunk=column_chunk,
            closure=cfg.bl_mynn_closure,
            bl_mynn_cloudpdf=cfg.bl_mynn_cloudpdf,
            bl_mynn_mixlength=cfg.bl_mynn_mixlength,
            bl_mynn_edmf=cfg.bl_mynn_edmf,
            bl_mynn_edmf_mom=cfg.bl_mynn_edmf_mom,
            bl_mynn_edmf_tke=cfg.bl_mynn_edmf_tke,
            bl_mynn_mixscalars=mynn_mixscalars_driver_value(cfg),
            bl_mynn_cloudmix=cfg.bl_mynn_cloudmix,
            bl_mynn_mixqt=cfg.bl_mynn_mixqt,
            bl_mynn_output=cfg.bl_mynn_output,
            bl_mynn_tkeadvect=cfg.bl_mynn_tkeadvect,
            icloud_bl=cfg.icloud_bl,
            **({"tke_budget": cfg.tke_budget} if cfg.tke_budget else {}),
            **({"cycling": True} if cfg.cycling else {}),
            # Upstream MYNN v6.1 fixes (woof/core/mynn_pbl_v61.py; correct-
            # mode MY1, on by default), passed only where they run (the
            # wrf_461 generation), so the other generations' options and an
            # exact run's are unchanged.
            **({"mynn_fixes_v61": True} if _mynn_v61_pbl(cfg) else {}),
            # Correct-mode ML1 (woof/correct_mode.py), passed only when on
            # and read (the wrf_461 and gsd_41 length kernels), so an exact
            # run's options are unchanged.
            **({"mynn_boulac_down_sign": True}
               if (cfg.mynn_boulac_down_sign
                   and cfg.bl_mynn_version in ("wrf_461", "gsd_41")) else {}),
            # Correct-mode MY2 (woof/correct_mode.py), passed only when on
            # and read: the gsd_41 transport kernels and the wrf_471/wrf_480
            # mixing-ratio conversion.  wrf_461 closes its column as it is.
            **({"mynn_column_mass": True}
               if (cfg.mynn_column_mass
                   and cfg.bl_mynn_version in ("gsd_41", "wrf_471", "wrf_480")) else {}),
            # Correct-mode MY3 (woof/correct_mode.py), passed only when on
            # and read: the wrf_461/gsd_41 tendency kernel (wrf_471 and
            # wrf_480 are correct_mode.KEY_UNREAD).
            **({"mynn_fill_heat_once": True}
               if (cfg.mynn_fill_heat_once
                   and cfg.bl_mynn_version in ("wrf_461", "gsd_41")) else {}),
            # Passed only off their defaults, so a wrf_461 run hands the
            # driver exactly the options it was handed before the selector.
            **({"bl_mynn_version": cfg.bl_mynn_version,
                "bl_mynn_gsd41_unsquared_qtke":
                    cfg.bl_mynn_gsd41_unsquared_qtke,
                "bl_mynn_cloud_tendency_form": cfg.bl_mynn_cloud_tendency_form}
               if cfg.bl_mynn_version != "wrf_461" else {}))
        validate_mynn_tendencies(out)
        if self.wind_farm is not None:
            self.wind_farm.apply_mynn(atmosphere, f, out, step_seconds=self.bldt_seconds)
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        if mixing_qn:
            # WRF couples RQN*BLTEN through the same calculate_phy_tend
            # multiply and add_a2a bounds as every other A-grid scalar
            # rate (module_physics_addtendc.F).  Held as plain-attribute
            # extras -- see PhysicsTendencies.scalar_for.
            chm = (self.state.c1h[:, None, None]
                   * self.state.total_mu()[None]
                   + self.state.c2h[:, None, None])
            extra: dict[str, cp.ndarray] = {}
            # The family solve ran for all four; only the species a
            # selected key names are coupled (config.MYNN_QN_MIX_KEYS).
            # The rest keep WRF's skipped-solve zero by being absent:
            # scalar_for returns None and no tendency is added.
            # scalar_pblmix (exclusive with every key) diffuses all four.
            coupled_species = (mynn_mixed_number_species(cfg)
                               if mynn_mixscalars_active(cfg)
                               else ("nc", "ni", "nwfa", "nifa"))
            for state_name, out_name in (
                    ("nc", "dnc"), ("ni", "dni"),
                    ("nwfa", "dnwfa"), ("nifa", "dnifa")):
                if state_name not in coupled_species:
                    continue
                coupled = chm * out[out_name]
                if cfg.specified or cfg.nested:
                    _specified_mass_mask(coupled)
                extra[state_name] = coupled
            self.pbl_tendencies.extra_scalars = extra
        # Any other microphysics' scalars: the shared post-PBL diff4d on the
        # EXCH_H MYNN just wrote (a no-op for mp=28 and without the key).
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        # MYNN has no counterpart to YSU's positive-cadence raw-output
        # retention: every consumer of its rates is the coupling above, and
        # its diagnostics already persist in ``fields``.
        self.last_ysu = None

    def _run_shinhong(self, atmosphere: Mapping[str, cp.ndarray],
                      cfg: RunConfig) -> None:
        """Run the Shin-Hong scale-aware PBL (bl_pbl_physics=11).

        The call cadence, the surface-layer coupling set, the mass
        coupling and the A-grid-to-C-grid interpolation are all YSU's,
        because they are properties of WRF's PBL seam rather than of a
        scheme (the _run_mynn_pbl rationale).  What is Shin-Hong's --
        the partition functions, the prescribed-profile nonlocal
        transport, the TKE diagnostic chain -- lives in
        :mod:`woof.core.shinhong` next to its source anchors.

        Scheme-specific bindings, each with its source of truth:

        * ``psim``/``psih`` receive the FULL similarity denominators
          ``fm``/``fh`` exactly as YSU's seam does: the scheme
          reconstructs zol as ``br*fm^2/fh`` from them
          (module_bl_shinhong.F:751-780, transcribed at
          woof/verify/shinhong_ref.py:735-737), the same construction
          WRF's PBL driver feeds both YSU-family wrappers.
        * ``corf`` is ``state.f``, the per-column Coriolis parameter
          2*Omega*sin(lat) at mass points -- the SAME field the
          dycore's Coriolis+curvature kernel consumes
          (woof/core/dycore.py add_coriolis_curvature; filled by
          DomainState.set_map_coriolis, zeros on idealized runs).  The
          scheme reads it only through ``f = max(corf, eps1)``
          (module_bl_shinhong.F:2001, kernel :453), so the idealized
          zero lands on WRF's own eps1 floor.
        * ``tke`` is ``state.e_sgs``, the scheme's own published SGS
          TKE fed back as next step's ``tke_in`` -- and after the
          launch the validated ``out["tke"]`` is written back to
          ``state.e_sgs``, which is the field the D1 gray-zone
          instrument scores and the restart stream carries.
        * ``tke_diag=1`` always: the dispatch-row note documents why
          the WRF namelist knob is not imported (the chain is a
          passenger diagnostic; tendencies never read it).
        * ``dx``/``dy`` are the run's own spacings -- the whole point
          of the scheme is that the answer moves with sqrt(dx*dy), so
          each nest launches with its own pair.
        * No ``exch_m``: the WRF wrapper publishes a heat exchange
          coefficient only (EXCH_H); the driver's exch_m field keeps
          its allocated zeros rather than inheriting another scheme's.
        """
        f = self.fields
        # ENTRY CONTRACT (the upstream half of task #206): WRF runs this
        # scheme only on TKE the shinhonginit floor (epsq2l/2) and the
        # chain's own amax1 floors guarantee, and entry TKE at or below
        # zero -- or non-finite -- is the ONE input class that reproduces
        # the "non-finite tke tendency" crash signature (mixlen's
        # el0 = alph*szq*0.5/sq goes 0/0 when sqrt(q2) integrates to
        # zero; the NaN walks el -> disel -> prodq2's q2 into the
        # published passenger pair while every tendency stays finite).
        # MEASURED the other direction (work/probe_shinhong_big_ensemble
        # .py, 2026-08-16): 24,000 adversarial columns with entry TKE at
        # or above the floor produced ZERO tke-confined non-finites.
        # The engine's own writers keep the invariant (state.py cold
        # start, the validated writeback below), but this seam used to
        # trust ANY writer -- a hand-carried restart, an analysis state,
        # an external tool, a bit flip on a no-ECC card -- so the floor
        # is re-asserted here, in place, upstream of the output guard.
        # min() is the identity fast path: one scalar readback beside
        # the validation readback this call already pays, and a healthy
        # run's trajectory is bit-identical.  NaN fails the >= compare,
        # so corruption lands in the heal branch too.
        e_sgs = self.state.e_sgs
        # The floor in the CARRIER'S dtype: the module literal is a
        # Python float and float32(0.005) sits just below it, so a
        # float64 compare would flag every legal cold-start value.
        entry_floor = DTYPE(SHINHONG_TKE_FLOOR)
        entry_min = float(e_sgs.min())
        if not (math.isfinite(entry_min)
                and entry_min >= float(entry_floor)):
            xp = cp.get_array_module(e_sgs)
            good = xp.isfinite(e_sgs) & (e_sgs >= entry_floor)
            healed = int(e_sgs.size) - int(good.sum())
            e_sgs[...] = xp.where(good, e_sgs, entry_floor)
            if not self._shinhong_entry_advisory:
                self._shinhong_entry_advisory = True
                print(
                    "shin-hong: the SGS TKE carrier (state.e_sgs) arrived "
                    f"at the PBL seam with {healed} entry value(s) below "
                    "WRF's shinhonginit cold-start floor (epsq2l/2 = "
                    f"{SHINHONG_TKE_FLOOR}) or non-finite; healed to the "
                    "floor in place and continuing.  The scheme's own "
                    "writers keep this invariant, so a value outside it "
                    "came from another writer (a carried-in state, an "
                    "analysis, memory corruption).  Entry TKE at or below "
                    "zero is the one input class that reproduces the "
                    "'non-finite tke tendency' failure.  Said once per "
                    "run; the heal applies whenever needed.",
                    file=sys.stderr)
        # WRF's topo_wind (woof.core.terrain_drag): module_pbl_driver.F
        # hands Shin-Hong CTOPO/CTOPO2 as it hands YSU, and the scheme reads
        # both -- the surface-drag diagonal (module_bl_shinhong.F:1387) and
        # the hill-top 10 m blend (:1472-1473), which then replaces the
        # surface layer's U10/V10 as WRF's intent(inout) u10/v10 does.
        # Passed ONLY when topo_wind is on, so every other call is arm A.
        drag = self.terrain_drag
        if getattr(cfg, "shinhong_version", "wrf_461") == "wrf_480":
            self._run_shinhong_480(atmosphere, cfg, e_sgs, drag)
            return
        topo_kw = {}
        if drag is not None and drag.topo_wind:
            topo_kw = {"topo": (drag.ctopo, drag.ctopo2),
                       "u10_out": cp.empty_like(f["u10"]),
                       "v10_out": cp.empty_like(f["v10"])}
        out = launch_shinhong(
            atmosphere["u"], atmosphere["v"], atmosphere["theta"],
            atmosphere["qv"], atmosphere["qc"], atmosphere["qi"],
            atmosphere["pressure"], atmosphere["p_interface"],
            atmosphere["exner"], atmosphere["dz"],
            e_sgs,
            psfc=atmosphere["p_interface"][0], znt=f["znt"], ust=f["ust"],
            hfx=f["hfx"], qfx=f["qfx"], wspd=f["wspd"], br=f["br"],
            psim=f["fm"], psih=f["fh"], xland=f["xland"],
            u10=f["u10"], v10=f["v10"], corf=self.state.f,
            dt=self.bldt_seconds, dx=cfg.dx, dy=cfg.dy, tke_diag=1,
            **topo_kw)
        if topo_kw:
            f["u10"][...] = topo_kw["u10_out"]
            f["v10"][...] = topo_kw["v10_out"]
        # Validation policy (task #206): one batched device kernel over
        # every floating-point output through the shared status scratch
        # word, and the DISPOSITION depends on which outputs are bad.  A
        # non-finite in anything a tendency or a consumer reads
        # (du/dv/dtheta/dqv/dqc/dqi/exch_h, hpbl/wstar/delta) is fatal
        # exactly as it always was, first-invalid ordering preserved.  A
        # non-finite CONFINED to the passenger pair (tke, el) is the
        # transcribed chain's own documented hazard -- WRF's arithmetic
        # divides by quantities that legitimately reach zero there, WRF's
        # default never computes the chain, and the tendencies beside it
        # are finite -- so it is repaired to the chain's own floor and
        # said out loud rather than killing a run whose physics is
        # intact.  This is what crashed the composed
        # Thompson/Shin-Hong/MM5/Noah/RRTMG-legacy suite on a bare 12 km
        # GFS case while an unmodified WRF ran the same initial state to
        # completion: the chain went non-finite in tke alone, and the old
        # policy raised over a diagnostic no tendency reads.
        invalid = invalid_shinhong_outputs(
            out, self.state.scratch(
                (1,), "physics_validation_status").view(cp.uint32))
        fatal = [name for name in invalid
                 if name not in SHINHONG_PASSENGER_OUTPUTS]
        if fatal:
            raise FloatingPointError(
                f"Shin-Hong returned non-finite {fatal[0]} tendency")
        if invalid:
            repaired = repair_shinhong_passenger_outputs(out)
            if not self._shinhong_passenger_advisory:
                self._shinhong_passenger_advisory = True
                described = ", ".join(
                    f"{name} ({count} value(s))"
                    for name, count in sorted(repaired.items()))
                print(
                    "shin-hong: the SGS TKE diagnostic chain returned "
                    f"non-finite passenger values ({described}); repaired "
                    "to the chain's own floor and continuing.  Every "
                    "tendency this step consumed is finite; the chain is "
                    "a diagnostic WRF's default never computes, and its "
                    "transcribed arithmetic divides by quantities that "
                    "legitimately reach zero.  Said once per run; the "
                    "repair applies whenever needed.",
                    file=sys.stderr)
        self._publish_shinhong(cfg, out, atmosphere)

    def _run_shinhong_480(self, atmosphere: Mapping[str, cp.ndarray],
                          cfg: RunConfig, e_sgs: cp.ndarray, drag) -> None:
        """WRF 4.8.0 Shin-Hong (physics_mmm bl_shinhong.F90).

        The seam is the 4.6.1 generation's (_run_shinhong) with WRF 4.8.0's
        call (module_pbl_driver.F:1328-1365): ``dx`` is dx2d (= dx), the
        three namelist logicals ride in, RTHRATEN is passed (read only by
        shinhong_scu_mixing), and the scheme's intent(inout) u10/v10 --
        the topo_wind blend, the identity when it is off -- and EXCH_M are
        written back.  The TKE chain always runs in 4.8.0.
        """
        f = self.fields
        topo = None
        if drag is not None and drag.topo_wind:
            topo = (drag.ctopo, drag.ctopo2)
        out = launch_shinhong_480(
            atmosphere["u"], atmosphere["v"], atmosphere["theta"],
            atmosphere["qv"], atmosphere["qc"], atmosphere["qi"],
            atmosphere["pressure"], atmosphere["p_interface"],
            atmosphere["exner"], atmosphere["dz"],
            e_sgs,
            rthraten=(cp.ascontiguousarray(self.radiation_theta_forcing())
                      if cfg.shinhong_scu_mixing else None),
            psfc=atmosphere["p_interface"][0], znt=f["znt"], ust=f["ust"],
            hfx=f["hfx"], qfx=f["qfx"], wspd=f["wspd"], br=f["br"],
            psim=f["fm"], psih=f["fh"], xland=f["xland"],
            u10=f["u10"], v10=f["v10"], corf=self.state.f,
            dt=self.bldt_seconds, dx=cfg.dx,
            nonlocal_flux=cfg.shinhong_nonlocal_flux,
            scu_mixing=cfg.shinhong_scu_mixing,
            ke_dissipation=cfg.shinhong_ke_dissipation,
            topo=topo)
        invalid = invalid_shinhong480_outputs(
            out, self.state.scratch(
                (1,), "physics_validation_status").view(cp.uint32))
        fatal = [name for name in invalid
                 if name not in SHINHONG_PASSENGER_OUTPUTS]
        if fatal:
            raise FloatingPointError(
                f"Shin-Hong returned non-finite {fatal[0]} tendency")
        if invalid:
            repaired = repair_shinhong_passenger_outputs(out)
            if not self._shinhong_passenger_advisory:
                self._shinhong_passenger_advisory = True
                described = ", ".join(
                    f"{name} ({count} value(s))"
                    for name, count in sorted(repaired.items()))
                print(
                    "shin-hong: the SGS TKE chain returned non-finite "
                    f"values ({described}); repaired to the chain's own "
                    "floor and continuing.  Every tendency this step "
                    "consumed is finite.  Said once per run.",
                    file=sys.stderr)
        f["u10"][...] = out["u10"]
        f["v10"][...] = out["v10"]
        if "exch_m" in f:
            f["exch_m"][...] = out["exch_m"]
        self._publish_shinhong(cfg, out, atmosphere)

    def _publish_shinhong(self, cfg: RunConfig, out, atmosphere) -> None:
        """The outputs both Shin-Hong generations hand the rest of the step."""
        f = self.fields
        if getattr(cfg, "shcu_physics", 0) == 3:
            for name in ("wstar", "delta"):
                if name in out:
                    f["shcu_" + name][...] = out[name]
        f["pblh"][...] = out["hpbl"]
        f["kpbl"][...] = out["kpbl"]
        f["exch_h"][...] = out["exch_h"]
        # The scheme's own subgrid energy, written back in place so the
        # restart alias and every diagnostic reader see the same array.
        self.state.e_sgs[...] = out["tke"]
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        # No counterpart to YSU's positive-cadence raw-output retention
        # (the _run_mynn_pbl rationale): every consumer of the rates is
        # the coupling above, and the diagnostics persist in ``fields``
        # and ``state.e_sgs``.
        self.last_ysu = None

    def _run_satmedmf(self, atmosphere: Mapping[str, cp.ndarray], cfg: RunConfig) -> None:
        """Run the CCPP column with a generic scalar TKE carrier."""
        from woof.core import launch_observer
        from woof.core.satmedmf import run_physics_fused,run_physics_packed
        from woof.core.moist import extra_moist_species
        from woof.core.passive_tracer_contract import TRACER_NAMES
        state=self.state; f=self.fields; shape=state.p.shape
        # DT is dtbl, the PBL cadence, as every other PBL here (bldt=0
        # makes it cfg.dt, so that path is unchanged word for word).
        dtbl=float(self.bldt_seconds)
        scalar_names=tuple(name for name in extra_moist_species(state) if name not in ("qv","qc","qr","qi","tke_edmf") + TRACER_NAMES)
        # One fused launch a chunk; with a launch observer attached, the
        # packed route (the same words) so the observer sees the packed
        # column launch it captures (woof.core.satmedmf.run_physics_packed).
        run=run_physics_packed if launch_observer.OBSERVER is not None else run_physics_fused
        rates=run(atmosphere,f,state,cfg,
                  shortwave=self.rthratensw,longwave=self.rthratenlw,
                  dt=dtbl,scalar_names=scalar_names)
        self.pbl_tendencies=self._couple_pbl_slot(cfg,rates,atmosphere=atmosphere)
        chm=state.c1h[:,None,None]*state.total_mu()[None]+state.c2h[:,None,None]
        rain=chm*rates["dqr"];energy=chm*rates["dtke_edmf"]
        if cfg.specified or cfg.nested:
            _specified_mass_mask(rain);_specified_mass_mask(energy)
        self.pbl_tendencies.rqr=rain
        extra={"tke_edmf":energy}
        for name in scalar_names:
            tendency=chm*rates["d_"+name]
            if cfg.specified or cfg.nested:_specified_mass_mask(tendency)
            extra[name]=tendency
        self.pbl_tendencies.extra_scalars=extra
        if cfg.tracer_opt == 2 or cfg.madwrf_opt == 2:
            self._couple_scalar_pblmix(cfg, atmosphere)
        self.pbl_tendencies.materialize(_pbl_optional_tendency_components(cfg))
        self.last_ysu=None
    def _run_gfs_pbl(self, atmosphere: Mapping[str, cp.ndarray],
                     cfg: RunConfig) -> None:
        """Run the GFS nonlocal PBL (bl_pbl_physics=3).

        WRF v4.6.1 BL_GFS (woof/core/gfs_pbl.py).  Like MYJ and UW it does
        its own implicit diffusion and returns finished tendencies; what is
        left here is WRF's binding of the call (module_pbl_driver.F:
        1406-1424) and the PBL slot's mass coupling.

        Bindings, each with its source of truth:

        * ``P3D``/``PSFC`` are the hydrostatic ``p_hyd`` and ``p8w(kms)``
          (module_pbl_driver.F:1034), ``T3D``/``PI3D`` phy_prep's t_phy and
          pi_phy -- the atmosphere mapping's ``pressure``,
          ``p_interface[0]``, ``temperature`` and ``exner``.
        * ``Z`` is phy_prep's mass-level height above sea level,
          ``0.5*(z_at_w(k)+z_at_w(k+1))``, and ``DZ8W`` the layer depth;
          BL_GFS builds its geopotentials from differences of Z.
        * ``PSIM``/``PSIH``/``GZ1OZ0``/``BR``/``WSPD`` are the surface
          layer's own words (the raw stability corrections, NOT YSU's fm/fh
          binding), and ``DT`` is DTBL.
        * ``UST`` and ``WSPD`` are written back: the wrapper's INOUT words,
          ``sqrt(stress)`` and the first-level speed plus 1e-9
          (module_bl_gfs.F:463-466), which the next surface-layer call reads.
        * ``P_QI``: cloud ice joins the tracer solve exactly when the
          microphysics carries it; RQIBLTEN is otherwise the driver's zero.
        """
        from woof.config import validate_gfs_pbl_config
        validate_gfs_pbl_config(cfg)
        from woof.core.gfs_pbl import (gfs_pbl_step, mass_level_heights,
                                        validate_gfs_pbl_outputs)
        f = self.fields
        state = self.state
        z = state.scratch(atmosphere["dz"].shape, "gfs_pbl_z")
        mass_level_heights(atmosphere["z_interface"], z)
        columns = {
            "u": atmosphere["u"], "v": atmosphere["v"],
            "t": atmosphere["temperature"], "qv": atmosphere["qv"],
            "qc": atmosphere["qc"], "qi": atmosphere["qi"],
            "p": atmosphere["pressure"], "exner": atmosphere["exner"],
            "dz": atmosphere["dz"], "z": z,
        }
        surface = {
            "psfc": cp.ascontiguousarray(atmosphere["p_interface"][0]),
            "psim": f["psim"], "psih": f["psih"], "hfx": f["hfx"],
            "qfx": f["qfx"], "gz1oz0": f["gz1oz0"], "br": f["br"],
            "wspd": f["wspd"],
        }
        out = gfs_pbl_step(columns, surface, dt=float(self.bldt_seconds),
                           flqi=getattr(state, "qi", None) is not None,
                           rho=(cp.ascontiguousarray(atmosphere["rho"])
                                if pbl_budget.column_water_in_kernel(cfg) else None))
        invalid = validate_gfs_pbl_outputs(out)
        if invalid is not None:
            raise FloatingPointError(
                f"the GFS PBL returned non-finite {invalid}")
        f["pblh"][...] = out["pblh"]
        f["kpbl"][...] = out["kpbl"]
        f["ust"][...] = out["ust"]
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        self.last_ysu = None


    def _run_boulac(self, atmosphere: Mapping[str, cp.ndarray],
                    cfg: RunConfig) -> None:
        """Run the Bougeault-Lacarrere TKE PBL (bl_pbl_physics=8).

        The scheme is WRF v4.6.1's BOULAC (woof/core/boulac.py), graded
        word for word against that module's object.  Like MYJ it does its
        own implicit diffusion and returns finished tendencies, so what is
        left here is WRF's binding of the call (module_pbl_driver.F:1909-
        1931) and the PBL slot's mass coupling.

        Bindings, each with its source of truth:

        * ``DZ8W``/``TH_PHY``/``U_PHY``/``V_PHY``/``QV_CURR``/``QC_CURR``
          are phy_prep's (the shared atmosphere); ``RHO`` is phy_prep's
          ``1./alt*(1.+qv)`` IN THAT ORDER (module_big_step_utilities_em.F:
          4856), the UW binding, because BouLac reads it in every face
          density and every implicit row.
        * ``HFX``/``QFX``/``UST`` are the surface layer's (with the LSM's
          and, under BEP, the urban coupling's updates); ``CP``/``G`` are
          WRF's ``cp = 7*r_d/2`` and ``g``.
        * ``DT`` is the model step, as WRF passes ``DT=dt`` (:1914),
          including when ``bldt`` schedules calls less often.
        * ``FLAG_BEP``/``FRC_URB2D`` and the ``*_BEP`` terms: under
          sf_urban_physics 2/3 the urban handoff (``self.urban.pbl_terms``)
          enters BouLac's own column (:261-284, :372-382) and ``DLG_BEP`` is
          written back there, as WRF writes it.
        * ``KPBL``: BouLac has no KPBL argument and WRF leaves the field at
          its zero allocation, which Grell-Freitas and the GSL drag then
          read as a one-based column index.  DECLARED DIVERGENCE: the port
          diagnoses KPBL from BouLac's own PBLH with the shared helper the
          SASE closure uses (woof.core.terrain_drag.pbl_top_from_height),
          so those readers see this scheme's boundary-layer top.
        """
        from woof.core.boulac import launch_boulac
        from woof.core.physics_inventory import (
            BOULAC_COLUMN_OUTPUTS, BOULAC_FLUX_FIELDS)
        from woof.core.terrain_drag import pbl_top_from_height
        f = self.fields
        state = self.state
        qv = atmosphere["qv"]
        alt = getattr(state, "alt", None)
        rho = atmosphere["rho"]
        if alt is not None:
            rho = state.scratch(qv.shape, "boulac_rho")
            moist = state.scratch(qv.shape, "boulac_moist")
            cp.divide(DTYPE(1.0), alt, out=rho)
            cp.add(DTYPE(1.0), qv, out=moist)
            cp.multiply(rho, moist, out=rho)
        columns = {"dz": atmosphere["dz"], "u": atmosphere["u"],
                   "v": atmosphere["v"], "th": atmosphere["theta"],
                   "rho": rho, "qv": qv, "qc": atmosphere["qc"]}
        surface = {"hfx": f["hfx"], "qfx": f["qfx"], "ust": f["ust"]}
        urban = {} if self.urban is None or self.urban.pbl_terms is None \
            else {"bep": self.urban.pbl_terms, "frc_urb2d": f["frc_urb2d"]}
        outputs = {
            name: (f[name] if name in ("el_pbl", "exch_h", "exch_m")
                   else state.scratch(qv.shape, "boulac_" + name))
            for name in BOULAC_COLUMN_OUTPUTS}
        outputs.update({name: f[field] for name, field in BOULAC_FLUX_FIELDS.items()})
        outputs["pblh"] = f["pblh"]
        out = launch_boulac(
            columns, surface, f["tke_pbl"], dt=float(cfg.dt),
            cp_air=float(c.CP), g=float(c.G), outputs=outputs, **urban,
            # Correct-mode ML1 (woof/correct_mode.py), passed only when on,
            # so an exact run's call is unchanged.
            **({"down_sign": True} if cfg.pbl_boulac_down_sign else {}),
            **({"column_heat": True} if pbl_budget.boulac_heat_applies(cfg) else {}))
        f["kpbl"][...] = pbl_top_from_height(atmosphere["dz"], f["pblh"])
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        self.last_ysu = None


    def _run_mrf(self, atmosphere: Mapping[str, cp.ndarray],
                 cfg: RunConfig) -> None:
        """Run the MRF PBL (bl_pbl_physics=99), WRF v4.6.1 module_bl_mrf.F.

        WRF's binding of the call (module_pbl_driver.F:1352-1382), each
        with its source of truth:

        * ``T3D`` is ``t_phy`` and ``PI3D`` ``pi_phy`` (the EOS-pressure
          temperature and Exner function); ``P3D`` is the HYDROSTATIC
          ``p_hyd`` and ``PSFC`` its lowest interface ``p_hyd_w``
          (module_first_rk_step_part1.F:1131, module_pbl_driver.F:1035);
        * ``Z`` is phy_prep's mass-level height ``0.5*(z_at_w(k) +
          z_at_w(k+1))`` (module_big_step_utilities_em.F:4893) and ``DZ8W``
          its layer depth;
        * ``PSIM``/``PSIH`` are the surface layer's RAW stability
          corrections (``PSIM=psim``), not the fm/fh denominators YSU is
          bound to; MRF forms GZ1OZ0-PSIM itself;
        * ``DT`` is ``dtbl``; ``FLAG_QI`` is WRF's F_QI, true where the
          moist package carries QI (``PBL_RQI_MICROPHYSICS``);
        * ``UST`` is INOUT: MRF recomputes it from WSPD and floors it at
          0.1 m/s over land (module_bl_mrf.F:774-781), and the surface
          layer reads that value back on the next step;
        * ``KPBL`` is published BOTTOM-UP, the one declared divergence
          (kernels/mrf.cu header): WRF stores MRF's top-down KPBL0;
        * ``REGIME``/``ZOL`` are INOUT and never written by MRF, so the
          surface layer's words stand; ``EXCH_H`` is not an MRF output and
          is left as it is, as WRF leaves it.
        """
        from woof.core.mrf import launch_mrf, validate_mrf_outputs
        f = self.fields
        zi = atmosphere["z_interface"]
        z_mass = cp.ascontiguousarray(DTYPE(0.5) * (zi[:-1] + zi[1:]))
        out = launch_mrf(
            atmosphere["u"], atmosphere["v"], atmosphere["temperature"],
            atmosphere["qv"], atmosphere["qc"], atmosphere["qi"],
            atmosphere["pressure"], atmosphere["exner"], atmosphere["dz"],
            z_mass,
            psfc=cp.ascontiguousarray(atmosphere["p_interface"][0]),
            ust=f["ust"], psim=f["psim"], psih=f["psih"],
            xland=f["xland"], hfx=f["hfx"], qfx=f["qfx"],
            gz1oz0=f["gz1oz0"], wspd=f["wspd"], br=f["br"],
            dt=self.bldt_seconds,
            flag_qi=int(cfg.mp_physics) in PBL_RQI_MICROPHYSICS,
            p_interface=(cp.ascontiguousarray(atmosphere["p_interface"])
                         if pbl_budget.air_density_applies(cfg) else None))
        rates = {"du": out["rublten"], "dv": out["rvblten"],
                 "dtheta": out["rthblten"], "dqv": out["rqvblten"],
                 "dqc": out["rqcblten"], "dqi": out["rqiblten"]}
        validate_mrf_outputs(out, f["ust"])
        f["pblh"][...] = out["pblh"]
        f["kpbl"][...] = out["kpbl"]
        f["hol"][...] = out["hol"]
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, rates, atmosphere=atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        # No positive-cadence raw-output retention (the _run_mynn_pbl
        # rationale): the coupling above is every consumer of the rates.
        self.last_ysu = None

    def _run_uwpbl(self, atmosphere: Mapping[str, cp.ndarray],
                   cfg: RunConfig) -> None:
        """Run the UW moist-turbulence PBL (bl_pbl_physics=9).

        The scheme is WRF v4.7.1's CAMUWPBL (woof/core/uwpbl.py).  Like
        MYJ it does its own implicit diffusion and returns finished
        tendencies, so what is left here is WRF's binding of the call
        (module_pbl_driver.F:1937-1956) and the PBL slot's mass coupling.

        Bindings, each with its source of truth:

        * ``DT`` is the MODEL step, not the PBL interval: WRF passes
          ``DT=dt`` to this scheme where the YSU family gets ``DT=dtbl``
          (module_pbl_driver.F:1937 against :1186).
        * ``ITIMESTEP`` is the domain's one-based step, reconstructed the
          way :meth:`compute` does; its value 1 is the scheme's first-step
          reset of the diffusivities and the residual stress.
        * ``P_PHY``/``P8W`` are the hydrostatic ``p_hyd``/``p_hyd_w`` and
          ``Z``/``Z_AT_W`` phy_prep's heights, ``z = 0.5*(z_at_w(k) +
          z_at_w(k+1))`` (module_big_step_utilities_em.F:4869, :4893).
        * ``RHO`` is phy_prep's ``1./alt*(1.+qv)`` IN THAT ORDER
          (module_big_step_utilities_em.F:4856): two roundings, which is not
          the ``(1+qv)/alt`` the shared atmosphere carries.  The scheme reads
          it once, in the surface stress ``rho*ust*ust/|V1|``.
        * ``RTHRATENLW`` is radiation's held rate. With CAMMGMP, the PBL
          reads ``CLDFRA_OLD_MP`` and ``WSEDL3D`` from microphysics;
          other schemes read radiation's held ``CLDFRA`` and zero settling.
        * ``QNC_CURR`` is passed as zero: the scheme diffuses the liquid
          number as its own constituent and discards the result (no
          RQNCBLTEN leaves camuwpbl, driver.F:732-736), and no other
          constituent's solve reads it, so its value cannot reach an
          output.  ``QNI_CURR`` is the scheme's ice number where the
          microphysics carries WRF's P_QNI (woof.config.
          UW_PBL_ICE_NUMBER_SPECIES) and WRF's zero dummy slot otherwise;
          RQNIBLTEN is coupled onto that species only.
        """
        from woof.core.uwpbl import uwpbl_ice_number_name, uwpbl_step
        f = self.fields
        state = self.state
        nz, ny, nx = state.p.shape
        epoch = float(getattr(state, "domain_start_offset", 0.0) or 0.0)
        itimestep = int(np.floor(
            (float(state.elapsed_seconds) - epoch) / cfg.dt + 0.5)) + 1
        zi = atmosphere["z_interface"]
        z_mass = cp.ascontiguousarray(DTYPE(0.5) * (zi[:-1] + zi[1:]))
        qv = atmosphere["qv"]
        rho = cp.ascontiguousarray(
            (DTYPE(1.0) / state.alt) * (DTYPE(1.0) + qv))
        zero = state.scratch((nz, ny, nx), "uwpbl_zero")
        zero[...] = 0.0
        ice_name = uwpbl_ice_number_name(cfg)
        ice = getattr(state, ice_name, None) if ice_name else None
        if ice_name and ice is None:
            raise RuntimeError(
                f"mp_physics={cfg.mp_physics} declares the ice number "
                f"state.{ice_name} (woof.config.UW_PBL_ICE_NUMBER_SPECIES) "
                "but the state does not carry it; the UW PBL would mix a "
                "species that is not there")
        inputs = {
            "u": atmosphere["u"], "v": atmosphere["v"],
            "th": atmosphere["theta"], "rho": rho, "qv": qv,
            "qc": atmosphere["qc"], "qi": atmosphere["qi"],
            "qnc": zero,
            "qni": cp.ascontiguousarray(ice) if ice is not None else zero,
            "p": atmosphere["pressure"], "z": z_mass,
            "t": atmosphere["temperature"], "cldfra": (state.cldfra_old_mp if cfg.mp_physics == 11 else f["uw_cldfra"]),
            "exner": atmosphere["exner"],
            "rthratenlw": cp.ascontiguousarray(self.rthratenlw),
            "wsedl3d": state.wsedl3d if cfg.mp_physics == 11 else zero,
            "p8w": atmosphere["p_interface"], "z_at_w": zi,
            "hfx": f["hfx"], "qfx": f["qfx"], "ust": f["ust"],
            "ht": cp.ascontiguousarray(state.ht, dtype=DTYPE),
        }
        carried = {"kvm3d": f["uw_kvm"], "kvh3d": f["uw_kvh"],
                   "tauresx2d": f["tauresx2d"], "tauresy2d": f["tauresy2d"]}
        from woof.core.cam5_coupling import selected as cam_selected
        cam_kw = {}
        if cam_selected(cfg):
            from woof.core.cam5_runtime import workspace
            cam_kw['workspace'] = workspace(self)
        out = uwpbl_step(inputs, carried, dt=float(cfg.dt),
                         itimestep=itimestep, **cam_kw)
        for name in ("du", "dv", "dtheta", "dqv", "dqc", "dqi", "dqni",
                     "pblh"):
            health_ledger.check_finite(out[name], site=f"uwpbl/{name}",
                message=f"the UW PBL returned non-finite {name}")
        f["pblh"][...] = out["pblh2d"]
        f["kpbl"][...] = out["kpbl2d"]
        # WRF binds KVH3D=exch_h and KVM3D=exch_m (module_pbl_driver.F:
        # 1951): the engine's nz-level exch_h/exch_m publish the same
        # arrays' first nz interfaces.
        f["exch_h"][...] = f["uw_kvh"][:nz]
        f["exch_m"][...] = f["uw_kvm"][:nz]
        for name in UWPBL_DIAGNOSTICS_FULL + UWPBL_DIAGNOSTICS_2D:
            f[name][...] = out[name]
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        if ice is not None:
            # RQNIBLTEN joins the ice-number scalar through the same
            # calculate_phy_tend multiply and add_a2a bounds as every
            # other A-grid scalar rate (module_physics_addtendc.F:966-970);
            # held as a plain-attribute extra (PhysicsTendencies.
            # scalar_for), restart-exact under the bldt=0 rule
            # woof.config.validate_uwpbl_config enforces for exactly
            # these schemes.
            chm = (state.c1h[:, None, None] * state.total_mu()[None]
                   + state.c2h[:, None, None])
            coupled = chm * out["dqni"]
            if cfg.specified or cfg.nested:
                _specified_mass_mask(coupled)
            self.pbl_tendencies.extra_scalars = {ice_name: coupled}
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        self.last_ysu = None

    def _run_acm2(self, atmosphere: Mapping[str, cp.ndarray],
                  cfg: RunConfig) -> None:
        """Run the ACM2 (Pleim) PBL (bl_pbl_physics=7).

        The scheme is WRF v4.6.1's ACMPBL (woof/core/acm2pbl.py).  Like
        MYJ and UW it mixes the column itself and returns finished
        tendencies, so what is left here is WRF's binding of the call
        (module_pbl_driver.F:1585-1611) and the PBL slot's mass coupling.

        Bindings, each with its source of truth:

        * ``XTIME`` is the domain's one-based ``itimestep``, reconstructed
          the way :meth:`_run_uwpbl` does: ACM2D's free-convection arm and
          its convective temperature excess both require ``XTIME > 1``.
        * ``DTPBL`` is the PBL interval ``dtbl`` (:1594).
        * ``RR3D`` is phy_prep's ``1./alt*(1.+qv)`` in that order
          (module_big_step_utilities_em.F:4856), read for the surface
          kinematic fluxes.
        * ``PBLH``, ``REGIME`` and ``RMOL`` are INOUT: the scheme reads the
          carried PBL height for the convective velocity scale before it
          writes the new one, sets REGIME to 4 on free-convection columns
          and overwrites RMOL with its own 1/MOL, as WRF's do.
        * ``EXCH_H``/``EXCH_M`` are written on levels 1..kte-1 only; the
          top level keeps its value, as WRF's does.
        * ``PP3D``, ``TSK``, ``PSFC``, ``PSIM``, ``GZ1OZ0`` and ``MUT`` are
          in WRF's argument list and never read by ACM2D (PSTAR feeds only
          the unused PSTARI), so they are not bound.
        """
        from woof.core.acm2pbl import acm2_pbl_step
        f = self.fields
        state = self.state
        epoch = float(getattr(state, "domain_start_offset", 0.0) or 0.0)
        itimestep = int(np.floor(
            (float(state.elapsed_seconds) - epoch) / cfg.dt + 0.5)) + 1
        qv = atmosphere["qv"]
        rho = cp.ascontiguousarray(
            (DTYPE(1.0) / state.alt) * (DTYPE(1.0) + qv))
        out = acm2_pbl_step(
            u=atmosphere["u"], v=atmosphere["v"],
            theta=atmosphere["theta"], t=atmosphere["temperature"],
            qv=qv, qc=atmosphere["qc"], qi=atmosphere["qi"], rho=rho,
            dz8w=atmosphere["dz"], ust=f["ust"], hfx=f["hfx"],
            qfx=f["qfx"], wspd=f["wspd"], pblh=f["pblh"],
            regime=f["regime"], rmol=f["rmol"], exch_h=f["exch_h"],
            exch_m=f["exch_m"], dtpbl=self.bldt_seconds,
            xtime=itimestep, air_density=pbl_budget.air_density_applies(cfg))
        f["kpbl"][...] = out["kpbl"]
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        self._couple_scalar_pblmix(cfg, atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        self.last_ysu = None

    def _run_gbmpbl(self, atmosphere: Mapping[str, cp.ndarray],
                    cfg: RunConfig) -> None:
        """Run the GBM moist TKE PBL (bl_pbl_physics=12).

        The scheme is WRF v4.6.1's GBMPBL (woof/core/gbmpbl.py).  Like MYJ
        and UW it does its own implicit diffusion and returns finished
        tendencies, so what is left here is WRF's binding of the call
        (module_pbl_driver.F:1998-2014) and the PBL slot's mass coupling.

        Bindings, each with its source of truth:

        * ``U3D``/``V3D`` are ``u_phytmp``/``v_phytmp``, the mass-point
          winds (:1028-1029, frame speed zero); ``T3D``, ``P3D``, ``PI3D``
          and ``DZ8W`` are phy_prep's temperature, pressure, Exner function
          and layer thickness.  GBM never reads ``TH3D``.
        * ``QV``/``QC``/``QI`` are the moist state. Admission requires
          cloud water and cloud ice, as the native WRF driver does.
        * ``RTHRATEN`` is the radiation step's held total radiative theta
          tendency, longwave plus shortwave, the sum YSU binds too: its
          cloud-top value is the radiative term of the TKE budget and of
          pblhgt's layer extension (module_bl_gbmpbl.F:756-761, :971-975).
        * ``PSIM`` is the MM5 layer's raw integrated psim and ``GZ1OZ0`` its
          ln(z1/z0): WRF binds ``PSIM=psim`` here (:2010), not YSU's full
          denominator ``fm``, and the scheme forms u* = k|V1|/(GZ1OZ0-PSIM).
        * ``TSK`` is TSKOLD, the driver's copy of TSK at PBL time (:1022).
        * ``DT`` is ``dtbl``.

        Writes: TKE_PBL in place; EXCH_M, EXCH_H, EXCH_TKE, EL_PBL; PBLH
        and KPBL; and UST, which GBM2D overwrites with its own u* (:835)
        and the next surface-layer call reads.
        """
        from woof.core.gbmpbl import gbmpbl_step, invalid_gbmpbl_output
        f = self.fields
        flqi = getattr(self.state, "qi", None) is not None
        columns = {
            "u": atmosphere["u"], "v": atmosphere["v"],
            "t": atmosphere["temperature"], "qv": atmosphere["qv"],
            "qc": atmosphere["qc"], "qi": atmosphere["qi"],
            "p": atmosphere["pressure"], "exner": atmosphere["exner"],
            "dz8w": atmosphere["dz"],
            "rthraten": cp.ascontiguousarray(
                self.rthratenlw + self.rthratensw),
        }
        surface = {
            "psfc": cp.ascontiguousarray(atmosphere["p_interface"][0]),
            "gz1oz0": f["gz1oz0"], "psim": f["psim"], "xland": f["xland"],
            "hfx": f["hfx"], "qfx": f["qfx"], "tsk": f["tsk"],
        }
        out = gbmpbl_step(columns, surface, f["tke_pbl"],
                          dt=float(self.bldt_seconds), flqi=flqi,
                          out={name: f[name] for name in
                               ("pblh", "kpbl", "ust", "exch_h", "exch_m",
                                "exch_tke", "el_pbl")})
        invalid = invalid_gbmpbl_output(out)
        if invalid is not None:
            raise FloatingPointError(
                f"the GBM PBL returned non-finite {invalid}")
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, out, atmosphere=atmosphere)
        self._couple_scalar_pblmix(cfg, atmosphere)

    def _run_keps(self, atmosphere: Mapping[str, cp.ndarray],
                  cfg: RunConfig) -> None:
        """Run the K-epsilon PBL (bl_pbl_physics=17).

        The scheme is WRF v4.7.1's KEPSSCHEME (woof/core/keps.py).  Like
        MYJ and UW it does its own implicit diffusion and returns finished
        tendencies, so what is left here is WRF's binding of the call
        (module_pbl_driver.F:1877-1906) and the PBL slot's mass coupling.

        Bindings, each with its source of truth:

        * ``XTIME`` is ``itimestep`` (:1880), taken from the adaptive
          model clock or reconstructed for fixed steps; values 1 and 2 are the scheme's
          reset of TKE, dissipation, TPE and the Prandtl number to its
          floors, with zero tendencies.
        * ``DT`` is the model time step, including a positive bldt,
          as WRF binds DT=dt at module_pbl_driver.F:1882.
        * ``PSIM``/``PSIH`` are the surface layer's stability functions
          (the surface driver's psim/psih), NOT the fm/fh denominators the
          YSU family binds (:1902 against :1228).
        * ``RHO`` is phy_prep's ``1./alt*(1.+qv)`` in that order
          (module_big_step_utilities_em.F:4856), as _run_uwpbl forms it;
          ``P8W`` the hydrostatic p_hyd_w; ``PI_PHY`` the Exner function;
          ``RTHRATEN`` the radiation step's held total heating.
        * TSK, MOL, FRC_URB2D, FLAG_BEP and the BEP source terms are passed
          by WRF and read by nothing in the scheme; under BEP the city
          reaches it through the grid-blended HFX/QFX/UST the urban
          coupling has already written.
        * KPBL is not written (WRF's scheme has no KPBL argument);
          woof.config.validate_keps_config refuses the consumers that
          would read it.  WQ_TUR is WRF's never-assigned INTENT(OUT) and
          stays zero.  RQIBLTEN is the pbl_driver's zeroed row.
        """
        from woof.core.keps import keps_step
        f = self.fields
        state = self.state
        epoch = float(getattr(state, "domain_start_offset", 0.0) or 0.0)
        itimestep = self.keps_itimestep_override
        if itimestep is None:
            itimestep = int(np.floor(
                (float(state.elapsed_seconds) - epoch) / cfg.dt + 0.5)) + 1
        qv = atmosphere["qv"]
        rho = cp.ascontiguousarray(
            (DTYPE(1.0) / state.alt) * (DTYPE(1.0) + qv))
        inputs = {
            "u": atmosphere["u"], "v": atmosphere["v"],
            "th": atmosphere["theta"], "qv": cp.ascontiguousarray(qv),
            "qc": cp.ascontiguousarray(atmosphere["qc"]), "rho": rho,
            "dz8w": atmosphere["dz"], "pi": atmosphere["exner"],
            "rthraten": cp.ascontiguousarray(
                self.rthratenlw + self.rthratensw),
            "p8w": atmosphere["p_interface"],
            "ust": f["ust"], "hfx": f["hfx"], "qfx": f["qfx"],
            "br": f["br"], "znt": f["znt"], "psim": f["psim"],
            "psih": f["psih"],
        }
        carried = {wrf: f[name] for name, wrf in KEPS_FIELDS.items()}
        carried["pblh"] = f["pblh"]
        out = keps_step(inputs, carried, dt=float(cfg.dt),
                        itimestep=itimestep,
                        # Correct-mode ML1, passed only when on.
                        **({"down_sign": True} if cfg.pbl_boulac_down_sign else {}),
                        **({"column_heat": True} if pbl_budget.keps_heat_applies(cfg) else {}))
        f["exch_h"][...] = out["exch_h"]
        f["exch_m"][...] = out["exch_m"]
        for name in ("wu_tur", "wv_tur", "wt_tur"):
            f[name][...] = out[name]
        rates = {name: out[name] for name in ("du", "dv", "dtheta", "dqv",
                                              "dqc")}
        if getattr(state, "qi", None) is not None:
            rates["dqi"] = cp.zeros_like(out["du"])
        self.pbl_tendencies = self._couple_pbl_slot(
            cfg, rates, atmosphere=atmosphere)
        pbl_components = (
            _composed_optional_tendency_components(cfg)
            if physics_reuses_pbl_composition(cfg)
            else _pbl_optional_tendency_components(cfg))
        self.pbl_tendencies.materialize(pbl_components)
        self.last_ysu = None

    def _run_sase(self, atmosphere: Mapping[str, cp.ndarray],
                  cfg: RunConfig) -> None:
        """One SASE-L1 update replacing the YSU slot (stage-3 Task 6).

        Sequence per due surface/PBL step (positive cadence holds the
        coupled tendencies between calls):

        1. Destagger the C-grid winds to A-grid WORK COPIES -- the
           atmosphere dict's u/v are read again by cumulus after this
           slot, so SASE never mutates them; w averages to half levels.
        2. n2 from the model theta profile: N^2 = (g/theta)*d(theta)/dz
           on the SAME clamped per-column-dz stencil every SASE vertical
           operator uses (launch_n2; authority ``brunt_vaisala_n2`` is
           the pinned discrete form).  SASE-M1 (S4-2): n2_eff =
           launch_moist_n2 beside it -- the DK82 saturated N^2_m where
           the registered binary switch fires, the dry bits verbatim
           elsewhere (authority ``moist_n2``); the step receives BOTH
           (``n2_moist=n2_eff`` for the three substitution points, dry
           ``n2`` for the w-sensor screen).  SASE-M1b (S4-3c): the
           same pair also drives the moist master-length limb inside
           the step's vertical channel (launch_sase_step passes
           ``n2_dry=n2`` down exactly when the seam is engaged) -- no
           additional driver field or call.  ``cfg.sase_moist_n2``
           (default True = the model as built) gates the seam: False
           passes ``n2_moist=None`` so the step uses the DRY field at
           all three substitution points and forms no M1b bound, while
           the moist field is still computed for the M2 vent's
           saturation veto (step 5) -- M1 off, M2 standing.
        3. The named surface source (:func:`sase_surface_e_source`)
           deposits ``dt*source`` into the lowest ``e_sgs`` level BEFORE
           the fused step, so this interval's dissipation/clip acts on
           it (the source is non-negative, so the E_MIN floor holds).
        4. ``launch_sase_step`` advances the work winds and
           ``state.e_sgs`` in place through the S3-6c SPLIT scheme
           (authority ``sase_split_step``): domain-level solve
           (plan-bound decision 1) on the uniform clamped strain with
           the representative spacing dz_rep = FP64 mean layer
           thickness (carry-forward 4); the explicit HORIZONTAL stress
           divergence plus the implicit backward-Euler K_v vertical
           channel (per-column FP64 Thomas) run on the per-column
           ``dz_col`` = the model's live layer thicknesses; delta =
           sqrt(dx*dy), the horizontal filter scale of the L1
           sensor/solve operators (they are horizontal-scale operators,
           spec 4.1); the S3-6f partition bounds run inside the step
           (bulk-Richardson z_i from the model's own u/v/theta columns
           -> Delta/z_i cap; N^2-screened w-based resolved-fraction
           bound riding the SAME n2 field passed for the stability
           length -- f_used = min(f_solved, f_cap, f_w), diagnostics
           in the retained ledger); under damp_opt == 3 the config's
           zdamp engages
           the S3-6e damping-layer production taper (weight law shared
           with the audited KDH damper); S3-6j: the live sfclay ``ust``
           field drives the IMPLICIT surface momentum stress inside
           the step's u/v Thomas solves (drag conductance
           u*^2/max(|V1|, SFC_WSPD_FLOOR) folded into the bottom
           diagonal -- the YSU linearization; authority module
           docstring, S3-6j section), closing the missing-friction
           hole where ust fed only the step-3 e source; S3-9c: the
           live sfclay ``wspd`` field (the gust-enhanced speed u*
           was computed against) rides beside ust, multiplying the
           conductance by the audited YSU gustiness factor
           (spd1/wspd)^2 (authority module docstring, S3-9c
           section) so gust-inflated u* is not applied at full
           strength against the resolved wind.  The returned
           ``kv`` and
           ``km_h`` fields (popped from the ledger) are the vertical
           and governed-horizontal diffusivities the scalar channel
           rides.
        5. A-grid rates (work - before)/dt; the split scalar channel
           for theta, qv, qc, qi -- IN THAT ORDER: horizontal K_h
           down-gradient mixing via launch_scalar_mix riding the split
           step's exported GOVERNED diffusivity field as K_h =
           km_h/Pr_t(f) (S3-6e: the identical K the momentum stress
           and e-transport used, at the post-surface-deposit e^n --
           flux-consistent by construction, superseding the Task-6
           pre-step-e kh_coef convention, which survives only as the
           CPU-shim seam fallback), then the implicit K_v/Pr_t(f)
           vertical solve of s* = s + dt*T_h on the step's own ``kv``
           field (the same K_v/Pr_t(f) the split step's buoyancy term
           used), rate = (s_new - s)/dt.  S3-11b: the theta and qv
           rows of that solve carry the SURFACE SCALAR-FLUX DEPOSIT
           (authority ``surface_scalar_flux_deposit``, registered
           SFC_SCALAR_FLUX = "explicit-deposit-v1") -- the live
           sfclay HFX/QFX applied to the lowest layer,
           theta*[0] += dt*HFX/(rho1*CP_AIR*thick_0) and
           qv*[0] += dt*QFX/(rho1*thick_0), fused into the bottom rhs
           BEFORE the sweep at the SAME fresh fluxes the step-3 e
           source consumes and the SAME rho1 (computed once,
           ``sase_surface_rho1``); qc/qi rows take no deposit and the
           seam is off only where the fluxes are zero (in-kernel
           guard, no config flag).  SASE-M2 (S4-5, spec C1-C3): the
           theta/qv/qc rows ALSO carry the CONDITIONAL VENTING
           deposit -- the diagnosed shallow mass-flux limb's
           face-registered profiles (authority ``plume_vent_flux``,
           launched here as ``launch_plume_vent_flux`` from the FROZEN
           pre-step state at the step's used f) deposited in flux form,
           phi*[k] += (Fs[k] - Fs[k+1])*dt/(rho1*thick_k), on the
           pre-solve state BEFORE the sweep, under the registered
           cap-family uniform rescale Fs = s*F (authority
           ``vent_deposit_rescale``, enforced at this seam and nowhere
           else).  F[0] = F[nz] = +0.0, so the scalar ledger extends
           with a ZERO net-column term and the surface flux stays owned
           by the S3-11a deposit above (double-counting ban).  Nothing
           enters ``sase_split_step`` and no Thomas row moves.  qi takes
           no vent deposit (authority scope).  Pr_t(f) is the S3-6g
           regime-blended Prandtl number (authority prandtl_blend)
           at the step's used f -- recomputed here from the retained
           ledger f, identical to the step's exported pr_t
           diagnostic.  Scope is plan-bound
           decision 2: moist scalars qv/qc/qi mix, number
           concentrations and qr do NOT (parity with YSU); the
           legacy CPU-shim fallback (no ``kv`` in the ledger) has no
           vertical solve and therefore no deposit row -- S4-5b Item 4c:
           it therefore does not DIAGNOSE the limb either (it used to
           launch the flux and cap-scale kernels and discard their
           output silently), and a RuntimeError after the scalar loop
           enforces that every diagnosed row was deposited.
        6. Dissipative heating: ``heat`` (m2 s-2 accumulated over dt,
           = the S3-6d EXACT analytic decay decrement
           e* - e*/(1 + b*dt)^2 minus clip_gain, plus the S3-6e smag
           bypass and taper redirect) deposits into internal
           energy through the theta tendency,
           dtheta += heat/(dt*cp*exner) -- the spec-4.2 "existing
           heating pathway" (same slot as h_diabatic-style theta
           rates).  S3-6f doc fix: since S3-6e ``heat`` is NOT
           pointwise sign-definite -- the smag bypass share P_h,heat
           inherits the horizontal pairing's local sign (backscatter
           cells), beside the rare source-driven floor cells -- exactly
           as the restated ledger defines it (authority module
           docstring); domain sums stayed positive in every suite
           fixture.
        7. couple_ysu_tendencies mass-couples/staggeres u, v, theta,
           qv, qc, qi exactly like YSU's rates; the w rate couples
           through :func:`couple_sase_w_tendency` and rides the pbl
           stack as the plain ``rw`` attribute (restart-REBUILT:
           replaced here every step before any read; never a serialized
           dataclass field, so the restart inventory is unchanged).

        STABILITY -- RESOLVED by S3-6b/6c (implicit vertical).  History
        (S3-6 review, kept for the record): the v0 SASE diffusion was
        fully explicit with the viscosity on the horizontal scale
        (nu ~ 0.3*delta*sqrt(e) at f = 0), so the vertical-diffusion
        number 2*nu*dt/dz1^2 was unbounded on coarse-Delta domains with
        thin lowest layers (d01: delta = 12 km, dz1 ~ 50 m, dt = 60 s
        -> O(10^2) once the surface source spins sqrt(e) up to ~1).
        The fix landed at the FORMULATION level exactly as required:
        the vertical channel now rides K_v = C_KV*l_v*sqrt(e) on the
        Blackadar length (S3-6h: further bounded in the RANS limb by
        the BL89 displacement lengths and the retained l_s; S3-6i:
        the RANS limb's coefficient decouples to the stable-limit
        C_KS where l_s binds, K_v -> C_KS*e/N -- the authority module
        docstring's S3-6h/S3-6i sections) and every vertical
        diffusion (momentum, e,
        scalars) advances backward-Euler through unconditionally stable
        M-matrix Thomas columns -- no vertical CFL bound exists; the
        explicit horizontal channel keeps its own 13x CFL margin at d01
        scale (authority test derivations).

        Registered approximations (controller ledger, 2026-07-20):
        (1) [RESOLVED by S3-6g] the fixed PR_T = 1/3 put the
        RANS-regime vertical scalar channel at K_v/PR_T ~ 3*kappa*u**z
        vs the observed ~1.2*kappa*u**z -- the smoke-c inversion-
        mixdown/wind-amplification root cause; the blended Pr_t(f)
        gives K_v/PR_RANS ~ 1.18*kappa*u**z at f = 0 (inside the
        observed band) while the LES limit keeps PR_LES.
        (2) The one-constant closure's equilibrium e ~ 1.05*u*^2 sits
        ~3-5x below the observed 3.3-5.5*u*^2 (sqrt(e) ~2x low),
        biasing l_s, horizontal K, buoyancy flux, and TKE products --
        still open; BLOCKS scientific claims about TKE magnitudes
        until revisited (validation-stage carry).

        Specified-boundary policy (registered adjudication, S3-6
        review): after the fused step, ``e_sgs`` is held at the E_MIN
        floor across the outer ``spec_bdy_width`` rows on all four
        lateral edges (the width covers the widest 4-cell test-filter
        halo, so the periodic-wrap contamination of the SASE horizontal
        operators never reaches the interior through e); the same width
        is excluded from the domain-level solve reductions
        (``exclude_boundary_width``); the coupled tendencies were
        already boundary-masked by the coupling helpers.  A nested child
        takes the same policy: its lateral edges are no more periodic
        than a specified domain's, and with a zero width its test
        filters would wrap the far edge's air into the near edge's
        subgrid energy and the solve would average those wrapped cells.
        The coupling helpers already mask ``specified or nested`` alike
        (WRF's add_a2a bounds), so the e floor now matches them.
        """
        state = self.state
        f = self.fields
        nz, ny, nx = state.p.shape
        dt = self.bldt_seconds
        theta = atmosphere["theta"]
        dzf = atmosphere["dz"]
        u_a, v_a = atmosphere["u"], atmosphere["v"]
        u_w = u_a.copy()
        v_w = v_a.copy()
        w_a = cp.ascontiguousarray(
            DTYPE(0.5) * (state.w[:-1] + state.w[1:]))
        w_w = w_a.copy()
        n2 = launch_n2(theta, dz_col=dzf)
        # SASE-M1 (S4-2 device wiring of the authority n2_moist seam;
        # sase_ref module docstring, SASE-M1 section): n2_eff = the
        # DK82 saturated moist N^2 where the registered binary switch
        # fires (qc > 0 OR qv >= qs,liq -- MOIST_STABILITY_SWITCH),
        # the dry field BITWISE elsewhere, computed from the SAME
        # theta/dz stencil the dry n2 rides plus the already-resident
        # qv/qc/full-pressure fields.  The step consumes it at exactly
        # the authority's three substitution points (l_s, e-budget
        # buoyancy, K stability suppression) while its w-sensor keeps
        # the dry n2 -- both fields go down together.  The seam is inert
        # exactly where the air is unsaturated (bit-copied dry cells make
        # every substitution a no-op -- the unsaturated bitwise-identity
        # contract, pinned on device); ``cfg.sase_moist_n2`` (default
        # True = the model as built) can additionally disable it
        # OUTRIGHT at the ``n2_moist`` argument below.
        # SASE-M1b (S4-3c): the SAME two fields also carry the moist
        # master-length limb -- launch_sase_step hands the dry n2 to
        # its vertical channel as the substitution mask's other half
        # (n2_dry) exactly when the seam is engaged, so the RANS-limb
        # master lengths are min-bounded by the moist parcel-excursion
        # length in saturated cells (MOIST_MASTER_LENGTH =
        # "bl89-n2eff-excursion-min-v1"; the G-M3 deck-clearing fix).
        # No new driver-held field: the limb is computed in-thread
        # from the fields already resident here (the preflight
        # sase_workspace_phases transcription is unchanged -- the
        # S4-3 pairing contract holds as-is).
        n2_eff = launch_moist_n2(theta, atmosphere["qv"],
                                 atmosphere["qc"], atmosphere["pressure"],
                                 n2, dz_col=dzf)
        # SASE-M1 SWITCH (RunConfig.sase_moist_n2, DEFAULT True = the
        # model as built -- the argument below is then the SAME object
        # this line has always passed, so the step is bitwise
        # unchanged).  False passes ``n2_moist=None``, which is the
        # launcher's OWN pre-M1 path: n2_eff collapses to the dry n2 for
        # substitution points 1 and 3, has_moist == 0 gates the point-2
        # buoyancy branch off in the e-update kernel, and no ``n2_dry``
        # kwarg is formed so the M1b moist master-length limb never runs
        # (woof/core/sase.py launch_sase_step, SASE-M1/M1b docstring
        # sections).  All four entry points hang off this one argument;
        # there is no second wire into the step.
        # THE MOIST FIELD IS STILL COMPUTED AND STILL USED BELOW: the
        # M2 venting limb takes the (moist, dry) pair as its saturation
        # VETO -- one bitwise-departure comparison in
        # sase_plume_vent_flux, never a stability value -- so M2 is
        # deliberately left standing.  This key isolates the M1
        # diffusion channel; standing M2 down with it would confound the
        # comparison it exists to make.  Keeping the launch
        # unconditional also keeps the preflight residency (the
        # launch_moist_n2 work field) identical either way.
        n2_moist_arg = (n2_eff if sase_switch_value(cfg, "sase_moist_n2")
                        else None)
        # S3-11b: ONE lowest-level moist density serves BOTH surface
        # seams -- the e source here and the S3-11a scalar-flux deposit
        # in the step-5 scalar loop below consume this same field (the
        # S3-11a report obligation; sase_surface_rho1 docstring).
        rho1 = sase_surface_rho1(
            p1=atmosphere["p_interface"][0],
            t1=atmosphere["temperature"][0], qv1=atmosphere["qv"][0])
        # SASE-M2 (S4-5 deposit seam, spec C1-C3): the venting limb is
        # DIAGNOSED FROM THE FROZEN PRE-STEP STATE.  theta/qv/qc/p are
        # read-only through the whole slot (the split step's ledger
        # theorem reads theta read-only and the scalar rows are not
        # written until the coupling), so ``e_sgs`` is the ONLY input
        # that moves: the surface e source below and the fused step
        # both write it in place.  One pre-step copy freezes it (the
        # preflight sase_workspace_phases pairing transcribes this
        # field; the flux itself cannot be computed here because its
        # (1 - f) two-product blend needs the step's USED f, which the
        # step has not yet solved).
        e_pre = state.e_sgs.copy()
        source = sase_surface_e_source(
            ust=f["ust"], hfx=f["hfx"], qfx=f["qfx"], theta1=theta[0],
            qv1=atmosphere["qv"][0], p1=atmosphere["p_interface"][0],
            t1=atmosphere["temperature"][0], dz1=dzf[0], rho1=rho1)
        state.e_sgs[0] += DTYPE(dt) * source
        heat = cp.empty((nz, ny, nx), dtype=DTYPE)
        delta = math.sqrt(cfg.dx * cfg.dy)
        dz_rep = float(dzf.mean(dtype=cp.float64))
        boundary_width = (int(cfg.spec_bdy_width)
                          if cfg.specified or cfg.nested else 0)
        # S3-6e damping-layer taper: engaged exactly when the model
        # runs the damp_opt=3 KDH damper whose weight law it reuses.
        zdamp = (float(cfg.zdamp)
                 if cfg.damp_opt == 3 and cfg.zdamp > 0.0 else None)
        # S3-6j: the sfclay friction velocity now ALSO drives the
        # implicit surface momentum stress inside the split step's u/v
        # Thomas solves (authority module docstring, S3-6j section) --
        # before this seam, ust fed ONLY the surface e source above and
        # the momentum column ran zero-flux at the ground (the
        # missing-friction hole Probe 4 isolated).  S3-9c: the live
        # sfclay gust-ENHANCED speed field rides beside it -- sfclay's
        # ust is computed against wspd = max(sqrt(|V1|^2 + vconv^2 +
        # vsgd^2), 0.1), so the drag row carries the audited YSU
        # gustiness factor (wspd1/wspd)^2 (npref.py:6495-6496; the
        # same f["wspd"] the YSU seam feeds at its own momentum row).
        # Both fields are fresh from _run_sfclay in this same due step.
        ledger = launch_sase_step(
            u_w, v_w, w_w, theta, state.e_sgs, dx=cfg.dx, dy=cfg.dy,
            dz=dz_rep, delta=delta, dt=dt, n2=n2, dz_col=dzf, heat=heat,
            exclude_boundary_width=boundary_width, zdamp=zdamp,
            ust=f["ust"], wspd_sfc=f["wspd"], n2_moist=n2_moist_arg,
            air=(cp.ascontiguousarray(atmosphere["rho"] / rho1[None])
                 if pbl_budget.air_density_applies(cfg) else None),
            # SASE S3-6k SWITCH (RunConfig.sase_stable_dissipation,
            # DEFAULT False = the model as built -- the launcher then
            # gates the kernel's decay coefficient back to the literal
            # C_E, so the state is bitwise unchanged).  True decouples
            # the stable-limb dissipation coefficient to C_ES on the
            # SAME rho blend S3-6i built for the diffusivity half
            # (woof/verify/sase_ref.py module docstring, S3-6k
            # section).  One argument, one entry point: the coefficient
            # is formed inside the e-update kernel from state it
            # already holds, so there is no second wire and no new
            # device field.
            stable_dissipation=sase_switch_value(
                cfg, "sase_stable_dissipation"),
            # SASE S3-12 SWITCH (RunConfig.sase_additive_dissipation,
            # DEFAULT True since 1a0e8a7f8, the 2026-08-17 real-data
            # confirmation: config.py; authority module docstring,
            # S3-12 section, "DEFAULT: TRUE, AND WHY".  False is the
            # un-channeled formulation the RED legs pin -- the launcher
            # then gates the kernel's has_ced off and launches no l_B
            # field, so the state is bitwise that step).  True ADDS
            # Deardorff's second, grid-scale dissipation channel to
            # whichever base the S3-6k switch above selected, on the
            # state-independent reference length l_ref = delta**f *
            # l_B(z+z0)**(1-f) (woof/verify/sase_ref.py module
            # docstring, S3-12 section; launch_sase_step docstring,
            # S3-12 seam).  One argument, one entry point, exactly the
            # S3-6k pattern: the coefficient is formed inside the
            # e-update kernel, and the one new device field (the
            # geometry-only Blackadar length) is launched by the step
            # itself.  Before this wire the switch was authority-side
            # only -- a GPU run that set it got the channel silently
            # DROPPED; now the device path carries it (parity pinned
            # in tests/test_sase_gpu.py, S3-12 section; the driver-tier
            # ON-against-explicit-OFF reading is
            # test_sase_driver_additive_switch_is_selectable_and_fires).
            # The fallback is RunConfig's own shipped default, not a
            # literal: this key ships True, and the literal False that
            # used to stand here would have dropped the channel on any
            # configuration object that does not carry the field.  See
            # sase_switch_value.
            additive_dissipation=sase_switch_value(
                cfg, "sase_additive_dissipation"))
        # S3-6c/6e: the split step returns the K_v field its vertical
        # channel used and the governed horizontal diffusivity km_h;
        # the scalar loop below rides both (K_v/Pr_t(f) implicit
        # vertical solves; K_h = km_h/Pr_t(f) horizontal fluxes --
        # S3-6g blended Prandtl number).  Popped so the
        # retained ledger stays scalar-only (no device-field residency
        # across steps).  A ledger without kv/km_h (the CPU shim seam
        # substitutes a scalar-only dict) falls back to the seam's
        # legacy channels -- the contract is the dict itself.
        kv = ledger.pop("kv", None)
        km_h = ledger.pop("km_h", None)
        # S3-6g regime-consistent Prandtl number: every scalar channel
        # below divides by Pr_t(f_used), the SAME blend the step's
        # buoyancy K_h used (authority prandtl_blend; recomputed from
        # the retained ledger f so the CPU-shim seam's scalar-only
        # dict needs no new key -- identical FP64 arithmetic to the
        # step's exported pr_t diagnostic).
        pr_t = float(sase_prandtl_blend(float(ledger["f"])))
        # HORIZONTAL EDDY-VISCOSITY DIAGNOSTIC (cfg.hmix_k_diag,
        # output-only).  ``km_h`` is THE governed horizontal diffusivity
        # this closure claims replaces the km_opt operator -- the same
        # field the momentum stress, the subgrid-energy transport and the
        # scalar channel below all ride -- so recording it here records
        # the claim itself, in the units and on the grid the Smagorinsky
        # operator's XKMH is recorded in.  Copied into a driver
        # persistent because ``km_h`` is a step transient and output
        # reads it after the step ends.  READ-ONLY in km_h.  The scalar
        # row is km_h/Pr_t(f), which is what the scalar channel actually
        # applies -- not a second field but the same field over the
        # step's own blended Prandtl number, recorded so a reader never
        # has to reconstruct pr_t to interpret the momentum row.  The
        # CPU-shim seam (km_h is None) leaves an accurate zero: it runs the
        # legacy coefficient form and has no governed field to record.
        if self.hmix_k_diag is not None and km_h is not None:
            self.hmix_k_diag["SASE_KMH"][...] = km_h
            self.hmix_k_diag["SASE_KHH"][...] = km_h
            self.hmix_k_diag["SASE_KHH"] *= DTYPE(1.0 / pr_t)
        # SASE-M2 conditional venting limb (S4-5; authority
        # plume_vent_flux, sase_ref module docstring SASE-M2 section;
        # design doc SASE-M section 4).  Diagnosed -- no new prognostic
        # state -- from the FROZEN PRE-STEP state: the pre-step
        # theta/qv/qc/pressure the slot has not written, the pre-step
        # ``e_pre`` copy taken above, the M1 substitution mask as the
        # bitwise n2_eff != n2 departure (the seam's own mask, never
        # re-derived -- and passed here whatever cfg.sase_moist_n2 says,
        # because this is a saturation VETO, not a stability value: M1
        # off must not silently stand M2 down), and the S3-11a rho1
        # already computed.  f is the
        # step's USED partition fraction, which is why this runs AFTER
        # the step and not beside the frozen copy: the FP-exact
        # two-product blend M_used = (1 - f)*M_base makes the LES limit
        # f = 1 a bitwise +0.0 deposit.  The three returned face
        # profiles carry F[0] = F[nz] = +0.0 exactly, so the S3-11a
        # boundary-consistent scalar ledger extends with a ZERO
        # net-column term (the algebra is at launch_vent_deposit).
        #
        # S4-5b Item 4c -- WHY THIS IS CONDITIONAL, AND WHY IT IS LOUD.
        # The deposit lands on the PRE-SOLVE state of the implicit
        # vertical channel (the registered deposit-then-solve order),
        # and that state exists only where the split step returned its
        # K_v field.  The legacy scalar-only seam -- ``kv is None``, the
        # CPU-shim contract two branches below, reachable by no
        # production configuration -- has no pre-solve state to deposit
        # onto, so the limb is not diagnosed there AT ALL.  Before this
        # fix the flux and cap-scale launches ran on that path and their
        # output was dropped on the floor with no guard and no comment.
        # The drop is now impossible to make silently: the assertion
        # after the scalar loop requires that every row diagnosed here
        # reached ``launch_vent_deposit``.
        vent_scale = None
        vent_rows: dict[str, cp.ndarray] = {}
        if kv is not None:
            vent = launch_plume_vent_flux(
                theta, atmosphere["qv"], atmosphere["qc"],
                atmosphere["pressure"], e_pre, n2_eff, n2,
                rho1, f_blend=float(ledger["f"]), dz_col=dzf)
            # Cap family (VENT_THETA_STEP_CAP / VENT_QT_STEP_CAP,
            # registered and CONTRACT-ONLY in the authority -- this seam
            # is where they are enforced): ONE per-column uniform
            # rescale of all three rows, computed before the scalar loop
            # because the factor couples them (authority
            # vent_deposit_rescale).  Uniform is essential: a
            # per-level clip destroys the telescoping (measured
            # sum thick*dtheta = -3.74 against 0.0).
            vent_scale = launch_vent_deposit_scale(
                *vent, rho1, dt=dt, dz_col=dzf)
            vent_rows = {"dtheta": vent[0], "dqv": vent[1],
                         "dqc": vent[2]}
        # SPLIT SUBGRID-FLUX DIAGNOSTIC, M2 vent channel (output-only,
        # cfg.sase_flux_diag).  READ-ONLY in every model array and placed
        # AFTER the cap-scale launch on this line, so it cannot perturb
        # the state; the K_v half is filled inside the scalar loop below.
        # The CAP-SCALED product is what is recorded: ``vent`` is the
        # UNSCALED profile and launch_vent_deposit multiplies by
        # ``vent_scale`` in-kernel, so the raw profile is a flux the
        # model did not apply.  ``fac`` carries the units --
        # kg m-2 s-1 on the qv row, CP_AIR*[K kg m-2 s-1] = W m-2 on the
        # theta row -- and both stay POSITIVE UPWARD (the deposit's own
        # convention).  The kv-is-None legacy shim seam diagnoses NO
        # venting limb at all (the S4-5b Item 4c guard above), so its
        # accurate record is +0.0, not the previous step's residue -- and
        # it runs no implicit vertical solve either, so the K_v half is
        # zeroed here too (the scalar loop's fill is unreachable there).
        flux_diag = self.sase_flux_diag
        if flux_diag is not None:
            if kv is None:
                for buffer in flux_diag.values():
                    buffer.fill(DTYPE(0.0))
            else:
                launch_vent_flux_diag(vent[1], vent_scale,
                                      flux_diag["fqv_vent"], fac=1.0)
                launch_vent_flux_diag(vent[0], vent_scale,
                                      flux_diag["fth_vent"],
                                      fac=float(SASE_CP_AIR))
        if boundary_width:
            # Registered adjudication (S3-6 review): hold the specified
            # domain's e_sgs at the realizability floor across the outer
            # spec_bdy_width rows every physics step -- see the method
            # docstring for the halo argument.
            floor = DTYPE(SASE_E_MIN)
            e_sgs = state.e_sgs
            e_sgs[:, :boundary_width, :] = floor
            e_sgs[:, -boundary_width:, :] = floor
            e_sgs[:, :, :boundary_width] = floor
            e_sgs[:, :, -boundary_width:] = floor
        inv_dt = DTYPE(1.0 / dt)
        for work, before in ((u_w, u_a), (v_w, v_a), (w_w, w_a)):
            work -= before
            work *= inv_dt
        du, dv, dw = u_w, v_w, w_w
        if km_h is None:
            # Legacy seam fallback (CPU shim path only): the v0
            # coefficient form on the post-step e, over the S3-6g
            # blended Prandtl number.
            kh_coef = ((ledger["f"] * ledger["c_nu"]
                        + (1.0 - ledger["f"]) * SASE_C_K)
                       * delta / pr_t)
        flux = [cp.empty((nz, ny, nx), dtype=DTYPE) for _ in range(2)]
        # S3-11b surface scalar-flux deposit (authority
        # surface_scalar_flux_deposit; registered SFC_SCALAR_FLUX =
        # "explicit-deposit-v1"; G-LAKE root cause
        # docs/internal/sdd/lake-momentum-root-cause.md): the theta and
        # qv rows of the implicit vertical solve carry the sfclay
        # HFX/QFX lowest-layer deposit -- the SAME fresh post-sfclay
        # f["hfx"]/f["qfx"] objects the step-3 e source consumed
        # (refreshed by _run_sfclay in this same due step, the
        # S3-6j/S3-9c freshness argument) at the SAME rho1 (computed
        # once above), fused in-kernel into the FP64 bottom rhs BEFORE
        # the sweep (the registered explicit-deposit-BEFORE-solve
        # order).  sfc_fac carries the authority row constant: CP_AIR
        # for theta, 1.0 (default) for qv.  qc/qi take NO deposit
        # (YSU's cloud/ice rows carry no surface source).  The seam is
        # OFF-able only through the fluxes themselves being zero
        # (in-kernel guard) -- no config flag: the physics is not
        # optional.  Until S3-11b these fluxes reached ONLY the e
        # source and Noah's ground budget -- the scalar channel ran
        # zero-flux at the ground (the FALSE premise recorded, and
        # struck, at the authority module docstring).
        sfc_deposit = {
            "dtheta": {"sfc_flux": f["hfx"], "sfc_rho1": rho1,
                       "sfc_fac": float(SASE_CP_AIR)},
            "dqv": {"sfc_flux": f["qfx"], "sfc_rho1": rho1},
        }
        mixed: dict[str, cp.ndarray] = {}
        vent_deposited = 0
        k_heat = k_water = kv
        thick_heat = thick_water = dzf
        if kv is not None and pbl_budget.air_density_applies(cfg):
            k_heat, thick_heat, k_water, thick_water = pbl_budget.mass_coordinates(
                kv, dzf, atmosphere["rho"], atmosphere["qv"], rho1)
        for name, field in (("dtheta", theta), ("dqv", atmosphere["qv"]),
                            ("dqc", atmosphere["qc"]),
                            ("dqi", atmosphere["qi"])):
            if km_h is not None:
                # S3-6e governed scalar channel: K_h = km_h/Pr_t(f),
                # the SAME governed horizontal diffusivity the momentum
                # stress and e-transport used (authority scalar_hmix)
                # over the S3-6g blended Prandtl number.
                tend = launch_scalar_mix(
                    field, kh_field=km_h, kh_fac=1.0 / pr_t,
                    dx=cfg.dx, dy=cfg.dy, flux=flux)
            else:
                tend = launch_scalar_mix(
                    field, state.e_sgs, kh_coef=kh_coef, dx=cfg.dx,
                    dy=cfg.dy, flux=flux)
            if kv is not None:
                # Split scalar channel, vertical half (S3-6c): advance
                # s* = s + dt*T_h in the tendency buffer, solve the
                # implicit K_v/Pr_t(f) vertical diffusion in place
                # (S3-6g blended Prandtl number), and return to rate
                # form (s_new - s)/dt.  S3-11b: the theta/qv rows
                # additionally carry the fused surface scalar-flux
                # deposit (sfc_deposit above) applied to the bottom
                # rhs before the sweep.  No floor: the M-matrix max
                # principle bounds the flux-free rows by their own
                # extrema, and the deposited bottom row by the
                # physical boundary flux (moisture cannot go negative
                # here -- a negative QFX can only drain the qv the
                # column actually holds, at the surface, as in YSU).
                tend *= DTYPE(dt)
                tend += field
                k_mass, thick = (k_heat, thick_heat) if name == "dtheta" else (k_water, thick_water)
                if name in vent_rows:
                    # SASE-M2 deposit seam (S4-5; spec C1-C3, binding):
                    # the EXPLICIT flux-form RHS deposit
                    # phi*[k] += (Fs[k] - Fs[k+1])*dt/(rho1*thick_k)
                    # lands on the pre-solve state HERE, BEFORE the
                    # implicit sweep -- the registered deposit-then-
                    # solve order generalizing SFC_SCALAR_FLUX =
                    # "explicit-deposit-v1" (the S3-11a seam two lines
                    # below rides the same order).  It is NOT inside
                    # sase_split_step (the ledger theorem reads theta
                    # read-only) and NOT a Thomas row: the solver's
                    # pinned max principle is exactly what non-local
                    # transport must be free to violate, and the Thomas
                    # kernels stay untouched.  qi takes no deposit
                    # (authority scope: theta/qv/qc only).
                    launch_vent_deposit(tend, vent_rows[name], vent_scale,
                                        rho1, dt=dt, dz_col=thick)
                    vent_deposited += 1
                launch_implicit_vertical_diffusion(
                    tend, k_mass, dt=dt, kfac=1.0 / pr_t, dz_col=thick,
                    **sfc_deposit.get(name, {}))
                # SPLIT SUBGRID-FLUX DIAGNOSTIC, K_v channel
                # (output-only).  EXACTLY HERE and nowhere else: the
                # solve holds its face coefficients in per-thread
                # registers and materializes no flux, so the flux is
                # recovered from the POST-SOLVE field -- which backward
                # Euler is the right state to evaluate the operator at --
                # and ``tend`` is that field for exactly the one line
                # between the solve returning and the conversion back to
                # rate form below.  READ-ONLY in ``tend``/kv/dzf/rho1 and
                # placed AFTER the state-affecting launch, so it cannot
                # perturb the state.  Same kfac the solve just used, so
                # the recorded flux is the solver's own; same rho1 the
                # vent channel above rides, so the two are summable.
                if flux_diag is not None and name in _SASE_FLUX_DIAG_ROWS:
                    key, fac = _SASE_FLUX_DIAG_ROWS[name]
                    launch_diff_flux_diag(
                        tend, k_mass, rho1, flux_diag[key],
                        kfac=1.0 / pr_t, fac=fac, dz_col=thick)
                tend -= field
                tend *= inv_dt
            mixed[name] = tend
        # S4-5b Item 4c: every DIAGNOSED venting row must have been
        # deposited.  A future edit that reintroduces a branch where the
        # limb is computed and its deposit skipped fails here instead of
        # running an inert limb for a whole simulation.
        if vent_deposited != len(vent_rows):
            raise RuntimeError(
                f"SASE-M2 deposit dropped: {vent_deposited} of "
                f"{len(vent_rows)} diagnosed venting rows reached "
                f"launch_vent_deposit")
        # Dissipative-heat deposit (step 6): heat/(dt*cp*exner) K s-1.
        heat *= inv_dt / DTYPE(c.CP)
        heat /= atmosphere["exner"]
        mixed["dtheta"] += heat
        rates = {"du": du, "dv": dv, **mixed}
        try:
            # The forensic set is exactly the closure's LOWER BOUNDARY
            # CONDITION plus the two thermodynamic fields its surface
            # density reads -- the fields another component produced
            # this step and the closure only consumes.  e_sgs is
            # deliberately absent: the closure owns it, so its state is
            # not evidence about a producer.
            validate_sase_tendencies(
                {**rates, "dw": dw}, grid_id=cfg.grid_id,
                producer_inputs={
                    "ust": f["ust"], "wspd": f["wspd"], "hfx": f["hfx"],
                    "qfx": f["qfx"], "dz1": dzf[0],
                    "p1": atmosphere["p_interface"][0],
                    "t1": atmosphere["temperature"][0]})
        except FloatingPointError:
            self.sase_nan_guard_fires += 1
            raise
        # The atmosphere supplies a zero ice placeholder when the state
        # has no ice species. Do not publish a held category for it.
        coupled_rates = {name: value for name, value in rates.items()
                         if name != "dqi" or getattr(state, "qi", None) is not None}
        pbl = self._couple_pbl_slot(cfg, {**coupled_rates, "dw": dw},
                                    state=state, atmosphere=atmosphere)
        pbl.rw = couple_sase_w_tendency(state, cfg, dw)
        self.pbl_tendencies = pbl
        self.last_sase_ledger = ledger

    def _sase_output_pblh(self) -> cp.ndarray:
        """Per-column bulk-Richardson BL height for history output (S3-9d).

        OUTPUT-ONLY seam: with ``turb_scheme='sase'`` the YSU slot never
        runs, so ``fields['pblh']`` stays at its ``initialize_physics``
        constant -- the value sfclay's convective-velocity term was
        calibrated against for this configuration.  Rewriting that field
        with the live z_i would change the surface-layer physics, so the
        history PBLH is computed HERE instead, from the CURRENT state at
        frame-build time, with the split step's own per-column kernel
        (:func:`launch_bulk_richardson_zi`; its interior mean is the
        ledger's ``zi`` diagnostic) on inputs that mirror
        ``_prepare_atmosphere``'s destagger and layer thicknesses.
        """
        state = self.state
        theta = cp.ascontiguousarray(state.total_theta())
        u = cp.ascontiguousarray(0.5 * (state.u[:, :, :-1]
                                        + state.u[:, :, 1:]))
        v = cp.ascontiguousarray(0.5 * (state.v[:, :-1, :]
                                        + state.v[:, 1:, :]))
        if getattr(state, "_moving_frame_velocity", None):
            from woof.moving_frame import ground_relative_components
            u, v = ground_relative_components(state, u, v)
        phb = state.phb
        phb3 = phb[:, None, None] if phb.ndim == 1 else phb
        z_interface = (phb3 + state.php) / DTYPE(c.G)
        dz = cp.ascontiguousarray(z_interface[1:] - z_interface[:-1])
        return launch_bulk_richardson_zi(u, v, theta, dz_col=dz)

    def _run_surface_ocean(self, atmosphere, cfg):
        from woof.core.surface_ocean import launch_ocean_step
        forcing = dict(self.fields)
        forcing.update(uair=cp.ascontiguousarray(atmosphere["u"][0]),
                       vair=cp.ascontiguousarray(atmosphere["v"][0]),
                       f=self.state.f, hfx=pbl_budget.ocean_heat_flux(
                           self.state, cfg, self.fields, atmosphere["p_interface"][0]))
        if "om_tmp" in self.fields:
            forcing["rhoair"] = cp.ascontiguousarray(atmosphere["rho"][0])
        if "ice_volume" in self.fields:
            forcing["tsk"] = self.fields["sst"]
        launch_ocean_step(forcing, dt=self.bldt_seconds, gamma=cfg.oml_gamma,
                          relaxation_time=cfg.oml_relaxation_time, dx=cfg.dx, dy=cfg.dy,
                          ocean_timestep_minutes=cfg.omdt)
        from woof.ocean.seaice import reconcile_ocean
        reconcile_ocean(self.fields, cfg, dt=self.bldt_seconds)

    def bind_spp_patterns(self, patterns: Mapping[str, cp.ndarray]) -> None:
        """Borrow one member's patterns after its stochastic timestep update.

        Pattern spectra and restart state belong to the provider. The driver
        retains array references only; disabled consumers allocate no arrays.
        """
        expected = {key for key, enabled in self._spp_flags.items() if enabled}
        if set(patterns) != expected:
            raise ValueError(
                f"SPP pattern keys must match enabled consumers {sorted(expected)}; "
                f"got {sorted(patterns)}")
        device = self.state.u.device.id
        for key, value in patterns.items():
            if (not isinstance(value, cp.ndarray)
                    or value.dtype != np.dtype("float32")
                    or tuple(value.shape) != self._spp_shapes[key]):
                raise ValueError(
                    f"SPP {key} must be float32 with shape {self._spp_shapes[key]}")
            if value.device.id != device:
                raise ValueError(f"SPP {key} belongs to a different member device")
        self.spp_patterns = dict(patterns)

    def compute(self, state: DomainState,
                cfg: RunConfig) -> PhysicsTendencies:
        """Run due physics at time t and return the held RK3 tendencies."""
        if state is not self.state:
            raise ValueError("PhysicsDriver is attached to a different state")
        for key, enabled in self._spp_flags.items():
            if int(getattr(cfg, f"spp_{key}")) != enabled:
                raise ValueError("SPP flags cannot change after physics initialization")
            if enabled and key not in self.spp_patterns:
                raise ValueError(
                    f"spp_{key}=1 requires a member pattern before physics.compute")
        # Complete any exceptional in-flight expiry before constructing this
        # step.  Normal compute() calls finalize the mask immediately after
        # composing the prior/current RK target, so this is a cheap invariant
        # guard for direct users and restored synthetic states.
        if cfg.cu_physics and self._cu_expiry_pending:
            self.finish_step()
        # GFS v17 order (woof.core.gfs_physics_order): this step's PBL+drag rates and deep
        # momentum, held by reference for this call only.
        self._gfs_pbl_rates = None
        self._gfs_deep_momentum = None
        reset_hold = getattr(
            getattr(self, "cumulus_callable", None), "reset_pbl_height_hold", None)
        if reset_hold is not None:
            reset_hold()
        now = float(state.elapsed_seconds)
        # A driver assembled without __init__ (the carrier-contract tests'
        # partial drivers) has no strict carrier, as a default process.
        if (getattr(self, "_wrf_rthraten", None) is not None
                and self._wrf_rthraten_coupled):
            self._wrf_rthraten[...] = self.radiation_theta_forcing()
            self._wrf_rthraten_coupled = False
        # ITIMESTEP counts from THIS DOMAIN's activation, not from the
        # experiment's start.  They differ only for a domain that
        # activates late, and for one of those the difference decides
        # whether its FIRST step runs radiation: WRF's mandatory
        # itimestep == 1 call is what seeds GLW/SWDOWN/GSW before the
        # land surface consumes them.  Read from the state because that
        # is where the tick authority publishes it
        # (woof.core.state.refresh_model_time); absent, the domain
        # started with the run and the two readings are identical.
        epoch = float(getattr(state, "domain_start_offset", 0.0) or 0.0)
        itimestep = int(np.floor((now - epoch) / cfg.dt + 0.5)) + 1
        atmosphere = _prepare_atmosphere(state)
        if cfg.afwa_diag_opt:
            from woof.core.afwa_diagnostics import capture_atmosphere as capture_afwa
            capture_afwa(state, cfg, atmosphere)
        if cfg.p_lev_diags or cfg.z_lev_diags:
            from woof.core.level_output import capture_atmosphere
            capture_atmosphere(state, cfg, atmosphere)

        from woof.core.solar_diagnostics import prepare as prepare_solar
        prepare_solar(state,cfg,atmosphere)
        # P_HYD, the history row of the hydrostatic pressure the physics
        # reads; a driver assembled without it (partial test drivers, or an
        # atmosphere stub without pressure) publishes nothing.
        if "p_hyd" in self.fields and "pressure" in atmosphere:
            self.fields["p_hyd"][...] = atmosphere["pressure"]
        # Only rates this driver allocated (a partial test driver has none).
        coupled = [name for name in getattr(self, "pbl_history_rates", PBL_HISTORY_RATES)
                   if name in getattr(self, "fields", {})]
        if cfg.bl_pbl_physics and coupled:
            weight = (state.c1h[:, None, None] * state.total_mu()[None]
                      + state.c2h[:, None, None])
            for name in coupled:
                self.fields[name] *= weight

        # WRF solve_em ordering: radiation precedes surface/PBL physics.
        self.stepra = _physics_interval_steps(self.radt_minutes, cfg.dt)
        # ADAPTIVE CLOCK OVERRIDE.  None on every fixed-dt run, so the
        # predicate below is reached unchanged and nothing moves.
        #
        # It exists because BOTH inputs to that predicate stop meaning
        # what they say once dt varies: `itimestep` is reconstructed a few
        # lines up as elapsed/cfg.dt, which is not the step count when the
        # steps were different sizes, and `stepra` is re-derived from the
        # current dt on every call.  A phase condition on two drifting
        # numbers fires irregularly -- measured at a 373 s interval
        # against a 358 s target, and at 660 s when stepra was frozen
        # instead.  woof's carrier contract notices; WRF, which has no
        # such contract, does not.
        #
        # woof.core.adaptive_clock decides on elapsed MODEL TIME and puts
        # the answer here.  Radiation should follow the sun, not a step
        # counter that no longer counts steps.
        override = getattr(self, "radiation_due_override", None)
        if override is None:
            radiation_due = _radiation_step_due(
                itimestep, self.stepra, self.radt_minutes, cfg.ra_call_offset)
        else:
            radiation_due = bool(override)
        if getattr(self, "force_radiation_next_step", False):
            # A driver rebuilt mid-run (a spawn or a move) has no radiation
            # call behind it: woof.runtime.rebuild_child_driver_from_land_state.
            radiation_due = True
            self.force_radiation_next_step = False
        eclipse = getattr(self, "eclipse", None)
        # WRF computes private Solar_step geometry each step under FARMS,
        # but only radiation consumes it or publishes ECOBSC/ECMASK/track
        # (module_radiation_driver.F:2940-2950). Skip the unused evaluations.
        if eclipse is not None and radiation_due:
            eclipse.update(state,cfg)
        if eclipse is not None and not eclipse.ready():
            radiation_due = True  # Cold cache needs its first undimmed producer.
        if radiation_due:
            if (self.cam_ozone is not None
                    and self.cam_ozone.mode == "root-climatology"):
                atmosphere = _prepare_atmosphere(state)
                ozone = self.cam_ozone.evaluate(atmosphere["pressure"], state.elapsed_seconds)
                if isinstance(ozone, cp.ndarray):
                    cp.copyto(self.o3rad, ozone)       # worked out on the card
                else:
                    self.o3rad.set(ozone)
                self.call_counts["cam_ozone"] += 1
                self.carriers.declare("o3rad", source="cam_ozone",
                                      model_time=state.elapsed_seconds)
            if radiation_enabled(cfg):
                if atmosphere is None:
                    atmosphere = _prepare_atmosphere(state)
                self._run_radiation(atmosphere, state, cfg)
                self.call_counts["radiation"] += 1
                if (self.cam_ozone is not None
                        and self.cam_ozone.mode == "legacy-root"):
                    from woof.core.radiation_composition import legacy_radiation_adapter
                    legacy = legacy_radiation_adapter(self.radiation_callable)
                    # Device to device: the adapter keeps its field on the
                    # card and a host round trip would copy the same bytes.
                    import cupy as _cp
                    _cp.copyto(self.o3rad, legacy.o33d_device())
                    legacy.o33d_share(self.o3rad)
                    self.call_counts["cam_ozone"] += 1
                    self.carriers.declare("o3rad", source="cam_ozone",
                                          model_time=state.elapsed_seconds)

        if self.swint is not None and not radiation_due:
            # WRF swint_opt = 1, the every-step half: the surface shortwave
            # at the current sun from the fit the last radiation call
            # stored (module_radiation_driver.F:2422-2440).  A radiation
            # step evaluated it inside _run_radiation already.
            self.swint.between_calls(
                self.fields, elapsed_seconds=float(state.elapsed_seconds))

        if self.farms is not None:
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            self.farms.every_step(self, *radiation_total_ice(self._with_cumulus_clouds(atmosphere), state), cfg)

        # radiation_driver.F:3195-3243 integrates the held boundary fluxes
        # every model step, even when the wrapper did not run this step.
        self.accumulate_radiation_boundary_fluxes(cfg)
        if cfg.sst_update:
            self.surface_analysis.advance(self.fields, now)

        if getattr(cfg, "sst_skin", 0):
            # WRF module_surface_driver.F:1792-1820, before SFCLAY/LSM.
            # HFX/QFX/UST are the held fields from their previous call.
            from woof.core.kernels import get_kernel
            f = self.fields
            names = ("xland", "glw", "gsw", "hfx", "qfx", "tsk", "ust",
                     "emiss", "sst", "dtw", "sstsk")
            args = tuple(f[name] for name in names) + (f["tslb"][0],)
            n = f["tsk"].size
            from woof.numerics import is_strict
            if not is_strict():
                if atmosphere is None:
                    atmosphere = _prepare_atmosphere(state)
                args = args[:3] + (self._skin_heat_with_rain(atmosphere, state, cfg),) + args[4:]
            get_kernel("sstskin", "sstskin_column")(
                ((n + 127) // 128,), (128,),
                args + (DTYPE(cfg.dt), DTYPE(5.67051e-8),
                        np.int32(cfg.sst_update), np.int32(n)))

        # WRF module_surface_driver.F:1823-1832, before cadence and LSM.
        # TMNUPDATE takes the model dt, not the held surface/PBL interval.
        if cfg.tmn_update == 1:
            from woof.core.tmn_update import advance
            advance(self.fields, start_time=self.tmn_start_time,
                    elapsed_seconds=now, dt=cfg.dt)

        # module_first_rk_step_part1.F:181-185 clears tracer_tend before
        # pbl_driver's cadence predicate. Skipped calls contribute zero,
        # including the first step after a checkpoint or native restart.
        self._reset_step_tracer_tendencies(cfg)

        # WRF fixed-dt surface/PBL cadence: the mandatory ITIMESTEP=1 call
        # is followed by calls where MOD(ITIMESTEP, STEPBL) == 0.
        from woof.core.multirate import (
            pbl_after_eval as _mr_pbl_after_eval,
            pbl_apply_extrap as _mr_pbl_apply_extrap,
            pbl_restore_curr as _mr_pbl_restore_curr,
            pbl_step_decision as _mr_pbl_decision,
            pbl_steps as _mr_pbl_steps,
        )
        _mr_pbl_active = _mr_pbl_steps() > 1
        if _mr_pbl_active and self.surface_enabled:
            _mr_pbl_due, _mr_dtbl = _mr_pbl_decision(self, float(cfg.dt), now, cfg=cfg)
            if _mr_pbl_due:
                self.bldt_seconds = _mr_dtbl
                _mr_pbl_restore_curr(self)
        else:
            _mr_pbl_due = _surface_pbl_step_due(
                itimestep, self.stepbl, cfg.bldt,
                getattr(self, "surface_pbl_due_override", None))
        if self.surface_enabled and _mr_pbl_due:
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            # WRF surface_driver refreshes PSFC from P8W(kts) before its
            # surface-layer/LSM SELECT CASE blocks, including configurations
            # without Noah (module_surface_driver.F:1981-1997).
            self.fields["psfc"][...] = atmosphere["p_interface"][0]
            # Dispatch on the selector VALUE, never on its truthiness: an
            # unrouted value raises here instead of silently running Noah
            # for RUC/Noah-MP or YSU for MYNN.
            dispatch = resolve_physics_dispatch(cfg)
            sfclay_method = dispatch["sf_sfclay_physics"]
            ocean = getattr(self, "ocean", None)
            if ocean is not None:
                ocean.surface_roughness(self.fields["znt"], self.fields["ust"],
                                        ice=self.fields.get("xice"))
            if sfclay_method is not None:
                getattr(self, sfclay_method)(atmosphere, cfg)
                self.call_counts["sfclay"] += 1
            if ocean is not None:
                ocean.surface_roughness(self.fields["znt"], self.fields["ust"], ice=self.fields.get("xice"))
            if self.tc_surface is not None:
                self.tc_surface.exchange(atmosphere, self.fields, self.sfclay_result)
            land_method = dispatch["sf_surface_physics"]
            if self.fog_settling is not None and sfclay_method is not None:
                rainbl = None
                if land_method is not None:
                    self.fields["rainbl"] += self._pending_rainbl
                    self._pending_rainbl[...] = 0.0
                    rainbl = self.fields["rainbl"]
                self.fog_settling.surface(
                    self.fields, atmosphere, dtbl=float(self.bldt_seconds),
                    rainbl=rainbl)
            if land_method is not None:
                # THE ANALYTIC COSZEN PROVIDER, on the radiation cadence a
                # radiation call would have used.  Radiation-free Noah-MP
                # has no other writer for this carrier, and a carrier
                # written once is a carrier that stops answering to the sun
                # after its first minute.
                # THE FIRST STEP OF A DRIVER IS NOT ALWAYS ITIMESTEP 1.
                # WRF's mandatory itimestep == 1 radiation call is what
                # seeds GLW/SWDOWN/GSW before the land surface consumes
                # them, and `itimestep` above counts from the domain's
                # activation -- so a driver that BEGINS mid-run starts at
                # whatever phase of the radiation cadence its model time
                # lands on, and may not be due again for most of an
                # interval.  A DA cycle leg is exactly that driver: it is
                # built fresh on an analysis state, its carriers are
                # seeded UNWRITTEN because radiation is their producer,
                # nothing else writes them, and the contract refused at
                # the leg's first surface call with no producer in sight.
                # A checkpoint resume never hit it, because a checkpoint
                # restores the carriers and their provenance.
                #
                # So the producer runs when a CONSUMED carrier is still
                # unsourced and a radiation call could write it -- the
                # same remedy as the legacy-checkpoint refresh below,
                # decided on the contract's own record rather than on how
                # the driver was assembled.  A configuration whose
                # radiation cannot write the missing carrier (no longwave
                # scheme under a GLW-consuming land surface) does not
                # reach here: its GLW is a declaration, which is a source,
                # and the config door refuses it undeclared.
                if (self.carriers is not None and not radiation_due
                        and radiation_enabled(cfg)
                        and self.carriers.unsourced_consumed(
                            int(cfg.sf_surface_physics))):
                    self.carriers_need_producer_refresh = True
                # LEGACY-CHECKPOINT PRODUCER REFRESH.  A resume from a
                # pre-contract checkpoint knows the carrier VALUES and
                # nothing about their provenance, so the producers are
                # rerun once here, before anything consumes them.  Costs
                # one off-cadence radiation call on the first step after
                # such a resume and nothing thereafter.
                if self.carriers_need_producer_refresh:
                    if radiation_enabled(cfg):
                        self._run_radiation(atmosphere, state, cfg)
                        self.call_counts["radiation"] += 1
                    self.carriers_need_producer_refresh = False
                if (not radiation_enabled(cfg)
                        and "coszen" in self.fields
                        and self.noahmp_geometry is not None
                        and _radiation_step_due(
                            itimestep, self.stepra, self.radt_minutes,
                            cfg.ra_call_offset)):
                    self._update_analytic_coszen(state, cfg)
                # The urban models' DECLIN/COSZEN/HRANG, held between
                # radiation calls exactly as WRF's radiation driver holds
                # them (module_radiation_driver.F:1188-1208).
                if self.urban_coupler is not None:
                    from woof.core.solar import solar_period_seconds
                    if radiation_due:
                        self.urban_coupler.update_solar(
                            now, solar_period_seconds(cfg, self.radt_seconds))
                        if ("swddir" in self.fields
                                and not self._swdd_from_scheme):
                            self.urban_coupler.split_shortwave(
                                self.fields, ht=self.state.ht)
                    elif self.urban.solar.model_time is None:
                        # A resumed or mid-run driver holds nothing yet:
                        # rebuild the geometry of the radiation call the
                        # unbroken run made last, so a resume continues
                        # the same held sun rather than a fresher one.
                        last = max(1, itimestep - (
                            (itimestep - 1 - cfg.ra_call_offset)
                            % max(int(self.stepra), 1)))
                        self.urban_coupler.update_solar(
                            epoch + (last - 1) * float(cfg.dt),
                            solar_period_seconds(cfg, self.radt_seconds))
                # THE CARRIER CONTRACT, at the one instant that is
                # downstream of every way a driver can be built: a config
                # load, a direct initialize_physics call, a restart, a DA
                # analysis.  The config-load guards are the friendly early
                # word; this is the authority.
                if self.carriers is None:
                    raise CarrierContractError(
                        "this PhysicsDriver was assembled without a "
                        "surface-radiation carrier contract, and "
                        f"sf_surface_physics={int(cfg.sf_surface_physics)} "
                        "is about to consume radiative carriers.  "
                        "initialize_physics builds one; a driver built "
                        "another way must pass carriers=CarrierContract(...) "
                        "and declare each carrier's source.  Skipping the "
                        "contract is not a way to run without one -- it is "
                        "the defect the contract closes."
                    )
                self.carriers.check_before_consumption(
                    sf_surface_physics=int(cfg.sf_surface_physics),
                    fields=self.fields, model_time=now,
                    radiation_interval_seconds=float(self.radt_seconds),
                    timestep_seconds=float(cfg.dt))
                # WRF's slope_rad: SWDOWN and GSW become the flux on the
                # local slope for the land surface, and go back to the flat
                # values after it (module_surface_driver.F:1920-1936,
                # :4461-4481).
                topo_save = (self.topo_shortwave.before_land()
                             if self.topo_shortwave is not None else None)
                # WRF's lake call consumes the same accumulated rain as the
                # LSM. The LSM clears its input, so retain it before dispatch.
                lake_precipitation = (
                    self.fields["rainbl"] + self._pending_rainbl
                    if self.lake is not None else None)
                hydro = getattr(self, "hydro", None)
                meter = getattr(self, "hydro_cost", None) if hydro is not None else None
                if hydro is not None:
                    # Cost meter: CUDA event records only, no device sync.
                    if meter is not None:
                        meter.before_lsm_start()
                    hydro.before_lsm()
                    if meter is not None:
                        meter.before_lsm_end()
                from woof.ocean.seaice import capture_precipitation, step as seaice_step
                capture_precipitation(self, atmosphere)
                getattr(self, land_method)(atmosphere, cfg, itimestep)
                seaice_step(self, atmosphere, cfg)
                if self.tc_surface is not None:
                    self.tc_surface.spray(atmosphere, self.fields)
                if hydro is not None:
                    if meter is not None:
                        meter.advance_start()
                    hydro.advance(self.bldt_seconds)
                    if meter is not None:
                        meter.advance_end()
                self.accumulate_surface_energy(cfg)
                if int(cfg.sf_surface_physics) in \
                        LAND_SURFACE_SFCDIAGS_SCHEMES:
                    self._refresh_surface_diagnostics(
                        atmosphere, native_q2=WRF_EXACT and bool(
                            cfg.use_theta_m or cfg.km_opt == 5))
                if self.urban_coupler is not None:
                    # The urban 2 m / 10 m overrides, after SFCDIAGS and
                    # before the PBL (module_surface_driver.F:3001-3035
                    # Noah, :3383-3423 Noah-MP).
                    self.urban_coupler.after_surface_diagnostics(
                        self.fields, atmosphere, cfg)
                if dispatch["sf_ocean_physics"] is not None:
                    getattr(self, dispatch["sf_ocean_physics"])(atmosphere, cfg)
                if self.lake is not None:
                    self.lake.step(self.fields, atmosphere,
                                   dt=self.bldt_seconds,
                                   precipitation=lake_precipitation)
                self.call_counts["noah"] += 1
                if topo_save is not None:
                    self.topo_shortwave.after_land(topo_save)
            if land_method is None and self.tc_surface is not None:
                self.tc_surface.spray(atmosphere, self.fields)
            if land_method is None and dispatch["sf_ocean_physics"] is not None:
                getattr(self, dispatch["sf_ocean_physics"])(atmosphere, cfg)
            if dispatch["sf_sfclay_physics"] is not None:
                # WRF's common post-surface writer, after LSM/urban Q2 and
                # before the PBL (module_surface_driver.F:4443-4457).
                # Omitting it published the uncapped Noah flux inversion.
                if int(cfg.sf_surface_physics) == 3:
                    # The fork diagnostic set applies the final Q2 bound
                    # to water too, after the lake writer (:4117-4127).
                    surface_humidity.cap_surface_q2(
                        self.fields["q2"], atmosphere["qv"][0],
                        self.fields["xland"], xp=cp,
                        include_water=cfg.ruc_2m_diagnostic == "log_profile")
                else:
                    surface_humidity.cap_land_q2(
                        self.fields["q2"], atmosphere["qv"][0],
                        self.fields["xland"], xp=cp)
            # SURFACE-MOISTURE LEDGER (opt-in, off by default).  Placed here
            # because this is the instant after the FINAL writer of Q2 has
            # run and before the PBL scheme can touch the column, which is
            # the only point where "who wrote Q2, from what" has a single
            # answer.  Attaching a ledger does not change a single physics
            # field; an unattached driver never reaches this branch.
            if self.surface_moisture_ledger is not None:
                self.surface_moisture_ledger.capture(
                    fields=self.fields, atmosphere=atmosphere,
                    model_time=now,
                    sf_sfclay_physics=int(cfg.sf_sfclay_physics),
                    sf_surface_physics=int(cfg.sf_surface_physics))
            pbl_method = dispatch["bl_pbl_physics"]
            if pbl_method is not None:
                hold = getattr(
                    getattr(self, "cumulus_callable", None), "hold_pbl_height", None)
                if hold is not None:
                    hold(self.fields["pblh"])
                if int(getattr(cfg, "sf_urban_physics", 0) or 0) in (2, 3):
                    # BEP and BEM hand every column's heat over as level sources, which WOOF_PBL_LAND_HEAT corrects too.
                    from woof.core import heat_sources
                    if heat_sources.buildings_apply(cfg):
                        heat_sources.buildings(cfg, self.urban.pbl_terms, self.fields, atmosphere)
                # WRF's land heat reaches the schemes that diffuse theta short by the ground's Exner function
                # (woof.core.pbl_budget): they read the corrected plane, every other reader the energy flux.
                energy_flux = self.fields["hfx"] if pbl_budget.land_heat_applies(cfg) else None
                if energy_flux is None:
                    getattr(self, pbl_method)(atmosphere, cfg)
                else:
                    self.fields["hfx"] = pbl_budget.land_heat_flux(
                        cfg, energy_flux, self.fields["xland"], self.fields["lakemask"], atmosphere["p_interface"][0],
                        pbl_budget.land_heat_plane(self.state, energy_flux), ht=getattr(self.state, "ht", None))
                    try:
                        getattr(self, pbl_method)(atmosphere, cfg)
                    finally:
                        self.fields["hfx"] = energy_flux
                # "ysu" is the historical name of the PBL-slot counter and
                # every consumer reads it, so every PBL scheme increments
                # it.  SASE additionally carries its own key, which exists
                # only when SASE is active -- the shim gate that proves
                # YSU was not silently run in its place reads the pair.
                self.call_counts["ysu"] += 1
                if self.sase_active:
                    self.call_counts["sase"] += 1
            else:
                self.pbl_tendencies = PhysicsTendencies.zeros(
                    state, shared_zero_components=inactive_les_tendency_components(cfg))

        if _mr_pbl_active and self.surface_enabled:
            if _mr_pbl_due:
                _mr_pbl_after_eval(self, now)
            else:
                _mr_pbl_apply_extrap(self, now)

        # Ocean time follows each atmosphere step, independently of STEPBL.
        ocean = getattr(self, "ocean", None)
        if ocean is not None:
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            ocean.atmosphere_step(self.fields, atmosphere, now, float(cfg.dt))

        # WRF fire_driver follows surface/PBL and precedes cumulus on every
        # atmospheric step, independently of the surface/PBL call cadence.
        if self.fire is not None:
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            self.fields["psfc"][...] = atmosphere["p_interface"][0]
            if (cfg.fmoist_run and cfg.sf_sfclay_physics == 0
                    and cfg.sf_surface_physics == 0):
                # No surface package writes T2/Q2 in this configuration.
                # The original zero-K allocation is an invalid moisture
                # forcing. Diagnose the no-exchange near-ground proxy
                # from the current atmospheric column before consumption.
                from woof.core.sfire_ideal import diagnose_moisture_surface
                diagnose_moisture_surface(atmosphere, state.cf1, state.cf2,
                                          state.cf3, self.fields)
            # Fuel moisture takes the rain since its last call from the
            # run's totals, so an emptied bucket must not lower them.
            from woof.core.bucket_totals import physics_total
            fire_surface = dict(self.fields,
                rainc=self._zero_accumulator() if self.rainc is None
                else physics_total(state, "rainc", self.rainc),
                rainnc=physics_total(state, "rainnc", self.microphysics.rainnc))
            th, qv = self.fire.advance(state, cfg, atmosphere, now, float(cfg.dt), fire_surface)
            from woof.core.sfire_coupler import _launch as fire_launch
            fire_launch("sfire_stage_tendencies", th.size,
                (th, qv, state.msft, self.fire_tendencies.rtheta, self.fire_tendencies.rqv,
                 np.int32(th.size), np.int32(state.mup.size), np.int32(state.has_msf)))
            self.call_counts["fire"] += 1

        # WRF cumulus follows the PBL call and its rates are held until the
        # next STEP* event, exactly like radiation.
        # ADAPTIVE CLOCK OVERRIDE, on radiation's terms and for radiation's
        # reason (see the block above the radiation predicate).  None on
        # every fixed-dt run, so the predicate below is reached unchanged
        # and nothing moves.
        cu_override = getattr(self, "cumulus_due_override", None)
        if cfg.cu_physics == 99:
            from woof.core.cu99_launch import plan_step
            cu_plan = plan_step(elapsed=now, epoch=epoch, dt=cfg.dt,
                clock_dt=getattr(cfg, "clock_dt", 0.0),
                cudt_minutes=self.cudt_minutes, due_override=cu_override)
            self.stepcu = cu_plan.stepcu
            cumulus_due = cu_plan.due
        elif cu_override is None:
            self.stepcu = _physics_interval_steps(self.cudt_minutes, cfg.dt)
            cumulus_due = _cumulus_step_due(
                itimestep, self.stepcu, self.cudt_minutes)
        else:
            self.stepcu = _physics_interval_steps(self.cudt_minutes, cfg.dt)
            cumulus_due = bool(cu_override)
        # GFS v17 order: deep convection reads the step start advanced by the summed
        # radiation + PBL + drag rates (woof.core.gfs_physics_order); WRF order reads the
        # step start itself.
        gfs_order = getattr(cfg, "physics_order", "wrf") == "gfs_v17"
        deep_atmosphere = None
        if gfs_order and (cfg.cu_physics or getattr(cfg, "shcu_physics", 0)):
            from woof.core import gfs_physics_order
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            deep_atmosphere = gfs_physics_order.after_pbl_and_drag(
                atmosphere, float(cfg.dt), pbl_rates=self._gfs_pbl_rates,
                radiation_theta=self.radiation_theta_forcing())
        if cfg.cu_physics and cumulus_due:
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            # WRF's cumulus driver early-returns on non-due steps
            # (module_cumulus_driver.F:830-864, RETURN at :863), so the
            # W0AVG running mean at the top of KF_eta_CPS
            # (module_cu_kfeta.F:232-250) advances exactly once per STEPCU
            # due event -- immediately before the per-column NCA skip test
            # at :410, so held columns still refresh their trigger memory.
            # (Controller re-adjudication 2026-07-16: the T1 every-step
            # hook cadence misread the driver; v4.6.1 source wins.)
            history_hook = getattr(
                self.cumulus_callable, "update_trigger_history", None)
            if history_hook is not None:
                history_hook(state=state, cfg=cfg)
                self.call_counts["cumulus_history"] += 1
            self._run_cumulus(atmosphere if deep_atmosphere is None else deep_atmosphere,
                              state, cfg)
            self.call_counts["cumulus"] += 1

        from woof.core.cam5_coupling import selected as cam_selected
        if cam_selected(cfg):
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            from woof.core.cam5_runtime import before_compose
            before_compose(self, atmosphere, state, cfg)
        if getattr(cfg, "shcu_physics", 0) in (1, 3, 4, 5, 6):
            if atmosphere is None:
                atmosphere = _prepare_atmosphere(state)
            from woof.core.shallow_runtime import before_compose as shallow_before_compose
            shallow_atmosphere = atmosphere
            if deep_atmosphere is not None:
                # GFS v17 order: shallow convection reads deep convection's input advanced
                # by deep convection's rates.
                from woof.core import gfs_physics_order
                shallow_atmosphere = gfs_physics_order.after_deep(
                    deep_atmosphere, float(cfg.dt),
                    cu_rates=self.cu_rates if cfg.cu_physics else None,
                    momentum=self._gfs_deep_momentum)
            shallow_before_compose(self, shallow_atmosphere, state, cfg)
        self.couple_cumulus_history(state, cfg)
        if getattr(self, "_wrf_rthraten", None) is not None:
            self.radiation_tendencies = couple_column_tendencies(
                state, cfg, rtheta=self._wrf_rthraten,
                shared_zero_components=("ru", "rv", "rqv", "rqc"))
            mass = (state.c1h[:, None, None] * state.total_mu()[None]
                    + state.c2h[:, None, None])
            self._wrf_rthraten *= mass
            self._wrf_rthraten_coupled = True
        self._compose_tendencies(cfg)
        if self.wind_farm is not None and self.wind_farm.scheme == "gad":
            self.wind_farm.apply_gad(atmosphere, state, cfg, self.tendencies)
        # WRF advances the cumulus precipitation/NCA clock before its later
        # microphysics call (solve_em.F:3558-3571 vs :3689-3720).  Running it
        # after compose preserves this step's pre-expiry RK forcing, while
        # finish_step() inside the advance clears raw KF rates before
        # Morrison can consume them.
        if cfg.cu_physics:
            self._advance_cumulus_clock(state, cfg)
        return self.tendencies

    def set_forcing(self, **fields) -> None:
        """Update externally supplied surface/radiation forcing in place.

        ``gsw`` is in the allowed set and was not: RUC reads the NET
        shortwave rather than SWDOWN, so an offline-forced RUC run had no
        way to supply the one shortwave carrier its LSM actually consumes
        and integrated the allocation zeros instead.  It arrives with the
        same provenance discipline as its neighbours -- an externally
        supplied carrier is ``external_array``, which is a producer for
        the contract's purposes and a declared forcing in the receipt,
        never "radiation available".

        ``rainbl`` is not a radiative carrier and takes no provenance; it
        is here because this is the surface-forcing door.
        """
        allowed = {"swdown", "glw", "gsw", "rainbl"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown physics forcing field(s): {sorted(unknown)}")
        missing = {name for name in fields
                   if name != "rainbl" and name not in self.fields}
        if missing:
            # GSW exists only under RUC.  Setting a carrier this driver has
            # no buffer for is a configuration mistake, not a no-op.
            raise ValueError(
                f"this driver carries no {sorted(missing)} buffer; GSW "
                "exists only under sf_surface_physics=3 (RUC) and COSZEN "
                "only under 4 (Noah-MP), so forcing one into a driver that "
                "has neither would write nothing and read as success")
        if self.carriers is None and set(fields) != {"rainbl"}:
            # The same refusal the radiation seam and the consumption seam
            # carry, written for this door: an offline-forcing caller who
            # hands a hand-built driver a radiative field would otherwise
            # crash on an attribute error here, or worse, write the buffer
            # and leave its provenance nowhere -- which is the unlabelled
            # carrier this contract exists to make impossible.
            raise CarrierContractError(
                "set_forcing received a radiative carrier, but this "
                "PhysicsDriver was assembled without a surface-radiation "
                "carrier contract to record who supplied it.  "
                "initialize_physics builds one; a driver built another "
                "way must pass carriers=CarrierContract(...) before "
                "forcing radiative fields through this door.")
        shape = self.fields["tsk"].shape
        for name, value in fields.items():
            self.fields[name][...] = _as_2d(value, shape, name)
            if name != "rainbl":
                self.carriers.declare(
                    name, source=CARRIER_SOURCE_EXTERNAL_ARRAY)

    def _update_analytic_coszen(self, state: DomainState,
                                cfg: RunConfig) -> None:
        """Refresh COSZEN from solar geometry on the radiation cadence.

        WHY A PROVIDER RATHER THAN AN INITIALIZATION.  COSZEN is a
        radiation-driver carrier in WRF, so a run with radiation off has no
        writer for it.  woof used to seed it ONCE in
        ``initialize_physics``, at the half-interval hour angle of a due
        radiation call, and then never touch it again -- so a 12-hour
        Noah-MP run computed its canopy radiation transfer against the sun
        angle of its first minute for the whole forecast.  A single
        initialization is not a provider; the sun moves.

        Runs on the SAME cadence a radiation call would have, from the same
        :func:`woof.core.dudhia.wrf_solar_geometry` at the same
        half-interval offset, so the sequence of values a radiation-free
        run sees is the sequence a radiation-bearing run would have seen.
        A strict (GPUWM_WRF_EXACT=1) wrf_461 run takes WRF 4.6.1's
        radiation-call cosine word for word instead
        (:func:`woof.core.wrf_radiation_clock.wrf_radiation_coszen`: the
        CURRENT julian, the hour angle at ``xtime + radt*0.5``).
        """
        from woof.core.wrf_radiation_clock import wrf_radiation_coszen
        geometry = self.noahmp_geometry
        generation = getattr(cfg, "solar_generation", "wrf_480")
        if WRF_EXACT and generation == "wrf_461":
            # Strict wrf_461: WRF 4.6.1's radiation-call cosine word for word.
            self.fields["coszen"][...] = wrf_radiation_coszen(
                geometry.start_time, float(state.elapsed_seconds),
                self.radt_minutes, geometry.latitude_deg,
                geometry.longitude_deg)
        else:
            from woof.core.dudhia import wrf_solar_geometry
            interval = float(self.radt_seconds)
            from woof.core.solar import solar_period_seconds
            interval = solar_period_seconds(cfg, interval)
            coszen, _ = wrf_solar_geometry(
                (geometry.valid_time(state.elapsed_seconds) if generation != "wrf_461" else geometry.start_time), geometry.latitude_deg,
                geometry.longitude_deg,
                hour_offset_seconds=(0.0 if generation != "wrf_461" else float(state.elapsed_seconds))
                + 0.5 * interval, generation=generation,
                start_time=geometry.start_time, elapsed_seconds=state.elapsed_seconds)
            self.fields["coszen"][...] = cp.asarray(coszen, dtype=DTYPE)
        self.carriers.declare("coszen",
                              source=CARRIER_SOURCE_ANALYTIC_GEOMETRY,
                              model_time=float(state.elapsed_seconds),
                              step_seconds=adaptive_step(cfg))

    def _zero_accumulator(self) -> cp.ndarray:
        """A fresh zero surface field, shaped like every other 2-D output.

        Fresh rather than cached on purpose.  A cached array would be a new
        ``PhysicsDriver`` attribute, and every attribute of this object is
        walked and classified by the restart manifest -- so a convenience
        buffer would become a restart-contract change.  These are written
        only at history cadence, and one 2-D allocation per published frame
        is not worth that.
        """
        return cp.zeros(self.fields["tsk"].shape, dtype=DTYPE)

    def output_fields(self) -> dict[str, cp.ndarray]:
        """WRF diagnostic name -> live FP32 device surface field.

        The six surface precipitation accumulators are emitted **always**,
        as zeros when the scheme that would fill them is not running.  That
        is WRF's contract, not a convenience: ``RAINC``, ``RAINSH``,
        ``RAINNC``, ``SNOWNC``, ``GRAUPELNC`` and ``HAILNC`` are core
        (``misc``) history rows with no package gate, so stock WRF allocates
        and writes all six in every run -- see
        ``woof.io.wrf_output_schema.PRECIPITATION_OUTPUT_FIELDS`` for the
        rows and for the near neighbours that are excluded.

        woof used to omit each of them whenever its producer was absent,
        which reads as "this run had no cumulus scheme" to a human and as
        "this file is broken" to a reader: every wrf-python/wrf-rust
        precipitation recipe computes ``RAINC + RAINNC`` unconditionally,
        because in WRF output both always exist.  Omitting ``RAINC`` under
        ``cu_physics=0`` therefore failed every downstream QPF product,
        which is exactly how this was found.

        ``RAINSH`` is the shallow scheme's accumulation when selected and
        zero when ``shcu_physics=0``.
        """
        from woof.io.history_layout import physics_history_fields

        return physics_history_fields(self)


def _resolve_initial_glw(glw, *, ra_lw_physics: int, radiation_active: bool,
                         sf_surface_physics: int) -> tuple[object, str]:
    """Return ``(initial GLW, provenance)`` or refuse to invent one.

    Downward longwave has exactly three accurate origins, and this function
    is where a run is made to name which one it has.

    * ``"scheme"`` -- a longwave scheme is attached (``ra_lw_physics >
      0``), so the buffer allocated here is scratch: the scheme
      overwrites the whole field on its first radiation call, exactly as
      WRF's radiation driver zeroes ``GLW`` at the top of every call
      (``phys/module_radiation_driver.F:1722``) before its
      ``lwrad_select`` fills it.  The fill value is
      :data:`SCHEME_GLW_UNWRITTEN_FILL_WM2` (0.0), WRF's own word for a
      GLW no radiation call has written yet: the Registry allocates it
      as 0.0 and WRF's t=0 history frame publishes that 0.0.  It used to
      be :data:`DECLARED_CONSTANT_GLW_WM2` (300), and because the initial
      history frame is written before the first radiation call, every
      wrfout at t=0 published "GLW = 300 W m-2" in every column -- a
      downward longwave no scheme computed, exactly what this function
      exists to refuse.  The fill cannot move a trajectory: the carrier
      contract (initialize_physics, ``carriers.declare("glw",
      source=CARRIER_SOURCE_UNWRITTEN)``) refuses any surface call that
      would read the buffer before a radiation call writes it.
    * ``"declared"`` -- the CALLER typed a value or handed a field.  An
      idealised column that wants a fixed longwave says so here; a route
      with a source GLW passes the source's array here.
    * ``"unused"`` -- nothing reads the buffer and nothing publishes it:
      no land-surface scheme to consume it, and radiation entirely off so
      no ``GLW`` row reaches wrfout.

    Anything else is a run that will CONSUME or PUBLISH a downward
    longwave that no scheme computed and no caller declared, and it is
    refused rather than filled.

    WHAT WRF v4.6.1 DOES with the same selectors, because the standing
    rule is to implement the defined behaviour rather than reproduce a
    bug, and here WRF is defined in both branches:

    * ``ra_lw_physics = 0`` with ``ra_sw_physics > 0``: FATAL.
      ``radiation_driver`` returns early only when BOTH are zero
      (``:1068``), so a shortwave-only run reaches ``lwrad_select``
      (``:1839``), which has no ``CASE (0)`` -- it falls to ``CASE
      DEFAULT`` (``:2245``) and calls ``wrf_error_fatal('The longwave
      option does not exist: lw_physics = 0')``.  The reciprocal
      pairing is fatal too: ``swrad_select``'s ``CASE (0)`` at ``:2827``
      calls ``wrf_error_fatal`` for every ``lw_physics`` except
      Held-Suarez (``:2831-2835``), so WRF permits a single stream only
      for that one idealised case.  woof refusing this pairing is
      WRF-CONFORMANT, not a divergence.
    * ``ra_lw_physics = 0`` with ``ra_sw_physics = 0``: the driver
      returns at ``:1068`` and ``GLW`` keeps its Registry-allocated
      0.0 W m-2, which every land-surface scheme then consumes as a real
      flux.  woof does NOT copy that: zero downward longwave is not a
      physical atmosphere, it is an absent one, and a column run under it
      cools without bound.  woof's divergence is to require the constant
      to be DECLARED -- documented here and named in the run receipt --
      instead of inheriting either WRF's 0.0 or 1.8.7's silent 300.0.
    """

    from woof.physics_compat import downward_longwave_disposition

    if glw is not None:
        return glw, "declared"
    if int(ra_lw_physics) == 31:
        # HSRAD computes thermal forcing without surface longwave. Native
        # radiation_driver clears GLW before dispatch (:1722, WRF 4.6.1).
        # Its zero flux is defined even before the first due call, so the
        # fast-mode generic unwritten-buffer fill would falsify t=0 history.
        return 0.0, "scheme"
    # ONE classification, shared with the config-load guard
    # (physics_compat.constant_longwave_refusal) and the receipt line
    # (runtime.downward_longwave_source), so this refusal can never be
    # wider or narrower than the door's.  With lw=0 the radiation slot is
    # active exactly when shortwave is, which is what radiation_active
    # says here.
    kind, consumer = downward_longwave_disposition(
        ra_lw_physics=int(ra_lw_physics),
        ra_sw_physics=1 if radiation_active else 0,
        sf_surface_physics=int(sf_surface_physics))
    if kind == "scheme":
        return (SCHEME_GLW_UNWRITTEN_FILL_WM2 if WRF_EXACT
                else DECLARED_CONSTANT_GLW_WM2), "scheme"
    if kind == "unused":
        return DECLARED_CONSTANT_GLW_WM2, "unused"
    if kind == "consumed":
        reads = (f"sf_surface_physics={int(sf_surface_physics)} "
                 f"({consumer}) reads GLW every surface step")
    else:
        reads = ("radiation is active, so the GLW row is written to every "
                 "wrfout frame")
    raise ValueError(
        "downward longwave (GLW) has no source: ra_lw_physics=0, so no "
        f"longwave scheme computes it, and {reads}. "
        "initialize_physics will not invent one. "
        "REMEDY, in preference order: (1) run a longwave scheme -- set "
        "ra_lw_physics=4 with ra_sw_physics=4 (RRTMG-class), which is "
        "what every nocturnally valid shipped profile does; or (2) if "
        "this is an idealised column that genuinely wants a fixed "
        "longwave, declare it by passing glw=<W m-2> explicitly "
        f"(woof.core.physics.DECLARED_CONSTANT_GLW_WM2 = "
        f"{DECLARED_CONSTANT_GLW_WM2} is the historical idealised value); "
        "or (3) hand this call the source's own GLW field as glw=<array>. "
        "WHY: through 1.8.7 this call defaulted to glw=300.0 and "
        "woof/core/dudhia.py -- shortwave only -- returns the array it "
        "was given, so the whole forecast ran on one frozen number that "
        "never responded to temperature, humidity or cloud.  Radiative "
        "equilibrium at 300 W m-2 is 269.7 K; a Gulf-coast October night "
        "is near 410 W m-2, or 291.6 K.  That deficit craters skin "
        "temperature, collapses surface saturation humidity with it, and "
        "drove 2 m dewpoints tens of degrees below the airmass in a real "
        "user report.  WRF v4.6.1 does not offer this configuration at "
        "all: with ra_sw_physics>0 its lwrad_select has no lw=0 case and "
        "calls wrf_error_fatal (phys/module_radiation_driver.F:2245).")


def _attach_urban(driver: PhysicsDriver, state: DomainState,
                  cfg: RunConfig, f: dict, *, noahmp_params,
                  landuse_dataset: str, frc_urb2d, start_time, latitude,
                  longitude) -> None:
    """Build the domain's UrbanState and UrbanCoupler onto ``driver``."""
    from woof.config import validate_urban_config
    from woof.core.urban_driver import UrbanCoupler
    from woof.core.urban_state import init_urban_state, load_model_module
    from woof.core.urban_tables import (UrbanCategories, load_urban_params,
                                         urban_category_set)

    validate_urban_config(cfg)
    option = int(cfg.sf_urban_physics)
    if noahmp_params is not None:
        identity = noahmp_params.land_use
        categories = UrbanCategories(isurban=int(identity.isurban),
                                     natural=int(identity.natural),
                                     lcz=tuple(int(v) for v in identity.lcz))
    else:
        from woof.core.noahmp import load_noahmp_parameters
        _, veg = load_noahmp_parameters().vegetation_groups(landuse_dataset)
        categories = urban_category_set(
            landuse_dataset, isurban=int(veg.scalar("ISURBAN")))
    from pathlib import Path
    params = load_urban_params(option, int(cfg.use_wudapt_lcz),
                              generation=cfg.urban_ucm_generation if option == 1 else "wrf_471",
                              tbl_dir=(Path(cfg.urban_table_dir) if cfg.urban_table_dir else None),
                              verify_sha256=not bool(cfg.urban_table_dir))
    if option == 1 and params.generation == "wrf_480":
        from woof.core.urban_ucm import controlled_params
        params = controlled_params(params, cfg)
    module = load_model_module(option)

    def host(value):
        if value is None:
            return None
        if hasattr(value, "__cuda_array_interface__"):
            return cp.asnumpy(cp.asarray(value))
        return np.asarray(value)

    shape = f["tsk"].shape
    # WRF's Registry holds every surface-layer diagnostic for every surface
    # layer, and the urban overrides write them on city columns
    # (module_surface_driver.F:3001-3035 Noah, :3395-3405 Noah-MP): PSIM,
    # PSIH, GZ1OZ0, AKHS, AKMS, U10, V10.  woof allocates each only for
    # the surface layer that produces it, so the ones this configuration's
    # layer does not produce are allocated here as the write targets they
    # are in WRF; nothing else in such a run reads them.
    for name in ("u10", "v10", "psim", "psih", "gz1oz0", "akhs", "akms",
                 "chs", "t2", "th2", "q2", "psfc"):
        if name not in f:
            f[name] = cp.zeros(shape, dtype=DTYPE)
    if int(cfg.sf_urban_physics) == 3:
        # BEP_BEM puts the sun on roads, walls and windows from the direct
        # and diffuse surface shortwave (shadow_mas, short_rad_dd), held
        # between radiation calls as WRF's radiation driver holds them.
        for name in ("swddir", "swddif"):
            f[name] = cp.zeros(shape, dtype=DTYPE)
    lat = host(latitude)
    lon = host(longitude)
    if lat is not None:
        lat = np.broadcast_to(lat, shape)
        lon = np.broadcast_to(lon, shape)
    urban = init_urban_state(cfg, params, categories, f,
                             nz=int(state.p.shape[0]), frc_urb2d=frc_urb2d,
                             module=module)
    driver.urban = urban
    driver._urban_cfg = cfg
    driver.urban_coupler = UrbanCoupler(
        urban, lsm=int(cfg.sf_surface_physics), start_time=start_time,
        latitude_deg=lat, longitude_deg=lon, module=module, generation=getattr(cfg, "solar_generation", "wrf_480"))


def _attach_sfclay_form_drag(state, cfg, static):
    """The device VAR plane WRF v4.8.0's kim_tofd reads (var2d).

    Refused by name when the route hands no prepared VAR for these columns:
    a zero plane would leave varf <= varf_min everywhere, which turns the
    form drag off without saying so.
    """
    import cupy as cp

    var = static.get("VAR") if hasattr(static, "get") else None
    shape = tuple(state.mup.shape)
    if var is None:
        raise ValueError(
            f"kim_tofd = .true. on grid_id = {cfg.grid_id}: the prepared "
            "static field set carries no VAR (sub-grid orographic standard "
            "deviation), which the revised MM5 form drag reads.  Prepare again "
            "with kim_tofd on, so the static builder adds it from WPS_GEOG.")
    if tuple(np.shape(var)) != shape:
        raise ValueError(
            f"kim_tofd = .true. on grid_id = {cfg.grid_id}: VAR is "
            f"{np.shape(var)} where this state's columns are {shape}; the form "
            "drag reads it column for column.")
    return cp.ascontiguousarray(cp.asarray(var, dtype=DTYPE))


def _attach_terrain_drag(state, cfg, fields, static):
    """The domain's :class:`woof.core.terrain_drag.TerrainDrag`.

    ``static`` is the domain's prepared static field set; the orographic
    statistics the options read ride it when the preparation's static build
    added them (woof.static.orographic).  Refused by name when the route
    hands none, or hands a field set for other columns than this state's.
    """
    from woof.core.terrain_drag import build_terrain_drag

    options = (f"topo_wind = {int(cfg.topo_wind)}, "
               f"gwd_opt = {int(cfg.gwd_opt)}")
    if static is None:
        raise ValueError(
            f"{options} on grid_id = {cfg.grid_id}: this initialization "
            "route hands the physics no static field set, so the sub-grid "
            "orographic statistics the terrain drag reads have nowhere to "
            "come from.  The prepared forecast carries them "
            "(woof prep with the option set, then woof sim prep).")
    shape = tuple(state.mup.shape)
    hgt = static.get("HGT_M") if hasattr(static, "get") else None
    if hgt is None or tuple(np.shape(hgt)) != shape:
        raise ValueError(
            f"{options} on grid_id = {cfg.grid_id}: the static field set "
            f"handed to the physics is {None if hgt is None else np.shape(hgt)}"
            f" where this state's columns are {shape} (a streamed slab or a "
            "corridor), and the terrain drag reads its statistics column for "
            "column, so it would drag the wrong columns.  Pass static fields "
            "windowed to this state's columns.")
    return build_terrain_drag(
        topo_wind=int(cfg.topo_wind), gwd_opt=int(cfg.gwd_opt),
        static=static, ht=state.ht, xland=fields["xland"],
        znu=state.znu,
        gwdo_version=getattr(cfg, "gwdo_version", "wrf_480"),
        gwd_dx_factor=getattr(cfg, "gwd_dx_factor", 2.0),
        gwd_if_nonhyd=getattr(cfg, "gwd_if_nonhyd", True))


def _refuse_photochemistry_off_the_column_seam(state, cfg) -> None:
    """oz_phys_2015 / h2o_phys run on the column seam only (woof.core.mpas_column_suite).

    THE BREAKAGE: the ARW step has no photochemistry call, so an ARW run with oz_phys_2015 would
    advect o3mr with no chemistry and h2o_phys would do nothing, both under a configuration that
    says they ran.
    """
    if ((getattr(cfg, "oz_phys_2015", False) or getattr(cfg, "h2o_phys", False))
            and not getattr(state, "column_seam_photochemistry", False)):
        raise ValueError(
            "oz_phys_2015 / h2o_phys (GFS v17 photochemistry) run on the column seam "
            "(woof.core.mpas_column_suite, the hex WOOF-ArWen route) only; the ARW step has no "
            "photochemistry call")


def initialize_physics(
        state: DomainState, cfg: RunConfig, *, landmask=1.0, tsk=300.0,
        soil_temperature=285.0, soil_moisture=0.30, liquid_moisture=None,
        ivgtyp=10, isltyp=6, vegfra=50.0, tmn=285.0, xice=0.0, snow=0.0,
        canwat=0.0,
        snow_depth=0.0, sst=None,
        swdown=None, glw=None, pblh=0.0, mavail=1.0,
        landuse=None, xland=None, xice_threshold=None,
        noah_params=None, radiation=None, cumulus=None,
        landuse_dataset="MODIFIED_IGBP_MODIS_NOAH",
        radiation_start_time=None, radiation_latitude=None,
        radiation_longitude=None, radiation_center_lat=None,
        noahmp_start_time=None, noahmp_latitude=None,
        noahmp_longitude=None, cam_ozone=None,
        frc_urb2d=None, terrain_drag_static=None,
        landusef=None, soilctop=None, soilcbot=None, imperv=0., canfra=0., lakemask=None,
        lake_depth=None, lake_depth_flag=None, lake_iswater=None,
        lake_mask_flag=None, lsm_cold_start=True, fire_static_data=None,
        fire_grid_spec=None, lightning_inputs=None,
        ocean_initial=None, ocean_continuation=False, hydro_parent_geometry=None,
        thermal_inertia=None, wind_legacy_static=None, irrigation=None,
        irr_ph_field=None, seaice_inputs=None, noahmp_crop_inputs=None,
        noahmp_groundwater_inputs=None, lake_input_skin=None,
        lake_state_carried=False, ice_thickness=None) -> PhysicsDriver:
    """Allocate and attach persistent physics state and scheme callables.

    An mp-only configuration also receives a driver: microphysics itself is
    post-RK3, but its precipitation accumulators and REFL_10CM handoff live
    on this object.

    ``lsm_cold_start=False`` allocates the land-surface carriers and skips
    the scheme's one-time cold start over them (``ruclsminit`` for RUC,
    ``NOAHMP_INIT`` + ``SNOW_INIT`` for Noah-MP).  It is for a buffer whose
    every carrier is about to be gathered from a prepared store
    (:func:`woof.core.streaming.prepared_tile_state_factory`): the cold
    start would run over poison geography and be overwritten, and on RUC it
    is a host column loop that cost HRRR's 1.9 million columns about a
    minute of idle cards per rank, rank after rank, at every launch.  A
    domain that will be integrated from these inputs keeps the default.

    ``lake_input_skin`` is the forcing's skin temperature before the soil
    ingest put the SST on open water: the ice skin of a lake cell only the
    lake analysis freezes.  ``lake_state_carried=True`` says the land state is
    a running one (a moved nest, a downscaled child, a digital-filter pass),
    so lake ice it already runs keeps its own skin and column.

    ``ice_thickness`` (m) is the source's own sea-ice thickness, 0 where it
    has none (:func:`woof.ocean.seaice.start_thickness`).

    Inputs accept scalars or arrays broadcastable to ``(ny,nx)``; soil
    inputs accept scalars, four-element profiles, or ``(4,ny,nx)`` arrays.
    ``landmask`` is WPS 1=land/0=water and is the authority for WRF XLAND
    (1=land/2=water).  Noah receives both masks and therefore skips water,
    while SFCLAY and YSU continue to compute their marine branches.  A
    :class:`woof.core.landuse.LanduseInitialization` supplied through
    ``landuse`` takes precedence for the WRF cold-start mask/category,
    roughness, surface-optics, UST, PBLH, and MAVAIL fields.

    A radiation or cumulus callable is selected by its nonzero RunConfig
    scheme ID.  Legacy ``ra_physics=4`` resolves to RTE+RRTMGP and
    ``ra_physics=90`` to the analytic clear-sky adapter.  Split
    ``ra_lw_physics=0, ra_sw_physics=1`` resolves to Dudhia shortwave, and
    ``1, 1`` to WRF's classic RRTM longwave + Dudhia shortwave pair, which
    is a COMPOSITION of the two single-stream adapters rather than a
    coupled one (:class:`woof.core.rrtm_lw.RRTMDudhiaRadiation`).
    Production adapters require
    their UTC start time and mass-grid latitude/longitude here.
    ``cu_physics=1`` resolves to the
    Kain-Fritsch adapter (:class:`woof.core.kf.KainFritsch`).  A
    scheme callable receives keyword arguments ``atmosphere``, ``fields``,
    ``state``, and ``cfg`` and must return :class:`RadiationResult` or
    :class:`CumulusResult`, respectively.

    ``glw`` HAS NO DEFAULT -- see :func:`_resolve_initial_glw`, which is
    where the argument is turned into a value or the call is refused.
    With a longwave scheme attached the buffer is a transient: WRF
    ordering runs radiation before the surface layer and the LSM, and the
    first radiation call is due at ``itimestep = 1``, so the scheme's own
    flux is in the field before anything reads it.  With
    ``ra_lw_physics = 0`` it is NOT a transient -- Dudhia hands the field
    straight back and a fully radiation-free run has no adapter at all --
    so whatever is in the buffer IS the run's entire downward longwave,
    and this function will not pick that number on the caller's behalf.
    Pass ``glw=`` explicitly to declare a fixed sky (the historical
    idealised value is :data:`DECLARED_CONSTANT_GLW_WM2`) or to hand the
    call a source's own GLW field.  A real experiment that means it also
    declares it in the config, which is what
    :func:`woof.physics_compat.constant_longwave_refusal` and
    :func:`woof.physics_compat.radiation_off_land_surface_refusal` read
    at load -- two separate claims, two separate tokens.
    """
    _refuse_photochemistry_off_the_column_seam(state, cfg)
    dfi_inputs = None
    if getattr(state, '_dfi_remember_physics', bool(cfg.dfi_opt)):
        # Only an active startup owner retains these setup inputs. Never
        # inspect/copy atmospheric arrays here or in the model step loop.
        import inspect
        names = inspect.signature(initialize_physics).parameters
        values = locals().copy()
        dfi_inputs = {name:values[name] for name in names if name not in ('state','cfg')}
    # Missing or poisoned lookup files must fail before a downstream caller
    # allocates a driver or advances a state with another scheme's science.
    from woof.tables import _ensure_for_load as ensure
    from dataclasses import replace
    table_cfg = cfg
    if radiation is not None:
        table_cfg = replace(table_cfg, ra_physics=0, ra_lw_physics=0, ra_sw_physics=0)
    if noah_params is not None:
        table_cfg = replace(table_cfg, sf_surface_physics=0)
    if cumulus is not None:
        table_cfg = replace(table_cfg, cu_physics=0)
    ensure(table_cfg)
    if cfg.aercu_opt > 0 and getattr(state, "aeromcu", None) is None:
        from woof.core.cumulus_aerosol import load_native_monthly_aerosol, restore_monthly_aerosol
        if radiation_latitude is None or radiation_longitude is None or radiation_start_time is None:
            raise ValueError("aercu_opt > 0 needs the forecast UTC start and native-grid latitude/longitude for the public monthly aerosol forcing")
        raw = load_native_monthly_aerosol(
            {"XLAT": radiation_latitude, "XLONG": radiation_longitude}, ".")
        restore_monthly_aerosol(state, raw, cfg, radiation_start_time)
    if getattr(cfg, "umove", 0.0) or getattr(cfg, "vmove", 0.0):
        from woof.moving_frame import initialize_moving_frame, validate_uniform_surface
        validate_uniform_surface(landmask=landmask, tsk=tsk, ivgtyp=ivgtyp,
                                 isltyp=isltyp, vegfra=vegfra, tmn=tmn,
                                 xice=xice, snow=snow, snow_depth=snow_depth,
                                 sst=sst, xland=xland, mavail=mavail)
        if landuse is not None or landusef is not None or terrain_drag_static is not None:
            raise ValueError("umove/vmove with real-data land use or terrain drag needs ground geography translated each step")
        initialize_moving_frame(state, cfg)
    if not physics_driver_required(cfg) and cam_ozone is None:
        raise ValueError("initialize_physics requires at least one enabled "
                         "physics scheme")
    # Direct API callers can construct RunConfig without passing through
    # an experiment door.  The same refusal prevents an inert topo_wind
    # under another PBL scheme or a drag carrier with no PBL caller.
    from woof.config import terrain_drag_refusal, validate_selector_couplings
    validate_selector_couplings(cfg)
    terrain_drag_why = terrain_drag_refusal(
        topo_wind=cfg.topo_wind, gwd_opt=cfg.gwd_opt,
        bl_pbl_physics=cfg.bl_pbl_physics,
        sf_urban_physics=cfg.sf_urban_physics)
    if terrain_drag_why is not None:
        raise ValueError(terrain_drag_why)
    from woof.config import validate_irrigation_config
    from woof.table_assets import irrigation_static_manifest
    validate_irrigation_config(cfg)
    irrigation_fields, irrigation_manifest = irrigation_static_manifest(
        cfg, {'IRRIGATION': irrigation, 'IRR_PH_FIELD': irr_ph_field})
    irrigation_origin = (noahmp_start_time if noahmp_start_time is not None
                         else radiation_start_time)
    if cfg.sf_surf_irr_scheme and irrigation_origin is None:
        raise ValueError('irrigation requires a simulation start time for WRF julian, xtime and gmt timing')
    ra_lw_physics, ra_sw_physics = radiation_scheme_ids(cfg)
    if ra_lw_physics not in RA_LW_PHYSICS_ACCEPTED:
        raise ValueError(f"ra_lw_physics must be one of {RA_LW_PHYSICS_ACCEPTED}")
    if ra_sw_physics not in RA_SW_PHYSICS_ACCEPTED:
        raise ValueError(f"ra_sw_physics must be one of {RA_SW_PHYSICS_ACCEPTED}")
    radiation_active = bool(ra_lw_physics or ra_sw_physics)
    # A SECOND WHITELIST, separate from the adapter dispatch below, and it
    # restated the scheme set rather than reading CU_SCHEMES. Both had to
    # be found; this one only announced itself when a cu_physics = 16 run
    # got past config validation, the memory gate and the frame table.
    # Reading the config module's tuple means the next scheme is one edit.
    if cfg.cu_physics not in CU_SCHEMES:
        raise ValueError(
            f"cu_physics must be one of {CU_SCHEMES} -- 0 (off), "
            "1 (Kain-Fritsch), 2 (Betts-Miller-Janjic), 3 (Grell-Freitas), 5 (Grell 3D), 6 (original cu6), 10 (KF-CuP), 14 (KIAPS SAS), "
            "16 (New Tiedtke), 94 (GFS SAS), 95 (Old GFS SAS), 96 (New SAS) or 99 (previous KF)")
    if radiation_active and radiation is None:
        missing = [name for name, value in (
            ("radiation_start_time", radiation_start_time),
            ("radiation_latitude", radiation_latitude),
            ("radiation_longitude", radiation_longitude)) if value is None]
        if missing:
            raise ValueError(
                "radiation production adapter "
                f"(LW/SW={ra_lw_physics}/{ra_sw_physics}) requires "
                + ", ".join(missing))
        from woof.core.radiation_composition import make_radiation
        radiation = make_radiation(cfg, radiation_start_time, radiation_latitude,
                                   radiation_longitude, p_top=getattr(state, "p_top", None),center_lat=radiation_center_lat)
    if not radiation_active and radiation is not None:
        raise ValueError("radiation callable requires an active LW or SW scheme")
    if cfg.cu_physics and cumulus is None:
        # The selector resolves through one of two tables, never a branch
        # per scheme: woof.config.CU_STOCK_CALLABLES names the adapter
        # class of each scheme that has one -- Kain-Fritsch, Grell-Freitas
        # (the SHIPPED identity, corrected k22 indexing; the WRF-faithful
        # flag is reachable only through the parity suites), Grell 3D,
        # original and New Tiedtke -- and every one-kernel column scheme is
        # a row of woof.core.column_cumulus.COLUMN_CUMULUS_SCHEMES (New
        # SAS first), admitted as metadata rather than an adapter module.
        # The G3 and New Tiedtke adapters do WRF's cumulus-driver FOLD
        # (RTHFTEN + RTHRATEN + RTHBLTEN, times Exner) themselves; the
        # dycore export stays pure advection because Grell-Freitas is not
        # in WRF's fold list and sums the lanes on its own.
        from woof.config import CU_STOCK_CALLABLES, CU_VERSIONED_CALLABLES
        dotted = CU_VERSIONED_CALLABLES.get(
            (cfg.cu_physics, getattr(cfg, "cu_gf_version", "wrf_461")),
            CU_STOCK_CALLABLES.get(cfg.cu_physics))
        if dotted is not None:
            import importlib
            module_name, _, class_name = dotted.rpartition(".")
            factory = getattr(importlib.import_module(module_name), class_name)
            from woof.config import KF_FAMILY_CU_SCHEMES
            # MSKF shares the KF forcing family, but its adapter reads
            # kf_edrates from cfg at each call and takes no KF constructor args.
            cumulus = (factory(scheme=cfg.cu_physics, kf_edrates=bool(cfg.kf_edrates))
                       if cfg.cu_physics in KF_FAMILY_CU_SCHEMES
                       and cfg.cu_physics != 11 else factory())
        else:
            from woof.core.column_cumulus import (COLUMN_CUMULUS_SCHEMES,
                                                   ColumnCumulus)
            if cfg.cu_physics in COLUMN_CUMULUS_SCHEMES:
                cumulus = ColumnCumulus(cfg.cu_physics)
            elif cfg.cu_physics in COLUMN_KERNEL_CU_SCHEMES:
                cumulus = ColumnCumulus.for_scheme(cfg.cu_physics)
    if cfg.cu_physics and cumulus is None:
        raise ValueError("cu_physics requires a cumulus callable")
    if not cfg.cu_physics and cumulus is not None:
        raise ValueError("cumulus callable requires nonzero cu_physics")
    if cfg.sf_surface_physics and not cfg.sf_sfclay_physics:
        raise ValueError(
            "a land-surface model requires sf_sfclay_physics for its "
            "exchange coefficients (Noah: CHS/QGH/RIB)")
    if cfg.bl_pbl_physics and not cfg.sf_sfclay_physics:
        raise ValueError(
            "a PBL scheme requires sf_sfclay_physics surface coupling")
    if cfg.cu_physics == 3 and not cfg.bl_pbl_physics:
        # GRELL-FREITAS WITHOUT A PBL SCHEME REACHES A KERNEL THAT INDEXES
        # AN UNINITIALISED SLOT.  ``validate_run_config`` refuses this pair
        # at every config door, and this is the same refusal for the caller
        # that never goes through one -- a hand-built RunConfig handed
        # straight to ``initialize_physics``, which is how the offline
        # child, the DA drivers and the test harnesses build a driver.
        # Without it the pair is admitted here and fails at step 1 by
        # reading garbage rather than by raising: ``fields["kpbl"]`` is
        # allocated as zeros and only a PBL scheme writes it, gf.cu treats
        # kpbl as a ONE-BASED column index, and ``zo[kpbl]``/``t[kpbl]``/
        # ``rho[kpbl]`` (with t[kpbl] a divisor) then read slot 0 of an
        # uninitialised workspace, in both the deep and the shallow arm.
        # New Tiedtke carries no such check because it reads no KPBL at
        # all; this refusal is Grell-Freitas's alone.
        raise ValueError(
            "cu_physics=3 (Grell-Freitas) requires a PBL scheme: the "
            "trigger's temperature and moisture excesses and the shallow "
            "arm index the column at KPBL, which woof allocates as zeros "
            "and only a PBL scheme writes, and the kernel reads that index "
            "one-based -- so with bl_pbl_physics=0 it would divide by "
            "t[kpbl] out of an uninitialised workspace instead of failing. "
            "Select a PBL scheme, e.g. bl_pbl_physics=1 (YSU), or "
            "cu_physics=16 (New Tiedtke), which reads no KPBL and runs "
            "with the PBL slot off. This is validate_run_config's own "
            "rule, re-checked here for a directly constructed driver.")
    # A DRY PBL RUN REACHES THE DRIVER.  The blanket refusal that stood
    # here ("PBL physics requires a moist DomainState") fired for every
    # scheme in the slot, after the config door had already admitted the
    # run, and named neither a breakage nor a way out -- it made a dry
    # PBL configuration selectable and not runnable.  A dry state is not
    # an absent state: _atmosphere_for_physics hands every seam the
    # persistent zero physics_dry_qv/physics_dry_qc planes, the moisture
    # rows solve against zero surface boundary values so their tendencies
    # are exactly zero, and nothing consumes them with no moist scalar
    # advance to run.  Measured on this tree over the whole ported slot
    # (YSU, MYJ, MYNN, Shin-Hong), 20 steps each on a dry column: every
    # scheme initialises, stays finite, and mixes -- exch_h and the PBL
    # top both grow from the cold state.  The property is asserted by
    # tests/test_myj_port.py::test_a_dry_pbl_run_reaches_the_driver_and_mixes.
    # SASE's dry case is refused at plan review for its own stated reason
    # (the saturated Brunt-Vaisala stability it forms), re-checked below.
    if cfg.cu_physics and state.qv is None:
        raise ValueError("cumulus physics requires a moist DomainState")
    if cfg.bl_pbl_physics == 11 and not hasattr(state, "e_sgs"):
        # Belt-and-braces like SASE's below: state.py allocates e_sgs
        # under the same selector, so this only fires on a state built
        # with one config and attached with another.
        raise ValueError(
            "Shin-Hong requires a DomainState allocated with "
            "bl_pbl_physics=11 (its published SGS TKE rides state.e_sgs)")
    if cfg.bl_pbl_physics == SASE_PBL_SCHEME:
        # Belt-and-braces behind validate_run_config's admission gate: the
        # driver-level invariants the closure relies on are re-checked at
        # attachment, so a hand-built RunConfig cannot bypass them.
        if not hasattr(state, "e_sgs"):
            raise ValueError(
                "SASE requires a DomainState allocated with "
                f"bl_pbl_physics={SASE_PBL_SCHEME} (prognostic e_sgs)")
        if state.qv is None:
            raise ValueError(
                f"bl_pbl_physics={SASE_PBL_SCHEME} (SASE) requires a moist "
                "DomainState: the closure mixes water vapour, cloud water "
                "and cloud ice alongside potential temperature and forms "
                "its stability from the saturated Brunt-Vaisala frequency, "
                "which a dry state cannot supply. Set moist=true (this is "
                "validate_run_config's own rule, re-checked here), or "
                "select bl_pbl_physics=1, 2, 5 or 11 (YSU, MYJ, MYNN or "
                "Shin-Hong), which run dry.")
        if cfg.km_opt != 0:
            raise ValueError(
                "SASE supplies the mixing the km_opt operator would "
                f"apply; km_opt must be 0, got {cfg.km_opt}")
    intervals = (cfg.radt, cfg.bldt, cfg.radt_minutes, cfg.cudt_minutes)
    if any(not np.isfinite(value) or value < 0.0 for value in intervals):
        raise ValueError("physics intervals must be finite and non-negative")

    # Downward longwave, before anything can consume it.  Named, never
    # defaulted: see _resolve_initial_glw for what each provenance means
    # and for what WRF v4.6.1 does with the same selectors.
    glw, glw_provenance = _resolve_initial_glw(
        glw, ra_lw_physics=int(ra_lw_physics),
        radiation_active=radiation_active,
        sf_surface_physics=int(cfg.sf_surface_physics))

    shape = state.mup.shape
    if landuse is not None:
        landmask = landuse.landmask
        ivgtyp = landuse.ivgtyp
        isltyp = landuse.isltyp
        pblh = landuse.pblh
        mavail = landuse.mavail
    land = _as_2d(landmask, shape, "landmask") >= DTYPE(0.5)
    # NATIVE-XLAND LAW: a caller that supplies ``xland`` supplies the
    # classification, and it wins VERBATIM -- never re-derived, never
    # reconciled against landmask.  The pinning case is MPAS category-15
    # fractional sea ice, which carries native xland=1 on columns whose
    # landmask is 0: derivation would classify them open water and run no
    # surface at all, while the native value routes them to the ice
    # surface (NOAHMP_GLACIER for VEGTYP=ISICE below the sea-ice
    # threshold, the sea-ice skip at or above it).  Derivation from
    # landmask (WPS 1=land/0=water -> WRF 1=land/2=water) remains ONLY as
    # the documented fallback when no xland is passed; a landuse
    # initialization's own xland sits between the two.  The provenance is
    # recorded in ``driver.surface_classification`` so a run can state
    # which source decided.
    if xland is not None:
        resolved_xland = cp.ascontiguousarray(_as_2d(xland, shape, "xland"))
        xland_source = "native"
    elif landuse is not None:
        resolved_xland = _as_2d(landuse.xland, shape, "xland")
        xland_source = "landuse"
    else:
        resolved_xland = cp.ascontiguousarray(cp.where(
            land, DTYPE(1.0), DTYPE(2.0)))
        xland_source = "derived-from-landmask"
    f: dict[str, cp.ndarray] = {
        "landmask": land.astype(DTYPE), "xland": resolved_xland,
        "tsk": _as_2d(tsk, shape, "tsk"),
        # These are independent physical reservoirs even when the caller
        # supplies the same resident input. Host inputs already allocated
        # separately; CUDA inputs must preserve that ownership too.
        "sst": _as_2d(tsk if sst is None else sst, shape, "sst").copy(),
        "pblh": _as_2d(pblh, shape, "pblh"),
        "mavail": _as_2d(mavail, shape, "mavail"),
        "lakemask": (_as_2d(lakemask, shape, "lakemask")
                     if lakemask is not None else
                     (_as_2d(landuse.lakemask, shape, "lakemask")
                      if landuse is not None else
                      cp.zeros(shape, dtype=DTYPE))),
        "ivgtyp": _as_2d(ivgtyp, shape, "ivgtyp", dtype=cp.int32),
        "isltyp": _as_2d(isltyp, shape, "isltyp", dtype=cp.int32),
        "vegfra": _as_2d(vegfra, shape, "vegfra"),
        "tmn": _as_2d(tmn, shape, "tmn"),
        "canwat": _as_2d(canwat, shape, "canwat"),
        "xice": _as_2d(xice, shape, "xice"),
        "xicem": _as_2d(xice, shape, "xicem").copy(),
        # ``swdown=None`` allocates the same zeros the 0.0 default
        # allocated, so every existing trajectory is byte-identical; what
        # changes is that the CONTRACT can now tell "nobody said anything"
        # from "the caller declared zero", which is the difference between
        # a hole and a configuration.
        "swdown": _as_2d(0.0 if swdown is None else swdown, shape,
                         "swdown"),
        "glw": _as_2d(glw, shape, "glw"),
        "snow": _as_2d(snow, shape, "snow"),
        "snowh": _as_2d(snow_depth, shape, "snow_depth"),
    }
    from woof.ingest.lake_state import initialize_surface
    lake_initial_state, lake_init_receipt, lake_ice = initialize_surface(
        f, cfg, valid_time=radiation_start_time,
        latitude=radiation_latitude, longitude=radiation_longitude,
        cold_start=lsm_cold_start, input_skin=lake_input_skin,
        native_surface=xland is not None, carried=lake_state_carried)
    if lake_ice is not None:
        # The land, water and ice categories above came from the input's ice.
        # Everything below reads them again after the analysis's: the soil
        # column, the roughness, the surface optics and every scheme's start.
        landuse, landusef, soilctop = lake_ice.reclassify(
            f, landuse, landuse_dataset=landuse_dataset, landusef=landusef,
            soilctop=soilctop)
        land = f["landmask"] >= DTYPE(0.5)
        resolved_xland = f["xland"]
    if getattr(cfg, "sst_skin", 0):
        # f["sst"] is already its own copy (built above), independent of TSK,
        # which the skin write-back mutates.  It is not rebuilt here: a
        # rebuild from the caller's arrays threw away the lake water
        # temperature initialize_surface had just bound, so a bound lake
        # started from the forcing's skin temperature again.
        # WRF tools/gen_allocs.c initializes allocated REAL state to zero.
        # SSTSK has no later cold-start initializer before its first call.
        f["sstsk"] = cp.zeros(shape, dtype=DTYPE)
        f["dtw"] = cp.zeros(shape, dtype=DTYPE)
    if int(cfg.sf_surface_physics) == 3:
        for switch, name, value in ((cfg.mosaic_lu, "landusef", landusef),
                                    (cfg.mosaic_soil, "soilctop", soilctop)):
            if not switch:
                continue
            if value is None:
                raise ValueError(
                    f"RUC mosaic needs {name.upper()} category fractions; "
                    "using only the dominant category changes the surface fluxes")
            fractions = cp.asarray(value, dtype=DTYPE)
            if fractions.ndim != 3 or fractions.shape[1:] != shape:
                raise ValueError(
                    f"{name.upper()} must have shape (categories, {shape[0]}, "
                    f"{shape[1]}), got {fractions.shape}")
            f[name] = cp.ascontiguousarray(fractions)
    if int(cfg.sf_surface_physics) in (3, 4, 8):
        for name in SURFACE_PRECIPITATION_FIELDS:
            f[name] = cp.zeros(shape, dtype=DTYPE)
    from woof.core.chem_context import chem_physics_reads
    from woof.config import CU_GSW_READING_SCHEMES
    if (bool(cfg.tslist and cfg.max_ts_locs) or getattr(cfg, "sst_skin", 0) or int(cfg.sf_surface_physics) in (1, 3, 7) or cfg.sf_ocean_physics
            or int(cfg.cu_physics) in CU_GSW_READING_SCHEMES
            or "gsw" in chem_physics_reads(cfg)
            or int(getattr(cfg, "aer_opt", 0) or 0) == 1):
        # GSW is updated only at radiation cadence and consumed unchanged
        # between those calls by RUC, by the slab scheme (SLAB1D's RNET is
        # GSW plus the net longwave) and by WRF-Chem's Wesely deposition,
        # whose stomatal resistance reads grid%gsw
        # (chem/module_dep_simple.F, srad).
        f["gsw"] = cp.zeros(shape, dtype=DTYPE)
    if int(cfg.sf_surface_physics) == 1:
        # THC is landuse_init's THERIN/100 (module_physics_init.F, the
        # LANDUSE.TBL read), the only table value SLAB1D reads; CAPG is
        # rewritten from it on every call.  Named breakage without it: CAPG
        # is zero and every soil-layer tendency divides by DZS*CAPG.
        source = (thermal_inertia if thermal_inertia is not None else
                  getattr(landuse, "thc", None) if landuse is not None
                  else None)
        if source is None:
            raise ValueError(
                "sf_surface_physics=1 needs THC (LANDUSE.TBL THERIN/100, "
                "which landuse_init sets): pass landuse= from "
                "woof.core.landuse.initialize_landuse or thermal_inertia=. "
                "Without it the slab's heat capacity CAPG = 5.9114E7*THC is "
                "zero and every soil-layer tendency divides by it")
        f["thc"] = _as_2d(source, shape, "thc")
        f["capg"] = cp.zeros(shape, dtype=DTYPE)
        f["sfcevp"] = cp.zeros(shape, dtype=DTYPE)
    if int(cfg.sf_surface_physics) in (4, 8):
        # COSZEN has the same radiation cadence.  A radiation-free in-process
        # run receives a single correctly offset initialization below.
        f["coszen"] = cp.zeros(shape, dtype=DTYPE)
    from woof.core.physics_inventory import diagnostic_boundary_flux_names
    for name in diagnostic_boundary_flux_names(cfg):
        f[name] = cp.zeros(shape,dtype=DTYPE)
        f["ac"+name] = cp.zeros(shape,dtype=DTYPE)
    # Dudhia supplies its solar angle independently of the boundary fluxes.
    # Keep the value from the last radiation call between updates.
    if "coszen" not in f and (
            ra_sw_physics == 1 or "swupt" in radiation_boundary_flux_names(cfg)):
        f["coszen"] = cp.zeros(shape,dtype=DTYPE)
    if 3 in radiation_scheme_ids(cfg):
        from woof.core.cam3_memory import CAM_FIELDS_2D, CAM_FIELDS_3D
        for name in CAM_FIELDS_2D: f[name]=cp.zeros(shape,dtype=DTYPE)
        for name in CAM_FIELDS_3D: f[name]=cp.zeros(state.p.shape,dtype=DTYPE)
    n_soil = soil_layer_count(cfg)
    f["smois"] = _as_soil(soil_moisture, shape, "soil_moisture",
                          layers=n_soil)
    f["tslb"] = _as_soil(soil_temperature, shape, "soil_temperature",
                         layers=n_soil)
    f["sh2o"] = _as_soil(soil_moisture if liquid_moisture is None
                          else liquid_moisture, shape, "liquid_moisture",
                          layers=n_soil)
    if lake_ice is not None:
        lake_ice.start_columns(f, cfg)
    f["smcrel"] = cp.zeros((n_soil, *shape), dtype=DTYPE)
    if cfg.spp_lsm:
        f["field_sf"] = cp.zeros((n_soil, *shape), dtype=DTYPE)

    # Shared SFCLAY outputs / Noah inout fields are the same device arrays.
    sf_initial = {
        "znt": (_as_2d(landuse.znt, shape, "znt")
                if landuse is not None else
                cp.where(land, DTYPE(0.10), DTYPE(1.0e-4))),
        # module_physics_init.F cold-starts UST at 1.e-4 before SFCLAY.
        "ust": (_as_2d(landuse.ust, shape, "ust")
                if landuse is not None else
                cp.full(shape, DTYPE(1.0e-4), dtype=DTYPE)),
    }
    for name in SFCLAY_OUTPUTS:
        f[name] = cp.ascontiguousarray(sf_initial.get(
            name, cp.zeros(shape, dtype=DTYPE)))
    if cfg.sst_update:
        f["tsk_save"] = f["tsk"].copy()
        f["xice_save"] = f["xicem"].copy()
    if int(cfg.sf_surface_physics) in (3, 8) or (int(cfg.sf_surface_physics) in (2, 4, 7) and cfg.fractional_seaice):
        # module_physics_init.F:3126-3131 initializes TSK_SAVE from TSK.
        # The open-water component comes from SST when the ingest carries it;
        # otherwise TSK is WRF's no-SST fallback.  Both are read from the
        # fields after initialize_surface, so they carry the lake state it
        # bound (water temperature in SST and TSK; ice temperature and the
        # 273.15 K clamp in TSK), whatever array type the caller passed.
        f["tsk_save"] = cp.ascontiguousarray(f["tsk"].copy())
        f["tsk_sea"] = (f["tsk"] if sst is None else f["sst"]).copy()
        if lake_ice is not None:
            f["tsk_sea"] = cp.where(lake_ice.ice, f["sst"], f["tsk_sea"])
        for name in ("znt", "ust", "mol", "zol", "flhc", "flqc", "cpm",
                     "cqs2", "chs2", "chs", "qsfc", "qgh", "hfx", "qfx",
                     "lh"):
            f[f"{name}_sea"] = cp.ascontiguousarray(f[name].copy())
    from woof.core.noah_fractional_seaice import active as fractional_noah, carrier_names
    if fractional_noah(cfg):
        if int(cfg.sf_sfclay_physics) == 1:
            f['dx2d'] = cp.ascontiguousarray(cp.sqrt(
                (DTYPE(cfg.dx)/state.msft)*(DTYPE(cfg.dy)/state.msft)))
        # Scheme-specific state is allocated below. Its sea copy follows it.
        for name in carrier_names(cfg):
            f[name + "_sea"] = cp.zeros(shape, dtype=DTYPE)
    # MYNN shares most of the legacy surface-driver arrays.  Allocate only
    # its selected scheme's additional persistent/inout diagnostics; carrying
    # these fields in every MM5/Noah run silently changes restart inventory
    # and resident-memory accounting for unrelated configurations.
    if cfg.sf_sfclay_physics == MYNN_SFCLAY_SCHEME:
        for name in MYNN_SURFACE_OUTPUTS:
            if name not in f:
                f[name] = cp.zeros(shape, dtype=DTYPE)
        # Registry USTM cold-starts at zero. SFCLAY_mynn averages that
        # separate momentum velocity with its new estimate over water;
        # seeding it from UST changes the first diffusion stress.
        if int(cfg.sf_surface_physics) == 3 or (int(cfg.sf_surface_physics) in (2, 4, 7) and cfg.fractional_seaice):
            # MYNN_SEAICE_WRAPPER's automatic ``*_SEA`` arrays are retained
            # between the two surface calls and RUC's post-call reblend.
            # Keeping the full second result persistent makes this allocation
            # visible to preflight; only WRF's named wait fields survive the
            # LSM seam, while the rest are wrapper-local blend operands.
            for name in MYNN_SURFACE_OUTPUTS:
                carrier = f"{name}_sea"
                if carrier not in f:
                    f[carrier] = cp.ascontiguousarray(f[name].copy())
    elif int(cfg.sf_sfclay_physics) in (MYJ_SFCLAY_SCHEME, QNSE_SFCLAY_SCHEME):
        # The Eta surface layer's OWN published set, allocated only for its
        # own selector for the reason the MYNN block above gives: carrying
        # these in an MM5 run would change that run's restart inventory and
        # its VRAM accounting for nothing.  Every one is a WRF Registry
        # field cold-started at zero except the three noted.  The names
        # are MYJ_SFCLAY_FIELDS_2D, the tuple the VRAM estimate prices.
        # MYJSFC's Z0BASE is no field of its own: WRF binds the Registry's
        # Z0 (module_surface_driver.F:2215), the same ``fields["z0"]`` the
        # land-use init seeds and Noah rewrites as Z0BRD every call
        # (_run_myj_sfclay).
        for name in MYJ_SFCLAY_FIELDS_2D:
            if name not in f:
                f[name] = cp.zeros(shape, dtype=DTYPE)
        # module_sf_myjsfc.F:186-203 seeds USTAR=0.1 on step one; the
        # kernel applies it per column, so the allocation just has to be a
        # real number rather than the 1e-4 cold start the MM5 layers use.
        from woof.core.physics_inventory import ETA_SURFACE_INITIAL_STATE
        for name, value in ETA_SURFACE_INITIAL_STATE.get(
                int(cfg.sf_sfclay_physics), {}).items():
            f[name].fill(DTYPE(value))
        f["ustm"][...] = f["ust"]
        # MYJSFCINIT (module_sf_myjsfc.F:1164-1170, called from
        # module_physics_init on a cold start) sets USTAR = 0.1 at every
        # point, so wrf.exe's t=0 history frame writes UST = 0.1.  The step-1
        # seed above makes the trajectory the same either way; without this
        # the initial frame wrote 1e-4 at every point.  A warm start refills
        # UST from its restart file after this.
        f["ust"][...] = DTYPE(0.1)
    result = SFClayResult(**{name: f[name] for name in SFCLAY_OUTPUTS})

    defaults = {
        "psfc": 1.0e5, "sfcprs": 9.9e4, "sfctmp": 300.0,
        "qv1": 0.0, "qgh": 0.0, "dz8w1": 50.0,
        "rainbl": 0.0, "sr": 0.0, "chs": 0.01, "rib": 0.0,
        "shdmin": 10.0, "shdmax": 90.0, "snoalb": 0.65,
        "embck": 0.95, "canwat": 0.0, "snowc": 0.0,
        "albedo": 0.20, "albbck": 0.20, "emiss": 0.95,
        "z0": 0.10, "snotime": 0.0, "lai": 2.0,
        "smstav": 0.0, "smstot": 0.0, "sfcrunoff": 0.0,
        "udrunoff": 0.0, "acsnow": 0.0, "acsnom": 0.0,
        "snopcx": 0.0, "potevp": 0.0, "noahres": 0.0,
        "reslin": 0.0, "chklowq": 0.0, "grdflx": 0.0,
    }
    if landuse is not None:
        # phys/module_physics_init.F:landuse_init initializes these once;
        # the first surface/radiation calls consume the same live arrays.
        for name in ("snowc", "z0", "albbck", "albedo", "embck",
                     "emiss"):
            f[name] = _as_2d(getattr(landuse, name), shape, name)
    # Keep user/static/overlapping SFCLAY arrays; fill every remaining Noah
    # launch field with a physically neutral contiguous FP32 array.
    for name in NOAH_FIELDS_2D:
        if name not in f:
            f[name] = _as_2d(defaults.get(name, 0.0), shape, name)
    for name in NOAH_FIELDS_3D:
        if name not in f:
            f[name] = cp.zeros((n_soil, *shape), dtype=DTYPE)
    if cfg.ua_phys:
        from woof.core.noah import UA_FIELDS
        for name in UA_FIELDS:
            if name not in f:
                f[name] = cp.zeros(shape,dtype=DTYPE)
    f["ebal"] = cp.zeros(shape, dtype=cp.int32)
    f["kpbl"] = cp.zeros(shape, dtype=cp.int32)
    if ra_sw_physics == 2:
        f["gsw"] = cp.zeros(shape,dtype=DTYPE)
        f["taucldc"] = cp.zeros((cfg.nz, *shape),dtype=DTYPE)
        f["taucldi"] = cp.zeros((cfg.nz, *shape),dtype=DTYPE)
        f["rswtoa"] = cp.zeros(shape,dtype=DTYPE)
    f["exch_h"] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
    f["exch_m"] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
    # A column-kernel cumulus scheme's carried per-column state (for BMJ,
    # CLDEFI: Registry.EM_COMMON:1852 `ij misc` with the r flag) and the
    # diagnostics its row persists, for that selector only, so no other
    # run's restart inventory moves.  The cold-start word is the row's
    # (BMJINIT writes CLDEFI = AVGEFI), and living in ``fields`` is what
    # makes the restart writer serialise it with everything else.
    if cfg.cu_physics in COLUMN_KERNEL_CU_SCHEMES:
        # State belongs to the selected scheme even when the caller supplies
        # a callable, as the host allocation census does.
        cu_spec = column_kernel_spec(cfg.cu_physics)
        for name, cold in cu_spec.carried:
            f[name] = cp.full(shape, DTYPE(cold), dtype=DTYPE)
        for name in cu_spec.persist_outputs:
            f[name] = cp.zeros(
                (cfg.nz, *shape) if name in cu_spec.level_outputs else shape,
                dtype=DTYPE)
    # MYNN's carried PBL state.  Allocated only for its own selector, for the
    # reason the surface-layer block above gives: ten extra 3-D arrays in a
    # YSU run would change that run's restart inventory and its VRAM budget,
    # and on this hardware the VRAM budget is a correctness bar.  WRF
    # cold-starts every one of them at zero (Registry defaults); the
    # ``initflag`` block inside the driver is what seeds them on step one.
    if int(cfg.bl_pbl_physics) in (MYJ_PBL_SCHEME, QNSE_PBL_SCHEME):
        # MYJ's two carried columns, for its selector only, on the same
        # terms as MYNN's block below.  TKE_MYJ is genuinely PROGNOSTIC --
        # it is read as 2*TKE at the top of every call and rewritten at the
        # bottom (module_bl_myjpbl.F:377, :462), and the surface layer's
        # PBLH scan reads it too -- so a restart that dropped it would
        # resume a different boundary layer.
        #
        # TKE_MYJ cold-starts at EPSQ2, NOT at zero.  MYJPBLINIT's
        # non-restart block is `TKE_MYJ(I,K,J)=EPSQ2` with epsq2=0.2
        # (module_bl_myjpbl.F:1725, share/module_model_constants.F:92,
        # commented "initial TKE"); only RUBLTEN/RVBLTEN/RTHBLTEN/RQVBLTEN
        # and EXCH_H are zeroed there.  Zero would be WRONG, not merely
        # different, and the mechanism is MIXLEN's LPBL scan: q2 = 2*TKE
        # and the scan threshold is EPSQ2*FH = 0.202, so WRF's seed
        # (q2 = 0.4) falls through to LPBL=1 and the Blackadar EL0 branch
        # runs the whole column, while a zero seed trips the scan at the
        # first level tested and pins LPBL = LMH-1.  On a 30-level 100 m
        # column that is pblh 2900 m against 100 m on step one, and the
        # step-1 PBLH feeds the surface layer too (BTGH -> WSTAR2 -> u*),
        # so the divergence is not confined to a diagnostic.  A zero
        # column additionally makes MIXLEN's SQ (a sum of sqrt(q2))
        # exactly zero, so EL0=MIN(ALPH*SZQ*0.5/SQ,EL0MAX) is a 0/0 WRF
        # never reaches.  Pinned in tests/test_myj_port.py against the
        # authority's own EPSQ2, which is a literal here for the reason
        # state.py's Shin-Hong cold start gives: core must not import the
        # verification tree.
        #
        # EL_MYJ genuinely is zero at cold start, but not because
        # MYJPBLINIT says so -- EL_MYJ is not one of its arguments at all
        # (module_bl_myjpbl.F:1694-1697).  It is INTENT(OUT) on MYJPBL and
        # rewritten from `EL_MYJ(its:ite,:,jts:jte) = 0.` at the top of
        # every call (:341), so its cold-start value is unobservable; zero
        # is both WRF's Registry default and what the first call writes.
        #
        # The names are MYJ_PBL_STATE_3D, the tuple the VRAM estimate
        # prices; a name added there without a cold start here is a
        # KeyError at initialization rather than an unpriced array.
        #
        # QNSE (bl_pbl_physics=4) carries the same two columns under the
        # same dummies (module_bl_qnsepbl.F:333, :429-430) and cold-starts
        # TKE at QNSEPBLINIT's EPSQ2L = 0.01 instead (:1357): its MIXLEN
        # scans q2 = 2*TKE = 0.02 against EPSQ2L*FH = 0.0101, so WRF's seed
        # also falls through to LPBL = 1 on step one.
        tke_seed = (QNSE_TKE_COLD_START
                    if int(cfg.bl_pbl_physics) == QNSE_PBL_SCHEME
                    else MYJ_TKE_COLD_START)
        cold_start = {"tke_myj": tke_seed, "el_myj": 0.0}
        for name in MYJ_PBL_STATE_3D:
            f[name] = cp.full((cfg.nz, *shape), cold_start[name],
                              dtype=DTYPE)
    if int(cfg.bl_pbl_physics) == 10:
        for name in TEMF_PBL_STATE_3D:
            f[name] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
        f["te_temf"][...] = DTYPE(1e-3)
        for name in (*TEMF_PBL_STATE_2D, *TEMF_SFCLAY_STATE_2D,
                     "exch_temf", "temf_tskold"):
            f[name] = cp.zeros(shape, dtype=DTYPE)
    if int(cfg.bl_pbl_physics) == EEPS_PBL_SCHEME:
        # EEPS's PBL-owned TKE/dissipation copy, PEK_PBL/PEP_PBL, at
        # EEPSINIT's non-restart values minpek/minpep
        # (module_bl_eepsilon.F:1122-1135).  The first PBL call copies it
        # into the state's transported PEK_ADV/PEP_ADV (:227-230), so a cold
        # start runs from these values everywhere.  A restart restores
        # both pairs and never re-runs this seed.
        from woof.core.eeps_pbl import EEPS_MINPEK, EEPS_MINPEP
        if int(cfg.sf_sfclay_physics) == MYJ_SFCLAY_SCHEME:
            # Registry myjsfcscheme independently activates TKE_PBL
            # (v4.7.1 Registry.EM_COMMON:3140). EEPSINIT never seeds it
            # and EEPS never writes it: the Registry allocation's zero
            # survives, independently of the prognostic PEK fields.
            f["tke_myj"] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
        cold_start = {"pek_pbl": EEPS_MINPEK, "pep_pbl": EEPS_MINPEP}
        for name in EEPS_PBL_STATE_3D:
            f[name] = cp.full((cfg.nz, *shape), cold_start[name],
                              dtype=DTYPE)
    if int(cfg.bl_pbl_physics) == MRF_PBL_SCHEME:
        # MRF's HOL, for its selector only (a plane in every other run
        # would change its restart inventory and VRAM budget).  Zero is
        # WRF's Registry cold state; the scheme writes it on every call
        # before anything reads it.
        for name in MRF_PBL_DIAGNOSTICS_2D:
            f[name] = cp.zeros(shape, dtype=DTYPE)
    if qnse_mfshconv_active(cfg):
        # The EDMF mass flux's carried RC_MF and its published EDKF set,
        # for that pairing only.  Registry cold start zero for all twelve
        # (rc_mf has no initializer; mfshconvpblinit zeroes the rest,
        # module_bl_mfshconvpbl.F:2575-2593, module_physics_init.F:3802).
        for name in MFSHCONV_STATE_3D + MFSHCONV_OUTPUTS_3D:
            f[name] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
    if int(cfg.bl_pbl_physics) == BOULAC_PBL_SCHEME:
        # BouLac's columns and restart flux diagnostics, for its selector only.
        # TKE_PBL is PROGNOSTIC (INOUT, read at the top of every
        # call and rewritten at the bottom, module_bl_boulac.F:250, :360),
        # so a restart that dropped it would resume a different boundary
        # layer.  The cold start is BOULACINIT's (:940-954): TKE_PBL =
        # 0.0001, which is also the scheme's floor temin; EL_PBL is
        # rewritten by every call, so its zero is unobservable.  The names
        # and values are physics_inventory's BOULAC_STATE_3D /
        # BOULAC_COLD_START, the tables the VRAM estimate prices.
        for name in BOULAC_STATE_3D:
            f[name] = cp.full((cfg.nz, *shape), BOULAC_COLD_START[name],
                              dtype=DTYPE)
    if int(cfg.bl_pbl_physics) == UW_PBL_SCHEME:
        # The UW scheme's carried and published fields, for its selector
        # only, on the MYJ/MYNN terms above.  WRF's cold start
        # (camuwpblinit, module_bl_camuwpbl_driver.F:1061-1073): TKE_PBL
        # = epsq2 on the mass levels, everything else zero; the first step
        # re-zeroes the diffusivities and the residual stress itself
        # (:436-441, :465-468), so their cold value is unobservable.
        # uw_cldfra is WRF's grid%cldfra: zero until the first radiation
        # call writes it, which WRF makes on itimestep 1.
        for name in UWPBL_STATE_FULL + UWPBL_DIAGNOSTICS_FULL:
            f[name] = cp.zeros((cfg.nz + 1, *shape), dtype=DTYPE)
        f["tke_pbl"][:cfg.nz] = DTYPE(0.2)
        for name in UWPBL_STATE_2D + UWPBL_DIAGNOSTICS_2D:
            f[name] = cp.zeros(shape, dtype=DTYPE)
        for name in UWPBL_HELD_3D:
            f[name] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
    if int(cfg.bl_pbl_physics) == GBM_PBL_SCHEME:
        # GBM's carried and published (nz) fields, for its selector only,
        # on the MYJ/UW terms above, at gbmpblinit's cold start
        # (module_bl_gbmpbl.F:1243-1256): TKE_PBL = 0.001, everything else
        # zero (EXCH_H is already the zero plane above).  TKE_PBL is
        # prognostic and rides the restart in ``fields``.
        for name, cold in GBMPBL_STATE_3D.items():
            f[name] = cp.full((cfg.nz, *shape), cold, dtype=DTYPE)

    if int(cfg.bl_pbl_physics) == KEPS_PBL_SCHEME:
        # K-epsilon's carried and published fields, for its selector only,
        # on the MYJ/MYNN terms above.  Zero is WRF's Registry cold state,
        # and it is unobservable: the scheme's own first two calls
        # (itimestep <= 2) set TKE, dissipation and TPE (and their advected
        # copies) to its floors and the Prandtl number to one before
        # anything reads them (module_bl_keps.F:250-258).
        for name in (*KEPS_FIELDS, *KEPS_DIAGNOSTICS_3D):
            value = getattr(state, name, None)
            f[name] = (value if value is not None
                       else cp.zeros((cfg.nz, *shape), dtype=DTYPE))

    from woof.core.cam5_runtime import initialize_fields as initialize_cam_fields
    initialize_cam_fields(f, cfg)
    if int(cfg.bl_pbl_physics) == 5:
        for name in MYNN_PBL_STATE_3D:
            f[name] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
        if cfg.bl_mynn_version == "wrf_471":
            from woof.core.mynn471_gpu import diagnostic_shapes
            for name, dims in diagnostic_shapes(cfg).items():
                f[name] = cp.zeros(dims, dtype=DTYPE)
        if cfg.bl_mynn_version == "wrf_480":
            from woof.core.mynn480_gpu import diagnostic_shapes as diagnostic_shapes_480
            for name, dims in diagnostic_shapes_480(cfg).items():
                f[name] = cp.zeros(dims, dtype=DTYPE)
        if cfg.bl_mynn_tkeadvect:
            # The physics slot and dycore share one cross-step carrier.
            f["qke_adv"] = state.qke_adv
        # Registry.EM_COMMON:3168 allocates TKE_PBL separately from QKE.
        # MYNN never binds it to its wrapper, so its cold state persists.
        f["tke_pbl"] = cp.zeros((cfg.nz + 1, *shape), dtype=DTYPE)
        for name in MYNN_PBL_DIAGNOSTICS_2D:
            f[name] = cp.zeros(shape, dtype=DTYPE)
        for name in MYNN_PBL_DIAGNOSTICS_INT_2D:
            f[name] = cp.zeros(shape, dtype=cp.int32)
    if int(cfg.bl_pbl_physics) == 11:
        # Registry.EM_COMMON:3173 gives the Shin-Hong package TKE_PBL and
        # EL_PBL, and both are stock history.  shinhonginit sets TKE_PBL to
        # epsq2l/2 on the mass levels (module_bl_shinhong.F, epsq2l = 0.01)
        # and EL_PBL stays zero; with shinhong_tke_diag = 0, the only branch
        # this port carries, the scheme never writes either again, so the
        # cold values are what every frame holds (stock WRF 4.6.1 recordings
        # A121, A146, A185: one hash across all 21 frames).  The scheme's own
        # per-step TKE stays published as TKE_SHINHONG.
        f["tke_pbl"] = cp.zeros((cfg.nz + 1, *shape), dtype=DTYPE)
        f["tke_pbl"][:cfg.nz] = DTYPE(0.01) / DTYPE(2.0)
        f["el_pbl"] = cp.zeros((cfg.nz, *shape), dtype=DTYPE)
    # Noah-MP's carried state and published diagnostics, for its selector
    # only, for the same reason: 46 extra 2-D arrays and four snow-stack
    # arrays in a Noah run would change that run's restart inventory, its
    # VRAM budget and its health-descriptor count.  Every one is allocated at
    # zero here and then overwritten by NOAHMP_INIT/SNOW_INIT below -- zero
    # is the Registry cold state but it is not a runnable Noah-MP state.
    # RUC's carried state and its four published driver locals, for its
    # selector only, on the same terms.  Every one is allocated at ZERO, which
    # is deliberate and is WRF's Registry cold state -- and, for six of them,
    # is also the value LSMRUC's own ktau==1 block (:481-565) tests for and
    # repairs: SOILT1 outside 170..400 K is rebuilt from SOILT/TSO(1), QSG is
    # rebuilt from qsn(SOILT), QCG outside 0..0.1 takes QC3D, QVG outside
    # 0..0.1 takes QSG*MAVAIL, RHOSNF is seeded to -1e3 and CHKLOWQ to 1.  So
    # the repair lives in one place, in the driver, rather than being
    # duplicated as an allocation default here.
    if int(cfg.sf_surface_physics) == 3:
        for name in (*RUC_STATE_2D, *RUC_DIAGNOSTICS_2D):
            if name not in f:
                f[name] = cp.zeros(shape, dtype=DTYPE)
        for name in RUC_STATE_3D:
            f[name] = cp.zeros((n_soil, *shape), dtype=DTYPE)
        if cfg.ruc_snow_closure:
            # What binary32 SNOW cannot hold of the snow closure's SWE
            # (experimental).  Two binary32 words hold 48 bits of the mass.
            f["ruc_swe_lo"] = cp.zeros(shape, dtype=DTYPE)
    if int(cfg.sf_surface_physics) == 4:
        from woof.core.noahmp_runtime import state_fields_2d,diagnostic_fields_2d,state_int_fields_2d
        from woof.core.noahmp_runoff_split import carrier_of as _runoff_carrier_of
        for name in (*state_fields_2d(_runoff_carrier_of(cfg),cfg.dveg,cfg.opt_tdrn,cfg.opt_irr,cfg.opt_crop), *diagnostic_fields_2d(cfg.dveg,cfg.opt_crop)):
            f[name] = cp.zeros(shape, dtype=DTYPE)
        if _runoff_carrier_of(cfg)==5:
            f["smoiseq"]=cp.zeros((n_soil,*shape),dtype=DTYPE)
        from woof.core.noahmp_soil_cadence import shapes as cadence_shapes
        from woof.core.noahmp_output import shapes as output_shapes
        for name,field_shape in output_shapes(cfg.noahmp_output,shape).items():
            f[name]=cp.zeros(field_shape,dtype=DTYPE)
        for name,field_shape in cadence_shapes(cfg.soiltstep,shape).items():
            f[name]=cp.zeros(field_shape,dtype=DTYPE)
        from woof.core.noahmp_soil_options import soil_input_shapes
        for name, field_shape in soil_input_shapes(cfg.opt_soil,shape).items():
            f[name]=cp.full(field_shape,np.nan,dtype=DTYPE)
        for name in state_int_fields_2d(cfg.opt_irr,cfg.opt_crop):
            f[name] = cp.zeros(shape, dtype=cp.int32)
        if cfg.opt_crop:f["croptype"]=cp.full((5,*shape),np.nan,dtype=DTYPE)
        for name in NOAHMP_STATE_SNOW_3D:
            f[name] = cp.zeros((NOAHMP_NSNOW, *shape), dtype=DTYPE)
        if cfg.opt_alb == 3:
            from woof.core.snow_papers import STATE_FIELD, STATE_WORDS
            f[STATE_FIELD] = cp.zeros((STATE_WORDS, *shape), dtype=DTYPE)
            if int(getattr(cfg, "snicar_lap_opt", 0) or 0):
                from woof.core.snow_papers import (LAP_FIELD, LAP_WORDS,
                    LAP_DEPOSITION_FIELD, LAP_DEPOSITION_WORDS)
                f[LAP_FIELD] = cp.zeros((LAP_WORDS, *shape), dtype=DTYPE)
                f[LAP_DEPOSITION_FIELD] = cp.zeros((LAP_DEPOSITION_WORDS, *shape), dtype=DTYPE)
        if getattr(cfg, "noahmp_wetland", 0):
            # Zhang et al. (2022) wetland store, its two static maps and two
            # diagnostics; only for the option, so an off run's restart
            # inventory and VRAM are unchanged.
            from woof.core.noahmp_wetland import STATE, STATIC, DIAGNOSTICS
            for name in (*STATE, *STATIC, *DIAGNOSTICS):
                f[name] = cp.zeros(shape, dtype=DTYPE)
        for name in NOAHMP_STATE_SNOWSOIL_3D:
            f[name] = cp.zeros((NOAHMP_NSNOW + n_soil, *shape), dtype=DTYPE)

    from woof.core.physics_inventory import cumulus_state_layout
    from woof.core.kfcup_contract import KFCUP_STATE_ROWS
    cup_initial = ({row["name"]: row["initial"] for row in KFCUP_STATE_ROWS}
                   if int(cfg.cu_physics) == 10 else {})
    for name, (field_shape, dtype) in cumulus_state_layout(cfg).items():
        f[name] = (cp.full(field_shape, cup_initial[name], dtype=dtype)
                   if name in cup_initial else cp.zeros(field_shape, dtype=dtype))
    if cfg.cu_physics == 93:
        # Static geometry belongs to initialization. bind_driver runs on
        # every due call and must neither copy from host nor reset HBOT.
        # Native start_em initializes HTOP/HBOT to zero; a restart restores
        # their saved values through the ordinary fields inventory.
        from woof.core.gf import gd_band_flags
        from woof.core.ieva import _periodic_x, _periodic_y
        f["gd_band"][...] = cp.asarray(gd_band_flags(
            cfg.ny, cfg.nx, _periodic_x(cfg), _periodic_y(cfg)))

    # Noah's parameter tables belong to sf_surface_physics=2 ONLY.  Loading
    # them for any nonzero LSM would hand a RUC/Noah-MP driver Noah's
    # VEGPARM/SOILPARM/GENPARM bundle and make wrfout's live-surface gate
    # (which keys on noah_params) claim a Noah state that never ran.
    if noah_params is None and int(cfg.sf_surface_physics) == 2:
        noah_params = pack_params(load_tables(mminlu=landuse_dataset))
    if noah_params is not None and int(cfg.sf_surface_physics) != 2:
        raise ValueError(
            "noah_params is the sf_surface_physics=2 parameter bundle and "
            f"cannot be attached to sf_surface_physics="
            f"{cfg.sf_surface_physics}")

    # Noah-MP's own tables and solar geometry, for its selector ONLY.  The
    # geometry defaults to the radiation callable's arrays because WRF's
    # COSZEN reaches the surface driver from the radiation driver; it is
    # accepted separately so a radiation-free Noah-MP run is possible without
    # inventing a latitude.
    # RUC's own tables, for its selector ONLY.  RUC reads the RUC sections of
    # the same three files Noah reads (VEGPARM's MODI-RUC/USGS-RUC blocks and
    # SOILPARM's STAS-RUC block), which is why woof/io/restart.py can bind
    # its parameter identity to the same packaged asset roles; it is a
    # different bundle object over the same bytes, not Noah's bundle reused.
    ruc_params = None
    if int(cfg.sf_surface_physics) == 3:
        # ``n_soil`` and not the module default.  RUC_STATE_3D above is
        # allocated at ``n_soil = soil_layer_count(cfg)``, so leaving the
        # parameters at their nine-level default made a six-level request
        # allocate a six-level slab and hand the driver a NINE-level zs --
        # the geometry mismatch ``ruc_cold_start`` refuses a few lines
        # below.  That refusal was the only thing standing between a
        # six-level config and a run on the wrong soil depths, and it made
        # the geometry unreachable rather than safe: this is the line that
        # makes the two the same run.
        # A [physics_params] set that scales VEGPARM columns hands its
        # edited bundle here; without one (every default run) the helper
        # returns None and the parameters load the pinned tables exactly
        # as before.
        from woof.physics_params import ruc_bundle_for_forecast
        from woof.core.ruc import load_ruc_parameters
        from woof.core.physics_param_gpu import scale_physics_param_values
        ruc_params = RucRuntimeParameters(
            ruc_bundle_for_forecast(load_ruc_parameters, scale_physics_param_values),
            dataset_identifier=landuse_dataset,
            seaice_albedo_default=cfg.seaice_albedo_default,
            num_soil_layers=n_soil,
            rdlai2d=bool(cfg.rdlai2d),
            fractional_seaice=int(cfg.fractional_seaice))
        if ruc_params.rdlai2d:
            # rdlai2d keeps the LAI a road seeds from LAI12M at the start
            # date (real.exe, module_initialize_real.F:1197) and SOILVEGIN
            # never overwrites it (module_sf_ruclsm.F:7075).  The 2.0
            # allocation default is no leaf area any source carries, so the
            # field starts not-a-number and ruc_lsm_step refuses, at its
            # first call, a road that seeded none.
            f["lai"].fill(np.nan)
        # Fractions are immutable geography. Validate their values once,
        # avoiding a full-grid device reduction at every surface call.
        from woof.core.ruc_mosaic import mosaic_fractions
        for switch, name, maximum in (
                (cfg.mosaic_lu, "landusef", len(ruc_params.vegetation.rows)),
                (cfg.mosaic_soil, "soilctop", len(ruc_params.bundle.soil.rows))):
            if switch:
                f[name] = mosaic_fractions(f[name], shape, name, maximum,
                                            arrays=cp)
        if cfg.mosaic_lu:
            required_categories = max(int(ruc_params.vegetation.scalars[key])
                                      for key in ("CROP", "NATURAL"))
            if f["landusef"].shape[0] < required_categories:
                raise ValueError(
                    "RUC LANDUSEF omits the crop/natural categories read by irrigation")

    if xice_threshold is not None and int(cfg.sf_surface_physics) != 4:
        raise ValueError(
            "xice_threshold is the Noah-MP sea-ice classification "
            "threshold (sf_surface_physics=4); RUC resolves its own from "
            "RunConfig.fractional_seaice (woof/core/ruc_runtime.py).  Got "
            "sf_surface_physics="
            f"{cfg.sf_surface_physics}")
    noahmp_params = None
    noahmp_geometry = None
    if int(cfg.sf_surface_physics) == 4:
        selected_options = {name: int(getattr(cfg, name)) for name in
                            ("opt_alb", "opt_stc", "opt_rsf", "opt_btr")}
        if cfg.noahmp_output!=1 or cfg.noahmp_acc_dt!=0.0:
            selected_options.update(noahmp_output=cfg.noahmp_output,noahmp_acc_dt=cfg.noahmp_acc_dt)
        if cfg.soiltstep > 0:
            selected_options["soiltstep"]=float(cfg.soiltstep)
        if cfg.opt_soil != 1:
            selected_options["opt_soil"] = int(cfg.opt_soil)
        if cfg.opt_snf != 1:
            selected_options["opt_snf"] = int(cfg.opt_snf)
        if cfg.dveg != 4:
            selected_options["dveg"] = int(cfg.dveg)
        if cfg.opt_inf != 1:
            selected_options["opt_inf"] = int(cfg.opt_inf)
        if cfg.opt_crop:selected_options["opt_crop"]=int(cfg.opt_crop)
        if cfg.opt_irr or cfg.opt_irrm:
            selected_options.update(opt_irr=cfg.opt_irr,opt_irrm=cfg.opt_irrm)
        if cfg.opt_tdrn:
            selected_options["opt_tdrn"]=int(cfg.opt_tdrn)
        if cfg.opt_infdv:
            selected_options["opt_infdv"]=int(cfg.opt_infdv)
        if cfg.opt_run != 3:
            selected_options["opt_run"] = int(cfg.opt_run)
        if getattr(cfg, "opt_runsub", 0):
            selected_options["opt_runsub"] = int(cfg.opt_runsub)
        from woof.core.noahmp_runoff_split import carrier_of as _runoff_carrier_of
        if _runoff_carrier_of(cfg)==5:selected_options["wtddt"]=float(cfg.wtddt)
        if cfg.opt_rad != 3:
            selected_options["opt_rad"] = int(cfg.opt_rad)
        if cfg.opt_frz != 1:
            selected_options["opt_frz"] = int(cfg.opt_frz)
        if cfg.opt_scf != 1:
            selected_options["opt_scf"] = int(cfg.opt_scf)
        if cfg.opt_sfc != 1:
            selected_options["opt_sfc"] = int(cfg.opt_sfc)
        if cfg.opt_crs != 1:
            selected_options["opt_crs"] = int(cfg.opt_crs)
        if cfg.opt_tbot != 2:
            selected_options["opt_tbot"] = int(cfg.opt_tbot)
        if cfg.opt_gla != 1:
            selected_options["opt_gla"] = int(cfg.opt_gla)
        if cfg.opt_snow_compact != 1:
            # Snow compaction C_bd(T_air, p_sfc): re-implemented from
            # published descriptions, not bitwise to upstream.
            selected_options["opt_snow_compact"] = int(cfg.opt_snow_compact)
        if cfg.opt_tksno != 1:
            selected_options["opt_tksno"] = int(cfg.opt_tksno)
        if int(getattr(cfg, "noahmp_snow_tinit", 1)) != 1:
            selected_options["snow_tinit"] = int(cfg.noahmp_snow_tinit)
        if cfg.opt_alb == 3:
            from woof.core.snow_papers import settings, lap_settings
            selected_options["snicar_options"] = settings(cfg)
            if int(getattr(cfg, "snicar_lap_opt", 0) or 0):
                selected_options["snicar_options"] = {**settings(cfg), **lap_settings(cfg)}
        if getattr(cfg, "noahmp_melt_reset_esat", False):
            # Correct-mode SN1 (woof/correct_mode.py).
            selected_options["melt_reset_esat"] = True
        if getattr(cfg, "noahmp_wetland", 0):
            selected_options["wetland"] = int(cfg.noahmp_wetland)
        noahmp_params = (NoahmpRuntimeParameters(dataset_identifier=landuse_dataset,
                                                **selected_options)
                         if xice_threshold is None and not cfg.fractional_seaice
                         else NoahmpRuntimeParameters(
                             dataset_identifier=landuse_dataset,
                             xice_threshold=(0.02 if cfg.fractional_seaice else float(xice_threshold)),
                             **selected_options))
        # The resident route serves every Noah-MP option set (2.9.14), so the
        # finite table pool is uploaded once for all of them.
        if noahmp_params.uses_device_surface_layout():
            from woof.core.noahmp_surface_device import parameter_pool
            parameter_pool(noahmp_params, 4)
            if int(cfg.opt_soil)==3:
                from woof.core.noahmp_soil_options import pedotransfer_coefficients
                pedotransfer_coefficients(noahmp_params)
        latitude = (noahmp_latitude if noahmp_latitude is not None
                    else radiation_latitude)
        longitude = (noahmp_longitude if noahmp_longitude is not None
                     else radiation_longitude)
        start_time = (noahmp_start_time if noahmp_start_time is not None
                      else radiation_start_time)
        if latitude is None or longitude is None or start_time is None:
            raise ValueError(
                "sf_surface_physics=4 needs noahmp_latitude, "
                "noahmp_longitude and noahmp_start_time (or the radiation_* "
                "equivalents): Noah-MP reads COSZ, XLAT, JULIAN and YR, and "
                "a silent zero latitude at day zero would run every column "
                "on the equator at New Year")
        noahmp_geometry = NoahmpSolarGeometry(
            start_time,
            cp.asnumpy(cp.asarray(latitude)) if hasattr(
                latitude, "__cuda_array_interface__") else latitude,
            cp.asnumpy(cp.asarray(longitude)) if hasattr(
                longitude, "__cuda_array_interface__") else longitude, generation=getattr(cfg, "solar_generation", "wrf_480"))
        guard_noahmp_glacier_columns(f, noahmp_params)
        if not radiation_active:
            # WRF's COSZEN is a radiation-driver carrier.  With radiation
            # disabled there is no future writer in WRF's own design, so
            # woof supplies one: the seed below is the t=0 value of the
            # analytic provider that PhysicsDriver._update_analytic_coszen
            # then refreshes on the radiation cadence for the rest of the
            # run.  Through 1.8.9 this WAS the whole story -- one value,
            # never updated -- so a multi-hour Noah-MP run computed its
            # canopy radiative transfer against its first minute's sun.
            generation = getattr(cfg, "solar_generation", "wrf_480")
            if WRF_EXACT and generation == "wrf_461":
                # Strict wrf_461: WRF 4.6.1's radiation-call cosine at t=0.
                from woof.core.wrf_radiation_clock import wrf_radiation_coszen
                f["coszen"][...] = wrf_radiation_coszen(
                    noahmp_geometry.start_time, 0.0,
                    cfg.radt if cfg.radt > 0.0 else cfg.radt_minutes,
                    noahmp_geometry.latitude_deg,
                    noahmp_geometry.longitude_deg)
            else:
                from woof.core.dudhia import wrf_solar_geometry
                interval = _physics_period_seconds(
                    cfg.radt if cfg.radt > 0.0 else cfg.radt_minutes, cfg)
                from woof.core.solar import solar_period_seconds
                interval = solar_period_seconds(cfg, interval)
                coszen, _ = wrf_solar_geometry(
                    noahmp_geometry.start_time,
                    noahmp_geometry.latitude_deg,
                    noahmp_geometry.longitude_deg,
                    hour_offset_seconds=0.5 * interval, generation=generation,
                    start_time=noahmp_geometry.start_time)
                f["coszen"][...] = cp.asarray(coszen, dtype=DTYPE)

    carriers = CarrierContract(
        getattr(cfg, "surface_radiation_policy",
                SURFACE_RADIATION_POLICY_REQUIRED))
    # SEED THE CONTRACT with each carrier's TRUE origin at t=0.
    #
    # GLW: _resolve_initial_glw's three provenances map onto the contract
    # without loss, and the mapping is where the old defect dies.  "scheme"
    # means the buffer is SCRATCH -- the fill is DECLARED_CONSTANT_GLW_WM2
    # only because that is the number 1.8.7 allocated and a healthy run
    # must stay byte-for-byte what it was -- so its source is UNWRITTEN
    # until a radiation call actually writes it.  That is the whole of
    # "the constructor's 300.0 seed can never be silently consumed": if a
    # surface call arrives before any radiation call has run, the contract
    # refuses instead of integrating the allocation fill.  "unused" is
    # unwritten for the same reason and consumes nothing.  "declared" is
    # the caller's own number or the caller's own field, and the two are
    # different sources because a receipt that cannot tell a typed
    # constant from a source dataset's GLW is not a receipt.
    if glw_provenance == "declared":
        carriers.declare(
            "glw",
            source=(CARRIER_SOURCE_EXTERNAL_ARRAY
                    if hasattr(glw, "shape") and getattr(glw, "ndim", 0)
                    else CARRIER_SOURCE_DECLARED_CONSTANT))
    else:
        carriers.declare("glw", source=CARRIER_SOURCE_UNWRITTEN)
    # SWDOWN/GSW/COSZEN all start unwritten.  swdown's argument default is
    # None precisely so that "the caller said nothing" and "the caller
    # typed a number" are different states; a caller-supplied value is a
    # declaration and is labelled as one.
    carriers.declare(
        "swdown",
        source=(CARRIER_SOURCE_UNWRITTEN if swdown is None else
                CARRIER_SOURCE_EXTERNAL_ARRAY
                if hasattr(swdown, "shape") and getattr(swdown, "ndim", 0)
                else CARRIER_SOURCE_DECLARED_CONSTANT))
    if int(getattr(cfg, "grav_settling", 0) or 0):
        # WRF's grav_settling (woof.core.fog_settling): VDFG, FGDP and
        # DFGDP, the fogsettling1/2 packages' state (Registry.EM_COMMON:
        # 1151-1153, :3228-3229), zero at the start as WRF allocates them,
        # serialized with the surface inventory.
        from woof.core.fog_settling import STATE_FIELDS as _fog_fields
        for name in _fog_fields:
            if name not in f:
                f[name] = cp.zeros(shape, dtype=DTYPE)
    if int(getattr(cfg, "swint_opt", 0)) == 1:
        # WRF swint_opt = 1 (woof.core.swint): the fit coefficients, the
        # reference call, SWDDIR/SWDDIF/SWDDNI and the radiation-call
        # albedo, zero at the start as WRF's misc state is, serialized
        # with the surface inventory.  GSW joins too where the land
        # surface did not already allocate it: interp_sw_radiation writes
        # it on every step.
        from woof.core.swint import STATE_FIELDS as _swint_fields
        for name in (*_swint_fields, "gsw"):
            if name not in f:
                f[name] = cp.zeros(shape, dtype=DTYPE)
    if int(getattr(cfg, "swint_opt", 0)) == 2:
        from woof.core.farms import FARMS_FIELDS
        for name in FARMS_FIELDS:
            f[name] = cp.zeros(shape, dtype=DTYPE)
    if int(getattr(cfg, "alb_sol", 0)) == 1:
        if landuse_dataset not in ("MODIFIED_IGBP_MODIS_NOAH", "MODI-RUC"):
            raise ValueError(
                "alb_sol=1 needs the 21-category MODIS vegetation table: "
                f"{landuse_dataset!r} assigns different meanings to IVGTYP; "
                "write alb_sol = 0 under [shared] to run on these land classes")
        f["albsol"] = f["albedo"].copy()
        f["albbcksol"] = f["albbck"].copy()
    if "gsw" in f:
        carriers.declare("gsw", source=CARRIER_SOURCE_UNWRITTEN)
    if "coszen" in f:
        carriers.declare(
            "coszen",
            source=(CARRIER_SOURCE_ANALYTIC_GEOMETRY if not radiation_active
                    else CARRIER_SOURCE_UNWRITTEN),
            model_time=(0.0 if not radiation_active else None))

    if cfg.tslist and cfg.max_ts_locs and radiation_latitude is not None and radiation_longitude is not None:
        f["tslist_lat"] = cp.ascontiguousarray(_as_2d(radiation_latitude, shape, "tslist XLAT"))
        f["tslist_lon"] = cp.ascontiguousarray(_as_2d(radiation_longitude, shape, "tslist XLONG"))
    driver = PhysicsDriver(state, cfg, f, result, noah_params,
                           radiation=radiation, cumulus=cumulus,
                           noahmp_params=noahmp_params,
                           noahmp_geometry=noahmp_geometry,
                           ruc_params=ruc_params,
                           glw_provenance=glw_provenance,
                           carriers=carriers)
    if cfg.cu_physics == 93:
        # The initial history frame precedes the first cumulus call.
        # Publish the same zero-initialized native diagnostics there.
        driver.cumulus_callable.bind_driver(driver)
    from woof.physics_registry import column_surface_contract, validate_column_surface_settings
    column_contract = column_surface_contract(cfg.sf_surface_physics)
    driver.column_surface_params = None
    if column_contract is not None:
        import hashlib
        import importlib
        from types import SimpleNamespace
        from datetime import datetime
        validate_column_surface_settings(cfg)
        if landuse_dataset in column_contract.get("refused_landuse", {}):
            refusal = column_contract["refused_landuse"][landuse_dataset]
            raise ValueError(refusal["reason"] if isinstance(refusal, dict) else refusal)
        try:
            code = column_contract["mminlu_codes"][landuse_dataset]
        except KeyError:
            raise ValueError(f"land-use map {landuse_dataset!r} cannot map to this column surface") from None
        if radiation_latitude is None or radiation_start_time is None:
            raise ValueError("the column land surface needs latitude and start time for its vegetation calendar")
        module = importlib.import_module(column_contract["module"])
        start = radiation_start_time
        if isinstance(start, str):
            start = datetime.fromisoformat(start.replace("Z", "+00:00"))
        for binding in column_contract["state_bindings"].values():
            if ':' not in binding and binding not in f:
                f[binding] = cp.zeros(shape, dtype=(cp.int32 if binding in column_contract.get("integer_state", []) else DTYPE))
        f["xice_save"] = f["xice"].copy()
        latitude = _as_2d(radiation_latitude, shape, "latitude")
        ncol = int(f["tsk"].size)
        static = cp.empty((len(module.STATIC), ncol), dtype=DTYPE)
        values = (f["xland"], f["ivgtyp"], latitude, code,
                  radiation_scheme_ids(cfg)[1], driver.bldt_seconds)
        for k, value in enumerate(values):
            static[k] = cp.asarray(value, dtype=DTYPE).reshape(-1)
        tables = module.load_tables()
        f["_ssib_status"] = cp.zeros(1, dtype=cp.int32)
        owner = SimpleNamespace(module=module, contract=column_contract,
            function=module.kernel(tables, resident=True, direct_forcing=True),
            static=static, start_time=start, xice_threshold=column_contract["xice_threshold"],
            restart_identity=dict(table_sha256=hashlib.sha256(tables.tobytes()).hexdigest(),
                dataset=landuse_dataset, start_time=start.isoformat(),
                latitude_sha256=hashlib.sha256(cp.asnumpy(latitude).tobytes()).hexdigest()))
        # Bind after initialization publishers have supplied their final views.
        # Restart restores in place; these addresses then remain stable.
        owner.records = None
        driver.column_surface_params = owner
    if int(getattr(cfg, "ifire", 0)) == 2:
        from woof.core.sfire_coupler import FireCoupler
        if fire_static_data is None and cfg.fire_static:
            from woof.static.sfire import load_fire_static
            fire_static_data = load_fire_static(cfg.fire_static, expected_grid_spec=fire_grid_spec)
        if fire_static_data is not None and "ZNT" in fire_static_data:
            f["znt"][...] = cp.asarray(fire_static_data["ZNT"], dtype=DTYPE)
        if (cfg.fmoist_run and cfg.sf_sfclay_physics == 0
                and cfg.sf_surface_physics == 0):
            from woof.core.sfire_ideal import diagnose_moisture_surface
            atmosphere = _prepare_atmosphere(state)
            diagnose_moisture_surface(atmosphere, state.cf1, state.cf2,
                                      state.cf3, f)
        driver.fire = FireCoupler(state, cfg, f, fire_static_data)
        driver.call_counts["fire"] = 0
    if cam_ozone is not None:
        driver.cam_ozone = cam_ozone
    # CLASSIFICATION RECEIPT: which source decided XLAND and how many
    # columns each surface class took under the active identity.  Rebuilt
    # at every construction from the same inputs (restart classification:
    # rebuild), and published so a run can answer "who decided these were
    # water" with a name instead of a diff.
    surface_classification = {
        "xland_source": xland_source,
        "xland_land_columns": int((resolved_xland
                                   < DTYPE(1.5)).sum()),
        "xland_water_columns": int((resolved_xland
                                    >= DTYPE(1.5)).sum()),
    }
    if noahmp_params is not None:
        masks = classify_noahmp_surface(
            f["xland"], f["xice"], f["ivgtyp"],
            xice_threshold=noahmp_params.xice_threshold,
            isice=int(noahmp_params.land_use.isice))
        surface_classification.update({
            "xice_threshold": float(noahmp_params.xice_threshold),
            "sea_ice_columns": int(masks["sea_ice"].sum()),
            "open_water_columns": int(masks["open_water"].sum()),
            "sflx_land_columns": int(masks["sflx_land"].sum()),
            "glacier_columns": int(masks["glacier"].sum()),
        })
    if cfg.shcu_physics == 3:
        # The PBL's WSTAR and DELTA that GRIMS reads.  Made here, not at the
        # first PBL call: a split or streamed run plans its fields at step 0.
        for name in ("shcu_wstar", "shcu_delta"):
            f[name] = cp.zeros(shape, dtype=DTYPE)
    if cfg.shcu_physics == 5:
        from woof.core.deng_contract import INTEGER
        for name in INTEGER:
            f[name] = cp.ones(shape, dtype=cp.int32)
        if radiation_longitude is None or radiation_start_time is None:
            raise ValueError("Deng requires the real forecast longitude and UTC start time")
        f['deng_xlong'] = cp.ascontiguousarray(cp.asarray(radiation_longitude, dtype=DTYPE).reshape(shape))
    driver.tmn_start_time = radiation_start_time
    if cfg.tmn_update == 1 and radiation_start_time is None:
        raise ValueError("tmn_update=1 requires radiation_start_time for the daily and yearly surface calendar")
    driver.surface_classification = surface_classification
    driver.lake_initialization_receipt = lake_init_receipt
    if getattr(state, "chem", None) is not None:
        # The chem processes' mass-grid geometry (DESIGN 2.5): the fire
        # process remaps satellite fire pixels onto these points and the
        # GSL fire-type rules read them.  Exported only on a chem domain, so
        # a chem-off driver's fields and allocations are what they were.
        from woof.core.chem_geometry import export_chem_geometry
        export_chem_geometry(f, radiation_latitude, radiation_longitude,
                             state=state, start_time=radiation_start_time)
    if int(cfg.sf_surface_physics) == 7:
        from woof.core.pxlsm_runtime import initialize as initialize_px
        driver.pxlsm_params = initialize_px(
            driver.fields, cfg, landusef=landusef, soilctop=soilctop,
            soilcbot=soilcbot, imperv=imperv, canfra=canfra)
        if lsm_cold_start:
            from woof.core.pxlsm_runtime import cold_start as px_cold_start
            px_cold_start(f, pack_params(load_tables(mminlu=landuse_dataset)))
    if int(cfg.sf_surface_physics) == 3 and lsm_cold_start:
        # ruclsminit runs once, before the first step, where
        # module_physics_init.F runs it.  Without it SH2O is whatever the
        # caller supplied for SMOIS and SMFR3D is zero everywhere, which
        # asserts a frozen-soil content of exactly none on a frozen column.
        if cfg.ruc_snow_closure:
            # Snow energy closure (experimental): one consistent pack at the
            # start.  A source cell with SWE but no depth takes depth at
            # 200 kg m-3; depth or cover with no SWE is cleared.  No mass is
            # added or removed.
            ruc_land = (f["xland"] < 1.5) & (f["xice"] < 0.5)
            missing_depth = ruc_land & (f["snow"] > 0) & (f["snowh"] <= 0)
            f["snowh"] = cp.where(missing_depth, f["snow"] * DTYPE(0.005),
                                  f["snowh"])
            ghost_snow = ruc_land & (f["snow"] <= 0) & (
                (f["snowh"] > 0) | (f["snowc"] > 0))
            f["snowh"] = cp.where(ghost_snow, DTYPE(0.0), f["snowh"])
            f["snowc"] = cp.where(ghost_snow, DTYPE(0.0), f["snowc"])
        ruc_cold_start(f, params=ruc_params)
    if int(cfg.sf_surface_physics) == 4 and lsm_cold_start:
        # NOAHMP_INIT/SNOW_INIT run once, before the first step, exactly
        # where module_physics_init.F runs them.  Without this every carrier
        # is at the zeros allocated above, and TV = TG = 0 K is not a cold
        # state -- it is a state whose saturation vapour pressure is
        # negative.
        if cfg.opt_crop:
            from woof.core.noahmp_crop_slab import ingest_statics
            ingest_statics(f,noahmp_crop_inputs)
        from woof.core.noahmp_runoff_split import carrier_of as _runoff_carrier_of
        if _runoff_carrier_of(cfg)==5:
            from woof.core.noahmp_groundwater_slab import ingest
            ingest(f,noahmp_groundwater_inputs,dx=cfg.dx,dy=cfg.dy,
                   mapfac_x=noahmp_groundwater_inputs["MAPFAC_MX"],mapfac_y=noahmp_groundwater_inputs["MAPFAC_MY"])
        if getattr(cfg, "noahmp_wetland", 0):
            # Zhang et al. (2022) static maps, built once at prep in Rust on
            # every core (woof.static.wetland); a restart restores them.
            from woof.static.wetland import build as build_wetland_static
            fsatmx, wcap, receipt = build_wetland_static(
                noahmp_geometry.latitude_deg, noahmp_geometry.longitude_deg,
                float(cfg.dx))
            f["wetfsatmx"][...] = cp.asarray(fsatmx, dtype=DTYPE)
            f["wetcap"][...] = cp.asarray(wcap, dtype=DTYPE)
            import sys as _sys
            print("note: noahmp_wetland static maps (Rust, all cores): "
                  f"{receipt['dem_tiles']} GLO-90 tiles, GLWD cell coverage "
                  f"{receipt['glwd_cell_coverage']:.3f}, DEM cell coverage "
                  f"{receipt['dem_cell_coverage']:.3f}; {receipt['attribution']}",
                  file=_sys.stderr)
        noahmp_cold_start(f, params=noahmp_params,
                          **({"latitude":noahmp_geometry.latitude_deg} if cfg.opt_crop==2 else {}),
                          dzs=NOAH_LAYER_THICKNESS_M,
                          sf_urban_physics=int(
                              getattr(cfg, "sf_urban_physics", 0)))
    if int(cfg.sf_lake_physics) == 1:
        from woof.core.lake import initialize_lake
        if lake_iswater is None:
            if ruc_params is not None:
                lake_iswater = (ruc_params.iswater if ruc_params.iswater is not None
                                else {"USGS-RUC": 16, "MODI-RUC": 17}[
                                    ruc_params.vegetation.name])
            elif noahmp_params is not None:
                lake_iswater = int(noahmp_params.land_use.iswater)
            else:
                lake_iswater = {"USGS": 16, "MODIFIED_IGBP_MODIS_NOAH": 17}.get(
                    landuse_dataset)
                if lake_iswater is None:
                    raise ValueError(
                        "lake initialization needs the land-use table's ISWATER "
                        "category to convert frozen lake cells")
        # The surface's sea-ice threshold (module_surface_driver.F:1365-1368):
        # Resolve the native fractional threshold for each admitted land model.
        lake_xice_threshold = (ruc_params.xice_threshold
                               if ruc_params is not None else (0.02 if cfg.fractional_seaice else 0.5))
        if (lake_mask_flag is not None and int(lake_mask_flag) == 0
                or lake_mask_flag is None and lakemask is None and landuse is None):
            # lakeini's LAKEFLAG=0 branch: inland water and elevated ice
            # become lakes (module_sf_lake.F:5257-5259 of the HRRR fork,
            # ``xice > xice_threshold``). An explicit zero flag overrides a
            # supplied mask.
            f["lakemask"][...] = (
                ((f["ivgtyp"] == int(lake_iswater))
                 | (f["xice"] > DTYPE(lake_xice_threshold)))
                & (state.ht >= DTYPE(cfg.lake_min_elev))).astype(DTYPE)
        driver.lake = initialize_lake(
            f, latitude=(noahmp_geometry.latitude_deg
                         if noahmp_geometry is not None else radiation_latitude),
            lake_depth=lake_depth, lake_depth_flag=lake_depth_flag,
            initial_state=lake_initial_state,
            use_lakedepth=cfg.use_lakedepth,
            lakedepth_default=cfg.lakedepth_default, iswater=lake_iswater,
            # The lake reads the land-surface seam's threshold
            # (module_surface_driver.F:1365-1368); 0.5 for every LSM but
            # RUC, whose parameters resolved it from fractional_seaice.
            xice_threshold=lake_xice_threshold)
        if lake_initial_state is not None:
            # The lake columns hold the analysis's ice.  A fraction at or below
            # lakeini's threshold stayed in XICE, so SEAICE showed ice on cells
            # the sea-ice branch never runs.
            f["xice"] = cp.where(f["lakemask"] == 1, DTYPE(0), f["xice"])
    if int(getattr(cfg, "sf_urban_physics", 0)) > 0:
        # urban_param_init + urban_var_init, after the LSM's own init and
        # on its initialized TSK/TSLB/TMN/SMOIS, exactly where
        # module_physics_init.F:3294-3356 (Noah) and :3437 (Noah-MP) run
        # them.  ``frc_urb2d`` is the input file's urban fraction when it
        # carries one; absent, urban_var_init takes the table's.
        if (int(cfg.sf_urban_physics) == 1 and frc_urb2d is None
                and terrain_drag_static is not None):
            # Source-neutral preparation passes its static carrier here.
            # Read its built-area estimate only under an urban selector;
            # explicit wrfinput fractions retain their own authority.
            frc_urb2d = terrain_drag_static.get("FRC_URB2D")
        _attach_urban(driver, state, cfg, f,
                      noahmp_params=noahmp_params,
                      landuse_dataset=landuse_dataset,
                      frc_urb2d=frc_urb2d,
                      start_time=(noahmp_start_time if noahmp_start_time
                                  is not None else radiation_start_time),
                      latitude=(noahmp_latitude if noahmp_latitude
                                is not None else radiation_latitude),
                      longitude=(noahmp_longitude if noahmp_longitude
                                 is not None else radiation_longitude))
    elif frc_urb2d is not None:
        raise ValueError(
            "frc_urb2d was supplied but sf_urban_physics=0: no urban model "
            "reads it, so the caller's urban fraction would be dropped")
    # WRF's slope_rad / topo_shading (woof.core.topo_radiation): the
    # static slope from this domain's terrain, the held radiation-time
    # geometry, and the scheme asked for its surface diffuse flux.  Only
    # where WRF would run the adjustment, so every other driver is built
    # exactly as before.
    from woof.core.topo_radiation import (TopoShortwave,
                                           request_surface_diffuse,
                                           topo_shortwave_active)
    if topo_shortwave_active(cfg):
        if radiation_latitude is None or radiation_longitude is None:
            raise ValueError(
                "slope_rad = 1 needs the domain's latitude and longitude "
                "(radiation_latitude/radiation_longitude): the slope flux "
                "and the shadow search read the local solar geometry")
        driver.topo_shortwave = TopoShortwave(
            state=state, cfg=cfg, fields=f, latitude=radiation_latitude,
            longitude=radiation_longitude, start_time=radiation_start_time)
        request_surface_diffuse(driver.radiation_callable)
    elif radiation_enabled(cfg):
        # SWNORM is a core history row even with slope_rad=0. Its initialized
        # value persists because no slope producer runs in this branch.
        f["swnorm"] = cp.zeros(shape, dtype=DTYPE)
    if getattr(cfg, "cloud_shadow_3d", 0):
        from woof.core.cloud_shadow3d import attach as attach_cloud_shadow3d
        attach_cloud_shadow3d(
            driver, cfg, shape=shape, latitude=radiation_latitude,
            longitude=radiation_longitude, start_time=radiation_start_time)
    if int(getattr(cfg, "grav_settling", 0) or 0):
        from woof.core.fog_settling import build_fog_settling
        driver.fog_settling = build_fog_settling(cfg, landuse_dataset)
    if int(getattr(cfg, "swint_opt", 0)) == 1:
        # WRF's swint_opt = 1 carrier (woof.core.swint): the per-step
        # zenith cosine and the fit kernels, on this domain's own
        # latitude, longitude and start time.  Only where the config asks
        # for it, so every other driver is built exactly as before.
        from woof.core.swint import ShortwaveInterpolation
        if (radiation_latitude is None or radiation_longitude is None
                or radiation_start_time is None):
            raise ValueError(
                "swint_opt = 1 needs the domain's latitude, longitude and "
                "UTC start time (radiation_latitude/radiation_longitude/"
                "radiation_start_time): the between-call surface shortwave "
                "is evaluated at the local solar zenith angle every step")
        driver.swint = ShortwaveInterpolation(
            start_time=radiation_start_time,
            latitude_deg=radiation_latitude,
            longitude_deg=radiation_longitude, shape=shape, generation=getattr(cfg, "solar_generation", "wrf_480"))
    if int(getattr(cfg, "swint_opt", 0)) == 2:
        from woof.core.farms import FastSurfaceShortwave
        if (radiation_latitude is None or radiation_longitude is None
                or radiation_start_time is None):
            raise ValueError("FARMS needs this domain's latitude, longitude and UTC start time")
        driver.farms = FastSurfaceShortwave(
            start_time=radiation_start_time, latitude_deg=radiation_latitude,
            longitude_deg=radiation_longitude, shape=shape,
            generation=getattr(cfg, "solar_generation", "wrf_480"))
    # WRF's topo_wind / gwd_opt (woof.core.terrain_drag): the topo_wind
    # coefficients from this domain's terrain (start_em.F:1539-1626) and the
    # gwd_opt statistics, on the device once.  Only where either is on, so
    # every other driver is built exactly as before.
    if int(getattr(cfg, "topo_wind", 0) or 0)             or int(getattr(cfg, "gwd_opt", 0) or 0):
        driver.terrain_drag = _attach_terrain_drag(
            state, cfg, f, terrain_drag_static)
    # WRF v4.8.0 kim_tofd (revised MM5 only): SFCLAYREV reads var2d, the
    # prepared VAR statistic, on every call.  Off, nothing is attached and
    # the surface layer runs the unchanged sfclay units.
    if getattr(cfg, "kim_tofd", False) and int(cfg.sf_sfclay_physics) == 1:
        driver.sfclay_varf = _attach_sfclay_form_drag(
            state, cfg, terrain_drag_static)
    if cfg.wind_farm_scheme != "off":
        if getattr(state, "_tile_buffer", False) or state.p.shape != (cfg.nz, cfg.ny, cfg.nx):
            raise ValueError("wind farms currently require a resident whole domain; tiled/ranked turbine ownership is not implemented")
        if cfg.wind_farm_scheme == "fitch_legacy":
            from woof.core.wind_legacy import LegacyFarm
            if wind_legacy_static is None and hydro_parent_geometry is not None:
                latu, lonu = hydro_parent_geometry.latlon_u()
                latv, _ = hydro_parent_geometry.latlon_v()
                wind_legacy_static = dict(XLAT_U=latu, XLONG_U=lonu, XLAT_V=latv)
            driver.wind_farm = LegacyFarm(cfg, state.p.shape, static=wind_legacy_static,
                phb=state.phb[:, None, None] if state.phb.ndim == 1 else state.phb)
            driver.wind_farm_detection = dict(requested="fitch_legacy", enabled=True,
                turbine_count=driver.wind_farm.nt, table_sha256=driver.wind_farm.table_sha256)
            for name in ("tke_rate", "tke_increment"):
                f["wind_legacy_" + name] = getattr(driver.wind_farm, name)
        else:
            from woof.core.wind_farm import attach_wind_farm
            driver.wind_farm, driver.wind_farm_detection = attach_wind_farm(cfg, state.p.shape,
                latitude=radiation_latitude, longitude=radiation_longitude,
                msf=state.msft if state.has_msf else None,
                projection=hydro_parent_geometry,
                z_interface=((state.phb[:, None, None] if state.phb.ndim == 1 else state.phb)
                             + state.php) / DTYPE(c.G))
        # Native-table Fitch farms (induction on, or WRF 4.8.0's original branch)
        # carry THRUST and the resident turbine diagnostics.
        native_fitch = (driver.wind_farm is not None and driver.wind_farm.scheme == "fitch"
                        and hasattr(driver.wind_farm, "thrust"))
        if driver.wind_farm is not None and (driver.wind_farm.scheme == "mav" or native_fitch):
            driver.wind_farm.co = state.cosa
            driver.wind_farm.si = state.sina
            for name in ("power", "tke_rate", "tke_increment", "hub", "turbine_power"):
                f["wind_mav_" + name] = getattr(driver.wind_farm, name)
            if native_fitch:
                f["wind_fitch_thrust"] = driver.wind_farm.thrust
        import json as _wind_json
        print("[wind-farm detection] " + _wind_json.dumps(driver.wind_farm_detection), flush=True)
    if cfg.sst_update:
        # Same bulk SST carrier name as the independent skin-SST port;
        # f["sst"] is always built above, with any bound lake temperature.
        from woof.surface_analysis import bind_surface_analysis
        bind_surface_analysis(driver, cfg, radiation_start_time,
                              radiation_latitude, radiation_longitude)
    # XLAND is static setup data. Validate the scheme's native requirement
    # once here, after surface classification, rather than reducing a device
    # mask and synchronizing the host on every microphysics call.
    from woof.physics_registry import column_microphysics_binding
    column_binding = column_microphysics_binding(cfg.mp_physics)
    if column_binding is not None and column_binding.get('surface_validator'):
        import importlib
        column_module = importlib.import_module(column_binding['module'])
        zone = int(cfg.spec_zone) if (cfg.specified or cfg.nested) else 0
        active_land = f['xland'][zone:-zone, zone:-zone] if zone else f['xland']
        getattr(column_module, column_binding['surface_validator'])(active_land)
    if cfg.seaice_albedo_opt or cfg.seaice_thickness_opt or cfg.seaice_snowdepth_opt:
        from woof.core.seaice_options import attach_inputs
        attach_inputs(driver.fields, cfg, seaice_inputs, shape, _as_2d)
    if cfg.sf_surf_irr_scheme:
        for name, values in irrigation_fields.items():
            driver.fields[name.lower()] = cp.asarray(values)
        driver.fields['irrigation_channel'] = cp.zeros(shape, dtype=DTYPE)
        driver.irrigation_start_time = irrigation_origin
        driver.irrigation_manifest = irrigation_manifest
    state.physics = driver
    if dfi_inputs is not None:
        from woof.core.dfi_model import DfiPhysicsInitialization
        state._dfi_physics_initialization = DfiPhysicsInitialization(state, dfi_inputs)
    # WRF's mp_init, ONCE per domain, exactly where phy_init runs it:
    # module_physics_init.F:1635 calls mp_init as the last physics
    # initializer before fg_init, and mp_init's CASE (THOMPSONAERO) arm
    # (:4522-4538) calls thompson_init -- which installs the synthetic CCN/IN
    # profile whenever the water/ice-friendly aerosol fields arrive unset
    # (module_mp_thompson.F:493-514 for CCN, :531-551 for IN).
    #
    # UNCONDITIONAL by design.  microphysics_init returns an empty receipt
    # for every scheme except 28 (microphysics.py:766-771), so there is no
    # selector test to keep in sync here.
    #
    # ONCE, NOT PER STEP.  Nothing in mp_gt_driver ever refills the profile,
    # and a per-step call would overwrite an advected, activated and
    # scavenged aerosol field with the synthetic one on every step while
    # leaving every clamp and every bound intact -- silent, plausible, and
    # worse than the defect it replaces.
    #
    # PRESENCE-GATED.  thompson_init reaches its two fills only through two
    # independent domain-wide MAXVAL presence tests (:490/:493 for CCN,
    # :528/:531 for IN), which woof honours through
    # thompson_aerosol_state.aerosol_profile_needs_fill.  WRF itself calls
    # thompson_init on restart as well as on a cold start
    # (module_physics_init.F:4525: start_of_simulation .or. restart .or.
    # cycling), so in WRF that presence test -- not the call site -- is what
    # protects an aerosol-bearing domain.
    #
    # WHERE THAT MATTERS IN GPUWM, in call order:
    #   * a NEST: woof/ingest/nest_init.py interpolates nwfa/nifa/nwfa2d
    #     from the parent (its ("nwfa", "") .. ("nifa2d", "") rows) and
    #     woof/core/model.py runs initialize_child BEFORE
    #     runtime.prepare_child_case calls this function, so a child under an
    #     aerosol-bearing parent takes thompson_init's has_CCN branch
    #     (:516-522) exactly as WRF's would -- no refill, and no re-derived
    #     nwfa2d;
    #   * a RESUME: woof's order is prepare -> initialize_physics ->
    #     restore_restart, so the fill DOES run here on the all-zero cold
    #     state and restore_restart then overwrites it with the checkpointed
    #     aerosol.  The resumed run integrates the checkpoint, which is the
    #     property that matters; the receipt records what this call did, not
    #     what the run ends up with.  Both are gated in tests/test_physics.py.
    #
    # An empty receipt is simply not recorded; the property's default is {}.
    receipt = microphysics_cold_start(state, cfg)
    if receipt:
        _MICROPHYSICS_INIT_RECEIPTS[driver] = receipt
    # Carriers must exist before anyone takes an inventory: see
    # woof.core.kf.KainFritsch.ensure_trigger_history.  A cumulus
    # callable without the hook (a synthetic or direct-driver stand-in)
    # is left alone.
    _ensure_carriers = getattr(driver.cumulus_callable, "ensure_carriers", None)
    if _ensure_carriers is not None:
        _ensure_carriers(state)
    _ensure_history = getattr(
        driver.cumulus_callable, "ensure_trigger_history", None)
    if _ensure_history is not None:
        _ensure_history(state)
    if cam_ozone is not None:
        from woof.core.cam_ozone import attach_cam_ozone
        attach_cam_ozone(state, cfg, cam_ozone)

    if cfg.lightning_option:
        from woof.core.lightning import initialize_lightning
        initialize_lightning(state, cfg, latitude=radiation_latitude if radiation_latitude is not None else noahmp_latitude,
                             longitude=radiation_longitude if radiation_longitude is not None else noahmp_longitude,
                             start_time=radiation_start_time if radiation_start_time is not None else noahmp_start_time,
                             inputs=lightning_inputs)
    from woof.ocean.seaice import initialize as initialize_seaice
    initialize_seaice(driver.fields, cfg, ice_thickness)
    # The run log states the ocean every run, chosen or not (door item 6:
    # the omitted selection used to become PWP at 48 h, unannounced).  On
    # stderr, beside the lake-state line: a tool that builds drivers and
    # prints JSON on stdout (tools/health_field_census.py --json) got the
    # note inside its document.
    from woof.surface_ocean import ocean_lines
    for _ocean_line in ocean_lines(cfg, prefix="note: ocean: "):
        print(_ocean_line, file=sys.stderr, flush=True)
    if cfg.sf_ocean_physics or cfg.ocean_analysis:
        from woof.core.surface_ocean import initialize_ocean
        ocean_fields = dict(driver.fields)
        if "ice_volume" in driver.fields:
            ocean_fields["tsk"] = driver.fields["sst"]
        initialize_ocean(ocean_fields, cfg, ocean_initial, start=lsm_cold_start,
                         continuing=ocean_continuation,
                         latitude=radiation_latitude if radiation_latitude is not None else noahmp_latitude,
                         longitude=radiation_longitude if radiation_longitude is not None else noahmp_longitude,
                         rotation=(state.sina, state.cosa),
                         expected_time=radiation_start_time if radiation_start_time is not None else noahmp_start_time)
        # Every field the ocean initialised (OML state, PWP columns, SST diagnostics) comes back;
        # TSK stays the driver's own (under sea ice the ocean initialises from SST).
        driver.fields.update({key: value for key, value in ocean_fields.items() if key != "tsk"})
        if cfg.sf_ocean_physics == 2:
            driver.fields["_pwp_mx"][...] = state.msft
            driver.fields["_pwp_my"][...] = state.msft
            if lsm_cold_start and cfg.ocean_analysis:
                from woof.ocean.initial_surface import synchronize
                synchronize(driver.fields)
    if noahmp_params is not None:
        # These four identity fields have no step-loop writer in a prescribed
        # surface domain. Moving nests construct new parameters; checkpoint
        # restoration precedes the first classification. Prognostic ice/ocean
        # and the SST/sea-ice update keep the general dynamic classifier. An
        # unexpected in-place edit is still checked on the GPU.
        noahmp_params.static_surface_identity = (
            "ice_volume" not in driver.fields and not cfg.sf_ocean_physics
            and not getattr(cfg, "sst_update", 0))
    driver.hydro_parent_geometry = hydro_parent_geometry
    from woof.hydro.runtime import attach_parent
    attach_parent(driver, state, cfg)
    from woof.ocean.door import attach_atmosphere
    attach_atmosphere(driver, cfg,
        latitude=radiation_latitude if radiation_latitude is not None else noahmp_latitude,
        longitude=radiation_longitude if radiation_longitude is not None else noahmp_longitude,
        state=state,start_time=radiation_start_time if radiation_start_time is not None else noahmp_start_time)
    if driver.wind_farm is not None:
        # Initial-time power and hub wind are diagnostics of the initial state.
        # Sampling applies no momentum or TKE tendency before the first step.
        driver.wind_farm.sample(_prepare_atmosphere(state), f)
    if driver.tc_surface is not None and driver.tc_surface.waves is not None:
        driver.tc_surface.waves.bind(getattr(driver, "ocean", None))
    if cfg.mean_diag or cfg.diurnal_diag or cfg.solar_diagnostics:
        if radiation_start_time is None:
            raise ValueError("native RASM requires the simulation calendar epoch")
        driver.native_diagnostic_epoch = radiation_start_time
        if cfg.solar_diagnostics:
            driver.native_diagnostic_lat = cp.ascontiguousarray(cp.asarray(radiation_latitude,dtype=cp.float32).reshape(-1))
            driver.native_diagnostic_lon = cp.ascontiguousarray(cp.asarray(radiation_longitude,dtype=cp.float32).reshape(-1))

    if cfg.obs_nudge_opt:
        from woof.fddaobs.forecast import attach
        attach(state, cfg, driver, start_time=radiation_start_time,
               latitude=radiation_latitude, longitude=radiation_longitude)
    return driver


def __getattr__(name: str):
    """PEP 562 lazy export of the MPAS column-batch seam factory.

    ``woof.core.physics.run_mpas_column_batch`` is the published API name
    for the persistent MPAS physics seam; the implementation lives in
    :mod:`woof.core.mpas_column_batch`, which imports THIS module for the
    driver/coupling machinery.  A lazy attribute breaks that cycle without
    a wrapper function, so the exported name IS the implementation's own
    function object (the seam's orchestration-identity tests rely on
    object identity, never on spelling).
    """
    if name == "run_mpas_column_batch":
        from woof.core.mpas_column_batch import run_mpas_column_batch
        return run_mpas_column_batch
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")


__all__ = ["CumulusResult", "DECLARED_CONSTANT_GLW_WM2",
           "LAND_SURFACE_SFCDIAGS_SCHEMES",
           "PHYSICS_SLOT_DISPATCH", "PhysicsDriver", "PhysicsTendencies",
           "RadiationResult", "UnroutedPhysicsSelectorError",
           "couple_column_tendencies",
           "couple_ysu_tendencies", "initialize_physics",
           "microphysics_cold_start",
           "microphysics_scheme_sr_available",
           "microphysics_scratch_slots", "physics_enabled",
           "physics_driver_required",
           "physics_retains_ysu_output", "physics_reuses_pbl_composition",
           "resolve_physics_dispatch", "resolve_physics_slot",
           "run_mpas_column_batch",  # noqa: F822 -- module __getattr__
           "validate_ysu_tendencies"]


# --- Names of 3.0.19, kept for programs that import them ---
from woof.config import RUC_OPTION_IDENTITY  # noqa: E402,F401
