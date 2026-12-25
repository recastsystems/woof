"""WRF v4.6.1 MYNN boundary-layer cloud merge for radiation.

``module_radiation_driver.F:1403-1429`` diagnoses grid-scale cloud fraction
first, then applies ``icloud_bl``.  After the first model timestep it replaces
the diagnosed fraction with the carried MYNN ``CLDFRA_BL`` field.  On every
timestep it adds ``QC_BL`` or ``QI_BL`` only where the corresponding
grid-scale condensate is below WRF's threshold and ``CLDFRA_BL > 0.001``.

Radiation runs before PBL in WRF and woof, so the fields presented here are
the previous interval's carried MYNN state.  This module does not advance or
re-diagnose them.

A plain run keeps the resolved cloud where MYNN has none
(``WOOF_MYNN_RESOLVED_CLOUD``, :func:`resolved_cloud_kept`).

EXPERIMENTAL, opt-in (3.0.16): ``GPUWM_MYNN_RADIATION_CLOUD=preserve`` keeps
the resolved cloud in radiation's view (:func:`preserve_resolved_cloud`).
"""

from __future__ import annotations

import os

import numpy as np

from woof.core.domain_step import domain_elapsed


MYNN_PBL_PHYSICS = 5
#: WRF's merge thresholds (module_radiation_driver.F:1403-1429): MYNN water
#: is added where the grid-scale condensate is below these and the carried
#: MYNN fraction is above the last.
MERGE_QC_BELOW = 1.0e-6
MERGE_QI_BELOW = 1.0e-8
MERGE_CLDFRA_BL_ABOVE = 0.001


#: EXPERIMENTAL, opt-in switch for :func:`preserve_resolved_cloud`.
RADIATION_CLOUD_ENV = "GPUWM_MYNN_RADIATION_CLOUD"


#: The fix a plain run has on, by the variable that turns it off with ``0``.
RESOLVED_CLOUD_ENV = "WOOF_MYNN_RESOLVED_CLOUD"


def resolved_cloud_kept(cfg) -> bool:
    """``WOOF_MYNN_RESOLVED_CLOUD``: a layer MYNN gives no cloud keeps the fraction of the cloud the grid resolves.

    THE BREAKAGE it repairs: MYNN sets its cloud fraction to zero from its own tropopause up, and below it wherever its
    distribution of total water stays under saturation, falling snow and the rim of an anvil included.  WRF and NOAA's
    3.9 then hand radiation that zero whatever ice, snow or droplets the layer holds, so the layer is clear air to both
    beams.  In four 12 h forecasts at 3 km, 10 to 24 percent of the layers with more than 1e-6 kg/kg of cloud were clear
    to the radiation, and above 200 hPa most of them on three of the four days.

    The rule is the one GSD's merge has on the first step: CLDFRA_BL counts where it exceeds 0.001
    (:data:`MERGE_CLDFRA_BL_ABOVE`), and elsewhere the fraction diagnosed from the resolved cloud stays (cal_cldfra1,
    what the same run without MYNN would use).  MYNN's own fraction and its water are as before.  On in a plain run;
    strict numerics, ``GPUWM_WRF_EXACT=1``, ``physics.mode = "exact"``, the adjoint and ``0`` keep WRF's merge."""
    from woof.core.pbl_budget import _on
    return _on(RESOLVED_CLOUD_ENV, cfg)


def preserve_resolved_cloud() -> bool:
    """``GPUWM_MYNN_RADIATION_CLOUD=preserve`` (EXPERIMENTAL, off by default).

    THE BREAKAGE it addresses: after the first step WRF's merge (and NOAA
    WRF 3.9's gsd_41 merge) replaces radiation's cloud fraction with
    CLDFRA_BL in every layer, so resolved cloud in a layer MYNN gives no
    fraction (above the tropopause cut, or a deck its PDF does not see) is
    radiated as clear sky.  ``preserve`` keeps, per layer, the larger of the
    resolved and MYNN fractions and the larger of the resolved and MYNN
    water of each phase; a layer with water and no fraction from either is
    radiated as filled.  On the RTE+RRTMGP route it also keeps cal_cldfra1's
    fraction continuous, divides paths by the fraction itself, and sizes the
    blended water by projected area (rrtmgp.py).  ``wrf`` (the default) is
    the reference merge as before.
    """

    value = os.environ.get(RADIATION_CLOUD_ENV, "").strip().lower() or "wrf"
    if value not in ("wrf", "preserve"):
        raise ValueError(f"{RADIATION_CLOUD_ENV} must be 'wrf' or 'preserve', not {value!r}")
    if value == "preserve":
        from woof.core import regional_speed
        if regional_speed.strict_requested():
            raise ValueError(f"{RADIATION_CLOUD_ENV}=preserve is refused under strict numerics and "
                             "GPUWM_WRF_EXACT=1: those runs keep WRF's merge")
    return value == "preserve"


def _preserve_means(qc, qc_bl, qi_bl, cldfra_bl, bl_mynn_version, temperature, xp):
    """MYNN's grid-mean liquid and ice for the ``preserve`` merge.  gsd_41
    carries in-cloud QC_BL: its grid mean is QC_BL*CLDFRA_BL, split by
    MIN(1, MAX(0, (T-254)/15)) as that generation's merge splits it."""

    if bl_mynn_version != "gsd_41":
        return qc_bl, qi_bl
    if temperature is None or temperature.shape != qc.shape:
        raise ValueError("the gsd_41 MYNN radiation merge needs temperature on the cloud fields' shape")
    real = qc.dtype.type
    t = temperature.astype(qc.dtype, copy=False)
    liquid = xp.where(t <= real(254.0), real(0.0),
                      xp.where(t >= real(269.0), real(1.0), (t - real(254.0)) / real(15.0)))
    water = qc_bl * cldfra_bl
    return water * liquid, water * (real(1.0) - liquid)


def _merge_preserve(qc, qi, cldfra, *, qc_bl, qi_bl, cldfra_bl, bl_mynn_version, temperature, xp):
    real = qc.dtype.type
    liquid, ice = _preserve_means(qc, qc_bl, qi_bl, cldfra_bl, bl_mynn_version, temperature, xp)
    qc[...] = xp.maximum(qc, liquid)
    qi[...] = xp.maximum(qi, ice)
    if cldfra is not None:
        f = xp.maximum(cldfra, cldfra_bl)
        cldfra[...] = xp.where((f == real(0.0)) & ((qc > real(0.0)) | (qi > real(0.0))), real(1.0), f)
    return qc, qi, cldfra


def mynn_bl_cloud_active(bl_pbl_physics: int, icloud_bl: int) -> bool:
    """Return the exact WRF gate for the MYNN radiation merge."""

    return int(bl_pbl_physics) == MYNN_PBL_PHYSICS and int(icloud_bl) > 0


def wrf_itimestep(elapsed_seconds: float, dt: float) -> int:
    """Recover WRF's one-based model timestep from woof's carried clock."""

    return int(np.floor(float(elapsed_seconds) / float(dt) + 0.5)) + 1


def phase_elapsed(state) -> float:
    """Seconds since this domain's own start in the current integration phase.

    WRF's ITIMESTEP is 1 on a domain's first step, a late nest's included,
    and restarts at every digital-filter phase and at the
    forecast after the filter (dfi_initialization._dfi_physics_epoch, which a
    resume restores), as the physics driver counts it (physics.py).  Counted
    from the analysis instead, a TDFI or DDFI forward pass that begins before
    it gave radiation a step below 1 and was refused ("MYNN radiation
    itimestep must be a positive int").  Without the filter it is the
    elapsed time unchanged.
    """

    return domain_elapsed(state)


def merge_mynn_bl_clouds(
    qc,
    qi,
    cldfra,
    *,
    qc_bl=None,
    qi_bl=None,
    cldfra_bl=None,
    bl_pbl_physics: int,
    icloud_bl: int,
    itimestep: int,
    bl_mynn_version: str = "wrf_461",
    temperature=None,
    keep_resolved: bool = False,
):
    """Apply ``module_radiation_driver.F:1403-1429`` in place.

    ``keep_resolved`` (:func:`resolved_cloud_kept`): after the first step ``cldfra`` takes CLDFRA_BL only where that
    exceeds 0.001 and stays as it was handed over elsewhere, in both generations.

    ``bl_mynn_version = "gsd_41"`` applies that generation's merge instead
    (:func:`_merge_gsd41`, which needs the layer ``temperature``), so every
    radiation coupling hands its scheme the cloud the legacy RRTMG adapter
    hands its own (kernels/rrtmg_legacy_adapter.cu ``rla_mynn_gsd41``).

    ``cldfra`` may be ``None`` for Dudhia, which consumes condensate mass but
    has no cloud-fraction input.  The non-MYNN return happens before inspecting
    any MYNN field and returns the original objects without a write; all
    non-MYNN radiation configurations are therefore byte-identical at this
    seam.
    """

    if not mynn_bl_cloud_active(bl_pbl_physics, icloud_bl):
        return qc, qi, cldfra
    if type(itimestep) is not int or itimestep < 1:
        raise ValueError("MYNN radiation itimestep must be a positive int")
    if qc_bl is None or qi_bl is None or cldfra_bl is None:
        raise ValueError(
            "MYNN radiation coupling requires QC_BL, QI_BL, and CLDFRA_BL")

    arrays = (qc, qi, qc_bl, qi_bl, cldfra_bl)
    shape = qc.shape
    if any(array.shape != shape for array in arrays[1:]):
        raise ValueError("MYNN radiation cloud fields must share one shape")
    if cldfra is not None and cldfra.shape != shape:
        raise ValueError("MYNN and grid-scale cloud fractions must share shape")

    if any(hasattr(array, "__cuda_array_interface__") for array in arrays):
        import cupy as xp
    else:
        xp = np
    real = qc.dtype.type

    if preserve_resolved_cloud():
        return _merge_preserve(qc, qi, cldfra, qc_bl=qc_bl, qi_bl=qi_bl, cldfra_bl=cldfra_bl,
                               bl_mynn_version=bl_mynn_version, temperature=temperature, xp=xp)
    if bl_mynn_version == "gsd_41":
        return _merge_gsd41(qc, qi, cldfra, qc_bl=qc_bl, cldfra_bl=cldfra_bl,
                            temperature=temperature, itimestep=1 if keep_resolved else itimestep, xp=xp)
    # WRF applies the mass merge on timestep one too.  Only the fraction
    # replacement is delayed until the carried field has a previous interval.
    cloudy_bl = cldfra_bl > real(MERGE_CLDFRA_BL_ABOVE)
    if cldfra is not None and itimestep != 1:
        cldfra[...] = xp.where(cloudy_bl, cldfra_bl, cldfra) if keep_resolved else cldfra_bl
    qc[...] = xp.where(
        (qc < real(MERGE_QC_BELOW)) & cloudy_bl, qc + qc_bl, qc)
    qi[...] = xp.where(
        (qi < real(MERGE_QI_BELOW)) & cloudy_bl, qi + qi_bl, qi)
    return qc, qi, cldfra


def _gsd41_split(qc, qi, qc_bl, cldfra_bl, temperature, xp):
    """Where the GSD MYNN v4.1 merge adds water, and how much of each phase.

    NOAA-EMC WRF 3.9 module_radiation_driver.F:1256-1303: in-cloud QC_BL
    times CLDFRA_BL goes in only where neither resolved phase is present
    (qc < 1e-6 and qi < 1e-8) and CLDFRA_BL > 0.001, split liquid/ice by
    MIN(1, MAX(0, (T-254)/15)).  Each product is rounded to FP32 in the
    adapter kernel's order: ``(QC_BL*liq)*CLDFRA_BL``.
    """

    if temperature is None:
        raise ValueError("the gsd_41 MYNN radiation merge needs the layer temperature")
    if temperature.shape != qc.shape:
        raise ValueError("the gsd_41 MYNN radiation merge needs temperature on the cloud fields' shape")
    real = qc.dtype.type
    where = ((qc < real(MERGE_QC_BELOW)) & (qi < real(MERGE_QI_BELOW))
             & (cldfra_bl > real(MERGE_CLDFRA_BL_ABOVE)))
    liquid = xp.clip((temperature.astype(qc.dtype, copy=False) - real(254.0)) / real(15.0),
                     real(0.0), real(1.0))
    add_l = xp.where(where, (qc_bl * liquid) * cldfra_bl, real(0.0))
    add_i = xp.where(where, (qc_bl * (real(1.0) - liquid)) * cldfra_bl, real(0.0))
    return where, add_l, add_i


def _merge_gsd41(qc, qi, cldfra, *, qc_bl, cldfra_bl, temperature, itimestep, xp):
    """The GSD MYNN v4.1 merge (``rla_mynn_gsd41``) on any radiation coupling.

    On the first model step the fraction takes CLDFRA_BL only where it
    exceeds 0.001; after it, everywhere.  The mass goes in by
    :func:`_gsd41_split`.  Ported from the legacy RRTMG adapter so that
    radiation choice no longer decides whether a gsd_41 run's subgrid cloud
    is 1/CLDFRA_BL times too thick (U-E4).
    """

    real = qc.dtype.type
    where, add_l, add_i = _gsd41_split(qc, qi, qc_bl, cldfra_bl, temperature, xp)
    if cldfra is not None:
        if itimestep == 1:
            cldfra[...] = xp.where(cldfra_bl > real(MERGE_CLDFRA_BL_ABOVE), cldfra_bl, cldfra)
        else:
            cldfra[...] = cldfra_bl
    qc[...] = xp.where(where, qc + add_l, qc)
    qi[...] = xp.where(where, qi + add_i, qi)
    return qc, qi, cldfra


def mynn_bl_cloud_supplied(
    qc,
    qi,
    *,
    qc_bl=None,
    qi_bl=None,
    cldfra_bl=None,
    bl_pbl_physics: int,
    icloud_bl: int,
    bl_mynn_version: str = "wrf_461",
    temperature=None,
):
    """Where :func:`merge_mynn_bl_clouds` adds MYNN water: ``(liquid, ice)``.

    Under ``bl_mynn_version = "gsd_41"`` the layers are the ones that
    generation's merge gives nonzero liquid or ice (:func:`_gsd41_split`).

    Each is a boolean array of the layers the merge gives nonzero QC_BL or
    QI_BL, or ``None`` when the merge is off.  Call it on the grid-scale
    ``qc``/``qi`` BEFORE the merge, which writes them in place.

    The merge adds MYNN's water wherever the grid-scale condensate is below
    WRF's threshold, 1e-6 kg/kg liquid and 1e-8 ice.  A microphysics scheme
    sizes only its own cloud, so below that threshold its radius is either
    its no-cloud background (2.49 um liquid for Thompson, 2.51 um for NSSL)
    or the size it gives a trace of its own condensate (Thompson sizes
    liquid from 1e-12 kg m-3 and clamps it at 2.51 um, and sizes trace ice
    from that ice alone, often above WRF's 5 um bound).  Neither is a size
    for MYNN's water, and any grid-scale condensate beside it is below the
    merge threshold.  The RRTMG couplings therefore
    size these layers the way WRF sizes a cloudy layer the scheme left
    unsized (:func:`woof.core.rrtmgp.cloudy_background_radii`).
    """

    if not mynn_bl_cloud_active(bl_pbl_physics, icloud_bl):
        return None, None
    if qc_bl is None or qi_bl is None or cldfra_bl is None:
        raise ValueError(
            "MYNN radiation coupling requires QC_BL, QI_BL, and CLDFRA_BL")
    arrays = (qc, qi, qc_bl, qi_bl, cldfra_bl)
    if any(array.shape != qc.shape for array in arrays[1:]):
        raise ValueError("MYNN radiation cloud fields must share one shape")
    real = qc.dtype.type
    if preserve_resolved_cloud():
        xp = np
        if any(hasattr(array, "__cuda_array_interface__") for array in arrays):
            import cupy as xp
        liquid, ice = _preserve_means(qc, qc_bl, qi_bl, cldfra_bl, bl_mynn_version, temperature, xp)
        return liquid > qc, ice > qi
    if bl_mynn_version == "gsd_41":
        if any(hasattr(array, "__cuda_array_interface__") for array in arrays):
            import cupy as xp
        else:
            xp = np
        where, add_l, add_i = _gsd41_split(qc, qi, qc_bl, cldfra_bl, temperature, xp)
        return where & (add_l > real(0.0)), where & (add_i > real(0.0))
    cloudy_bl = cldfra_bl > real(MERGE_CLDFRA_BL_ABOVE)
    liquid = (qc < real(MERGE_QC_BELOW)) & cloudy_bl & (qc_bl > real(0.0))
    ice = (qi < real(MERGE_QI_BELOW)) & cloudy_bl & (qi_bl > real(0.0))
    return liquid, ice


__all__ = [
    "MERGE_CLDFRA_BL_ABOVE",
    "MERGE_QC_BELOW",
    "MERGE_QI_BELOW",
    "MYNN_PBL_PHYSICS",
    "RADIATION_CLOUD_ENV",
    "RESOLVED_CLOUD_ENV",
    "merge_mynn_bl_clouds",
    "mynn_bl_cloud_active",
    "mynn_bl_cloud_supplied",
    "preserve_resolved_cloud",
    "resolved_cloud_kept",
    "wrf_itimestep",
    "phase_elapsed",
]
