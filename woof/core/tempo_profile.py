"""TEMPO configurations a suite names as one word (RunConfig ``tempo_profile``; mp_physics = 900).

``""`` (the default) leaves every TEMPO word as set: the engine before this module, byte for byte.

``"gfs_v17"``: TEMPO as the GFS v17 physics driver runs it -- ccpp-physics ``mp_tempo_init`` /
``mp_tempo_run`` (ufs-community/ccpp-physics 8b1a00854f, physics/MP/TEMPO/mp_tempo.F90; TEMPO submodule
NCAR/TEMPO a62e2d66, v3.2.5 plus a kinds change) with the settings of the suite
FV3_GFS_v17_p8_ugwpv1_tempo (NOAA-EMC/ufsatm 88bf5f91, ufs-weather-model develop test
control_p8_ugwpv1_tempo: imp_physics 88, ltaerosol F, lthailaware F, do_sat_adj F, sedi_semi T, lradar F):

* not aerosol-aware and not hail-aware: the scalars TEMPO carries are qv qc qr qi qs qg ni nr
  (:data:`GFS_V17_SPECIES`); nc, nwfa, nifa, ng and volg are neither allocated nor transported, and no
  aerosol surface emission runs.  Droplet number is TEMPO's single-moment land value in every column, as
  the driver passes no land mask (ty_tempo_cfgs single_moment_nc_opt 'land').
* TEMPO's own semi-Lagrangian sedimentation for rain and graupel (kernel semi_sedi_flag 1, TEMPO's
  hard-coded factor 10; TEMPO reads no decfl), every step, any length.
* cloud_condensation on (do_sat_adj F); hail-hyperaware off (tempo_init forces it off without hail).
* the GFS physical constants handed to TEMPO before ``initialize_parameters`` runs again
  (woof.core.tempo_runtime.GFS_HOST_CONSTANTS, ``host_constants = "gfs"``).
* the driver's inner-step rule, word for word (mp_tempo.F90:495-497): ``ndt = max(nint(dtp/dt_inner), 1)``,
  ``dt = dtp/ndt``, raised to ``dt_inner`` when ``dt <= dt_inner``; the first-step flag is the driver's
  (one ``itimestep`` per model step, shared by its inner calls); surface precipitation summed over the
  inner calls; ``sr`` is TEMPO's frozen fraction from the last inner call (mp_tempo.F90:589).
  ``dt_inner`` is RunConfig ``tempo_inner_seconds`` when above 0, else the model step: the GFS workflow's
  own rule with semi-Lagrangian sedimentation (ufs-weather-model tests/default_vars.sh: ``DT_INNER =
  DT_ATMOS`` when ``SEDI_SEMI``), one call a step.  At a 360 s step that is the same single 360 s call as
  NOAA's 60 km case (dt_inner 300, nint(1.2) = 1).  A hand-set dt_inner above the model step reproduces the
  wrapper's raise (at dtp 150 and dt_inner 300 TEMPO integrates 300 s and the step applies all of it).
* reflectivity only when the caller asks for it (the history / radar steps); GFS itself sets lradar F.

Proven word for word against that Fortran, built unchanged, on 4,042 real 60 km columns in strict numerics
(tools/tempo_ref/gfs: build_gfs_ref.sh, make_gfs_columns.py, run_gfs_compare.py).  Experimental, opt-in.
"""
from __future__ import annotations

import math

PROFILES = ("", "gfs_v17")
GFS_V17 = "gfs_v17"
#: The scalars TEMPO carries in GFS v17 (mp_tempo_run's hydrometeor arguments; the field table
#: field_table_thompson_noaero_tke adds sgs_tke and o3mr, which other schemes own).
GFS_V17_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
#: TEMPO fields the GFS v17 driver does not pass (absent optional arguments of tempo_run).
GFS_V17_ABSENT = ("nc", "nwfa", "nifa", "ng", "volg")
#: TEMPO's own semi-Lagrangian sedimentation (rain and graupel), the kernel's semi_sedi_flag 1.
GFS_V17_SEMI_FLAG = 1


def profile(cfg) -> str:
    value = getattr(cfg, "tempo_profile", "") or ""
    if value not in PROFILES:
        raise ValueError(f"tempo_profile must be one of {list(PROFILES)}, got {value!r}; another name "
                         "would run a TEMPO configuration nobody selected")
    return value


def is_gfs_v17(cfg) -> bool:
    return profile(cfg) == GFS_V17


def fortran_nint(x: float) -> int:
    """Fortran NINT: the nearest integer, halves away from zero."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else -int(math.floor(-x + 0.5))


def gfs_inner_steps(dtp: float, cfg=None) -> tuple[int, float]:
    """(calls, seconds per call) for one model step of ``dtp`` seconds under the GFS v17 driver's rule."""
    dt_inner = float(getattr(cfg, "tempo_inner_seconds", 0.0) or 0.0)
    if dt_inner <= 0.0:
        dt_inner = float(dtp)
    ndt = max(fortran_nint(float(dtp) / dt_inner), 1)
    dt = float(dtp) / ndt
    if dt <= dt_inner:
        dt = dt_inner
    return ndt, dt
