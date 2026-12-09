"""Which carriers a split run's post-step seam exchange moves.

The seam exists so that, at the start of every step, each rank's halo holds
exactly what the neighbouring rank owns.  A carrier needs it only if some
rank reads its halo cells before writing them again.  These carriers are left
off the seam because none is ever read there in that state:

* :data:`OUTPUT_ONLY` -- running accumulators, diagnostics and history-only
  fields: each column's value is built from that column's own inputs and is
  read by history, checkpoints and the state digest, which all read a rank's
  OWNED interior.  A halo cell's copy is never read.
* :data:`STATIC` -- geography a rank gathers at build time and that changes, if
  ever, only by a column-local update from that column's own inputs (monthly
  vegetation, deep-soil temperature, an SST update table); the post-step seam
  copies its owner's identical value over it.  Two members are read in the
  halo and are safe only for that reason: ``scratch/diff1_theta_initial`` is
  WRF's T_INIT, the initial theta diff_opt = 1 diffusion reads through its
  stencil, halo included, and it never changes after initialization; and
  ``fields/mavail`` is rewritten every step by RUC, column-local, at the
  step's start, from that column's own soil state.  A writer that changed
  either from neighbouring columns would break this.
* :data:`PBL_DIAGNOSED` -- the boundary-layer height and its level index.  The
  next step reads ``fields/pblh`` in halo columns (the MYNN surface layer, SAS,
  Deng, CAM5, the fractional sea-ice path), so it is NOT output-only; it is
  safe off the seam because the PBL scheme writes both in every column of the
  window from fields the post-step seam made exact, and a column's value only
  ever comes from its own PBL call.  A writer of either after the dynamics,
  or a reader before a step's first PBL call, would break this.
* :data:`REBUILT` -- diagnostics every rank rebuilds in every column of its
  window from the step's exchanged fields before anything reads them: the
  equation-of-state triple (p, al, alt) at the first RK stage, the time-t
  theta copy, the hydrostatic pressure and the PBL exchange coefficients.
  NOT in strict numerics: there WRF's first RK stage reads the p and al the
  previous step left (``woof.core.dycore._wrf_reuse_diagnostics``), so they
  keep the seam.
* :data:`SHARED_ZERO` -- the radiation tendency components the driver keeps as
  one shared zero array (``shared_zero_components``).
* the cumulus tendencies when no cumulus scheme runs (``cu_physics = 0``: the
  driver never writes them), and the six PBL tendencies of :data:`PBL_EVERY_STEP`
  when the PBL runs every step (``bldt = 0``: the scheme rewrites them in every
  column before the dynamics reads them).

The sea-ice model's fields (``fields/ice_*``) keep the seam: they exist only
while that model runs, and then they are its prognostic state.
"""
from __future__ import annotations

from woof.core.streaming import REFL_STORE_KEY

OUTPUT_ONLY = frozenset({
    "diag/cldfra", "diag/olr", "diag/rthraten",
    REFL_STORE_KEY,
    "scratch/mp_cloudnc", "scratch/mp_cloudncv",
    "scratch/mp_graupelnc", "scratch/mp_graupelncv",
    "scratch/mp_rainnc", "scratch/mp_rainncv",
    "scratch/mp_snownc", "scratch/mp_snowncv",
    "fields/refd_max",
    "fields/acgrdflx", "fields/achfx", "fields/aclhf",
    "fields/aclwdnb", "fields/aclwdnbc", "fields/aclwdnt", "fields/aclwdntc",
    "fields/aclwupb", "fields/aclwupbc", "fields/aclwupt", "fields/aclwuptc",
    "fields/acsnom", "fields/acsnow",
    "fields/acswdnb", "fields/acswdnbc", "fields/acswdnt", "fields/acswdntc",
    "fields/acswupb", "fields/acswupbc", "fields/acswupt", "fields/acswuptc",
    "fields/lwdnb", "fields/lwdnbc", "fields/lwdnt", "fields/lwdntc",
    "fields/lwupb", "fields/lwupbc", "fields/lwupt", "fields/lwuptc",
    "fields/swdnb", "fields/swdnbc", "fields/swdnt", "fields/swdntc",
    "fields/swupb", "fields/swupbc", "fields/swupt", "fields/swuptc",
    "fields/noahres", "fields/ebal", "fields/potevp",
    "fields/sfcrunoff", "fields/udrunoff",
    "fields/t2", "fields/th2", "fields/q2", "fields/u10", "fields/v10",
    "fields/regime",
})

STATIC = frozenset({
    "fields/isltyp", "fields/ivgtyp", "fields/lakemask", "fields/landmask",
    "fields/shdmax", "fields/shdmin", "fields/tmn", "fields/xland",
    "fields/albbck", "fields/embck", "fields/snoalb", "fields/vegfra",
    # Read in the halo; static after initialization (WRF's T_INIT).
    "scratch/diff1_theta_initial",
    # Rewritten every step by RUC, column-local, from its own column.
    "fields/mavail",
})

PBL_DIAGNOSED = frozenset({"fields/pblh", "fields/kpbl"})

#: Kept off the seam only with no sea-ice model and no ocean model: either may
#: change them, and neither is proven here.
STATIC_WITHOUT_OCEAN = frozenset({"fields/sst", "fields/xice", "fields/xicem"})

REBUILT = frozenset({
    "state/p", "state/al", "state/alt", "state/thp0",
    "fields/p_hyd", "fields/exch_h", "fields/exch_m", "acoustic/ww_pp",
})

SHARED_ZERO = frozenset({
    "driver/radiation_tendencies/ru", "driver/radiation_tendencies/rv",
    "driver/radiation_tendencies/rqv", "driver/radiation_tendencies/rqc",
})

CUMULUS_TENDENCIES = frozenset(
    f"driver/cumulus_tendencies/{c}" for c in ("ru", "rv", "rtheta", "rqv", "rqc"))

PBL_EVERY_STEP = frozenset(
    f"driver/pbl_tendencies/{c}" for c in ("ru", "rv", "rtheta", "rqv", "rqc", "rqi"))


def off_seam(cfg, names, *, strict=None) -> frozenset:
    """The members of ``names`` the post-step seam does not need to move."""
    if strict is None:
        from woof.core.dycore import WRF_EXACT as strict
    skip = set(OUTPUT_ONLY | STATIC | PBL_DIAGNOSED | SHARED_ZERO)
    ocean = (int(getattr(cfg, "sf_ocean_physics", 0) or 0) != 0
             or any(str(name).startswith("fields/ice_") for name in names))
    if not ocean:
        skip |= STATIC_WITHOUT_OCEAN
    if not strict:
        skip |= REBUILT
    if int(getattr(cfg, "cu_physics", 0) or 0) == 0:
        skip |= CUMULUS_TENDENCIES
    if float(getattr(cfg, "bldt", 0.0) or 0.0) == 0.0:
        skip |= PBL_EVERY_STEP
    return frozenset(name for name in names if name in skip)


def seam_carriers(cfg, names, *, strict=None) -> list:
    """``names`` in order, without :func:`off_seam`'s members."""
    skip = off_seam(cfg, names, strict=strict)
    return [name for name in names if name not in skip]
