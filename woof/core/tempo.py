"""TEMPO microphysics adapter (scheme name "tempo").

TEMPO (NCAR/TEMPO; Apache-2.0; ``tempo_version`` selects the generation:
``v3.2.5``, the latest release and the default, or ``v3.0.3``, the RRFS v2
pin the bitwise claims are proven against) is the successor of Thompson
microphysics: aerosol-aware (prognostic nc, nwfa,
nifa) and hail-aware (prognostic graupel number ``ng`` and graupel volume
``volg``).  The column physics runs on the GPU through
:mod:`woof.core.tempo_runtime`; this adapter maps the WOOF state onto
TEMPO's ``tempo_run`` arguments the way MPAS/RRFS calls it:

* t1d = theta * pi in float64 (float32 full theta and Exner from pressure), p1d = full
  pressure, w1d = ``w`` at the bottom face of each mass level (the WRF
  Thompson convention WOOF's mp=28 uses), dz1d from geopotential.
* qb1d is TEMPO's graupel volume in L/kg; WOOF stores ``volg`` in m3/kg
  (MPAS's name and unit), so the adapter scales by 1000 on the way in and
  out.
* After the call: theta via ``moist_physics_finish`` (identical to every
  other scheme), RAINNCV = rain + ice + snow + graupel (mm), SNOWNCV = snow
  + ice, GRAUPELNCV = graupel, SR = frozen / (RAINNCV + 1e-12) as WRF's
  Thompson driver writes it; REFL_10CM from TEMPO's own reflectivity; the
  effective radii in microns for radiation; the lowest-level water-friendly
  aerosol emission ``nwfa += nwfa2d * dt`` exactly as TEMPO's
  ``tempo_aerosol_surface_emissions``.
"""
from __future__ import annotations

import functools
import os
import threading

import cupy as cp

from woof.core import constants as c
from woof.core.microphysics import (
    MicrophysicsDiagnostics,
    moist_physics_finish,
    save_pre_mp_theta,
)
from woof.core.state import DTYPE

#: State fields a TEMPO call needs (the scheme's prognostic set).
REQUIRED_STATE_FIELDS = ("qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "ng",
                         "volg", "nwfa", "nifa")
REQUIRED_SURFACE_FIELDS = ("nwfa2d",)

_RUNTIME = {}
_FIRST_CALL = True
_CARD_LOCKS: dict[int, threading.RLock] = {}


def _one_caller_per_card(call):
    """Run ``call`` with this card's TEMPO runtime to itself.

    A card has one runtime (its tables are large) with kept work arrays, and more than one window
    may step on the card: the tile buffers of a ``[tiles]`` run, each on its stream, and ranks that
    share a card, each on its thread.  One caller at a time issues its launches, queued behind the
    last caller's stream."""
    @functools.wraps(call)
    def alone(*args, **kwargs):
        from woof.core import column_scratch
        with _CARD_LOCKS.setdefault(int(cp.cuda.Device().id), threading.RLock()):
            column_scratch.take_turn("tempo runtime", every_thread=True)
            return call(*args, **kwargs)
    return alone


def keep_checkpoint_boundary(experiment, restart):
    """The experiment a resume runs: the boundary its checkpoint ran on.

    A checkpoint without ``hydrometeor_handover_numbers`` was written before
    3.0.16 put its scheme under that key, on a boundary that carries the
    masses without numbers; a resume of it (``woof run``, whose checkpoints
    do not bind the build) keeps the key off, the boundary it ran on.
    """
    from woof.boundary_fields import HANDOVER_SEEDED_NUMBERS
    from woof.ingest.handover_numbers import HANDOVER_NUMBERS_KEY

    def closes(run) -> bool:
        return (int(getattr(run, "mp_physics", 0) or 0) in HANDOVER_SEEDED_NUMBERS
                and bool(getattr(run, HANDOVER_NUMBERS_KEY, False)))

    if restart is None or not any(closes(dc.run) for dc in experiment.domains):
        return experiment
    from dataclasses import replace
    from pathlib import Path
    from woof.io.restart import read_restart_header
    try:
        stored = read_restart_header(Path(restart)).get("config") or {}
    except (OSError, ValueError, KeyError):
        # The restart guard reads the same file and names what is wrong.
        return experiment
    scheme = int(stored.get("mp_physics", 0) or 0)
    if scheme not in HANDOVER_SEEDED_NUMBERS or stored.get(HANDOVER_NUMBERS_KEY, False):
        return experiment
    domains = []
    for dc in experiment.domains:
        if closes(dc.run) and int(dc.run.mp_physics) == scheme:
            from woof.explain import warn as _warn
            _warn(f"BOUNDARY KEPT FROM THE CHECKPOINT: {restart} ran on a "
                  "boundary that brings cloud and precipitation in with no "
                  f"number concentration (mp_physics = {scheme}), and the resumed "
                  "run keeps it; prepare a new forecast for the boundary that "
                  "carries them.")
            dc = replace(dc, run=replace(dc.run, **{HANDOVER_NUMBERS_KEY: False}))
        domains.append(dc)
    return replace(experiment, domains=tuple(domains))


def adopt_checkpoint_generation(experiment, restart):
    """The experiment a resume runs: TEMPO keeps its checkpoint's generation.

    A checkpoint header echoes the TEMPO generation that integrated it, and
    a header without the key ran v3.0.3 (woof.io.restart
    ECHO_ABSENT_RUN_VALUES).  Named breakage: once v3.2.5 became the
    default, every TEMPO checkpoint written before it was refused on resume
    under its own unchanged configuration ("tempo_version differ(s) from
    the checkpoint") unless the operator found and stated
    tempo_version = "v3.0.3".  One forecast never splices two TEMPO
    generations, so the resume continues the checkpoint's, and says so
    when the configuration asks for another.  The keys are forecast-only
    (woof.ingest.prepared_cache excludes them from the prepared identity),
    so the prepared inputs stay bound.

    The boundary the checkpoint ran on is kept as well, for every scheme it
    concerns (:func:`keep_checkpoint_boundary`).
    """
    experiment = keep_checkpoint_boundary(experiment, restart)
    if restart is None or not any(
            int(getattr(dc.run, "mp_physics", 0) or 0) == 900
            for dc in experiment.domains):
        return experiment
    from dataclasses import replace
    from pathlib import Path
    from woof.io.restart import read_restart_header
    try:
        stored = read_restart_header(Path(restart)).get("config") or {}
    except (OSError, ValueError, KeyError):
        # The restart guard reads the same file and names what is wrong.
        return experiment
    if int(stored.get("mp_physics", 0) or 0) != 900:
        return experiment
    kept = {"tempo_version": stored.get("tempo_version", "v3.0.3"),
            "tempo_hailhyperaware": bool(stored.get("tempo_hailhyperaware", True))}
    domains = []
    for dc in experiment.domains:
        run = dc.run
        if int(getattr(run, "mp_physics", 0) or 0) == 900 and any(
                getattr(run, key) != value for key, value in kept.items()):
            from woof.explain import warn as _warn
            _warn(f"TEMPO GENERATION KEPT FROM THE CHECKPOINT: {restart} was "
                  f"integrated with tempo_version={kept['tempo_version']!r} "
                  f"(hail-hyperaware {kept['tempo_hailhyperaware']}); this "
                  f"configuration asks for {run.tempo_version!r}.  The resumed "
                  "run keeps the checkpoint's generation; start a new forecast "
                  f"to use {run.tempo_version!r}.")
            run = replace(run, **kept)
        domains.append(dc if run is dc.run else replace(dc, run=run))
    return replace(experiment, domains=tuple(domains))


def tempo_version(cfg) -> str:
    """The configured TEMPO generation (RunConfig ``tempo_version``)."""
    from woof.core.tempo_runtime import TEMPO_DEFAULT_VERSION
    return getattr(cfg, "tempo_version", TEMPO_DEFAULT_VERSION)


def _card_key() -> tuple:
    """The card's part of a runtime key: none on card 0 (the published keys) or where no card answers."""
    try:
        card = int(cp.cuda.Device().id)
    except cp.cuda.runtime.CUDARuntimeError:
        return ()
    return ("card", card) if card else ()


def _runtime(cfg, nz: int):
    """One device blob and compiled module per card, table set and nz.

    The column work area is batched to ``WOOF_TEMPO_WORK_BYTES`` (default
    1 GiB) so the call's transient footprint is bounded whatever the domain.
    """
    from woof.core.tempo_mixed import use_mixed
    from woof.core.tempo_runtime import TempoRuntime

    work = int(os.environ.get("WOOF_TEMPO_WORK_BYTES", str(1 << 30)))
    card = _card_key()
    version = tempo_version(cfg)
    # RunConfig tempo_precision ("mixed": woof.core.tempo_mixed, opt-in); a
    # strict process refuses a named "mixed" here, before the first call.
    precision = getattr(cfg, "tempo_precision", "auto")
    mixed = use_mixed(precision)
    from woof.core.tempo_profile import is_gfs_v17
    gfs = is_gfs_v17(cfg)
    # WOOF_MICRO_W30=1 (experimental, opt-in): v3.2.5 compiled from the wave-30 headers
    # (woof.core.micro_w30.tempo_headers).  Unset, the key and the runtime are the published ones.
    from woof.core import micro_w30
    w30 = ("micro-w30",) if micro_w30.enabled() else ()
    if w30 and gfs:
        raise ValueError(f"{micro_w30.ENV}=1 does not cover tempo_profile = \"gfs_v17\": that profile runs "
                         "NOAA's TEMPO and its own fused kernel; unset one of them")
    blob_path = os.environ.get("WOOF_TEMPO_BLOB", "").strip()
    if gfs:
        # tempo_profile = "gfs_v17": tempo_init without hail awareness, then the GFS physical constants
        # (woof.core.tempo_profile; woof.core.tempo_runtime.with_gfs_host_constants).
        from woof.tempo_assets import ensure_tempo_tables
        root = ensure_tempo_tables()
        key = ("tables", str(root), nz, version, mixed, "gfs_v17") + card
        if key not in _RUNTIME:
            _RUNTIME[key] = TempoRuntime(table_dir=root, nz_max=nz, max_work_bytes=work, hailaware=False,
                                         version=version, precision=precision, host_constants="gfs")
        return _RUNTIME[key]
    if blob_path:
        key = ("blob", blob_path, nz, version, mixed) + w30 + card
        if key not in _RUNTIME:
            with micro_w30.tempo_headers(version):
                _RUNTIME[key] = TempoRuntime(blob_path, nz_max=nz, max_work_bytes=work,
                                             version=version, precision=precision)
        return _RUNTIME[key]
    from woof.tempo_assets import ensure_tempo_tables, tempo_table_root

    # WOOF_TEMPO_REGIONAL_DRY=1 under GPUWM_FWD_SPEED=1 (experimental): the dry-column skip
    # (woof.core.tempo_regional_dry).  Unset, the key and the runtime are the published ones.
    from woof.core import tempo_regional_dry
    dry = ("regional-dry",) if tempo_regional_dry.enabled() else ()
    runtime_class = tempo_regional_dry.RegionalDryTempoRuntime if dry else TempoRuntime
    from woof.core import arwen_plus
    if arwen_plus.on("ARWEN_PLUS_TEMPO"):
        # ARWEN_PLUS (experimental, opt-in): v3.2.5 in binary32, dry columns skipped.
        from woof.core import arwen_plus_tempo
        if arwen_plus_tempo.enabled(version, mixed) and not w30:
            dry, runtime_class = ("arwen-plus",), arwen_plus_tempo.ArwenPlusTempoRuntime
    default_key = ("tables", str(tempo_table_root()), nz, version, mixed) + dry + w30 + card
    cached = _RUNTIME.get(default_key)
    if cached is not None:
        return cached
    root = ensure_tempo_tables()
    key = ("tables", str(root), nz, version, mixed) + dry + w30 + card
    if key not in _RUNTIME:
        with micro_w30.tempo_headers(version):
            _RUNTIME[key] = runtime_class(table_dir=root, nz_max=nz, max_work_bytes=work,
                                          version=version, precision=precision)
    return _RUNTIME[key]


#: Surface diagnostics that are amounts over the call (summed over sub-steps); the hail
#: diameters are maxima over the call (folded with max); the rest keep the last call's value.
_SUMMED_SURFACE = ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                   "graupel_liquid_equiv_precip", "frz_rain_precip")
_MAXED_SURFACE = ("max_hail_diameter_sfc", "max_hail_diameter_column")


def _substepped(rt, fields, dt, n_sub, tcfg, exner, emission, qc_bl, fraction_bl, step_kwargs,
                sub_dt=None, first=None):
    """``n_sub`` TEMPO calls of ``dt / n_sub`` seconds (or ``sub_dt``) on the same fields
    (woof.core.tempo_substep): the state carries over in place, reflectivity is formed on the last
    call only, and the surface amounts are summed (hail maxima folded) into one result shaped as a
    single call's.  ``first`` (the GFS driver's rule) gives every call of the step the same
    first-step flag; None lets the runtime clear it after the first call."""
    import dataclasses
    if sub_dt is None:
        sub_dt = dt / n_sub
    total = None
    for k in range(n_sub):
        if first is not None:
            rt.first_call = first
        last = k == n_sub - 1
        kwargs = dict(step_kwargs)
        cfg_k = tcfg
        if not last:
            cfg_k = dataclasses.replace(tcfg, refl10cm=False)
            if kwargs.get("refl_out") is not None:
                kwargs["refl_out"] = None
        out = rt.step(fields, sub_dt, cfg_k, exner=exner, surface_emission=emission,
                      qc_bl=qc_bl, fraction_bl=fraction_bl, **kwargs)
        if total is None:
            total = out
            continue
        for key in _SUMMED_SURFACE:
            total["surface"][key] += out["surface"][key]
        for key in _MAXED_SURFACE:
            cp.maximum(total["surface"][key], out["surface"][key], out=total["surface"][key])
        total["surface"]["frozen_fraction"] = out["surface"]["frozen_fraction"]
        total["column"] = out["column"]
    return total


@_one_caller_per_card
def apply(state, cfg, dt: float, *, refl_10cm_due: bool = False) -> MicrophysicsDiagnostics:
    """TEMPO over the whole mass grid for one model step of ``dt`` seconds: one call, or, only when a
    RunConfig word asks (woof.core.tempo_substep, experimental, opt-in), one call per inner step:
    ``tempo_sedi_semi = 1`` the semi-Lagrangian sedimentation and ``max(nint(dt / 300), 1)`` calls,
    ``tempo_inner_seconds`` above 0 ``ceil(dt / inner)`` explicit calls.  ``tempo_profile = "gfs_v17"``
    takes the GFS v17 driver's rule (woof.core.tempo_profile)."""
    from woof.core.tempo_runtime import TempoConfig

    from woof.core.tempo_profile import GFS_V17_ABSENT, GFS_V17_SEMI_FLAG, gfs_inner_steps, is_gfs_v17
    gfs = is_gfs_v17(cfg)
    required = (tuple(n for n in REQUIRED_STATE_FIELDS if n not in GFS_V17_ABSENT) if gfs
                else REQUIRED_STATE_FIELDS + REQUIRED_SURFACE_FIELDS)
    missing = [n for n in required if getattr(state, n, None) is None]
    if missing:
        raise ValueError("TEMPO state lacks " + ", ".join(missing))
    nz, ny, nx = state.p.shape
    rt = _runtime(cfg, nz)
    thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
    phb = state.phb if state.phb.ndim == 3 else state.phb[:, None, None]
    th = state.scratch((nz, ny, nx), "mp_th")
    pii = state.scratch((nz, ny, nx), "mp_pii")
    dz = state.scratch((nz, ny, nx), "mp_dz8w")
    fused = getattr(rt, "fused_io", None)
    if fused is not None:
        fused.fused_prep(state, th, pii, dz, c.P0, c.RCP, c.G)
        w_mass = state.w[:-1]
    else:
        z8w = state.scratch((nz + 1, ny, nx), "mp_z8w")
        w_mass = state.scratch((nz, ny, nx), "mp_tempo_w")
        th[...] = (state.total_theta() if getattr(state, "use_theta_m", 0)
                   else thb + state.thp)
        rt.exner(state.p, pii)
        z8w[...] = (phb + state.php) / DTYPE(c.G)
        dz[...] = z8w[1:] - z8w[:-1]
        w_mass[...] = state.w[:-1]

    save_pre_mp_theta(state)
    fields = {"t": th, "p": state.p, "w": w_mass, "dz": dz, "qv": state.qv,
              "qc": state.qc, "qr": state.qr, "qi": state.qi, "qs": state.qs,
              "qg": state.qg, "ni": state.ni, "nr": state.nr, "nc": getattr(state, "nc", None),
              "nwfa": getattr(state, "nwfa", None), "nifa": getattr(state, "nifa", None),
              "ng": getattr(state, "ng", None), "qb": getattr(state, "volg", None)}
    # The GFS v17 profile's state carries none of the five (the first 60 km gfs_v17 step stopped here);
    # every other TEMPO state carries them all, and the slots below replace them under the profile.
    emission = getattr(state, "nwfa2d", None)
    if gfs:
        # GFS v17 passes none of TEMPO's optional aerosol or hail arguments (woof.core.tempo_profile): the
        # state does not carry them, and with both flags off the column neither reads nor keeps them.  The
        # packed slots are one zeroed scratch field per name, never a forecast field.
        for name, key in (("nc", "nc"), ("nwfa", "nwfa"), ("nifa", "nifa"), ("ng", "ng"), ("volg", "qb")):
            slot = state.scratch((nz, ny, nx), "mp_tempo_absent_" + name)
            slot.fill(0)
            fields[key] = slot
        emission = None
    ml = bool(cfg.tempo_ml_for_bl_nc) and not gfs
    pbl = getattr(getattr(state, "physics", None), "fields", {})
    # Sedimentation over a long step (woof.core.tempo_substep, experimental, opt-in): with
    # tempo_sedi_semi = 1 the semi-Lagrangian scheme for rain, graupel, hail, snow and ice, sub-stepped by
    # tempo_decfl Courant numbers; with no word the explicit sedimentation, exactly as before.
    from woof.core.tempo_substep import decfl as _decfl, sedi_semi_flag
    semi = sedi_semi_flag(float(dt), cfg)
    tcfg = TempoConfig(refl10cm=bool(refl_10cm_due), ml_for_bl_nc=ml,
                      surface_emission_before=bool(cfg.tempo_surface_emission_before),
                      hailhyperaware=bool(getattr(cfg, "tempo_hailhyperaware", True)),
                      rain_snow_limiter=getattr(cfg, "tempo_rain_snow_limiter", None),
                      semi_sedi=semi, semi_sedi_decfl=_decfl(cfg) if semi else 0)
    if gfs:
        tcfg = TempoConfig(refl10cm=bool(refl_10cm_due), aerosolaware=False, hailaware=False,
                          hailhyperaware=False, cloud_condensation=True,
                          rain_snow_limiter=getattr(cfg, "tempo_rain_snow_limiter", None),
                          semi_sedi=GFS_V17_SEMI_FLAG, semi_sedi_decfl=0)
    global _FIRST_CALL
    if rt.version == "v3.0.3":
        # Match TEMPO main's module SAVE flag across domains and nz-specific
        # runtime modules. Its first column seeds inside float64 column physics.
        rt.first_call = getattr(state, "tempo_first_call", _FIRST_CALL)
    else:
        # v3.2.5 tempo_run: is_first_step = (itimestep == 1), every column
        # of the domain's first microphysics call (v3.1.1 #38).  itimestep is
        # the driver's serialized microphysics_updates + 1 (the WRF-door
        # convention, woof/core/microphysics.py), so a restart continues it.
        updates = getattr(getattr(state, "physics", None), "microphysics_updates", None)
        first = True if updates is None else int(updates) == 0
        rt.first_call = getattr(state, "tempo_first_call", first)
    skip_coldiag = os.environ.get("WOOF_TEMPO_SKIP_UNUSED_COLDIAG", "1").strip() != "0"
    import cupy as _cp
    # The mixed column (tempo_precision = "mixed", woof.core.tempo_mixed) has no direct
    # unpack kernel: asking it for one stopped every mixed run at its first microphysics call
    # (CUDA "named symbol not found" for tempo_unpack_adapter_direct), so it keeps the column
    # diagnostics path its fold was proven on.
    direct_eff = (
        skip_coldiag
        and not getattr(rt, "mixed", False)
        and all(
            isinstance(a, _cp.ndarray) and a.dtype == DTYPE
            and a.shape == (nz, ny, nx) and a.flags.c_contiguous
            for a in (state.effc, state.effi, state.effs)
        )
    )
    direct_refl = None
    if direct_eff and refl_10cm_due:
        cand = state.scratch((nz, ny, nx), "refl_10cm")
        if (isinstance(cand, _cp.ndarray) and cand.dtype == DTYPE
                and cand.shape == (nz, ny, nx) and cand.flags.c_contiguous):
            direct_refl = cand
        else:
            direct_eff = False
    step_kwargs = {}
    if direct_eff:
        step_kwargs["eff_out"] = (state.effc, state.effi, state.effs)
        step_kwargs["refl_out"] = direct_refl
        step_kwargs["skip_coldiag"] = True
    if fused is not None:
        step_kwargs["transient_block"] = state.transient_block()
    if gfs:
        land = sea_droplets_mask(state, pbl)
        if land is not None:
            step_kwargs["land"] = land
    # The inner TEMPO step (woof.core.tempo_substep, experimental, opt-in): with the semi-Lagrangian
    # sedimentation max(nint(dt / inner), 1) calls (inner 300 s: one call up to 449 s); with the explicit
    # one, only RunConfig tempo_inner_seconds above 0 makes a longer step call TEMPO ceil(dt / inner)
    # times.  With no word every step takes the one call below, as before.
    from woof.core.tempo_substep import substep_count
    if gfs:
        # The GFS v17 driver's count and length (woof.core.tempo_profile.gfs_inner_steps), and its one
        # first-step flag for every inner call of the step.
        n_sub, sub_dt = gfs_inner_steps(float(dt), cfg)
        held_first = bool(rt.first_call)
    else:
        n_sub = substep_count(float(dt), cfg=cfg)
        sub_dt = float(dt) / n_sub
        held_first = None
    if n_sub == 1:
        out = rt.step(fields, sub_dt, tcfg, exner=pii, surface_emission=emission,
                      qc_bl=pbl.get("qc_bl") if ml else None,
                      fraction_bl=pbl.get("cldfra_bl") if ml else None,
                      **step_kwargs)
    else:
        out = _substepped(rt, fields, float(dt), n_sub, tcfg, pii, emission,
                          pbl.get("qc_bl") if ml else None,
                          pbl.get("cldfra_bl") if ml else None, step_kwargs,
                          sub_dt=sub_dt, first=held_first)
    _FIRST_CALL = False
    if hasattr(state, "tempo_first_call"):
        state.tempo_first_call = False

    sfc = out["surface"]
    surface_shape = (ny, nx)
    rainnc = state.scratch(surface_shape, "mp_rainnc")
    rainncv = state.scratch(surface_shape, "mp_rainncv")
    snownc = state.scratch(surface_shape, "mp_snownc")
    snowncv = state.scratch(surface_shape, "mp_snowncv")
    graupelnc = state.scratch(surface_shape, "mp_graupelnc")
    graupelncv = state.scratch(surface_shape, "mp_graupelncv")
    sr = state.scratch(surface_shape, "mp_sr")
    rain = sfc["rain_precip"]
    ice = sfc["ice_liquid_equiv_precip"]
    snow = sfc["snow_liquid_equiv_precip"]
    graupel = sfc["graupel_liquid_equiv_precip"]
    total = rain + ice + snow + graupel
    rainncv[...] = total
    snowncv[...] = snow + ice
    graupelncv[...] = graupel
    rainnc += rainncv
    snownc += snowncv
    graupelnc += graupelncv
    if gfs:
        # GFS v17: sr is TEMPO's frozen fraction of the last inner call (mp_tempo.F90:589).
        sr[...] = sfc["frozen_fraction"]
    else:
        sr[...] = (snow + ice + graupel) / (total + 1.0e-12)

    if direct_eff:
        if refl_10cm_due:
            from woof.core.refl import stash_refl_10cm
            stash_refl_10cm(state, direct_refl)
    else:
        col = out["column"]
        if refl_10cm_due:
            from woof.core.refl import stash_refl_10cm
            refl = state.scratch((nz, ny, nx), "refl_10cm")
            refl[...] = col["refl10cm"]
            stash_refl_10cm(state, refl)
        # TEMPO effective_radius already bounds present species (2.51-50,
        # 2.51-125, 5.01-999 microns) and returns zero for absent species.
        # Convert its float64 result once to the radiation's float32 microns.
        state.effc[...] = col["re_cloud"] * 1.0e6
        state.effi[...] = col["re_ice"] * 1.0e6
        state.effs[...] = col["re_snow"] * 1.0e6
    hail = getattr(state, "tempo_max_hail_diameter", None)
    if hail is not None:
        hail[...] = sfc["max_hail_diameter_column"]
    from woof.core.hail import tempo_feeds_gsd_hail
    if tempo_feeds_gsd_hail(cfg):
        # The fork's gsd_diagnostics hail window: the scheme's own PSD
        # maximum diameter folded every microphysics call, lowest level and
        # column, in metres (TEMPO reports millimetres); gsd_diagnostics
        # resets the window and folds the run maxima.
        import cupy as cp
        for slot, key in (("hail_maxk1", "max_hail_diameter_sfc"),
                          ("hail_max2d", "max_hail_diameter_column")):
            window = state.existing_scratch(slot)
            if window is not None:
                cp.maximum(window, (sfc[key] * 1.0e-3).astype(window.dtype),
                           out=window)

    moist_physics_finish(state, cfg, th, dt)
    return MicrophysicsDiagnostics(
        rainnc=rainnc, rainncv=rainncv, sr=sr,
        snownc=snownc, snowncv=snowncv,
        graupelnc=graupelnc, graupelncv=graupelncv)


#: ``0`` gives the cloud over sea the land droplet number, as NOAA's TEMPO driver does.
SEA_DROPLETS_ENV = "WOOF_GFS_V17_SEA_DROPLETS"


def gfs_land_mask(xland, xice):
    """GFS's land mask for cloud droplets: land, else ocean; sea ice counts as ocean."""
    return (xland < 1.5) if xice is None else ((xland < 1.5) & (xice < 0.15))


def sea_droplets_mask(state, physics_fields):
    """Land (1) or sea (0) for the gfs_v17 microphysics, or None where every column takes the land number.

    TEMPO's single-moment cloud has two droplet numbers, 1e8 m-3 over land and 5e7 over sea.  NOAA's GFS v17
    driver passes TEMPO no land mask, so its rain formation takes the land number everywhere while its radiation
    takes the sea number over sea.  Twice the droplets rain out later: cloud water built up over the sea alone.
    Fast forecasts hand TEMPO the mask radiation already uses.  Strict numerics keeps the driver's one number,
    which is what the Fortran holds, and so does every gfs_v17 derivative: woof hex runs those in strict numerics.
    """
    import os
    from woof.core.regional_speed import _FALSY, fast_default_holds
    xland = physics_fields.get("xland") if hasattr(physics_fields, "get") else None
    if xland is None or os.environ.get(SEA_DROPLETS_ENV, "").strip().lower() in _FALSY:
        return None
    if not fast_default_holds(SEA_DROPLETS_ENV):
        return None
    _, ny, nx = state.p.shape
    out = state.scratch((ny, nx), "mp_tempo_land")
    out[...] = gfs_land_mask(xland, physics_fields.get("xice")).reshape(ny, nx)
    return out


@_one_caller_per_card
def start_radii(state, cfg) -> None:
    """The radii (microns) TEMPO's own effective_radius gives the state as it stands, as a step leaves them: the
    state's droplet number and TEMPO's bounds, 0 where a species is absent.  For the first radiation call, which no
    step has preceded (woof.core.start_sizes)."""
    nz, ny, nx = state.p.shape
    rt = _runtime(cfg, nz)
    pii = state.scratch((nz, ny, nx), "gfs_rad_exner")
    rt.exner(state.p, pii)
    zero = state.scratch((nz, ny, nx), "gfs_rad_zero")
    zero.fill(0)
    fields = {name: zero for name in ("w", "dz", "qr", "qg", "nr", "nwfa", "nifa", "ng", "qb")}
    fields.update({"t": cp.ascontiguousarray(state.total_theta()), "p": state.p, "qv": state.qv, "qc": state.qc,
                   "qi": state.qi, "qs": state.qs, "ni": state.ni, "nc": state.nc})
    rt.gfs_radii(fields, None, exner=pii, eff_out=(state.effc, state.effi, state.effs))


@_one_caller_per_card
def gfs_radiation_radii(state, cfg, physics_fields) -> None:
    """The cloud, ice and snow radii (microns) radiation reads under tempo_profile = "gfs_v17", formed as GFS
    v17 forms them for TEMPO in its radiation pre-step (GFS_rrtmg_pre.F90:793-819, :984-1003;
    tempo_runtime.TempoRuntime.gfs_radii) from the state radiation sees, on radiation steps only: droplet number
    by GFS's land mask (land, else ocean; sea ice counts as ocean), Thompson's bounds, top layer at the
    minimum.  Called by the physics driver before each radiation call (woof.core.physics._run_radiation)."""
    xland = physics_fields.get("xland") if hasattr(physics_fields, "get") else None
    if xland is None:
        raise ValueError("tempo_profile = 'gfs_v17' forms the radiation radii with GFS's land/ocean droplet number "
                         "and needs the physics field xland; this state has none")
    nz, ny, nx = state.p.shape
    rt = _runtime(cfg, nz)
    thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
    th = state.scratch((nz, ny, nx), "gfs_rad_theta")
    pii = state.scratch((nz, ny, nx), "gfs_rad_exner")
    th[...] = (state.total_theta() if getattr(state, "use_theta_m", 0) else thb + state.thp)
    rt.exner(state.p, pii)
    zero = state.scratch((nz, ny, nx), "gfs_rad_zero")
    zero.fill(0)
    fields = {name: zero for name in ("w", "dz", "qr", "qg", "nr", "nc", "nwfa", "nifa", "ng", "qb")}
    fields.update({"t": th, "p": state.p, "qv": state.qv, "qc": state.qc, "qi": state.qi, "qs": state.qs,
                   "ni": state.ni})
    land = gfs_land_mask(xland, physics_fields.get("xice"))
    rt.gfs_radii(fields, cp.ascontiguousarray(land.reshape(ny, nx), dtype=cp.float32), exner=pii,
                 eff_out=(state.effc, state.effi, state.effs))
