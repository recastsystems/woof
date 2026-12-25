"""Four dycore speed switches.  They change forecast values at the rounding level.

Since 3.0.13 the first three (acoustic, advection, deformation) are on by default in fast numerics
(woof.core.regional_speed.FAST_DEFAULT_ENVS): each is turned off with ``=0``, ``WOOF_FAST_DEFAULTS=0``
restores the 3.0.12 default path, and strict numerics, ``GPUWM_WRF_EXACT=1`` and the regional adjoint keep
the ordinary kernels without a word.  ``GPUWM_DYCORE_FAST_SLOW`` stays experimental and opt-in.

``GPUWM_DYCORE_FAST_ACOUSTIC=1``
    The acoustic substep's column kernels become ``advance_mu_th_msf_fast`` and ``advance_w_phi_msf_fast``
    (kernels/acoustic.cu).  The mass, theta and Omega update keeps the stage-invariant reference divergence of
    the first substep in a column buffer for the stage's later substeps, takes one reciprocal of the map
    factor, and folds the old-value copies into the same pass.  The w-phi solve runs as two column passes
    (forcing with the forward Thomas sweep; the backward sweep with the Rayleigh damping, the geopotential
    update and the pressure diagnosis), in registers.  Reassociated and reciprocal arithmetic moves values at
    the 1e-7 relative level per call.  Applies to map-factor domains with specified or periodic lateral
    boundaries; radiative open boundaries keep the ordinary kernels.

``GPUWM_DYCORE_FAST_ADVECTION=1``
    Scalar flux divergence on a specified-boundary domain at fifth order runs as ``flux_div_scalar_shfl``
    (kernels/advection.cu): the x faces are shared across a warp by shuffle and the y faces through shared
    memory, so each face flux is formed once instead of twice, and the 1/60 and 1/12 of the fifth- and
    third-order horizontal stencils are reciprocal multiplies.  In RK stages 1 and 2 the same kernel also
    applies the coupled scalar update (physics and fixed tendencies included) for the species that carry
    no lateral tendency of their own, so their tendency array is never written or read.  The u momentum
    flux divergence uses the same reciprocals (the advection unit compiled with
    ``GPUWM_ADVECTION_RECIPROCAL``) on a 32 x 8 block.  The positive-definite limiter of the last stage
    runs as ``pd_scale_field`` and ``pd_renorm_apply_scaled`` (kernels/pd_advection.cu): each cell's scale
    formed once into the planned ``pd_scale`` field, the same words as ``pd_renorm_apply`` (opt-in only
    because that field is one more domain-sized buffer in the memory plan).  Where the limiter's stage
    allows it (no exported qv forcing, fifth-order horizontal), the limiter runs instead as
    ``pd_fluxes_fast``, ``pd_scale_phlow_2d`` and ``pd_apply_divlow_2d`` (kernels/pd_advection_fast.cu,
    appended to the pd_advection unit compiled with its 1/60 and 1/12 divisions as reciprocal
    multiplies): 1/dt once per thread, each cell's low-order divergence stored once and reused by the
    apply, and the coupled update with its clamp fused into the apply.  That needs a second planned
    domain-sized field, ``pd_divlow``.  With ``zadvect_implicit = 1`` it takes the explicit share of the
    vertical mass flux and ``ieva.solve_updated`` then solves the implicit share on the updated species.

``GPUWM_DYCORE_FAST_DEFORMATION=1``
    The Smagorinsky deformation tensors of ``km_opt = 4`` (``dycore.launch_wrf_smag2d_km``) come from
    ``wrf_smag_deform_fast`` (kernels/smag_deform_fast.cu, appended to the smag2d unit) on a 32 x 8 block,
    with 1/g folded into the slope factors once per thread and the unit compiled with contracted
    multiply-adds: D11, D22 and D12 move at the 1e-6 relative level.

``GPUWM_DYCORE_FAST_SLOW=1``
    The RK stage's large-step forcing and acoustic seed as fused kernels on a 32 x 8 block
    (kernels/dycore_slow_fast.cu, appended to the dycore unit; kernels/eos_fast.cu, appended to the
    diagnostics unit).  The equation of state runs one thread per cell, its power p0 * x^(cp/cv) as
    ``x * exp2f(0.4f * __log2f(x))``.  The horizontal pressure gradient forms each cell's terms once and
    shares them with its x neighbour by warp shuffle and its y neighbour through shared memory.  The w
    buoyancy and the Coriolis and curvature terms run as one pass; with the Thompson schemes
    (``mp_physics`` 8 and 28) the w loading reads the stage's ``cqw`` instead of the six species.  The
    geopotential forcing runs on a 3-D grid.  The acoustic seed of the first RK stage, where the time-t
    copies are the stage state, is written as zeros without reading anything; later stages form it on
    one 3-D grid.  Every sum is added in another order than the ordinary kernels', so the forcing moves
    at the rounding level (p at 1e-6 relative).  Applies to map-factor domains with fifth-order
    horizontal advection of scalars and momentum, dry potential temperature (``use_theta_m = 0``) and
    periodic or specified lateral boundaries; anything else keeps the ordinary kernels.  The implicit
    vertical advection's stage takes the same kernels around its column solves.

Strict numerics and ``GPUWM_WRF_EXACT=1`` refuse each switch asked for by name.  ``GPUWM_FWD_SPEED=1`` does not
turn them on: its six parts are a measured, documented set (docs/regional-fast.md) and these are not in it.
The regional adjoint differentiates the ordinary kernels by name, so a recorded window refuses each asked for by
name, and runs the ordinary kernels where a part is on only by default.

The fast units of the advection limiter and the deformation are composed and compiled here, not in the
shared kernel loader, whose bytes the strict word proofs' receipts pin.  They compile through the
loader's direct NVRTC helper with the options their ordinary units' RawModule route ends with
(``-std=c++17 -ftz=true``; NVRTC's compile call adds ``--device-as-default-execution-space``), as the
units the measured speed-up was taken with were.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

ACOUSTIC_ENV = "GPUWM_DYCORE_FAST_ACOUSTIC"
ADVECTION_ENV = "GPUWM_DYCORE_FAST_ADVECTION"
DEFORMATION_ENV = "GPUWM_DYCORE_FAST_DEFORMATION"
SLOW_ENV = "GPUWM_DYCORE_FAST_SLOW"

#: Effective compile options of the fast units (see the module docstring).
FAST_UNIT_OPTIONS = ("-std=c++17", "-ftz=true")

_KDIR = Path(__file__).resolve().parent / "kernels"
_UNITS = {}
_UNITS_LOCK = threading.Lock()


def requested(env: str) -> bool:
    """Whether ``env`` is asked for (set truthy, or ``WOOF_FWD_SPEED_ALL`` set with ``env`` not 0),
    without the refusals (the scratch registry plans the switch's slot)."""
    from woof.core import regional_speed
    return regional_speed.requested_by(env) is not None


def _enabled(env: str) -> bool:
    from woof.core import regional_speed
    by = regional_speed.requested_by(env)
    if by is None:
        return False
    if by == regional_speed.BY_DEFAULT:
        return regional_speed.fast_default_holds(env)
    regional_speed.refuse_under_wrf_exact(f"{by}=1")
    from woof import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{by}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    from woof.core import launch_observer
    if launch_observer.OBSERVER is not None:
        # The regional adjoint's tape has rules for the ordinary kernels only; a fast kernel would stop
        # the window at RefusedKernel after the forward had already run.
        raise ValueError(f"{by}=1 has no adjoint and is refused while a launch observer is attached; unset it")
    return True


def acoustic_enabled() -> bool:
    """``GPUWM_DYCORE_FAST_ACOUSTIC``: on by default in fast numerics, off with ``=0``; asked for by name it is
    refused under strict numerics, WRF-exact and the adjoint tape."""
    return _enabled(ACOUSTIC_ENV)


def advection_enabled() -> bool:
    """``GPUWM_DYCORE_FAST_ADVECTION``: on by default in fast numerics, off with ``=0``; asked for by name it is
    refused under strict numerics, WRF-exact and the adjoint tape."""
    return _enabled(ADVECTION_ENV)


def deformation_enabled() -> bool:
    """``GPUWM_DYCORE_FAST_DEFORMATION``: on by default in fast numerics, off with ``=0``; asked for by name it is
    refused under strict numerics, WRF-exact and the adjoint tape."""
    return _enabled(DEFORMATION_ENV)


def slow_enabled() -> bool:
    """``GPUWM_DYCORE_FAST_SLOW=1``; refused under strict numerics, WRF-exact and the adjoint tape."""
    return _enabled(SLOW_ENV)


def fast_div_source(source: str) -> str:
    """``source`` with every ``__fdiv_rn(x, 60.0f)`` and ``__fdiv_rn(x, 12.0f)`` made a multiply by the
    binary32 reciprocal (the fifth- and third-order stencils' constant divisors)."""
    out = re.sub(r"__fdiv_rn\(([^;]+?),\s*60\.0f\)", r"((\1) * 0.01666666753590107f)", source)
    return re.sub(r"__fdiv_rn\(([^;]+?),\s*12\.0f\)", r"((\1) * 0.0833333358168602f)", out)


def unit_source(unit: str, *, time_reversed: bool = False) -> str:
    """The exact source of a fast unit: ``pd_advection_fast`` or ``smag_deform_fast``.

    ``time_reversed`` (``pd_advection_fast`` only): the backward tier, built on the
    ordinary unit's backward text (woof.core.kernels.TIME_REVERSED_UPWIND_EDITS), for a
    step with dt < 0 (the digital filter's backward pass with moist_adv_dfi_opt = 1)."""
    from woof.core.kernels import module_source
    if time_reversed and unit != "pd_advection_fast":
        raise ValueError(f"fast unit {unit!r} has no backward (negative time step) form")
    if unit == "pd_advection_fast":
        base = module_source("pd_advection")
        if time_reversed:
            from woof.core.advection import TIME_REVERSED_TIER
            from woof.core.kernels import time_reversed_upwind
            base = time_reversed_upwind("pd_advection", base, TIME_REVERSED_TIER)
        rewritten = fast_div_source(base)
        if rewritten.count("0.01666666753590107f)") <= base.count("0.01666666753590107f)"):
            # The ordinary unit's divisions moved: a unit with none rewritten would run the
            # ordinary stencils under the switch's name.
            raise RuntimeError(f"{ADVECTION_ENV}: no 1/60 division found in the pd_advection unit")
        return rewritten + "\n" + (_KDIR / "pd_advection_fast.cu").read_text(encoding="utf-8")
    if unit == "smag_deform_fast":
        return module_source("smag2d") + "\n" + (_KDIR / "smag_deform_fast.cu").read_text(encoding="utf-8")
    if unit == "dycore_slow_fast":
        return module_source("dycore") + "\n" + (_KDIR / "dycore_slow_fast.cu").read_text(encoding="utf-8")
    if unit == "eos_fast":
        return module_source("diagnostics") + "\n" + (_KDIR / "eos_fast.cu").read_text(encoding="utf-8")
    raise ValueError(f"no fast dycore unit {unit!r}")


def get_kernel(unit: str, func: str, *, weno: bool = False):
    """``func`` from a fast unit, compiled once per card.

    ``weno`` (``pd_advection_fast`` only) is the unit with WRF's WENO
    high-order fluxes (woof.core.advection.WENO_SCALAR_TIER)."""
    import cupy as cp
    from woof.core.advection import WENO_SCALAR_TIER, integrating_backward
    if weno and unit != "pd_advection_fast":
        raise ValueError(f"fast unit {unit!r} has no WENO form")
    # A backward step (dt < 0) takes the unit's backward tier where it has one.
    reversed_ = unit == "pd_advection_fast" and integrating_backward()
    key = (unit, int(cp.cuda.Device().id), reversed_, bool(weno))
    module = _UNITS.get(key)
    if module is None:
        with _UNITS_LOCK:
            module = _UNITS.get(key)
            if module is None:
                from woof.core.kernels import _load_module_preserving_subnormals
                defines = tuple(f"-D{name}={value}" for name, value in WENO_SCALAR_TIER) if weno else ()
                module = _load_module_preserving_subnormals(
                    unit, unit_source(unit, time_reversed=reversed_), FAST_UNIT_OPTIONS + defines)
                _UNITS[key] = module
    return module.get_function(func)


# ---------------------------------------------------------------------------
# GPUWM_DYCORE_FAST_SLOW: launchers.  Each is called only with the switch on.
# ---------------------------------------------------------------------------

#: The schemes whose stage cq (acoustic.prepare_moist_cq) sums exactly the species the w buoyancy loads
#: (qv, qc, qr, qi, qs, qg; no registered slots, no hail): there the fused pass reads cqw instead.
CQW_LOADING_SCHEMES = frozenset((8, 28))

_BLOCK = (32, 8, 1)


def _dycore():
    """``woof.core.dycore``, which is the only caller of the slow-forcing launchers below and so is loaded
    whenever they run.  Read from ``sys.modules``, not imported: the preparation wheel stages this module (preflight
    reads its switch names) without the forecast executor, and its import closure refuses an executor import."""
    import sys
    return sys.modules["woof.core.dycore"]


def slow_applies(state, cfg) -> bool:
    """Whether the fused large-step forcing covers this domain and stage (see the module docstring)."""
    dycore = _dycore()
    from woof.core.regional_speed import note_slow_path
    orders = (dycore.scalar_horizontal_order(cfg), getattr(cfg, "h_mom_adv_order", 5), cfg.h_sca_adv_order)
    why = ("no map factors" if not state.has_msf else
           "use_theta_m = 1" if getattr(cfg, "use_theta_m", 0) else
           f"horizontal advection orders {orders}" if orders != (5, 5, 5) else
           # Radiative open boundaries take slow_geopotential_open in the ordinary path.
           "open boundaries" if (cfg.open_x or cfg.open_y) and not dycore._boundary_forced(cfg) else None)
    if why:
        note_slow_path(SLOW_ENV, why)
        return False
    return True


def launch_eos(state, hypsometric_opt: int) -> None:
    """``calc_p_alpha_3d_fast``: p, al and alt of the whole domain, one thread per cell."""
    import numpy as np
    nz, ny, nx = state.p.shape
    moist = state.qv is not None and not getattr(state, "use_theta_m", 0)
    get_kernel("eos_fast", "calc_p_alpha_3d_fast")(
        ((nx + 31) // 32, (ny + 7) // 8, nz), _BLOCK,
        (state.thp, state.php, state.mup, state.thb, state.phb, state.dphb_resid, state.alb,
         state.rdnw, state.c1h, state.c2h, state.c3h, state.c4h, state.c3f, state.c4f,
         state.dc3f, state.dc4f, state.mub2d, state.qv if moist else state.thp,
         np.float32(0.0 if state.p_top is None else state.p_top), np.int32(hypsometric_opt),
         np.int32(moist), np.int32(state.thb.ndim == 3),
         np.int32(nz), np.int32(ny), np.int32(nx),
         state.p, state.al, state.alt))


def _buoyancy_species(state, cfg, use_cq: bool):
    """(mode, qv, qc, qr, qi, qs, qg, qh) for ``coriolis_buoy_shfl_fast``: mode -1 reads cqw; 0 dry; 1, 2 and 3
    are ``dycore._launch_slow_buoyancy``'s moist modes with its species."""
    dummy = state.p
    if state.qv is None:
        return (0,) + (dummy,) * 7
    registered = getattr(state, "_registered_mass_slots", ())
    if (use_cq and not registered and cfg.mp_physics in CQW_LOADING_SCHEMES
            and getattr(state, "qh", None) is None
            and all(getattr(state, n, None) is not None for n in ("qc", "qr", "qi", "qs", "qg"))):
        return (-1,) + (dummy,) * 7
    from woof.core.moist import absent_mass_plane
    if registered:
        mode = 2
    elif getattr(state, "qh", None) is not None:
        mode = 3
    else:
        mode = 2 if (getattr(state, "qi", None) is not None or getattr(state, "qs", None) is not None) else 1
    qv, qc, qr = state.qv, state.qc, state.qr
    if mode >= 2 and getattr(state, "qi", None) is None:
        qi = qg = absent_mass_plane(state)
        qs = state.qs
    elif mode >= 2:
        if registered:
            qi, qs, qg = (getattr(state, n) for n in registered)
        elif getattr(state, "qg", None) is None:
            zero = absent_mass_plane(state)
            qi = state.qi
            qs = getattr(state, "qs", None)
            if qs is None:
                qs = getattr(state, "qi2", None)
            if qs is None:
                qs = zero
            qg = zero
        else:
            qi, qs, qg = state.qi, state.qs, state.qg
    else:
        qi = qs = qg = dummy
    qh = state.qh if mode == 3 else dummy
    return (mode, qv, qc, qr, qi, qs, qg, qh)


def launch_slow_forcing(state, cfg, ww, ru, rv, cq) -> None:
    """The pressure gradient, the w buoyancy with Coriolis and curvature, and the geopotential forcing of
    one RK stage (``dycore._add_slow_tendencies`` after its advection), fused."""
    launch_slow_gradients(state, cfg, ru, rv, cq)
    launch_slow_geopotential(state, cfg, ww)


def launch_slow_gradients(state, cfg, ru, rv, cq) -> None:
    """The pressure gradient and the w buoyancy with Coriolis and curvature."""
    import numpy as np
    dycore = _dycore()
    nz, ny, nx = state.p.shape
    cqu, cqv, cqw, use_cq = cq
    bx, by = int(dycore._boundary_x(cfg)), int(dycore._boundary_y(cfg))
    base3d = np.int32(state.phb.ndim == 3)
    rdx, rdy = 1.0 / cfg.dx, 1.0 / cfg.dy
    f32 = np.float32
    grid = ((nx + 31) // 32, (ny + 7) // 8, nz)
    get_kernel("dycore_slow_fast", "slow_pgf_shfl_fast")(
        grid, _BLOCK,
        (state.ru_t, state.rv_t, state.p, state.pb, state.al, state.alt,
         state.php, state.phb, state.mup, state.mub2d,
         state.c1h, state.c2h, state.rdnw, state.fnm, state.fnp,
         state.cf1, state.cf2, state.cf3,
         np.int32(cfg.top_lid), state.cfn, state.cfn1,
         cqu, cqv, np.int32(use_cq),
         f32(rdx), f32(rdy), f32(0.5 * rdx), f32(0.5 * rdy),
         np.int32(bx), np.int32(by), base3d,
         np.int32(nz), np.int32(ny), np.int32(nx)))
    rotate = bool(state.rotational)
    f_arr, e_arr, sa_arr, ca_arr = ((state.f, state.e, state.sina, state.cosa) if rotate
                                    else (state.msft,) * 4)
    mode, qv, qc, qr, qi, qs, qg, qh = _buoyancy_species(state, cfg, bool(use_cq))
    get_kernel("dycore_slow_fast", "coriolis_buoy_shfl_fast")(
        ((nx + 31) // 32, (ny + 7) // 8, nz + 1), _BLOCK,
        (ru, rv, state.u, state.v, state.w, state.p, state.pb, state.mup, state.mub2d,
         cqw, qv, qc, qr, qi, qs, qg, qh, np.int32(mode),
         state.rdn, state.rdnw, state.msft, state.msfu, state.msfv,
         f_arr, e_arr, sa_arr, ca_arr,
         state.c1f, state.c2f, state.fnm, state.fnp,
         f32(rdx), f32(rdy),
         state.ru_t, state.rv_t, state.rw_t,
         np.int32(rotate), np.int32(state.has_msf), base3d,
         np.int32(bx), np.int32(by),
         np.int32(nz), np.int32(ny), np.int32(nx)))


def launch_slow_geopotential(state, cfg, ww) -> None:
    """The geopotential forcing.  The implicit stage calls it with the explicit share, before its column solves."""
    import numpy as np
    dycore = _dycore()
    nz, ny, nx = state.p.shape
    bx, by = int(dycore._boundary_x(cfg)), int(dycore._boundary_y(cfg))
    base3d = np.int32(state.phb.ndim == 3)
    rdx, rdy = 1.0 / cfg.dx, 1.0 / cfg.dy
    f32 = np.float32
    grid = ((nx + 31) // 32, (ny + 7) // 8, nz)
    get_kernel("dycore_slow_fast", "slow_geopotential_3d_fast")(
        grid, _BLOCK,
        (state.rph_t, ww, state.w, state.u, state.v, state.php, state.phb,
         state.mup, state.mub2d, state.rdnw, state.fnm, state.fnp,
         state.c1f, state.c2f, state.cfn, state.cfn1,
         state.msft, state.msfu, state.msfv,
         f32(0.25 * rdx), f32(0.25 * rdy),
         np.int32(state.has_msf), np.int32(bx), np.int32(by),
         np.int32(dycore._boundary_forced(cfg)), np.int32(cfg.h_sca_adv_order),
         np.int32(1), np.int32(0), base3d,
         np.int32(nz), np.int32(ny), np.int32(nx)))


def prepare_small_step_init(state, cfg):
    """The per-step acoustic seed launcher of ``dycore.step``: its first call (RK stage 1, whose time-t
    copies are the stage state) zeroes the nine perturbation arrays; every later call forms them."""
    import numpy as np
    dycore = _dycore()
    nz, ny, nx = state.p.shape
    grid = ((nx + 32) // 32, (ny + 8) // 8, nz + 1)
    pp = (state.u_pp, state.v_pp, state.w_pp, state.th_pp, state.ph_pp,
          state.mu_pp, state.al_pp, state.p_pp, state.p_pp_old)
    dims = (np.int32(nz), np.int32(ny), np.int32(nx))
    zero_args = pp + dims
    init_args = pp + (
        state.u0, state.v0, state.u, state.v, state.w0, state.w, state.thp0, state.thp,
        state.php0, state.php, state.p, state.alt, state.mup0, state.mup, state.mub2d, state.thb,
        state.c1h, state.c2h, state.c1f, state.c2f, state.rdnw,
        state.msft, state.msfu, state.msfv,
        np.int32(state.has_msf), np.int32(state.thb.ndim == 3),
        np.int32(dycore._boundary_x(cfg)), np.int32(dycore._boundary_y(cfg))) + dims
    zero = get_kernel("dycore_slow_fast", "small_step_zero_pp_3d_fast")
    init = get_kernel("dycore_slow_fast", "small_step_init_3d_fast")
    calls = [0]

    def launch() -> None:
        if calls[0] == 0:
            zero(grid, _BLOCK, zero_args)
        else:
            init(grid, _BLOCK, init_args)
        calls[0] += 1

    return launch
