"""Launchers for the flux-form advection kernels (kernels/advection.cu).

5th-order upwind horizontal fluxes on the C-grid, periodic in x/y, zero flux
through the domain top/bottom; the vertical faces take WRF's ``vert_order``
ladder selected by ``vorder`` (3, the ladder every earlier run took, or 5,
WRF's vert_order == 5: 2nd order one face in, flux3 two in, flux5 between).
``dycore`` passes ``cfg.v_sca_adv_order`` for scalars and w and
``cfg.v_mom_adv_order`` for u and v, as WRF's advect_* routines read them.  Each launcher ADDS
the flux divergence into its tendency array.  ``add_advection_tendencies``
assembles the coupled mass fluxes ((c1h*mu+c2h)*u etc.) for the Phase-1
advection-only path, which requires w == 0 (checked): its historical
vertical flux ``rw = -(mu*w)`` was only Omega-correct there, and Task 5
retired it -- the full ``dycore.step`` path advects theta/momentum with
the diagnosed Omega from ``dycore.stage_fluxes`` and the moisture scalars
with the acoustic time-averaged fluxes built on it (WRF sumflux; see
woof.core.moist).

The launchers' ``coord`` argument is anything carrying the vertical-spacing
arrays ``rdnw`` (and ``rdn`` for w): a host ``VerticalCoord`` from
``woof.core.grid`` or a ``DomainState`` (device FP32 copies).
"""

from __future__ import annotations

import contextlib
import contextvars

# CuPy, or None on a machine without it (woof.core.state): planning a physics selection imports this module and
# touches no card, so CuPy is needed only where the card is used.
from woof.core.state import cp
import numpy as np

from woof.config import RunConfig, VERTICAL_ADV_ORDERS
from woof.grid_requirements import FIFTH_ORDER_STENCIL_AXIS
from woof.core.kernels import get_kernel, get_kernel_int_defines
from woof.core.state import (DTYPE, DomainState, mu_at_u_faces,
                              mu_at_v_faces)

_TPB = 128  # threads per block along i (i fastest)

#: The backward tier of the advection unit (woof.core.kernels
#: TIME_REVERSED_DEFINE): WRF's ``sign(1,time_step)`` on every upwind
#: dissipation, for a step with dt < 0 (the digital filter's backward pass).
TIME_REVERSED_TIER = (("GPUWM_ADV_TIME_REVERSED", 1),)

#: WRF's WENO scalar transport (advect_scalar_weno, advect_scalar_wenopd):
#: the advection and pd_advection units' fifth-order fluxes become WENO
#: (binary64 weights with eps = 1e-40 in the exact build; binary32 weights
#: relative to the smoothest stencil otherwise).  No other tier defines it.
WENO_SCALAR_TIER = (("GPUWM_WENO_SCALAR", 1),)

#: The transport options that run WRF's WENO fluxes on the last RK stage
#: (``moist_adv_opt`` and ``scalar_adv_opt``): 3 plain, 4 positive definite.
WENO_SCALAR_OPTIONS = (3, 4)

#: The options whose last stage folds the held sources into the time-t scalar
#: and limits its fluxes (solve_em.F: every ``*_adv_opt`` but ORIGINAL and
#: WENO_SCALAR): positive definite, monotonic, positive-definite WENO.
FOLDED_OPTIONS = frozenset((1, 2, 4))


def theta_weno(cfg) -> bool:
    """True when WRF moves theta with advect_scalar_weno on the last RK stage.

    module_em.F rk_tendency: whenever ``scalar_adv_opt`` or ``moist_adv_opt``
    is WENO_SCALAR (3) or WENOPD_SCALAR (4), theta's last-stage flux is
    advect_scalar_weno, "to be consistent with other scalar fluxes".
    """
    return (int(getattr(cfg, "moist_adv_opt", 1)) in WENO_SCALAR_OPTIONS
            or int(getattr(cfg, "scalar_adv_opt", 1)) in WENO_SCALAR_OPTIONS)

_TIME_REVERSED = contextvars.ContextVar("gpuwm_advection_time_reversed",
                                        default=False)


def integrating_backward() -> bool:
    """True inside :func:`time_direction` of a negative time step."""
    return _TIME_REVERSED.get()


@contextlib.contextmanager
def time_direction(dt):
    """Advect with the sign of ``dt``, as WRF's advect_* routines do.

    WRF passes ``time_step`` into every advection routine and multiplies the
    upwind dissipation by ``sign(1,time_step)``.  ``dycore.step`` enters this
    for a negative step, so every launcher below selects
    :data:`TIME_REVERSED_TIER` for the kernels it launches inside it.
    Breakage this closes: the digital filter's backward pass (dfi_opt 2 and
    3) ran the forward-signed dissipation, which amplifies grid-scale noise
    when dt < 0; on real 3 km starts theta reached 323 K and then
    not-a-number within 240 s of the start.
    """
    token = _TIME_REVERSED.set(float(dt) < 0)
    try:
        yield
    finally:
        _TIME_REVERSED.reset(token)


def _with_time_sign(defines: tuple) -> tuple:
    """``defines`` with the backward tier appended inside a backward step."""
    return defines + TIME_REVERSED_TIER if _TIME_REVERSED.get() else defines


def vertical_orders(cfg) -> tuple[int, int]:
    """``(v_sca_adv_order, v_mom_adv_order)`` of ``cfg``, 3 when absent.

    Scalars, theta and w take the first (WRF advect_w keys its vertical
    order on ``v_sca_adv_order``); u and v take the second.  A test
    namespace without the fields runs the ladder every earlier run took.
    """
    return (int(getattr(cfg, "v_sca_adv_order", 3) or 3),
            int(getattr(cfg, "v_mom_adv_order", 3) or 3))



def scalar_horizontal_order(cfg) -> int:
    """Native scalar/w order, retaining the omitted idealized legacy path."""
    order = int(getattr(cfg, "h_sca_adv_order", 5))
    return 5 if order == 2 and getattr(cfg, "_legacy_h_sca", False) else order


def _launch(func: str, q, ru, rv, rw, tend, rdnw, fnm, fnp,
            dx: float, dy: float,
            nz: int, ny: int, nx: int, n_i: int, n_j: int, n_k: int,
            open_x: bool = False, open_y: bool = False,
            msf=None, has_msf=None, msf_shape=None,
            spec: bool = False, vorder: int = 3, weno: bool = False,
            horder: int = 5, theta_offset: bool = False,
            weno_scalar: bool = False) -> None:
    """Common launch path: 3D grid over the target points, i fastest.

    ``open_x``/``open_y`` select the kernels' WRF open-lateral-boundary
    path (degraded near-boundary stencils, loop-bound exclusions, non-cb
    open advective terms; see advection.cu header); the defaults are the
    bitwise-unchanged periodic path.  An open axis needs >= 7 cells so the
    WRF degrade bands cannot overlap.

    ``msf`` is the 2-D map factor at the tendency points (Task 3); when
    ``has_msf`` (default: msf given) the kernel weights the horizontal
    divergence by it on BOTH the periodic and the open/specified paths
    (WRF applies mrdx/mrdy unconditionally; the reference case production path is
    specified + Lambert msf).

    ``fnm``/``fnp`` are the stretched-grid half->full interpolation
    weights consumed by the 2nd-order vertical fallback faces and
    advect_w's horizontal advecting velocities (WRF fzm/fzp).  ``spec``
    is WRF's `specified` logical: no non-cb open terms, and the
    upstream-normal-wind substitution in the boundary-adjacent u/v
    fluxes.  ``vorder`` is WRF's vertical advection order, 3 or 5.
    ``weno_scalar`` compiles WRF's advect_scalar_weno (fifth-order WENO on
    both axes, whatever the configured orders; :data:`WENO_SCALAR_TIER`).
    """
    if vorder not in VERTICAL_ADV_ORDERS:
        raise ValueError(
            f"vorder must be one of {VERTICAL_ADV_ORDERS} (WRF vert_order "
            f"ladders the kernels carry), got {vorder!r}")
    if open_x and nx < FIFTH_ORDER_STENCIL_AXIS:
        raise ValueError(f"open_x advection needs nx >= 7, got {nx}")
    if open_y and ny < FIFTH_ORDER_STENCIL_AXIS:
        raise ValueError(f"open_y advection needs ny >= 7, got {ny}")
    if has_msf is None:
        has_msf = msf is not None
    if msf is None:
        msf = cp.ones(msf_shape, dtype=DTYPE)
    if weno_scalar:
        kern = get_kernel_int_defines("advection", func,
                                      _with_time_sign(WENO_SCALAR_TIER),
                                      (nz, ny, nx))
        vorder = 5  # advect_scalar_weno fixes both stencil ladders to 5.
    elif weno:
        kern = get_kernel_int_defines("advection", func,
                                     _with_time_sign((("GPUWM_WENO_MOM", 1),)),
                                     (nz, ny, nx))
        vorder = 5  # Native advect_weno_* fixes both stencil ladders to 5.
    elif horder != 5:
        if horder not in (0, 2, 3, 4, 6):
            raise ValueError('horder must be 0, 2, 3, 4, 5 or 6')
        defines = ((("GPUWM_NO_HADV", 1),) if horder == 0 else
                   (("GPUWM_HORDER", horder),))
        if theta_offset:
            assert horder == 0 and func == "flux_div_scalar"
            defines += (("GPUWM_THETA_OFFSET", 1),)
        kern = get_kernel_int_defines("advection", func, _with_time_sign(defines),
                                      (nz, ny, nx))
    elif _TIME_REVERSED.get():
        kern = get_kernel_int_defines("advection", func, TIME_REVERSED_TIER,
                                      (nz, ny, nx))
    else:
        kern = get_kernel("advection", func, (nz, ny, nx))
    grid = ((n_i + _TPB - 1) // _TPB, n_j, n_k)
    kern(grid, (_TPB, 1, 1),
         (q, ru, rv, rw, tend, cp.asarray(rdnw, dtype=DTYPE),
          cp.asarray(fnm, dtype=DTYPE), cp.asarray(fnp, dtype=DTYPE), msf,
          DTYPE(1.0 / dx), DTYPE(1.0 / dy),
          np.int32(nz), np.int32(ny), np.int32(nx),
          np.int32(open_x), np.int32(open_y), np.int32(has_msf),
          np.int32(spec), np.int32(vorder)))


def launch_flux_div_scalar(q, ru, rv, rw, tend, coord, dx, dy,
                           open_x=False, open_y=False,
                           msf=None, has_msf=None, spec=False,
                           vorder=3, horder=5, theta_offset=False,
                           weno=False) -> None:
    """Add the flux divergence of scalar ``q`` (mass points) into ``tend``.

    ``msf`` (optional) is the mass-point map factor ``msft (ny, nx)``;
    ``vorder`` is ``cfg.v_sca_adv_order`` (3 or 5).  ``weno`` runs WRF's
    advect_scalar_weno instead (fifth-order WENO fluxes on both axes and
    WRF's boundary ladder; ``vorder``, ``horder`` and ``theta_offset`` do not
    apply), the last RK stage's transport of ``moist_adv_opt`` or
    ``scalar_adv_opt`` 3, and of theta when either is 3 or 4."""
    nz, ny, nx = q.shape
    if weno:
        # advect_scalar_weno fixes fifth order in both directions.
        horder, vorder, theta_offset = 5, 5, False
    if (open_x and open_y and spec and horder == 5 and not theta_offset
            and msf is not None and vorder in VERTICAL_ADV_ORDERS
            and nx >= FIFTH_ORDER_STENCIL_AXIS and ny >= FIFTH_ORDER_STENCIL_AXIS):
        from woof.core import dycore_fast
        if dycore_fast.advection_enabled():
            launch_flux_div_scalar_shfl(
                q, ru, rv, rw, tend, coord, dx, dy, msf=msf,
                has_msf=(msf is not None) if has_msf is None else has_msf,
                vorder=vorder, weno=weno)
            return
    _launch("flux_div_scalar", q, ru, rv, rw, tend, coord.rdnw,
            coord.fnm, coord.fnp, dx, dy,
            nz, ny, nx, nx, ny, nz, open_x, open_y,
            msf, has_msf, (ny, nx), spec, vorder, False, horder, theta_offset,
            weno_scalar=weno)


#: GPUWM_DYCORE_FAST_ADVECTION's tier of the advection unit (kernels/advection.cu).
_RECIPROCAL_TIER = (("GPUWM_ADVECTION_RECIPROCAL", 1),)


def launch_flux_div_scalar_shfl(q, ru, rv, rw, out, coord, dx, dy, *, msf, has_msf,
                                vorder, mode=0, q_base=None, phys=None, fix=None,
                                mu0=None, mu=None, dt_eff=0.0, weno=False) -> None:
    """``flux_div_scalar_shfl`` (GPUWM_DYCORE_FAST_ADVECTION=1 only; dycore_fast).

    Specified lateral boundaries on both axes, fifth-order horizontal.  mode 0
    ADDS the tendency into ``out``; mode 1 WRITES the coupled stage update
    ``(C(mu0) * q_base + dt_eff * (msf * tend + phys + fix)) / C(mu)`` into it.
    ``weno`` compiles the same kernel with WRF's advect_scalar_weno fluxes.
    """
    nz, ny, nx = q.shape
    dummy = q if q_base is None else q_base
    kern = get_kernel_int_defines("advection", "flux_div_scalar_shfl",
                                  _with_time_sign(_RECIPROCAL_TIER + (WENO_SCALAR_TIER if weno else ())))
    kern(((nx + 31) // 32, (ny + 7) // 8, nz), (32, 8, 1),
         (q, ru, rv, rw, out, dummy,
          dummy if phys is None else phys, dummy if fix is None else fix,
          cp.asarray(coord.rdnw, dtype=DTYPE), cp.asarray(coord.fnm, dtype=DTYPE),
          cp.asarray(coord.fnp, dtype=DTYPE), cp.asarray(coord.c1h, dtype=DTYPE),
          cp.asarray(coord.c2h, dtype=DTYPE),
          msf if mu0 is None else mu0, msf if mu is None else mu, msf,
          DTYPE(1.0 / dx), DTYPE(1.0 / dy), DTYPE(dt_eff),
          np.int32(nz), np.int32(ny), np.int32(nx),
          np.int32(has_msf), np.int32(5 if weno else vorder), np.int32(mode),
          np.int32(phys is not None), np.int32(fix is not None)))


def launch_flux_div_u(u, ru, rv, rw, tend, coord, dx, dy,
                      open_x=False, open_y=False,
                      msf=None, has_msf=None, spec=False,
                      vorder=3, weno=False, horder=5) -> None:
    """Add the flux divergence of ``u`` (u-points) into ``tend``.

    ``msf`` (optional) is the u-point map factor ``msfu (ny, nx+1)``;
    ``vorder`` is ``cfg.v_mom_adv_order`` (3 or 5)."""
    nz, ny, nxp1 = u.shape
    nx = nxp1 - 1
    if (not weno and horder == 5 and msf is not None
            and vorder in VERTICAL_ADV_ORDERS
            and not (open_x and nx < FIFTH_ORDER_STENCIL_AXIS)
            and not (open_y and ny < FIFTH_ORDER_STENCIL_AXIS)):
        from woof.core import dycore_fast
        if dycore_fast.advection_enabled():
            kern = get_kernel_int_defines("advection", "flux_div_u",
                                          _with_time_sign(_RECIPROCAL_TIER))
            kern(((nxp1 + 31) // 32, (ny + 7) // 8, nz), (32, 8, 1),
                 (u, ru, rv, rw, tend, cp.asarray(coord.rdnw, dtype=DTYPE),
                  cp.asarray(coord.fnm, dtype=DTYPE), cp.asarray(coord.fnp, dtype=DTYPE), msf,
                  DTYPE(1.0 / dx), DTYPE(1.0 / dy),
                  np.int32(nz), np.int32(ny), np.int32(nx),
                  np.int32(open_x), np.int32(open_y),
                  np.int32((msf is not None) if has_msf is None else has_msf),
                  np.int32(spec), np.int32(vorder)))
            return
    _launch("flux_div_u", u, ru, rv, rw, tend, coord.rdnw,
            coord.fnm, coord.fnp, dx, dy,
            nz, ny, nx, nx + 1, ny, nz, open_x, open_y,
            msf, has_msf, (ny, nx + 1), spec, vorder, weno, horder)


def launch_flux_div_v(v, ru, rv, rw, tend, coord, dx, dy,
                      open_x=False, open_y=False,
                      msf=None, has_msf=None, spec=False,
                      vorder=3, weno=False, horder=5) -> None:
    """Add the flux divergence of ``v`` (v-points) into ``tend``.

    ``msf`` (optional) is the v-point map factor ``msfv (ny+1, nx)``;
    ``vorder`` is ``cfg.v_mom_adv_order`` (3 or 5)."""
    nz, nyp1, nx = v.shape
    ny = nyp1 - 1
    _launch("flux_div_v", v, ru, rv, rw, tend, coord.rdnw,
            coord.fnm, coord.fnp, dx, dy,
            nz, ny, nx, nx, ny + 1, nz, open_x, open_y,
            msf, has_msf, (ny + 1, nx), spec, vorder, weno, horder)


def launch_flux_div_w(w, ru, rv, rw, tend, coord, dx, dy,
                      open_x=False, open_y=False,
                      msf=None, has_msf=None, spec=False,
                      vorder=3, weno=False, horder=5) -> None:
    """Add the flux divergence of ``w`` (interior and top w-points)
    into ``tend``.  Uses ``coord.rdn`` (w-level spacing), not ``rdnw``.

    ``msf`` (optional) is the mass-point map factor ``msft (ny, nx)``;
    ``vorder`` is ``cfg.v_sca_adv_order`` (WRF advect_w keys its vertical
    order on the scalar order), 3 or 5."""
    nzp1, ny, nx = w.shape
    nz = nzp1 - 1
    _launch("flux_div_w", w, ru, rv, rw, tend, coord.rdn,
            coord.fnm, coord.fnp, dx, dy,
            nz, ny, nx, nx, ny, nz + 1, open_x, open_y,
            msf, has_msf, (ny, nx), spec, vorder, weno, horder)


def add_advection_tendencies(state: DomainState, cfg: RunConfig, *, weno=False,
                             scalar_weno=False) -> None:
    """Accumulate advective tendencies into ``ru_t, rv_t, rw_t, rth_t``.

    Phase-1 advection-only path (``dycore.step(acoustic=False)``): builds
    the coupled mass fluxes ``ru = (c1h*<mu>_x + c2h) * u``,
    ``rv = (c1h*<mu>_y + c2h) * v`` in scratch (mu = mub2d + mu' averaged
    to the staggered faces by the shared ``state`` helpers, periodic), then
    launches the four flux-divergence kernels; theta is advected in coupled
    form (flux divergence of mu*theta with q = total theta).

    The eta-directed vertical flux is zero: the historical placeholder
    ``rw = -(mu*w)`` was dimensionally wrong as Omega = mu*d(eta)/dt except
    in its only valid regime w == 0, so Task 5 retired it -- this path now
    *requires* w == 0 (raises otherwise), and the full ``dycore.step`` path
    advects with the diagnosed Omega from ``dycore.stage_fluxes``.
    """
    nz, ny, nx = state.p.shape
    if bool(cp.any(state.w)):
        raise ValueError(
            "add_advection_tendencies (advection-only path) requires "
            "w == 0: its former vertical flux rw = -(mu*w) was only the "
            "eta mass flux Omega for w == 0.  The full dycore.step path "
            "advects with the diagnosed Omega from dycore.stage_fluxes.")
    mu = state.total_mu()                            # (ny, nx) total dry mass
    c1h = state.c1h[:, None, None]
    c2h = state.c2h[:, None, None]

    ru = state.scratch((nz, ny, nx + 1), "adv_ru")
    rv = state.scratch((nz, ny + 1, nx), "adv_rv")
    rw = state.scratch((nz + 1, ny, nx), "adv_rw")

    ru[...] = (c1h * mu_at_u_faces(mu)[None] + c2h) * state.u
    rv[...] = (c1h * mu_at_v_faces(mu)[None] + c2h) * state.v
    if state.has_msf:                                # WRF couple_momentum
        ru /= state.msfu[None]
        rv /= state.msfv[None]
    rw[...] = 0.0                                    # Omega == 0 when w == 0

    vsca, vmom = vertical_orders(cfg)
    theta = (state.prognostic_theta() if getattr(state, "use_theta_m", 0)
             else state.total_theta())
    launch_flux_div_scalar(theta, ru, rv, rw, state.rth_t,
                           state, cfg.dx, cfg.dy,
                           msf=state.msft, has_msf=state.has_msf, vorder=vsca,
                           horder=scalar_horizontal_order(cfg), weno=scalar_weno)
    launch_flux_div_u(state.u, ru, rv, rw, state.ru_t, state, cfg.dx, cfg.dy,
                      msf=state.msfu, has_msf=state.has_msf, vorder=vmom,
                      weno=weno, horder=cfg.h_mom_adv_order)
    launch_flux_div_v(state.v, ru, rv, rw, state.rv_t, state, cfg.dx, cfg.dy,
                      msf=state.msfv, has_msf=state.has_msf, vorder=vmom,
                      weno=weno, horder=cfg.h_mom_adv_order)
    launch_flux_div_w(state.w, ru, rv, rw, state.rw_t, state, cfg.dx, cfg.dy,
                      msf=state.msft, has_msf=state.has_msf, vorder=vsca,
                      weno=weno, horder=scalar_horizontal_order(cfg))


def advect_scalar_rk3_periodic_test(q0, u0: float, dx: float,
                                    t_end: float, cfl: float) -> np.ndarray:
    """1-D uniform-flow RK3 advection driver over the GPU scalar kernel.

    Test harness only: runs ``flux_div_scalar`` with nz = ny = 1 (vertical
    and y fluxes vanish) and constant coupled flux ru = u0, i.e. mu = 1.
    Returns the advected profile after ``t_end`` as a host float32 array.
    """
    q0 = np.asarray(q0)
    nx = q0.size
    q = cp.asarray(q0, dtype=DTYPE).reshape(1, 1, nx)
    ru = cp.full((1, 1, nx + 1), u0, dtype=DTYPE)
    rv = cp.zeros((1, 2, nx), dtype=DTYPE)
    rw = cp.zeros((2, 1, nx), dtype=DTYPE)
    tend = cp.zeros((1, 1, nx), dtype=DTYPE)
    rdnw = np.full(1, -1.0)                          # unused: fz == 0 at nz=1
    kern = get_kernel("advection", "flux_div_scalar")
    grid = ((nx + _TPB - 1) // _TPB, 1, 1)
    args_tail = (cp.asarray(rdnw, dtype=DTYPE),
                 cp.zeros(1, dtype=DTYPE),               # fnm/fnp unused
                 cp.zeros(1, dtype=DTYPE),               # at nz == 1
                 cp.ones((1, nx), dtype=DTYPE),          # msf == 1
                 DTYPE(1.0 / dx),
                 DTYPE(1.0 / dx), np.int32(1), np.int32(1), np.int32(nx),
                 np.int32(0), np.int32(0), np.int32(0),  # periodic path
                 np.int32(0),
                 np.int32(3))                             # vorder: inert at nz=1

    def rhs(qs):
        tend[...] = 0
        kern(grid, (_TPB, 1, 1), (qs, ru, rv, rw, tend) + args_tail)
        return tend

    nsub = max(1, int(np.ceil(t_end / (cfl * dx / abs(u0)))))
    dt = t_end / nsub
    for _ in range(nsub):                            # WRF RK3 (dt/3, dt/2, dt)
        q1 = q + (dt / 3.0) * rhs(q)
        q2 = q + (dt / 2.0) * rhs(q1)
        q = q + dt * rhs(q2)
    return cp.asnumpy(q).ravel()
