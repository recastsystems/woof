"""``GPUWM_OPEN_PD_FCT=1``: flux-corrected positive-definite transport over the open edges too.

EXPERIMENTAL, opt-in, off by default.  It applies to the last RK stage of the positive-definite
moisture, scalar and tracer species (``moist_adv_opt`` / ``scalar_adv_opt`` / ``tracer_adv_opt`` = 1)
on a radiative-open domain (``open_x`` / ``open_y`` without specified or nested boundaries).

The default there is WRF's ``advect_scalar_pd`` with its own open-edge terms
(:func:`woof.core.moist.add_open_pd_boundary_terms`).  WRF leaves the edge cells out of the limiter
and gives them an advective-form inflow term that the first interior cell never sees, so a scalar is
not conserved across that face and an edge cell can undershoot zero, which the update's floor then
fills.  With the switch on every face carries one flux that both its cells use, and every cell, the
edge cells included, pays only what it holds (kernels/open_pd_fct.cu): the species' total changes by
the flux through the open edges and nothing is floored unless a folded source was itself negative.

It changes the forecast everywhere an open domain limits a scalar.  Not read by specified, nested or
periodic domains, by a run with ``moist_adv_opt``, ``scalar_adv_opt`` or ``tracer_adv_opt`` 2, 3 or 4
(those take WRF's own open-edge terms), by the TKE or chemistry rows, by a species without the final floor (``tr17``, the
lightning scalars), by an implicit vertical advection stage, or for the vapour under
``cu_physics = 16`` (its closure reads the tendency this route never forms).  Strict numerics and the
member-batched executor refuse it by name.
"""
from __future__ import annotations

import threading
from pathlib import Path

ENV = "GPUWM_OPEN_PD_FCT"

#: The unit: the pd_advection unit followed by kernels/open_pd_fct.cu.
UNIT = "open_pd_fct"

_TPB = 128
_MODULES: dict[tuple[int, int], object] = {}
_LOCK = threading.Lock()


def requested() -> bool:
    """``GPUWM_OPEN_PD_FCT`` set truthy, without the refusal (the scratch registry plans its slot)."""
    from woof.core import regional_speed
    return regional_speed.requested_by(ENV) == ENV


def enabled() -> bool:
    """:func:`requested`, refused under strict numerics: strict runs WRF's own open-edge limiter."""
    if not requested():
        return False
    from woof.core import regional_speed
    regional_speed.refuse_under_wrf_exact(f"{ENV}=1")
    from woof import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{ENV}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    return True


def open_domain(cfg) -> bool:
    """A radiative-open domain: the only one this route covers."""
    return bool((cfg.open_x or cfg.open_y) and not (cfg.specified or cfg.nested))


def unit_source(*, time_reversed: bool = False) -> str:
    """The route's source; ``time_reversed``: on the pd_advection unit's backward tier (WRF's
    sign(1,time_step) on the flux dissipation), for a step with dt < 0."""
    from woof.core.kernels import module_source
    here = Path(__file__).resolve().parent / "kernels" / "open_pd_fct.cu"
    base = module_source("pd_advection")
    if time_reversed:
        from woof.core.advection import TIME_REVERSED_TIER
        from woof.core.kernels import time_reversed_upwind
        base = time_reversed_upwind("pd_advection", base, TIME_REVERSED_TIER)
    return base + "\n" + here.read_text(encoding="utf-8")


def _kernel(func: str, horder: int):
    import cupy as cp
    from woof.core.advection import integrating_backward
    reversed_ = integrating_backward()
    key = (int(cp.cuda.Device().id), int(horder), reversed_)
    module = _MODULES.get(key)
    if module is None:
        with _LOCK:
            module = _MODULES.get(key)
            if module is None:
                from woof.core.dycore_fast import FAST_UNIT_OPTIONS
                from woof.core.kernels import _load_module_preserving_subnormals
                source = (f"#define GPUWM_HORDER {int(horder)}\n"
                          + unit_source(time_reversed=reversed_))
                module = _load_module_preserving_subnormals(UNIT, source, FAST_UNIT_OPTIONS)
                _MODULES[key] = module
    return module.get_function(func)


def advance(state, cfg, name, q, q0, ru, rv, ww, mu0, mu, dt, bufs, *, horder: int, vorder: int,
            clamp: bool = True) -> bool:
    """Write species ``name``'s final-stage value to ``q`` from ``q0`` (held sources folded).

    Returns False, having done nothing, where the route does not apply.  ``moist_rq_t`` and
    ``pd_scale`` hold the two limiter shares meanwhile."""
    if not open_domain(cfg) or (name == "qv" and cfg.cu_physics == 16):
        return False
    import cupy as cp
    import numpy as np
    nz, ny, nx = q.shape
    i32, f32 = np.int32, np.float32
    tail = (i32(cfg.open_x), i32(cfg.open_y))
    _kernel("open_pd_fluxes", horder)(
        ((nx + _TPB) // _TPB, ny + 1, nz + 1), (_TPB, 1, 1),
        (q, q0, ru, rv, ww, state.fnm, state.fnp, *bufs,
         i32(nz), i32(ny), i32(nx), *tail, i32(vorder)))
    alpha = state.scratch((nz, ny, nx), "moist_rq_t")
    beta = state.scratch((nz, ny, nx), "pd_scale")
    args = (q0, cp.ascontiguousarray(mu0), cp.ascontiguousarray(mu), state.c1h, state.c2h, state.rdnw,
            state.msft, *bufs, alpha, beta, q, f32(1.0 / cfg.dx), f32(1.0 / cfg.dy), f32(dt),
            i32(nz), i32(ny), i32(nx), i32(state.has_msf), *tail, i32(clamp))
    apply = _kernel("open_pd_apply", horder)
    for stage in range(3):
        apply(((nx + _TPB - 1) // _TPB, ny, nz), (_TPB, 1, 1), args + (i32(stage),))
    return True
