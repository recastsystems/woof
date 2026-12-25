"""WOOF-ArWen+: a stage's scalars transported together (``ARWEN_PLUS_SCALARS``; kernels/scalar_pack.cu).

``woof.core.moist.advance_scalars_stage`` steps one species after another, eight to twelve launches each on the last
stage, and every launch reads the mass fluxes again.  Here up to :data:`STAGE_MAX` species share a launch on the first
two stages and :data:`LIMITER_MAX` on the last one, and the limiter forms its face fluxes where it uses them instead of
storing six face arrays a species.  The lateral tendency of every forced species is taken once a step, in a packed frame.

It holds a domain with specified or nested boundaries whose every species takes the ordinary route's fifth-order
advection and, on the last stage, the positive-definite limiter (option 1), WRF's WENO fluxes (3) or the limiter on
WENO fluxes (4), each species by its own option.  Anything else keeps the ordinary route, whole.
With implicit vertical advection the limiter takes the explicit share of the mass flux and the implicit share is then
solved on each updated species in place (``ieva.solve_updated``), as the ordinary route's fused limiter does.
"""
from __future__ import annotations

import threading
import weakref
from pathlib import Path

import numpy as np

from woof.core.state import DTYPE

PART = "ARWEN_PLUS_SCALARS"

#: Species a launch on stages one and two, and on the last stage: the stage's results wait in work arrays the
#: limiter's ordinary route already owns (:data:`WORK`), one a species there, three a species on the last stage.
STAGE_MAX = 6
LIMITER_MAX = 3

#: The work arrays, each at least a volume: the shared tendency, the limiter's scale and low-order divergence, and
#: its six face arrays.
WORK = ("moist_rq_t", "pd_scale", "pd_divlow", "pd_fxl", "pd_fxc", "pd_fyl", "pd_fyc", "pd_fzl", "pd_fzc")

#: Registers a thread may hold.  Left to the compiler, three scalars a launch took 130 and the last pass 1.4 ms on
#: 300 x 300 x 50 (compute capability 12.0), because a core then holds one block of threads; at 64 it takes 0.48 ms.
REGISTERS = 64

_BLOCK = (32, 8, 1)
_LINE = 256
_UNITS: dict = {}
_LOCK = threading.Lock()
_SPECIES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def work_slots(options) -> tuple:
    """The work arrays a domain's stages take, for the ``*_adv_opt`` values of its scalars: a stage's results alone
    where every one is 3 (WENO without a limiter), else :data:`WORK`."""
    return WORK[:STAGE_MAX] if set(options) == {3} else WORK


def unit_source() -> str:
    from woof.core.dycore_fast import fast_div_source
    from woof.core.kernels import module_source
    here = Path(__file__).with_name("kernels")
    return "\n".join((fast_div_source(module_source("pd_advection")),
                      (here / "lbc_state.cu").read_text(encoding="utf-8"),
                      (here / "scalar_pack.cu").read_text(encoding="utf-8")))


def _kernel(name: str, count: int, weno: bool = False):
    """``name`` of the unit compiled for ``count`` scalars a launch; ``weno`` with WRF's WENO fluxes for the last
    stage of options 3 and 4 (woof.core.advection.WENO_SCALAR_TIER)."""
    import cupy as cp    # here, so that a host without CuPy can read unit_source
    key = (int(cp.cuda.Device().id), count, bool(weno))
    module = _UNITS.get(key)
    if module is None:
        with _LOCK:
            module = _UNITS.get(key)
            if module is None:
                from woof.core.advection import WENO_SCALAR_TIER
                from woof.core.dycore_fast import FAST_UNIT_OPTIONS
                from woof.core.kernels import _load_module_preserving_subnormals
                tier = tuple(f"-D{define}={value}" for define, value in WENO_SCALAR_TIER) if weno else ()
                module = _UNITS[key] = _load_module_preserving_subnormals(
                    f"scalar_pack[{count}{',weno' if weno else ''}]", unit_source(),
                    FAST_UNIT_OPTIONS + (f"-DPACK_N={count}", f"-maxrregcount={REGISTERS}") + tier)
    return module.get_function(name)


def warm_units(device: int, options=(1,)) -> list:
    """The unit at every scalar count a launch carries (1 to :data:`STAGE_MAX`), compiled on ``device``: the
    pre-warm's route to this chained unit (woof/kernel_prewarm.py ``_DEVICE_LOADERS``).  ``options`` are the
    ``*_adv_opt`` values the run's scalars take: 3 and 4 add the WENO unit at the counts their last stage launches."""
    import cupy as cp
    with cp.cuda.Device(device):
        units = [_kernel("scalar_pack_apply", count) for count in range(1, STAGE_MAX + 1)]
        most = STAGE_MAX if 3 in options else LIMITER_MAX if 4 in options else 0
        return units + [_kernel("scalar_pack_apply", count, True) for count in range(1, most + 1)]


def _batches(rows: list, most: int) -> list:
    """``rows`` in as few parts of at most ``most`` as it takes, the parts' sizes within one of each other."""
    parts = -(-len(rows) // most)
    size, longer = divmod(len(rows), parts)
    out, at = [], 0
    for part in range(parts):
        n = size + (part < longer)
        out.append(rows[at:at + n])
        at += n
    return out


def _by_value(*columns):
    """A struct of pointers passed by value, as a one-element host array (CuPy bounds scalar arguments to 16 bytes)."""
    words = np.concatenate([np.asarray(column, dtype=np.uint64).reshape(-1) for column in columns])
    return words.view(np.dtype(("V", words.nbytes)))


def _ptr(array) -> int:
    return 0 if array is None else array.data.ptr


#: The last stages the packed launches carry: positive definite, WENO, positive-definite WENO.
OPTIONS = frozenset((1, 3, 4))


def _species(state, cfg):
    """``(name, clamp, option)`` of every scalar the stage moves, or None when one of them has another last stage."""
    options = (cfg.moist_adv_opt, cfg.scalar_adv_opt, cfg.tracer_adv_opt, cfg.tracer_opt, cfg.madwrf_opt)
    known = _SPECIES.get(state)
    if known is None or known[0] != options:
        known = _SPECIES[state] = (options, _find_species(state, cfg))
    return known[1]


def _find_species(state, cfg):
    from woof.core import moist
    from woof.core.dyn_lightning import DYN_LIGHTNING_SCALARS
    out = []
    for name in moist.moist_species(state):
        option = moist.transport_option(state, cfg, name)
        if option not in OPTIONS:
            return None
        out.append((name, name not in moist.TR17_NAMES and name not in DYN_LIGHTNING_SCALARS, option))
    from woof.core.arwen_plus import SCALAR_FRAMES
    return out if len(out) <= SCALAR_FRAMES else None


def holds(state, cfg) -> bool:
    """Whether this domain's scalars take the packed launches, on every stage of a step."""
    from woof.core import arwen_plus, ieva, moist
    from woof.core.advection import (FIFTH_ORDER_STENCIL_AXIS, VERTICAL_ADV_ORDERS, integrating_backward,
                                      scalar_horizontal_order, vertical_orders)
    if not arwen_plus.on(PART, cfg) or moist.WRF_EXACT:
        return False
    nz, ny, nx = state.p.shape
    return ((cfg.specified or cfg.nested) and scalar_horizontal_order(cfg) == 5
            and vertical_orders(cfg)[0] in VERTICAL_ADV_ORDERS and min(ny, nx) >= FIFTH_ORDER_STENCIL_AXIS
            and cfg.cu_physics != 16 and not integrating_backward() and float(getattr(cfg, "dt", 0.0)) >= 0
            and getattr(state, "etanew_restart_state", None) is None
            and not getattr(state, "stock_pd_vertical", False)
            and bool(_species(state, cfg))
            # The column solve on an updated scalar ends in the floor at zero, and needs the default's rows.  It takes the
            # sources with it, folded as they are into the time-t scalar with 1 and 4; with 3 WRF adds them, and floors,
            # after the solve.
            and (not ieva.enabled(cfg) or (ieva.flux_form() and not ieva.legacy(cfg)
                                           and all(clamp and option != 3 for _, clamp, option in _species(state, cfg)))))


def _lateral(state, cfg, names, take: bool):
    """The packed lateral tendency of each forced species, ``{name: array}``, its frame, and the species whose
    boundary the table gives (they take no flow-dependent boundary); taken from the time-t state on the first stage
    and kept for the step, as WRF keeps ``moist_tend`` and ``scalar_tend``."""
    from woof.boundary_fields import HELD_BOUNDARY_FIELDS, potential_external_scalar_fields
    from woof.core.moist import TRACER_NAMES
    from woof.ingest import lateral_bc as lbc
    if state.lateral_boundaries is None:
        return {}, (0, 0), ()
    interval, dtbc, dt, spec_exp = lbc._active_device_interval(state, cfg)
    if cfg.nested:
        forced, held = [name for name in names if name in interval.fields], frozenset()
    else:
        held = frozenset(name for name in potential_external_scalar_fields(cfg) if name in interval.fields)
        forced = [name for name in names if name in interval.fields and (
            name in held or (name in lbc.COUPLED_SCALAR_STATE_FIELDS and name not in TRACER_NAMES
                             and name not in HELD_BOUNDARY_FIELDS))]
    if not forced:
        return {}, (0, 0), ()
    nz, ny, nx = state.p.shape
    rings = max(cfg.spec_zone, cfg.relax_zone)
    sides = lbc._relax_side_mask(state.lateral_boundaries)
    if take:
        lbc._validate_relaxation_window(ny, nx, rings, sides, "scalar specified/relaxation")
    rings = lbc._frame_rings(ny, nx, rings)
    frame = lbc._perimeter_count(ny, nx, rings)
    from woof.core.arwen_plus import SCALAR_FRAMES
    room = state.scratch((SCALAR_FRAMES, nz, frame), "arwen_plus_scalar_frame")
    out = {name: room[n] for n, name in enumerate(forced)}
    if not take:
        return out, (rings, frame), forced
    width = interval.fields[forced[0]].west.value.shape[-1]
    fcx, gcx = lbc._resident_weights(state, width, cfg.spec_zone, cfg.relax_zone, dt, spec_exp,
                                     wrf_real=bool(cfg.nested), timescale_s=lbc.relax_timescale_seconds(cfg))
    for part in _batches(forced, STAGE_MAX):
        tables, sources, masses = [], [], []
        for name in part:
            boundary = interval.fields[name]
            for side in (boundary.west, boundary.east, boundary.south, boundary.north):
                tables += [side.value.data.ptr, side.tendency.data.ptr]
            # A species held from the first stage relaxes to the live pair, the others to the time-t one
            # (lateral_bc.apply_state_scalar_lateral_boundary's two callers).
            live = name in held
            source = lbc.specified_vapor_source(state, cfg, name) if live else getattr(state, name + "0")
            sources.append(_ptr(getattr(state, name) if source is None else source))
            masses.append(_ptr(state.mup if source is None else state.mup0))
        _kernel("scalar_pack_frame", len(part))(
            ((nz * frame + _LINE - 1) // _LINE,), (_LINE,),
            (_by_value(tables, sources, masses, [_ptr(out[name]) for name in part]),
             state.mub2d, state.c1h, state.c2h, fcx, gcx, np.float32(dtbc), np.int32(width),
             np.int32(cfg.spec_zone), np.int32(cfg.relax_zone), np.int32(rings),
             np.int32(nz), np.int32(ny), np.int32(nx), np.int32(frame), np.int32(sides)))
    return out, (rings, frame), forced


def advance(state, cfg, ru, rv, ww, mu0, mu, dt_eff, *, final: bool, first: bool, physics_tendencies,
            fixed_tendencies, export: bool, implicit=None):
    """One stage of every scalar; returns the species the boundary table gives (their edge rows are done).
    ``implicit`` is the last stage's split of ``ww`` into its explicit and implicit shares, None without one."""
    if implicit is not None:
        ww = implicit[0]
    from woof.core.advection import vertical_orders
    shape = nz, ny, nx = state.p.shape
    species = _species(state, cfg)
    lateral, (rings, frame), forced = _lateral(state, cfg, [name for name, _, _ in species], first)
    room = [state.scratch(_shape(slot, shape), slot)
            for slot in (work_slots({option for _, _, option in species}) if final or not first else ())]
    volume = nz * ny * nx
    sizes = (np.int32(nz), np.int32(ny), np.int32(nx))
    grid = ((nx + 31) // 32, (ny + 7) // 8, nz)
    line = ((volume + _LINE - 1) // _LINE,)
    dt_eff, vorder = DTYPE(dt_eff), vertical_orders(cfg)[0]
    dx_inv, dy_inv = DTYPE(1.0 / cfg.dx), DTYPE(1.0 / cfg.dy)
    has_msf, spec_zone = np.int32(state.has_msf), np.int32(cfg.spec_zone)
    rows = [(getattr(state, name), getattr(state, name + "0"),
             physics_tendencies.scalar_for(name) if physics_tendencies is not None else None,
             fixed_tendencies.get(name) if fixed_tendencies is not None else None,
             lateral.get(name), clamp, option) for name, clamp, option in species]
    rate = getattr(state, "rqvften", None) if export and not final else None
    launches = [] if final else [(0, part) for part in _batches(rows, STAGE_MAX)]
    # The last stage launches each option's species on their own: 3 is one more unlimited stage, on WENO fluxes and
    # with the floor at zero; 1 and 4 fold their sources into the time-t scalar and limit.
    for option in sorted({row[6] for row in rows}) if final else ():
        own = [row for row in rows if row[6] == option]
        launches += [(option, part) for part in _batches(own, STAGE_MAX if option == 3 else LIMITER_MAX)]
    for option, part in launches:
        n, weno, limited = len(part), option in (3, 4), option in (1, 4)
        live, start = [_ptr(row[0]) for row in part], [_ptr(row[1]) for row in part]
        sources = [[_ptr(row[column]) for row in part] for column in (2, 3, 4)]
        nothing, clamps = [0] * n, [int(row[5]) for row in part]
        if not limited:
            # On the first stage the live scalar is still the time-t one, so its copy is the stencil and the result
            # goes straight into the state.
            out = live if first else [_ptr(array) for array in room[:n]]
            _kernel("scalar_pack_stage", n, weno)(
                grid, _BLOCK,
                (_by_value(start if first else live, start, *sources, out, nothing, clamps), ru, rv, ww,
                 state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h, mu0, mu, state.msft,
                 np.uint64(_ptr(rate)), dx_inv, dy_inv, dt_eff) + sizes
                + (has_msf, np.int32(5 if weno else vorder), spec_zone, np.int32(rings), np.int32(frame)))
            rate = None
        else:
            out, scale, folded = ([_ptr(array) for array in room[at:at + n]] for at in (0, 3, 6))
            _kernel("scalar_pack_fold", n, weno)(
                grid, _BLOCK,
                (_by_value(live, start, *sources, folded, nothing, clamps), state.c1h, state.c2h, mu0, dt_eff)
                + sizes + (np.int32(rings), np.int32(frame)))
            arguments = (
                _by_value(live, folded, nothing, nothing, nothing, out, scale, clamps), ru, rv, ww, mu0, mu,
                state.c1h, state.c2h, state.rdnw, state.fnm, state.fnp, state.msft,
                DTYPE(cfg.dx), DTYPE(cfg.dy), dx_inv, dy_inv, dt_eff) + sizes + (
                # advect_scalar_wenopd: fifth order, and the upwind low-order flux on every vertical face
                has_msf, np.int32(5 if weno else vorder), np.int32(vorder == 5 and not weno), spec_zone)
            _kernel("scalar_pack_scale", n, weno)(grid, _BLOCK, arguments)
            _kernel("scalar_pack_apply", n, weno)(grid, _BLOCK, arguments)
        if final or not first:
            _kernel("scalar_pack_copy", n, weno)(
                line, (_LINE,), (_by_value(out, nothing, nothing, nothing, nothing, live, nothing, clamps),
                                 np.int32(volume)))
        if implicit is not None:
            from woof.core import ieva
            for row in part:
                ieva.solve_updated(state, row[0], implicit[1], mu, dt_eff, ring=cfg.spec_zone)
    return forced


def _shape(slot: str, shape) -> tuple:
    """The shape the ordinary route gives a work slot (woof.core.moist)."""
    nz, ny, nx = shape
    return {"pd_fxl": (nz, ny, nx + 1), "pd_fxc": (nz, ny, nx + 1), "pd_fyl": (nz, ny + 1, nx),
            "pd_fyc": (nz, ny + 1, nx), "pd_fzl": (nz + 1, ny, nx), "pd_fzc": (nz + 1, ny, nx)}.get(slot, shape)
