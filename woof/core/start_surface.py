"""The surface layer of a run's first history frame: UST, HFX, QFX and LH before any scheme has run.

The frame at the start is written before the first step. A cold start holds no friction velocity (one placeholder value
in every column) and no heat or moisture flux there, so whatever is made from them is made from nothing.

THE BREAKAGE THIS PREVENTS (23 Dec 2026, ten 3 km members): the 10 m gust of the start hour was 1.04 times the 10 m
wind and 1.7 times it one hour later, on the single run's map, in the GRIB2 file and in the ensemble alike, and looked
like a wind that suddenly rose.

The four rows of that one frame are the revised MM5 surface layer (:func:`woof.core.sfclay.sfclay`, option 1) between
the start's own ground and its lowest layer, called until the friction velocity stands. Only the frame gets them: the
model's own fields are read and never written, so the forecast keeps every bit. A WRF-exact run writes the placeholders
WRF writes. A start that brings its own friction velocity, and every frame after the first surface call, is left alone.
"""
from __future__ import annotations

import numpy as np

from woof.certify.kernel_manifest import record_module
from woof.core import constants as c

ROWS = ("UST", "HFX", "QFX", "LH")
#: What the frame gives, lowest level(s) only, and what the driver's own surface fields give.
FRAME = ("U", "V", "T", "QVAPOR", "PH", "PHB")
CARRIERS = ("tsk", "znt", "mavail", "xland", "lakemask", "pblh")
#: WRF averages the new friction velocity with the old one, so each call halves what is left of the first guess.
CALLS = 8
#: Columns handled at once: the surface layer holds some forty planes, and a card can be nearly full at its first frame.
COLUMNS = 1 << 18
#: The lowest layer as the surface layer reads it, and the neutral log law as its first guess.
SOURCE = """
extern "C" __global__ void start_surface_air(
    const float *u, const float *v, const float *theta, const float *vapor, const float *p, const float *pb,
    const float *ph0, const float *phb0, const float *ph1, const float *phb1, const float *znt,
    float *uc, float *vc, float *t, float *qv, float *full, float *dz, float *psfc, float *ust,
    int nx, long long cells, int row, int split, float du, float dv, float g, float p0, float rcp, float rd) {
    long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= cells) return;
    long long c = n + (long long)row * nx, j = c / nx;
    float a = 0.5f * (u[c + j] + u[c + j + 1]) + du, b = 0.5f * (v[c] + v[c + nx]) + dv;
    float pr = split ? p[c] + pb[c] : p[c], q = vapor[c];
    float depth = ((ph1[c] - ph0[c]) + (phb1[c] - phb0[c])) / g;
    float temp = (theta[c] + 300.0f) * powf(pr / p0, rcp);
    float rho = pr / (rd * temp * (1.0f + 0.608f * q));
    uc[n] = a; vc[n] = b; t[n] = temp; qv[n] = q; full[n] = pr; dz[n] = depth;
    psfc[n] = pr + 0.5f * g * rho * depth;
    ust[n] = 0.4f * fmaxf(sqrtf(a * a + b * b), 0.1f) / logf(fmaxf(0.5f * depth / znt[n], 2.0f));
}
"""
#: No contraction, as in the gust kernel.
OPTIONS = ("--std=c++17", "--fmad=false")
CONSTANTS = tuple(np.float32(value) for value in (c.G, c.P0, c.RCP, c.RD))
_KERNELS = {}


def _kernel(cp):
    device = int(cp.cuda.runtime.getDevice())
    if device not in _KERNELS:
        module = cp.RawModule(code=SOURCE, options=OPTIONS)
        _KERNELS[device] = module.get_function("start_surface_air")
        record_module("woof.core.start_surface", source=SOURCE, options=OPTIONS, module=module)
    return _KERNELS[device]


def due(physics) -> bool:
    """Whether this driver's surface layer still holds its start values, so that the frame's rows are to be made here."""
    from woof.wrf_exact import ENABLED
    if ENABLED or physics is None:
        return False
    cfg = config(physics)
    if (getattr(physics, "call_counts", None) or {}).get("sfclay", 0) or not _has_surface_layer(cfg):
        return False
    fields = getattr(physics, "fields", None) or {}
    return all(name in fields for name in ("ust", "hfx", *CARRIERS)) and at_start_values(fields["ust"], fields["hfx"])


def config(physics):
    return getattr(physics, "refl_config", None) or getattr(physics, "start_surface_config", None)


def _has_surface_layer(cfg) -> bool:
    """A surface layer that finds its own friction velocity: none is selected, or one that is given it, has no start value
    to replace."""
    if cfg is None or not int(getattr(cfg, "sf_sfclay_physics", 0)):
        return False
    from woof.core.physics_inventory import PHYSICS_SLOT_DISPATCH
    return PHYSICS_SLOT_DISPATCH["sf_sfclay_physics"].get(int(cfg.sf_sfclay_physics)) != "_run_ideal_scm_sfclay"


def at_start_values(ust, hfx) -> bool:
    """One friction velocity in every column and no heat flux anywhere: the words a cold start allocates."""
    return bool(ust.max() == ust.min()) and not bool((hfx != 0).any())


def rows(frame, carriers, cfg, *, pressure=None, spacing=None, shift=(0.0, 0.0)) -> dict:
    """``{UST, HFX, QFX, LH}`` (ny, nx), float32 on the card, from one frame's lowest layer.

    ``frame``: the history rows :data:`FRAME` (host or card arrays; U and V staggered, PHB one value per level or a
    volume) and P and PB, unless ``pressure`` gives the full pressure. ``carriers``: the driver's surface fields
    :data:`CARRIERS`. ``spacing``: the cell width in m, or a plane of it. ``shift``: a moving domain's velocity when U
    and V are relative to it.
    """
    import cupy as cp
    from woof.core.sfclay import sfclay

    def plane(value, k=0):
        level = value[k]
        return cp.full(shape, level, dtype=cp.float32) if np.ndim(level) == 0 else cp.ascontiguousarray(
            cp.asarray(level, dtype=cp.float32))

    shape = tuple(int(n) for n in np.shape(frame["T"])[-2:])
    air = [plane(frame["U"]), plane(frame["V"]), plane(frame["T"]),
           plane(frame["QVAPOR"]) if frame.get("QVAPOR") is not None else cp.zeros(shape, dtype=cp.float32),
           plane(frame["P"] if pressure is None else pressure)]
    air += [plane(frame["PB"]) if pressure is None else air[-1], plane(frame["PH"]), plane(frame["PHB"]),
            plane(frame["PH"], 1), plane(frame["PHB"], 1)]
    ground = {name: cp.asarray(carriers[name], dtype=cp.float32) for name in CARRIERS}
    varies = spacing is not None and np.ndim(spacing) == 2
    out = {name: cp.empty(shape, dtype=cp.float32) for name in ROWS}
    step = max(1, COLUMNS // shape[1])
    for top in range(0, shape[0], step):
        part = slice(top, min(top + step, shape[0]))
        here = {name: cp.ascontiguousarray(value[part]) for name, value in ground.items()}
        u, v, t, qv, p, dz, psfc, ust = (cp.empty((part.stop - top, shape[1]), dtype=cp.float32) for _ in range(8))
        _kernel(cp)(((t.size + 255) // 256,), (256,),
                    (*air, here["znt"], u, v, t, qv, p, dz, psfc, ust, np.int32(shape[1]), np.int64(t.size), np.int32(top),
                     np.int32(pressure is None), np.float32(shift[0]), np.float32(shift[1]), *CONSTANTS))
        state = dict(ust=ust)
        for _ in range(CALLS):
            result = sfclay(u, v, t, qv, p, dz, psfc, here["tsk"], state.pop("znt", here["znt"]), here["pblh"],
                            here["mavail"], here["xland"], option=1, lakemask=here["lakemask"],
                            dx=float(cfg.dx if spacing is None or varies else spacing),
                            dx_field=cp.ascontiguousarray(cp.asarray(spacing, dtype=cp.float32)[part]) if varies else None,
                            isfflx=bool(cfg.isfflx), **state)
            state = {name: getattr(result, name) for name in ("znt", "ust", "mol", "zol", "hfx", "qfx")}
        for name in ROWS:
            out[name][part] = getattr(result, name.lower())
    return out


def fill(frame, state) -> dict:
    """A resident domain's frame with its start rows (:func:`rows`) when they are :func:`due`; else the frame as it is."""
    physics = getattr(state, "physics", None)
    if not due(physics) or not all(name in frame for name in (*FRAME, *ROWS, "P", "PB")):
        return frame
    cfg = config(physics)
    spacing = getattr(physics, "cell_spacing", None)
    made = rows(frame, physics.fields, cfg, spacing=spacing(cfg) if callable(spacing) else None)
    host = isinstance(frame["UST"], np.ndarray)
    frame.update({name: value.get() if host else value for name, value in made.items()})
    return frame


def fill_streamed(frame, member, cfg) -> dict:
    """The same for a domain stepped in tiles, whose frame is host arrays. ``member(key)`` reads one store member."""
    from woof.wrf_exact import ENABLED
    if (ENABLED or not _has_surface_layer(cfg) or not all(name in frame for name in (*FRAME, *ROWS, "P", "PB"))
            or not at_start_values(frame["UST"], frame["HFX"])):
        return frame
    made = rows(frame, {name: member("fields/" + name) for name in CARRIERS}, cfg)
    return {**frame, **{name: value.get() for name, value in made.items()}}
