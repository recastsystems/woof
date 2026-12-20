"""CUDA 10 m wind gust for ensemble members: the single-run map's gust, cell for cell.

The formula is ``rustwx_calc::surface::gust_10m``, the one the renderer draws ``10m_wind_gusts`` with
(rw-wrfbatch ``push_gust_10m``): gust = w10 + (w_top - w10) * (1 - min(0.5, PBLH / 2000 m)), never below w10, where
w_top is the wind speed on the first mass level whose height above ground is at or above PBLH (the top level when
none is). Its inputs are taken as wrf-core takes them from the member's history frame, in float64: height above
ground = 0.5 * ((PH + PHB)[k] + (PH + PHB)[k + 1]) / 9.80665 - HGT; the mass-point wind from U and V averaged
across their staggered faces; w10 = sqrt(U10^2 + V10^2). Every operation is an IEEE round-to-nearest intrinsic and
no multiply-add is fused (--fmad=false), so a plane equals the renderer's to the float32 cast.

Opt-in (HeadlineDiagnosticCollector(gust=True)): with it off nothing here is compiled, allocated or run.

The column is walked one mass level at a time, so a streamed member's host frame is uploaded a level plane at a
time (never a 3-D volume) and the walk stops at the level where every column has found its boundary-layer top.
"""
from __future__ import annotations
import numpy as np
from woof.certify.kernel_manifest import record_module

#: g in wrf-core's height (wrf-core file.rs ``G``), not the model's constant.
GRAVITY = 9.80665
KERNEL_OPTIONS = ("--std=c++17", "--fmad=false")
FIELD = "gust"
#: The member frame rows the gust is made from.
INPUTS = ("U", "V", "PH", "PHB", "HGT", "PBLH", "U10", "V10")

SOURCE = r'''
// One mass level k of every column. status: 0 = still below its boundary-layer top, 1 = decided.
extern "C" __global__ void member_gust_level(
    const float *u, const float *v, const float *ph_lo, const float *phb_lo, const float *ph_hi, const float *phb_hi,
    const float *hgt, const float *pblh, const float *u10, const float *v10,
    float *gust, int *status, unsigned int *remaining, int ny, int nx, int k, int nz) {
    long long cell = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= (long long)ny * nx) return;
    const float missing = __int_as_float(0x7fc00000);
    if (k > 0 && status[cell]) return;
    long long j = cell / nx, i = cell - j * nx;
    double zpbl = (double)pblh[cell];
    double a = (double)u10[cell], b = (double)v10[cell];
    double wind10 = __dsqrt_rn(__dadd_rn(__dmul_rn(a, a), __dmul_rn(b, b)));
    if (k == 0) {
        status[cell] = 0;
        if (!isfinite(zpbl) || !isfinite(wind10)) { gust[cell] = missing; status[cell] = 1; return; }
    }
    if (k + 1 < nz) {
        double below = __dadd_rn((double)ph_lo[cell], (double)phb_lo[cell]);
        double above = __dadd_rn((double)ph_hi[cell], (double)phb_hi[cell]);
        double agl = __dsub_rn(__ddiv_rn(__dmul_rn(0.5, __dadd_rn(below, above)), 9.80665), (double)hgt[cell]);
        if (agl < zpbl) { atomicAdd(remaining, 1u); return; }   // a NaN height ends the walk here, as in Rust
    }
    double ua = __dmul_rn(0.5, __dadd_rn((double)u[j * (nx + 1) + i], (double)u[j * (nx + 1) + i + 1]));
    double va = __dmul_rn(0.5, __dadd_rn((double)v[j * nx + i], (double)v[(j + 1) * nx + i]));
    double top = __dsqrt_rn(__dadd_rn(__dmul_rn(ua, ua), __dmul_rn(va, va)));
    status[cell] = 1;
    if (!isfinite(top)) { gust[cell] = missing; return; }
    double damp = __dsub_rn(1.0, fmin(__ddiv_rn(fmax(zpbl, 0.0), 2000.0), 0.5));
    gust[cell] = __double2float_rn(fmax(__dadd_rn(wind10, __dmul_rn(__dsub_rn(top, wind10), damp)), wind10));
}
'''
_KERNELS = {}


def memory_plan(shape):
    """The per-device, per-grid planes one member frame's gust needs (level planes, never a volume)."""
    from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
    ny, nx = (int(n) for n in shape)
    specs = [BatchArraySpec("gust:u", (ny, nx + 1), "shared"), BatchArraySpec("gust:v", (ny + 1, nx), "shared")]
    specs += [BatchArraySpec(f"gust:{name}", (ny, nx), "shared")
              for name in ("ph_0", "phb_0", "ph_1", "phb_1", "hgt", "pblh", "u10", "v10", "out")]
    specs += [BatchArraySpec("gust:status", (ny, nx), "shared", "int32"),
              BatchArraySpec("gust:remaining", (1,), "shared", "uint32")]
    return BatchMemoryPlan(tuple(specs), reserved_bytes=0)


def _kernel(xp):
    device = int(xp.cuda.runtime.getDevice())
    if device not in _KERNELS:
        module = xp.RawModule(code=SOURCE, options=KERNEL_OPTIONS)
        _KERNELS[device] = module.get_function("member_gust_level")
        record_module("woof.ensemble.gust", source=SOURCE, options=KERNEL_OPTIONS, module=module)
    return _KERNELS[device]


def member_inputs(*, state, fields, streamed):
    """The frame rows the gust reads, by history name, or None when the member does not carry them all.

    A streamed member's frame holds every row. A resident member's U, V, PH, PHB and HGT are its state's (as
    io.wrfout._device_state_frame writes them, a moving domain's winds made ground-relative); PBLH, U10 and V10 its
    physics output.
    """
    if streamed:
        inputs = {name: fields.get(name) for name in INPUTS}
        shift = (0.0, 0.0)
    else:
        inputs = {name: fields.get(name) for name in ("PBLH", "U10", "V10")}
        inputs.update(U=getattr(state, "u", None), V=getattr(state, "v", None), PH=getattr(state, "php", None),
                      PHB=getattr(state, "phb", None), HGT=getattr(state, "ht", None))
        shift = tuple(getattr(state, "_moving_frame_velocity", None) or (0.0, 0.0))
    if any(value is None for value in inputs.values()):
        return None
    return inputs, shift


def diagnose(inputs, *, workspace, array_module, shift=(0.0, 0.0)):
    """Fill ``workspace['gust:out']`` with the member's 10 m gust (m/s, float32; NaN where it cannot be said).

    ``inputs``: U (nz, ny, nx + 1), V (nz, ny + 1, nx), PH and PHB (nz + 1, ny, nx; PHB may be one value per level),
    HGT, PBLH, U10, V10 (ny, nx); host or device arrays. ``shift``: a moving domain's (umove, vmove), added to U and V
    as the history writer adds them. Returns the output plane.
    """
    xp = array_module
    out = workspace["gust:out"]
    ny, nx = (int(n) for n in out.shape)
    u, v, ph, phb = (inputs[name] for name in ("U", "V", "PH", "PHB"))
    nz = int(u.shape[0]) if getattr(u, "ndim", 0) == 3 else -1
    if (nz < 1 or tuple(u.shape) != (nz, ny, nx + 1) or tuple(v.shape) != (nz, ny + 1, nx)
            or tuple(ph.shape) != (nz + 1, ny, nx) or (tuple(phb.shape) not in ((nz + 1,), (nz + 1, ny, nx)))):
        raise ValueError("member gust needs staggered U, V, PH and PHB on the output grid")

    def load(target, value, add=0.0):
        if getattr(value, "ndim", 0) == 2 and tuple(value.shape) != tuple(target.shape):
            raise ValueError("member gust surface rows differ from the output grid")
        if isinstance(value, np.ndarray) or np.isscalar(value):
            plane = np.broadcast_to(np.asarray(value, dtype=np.float32), target.shape)
            target.set(np.ascontiguousarray(plane + np.float32(add) if add else plane))
        elif add:
            xp.add(xp.asarray(value, dtype=np.float32), np.float32(add), out=target)
        else:
            xp.copyto(target, value, casting="same_kind")
        return target

    surface = {name: load(workspace[f"gust:{name.lower()}"], inputs[name]) for name in ("HGT", "PBLH", "U10", "V10")}
    status, remaining = workspace["gust:status"], workspace["gust:remaining"]
    kernel = _kernel(xp)
    cells = ny * nx
    lo, hi = ("ph_0", "phb_0"), ("ph_1", "phb_1")
    load(workspace["gust:" + lo[0]], ph[0])
    load(workspace["gust:" + lo[1]], phb[0])
    for k in range(nz):
        load(workspace["gust:" + hi[0]], ph[k + 1])
        load(workspace["gust:" + hi[1]], phb[k + 1])
        load(workspace["gust:u"], u[k], shift[0])
        load(workspace["gust:v"], v[k], shift[1])
        remaining.fill(0)
        kernel(((cells + 255) // 256,), (256,),
               (workspace["gust:u"], workspace["gust:v"], workspace["gust:" + lo[0]], workspace["gust:" + lo[1]],
                workspace["gust:" + hi[0]], workspace["gust:" + hi[1]], surface["HGT"], surface["PBLH"],
                surface["U10"], surface["V10"], out, status, remaining,
                np.int32(ny), np.int32(nx), np.int32(k), np.int32(nz)))
        if k + 1 < nz and int(remaining.get()[0]) == 0:
            break
        lo, hi = hi, lo
    return out


def reference(height_agl, wspd, pblh, wspd10):
    """NumPy transcription of ``rustwx_calc::surface::gust_10m`` for tests: [nz][cells] float64 columns."""
    height_agl, wspd = np.asarray(height_agl, np.float64), np.asarray(wspd, np.float64)
    pblh, wspd10 = np.asarray(pblh, np.float64).ravel(), np.asarray(wspd10, np.float64).ravel()
    nz = height_agl.shape[0]
    height_agl, wspd = height_agl.reshape(nz, -1), wspd.reshape(nz, -1)
    values = np.full(pblh.size, np.nan, np.float32)
    for i in range(pblh.size):
        zpbl, wind10 = pblh[i], wspd10[i]
        if not (np.isfinite(zpbl) and np.isfinite(wind10)):
            continue
        k = 0
        while k + 1 < nz and height_agl[k, i] < zpbl:
            k += 1
        top = wspd[k, i]
        if not np.isfinite(top):
            continue
        damp = 1.0 - min(max(zpbl, 0.0) / 2000.0, 0.5)
        values[i] = np.float32(max(wind10 + (top - wind10) * damp, wind10))
    return values


def frame_columns(u, v, ph, phb, hgt, u10, v10):
    """wrf-core's height_agl, wspd and wspd10 (float64) from a history frame's rows, for :func:`reference`."""
    u, v, ph, phb = (np.asarray(a, np.float64) for a in (u, v, ph, phb))
    stag = ph + (phb if phb.ndim == 3 else phb[:, None, None])
    height_agl = (0.5 * (stag[:-1] + stag[1:])) / GRAVITY - np.asarray(hgt, np.float64)
    ua, va = 0.5 * (u[..., :-1] + u[..., 1:]), 0.5 * (v[:, :-1] + v[:, 1:])
    wspd = np.sqrt(ua * ua + va * va)
    u10, v10 = np.asarray(u10, np.float64), np.asarray(v10, np.float64)
    return height_agl, wspd, np.sqrt(u10 * u10 + v10 * v10)
