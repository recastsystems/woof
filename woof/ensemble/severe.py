"""CUDA severe-weather and pressure fields for ensemble members: CAPE, helicity, shear, tornado parameter, sea-level
pressure and 500 hPa height, made from each member's own column at each whole hour.

CAPE, helicity, shear and the tornado parameter are the post-processor's own kernels, the ones a single run's GRIB2
export and column store use: woof/data/post_kernels/ holds tools/rustwx/crates/rw-post/kernels/{severe_c.cu,
woof_math.cuh} word for word (tests/test_ensemble_severe.py compares them). Sea-level pressure is the single-run map's: the
NCEP Shuell reduction (tools/rustwx/crates/rw-mpas/src/mslp.rs), smoothed over rough ground as that map is
(rustwx-calc/src/mslp_smoothing.rs; :func:`smooth_pressure`). Interface pressures come from the mass levels by the
hypsometric equation with the surface pressure at the ground (rw-post state.rs, fill_height_coordinate_interfaces).

A member's domain is walked in bands of whole rows, so the card holds one band of columns (at most BAND_WORDS float32),
never a second copy of the volumes: a streamed member's host frame is uploaded band by band the same way.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from woof.certify.kernel_manifest import record_module

#: Each product field: its plane in rw-post's output (severe/mod.rs FIELDS), or None for the two made here.
PLANES = {"sbcape": 0, "mlcape": 2, "mucape": 4, "srh_0_1km": 11, "srh_0_3km": 12, "shear_0_6km": 18, "stp_fixed": 19,
          "mslp": None, "z500": None}
FIELDS = tuple(PLANES)
VOLUMES = ("U", "V", "PH", "PHB", "T", "QVAPOR", "P")
SURFACE = ("HGT", "PSFC", "T2", "Q2", "U10", "V10")
#: The layers' and interfaces' places in a mass coordinate; a frame without them has its layers at fixed heights.
LEVELS = ("ZNU", "ZNW")
#: rw-post's launch shape (severe/gpu.rs), its planes, and the f64 planes its index kernel reads.
THREADS, NPLANES, KEEP_PLANES = 256, 22, 5
#: The band's surface planes: the member's, latitude, the 2 m pressure, rw-post's output, sea-level pressure and z500.
PLANE_ROWS = len(SURFACE) + 2 + NPLANES + 2
#: One band's column volumes, float32 words (64 MB on the card).
BAND_WORDS = 16 * 1024 * 1024
#: The band's volumes, each of nz + 1 levels of (rows + 1) by (columns + 1) words.
BAND_VOLUMES = 10
KERNEL_OPTIONS = ("--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false",
                  "-DGPUWM_RENDERER_IDENTITY=1")
KERNEL_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "post_kernels"

#: The band's column state from the member's rows, then its sea-level pressure and 500 hPa height.
STATE_SOURCE = r'''
#define HG_ 9.80665
extern "C" __global__ void member_severe_state(
    int nz, int ny, int nx,
    const float* __restrict__ ustag, const float* __restrict__ vstag, float ushift, float vshift,
    float* __restrict__ p, float* __restrict__ tk, float* __restrict__ r,
    float* __restrict__ z_int, float* __restrict__ p_int, float* __restrict__ z_mass,
    float* __restrict__ u, float* __restrict__ v,
    const float* __restrict__ psfc, const float* __restrict__ zsfc, const float* __restrict__ lat,
    float* __restrict__ v10, float* __restrict__ p2,
    float* __restrict__ slp, float* __restrict__ z500,
    int mass_coordinate, const double* __restrict__ along)
{
    long long n = (long long)ny * nx, c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    long long j = c / nx, i = c % nx;
    const float missing = __int_as_float(0x7fc00000);
    // On entry z_int holds PH, p_int PHB, tk the perturbation potential temperature and p the full pressure.
    for (int k = 0; k <= nz; ++k) z_int[k * n + c] = (float)(((double)z_int[k * n + c] + (double)p_int[k * n + c]) / HG_);
    // South of the equator the column is seen in a mirror (v turned round): there the right mover is the mirror of the
    // left one and helicity about it is minus the left mover's, cyclonic positive as the single run's maps have it.
    const float side = lat[c] < 0.0f ? -1.0f : 1.0f;
    v10[c] *= side;
    for (int k = 0; k < nz; ++k) {
        long long a = k * n + c;
        double q = r[a] > 0.0f ? (double)r[a] : (r[a] != r[a] ? wm_nan() : 0.0);
        tk[a] = (float)(((double)tk[a] + 300.0) * wm_pow((double)p[a] / P0_, KAPPA_));
        r[a] = (float)q;
        z_mass[a] = 0.5f * (z_int[a] + z_int[a + n]);
        long long us = ((long long)k * ny + j) * (nx + 1) + i, vs = ((long long)k * (ny + 1) + j) * nx + i;
        u[a] = 0.5f * (ustag[us] + ustag[us + 1]) + ushift;
        v[a] = side * (0.5f * (vstag[vs] + vstag[vs + nx]) + vshift);
    }
    double tv0 = tv_((double)tk[c], (double)r[c]), ps = psfc[c];
    p2[c] = (float)(ps * wm_exp(-(G_ * 2.0) / (RD_ * tv0)));
    p_int[c] = psfc[c];
    for (int k = 1; k < nz; ++k) {
        long long a = k * n + c, b = a - n;
        double z0 = z_mass[b], z1 = z_mass[a], l0 = wm_ln((double)p[b]), l1 = wm_ln((double)p[a]);
        p_int[a] = (float)wm_exp(l0 + ((double)z_int[a] - z0) / (z1 - z0) * (l1 - l0));
    }
    long long t = (long long)(nz - 1) * n + c;
    double tvt = tv_((double)tk[t], (double)r[t]);
    p_int[t + n] = (float)((double)p[t] * wm_exp(-(G_ * ((double)z_int[t + n] - (double)z_mass[t])) / (RD_ * tvt)));

    // Sea-level pressure (hPa), rw-mpas mslp.rs shuell_mslp_pa: the lowest level's virtual temperature brought to the
    // ground and to sea level at 6.5 K/km, the sea-level one held to 290.66 K under a warm column.
    double zs = zsfc[c], above = (double)z_mass[c] - zs, tc = 290.66;
    double tg = (double)tk[c] * (1.0 + 0.608 * (double)r[c]) + 0.0065 * (above > 0.0 ? above : 0.0), t0 = tg + 0.0065 * zs;
    if (t0 > tc) t0 = tg <= tc ? tc : tc - 0.005 * (tg - tc) * (tg - tc);
    slp[c] = (float)(0.01 * (ps * wm_exp(2.0 * HG_ * zs / (287.04 * (t0 + tg)))));

    // 500 hPa height (m): none where the ground is above it. The maps' read (rw-isobaric interface.rs): in a mass
    // coordinate a layer's pressure is the mean of its interfaces', which lies under the layer's middle, so the height is
    // read between interfaces, their pressures from the layers' along eta (`along`, each interface's place between the
    // two layers it is read from). In a height coordinate a layer's pressure is its middle's.
    const int faces = mass_coordinate ? nz + 1 : nz;
    auto ln_at = [&](int k) {
        if (!mass_coordinate) return wm_ln((double)p[k * n + c]);
        long long a = (k < 1 ? 0 : k > nz - 1 ? nz - 2 : k - 1) * n + c;
        return wm_ln((double)p[a] + ((double)p[a + n] - (double)p[a]) * along[k]);
    };
    const float* at = mass_coordinate ? z_int : z_mass;
    const double ln_500 = wm_ln(50000.0);
    z500[c] = missing;
    double below = ln_at(0);
    for (int k = 1; k < faces; ++k) {
        double above = ln_at(k);
        if (below >= ln_500 && above < ln_500) {
            double za = at[(k - 1) * n + c], zb = at[k * n + c];
            z500[c] = (float)(za + (zb - za) * ((ln_500 - below) / (above - below)));
            break;
        }
        below = above;
    }
}
'''

#: The map's smoothing of sea-level pressure (member_mslp_*): rustwx-calc mslp_smoothing.rs display_mslp, on the card.
#: One plane each: the ground, the weight, the trust's mass, the smoothed field and two for the passes.
SMOOTH_PLANES = 6
SMOOTH_SOURCE = r'''
#define EACH_CELL_ const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x; \
    if (c >= (long long)ny * nx) return; const int j = (int)(c / nx), i = (int)(c % nx);
#define FROM_ 1013.25f  // taken off first: the passes carry a few hPa, not a thousand

// The largest value within reach[] cells along the rows (each row its own) or down the columns; `sign` -1 for the lowest.
extern "C" __global__ void member_mslp_most(const float* __restrict__ src, float* __restrict__ dst, int ny, int nx,
    const int* __restrict__ reach, float sign, int down)
{
    EACH_CELL_
    const int at = down ? j : i, n = down ? ny : nx, r = reach[down ? 0 : j];
    const long long step = down ? nx : 1, first = c - at * step;
    float most = -__int_as_float(0x7f800000);
    for (int k = at > r ? at - r : 0; k <= at + r && k < n; ++k) {
        const float v = src[first + k * step];
        if (isfinite(v) && sign * v > most) most = sign * v;
    }
    dst[c] = most;
}

// One box of the three whose succession stands for a Gaussian: whole cells out to r, and `a` of the cell beyond. Cells
// off the grid are missing.
extern "C" __global__ void member_mslp_box(const float* __restrict__ src, float* __restrict__ dst, int ny, int nx,
    const int* __restrict__ whole, const float* __restrict__ part, int down)
{
    EACH_CELL_
    const int at = down ? j : i, n = down ? ny : nx, r = whole[down ? 0 : j];
    const float a = part[down ? 0 : j];
    const long long step = down ? nx : 1, first = c - at * step;
    float sum = 0.0f, ends = 0.0f;
    for (int k = at > r ? at - r : 0; k <= at + r && k < n; ++k) sum += src[first + k * step];
    if (at - r - 1 >= 0) ends += src[first + (at - r - 1) * step];
    if (at + r + 1 < n) ends += src[first + (at + r + 1) * step];
    dst[c] = (sum + a * ends) / (2.0f * r + 1.0f + 2.0f * a);
}

// One pass of the 1-2-1 filter: the rows whose count is over `pass`, or every column. Cells off the grid are missing,
// but a grid that goes round the Earth has none along its rows.
extern "C" __global__ void member_mslp_nine(const float* __restrict__ src, float* __restrict__ dst, int ny, int nx,
    const int* __restrict__ passes, int pass, int round, int down)
{
    EACH_CELL_
    if (pass >= passes[down ? 0 : j]) { dst[c] = src[c]; return; }
    float a, b;
    if (down) {
        a = j > 0 ? src[c - nx] : 0.0f;
        b = j + 1 < ny ? src[c + nx] : 0.0f;
    } else {
        a = i > 0 ? src[c - 1] : round ? src[c + nx - 1] : 0.0f;
        b = i + 1 < nx ? src[c + 1] : round ? src[c - nx + 1] : 0.0f;
    }
    dst[c] = 0.25f * a + 0.5f * src[c] + 0.25f * b;
}

// The step between passes:
// 0  the weight of the ground: its height (500 to 1,500 m) and, with `across`, the relief over that many metres
// 1  the weight, widened and softened: `a` over `b`, 0 under one in a million
// 2  a cell's trust, 1 / (1 + (height / 300 m)^2), 0 where the pressure is missing
// 3  what the smoothed field still leaves of the pressure, by trust
// 4  the smoothed field with what was left
// 5  the blend: the smoothed field where the ground is rough, by its weight
// 6  the pressure and its presence, for the 1-2-1 passes; 7  their ratio
extern "C" __global__ void member_mslp_step(int step, int ny, int nx, const float* __restrict__ ground,
    const float* __restrict__ across, float* __restrict__ slp, float* __restrict__ weight, float* __restrict__ mass,
    float* __restrict__ smooth, float* __restrict__ a, float* __restrict__ b)
{
    EACH_CELL_
    const float z = ground[c], p = slp[c];
    auto trust = [&]() {
        const float depth = isfinite(z) ? __fdiv_rn(fmaxf(z, 0.0f), 300.0f) : 0.0f;
        return isfinite(p) ? 1.0f / (1.0f + depth * depth) : 0.0f;
    };
    if (step == 0) {
        float w = isfinite(z) ? fminf(fmaxf(__fdiv_rn(z - 500.0f, 1000.0f), 0.0f), 1.0f) : 0.0f;
        if (across) {
            const float relief = mass[c] + smooth[c];  // the highest and minus the lowest ground around the cell
            const float slope = isfinite(relief) ? relief / across[j] : 0.0f;
            w = fmaxf(w, fminf(fmaxf(__fdiv_rn(slope - 0.003f, 0.007f), 0.0f), 1.0f));
        }
        weight[c] = w;
        smooth[c] = 1.0f;  // for the softening's own mass
    } else if (step == 1) {
        const float w = b[c] > 0.0f ? a[c] / b[c] : 0.0f;
        weight[c] = w < 1e-6f ? 0.0f : fminf(w, 1.0f);
    } else if (step == 2) {
        a[c] = trust();
        smooth[c] = 0.0f;
    } else if (step == 3) {
        const float t = trust();
        a[c] = t > 0.0f ? t * (p - FROM_ - smooth[c]) : 0.0f;
    } else if (step == 4) {
        if (mass[c] > 1e-12f) smooth[c] += a[c] / mass[c];
    } else if (step == 5) {
        if (weight[c] > 0.0f && isfinite(p) && mass[c] > 1e-12f) slp[c] = p + weight[c] * (FROM_ - p + smooth[c]);
    } else if (step == 6) {
        a[c] = isfinite(p) ? p - FROM_ : 0.0f;
        mass[c] = isfinite(p) ? 1.0f : 0.0f;
    } else {
        smooth[c] = mass[c] > 0.0f ? a[c] / mass[c] : 0.0f;
    }
}
'''
_KERNELS, _SMOOTHERS = {}, {}


def source():
    """rw-post's maths library and severe kernels, then the band's state kernel and the pressure's smoothing, as one
    translation unit."""
    maths, severe = ((KERNEL_DIRECTORY / name).read_text(encoding="utf-8") for name in ("woof_math.cuh", "severe_c.cu"))
    return maths.replace("#pragma once", "") + severe.replace('#include "woof_math.cuh"', "") + STATE_SOURCE + SMOOTH_SOURCE


def band_rows(shape, levels, words=BAND_WORDS):
    """Rows of the domain one band holds: as many as fit ``words``, at least one."""
    ny, nx = (int(n) for n in shape)
    return max(1, min(ny, int(words) // (BAND_VOLUMES * (int(levels) + 1) * (nx + 1)) - 1))


def memory_plan(shape):
    """The per-device, per-grid buffers: one band's volumes and planes, and the fields on the whole grid."""
    from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
    ny, nx = (int(n) for n in shape)
    # A band of one row must fit (two rows of staggered V), and a small domain needs no more than all of itself.
    least = 2 * BAND_VOLUMES * 151 * (nx + 1)
    # The pressure's smoothing works in the same words, after the last band.
    words = max(least, min(BAND_WORDS, BAND_VOLUMES * 151 * (nx + 1) * (ny + 1)), SMOOTH_PLANES * ny * nx)
    cells = max(nx, min(ny * nx, words // (BAND_VOLUMES * 11)))
    return BatchMemoryPlan((
        BatchArraySpec("severe:band", (words,), "shared"),
        BatchArraySpec("severe:planes", (PLANE_ROWS * cells,), "shared"),
        BatchArraySpec("severe:keep", (KEEP_PLANES * cells,), "shared", "float64"),
        BatchArraySpec("severe:fields", (len(FIELDS), ny, nx), "shared"),
    ), reserved_bytes=0)


def _smoothers(xp):
    _kernels(xp)
    return _SMOOTHERS[int(xp.cuda.runtime.getDevice())]


def _kernels(xp):
    device = int(xp.cuda.runtime.getDevice())
    if device not in _KERNELS:
        code = source()
        module = xp.RawModule(code=code, options=KERNEL_OPTIONS)
        _KERNELS[device] = tuple(module.get_function(name) for name in (
            "member_severe_state", "woof_severe_parcels_v1", "woof_severe_winds_v1", "woof_severe_indices_v1"))
        _SMOOTHERS[device] = tuple(module.get_function("member_mslp_" + name) for name in ("most", "box", "nine", "step"))
        record_module("woof.ensemble.severe", source=code, options=KERNEL_OPTIONS, module=module)
    return _KERNELS[device]


def member_inputs(*, state, fields, streamed):
    """``(rows, shift)``: the member frame's rows by history name, or None when it does not carry them all.

    A streamed member's frame holds every row. A resident member's volumes and terrain are its state's (its P is the
    full pressure, so PB is not read); ``shift`` is a moving domain's own velocity, added to its winds as the history
    writer adds it."""
    rows = {name: fields.get(name) for name in VOLUMES + SURFACE}
    rows["PB"], shift = fields.get("PB"), (0.0, 0.0)
    # A WRF-type column's levels (a height-coordinate frame, a converted hex one, has none).
    rows.update({name: fields.get(name) if streamed else getattr(state, name.lower(), None) for name in LEVELS})
    if not streamed:
        rows.update(U=getattr(state, "u", None), V=getattr(state, "v", None), PH=getattr(state, "php", None),
                    PHB=getattr(state, "phb", None), P=getattr(state, "p", None), HGT=getattr(state, "ht", None),
                    QVAPOR=getattr(state, "qv", None), PB=None)
        rows["T"] = state.total_theta() - np.float32(300.0) if hasattr(state, "total_theta") else None
        shift = tuple(getattr(state, "_moving_frame_velocity", None) or (0.0, 0.0))
    elif rows["PB"] is None:
        return None
    return None if any(rows[name] is None for name in VOLUMES + SURFACE) else (rows, shift)


def interface_places(layers, interfaces, xp):
    """Where each interface lies between the two layers its pressure is read from, along eta (rw-isobaric interface.rs)."""
    layers, interfaces = (xp.asarray(value, dtype=xp.float64).ravel() for value in (layers, interfaces))
    if layers.size < 2 or interfaces.size != layers.size + 1:
        raise ValueError(f"the member's {layers.size} layers and {interfaces.size} interfaces are not one column's")
    below = xp.clip(xp.arange(interfaces.size) - 1, 0, layers.size - 2)
    return (interfaces - layers[below]) / (layers[below + 1] - layers[below])


class PressureGrid(NamedTuple):
    """How the single run's map smooths sea-level pressure on one grid (mslp_smoothing.rs display_mslp).

    ``dx`` (metres, one a row) and ``dy``: over rough ground, a Gaussian of ``length`` metres. ``passes_x`` (one a row)
    and ``passes_y``: a grid coarser than 15 km, or round the Earth, takes that many passes of the 1-2-1 filter over
    high ground."""
    length: float
    dx: np.ndarray
    dy: float
    passes_x: np.ndarray | None = None
    passes_y: int = 0
    round_the_earth: bool = False


#: mslp_smoothing.rs: 25 km over rough ground (40 km for the 1-2-1 passes), never under 3.5 cells, the relief within 9 km.
ROUGH_LENGTH_M, HIGH_LENGTH_M, LEAST_CELLS, RELIEF_REACH_M, FINE_M = 25_000.0, 40_000.0, 3.5, 9_000.0, 15_000.0
MAX_PASSES, MAX_ROW_PASSES, EARTH_M = 400, 4_000, 6_371_000.0
SMOOTH_ENV = "RUSTWX_MSLP_TERRAIN_SMOOTH_KM"


def _passes(length, dx, most):
    """The 1-2-1 passes that smooth over ``length`` metres on cells of ``dx`` (passes_for)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        count = np.floor(2.0 * (length / np.asarray(dx, np.float64)) ** 2 + 0.5)
    return np.clip(np.nan_to_num(count, nan=most, posinf=most), 1, most).astype(np.int32)


def _even_rows(latitude, longitude):
    """``(each row's latitude, dlon, dlat)`` of a regular latitude-longitude grid, None for any other (latlon_rows)."""
    ny, nx = latitude.shape
    if nx < 3 or ny < 3:
        return None
    wrapped = lambda degrees: (degrees + 180.0) % 360.0 - 180.0
    step = wrapped(longitude[0, 1] - longitude[0, 0])
    if not abs(step) > 1e-6:
        return None
    near = max(1e-3, 1e-3 * abs(step))
    rows = latitude[:, 0]
    dlat = abs(rows[1] - rows[0])
    even = (np.abs(wrapped(np.diff(longitude[0]) - step)) <= near).all() and dlat > 1e-6 and \
        (np.abs(np.abs(np.diff(rows)) - dlat) <= max(near, 1e-3 * dlat)).all() and \
        (np.abs(latitude - rows[:, None]) <= near).all() and (np.abs(wrapped(longitude - longitude[0])) <= near).all()
    return (rows, abs(step), dlat) if even else None


def pressure_grid(latitude, longitude):
    """The :class:`PressureGrid` of an output grid (degrees, on the host), or None where the map is not smoothed."""
    latitude, longitude = (np.asarray(value, np.float64) for value in (latitude, longitude))
    ny, nx = latitude.shape
    text = os.environ.get(SMOOTH_ENV)
    try:
        asked = float(text) * 1000.0
        asked = asked if np.isfinite(asked) and asked >= 0.0 else HIGH_LENGTH_M
    except (TypeError, ValueError):
        asked = HIGH_LENGTH_M
    rough, metres = ROUGH_LENGTH_M if text is None else asked, np.pi / 180.0 * EARTH_M
    if ny < 3 or nx < 3 or not asked > 0.0:
        return None
    length = lambda wanted, dx: max(wanted, LEAST_CELLS * dx)
    even = _even_rows(latitude, longitude)
    if even is not None:
        rows, dlon, dlat = even
        dx, dy = dlon * metres * np.cos(np.radians(rows)), dlat * metres
        around = abs(nx * dlon - 360.0) < 0.5 * dlon
        coarsest = max(dy, float(np.maximum(dx, 1.0).max()))
        if not around and coarsest <= FINE_M:
            return PressureGrid(length(rough, coarsest), np.maximum(dx, 1.0), dy)
        reach = length(asked, dy)
        return PressureGrid(reach, dx, dy, _passes(reach, np.abs(dx), MAX_ROW_PASSES), int(_passes(reach, dy, MAX_PASSES)),
                            around)
    # Any other grid by the spacing of its middle cell, the mean of the ways east and north (centre_spacing_m).
    j, i = (ny - 1) // 2, (nx - 1) // 2

    def way(jj, ii):
        a1, a2, o1, o2 = np.radians([latitude[j, i], latitude[jj, ii], longitude[j, i], longitude[jj, ii]])
        h = np.sin((a2 - a1) / 2.0) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2.0) ** 2
        return 2.0 * EARTH_M * np.arcsin(min(np.sqrt(h), 1.0))
    dx = 0.5 * (way(j, i + 1) + way(j + 1, i))
    if not (np.isfinite(dx) and dx > 0.0):
        return None
    if dx <= FINE_M:
        return PressureGrid(length(rough, dx), np.full(ny, dx), dx)
    reach = length(asked, dx)
    count = int(_passes(reach, dx, MAX_PASSES))
    return PressureGrid(reach, np.full(ny, dx), dx, np.full(ny, count, np.int32), count)


def _boxes(sigma):
    """``(whole cells, part of the next)`` of the box whose three passes have the spread of ``sigma`` cells (box_kernel)."""
    v = np.atleast_1d(np.asarray(sigma, np.float64)) ** 2 / 3.0
    r = np.floor((np.sqrt(12.0 * v + 1.0) - 1.0) / 2.0)
    a = (v * (2.0 * r + 1.0) - r * (r + 1.0) * (2.0 * r + 1.0) / 3.0) / (2.0 * ((r + 1.0) ** 2 - v))
    return r.astype(np.int32), np.clip(a, 0.0, 1.0).astype(np.float32)


def smooth_pressure(slp, ground, grid, planes, xp):
    """``slp`` (hPa, a whole grid's plane on the device) as the single run's map draws it, in place.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026, ten 3 km members over Oklahoma): the ensemble kept the raw reduction, whose
    noise over hills the single run's map takes out, so its mean drew closed isobars that no member's own map has.
    ``ground`` is the terrain on the device, ``planes`` five float32 planes of the grid to work in."""
    if grid is None:
        return
    ny, nx = (int(n) for n in slp.shape)
    weight, mass, smooth, a, b = planes
    most, box, nine, step = _smoothers(xp)
    launch, size = (((ny * nx + THREADS - 1) // THREADS,), (THREADS,)), (np.int32(ny), np.int32(nx))
    across, down = np.int32(0), np.int32(1)

    def do(which, *, relief=None):
        step(*launch, (np.int32(which), *size, ground, np.uint64(0) if relief is None else relief, slp, weight, mass, smooth, a, b))

    if grid.passes_x is not None:
        do(0)
        do(6)
        along, columns = xp.asarray(grid.passes_x), xp.asarray(np.array([grid.passes_y], np.int32))
        for plane in (a, mass):
            src, dst = plane, b
            for count, reach, way in ((int(grid.passes_x.max()), along, across), (grid.passes_y, columns, down)):
                for k in range(count):
                    nine(*launch, (src, dst, *size, reach, np.int32(k), np.int32(grid.round_the_earth), way))
                    src, dst = dst, src
            if src is not plane:
                xp.copyto(plane, src)
        do(7)
        do(5)
        return

    cells = lambda metres, dx: np.maximum(np.floor(metres / np.atleast_1d(dx) + 0.5), 1.0)
    reach_x, reach_y = cells(RELIEF_REACH_M, grid.dx), cells(RELIEF_REACH_M, grid.dy)
    relief = xp.asarray((reach_x * grid.dx + reach_y * grid.dy).astype(np.float32))
    reach_x, reach_y = (xp.asarray(value.astype(np.int32)) for value in (reach_x, reach_y))

    def widen(src, dst, sign=1.0):
        most(*launch, (src, b, *size, reach_x, np.float32(sign), across))
        most(*launch, (b, dst, *size, reach_y, np.float32(1.0), down))

    def gaussian(plane, metres):
        rows, columns = ([xp.asarray(value) for value in _boxes(metres / dx)] for dx in (grid.dx, grid.dy))
        src, dst = plane, b
        for passes, way in ((rows, across),) * 3 + ((columns, down),) * 3:
            box(*launch, (src, dst, *size, *passes, way))
            src, dst = dst, src

    widen(ground, mass)
    widen(ground, smooth, -1.0)
    do(0, relief=relief)
    widen(weight, a)
    gaussian(a, RELIEF_REACH_M / 1.5)
    gaussian(smooth, RELIEF_REACH_M / 1.5)
    xp.copyto(b, smooth)
    do(1)
    do(2)
    gaussian(a, grid.length)
    xp.copyto(mass, a)
    for _ in range(2):
        do(3)
        gaussian(a, grid.length)
        do(4)
    do(5)


def diagnose(rows, *, latitude, grid, workspace, array_module, shift=(0.0, 0.0)):
    """``{field: plane}`` of :data:`FIELDS` for one member frame, float32 on the device (NaN where it cannot be said).

    ``latitude`` (degrees, the output grid's) says which side of the equator each column is on: helicity and the tornado
    parameter are the cyclonic storm's in both hemispheres, the Bunkers right mover's north and the left mover's south.
    ``grid`` (:func:`pressure_grid`) is how the map smooths sea-level pressure there; None leaves it as reduced."""
    xp = array_module
    out = workspace["severe:fields"]
    _, ny, nx = (int(n) for n in out.shape)
    nz = int(rows["T"].shape[0])
    want = {"U": (nz, ny, nx + 1), "V": (nz, ny + 1, nx), "PH": (nz + 1, ny, nx), "T": (nz, ny, nx),
            "QVAPOR": (nz, ny, nx), "P": (nz, ny, nx), **{name: (ny, nx) for name in SURFACE}}
    for name, shape in want.items():
        if tuple(rows[name].shape) != shape:
            raise ValueError(f"the member's {name} is {tuple(rows[name].shape)}, not {shape} on the output grid")
    if tuple(latitude.shape) != (ny, nx):
        raise ValueError(f"the member's latitude is {tuple(latitude.shape)}, not {(ny, nx)} on the output grid")
    for name, levels in (("PHB", nz + 1), ("PB", nz)):
        if rows[name] is not None and tuple(rows[name].shape) not in ((levels,), (levels, ny, nx)):
            raise ValueError(f"the member's {name} is not on the output grid")
    band, planes, keep = (workspace["severe:" + name] for name in ("band", "planes", "keep"))
    state_kernel, parcels, winds, indices = _kernels(xp)
    most = min(band_rows((ny, nx), nz, band.size), max(1, planes.size // (PLANE_ROWS * nx)))

    mass_coordinate = all(rows.get(name) is not None for name in LEVELS)
    along = interface_places(rows["ZNU"], rows["ZNW"], xp) if mass_coordinate else xp.zeros(1, xp.float64)
    staging = {}

    def load(target, value):
        if getattr(value, "ndim", 0) == 1:
            value = value[:, None, None]
        if isinstance(value, np.ndarray):
            # Through one reused host buffer: a fresh one for every cut costs more in page faults than the copy.
            words = staging.setdefault("words", np.empty(0, np.float32))
            if words.size < target.size:
                words = staging["words"] = np.empty(target.size, np.float32)
            held = words[:target.size].reshape(target.shape)
            np.copyto(held, value, casting="same_kind")
            target.set(held)
        else:
            xp.copyto(target, value, casting="same_kind")
        return target

    for first in range(0, ny, most):
        count = min(most, ny - first)
        n, rows_here = count * nx, slice(first, first + count)
        at = 0

        def take(*shape):
            nonlocal at
            size = int(np.prod(shape))
            part = band[at:at + size].reshape(shape)
            at += size
            return part

        pressure, theta, vapour = (take(nz, count, nx) for _ in range(3))
        z_int, p_int = (take(nz + 1, count, nx) for _ in range(2))
        z_mass, u, v = (take(nz, count, nx) for _ in range(3))
        u_stag, v_stag = take(nz, count, nx + 1), take(nz, count + 1, nx)
        cut = lambda value: value if value.ndim == 1 else value[:, rows_here]
        load(pressure, cut(rows["P"]))
        if rows["PB"] is not None:
            pressure += load(theta, cut(rows["PB"]))
        load(theta, cut(rows["T"]))
        load(vapour, cut(rows["QVAPOR"]))
        load(z_int, cut(rows["PH"]))
        load(p_int, cut(rows["PHB"]))
        load(u_stag, cut(rows["U"]))
        load(v_stag, rows["V"][:, first:first + count + 1])
        flat = planes[:PLANE_ROWS * n].reshape(-1, n)
        surface = {name: load(flat[k].reshape(count, nx), rows[name][rows_here]).ravel() for k, name in enumerate(SURFACE)}
        lat = load(flat[len(SURFACE)].reshape(count, nx), latitude[rows_here]).ravel()
        p2, slp, z500 = flat[len(SURFACE) + 1], flat[-2], flat[-1]
        result, kept = flat[len(SURFACE) + 2:-2], keep[:KEEP_PLANES * n]
        blocks, levels, cells = (n + THREADS - 1) // THREADS, np.int32(nz), np.int32(n)
        state_kernel((blocks,), (THREADS,), (levels, np.int32(count), np.int32(nx), u_stag, v_stag,
            np.float32(shift[0]), np.float32(shift[1]), pressure, theta, vapour, z_int, p_int, z_mass, u, v,
            surface["PSFC"], surface["HGT"], lat, surface["V10"], p2, slp, z500,
            np.int32(mass_coordinate), along))
        # Parcel kinds 0 to 2 (surface, mixed layer, most unstable); the fourth is no product here.
        parcels((blocks, 3), (THREADS, 1), (levels, cells, pressure, theta, vapour, p_int, z_int, surface["HGT"],
            surface["PSFC"], surface["T2"], surface["Q2"], p2, result, kept))
        winds((blocks,), (THREADS,), (levels, cells, z_mass, u, v, surface["HGT"], surface["U10"], surface["V10"],
                                      result, kept))
        indices((blocks,), (THREADS,), (cells, kept, result))
        for k, (name, plane) in enumerate(PLANES.items()):
            made = {"mslp": slp, "z500": z500}[name] if plane is None else result[plane]
            out[k, rows_here] = made.reshape(count, nx)
    if grid is not None:
        ground, *working = band[:SMOOTH_PLANES * ny * nx].reshape(SMOOTH_PLANES, ny, nx)
        smooth_pressure(out[FIELDS.index("mslp")], load(ground, rows["HGT"]), grid, working, xp)
    return {name: out[k] for k, name in enumerate(FIELDS)}
