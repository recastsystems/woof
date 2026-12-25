"""gfs_v17 start door, engine side: the GFS v17 initial state and fixed fields on an MPAS mesh.

Experimental, opt-in: only the ``gfs_v17`` suite calls it.  No other suite reads a field it writes, so every other
start is unchanged.

What it does, on the card (``woof/core/kernels/gfs_v17_start.cu``):

* every surface field GFS v17 carries, from the public GFS surface analysis (``gfs.tHHz.sfcanl.nc``, C768 Gaussian):
  NSST (tref, z_c, c_0, c_d, w_0, w_d, xt, xs, xu, xv, xz, xtts, xzts, d_conv, dt_cool, qrain; ifd and zm cold),
  sea ice (fice, hice, tisfc, the two ice-layer temperatures), snow (weasd, snowd), soil (stc, smc, slc on GFS's four
  layers, tg3), the land, soil and vegetation data GFS's fix files put on its grid (vtype IGBP, stype STATSGO, slope
  type, vfrac, shdmin, shdmax, snoalb, the four albedo climatologies, facsf, facwf), roughness per surface, canopy
  water, the surface diagnostics a cold start reads (f10m, ffmm, ffhh, uustar, t2m, q2m, tprcp, srflag);
* remapped surface-type aware (masked bilinear, then nearest same-type point), categorical fields by nearest
  same-type point; land fields of a glacier cell from glacier points and of every other land cell from non-glacier
  land points, and soil moisture held at or below the cell's own porosity;
* prognostic ozone o3mr on the MPAS layers from the analysis O3MR on its 41 isobaric levels (0.01 to 1000 hPa),
  bilinear on the 0.25 degree grid then linear in ln p;
* the Noah-MP prognostic state by the GFS cold start (ccpp-physics GFS_phys_time_vary.fv3.F90, ``noahmp_init``),
  because the 2024 operational analysis (GFS v16, Noah) carries no Noah-MP state;
* the analysis's soil water split into liquid and ice by Noah-MP's own frozen-soil rule at the analysed temperature
  (:func:`partition_soil_water`), so the first land step does not freeze or melt it; ``WOOF_GFS_V17_SOIL_LIQUID=source``
  keeps the analysis's own split, as ccpp's cold start does.

Data handling is on the card (CuPy RawModule) and in the engine's Rust decoder (``met_intermediate``); this module
only orchestrates and writes the fields.
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parent / "core" / "kernels" / "gfs_v17_start.cu"
MIN_SEAICE = 0.15          # GFS v17's min_seaice (global-workflow be3c205 dev/parm/config/gfs/config.fcst.j2:277)
CON_T0C = 273.15           # physcons con_t0c
ZS = (-0.1, -0.4, -1.0, -2.0)   # GFS four-layer soil interfaces (lsoil_lsm 4)
DZS = (0.1, 0.3, 0.6, 1.0)

SEA, LAND, ICE = 1, 2, 4    # source class bits (1 << slmsk)
# A GFS land point whose vegetation type is the Noah-MP table's permanent ice (IGBP 15, glacier) carries its own class
# bit, so land fields reach a glacier cell from glacier points only and every other land cell from non-glacier land
# points only.  THE BREAKAGE THIS PREVENTS (60 and 15 km, GFS 8 Dec 2026 00Z): bilinear weights mixed glacier soil
# moisture (1.0, all of it frozen) into the land cells beside Greenland's and Antarctica's ice, above their soil
# type's porosity; Noah-MP then made soil moisture above 1 within about ten steps and the run stopped on its soil range
# check.  Categorical fields still look at every land point (LAND | LANDICE), as before.
LANDICE = 8
LAND_ANY = LAND | LANDICE
OZONE_SLAB_CELLS = 262144
_GPU_CHESSBOARD_MAX_NX = 6000
_D2R = 0.017453292519943295

# (output name, sfcanl variable, class) ; class: land / water (sea or ice) / sea / ice / own (the cell's own type) / any
SURFACE_ROWS = (
    # NSST (nstf_name 2,1,0,0,0; nst_anl true)
    ("gfs_tref", "tref", "water"), ("gfs_z_c", "zc", "water"), ("gfs_c_0", "c0", "water"), ("gfs_c_d", "cd", "water"),
    ("gfs_w_0", "w0", "water"), ("gfs_w_d", "wd", "water"), ("gfs_xt", "xt", "water"), ("gfs_xs", "xs", "water"),
    ("gfs_xu", "xu", "water"), ("gfs_xv", "xv", "water"), ("gfs_xz", "xz", "water"), ("gfs_xtts", "xtts", "water"),
    ("gfs_xzts", "xzts", "water"), ("gfs_d_conv", "dconv", "water"), ("gfs_dt_cool", "dtcool", "water"),
    ("gfs_qrain", "qrain", "water"),
    # sea ice
    ("gfs_fice", "icec", "water"), ("gfs_hice", "icetk", "ice"), ("gfs_tisfc", "tisfc", "ice"),
    ("gfs_tiice1", "soilt1", "ice"), ("gfs_tiice2", "soilt2", "ice"),
    # surface temperature per surface
    ("gfs_tsfco", "tmpsfc", "sea"), ("gfs_tsfcl", "tmpsfc", "land"), ("gfs_tsfc", "tmpsfc", "own"),
    # roughness per surface (sfcanl sfcr, as GFS writes it)
    ("gfs_zorlw", "sfcr", "sea"), ("gfs_zorll", "sfcr", "land"), ("gfs_zorli", "sfcr", "ice"),
    # snow on the cell's own surface
    ("gfs_weasd", "weasd", "own"), ("gfs_snowd", "snod", "own"),
    # soil (land)
    ("gfs_stc1", "soilt1", "land"), ("gfs_stc2", "soilt2", "land"), ("gfs_stc3", "soilt3", "land"),
    ("gfs_stc4", "soilt4", "land"),
    ("gfs_smc1", "soilw1", "land"), ("gfs_smc2", "soilw2", "land"), ("gfs_smc3", "soilw3", "land"),
    ("gfs_smc4", "soilw4", "land"),
    ("gfs_slc1", "soill1", "land"), ("gfs_slc2", "soill2", "land"), ("gfs_slc3", "soill3", "land"),
    ("gfs_slc4", "soill4", "land"),
    ("gfs_tg3", "tg3", "land"), ("gfs_canopy", "cnwat", "land"),
    # fixed land, vegetation and albedo fields as GFS's fix files put them on its grid
    ("gfs_vfrac", "veg", "land"), ("gfs_shdmin", "shdmin", "land"), ("gfs_shdmax", "shdmax", "land"),
    ("gfs_snoalb", "snoalb", "land"),
    ("gfs_alvsf", "alvsf", "own"), ("gfs_alvwf", "alvwf", "own"), ("gfs_alnsf", "alnsf", "own"),
    ("gfs_alnwf", "alnwf", "own"), ("gfs_facsf", "facsf", "own"), ("gfs_facwf", "facwf", "own"),
    # surface diagnostics a cold start reads
    ("gfs_f10m", "f10m", "own"), ("gfs_ffmm", "ffmm", "own"), ("gfs_ffhh", "ffhh", "own"),
    ("gfs_uustar", "fricv", "own"), ("gfs_t2m", "tmp2m", "own"), ("gfs_q2m", "spfh2m", "own"),
    ("gfs_tprcp", "tprcp", "own"), ("gfs_srflag", "crain", "own"),
    ("gfs_orog", "orog", "any"),
)
CATEGORICAL_ROWS = (("gfs_vtype", "vtype", "land"), ("gfs_stype", "sotyp", "land"), ("gfs_slope", "sltyp", "land"))

# (mesh statistics name, GFS name): MPAS PR #1408 statistics (<mesh>.gwd-kim2026.nc: var2d con oa ol elvmax) are GFS's
# hprime(1..10,14); the GSL generator's ls/ss sets (<mesh>.ugwp_oro_data.nc) are drag_suite's *_ls / *ss inputs.
OROGRAPHY_ROWS = (("var2d", "gfs_hprime"), ("con", "gfs_oc"),
                  ("oa1", "gfs_oa1"), ("oa2", "gfs_oa2"), ("oa3", "gfs_oa3"), ("oa4", "gfs_oa4"),
                  ("ol1", "gfs_clx1"), ("ol2", "gfs_clx2"), ("ol3", "gfs_clx3"), ("ol4", "gfs_clx4"),
                  ("elvmax", "gfs_elvmax"),
                  ("var2dls", "gfs_var_ls"), ("conls", "gfs_oc1_ls"), ("oa1ls", "gfs_oa1_ls"), ("oa2ls", "gfs_oa2_ls"),
                  ("oa3ls", "gfs_oa3_ls"), ("oa4ls", "gfs_oa4_ls"), ("ol1ls", "gfs_ol1_ls"), ("ol2ls", "gfs_ol2_ls"),
                  ("ol3ls", "gfs_ol3_ls"), ("ol4ls", "gfs_ol4_ls"),
                  ("var2dss", "gfs_varss"), ("conss", "gfs_oc1ss"), ("oa1ss", "gfs_oa1ss"), ("oa2ss", "gfs_oa2ss"),
                  ("oa3ss", "gfs_oa3ss"), ("oa4ss", "gfs_oa4ss"), ("ol1ss", "gfs_ol1ss"), ("ol2ss", "gfs_ol2ss"),
                  ("ol3ss", "gfs_ol3ss"), ("ol4ss", "gfs_ol4ss"))

NOAHMP_SCALARS = ("tvxy", "tgxy", "tahxy", "canicexy", "canliqxy", "eahxy", "cmxy", "chxy", "fwetxy", "sneqvoxy",
                  "alboldxy", "qsnowxy", "wslakexy", "taussxy", "waxy", "wtxy", "zwtxy", "xlaixy", "xsaixy",
                  "lfmassxy", "stmassxy", "rtmassxy", "woodxy", "stblcpxy", "fastcpxy", "smcwtdxy", "deeprechxy",
                  "rechxy", "snowxy")
NOAHMP_LAYERED = (("snicexy", 3), ("snliqxy", 3), ("tsnoxy", 3), ("smoiseq", 4), ("zsnsoxy", 7))

O3_VTABLE = ("GRIB1| Level| From |  To  | metgrid  | metgrid | metgrid                                 |GRIB2|GRIB2|GRIB2|GRIB2|\n"
             "Param| Type |Level1|Level2| Name     | Units   | Description                             |Discp|Catgy|Param|Level|\n"
             "-----+------+------+------+----------+---------+-----------------------------------------+-----------------------+\n"
             " 154 | 100  |   *  |      | O3MR     | kg kg-1 | Ozone mixing ratio                      |  0  | 14  | 192 | 100 |\n"
             "-----+------+------+------+----------+---------+-----------------------------------------+-----------------------+\n")

_MODULE_CACHE: dict[tuple, object] = {}
_INDEXED_MODULE_CACHE: dict[tuple, object] = {}

# Bit-exact indexed remapper companion to the frozen woof/core/kernels/gfs_v17_start.cu:
# skips empty search rings via the exact periodic-longitude chessboard (L_inf) distance to the
# nearest eligible donor and visits only the ring perimeter in identical (dj, di) order.
_INDEXED_REMAP_CUDA_SRC = r"""
extern "C" {

__device__ __forceinline__ int wrapi_idx(int i, int nx) { i %= nx; return i < 0 ? i + nx : i; }

__device__ __forceinline__ double chord2_idx(double la1, double lo1, double la2, double lo2) {
    double x1 = cos(la1) * cos(lo1), y1 = cos(la1) * sin(lo1), z1 = sin(la1);
    double x2 = cos(la2) * cos(lo2), y2 = cos(la2) * sin(lo2), z2 = sin(la2);
    double dx = x1 - x2, dy = y1 - y2, dz = z1 - z2;
    return dx * dx + dy * dy + dz * dz;
}

__global__ void chessboard_horiz_pass(int nx, int ny, const unsigned char* __restrict__ stype,
                                      unsigned char want_mask, int inf_val, int* __restrict__ h) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ny) return;
    size_t row = (size_t)j * nx;
    int dist = inf_val;
    for (int k = 0; k < 2 * nx; ++k) {
        int i = k < nx ? k : (k - nx);
        if (stype[row + i] & want_mask) dist = 0;
        else if (dist < inf_val) ++dist;
        if (k >= nx) h[row + i] = dist;
    }
    dist = inf_val;
    for (int k = 2 * nx - 1; k >= 0; --k) {
        int i = k >= nx ? (k - nx) : k;
        if (stype[row + i] & want_mask) dist = 0;
        else if (dist < inf_val) ++dist;
        if (k < nx && dist < h[row + i]) h[row + i] = dist;
    }
}

__global__ void chessboard_vert_pass(int nx, int ny, const int* __restrict__ h,
                                     int inf_val, int* __restrict__ out) {
    extern __shared__ int sh[];
    int* s0 = sh;
    int* s1 = sh + nx;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    for (int i = tid; i < nx; i += bdim) {
        int v = h[i];
        s0[i] = v;
        out[i] = v;
    }
    __syncthreads();

    for (int j = 1; j < ny; ++j) {
        size_t row = (size_t)j * nx;
        for (int i = tid; i < nx; i += bdim) {
            int il = (i == 0 ? nx - 1 : i - 1);
            int ir = (i == nx - 1 ? 0 : i + 1);
            int m = s0[i];
            int ml = s0[il];
            int mr = s0[ir];
            if (ml < m) m = ml;
            if (mr < m) m = mr;
            int cand = (m < inf_val ? m + 1 : inf_val);
            int hv = h[row + i];
            int v = hv < cand ? hv : cand;
            s1[i] = v;
            out[row + i] = v;
        }
        __syncthreads();
        int* tmp = s0; s0 = s1; s1 = tmp;
    }

    size_t last_row = (size_t)(ny - 1) * nx;
    for (int i = tid; i < nx; i += bdim) {
        s0[i] = h[last_row + i];
    }
    __syncthreads();

    for (int j = ny - 2; j >= 0; --j) {
        size_t row = (size_t)j * nx;
        for (int i = tid; i < nx; i += bdim) {
            int il = (i == 0 ? nx - 1 : i - 1);
            int ir = (i == nx - 1 ? 0 : i + 1);
            int m = s0[i];
            int ml = s0[il];
            int mr = s0[ir];
            if (ml < m) m = ml;
            if (mr < m) m = mr;
            int cand = (m < inf_val ? m + 1 : inf_val);
            int hv = h[row + i];
            int v = hv < cand ? hv : cand;
            s1[i] = v;
            if (v < out[row + i]) out[row + i] = v;
        }
        __syncthreads();
        int* tmp = s0; s0 = s1; s1 = tmp;
    }
}

__global__ void remap_gauss_masked_indexed(int n, const double* __restrict__ clat, const double* __restrict__ clon,
                                           const unsigned char* __restrict__ want,
                                           int nx, int ny, const double* __restrict__ slat, double lon0, double dlon,
                                           const unsigned char* __restrict__ stype,
                                           int nf, const double* __restrict__ src, int categorical, int maxr,
                                           const int* __restrict__ start_ring, int multi_plane,
                                           double* __restrict__ out, int* __restrict__ how) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double d2r = 0.017453292519943295;
    double lat = clat[c] / d2r, lon = clon[c] / d2r;
    unsigned char w = want[c];
    double x = (lon - lon0) / dlon;
    x -= floor(x / nx) * nx;
    int i0 = (int)floor(x);
    double fx = x - i0;
    i0 = wrapi_idx(i0, nx);
    int i1 = wrapi_idx(i0 + 1, nx);
    bool desc = slat[0] > slat[ny - 1];
    int j0, j1; double fy;
    double top = desc ? slat[0] : slat[ny - 1], bot = desc ? slat[ny - 1] : slat[0];
    if (lat >= top) { j0 = j1 = desc ? 0 : ny - 1; fy = 0.0; }
    else if (lat <= bot) { j0 = j1 = desc ? ny - 1 : 0; fy = 0.0; }
    else {
        int lo = 0, hi = ny - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            bool above = desc ? (slat[mid] >= lat) : (slat[mid] <= lat);
            if (above) lo = mid; else hi = mid;
        }
        j0 = lo; j1 = hi;
        fy = (lat - slat[j0]) / (slat[j1] - slat[j0]);
    }
    int pi[4] = {i0, i1, i0, i1}, pj[4] = {j0, j0, j1, j1};
    double pw[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    double wsum = 0.0;
    if (!categorical) {
        for (int k = 0; k < 4; ++k) {
            if (!(stype[(size_t)pj[k] * nx + pi[k]] & w)) pw[k] = 0.0;
            wsum += pw[k];
        }
    }
    if (wsum > 0.0) {
        for (int f = 0; f < nf; ++f) {
            const double* s = src + (size_t)f * nx * ny;
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) if (pw[k] > 0.0) acc += pw[k] * s[(size_t)pj[k] * nx + pi[k]];
            out[(size_t)f * n + c] = acc / wsum;
        }
        how[c] = 0;
        return;
    }
    int ic = fx < 0.5 ? i0 : i1, jc = fy < 0.5 ? j0 : j1;
    int plane = 0;
    if (multi_plane) {
        plane = (w == 1) ? 0 : ((w == 2) ? 1 : 2);
    }
    int r0 = start_ring[(size_t)plane * nx * ny + (size_t)jc * nx + ic];
    if (r0 > maxr) {
        for (int f = 0; f < nf; ++f) out[(size_t)f * n + c] = __longlong_as_double(0x7ff8000000000000ULL);
        how[c] = 2;
        return;
    }
    double la = clat[c], lo = clon[c];
    double best = 1e300; int bi = -1, bj = -1; int found_ring = -1;
    for (int r = r0; r <= maxr; ++r) {
        if (found_ring >= 0 && r > found_ring + 1) break;
        for (int dj = -r; dj <= r; ++dj) {
            int j = jc + dj;
            if (j < 0 || j >= ny) continue;
            int step = (dj == -r || dj == r || r == 0) ? 1 : (2 * r);
            for (int di = -r; di <= r; di += step) {
                int i = wrapi_idx(ic + di, nx);
                if (!(stype[(size_t)j * nx + i] & w)) continue;
                double d = chord2_idx(la, lo, slat[j] * d2r, (lon0 + i * dlon) * d2r);
                if (d < best) { best = d; bi = i; bj = j; }
                if (found_ring < 0) found_ring = r;
            }
        }
    }
    if (bi < 0) {
        for (int f = 0; f < nf; ++f) out[(size_t)f * n + c] = __longlong_as_double(0x7ff8000000000000ULL);
        how[c] = 2;
        return;
    }
    for (int f = 0; f < nf; ++f) out[(size_t)f * n + c] = src[(size_t)f * nx * ny + (size_t)bj * nx + bi];
    how[c] = 1;
}

}  // extern "C"
"""


START_FAST_ENV = "WOOF_GFS_V17_START_FAST"


def _start_speed_enabled() -> bool:
    """The faster start build: indexed ring search, land-only categorical remap, ozone in slabs.

    Its own switch, ``WOOF_GFS_V17_START_FAST`` (experimental): ``1`` builds the start the faster way on any run,
    ``0`` builds it the way 3.0.8 did. Unset, it follows ``GPUWM_FWD_SPEED`` as in 3.0.9 (faster only in fast mode),
    so a plain run builds its start exactly as before: the two builds are meant to write the same bytes, and that
    is not yet measured on a full start (sha256 of the start files with the switch at 0 and 1).
    """
    raw = os.environ.get(START_FAST_ENV, "").strip().lower()
    if raw == "":
        return os.environ.get("GPUWM_FWD_SPEED", "").strip().lower() in ("1", "true", "yes", "on")
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{START_FAST_ENV} must be 0 or 1, got {raw!r}")


def _indexed_remap_enabled() -> bool:
    default = "1" if _start_speed_enabled() else "0"
    return os.environ.get("WOOF_GFS_V17_START_INDEXED", default).strip().lower() not in ("0", "false", "no", "off")


def _ozone_slab_cells() -> int:
    raw = os.environ.get("WOOF_GFS_V17_OZONE_SLAB", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    if not _start_speed_enabled():
        return 1 << 62   # one slab: the whole mesh in one launch, as in 3.0.8
    return OZONE_SLAB_CELLS


def _current_device_id(cp) -> int:
    try:
        return int(cp.cuda.runtime.getDevice())
    except Exception:
        return -1


def _module(precision="double"):
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    dev_id = _current_device_id(cp)
    key = (id(cp.RawModule), dev_id, precision) if dev_id >= 0 else None
    if key is not None:
        cached = _MODULE_CACHE.get(key)
        if cached is not None:
            _mod, c_src, c_opts = cached
            record_module('gfs_v17:gfs_v17_start:_module', source=c_src, options=c_opts, module=_mod)
            return _mod
    src = KERNELS.read_text(encoding="utf-8")
    real = "double" if precision == "double" else "float"
    # strict numerics: no fused multiply-add, so the double path rounds as the -ffp-contract=off Fortran does
    opts = (f"-DGFS_V17_START_REAL={real}", "--fmad=false") if precision == "double" else (f"-DGFS_V17_START_REAL={real}",)
    _mod = cp.RawModule(code=src, options=opts)
    record_module('gfs_v17:gfs_v17_start:_module', source=src, options=opts, module=_mod)
    if key is not None:
        _MODULE_CACHE[key] = (_mod, src, opts)
    return _mod


def _indexed_module():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    dev_id = _current_device_id(cp)
    key = (id(cp.RawModule), dev_id) if dev_id >= 0 else None
    opts = ("--fmad=false",)
    if key is not None:
        cached = _INDEXED_MODULE_CACHE.get(key)
        if cached is not None:
            record_module('gfs_v17:gfs_v17_start:_indexed_module', source=_INDEXED_REMAP_CUDA_SRC, options=opts, module=cached)
            return cached
    _mod = cp.RawModule(code=_INDEXED_REMAP_CUDA_SRC, options=opts)
    record_module('gfs_v17:gfs_v17_start:_indexed_module', source=_INDEXED_REMAP_CUDA_SRC, options=opts, module=_mod)
    if key is not None:
        _INDEXED_MODULE_CACHE[key] = _mod
    return _mod


def compute_start_ring(eligible: np.ndarray) -> np.ndarray:
    """Exact periodic-longitude chessboard (L_inf) distance from every (j, i) to the nearest True cell.

    Returns int32 array of shape (ny, nx); empty masks return max(nx, ny) + 1 everywhere.
    Fast O(ny * nx) two-pass exact DP: skips all-False and all-True rows during the horizontal pass.
    """
    elig = np.asarray(eligible, dtype=bool)
    if elig.ndim != 2:
        raise ValueError(f"eligible must be 2-D, got shape {elig.shape}")
    ny, nx = elig.shape
    inf = np.int32(max(nx, ny) + 1)
    if ny == 0 or nx == 0:
        return np.empty((ny, nx), dtype=np.int32)
    row_any = elig.any(axis=1)
    if not row_any.any():
        return np.full((ny, nx), inf, dtype=np.int32)

    h = np.full((ny, nx), inf, dtype=np.int32)
    row_all = elig.all(axis=1)
    h[row_all] = 0
    mixed = np.flatnonzero(row_any & ~row_all)
    if mixed.size:
        idx = np.arange(2 * nx, dtype=np.int32)
        sub = elig[mixed]
        sub2 = np.concatenate((sub, sub), axis=1)
        left_pos = np.where(sub2, idx, -inf)
        np.maximum.accumulate(left_pos, axis=1, out=left_pos)
        d_left = idx[nx:] - left_pos[:, nx:]
        rev_pos = np.where(sub2[:, ::-1], idx, -inf)
        np.maximum.accumulate(rev_pos, axis=1, out=rev_pos)
        d_right = ((2 * nx - 1) - rev_pos[:, ::-1])[:, :nx] - idx[:nx]
        hm = np.minimum(d_left, d_right)
        np.minimum(hm, inf, out=hm)
        h[mixed] = hm

    d_top = h.copy()
    tmp = np.empty(nx, dtype=np.int32)
    for j in range(1, ny):
        p = d_top[j - 1]
        if nx > 2:
            np.minimum(p[:-2], p[2:], out=tmp[1:-1])
            tmp[0] = p[-1] if p[-1] < p[1] else p[1]
            tmp[-1] = p[-2] if p[-2] < p[0] else p[0]
        elif nx == 2:
            tmp[0], tmp[1] = p[1], p[0]
        else:
            tmp[0] = p[0]
        np.minimum(tmp, p, out=tmp)
        tmp += 1
        np.minimum(d_top[j], tmp, out=d_top[j])

    d_bot = h
    for j in range(ny - 2, -1, -1):
        p = d_bot[j + 1]
        if nx > 2:
            np.minimum(p[:-2], p[2:], out=tmp[1:-1])
            tmp[0] = p[-1] if p[-1] < p[1] else p[1]
            tmp[-1] = p[-2] if p[-2] < p[0] else p[0]
        elif nx == 2:
            tmp[0], tmp[1] = p[1], p[0]
        else:
            tmp[0] = p[0]
        np.minimum(tmp, p, out=tmp)
        tmp += 1
        np.minimum(d_bot[j], tmp, out=d_bot[j])

    np.minimum(d_top, d_bot, out=d_top)
    return d_top


def _gpu_start_ring(cp, imod, g_type, stype_2d_host, nx: int, ny: int, want_masks: tuple[int, ...], maxr: int):
    """Build 1-plane or multi-plane exact periodic chessboard start_ring on GPU (CPU fallback if nx > 6000)."""
    n_planes = len(want_masks)
    inf_val = max(nx, ny) + 1
    if nx <= _GPU_CHESSBOARD_MAX_NX:
        h_buf = cp.empty(nx * ny, dtype=cp.int32)
        out = cp.empty((n_planes, ny, nx), dtype=cp.int32)
        k_h = imod.get_function("chessboard_horiz_pass")
        k_v = imod.get_function("chessboard_vert_pass")
        h_block = 256
        h_grid = ((ny + h_block - 1) // h_block,)
        v_block = min(512, max(32, nx))
        smem = 2 * nx * 4
        for p_idx, wmask in enumerate(want_masks):
            k_h(h_grid, (h_block,), (np.int32(nx), np.int32(ny), g_type, np.uint8(wmask), np.int32(inf_val), h_buf))
            k_v((1,), (v_block,), (np.int32(nx), np.int32(ny), h_buf, np.int32(inf_val), out[p_idx]), shared_mem=smem)
        return out.ravel()
    if stype_2d_host is None:
        stype_2d_host = cp.asnumpy(g_type).reshape(ny, nx)
    planes = [compute_start_ring((stype_2d_host & np.uint8(wmask)) != 0) for wmask in want_masks]
    return cp.asarray(np.stack(planes, axis=0).ravel(), dtype=cp.int32)


def remap_gauss_masked_cpu(clat: np.ndarray, clon: np.ndarray, want: np.ndarray,
                           slat: np.ndarray, lon0: float, dlon: float,
                           stype_2d: np.ndarray, src_fields: np.ndarray,
                           categorical: bool = False, maxr: int | None = None,
                           *, indexed: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU implementation of ``remap_gauss_masked`` (bit-identical semantics to ``gfs_v17_start.cu``).

    Vectorizes the masked bilinear path over all cells and uses the exact periodic chessboard
    ``start_ring`` index + direct perimeter loop for fallback / categorical cells when ``indexed=True``.
    """
    clat = np.asarray(clat, dtype=np.float64)
    clon = np.asarray(clon, dtype=np.float64)
    want = np.asarray(want, dtype=np.uint8)
    slat = np.asarray(slat, dtype=np.float64)
    stype_2d = np.asarray(stype_2d, dtype=np.uint8)
    ny, nx = stype_2d.shape
    src = np.asarray(src_fields, dtype=np.float64).reshape(-1, ny * nx)
    nf = src.shape[0]
    n = clat.size
    if maxr is None:
        maxr = max(nx, ny)

    lat = clat / _D2R
    lon = clon / _D2R
    x = (lon - lon0) / dlon
    x = x - np.floor(x / nx) * nx
    i0_f = np.floor(x)
    fx = x - i0_f
    i0 = np.mod(i0_f.astype(np.int64), nx).astype(np.int32)
    i1 = np.mod(i0 + 1, nx).astype(np.int32)

    desc = bool(slat[0] > slat[ny - 1])
    top = slat[0] if desc else slat[ny - 1]
    bot = slat[ny - 1] if desc else slat[0]
    j0 = np.empty(n, dtype=np.int32)
    j1 = np.empty(n, dtype=np.int32)
    fy = np.zeros(n, dtype=np.float64)

    ge_top = lat >= top
    le_bot = (~ge_top) & (lat <= bot)
    mid = ~(ge_top | le_bot)
    top_idx = 0 if desc else ny - 1
    bot_idx = ny - 1 if desc else 0
    j0[ge_top] = j1[ge_top] = top_idx
    j0[le_bot] = j1[le_bot] = bot_idx
    if mid.any():
        lat_m = lat[mid]
        if desc:
            asc_slat = slat[::-1]
            pos = np.searchsorted(asc_slat, lat_m, side="left")
            lo_m = np.clip((ny - 1) - pos, 0, ny - 2).astype(np.int32)
            fix_up = (lo_m > 0) & (slat[lo_m] < lat_m)
            lo_m[fix_up] -= 1
            fix_dn = (lo_m < ny - 2) & (slat[lo_m + 1] >= lat_m)
            lo_m[fix_dn] += 1
        else:
            lo_m = np.clip(np.searchsorted(slat, lat_m, side="right") - 1, 0, ny - 2).astype(np.int32)
        hi_m = lo_m + 1
        j0[mid] = lo_m
        j1[mid] = hi_m
        fy[mid] = (lat_m - slat[lo_m]) / (slat[hi_m] - slat[lo_m])

    out = np.empty((nf, n), dtype=np.float64)
    how = np.empty(n, dtype=np.int32)
    stype_flat = stype_2d.ravel()

    if not categorical:
        idx0 = j0.astype(np.int64) * nx + i0
        idx1 = j0.astype(np.int64) * nx + i1
        idx2 = j1.astype(np.int64) * nx + i0
        idx3 = j1.astype(np.int64) * nx + i1
        w0 = np.where((stype_flat[idx0] & want) != 0, (1.0 - fx) * (1.0 - fy), 0.0)
        w1 = np.where((stype_flat[idx1] & want) != 0, fx * (1.0 - fy), 0.0)
        w2 = np.where((stype_flat[idx2] & want) != 0, (1.0 - fx) * fy, 0.0)
        w3 = np.where((stype_flat[idx3] & want) != 0, fx * fy, 0.0)
        wsum = ((w0 + w1) + w2) + w3
        bil = wsum > 0.0
        if bil.any():
            b_idx = np.flatnonzero(bil)
            bi0, bi1, bi2, bi3 = idx0[b_idx], idx1[b_idx], idx2[b_idx], idx3[b_idx]
            bw0, bw1, bw2, bw3 = w0[b_idx], w1[b_idx], w2[b_idx], w3[b_idx]
            bws = wsum[b_idx]
            for f in range(nf):
                sf = src[f]
                acc = np.zeros(b_idx.size, dtype=np.float64)
                m0 = bw0 > 0.0
                if m0.any():
                    acc[m0] += bw0[m0] * sf[bi0[m0]]
                m1 = bw1 > 0.0
                if m1.any():
                    acc[m1] += bw1[m1] * sf[bi1[m1]]
                m2 = bw2 > 0.0
                if m2.any():
                    acc[m2] += bw2[m2] * sf[bi2[m2]]
                m3 = bw3 > 0.0
                if m3.any():
                    acc[m3] += bw3[m3] * sf[bi3[m3]]
                out[f, b_idx] = acc / bws
            how[b_idx] = 0
        fb = np.flatnonzero(~bil)
    else:
        fb = np.arange(n, dtype=np.int64)

    if fb.size == 0:
        return out, how

    ic_all = np.where(fx[fb] < 0.5, i0[fb], i1[fb])
    jc_all = np.where(fy[fb] < 0.5, j0[fb], j1[fb])
    ring_maps: dict[int, np.ndarray] = {}
    if indexed:
        for wval in np.unique(want[fb]):
            ring_maps[int(wval)] = compute_start_ring((stype_2d & np.uint8(wval)) != 0)

    slat_rad = slat * _D2R
    slon_rad = (lon0 + np.arange(nx, dtype=np.float64) * dlon) * _D2R
    cos_slat = np.cos(slat_rad)
    sin_slat = np.sin(slat_rad)
    cos_slon = np.cos(slon_rad)
    sin_slon = np.sin(slon_rad)

    for idx_k in range(fb.size):
        c = int(fb[idx_k])
        ic = int(ic_all[idx_k])
        jc = int(jc_all[idx_k])
        w = int(want[c])
        r0 = int(ring_maps[w][jc, ic]) if indexed else 0
        if r0 > maxr:
            out[:, c] = np.nan
            how[c] = 2
            continue
        la = float(clat[c])
        lo = float(clon[c])
        cl = float(np.cos(la))
        x1, y1, z1 = cl * float(np.cos(lo)), cl * float(np.sin(lo)), float(np.sin(la))
        best = 1e300
        bi = -1
        bj = -1
        found_ring = -1
        for r in range(r0, maxr + 1):
            if found_ring >= 0 and r > found_ring + 1:
                break
            if indexed:
                j_lo = max(0, jc - r)
                j_hi = min(ny - 1, jc + r)
                for j in range(j_lo, j_hi + 1):
                    row_off = j * nx
                    dj = j - jc
                    c2_lat = float(cos_slat[j])
                    z2 = float(sin_slat[j])
                    dz = z1 - z2
                    dz2 = dz * dz
                    if dj == -r or dj == r or r == 0:
                        for di in range(-r, r + 1):
                            i = (ic + di) % nx
                            if not (int(stype_flat[row_off + i]) & w):
                                continue
                            dx = x1 - c2_lat * float(cos_slon[i])
                            dy = y1 - c2_lat * float(sin_slon[i])
                            d = dx * dx + dy * dy + dz2
                            if d < best:
                                best = d
                                bi = i
                                bj = j
                            if found_ring < 0:
                                found_ring = r
                    else:
                        for di in (-r, r):
                            i = (ic + di) % nx
                            if not (int(stype_flat[row_off + i]) & w):
                                continue
                            dx = x1 - c2_lat * float(cos_slon[i])
                            dy = y1 - c2_lat * float(sin_slon[i])
                            d = dx * dx + dy * dy + dz2
                            if d < best:
                                best = d
                                bi = i
                                bj = j
                            if found_ring < 0:
                                found_ring = r
            else:
                for dj in range(-r, r + 1):
                    j = jc + dj
                    if j < 0 or j >= ny:
                        continue
                    edge_row = (dj == -r or dj == r)
                    row_off = j * nx
                    c2_lat = float(cos_slat[j])
                    z2 = float(sin_slat[j])
                    dz = z1 - z2
                    dz2 = dz * dz
                    for di in range(-r, r + 1):
                        if not edge_row and di != -r and di != r:
                            continue
                        i = (ic + di) % nx
                        if not (int(stype_flat[row_off + i]) & w):
                            continue
                        dx = x1 - c2_lat * float(cos_slon[i])
                        dy = y1 - c2_lat * float(sin_slon[i])
                        d = dx * dx + dy * dy + dz2
                        if d < best:
                            best = d
                            bi = i
                            bj = j
                        if found_ring < 0:
                            found_ring = r
        if bi < 0:
            out[:, c] = np.nan
            how[c] = 2
        else:
            out[:, c] = src[:, bj * nx + bi]
            how[c] = 1
    return out, how


# ------------------------------------------------------------------------------------------------ noahmptable.tbl
def read_noahmp_table(path):
    """The values the cold start reads, from noahmptable.tbl's MODIS (IGBP) and STATSGO groups, as noahmp_tables reads them."""
    text = Path(path).read_text()
    groups = {}
    for m in re.finditer(r"&(\w+)(.*?)\n\s*/", text, re.S):
        body = "\n".join(line.split("!")[0] for line in m.group(2).splitlines())
        vals = {}
        for km in re.finditer(r"([A-Za-z_][\w]*)\s*=\s*(.*?)(?=(?:[A-Za-z_][\w]*\s*=)|\Z)", body, re.S):
            raw = [t for t in re.split(r"[,\s]+", km.group(2).strip()) if t]
            out = []
            for t in raw:
                if "*" in t and not t.startswith("'"):
                    k, v = t.split("*", 1)
                    out.extend([v] * int(k))
                else:
                    out.append(t)
            vals[km.group(1).upper()] = out
        groups[m.group(1).lower()] = vals
    veg = groups["noahmp_modis_parameters"]
    cat = groups.get("noahmp_modis_veg_categories", {})
    soil = groups["noahmp_soil_stas_parameters"]
    mvt = 30
    num = lambda xs: np.array([float(x.replace("d", "e").replace("D", "e")) for x in xs], dtype=np.float64)
    nveg = int(float(cat.get("NVEG", veg.get("NVEG", ["20"]))[0]))
    laim = np.zeros((12, mvt))
    for i, mon in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")):
        laim[i, :nveg] = num(veg["LAI_" + mon])[:nveg]
    sla = np.zeros(mvt); sla[:nveg] = num(veg["SLA"])[:nveg]
    flags = {k: int(float(veg[k.upper()][0])) for k in ("isurban", "iswater", "isbarren", "isice")}
    soilv = {k: num(soil[k]) for k in ("BB", "MAXSMC", "WLTSMC", "SATDW", "SATDK", "SATPSI")}
    return {"mvt": mvt, "nveg": nveg, "laim": laim, "sla": sla, **flags,
            "bexp": soilv["BB"], "smcmax": soilv["MAXSMC"], "smcwlt": soilv["WLTSMC"],
            "dwsat": soilv["SATDW"], "dksat": soilv["SATDK"], "psisat": soilv["SATPSI"]}


# ------------------------------------------------------------------------------------------------ glacier and porosity
def glacier_vtype(table) -> int:
    """The vegetation type Noah-MP treats as permanent ice (noahmptable.tbl ISICE; 15 in the IGBP/MODIS table)."""
    return int(table["isice"]) if table and "isice" in table else 15


def split_glacier_points(stype: np.ndarray, vtype: np.ndarray, ice_vtype: int) -> np.ndarray:
    """Source class bits with every land point of vegetation type ``ice_vtype`` moved from LAND to LANDICE."""
    vt = np.rint(np.nan_to_num(np.asarray(vtype, dtype=np.float64), nan=0.0)).reshape(stype.shape)
    out = np.asarray(stype, dtype=np.uint8).copy()
    out[(out == LAND) & (vt == ice_vtype)] = LANDICE
    return out


POROSITY_SLACK = 1e-6


def clamp_soil_to_porosity(smc, slc, vtype, stype, is_land, table):
    """Total soil moisture of every non-glacier land cell held at or below its soil type's porosity (MAXSMC; 0.45 on
    urban cells, as the cold start and Noah-MP take it), liquid at or below total.  Returns (smc, slc, cells changed).

    THE BREAKAGE THIS PREVENTS: Noah-MP's soil water step starts from a column above porosity and makes soil moisture
    above 1 within about ten steps (60 and 15 km, GFS 8 Dec 2026 00Z, before the glacier class split); the run stops
    on the soil range check.  After the split it guards the other way a cell can start above its porosity: a soil
    type at the cell wetter than the porosity of the soil type at the source points.  A column within a millionth of
    its porosity keeps its value: the analysis stores a saturated column's porosity in binary32, a hair above the
    table's binary64 value (0.43900001 for 0.439 at 688 cells of the 60 km mesh, GFS 8 Dec 2026 00Z), and Noah-MP has
    always run from it."""
    smc = np.array(smc, dtype=np.float64, copy=True)
    slc = np.array(slc, dtype=np.float64, copy=True)
    vtype = np.asarray(vtype).astype(np.int64)
    stype = np.asarray(stype).astype(np.int64)
    smcmax_t = np.asarray(table["smcmax"], dtype=np.float64)
    soil = is_land & (vtype != glacier_vtype(table)) & (stype >= 1) & (stype <= smcmax_t.size)
    cap = np.full(smc.shape[-1], np.inf)
    cap[soil] = smcmax_t[stype[soil] - 1]
    cap[soil & (vtype == int(table["isurban"]))] = 0.45
    over = smc > cap[None, :] + POROSITY_SLACK
    changed = int(over.any(axis=0).sum())
    smc = np.where(over, cap[None, :], smc)
    slc = np.where(over & (slc > smc), smc, slc)
    return smc, slc, changed


#: Noah-MP's own frozen-soil constants (module_sf_noahmplsm.F90 TFRZ, HFUS and GRAV, as kernels/noahmp_gfs and
#: core/noahmp_thermal.py carry them): PHASECHANGE's supercooled-water limit under GFS v17's iopt_frz 1.
NOAHMP_TFRZ = 273.16
NOAHMP_HFUS = 0.3336e06
NOAHMP_GRAV = 9.80616
#: ``source`` starts Noah-MP from the analysis's own liquid soil water, as ccpp's cold start does (NOAA's start as
#: written, and the start of every woof through 3.0.18); ``noahmp`` partitions it by Noah-MP's rule.  Unset, a
#: run partitions it, and strict numerics (NOAA's code as written, the proof mode) keeps the analysis's split.
SOIL_LIQUID_ENV = "WOOF_GFS_V17_SOIL_LIQUID"


def soil_liquid_mode() -> str:
    """``noahmp`` (the default) or ``source``, from :data:`SOIL_LIQUID_ENV`; unset under strict numerics, ``source``."""
    raw = os.environ.get(SOIL_LIQUID_ENV, "").strip().lower()
    if raw == "":
        from woof.core import regional_speed
        return "source" if regional_speed.strict_requested() else "noahmp"
    if raw == "noahmp":
        return "noahmp"
    if raw == "source":
        return "source"
    raise ValueError(f"{SOIL_LIQUID_ENV}={raw!r}: the values are noahmp (the default) and source")


def partition_soil_water(stc, smc, slc, vtype, stype, is_land, table, frz=1):
    """Each soil layer's water split into liquid and ice by Noah-MP's own frozen-soil rule at the start's temperature:
    all of it liquid at or above TFRZ, and below TFRZ at most the supercooled limit PHASECHANGE allows under GFS v17's
    iopt_frz 1 (smcmax (smp / psisat) ** (-1 / bexp), smp = HFUS (TFRZ - T) / (GRAV T)).  Temperature and total water
    are kept; liquid already under the limit is kept.  Glacier cells (all ice) and cells without soil parameters are
    left as they are.  Under frz 2 (Noah-MP's Koren form, an opt-in option word) the frozen soil keeps the
    analysis's liquid, which is Koren's too; only ice above TFRZ is melted.
    Returns (slc, {"frozen_cells", "thawed_cells", "layers_changed"}).

    THE BREAKAGE THIS PREVENTS (gfs_v17 at 60 km from GFS 16 Dec 2026 12Z, gpuwm 3.0.16): the operational analysis
    is GFS v16's Noah, whose supercooled-water form (Koren's FRH2O) leaves more liquid in frozen soil than Noah-MP's
    limit.  The cold start kept it, so Noah-MP's first PHASECHANGE froze the excess and its latent heat warmed the
    soil toward 0 C in one step: under snow the top layer warmed 5 K or more in the first hour at 5,676 cells (mean
    261.5 to 267.8 K), and the 1 m bottom layer by up to 7 K.  The analysis's ice in soil above freezing was melted
    the same way and cooled 1,552 cells' top layer by more than 1 K.  No conduction moves heat that fast; it was the
    start, not the weather."""
    stc = np.asarray(stc, dtype=np.float64)
    smc = np.asarray(smc, dtype=np.float64)
    slc = np.array(slc, dtype=np.float64, copy=True)
    vtype = np.asarray(vtype).astype(np.int64)
    stype = np.asarray(stype).astype(np.int64)
    bexp_t = np.asarray(table["bexp"], dtype=np.float64)
    soil = np.asarray(is_land, dtype=bool) & (vtype != glacier_vtype(table)) & (stype >= 1) & (stype <= bexp_t.size)
    pick = np.clip(stype, 1, bexp_t.size) - 1
    bexp = bexp_t[pick]
    psisat = np.asarray(table["psisat"], dtype=np.float64)[pick]
    smcmax = np.where(vtype == int(table["isurban"]), 0.45, np.asarray(table["smcmax"], dtype=np.float64)[pick])
    usable = soil & (bexp > 0) & (psisat > 0) & (smcmax > 0)
    cold = usable[None, :] & (stc < NOAHMP_TFRZ)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        smp = NOAHMP_HFUS * (NOAHMP_TFRZ - stc) / (NOAHMP_GRAV * stc)
        limit = smcmax[None, :] * (smp / psisat[None, :]) ** (-1.0 / bexp[None, :])
    freeze = cold & (slc > limit) & (int(frz) == 1)
    thaw = usable[None, :] & (stc >= NOAHMP_TFRZ) & (slc < smc)
    slc = np.where(freeze, limit, np.where(thaw, smc, slc))
    return slc, {"frozen_cells": int(freeze.any(axis=0).sum()), "thawed_cells": int(thaw.any(axis=0).sum()),
                 "layers_changed": int((freeze | thaw).sum())}


# ------------------------------------------------------------------------------------------------ Noah-MP cold start
def noahmp_cold_start(inputs, table, month, precision="double"):
    """GPU Noah-MP cold start.  ``inputs``: dict of numpy arrays landfrac, tsfcl, snowd, canopy, weasd, vtype, stype,
    tg3 (n,), stc, smc, slc (4, n).  Returns a dict of numpy outputs (layered ones as (layers, n)); stc/smc/slc and
    weasd come back as the block leaves them."""
    import cupy as cp
    dt = np.float64 if precision == "double" else np.float32
    mod = _module(precision)
    k = mod.get_function("noahmp_cold_start")
    n = int(inputs["landfrac"].shape[0])
    d = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=dt))
    di = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.int32))
    io = {name: d(inputs[name]) for name in ("stc", "smc", "slc", "weasd")}
    outs = {name: cp.empty(n, dtype=dt) for name in NOAHMP_SCALARS}
    lay = {name: cp.empty((m, n), dtype=dt) for name, m in NOAHMP_LAYERED}
    err = cp.zeros(1, dtype=np.int32)
    args = [np.int32(n), np.int32(month), np.int32(table["mvt"]), dt(CON_T0C),
            np.int32(table["isbarren"]), np.int32(table["isice"]), np.int32(table["isurban"]), np.int32(table["iswater"]),
            d(table["laim"]), d(table["sla"]), d(table["bexp"]), d(table["smcmax"]), d(table["smcwlt"]),
            d(table["dwsat"]), d(table["dksat"]), d(table["psisat"]), d(ZS), d(DZS),
            d(inputs["landfrac"]), d(inputs["tsfcl"]), d(inputs["snowd"]), d(inputs["canopy"]), io["weasd"],
            di(inputs["vtype"]), di(inputs["stype"]), d(inputs["tg3"]), io["stc"], io["smc"], io["slc"]]
    args += [outs[name] for name in NOAHMP_SCALARS[:-1]]
    args += [outs["snowxy"]] + [lay[name] for name, _ in NOAHMP_LAYERED] + [err]
    block = 128
    k(((n + block - 1) // block,), (block,), tuple(args))
    cp.cuda.Stream.null.synchronize()
    result = {name: cp.asnumpy(v) for name, v in outs.items()}
    result.update({name: cp.asnumpy(v) for name, v in lay.items()})
    result.update({name: cp.asnumpy(v) for name, v in io.items()})
    result["errflg"] = int(err.get()[0])
    return result


# ------------------------------------------------------------------------------------------------ WPS intermediate
def read_wps_intermediate(path, field):
    """(levels Pa, slabs (nlev, ny, nx) float32, lat0, dlat, lon0, dlon) of one field of a WPS intermediate file."""
    raw = Path(path).read_bytes()
    pos, end = 0, len(raw)
    endian = ">" if struct.unpack(">i", raw[:4])[0] == 4 else "<"

    def record():
        nonlocal pos
        (size,) = struct.unpack(endian + "i", raw[pos:pos + 4])
        body = raw[pos + 4:pos + 4 + size]
        pos += size + 8
        return body

    levels, slabs, geo = [], [], None
    while pos < end:
        record()  # version
        h = record()
        name = h[24 + 4 + 32:24 + 4 + 32 + 9].decode().strip()
        xlvl = struct.unpack(endian + "f", h[24 + 4 + 32 + 9 + 25 + 46:24 + 4 + 32 + 9 + 25 + 46 + 4])[0]
        nx, ny, iproj = struct.unpack(endian + "3i", h[-12:])
        p = record()
        record()  # is_wind_grid_rel
        data = record()
        if name != field:
            continue
        if iproj != 0:
            raise ValueError(f"{path}: {field} is on projection {iproj}; the start door reads the lat-lon GFS grid")
        lat0, lon0, dlat, dlon = struct.unpack(endian + "4f", p[8:24])
        geo = (float(lat0), float(dlat), float(lon0), float(dlon), nx, ny)
        levels.append(float(xlvl))
        slabs.append(np.frombuffer(data, dtype=endian + "f4").reshape(ny, nx).astype(np.float32))
    if not levels:
        raise ValueError(f"{path} holds no {field}")
    order = np.argsort(levels)[::-1]
    return np.array(levels)[order], np.stack([slabs[i] for i in order]), geo


def decode_ozone(grib, workdir, met_intermediate, date):
    """O3MR of a GFS pgrb2 analysis through the engine's Rust decoder (WPS intermediate)."""
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    vt = workdir / f"Vtable.GFS-O3MR.{token}"
    vt.write_text(O3_VTABLE)
    out = workdir / f"O3:{date[:13]}"
    tmp = workdir / f".O3:{date[:13]}.{token}.part"
    try:
        subprocess.run([str(met_intermediate), "--vtable", str(vt), "--date", date, "--map-source", "ncep-gfs",
                        "--out", str(tmp), str(grib)], check=True, capture_output=True, text=True)
        tmp.replace(out)
    finally:
        vt.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    return out


# ------------------------------------------------------------------------------------------------ fix-file tiles
def remap_tiles_categorical(files, var, lat, lon, is_land, dres=0.1, maxr=512):
    """A categorical GFS fix field on its cubed-sphere tiles (``geolat``/``geolon`` beside ``var``, missing <= 0) to
    the mesh's land cells: the tiles' points binned on the card onto a ``dres`` raster, then the nearest bin with a
    value (land) for every land cell.  Water cells get 0.  Returns (values (n,), cells that found none)."""
    import cupy as cp
    from netCDF4 import Dataset
    from woof.io.netcdf_serialization import netcdf4_session
    n = lat.size
    land_idx = np.flatnonzero(is_land)
    if land_idx.size == 0:
        return np.zeros(n, dtype=np.float64), 0
    plat, plon, pval = [], [], []
    for path in sorted(files):
        with netcdf4_session(), Dataset(path) as d:
            d.set_auto_mask(False)
            plat.append(np.asarray(d["geolat"][:], np.float32).ravel())
            plon.append(np.asarray(d["geolon"][:], np.float32).ravel())
            v = d[var]
            pval.append(np.asarray(v[0] if v.ndim == 3 else v[:], np.float32).ravel())
    plat, plon, pval = (np.concatenate(x) for x in (plat, plon, pval))
    mod = _module("double")
    nx, ny = int(round(360.0 / dres)), int(round(180.0 / dres))
    grid = cp.zeros(nx * ny, dtype=cp.float64)
    gtype = cp.full(nx * ny, SEA, dtype=cp.uint8)
    block = 256
    # deterministic binning: the last tile point of a bin wins (raster_points let the GPU's write order decide)
    winner = cp.full(nx * ny, -1, dtype=cp.int32)
    g_pval = cp.asarray(pval)
    mod.get_function("raster_points_winner")(((plat.size + block - 1) // block,), (block,),
        (np.int32(plat.size), cp.asarray(plat), cp.asarray(plon), g_pval, np.int32(nx), np.int32(ny),
         np.float64(dres), winner))
    mod.get_function("raster_points_fill")(((nx * ny + block - 1) // block,), (block,),
        (np.int32(nx * ny), winner, g_pval, grid, gtype))
    slat = cp.asarray(-90.0 + dres * (np.arange(ny) + 0.5))
    if not _start_speed_enabled():
        # the 3.0.8 search over every cell (the default)
        out = cp.empty((1, n), dtype=cp.float64)
        how = cp.empty(n, dtype=cp.int32)
        want = cp.full(n, LAND, dtype=cp.uint8)
        mod.get_function("remap_gauss_masked")(((n + block - 1) // block,), (block,),
            (np.int32(n), cp.asarray(lat), cp.asarray(lon), want, np.int32(nx), np.int32(ny), slat,
             np.float64(dres / 2), np.float64(dres), gtype, np.int32(1), grid, np.int32(1), np.int32(maxr), out, how))
        values = np.where(is_land, np.rint(np.nan_to_num(cp.asnumpy(out[0]), nan=0.0)), 0.0)
        return values, int(((cp.asnumpy(how) == 2) & is_land).sum())
    # Land-only compaction (opt-in): both returned values and missing count mask explicitly by is_land, so
    # ocean cells (~71% of the globe) do not need nearest-land ring searches.
    n_land = int(land_idx.size)
    out_land = cp.empty((1, n_land), dtype=cp.float64)
    how_land = cp.empty(n_land, dtype=cp.int32)
    want_land = cp.full(n_land, LAND, dtype=cp.uint8)
    g_lat_land = cp.asarray(lat[land_idx])
    g_lon_land = cp.asarray(lon[land_idx])
    if _indexed_remap_enabled():
        imod = _indexed_module()
        start_ring = _gpu_start_ring(cp, imod, gtype, None, nx, ny, (LAND,), maxr)
        imod.get_function("remap_gauss_masked_indexed")(((n_land + block - 1) // block,), (block,),
            (np.int32(n_land), g_lat_land, g_lon_land, want_land, np.int32(nx), np.int32(ny), slat,
             np.float64(dres / 2), np.float64(dres), gtype, np.int32(1), grid, np.int32(1), np.int32(maxr),
             start_ring, np.int32(0), out_land, how_land))
    else:
        mod.get_function("remap_gauss_masked")(((n_land + block - 1) // block,), (block,),
            (np.int32(n_land), g_lat_land, g_lon_land, want_land, np.int32(nx), np.int32(ny), slat,
             np.float64(dres / 2), np.float64(dres), gtype, np.int32(1), grid, np.int32(1), np.int32(maxr),
             out_land, how_land))
    values = np.zeros(n, dtype=np.float64)
    values[land_idx] = np.rint(np.nan_to_num(cp.asnumpy(out_land[0]), nan=0.0))
    missing = int((cp.asnumpy(how_land) == 2).sum())
    return values, missing


# ------------------------------------------------------------------------------------------------ the door
def build_start(init, sfcanl, ozone_met, out, month, *, precision="double", table=None, orography=(),
                soil_color_tiles=(), log=print):
    """Write every gfs_v17 start and fixed field into ``out`` (a copy of the hex init with the mesh).  Returns the receipt."""
    if isinstance(month, bool) or not isinstance(month, int) or not (1 <= month <= 12):
        raise ValueError(f"gfs_v17_start: month must be an integer in 1..12, got {month!r}")
    import cupy as cp
    from netCDF4 import Dataset
    from woof.io.netcdf_serialization import netcdf4_session
    times = {}
    t0 = time.perf_counter()
    mod = _module("double")
    use_indexed = _indexed_remap_enabled()
    imod = _indexed_module() if use_indexed else None
    remap = imod.get_function("remap_gauss_masked_indexed") if use_indexed else mod.get_function("remap_gauss_masked")
    with netcdf4_session(), Dataset(init) as ds:
        lat = np.asarray(ds["latCell"][:], dtype=np.float64)
        lon = np.asarray(ds["lonCell"][:], dtype=np.float64)
        landmask = np.asarray(ds["landmask"][:]).astype(np.int32)
        # the mesh's own surface height (m above sea level)
        surface_height = np.asarray(ds["ter"][:], dtype=np.float64) if "ter" in ds.variables else None
        nlev = int(ds["rho"].shape[2])
    n = lat.size
    times["read_mesh_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    with netcdf4_session(), Dataset(sfcanl) as s:
        slat = np.asarray(s["grid_yt"][:], dtype=np.float64)
        slon = np.asarray(s["grid_xt"][:], dtype=np.float64)
        if np.ndim(s["lat"]) == 2 and abs(slat[0]) < 2 and slat.size > 1 and np.all(np.diff(slat) == 1):
            slat = np.asarray(s["lat"][:, 0], dtype=np.float64)
            slon = np.asarray(s["lon"][0, :], dtype=np.float64)
        names = sorted({row[1] for row in SURFACE_ROWS + CATEGORICAL_ROWS} | {"land"})
        # missing points (masked, NaN or the 9.99e20-class fill) become NaN and never feed a cell: THE BREAKAGE THIS
        # PREVENTS (15 km, 1 Dec): a land cell whose nearest land point had a fill vegetation type cast it to an int
        # index far outside the Noah-MP tables and the cold start read out of bounds (cudaErrorIllegalAddress)
        fields = {}
        for v in names:
            raw = np.ma.masked_invalid(np.ma.asarray(s[v][0] if s[v].ndim == 3 else s[v][:]).astype(np.float64))
            raw = np.ma.masked_where(np.abs(raw.filled(0.0)) > 1e19, raw)
            fields[v] = raw.filled(np.nan)
        units = {v: getattr(s[v], "units", "") for v in names}
    ny, nx = fields["land"].shape
    dlon = 360.0 / nx
    stype = (1 << np.clip(np.rint(np.nan_to_num(fields["land"], nan=0.0)), 0, 2).astype(np.uint8)).astype(np.uint8)
    ice_vtype = glacier_vtype(table)
    stype = split_glacier_points(stype, fields["vtype"], ice_vtype)
    times["read_sfcanl_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    g_lat, g_lon = cp.asarray(lat), cp.asarray(lon)
    g_slat = cp.asarray(slat)
    block = 256
    grid = ((n + block - 1) // block,)

    # the nearest same-type search is not bounded: a mesh land cell on an island GFS's C768 mask leaves as sea
    # (15 km, Tahiti: the nearest GFS land point is 30.6 degrees away) takes the nearest GFS land point there is,
    # as every other land cell does, instead of no value (THE BREAKAGE: three NaN land cells at 15 km)
    def run(names, want, categorical=False, want_masks=None, cells=None):
        # ``cells``: the mesh cells to remap (all when None); ``want`` then holds one entry per listed cell
        stack = np.stack([fields[v] for v in names]).reshape(len(names), -1)
        valid = np.isfinite(stack).all(axis=0)
        if categorical:
            valid &= (stack > 0).all(axis=0)
        masked_stype = np.where(valid, stype.ravel(), 0).astype(np.uint8)
        g_type = cp.asarray(masked_stype)
        src = cp.asarray(np.where(valid, stack, 0.0))
        if cells is None:
            m, c_lat, c_lon, c_grid = n, g_lat, g_lon, grid
        else:
            g_cells = cp.asarray(cells)
            m, c_lat, c_lon = int(cells.size), g_lat[g_cells], g_lon[g_cells]
            c_grid = ((max(m, 1) + block - 1) // block,)
        o = cp.empty((len(names), m), dtype=cp.float64)
        how = cp.empty(m, dtype=cp.int32)
        if m == 0:
            return o, how
        maxr = max(nx, ny)
        if use_indexed and want_masks is not None:
            multi = 1 if len(want_masks) > 1 else 0
            start_ring = _gpu_start_ring(cp, imod, g_type, masked_stype.reshape(ny, nx), nx, ny, want_masks, maxr)
            remap(c_grid, (block,), (np.int32(m), c_lat, c_lon, want, np.int32(nx), np.int32(ny), g_slat,
                                     np.float64(slon[0]), np.float64(dlon), g_type, np.int32(len(names)), src,
                                     np.int32(1 if categorical else 0), np.int32(maxr),
                                     start_ring, np.int32(multi), o, how))
        else:
            mod.get_function("remap_gauss_masked")(
                c_grid, (block,), (np.int32(m), c_lat, c_lon, want, np.int32(nx), np.int32(ny), g_slat,
                                   np.float64(slon[0]), np.float64(dlon), g_type, np.int32(len(names)), src,
                                   np.int32(1 if categorical else 0), np.int32(maxr), o, how))
        return o, how

    is_land = landmask == 1
    # first pass: ice concentration over water decides which water cells are ice-covered
    want_water = cp.asarray(np.where(is_land, LAND_ANY, SEA | ICE).astype(np.uint8))
    fice_o, _ = run(["icec"], want_water, want_masks=None)
    fice = cp.asnumpy(fice_o[0])
    fice = np.where(is_land, 0.0, fice)
    is_ice = (~is_land) & (fice >= MIN_SEAICE)
    fice = np.where(fice >= MIN_SEAICE, fice, 0.0)
    slmsk = np.where(is_land, 1, np.where(is_ice, 2, 0)).astype(np.int32)
    own = np.where(is_land, LAND, np.where(is_ice, ICE, SEA)).astype(np.uint8)
    wants = {"land": np.full(n, LAND, np.uint8), "water": np.full(n, SEA | ICE, np.uint8),
             "sea": np.full(n, SEA, np.uint8), "ice": np.full(n, ICE, np.uint8), "own": own,
             "any": np.full(n, SEA | LAND_ANY | ICE, np.uint8)}
    class_masks = {"land": (LAND,), "water": (SEA | ICE,), "sea": (SEA,), "ice": (ICE,),
                   "own": (SEA, LAND, ICE), "any": (SEA | LAND_ANY | ICE,)}
    out_fields, how_counts = {}, {}
    # each category from the nearest land point (glacier or not) where that category itself is valid; first, because
    # the cell's vegetation type decides which land points its land fields come from
    g_want_land_any = cp.asarray(np.full(n, LAND_ANY, np.uint8))
    for r in CATEGORICAL_ROWS:
        o, how = run([r[1]], g_want_land_any, categorical=True, want_masks=(LAND_ANY,))
        out_fields[r[0]] = np.rint(cp.asnumpy(o)[0])
        h = cp.asnumpy(how)
        how_counts["categorical_" + r[1]] = {"nearest": int((h == 1).sum()),
                                             "none": int(((h == 2) & is_land).sum())}
    glacier_cells = np.flatnonzero(is_land & (out_fields["gfs_vtype"] == ice_vtype)).astype(np.int64)
    for cls in ("land", "water", "sea", "ice", "own", "any"):
        rows = [r for r in SURFACE_ROWS if r[2] == cls]
        if not rows:
            continue
        o, how = run([r[1] for r in rows], cp.asarray(wants[cls]), want_masks=class_masks[cls])
        o = cp.asnumpy(o)
        h = cp.asnumpy(how)
        how_counts[cls] = {"bilinear": int((h == 0).sum()), "nearest": int((h == 1).sum()), "none": int((h == 2).sum())}
        if cls in ("land", "own") and glacier_cells.size:
            # a glacier cell's land fields from glacier points (masked bilinear, then the nearest glacier point)
            og, hg = run([r[1] for r in rows], cp.asarray(np.full(glacier_cells.size, LANDICE, np.uint8)),
                         want_masks=(LANDICE,), cells=glacier_cells)
            og, hg = cp.asnumpy(og), cp.asnumpy(hg)
            took = hg != 2       # no glacier point with these fields at all: the cell keeps its land value
            o[:, glacier_cells[took]] = og[:, took]
            h[glacier_cells[took]] = hg[took]
            how_counts[cls + "_glacier"] = {"cells": int(glacier_cells.size), "bilinear": int((hg == 0).sum()),
                                            "nearest": int((hg == 1).sum()), "none": int((hg == 2).sum())}
        for i, r in enumerate(rows):
            out_fields[r[0]] = o[i]
    cp.cuda.Stream.null.synchronize()
    times["remap_surface_gpu_s"] = time.perf_counter() - t0

    # surface-type consistency: fields of a surface the cell does not have take GFS's values for absence
    # The height the drag's blocking layer is measured from is the mesh's own surface.  THE BREAKAGE THIS PREVENTS:
    # it was the analysis's 13 km terrain at the cell centre, which differs from the mean surface of a 120 km cell by
    # 386 m rms over mountains, so the top of the cell's terrain (gfs_elvmax) stood that much too high or too low.
    if surface_height is not None:
        out_fields["gfs_orog"] = surface_height
    out_fields["gfs_fice"] = fice
    out_fields["gfs_slmsk"] = slmsk.astype(np.float64)
    out_fields["gfs_landfrac"] = is_land.astype(np.float64)
    out_fields["gfs_lakefrac"] = np.zeros(n)
    for name in ("gfs_hice", "gfs_tisfc", "gfs_tiice1", "gfs_tiice2", "gfs_zorli"):
        out_fields[name] = np.where(is_ice, out_fields[name], 0.0)
    out_fields["gfs_tisfc"] = np.where(is_ice, out_fields["gfs_tisfc"], out_fields["gfs_tsfco"])
    for name in [r[0] for r in SURFACE_ROWS if r[2] == "land"] + [r[0] for r in CATEGORICAL_ROWS]:
        if name in ("gfs_tsfcl",):
            continue
        out_fields[name] = np.where(is_land, out_fields[name], 0.0)
    out_fields["gfs_tsfcl"] = np.where(is_land, out_fields["gfs_tsfcl"], out_fields["gfs_tsfc"])
    out_fields["gfs_tg3"] = np.where(is_land, out_fields["gfs_tg3"], out_fields["gfs_tsfc"])
    for name in [r[0] for r in SURFACE_ROWS if r[2] in ("water", "sea")]:
        if name == "gfs_fice":
            continue
        out_fields[name] = np.where(is_land, 0.0, out_fields[name])
    out_fields["gfs_tref"] = np.where(is_land, out_fields["gfs_tsfc"], out_fields["gfs_tref"])
    out_fields["gfs_tsfco"] = np.where(is_land, out_fields["gfs_tsfc"], out_fields["gfs_tsfco"])
    if soil_color_tiles:
        t0 = time.perf_counter()
        out_fields["gfs_scolor"], missing = remap_tiles_categorical(soil_color_tiles, "soil_color", lat, lon, is_land)
        how_counts["soil_color_land_cells_without_source"] = missing
        times["soil_color_gpu_s"] = time.perf_counter() - t0
    # GFS's own units for the state it reads: the gaussian sfcanl.nc writes snod in m and veg in %, while GFS's
    # snowd (snwdph, surface_snow_thickness_water_equivalent) is mm and vfrac is a fraction. THE BREAKAGE THIS
    # PREVENTS (60 km, 1 Dec, end-to-end comparison with the Fortran): snod handed on in m made noahmp_init's snd = snowd/1000 a thousand
    # times too thin, so all 2,134 snow-covered non-glacier land cells (median 28 mm SWE, 0.25 m deep) started with
    # no Noah-MP snow layer; veg in % put vfrac up to 99 on 36,003 of 46,469 land cells.
    if units.get("snod", "").strip().lower() in ("m", "meters", "metre", "metres", "meter"):
        out_fields["gfs_snowd"] = out_fields["gfs_snowd"] * 1000.0
        units["snod"] = "mm"
    if units.get("veg", "").strip() == "%" or np.nanmax(out_fields["gfs_vfrac"]) > 1.0:
        out_fields["gfs_vfrac"] = out_fields["gfs_vfrac"] / 100.0
        units["veg"] = "1"
    out_fields["gfs_ifd"] = np.zeros(n)        # NSST index of time integration: cold (absent from the analysis)
    out_fields["gfs_zm"] = np.zeros(n)         # NSST mixed-layer depth: cold (absent from the analysis)

    # Noah-MP cold start (land cells)
    t0 = time.perf_counter()
    table = table or {}
    nmp_in = {"landfrac": out_fields["gfs_landfrac"], "tsfcl": out_fields["gfs_tsfcl"],
              "snowd": np.where(is_land, out_fields["gfs_snowd"], 0.0),
              "canopy": out_fields["gfs_canopy"], "weasd": np.where(is_land, out_fields["gfs_weasd"], 0.0),
              "vtype": out_fields["gfs_vtype"].astype(np.int32), "stype": out_fields["gfs_stype"].astype(np.int32),
              "tg3": out_fields["gfs_tg3"],
              "stc": np.stack([out_fields[f"gfs_stc{i}"] for i in range(1, 5)]),
              "smc": np.stack([out_fields[f"gfs_smc{i}"] for i in range(1, 5)]),
              "slc": np.stack([out_fields[f"gfs_slc{i}"] for i in range(1, 5)])}
    bad = is_land & ~((nmp_in["vtype"] >= 1) & (nmp_in["vtype"] <= table["nveg"])
                      & (nmp_in["stype"] >= 1) & (nmp_in["stype"] <= table["bexp"].size))
    if bad.any():
        # the cold start indexes the Noah-MP tables by these; out of range is an out-of-bounds read on the card
        idx = np.flatnonzero(bad)[:5]
        raise ValueError(f"{int(bad.sum())} land cells have no valid vegetation/soil type after the remap, e.g. "
                         + ", ".join(f"lat {np.degrees(lat[i]):.3f} lon {np.degrees(lon[i]):.3f} vtype "
                                     f"{nmp_in['vtype'][i]} stype {nmp_in['stype'][i]}" for i in idx)
                         + f" (remap {json.dumps({k: v for k, v in how_counts.items() if k.startswith('categorical')})})")
    nmp_in["smc"], nmp_in["slc"], clamped = clamp_soil_to_porosity(nmp_in["smc"], nmp_in["slc"], nmp_in["vtype"],
                                                                   nmp_in["stype"], is_land, table)
    how_counts["soil_moisture_above_porosity_cells_clamped"] = clamped
    nmp = noahmp_cold_start(nmp_in, table, month, precision=precision)
    if nmp["errflg"]:
        raise RuntimeError("Noah-MP cold start: snow-layer logic failed on a column (ccpp errflg 1)")
    times["noahmp_cold_start_gpu_s"] = time.perf_counter() - t0
    liquid_mode = soil_liquid_mode()
    if liquid_mode == "noahmp":
        # The analysis's liquid and ice, split again by Noah-MP's own frozen-soil rule (partition_soil_water), so the
        # first land step has no phase change to make and the soil keeps the analysed temperature.
        from woof.core.noahmp_gfs import suite_options
        frz = int(suite_options()["FRZ"])
        nmp["slc"], split = partition_soil_water(nmp["stc"], nmp["smc"], nmp["slc"], nmp_in["vtype"], nmp_in["stype"],
                                                 is_land, table, frz=frz)
        how_counts["soil_liquid"] = {"mode": liquid_mode, "frz": frz, **split}
    else:
        how_counts["soil_liquid"] = {"mode": liquid_mode}
    for i in range(4):
        out_fields[f"gfs_stc{i+1}"] = np.where(is_land, nmp["stc"][i], out_fields[f"gfs_stc{i+1}"])
        out_fields[f"gfs_smc{i+1}"] = np.where(is_land, nmp["smc"][i], out_fields[f"gfs_smc{i+1}"])
        out_fields[f"gfs_slc{i+1}"] = np.where(is_land, nmp["slc"][i], out_fields[f"gfs_slc{i+1}"])
    out_fields["gfs_weasd"] = np.where(is_land, nmp["weasd"], out_fields["gfs_weasd"])

    # ozone (slab-tiled by contiguous destination cells to keep peak host/VRAM ~10x smaller at 15 km; bit-exact)
    t0 = time.perf_counter()
    plev, slabs, (lat0, dlat, lon0, dlon_o, onx, ony) = read_wps_intermediate(ozone_met, "O3MR")
    times["read_ozone_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    bil = mod.get_function("remap_latlon_bilinear")
    k_pres = mod.get_function("mpas_layer_pressure")
    k_vint = mod.get_function("vinterp_logp")
    g_slabs = cp.asarray(slabs)
    g_plev = cp.asarray(plev)
    slab_size = min(n, _ozone_slab_cells())
    prof = cp.empty((plev.size, slab_size), dtype=cp.float64)
    pmod = cp.empty((slab_size, nlev), dtype=cp.float64)
    o3_slab = cp.empty((slab_size, nlev), dtype=cp.float64)
    o3_f32 = np.empty((1, n, nlev), dtype=np.float32)
    with netcdf4_session(), Dataset(init) as ds:
        v_rho, v_theta, v_qv = ds["rho"], ds["theta"], ds["qv"]
        for start_c in range(0, n, slab_size):
            end_c = min(n, start_c + slab_size)
            m = end_c - start_c
            s_grid = ((m + block - 1) // block,)
            prof_view = prof[:, :m] if m == slab_size else cp.empty((plev.size, m), dtype=cp.float64)
            pmod_view = pmod[:m]
            o3_view = o3_slab[:m]
            bil(s_grid, (block,), (np.int32(m), g_lat[start_c:end_c], g_lon[start_c:end_c],
                                   np.int32(onx), np.int32(ony), np.float64(lat0), np.float64(dlat),
                                   np.float64(lon0), np.float64(dlon_o), np.int32(plev.size), g_slabs, prof_view))
            rho_s = cp.asarray(np.asarray(v_rho[0, start_c:end_c, :], dtype=np.float64))
            theta_s = cp.asarray(np.asarray(v_theta[0, start_c:end_c, :], dtype=np.float64))
            qv_s = cp.asarray(np.asarray(v_qv[0, start_c:end_c, :], dtype=np.float64))
            tot = m * nlev
            k_pres(((tot + block - 1) // block,), (block,),
                   (np.int32(m), np.int32(nlev), rho_s, theta_s, qv_s, pmod_view))
            k_vint(((tot + block - 1) // block,), (block,),
                   (np.int32(m), np.int32(plev.size), g_plev, prof_view, np.int32(nlev), pmod_view, o3_view))
            o3_f32[0, start_c:end_c, :] = cp.asnumpy(cp.maximum(o3_view, 0.0)).astype(np.float32)
    cp.cuda.Stream.null.synchronize()
    times["ozone_gpu_s"] = time.perf_counter() - t0

    # write: a fresh file holding the init's variables and the new ones, every variable defined in one pass (adding
    # variables to a classic-format file one at a time moves its whole data section each time)
    t0 = time.perf_counter()
    new = []   # (name, dims, dtype, data, attrs)
    noahmp_about = "Noah-MP cold start, ccpp-physics GFS_phys_time_vary noahmp_init (9.99e20 off land)"
    for name, data in out_fields.items():
        src = next((r[1] for r in SURFACE_ROWS + CATEGORICAL_ROWS if r[0] == name), None)
        if name == "gfs_orog" and surface_height is not None:
            src = None
        new.append((name, ("nCells",), "f8", data,
                    {"units": units.get(src, "") if src else "1",
                     "long_name": f"GFS v17 start: {src} of the GFS surface analysis on the MPAS mesh" if src
                     else "GFS v17 start (derived)"}))
    for name in NOAHMP_SCALARS:
        new.append(("gfs_" + name, ("nCells",), "f8", nmp[name], {"long_name": noahmp_about}))
    for name, m in NOAHMP_LAYERED:
        dim = {3: "gfs_nsnow", 4: "gfs_nsoil", 7: "gfs_nsnso"}[m]
        new.append(("gfs_" + name, ("nCells", dim), "f8", nmp[name].T, {"long_name": noahmp_about}))
    new.append(("o3mr", ("Time", "nCells", "nVertLevels"), "f4", o3_f32,
                {"units": "kg kg-1", "long_name": "ozone mixing ratio from the GFS analysis O3MR (41 isobaric levels), "
                                                  "bilinear then linear in ln p"}))
    new.append(("sgs_tke", ("Time", "nCells", "nVertLevels"), "f4", np.zeros((1, n, nlev), np.float32),
                {"units": "m2 s-2", "long_name": "SA-TKE-EDMF subgrid TKE: zero at a cold start (absent from the analysis)"}))
    # orographic statistics the GFS v17 drag (ugwpv1_gsldrag, gwd_opt 2, GSL ls/bl + tofd) reads, under GFS names, from
    # the mesh's own statistics files (made from the 30 arc-second terrain on this mesh by the hex static step)
    oro_names = []
    for path in orography or ():
        with netcdf4_session(), Dataset(path) as od:
            for src_name, gfs_name in OROGRAPHY_ROWS:
                if src_name in od.variables and gfs_name not in {item[0] for item in new}:
                    data = np.asarray(od[src_name][:], dtype=np.float64)
                    if data.shape != (n,):
                        raise ValueError(f"{path}: {src_name} has shape {data.shape}, the mesh has {n} cells")
                    new.append((gfs_name, ("nCells",), "f8", data,
                                {"long_name": f"GFS v17 drag input: {src_name} of {Path(path).name} (mesh statistics)"}))
                    oro_names.append(gfs_name)
    if oro_names:
        for gfs_name in ("gfs_theta", "gfs_gamma", "gfs_sigma"):
            new.append((gfs_name, ("nCells",), "f8", np.zeros(n),
                        {"long_name": "GFS hprime(11..13): passed to drag_suite_psl, not read by it at gwd_opt 2; zero"}))
            oro_names.append(gfs_name)
    # the start's own file, beside the unchanged init: only the gfs_v17 fields, on the init's mesh dimensions.
    # THE BREAKAGE A MERGED COPY CAUSED: rewriting the whole classic-format init through netCDF took 236 s at 60 km
    # on the box's NVMe (171 s on a test host) and would take about an hour at 15 km (28 GB), all of it holding a card.
    tmp = Path(str(out) + f".{os.getpid()}.part")
    with netcdf4_session(), Dataset(init) as src, Dataset(tmp, "w", format="NETCDF4") as dst:
        dst.set_fill_off()
        dst.setncattr("gfs_v17_start", "woof gfs_v17_start: experimental")
        dst.setncattr("init", str(init))
        for name in ("Time", "nCells", "nVertLevels"):
            dim = src.dimensions[name]
            dst.createDimension(name, None if dim.isunlimited() else len(dim))
        for name, size in (("gfs_nsnow", 3), ("gfs_nsnso", 7), ("gfs_nsoil", 4)):
            dst.createDimension(name, size)
        for name, dims, dtype, data, attrs in new:
            v = dst.createVariable(name, dtype, dims)
            v.setncatts(attrs)
            v[:] = data
    tmp.replace(out)
    times["write_s"] = time.perf_counter() - t0
    receipt = {"schema": "gpuwm.gfs-v17-start/v1", "init": str(init), "sfcanl": str(sfcanl), "ozone_met": str(ozone_met),
               "out": str(out), "cells": n, "levels": nlev, "month": month, "precision": precision,
               "remap": how_counts, "ice_cells": int(is_ice.sum()), "land_cells": int(is_land.sum()),
               "ozone_levels_pa": plev.tolist(), "stage_seconds": {k: round(v, 3) for k, v in times.items()},
               "orography": [str(p) for p in (orography or ())],
               "fields": sorted(list(out_fields) + ["gfs_" + x for x in NOAHMP_SCALARS]
                                + ["gfs_" + x for x, _ in NOAHMP_LAYERED] + ["o3mr", "sgs_tke"] + oro_names)}
    log(json.dumps({"gfs_v17_start_stage_seconds": receipt["stage_seconds"]}))
    return receipt


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="gfs_v17 start door (experimental): GFS v17 start and fixed fields on an MPAS init")
    ap.add_argument("--init", required=True, help="hex init (mesh, levels, state) the fields are added beside")
    ap.add_argument("--out", required=True, help="the gfs_v17 start file to write (every gfs_v17 field, on the init's mesh)")
    ap.add_argument("--sfcanl", required=True)
    ap.add_argument("--pgrb", help="GFS pgrb2 0.25 analysis holding O3MR")
    ap.add_argument("--ozone-met", help="already-decoded O3MR WPS intermediate")
    ap.add_argument("--met-intermediate", help="the engine's met_intermediate decoder")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD_HH:MM:SS")
    ap.add_argument("--noahmp-table", required=True)
    ap.add_argument("--orography", action="append", default=[],
                    help="mesh orographic statistics file (<mesh>.gwd-kim2026.nc, <mesh>.ugwp_oro_data.nc); repeatable")
    ap.add_argument("--soil-color-tile", action="append", default=[],
                    help="GFS fix soil_color tile (C768.mx025.soil_color.tileN.nc); give all six")
    ap.add_argument("--precision", default="double", choices=("double", "float"))
    ap.add_argument("--receipt")
    a = ap.parse_args(argv)
    import datetime as _dt
    import shutil as _shutil
    _parsed = _dt.datetime.strptime(a.date[:10], "%Y-%m-%d")
    t0 = time.perf_counter()
    met = a.ozone_met
    private_decode_dir = None
    if met is None:
        private_decode_dir = Path(a.out).parent / f".gfs_v17_ozone.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        met = decode_ozone(a.pgrb, private_decode_dir, a.met_intermediate, a.date)
    decode_s = time.perf_counter() - t0
    try:
        receipt = build_start(a.init, a.sfcanl, met, a.out, _parsed.month, precision=a.precision,
                              table=read_noahmp_table(a.noahmp_table), orography=a.orography,
                              soil_color_tiles=a.soil_color_tile)
    finally:
        if private_decode_dir is not None:
            _shutil.rmtree(private_decode_dir, ignore_errors=True)
    receipt["stage_seconds"]["decode_ozone_rust_s"] = round(decode_s, 3)
    path = Path(a.receipt or (str(a.out) + ".gfs_v17_start.json"))
    path.write_text(json.dumps(receipt, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
