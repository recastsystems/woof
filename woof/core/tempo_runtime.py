"""GPU TEMPO microphysics runtime: blob loading, NVRTC module, 3-D launch.

TEMPO (NCAR/TEMPO; Apache-2.0) runs column by column, in one of two
selectable generations (``TEMPO_VERSIONS``):

* ``v3.2.5`` (c62699f, the latest release, the default): kernels/tempo325/
  (NOTICE-TEMPO.txt there), hail-hyperaware on by default;
* ``v3.0.3`` (9adf9ef, the RRFS v2 pin and the bitwise referee of the RRFS
  claims): kernels/tempo/, unchanged byte for byte.

This module owns the device side an engine adapter needs:

* ``TempoBlob`` layout parsed from ``kernels/tempo/tempo_common.cuh`` (the
  single source of the layout) and filled from a named-record blob file
  written by ``tools/tempo_ref/tempo_ref_driver.F90`` (TEMPO's own
  ``tempo_init`` state);
* one NVRTC module with a pack kernel ((nz, ny, nx) fields -> per-column
  float64 state), the TEMPO column kernel and an unpack kernel;
* ``TempoRuntime.step``: one microphysics call on whole 3-D fields, in
  column batches sized so the per-column work area fits ``max_work_bytes``.

The float32 model adapter is :mod:`woof.core.tempo` (mp_physics=900).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re

import cupy as cp
import numpy as np

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "tempo"

#: Selectable TEMPO generations, default first.  ``v3.0.3`` is the pinned
#: RRFS v2 generation the bitwise claims and the landing gate are proven
#: against; ``v3.2.5`` is the latest upstream release (the default).
TEMPO_VERSIONS = ("v3.2.5", "v3.0.3")
TEMPO_DEFAULT_VERSION = "v3.2.5"
_KERNEL_DIRS = {"v3.0.3": KERNEL_DIR,
                "v3.2.5": Path(__file__).resolve().parent / "kernels" / "tempo325"}
_TEMPO_GEN = {"v3.0.3": 303, "v3.2.5": 325}


def kernel_dir(version: str = TEMPO_DEFAULT_VERSION) -> Path:
    """The header directory of one TEMPO generation."""
    try:
        return _KERNEL_DIRS[version]
    except KeyError:
        raise ValueError(f"tempo_version must be one of {TEMPO_VERSIONS}, got {version!r}; "
                         "another name would run a generation nobody selected") from None


def _source_fingerprint(directory=KERNEL_DIR):
    """Bind the compiled-cache key to every included TEMPO header."""
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.cuh")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update((directory.parent / "glibc_flt64.cuh").read_bytes())
    return digest.hexdigest()[:16]

# Column state order inside the kernel's ColState (matches the harness).
STATE_FIELDS = ("t", "p", "w", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr",
                "nc", "nwfa", "nifa", "ng", "qb")
# Fields the scheme updates (copied back by unpack).
UPDATED_FIELDS = ("t", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "nwfa",
                  "nifa", "ng", "qb")
SURFACE_DIAGS = ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                 "graupel_liquid_equiv_precip", "frz_rain_precip", "frozen_fraction",
                 "max_hail_diameter_sfc", "max_hail_diameter_column")
COLUMN_DIAGS = ("refl10cm", "re_cloud", "re_ice", "re_snow")

CTX_DTYPE = np.dtype([
    ("global_dt", "<f8"), ("global_inverse_dt", "<f8"), ("aerosolaware_flag", "<i4"),
    ("hailaware_flag", "<i4"), ("semi_sedi_flag", "<i4"),
    ("refl10cm_from_melting_flag", "<i4"), ("turn_off_micro_flag", "<i4"),
    ("cloud_condensation_flag", "<i4"), ("refl10cm_flag", "<i4"), ("re_cloud_flag", "<i4"),
    ("re_ice_flag", "<i4"), ("re_snow_flag", "<i4"), ("max_hail_diameter_flag", "<i4"),
    ("first_call_main", "<i4")])
#: v3.2.5 TempoCtx (kernels/tempo325/tempo_common.cuh): two flags appended.
CTX_DTYPE_325 = np.dtype(CTX_DTYPE.descr + [("hailhyperaware_flag", "<i4"),
                                            ("diagnostic_aerosols_flag", "<i4")])
#: woof's closed collection limiters (both generations): the last member of
#: TempoCtx, 1 for "closed", 2 for "closed" with GFS v17's constants, 0 for
#: "upstream" (see RAIN_SNOW_LIMITERS and closed_flag).
#: The explicit pad keeps the struct a whole number of doubles, as the C
#: compiler lays it out, so the size check below compares like with like.
_CLOSED = [("rain_snow_closed_flag", "<i4"), ("semi_sedi_decfl", "<i4")]
CTX_DTYPE = np.dtype(CTX_DTYPE.descr + _CLOSED)
CTX_DTYPE_325 = np.dtype(CTX_DTYPE_325.descr + _CLOSED)

#: TEMPO's depletion limiters, per call (RunConfig ``tempo_rain_snow_limiter``).
#:
#: * ``"closed"`` (the default in fast numerics): no limiter makes water.
#:   A cut takes the whole process: upstream TEMPO (v3.0.3 and v3.2.5 alike,
#:   check_over_depletion) cuts only the part that drains the limited species
#:   and leaves the parts it feeds whole (a T127 tempo_edmf call made
#:   36.8 kg m-2 of water in one column, woof global 0.5.0 gates, 26 Nov
#:   2026, and the run drained a land column for days).  And the giver is
#:   limited before the taker (graupel, rain, snow from 0 C up; rain, snow,
#:   graupel below), so no limit counts a gain that is cut afterwards: in
#:   upstream's order rain counted melting graupel that graupel's own limit
#:   then cut, and one 300 s call made up to 0.8 g/kg of water in a level just
#:   above freezing, a 60 s call 0.07 g/kg.  Particles and graupel volume are
#:   cut with the mass of their process.
#: * ``"closed-reclosure"``: the same as "closed".  It named an extra pass
#:   that mended part of the second fault; the order above leaves that pass
#:   nothing to do.  Accepted so that older run files keep working.
#: * ``"upstream"``: TEMPO as written, for exact-match work against native
#:   TEMPO.  Strict numerics (the exact-match proof mode) selects it unless the
#:   run names a limiter.
RAIN_SNOW_LIMITERS = ("closed", "closed-reclosure", "upstream")
_CLOSED_FLAG = {"upstream": 0, "closed": 1, "closed-reclosure": 1}


def closed_flag(limiter: str, host_constants: str = "tempo") -> int:
    """TempoCtx's ``rain_snow_closed_flag``: 0 upstream, 1 closed, 2 closed with GFS v17's constants.

    2 differs from 1 in one line: what leaves the lowest level reaches the ground only while that level holds more
    than TEMPO's ``low_limit_mass_for_precip`` (1e-9 kg m-3), as in upstream.  Breakage this prevents: GFS v17's
    driver reads the frozen share of the precipitation whatever its amount, and with every trace booked about
    1e-13 m of snow turned 621 of 2,048 real 60 km columns to frozen precipitation in one 360 s call.  The rule
    loses 0.02 % of the precipitation of those columns either way."""
    flag = _CLOSED_FLAG[limiter]
    return 2 if flag and host_constants == "gfs" else flag


def rain_snow_limiter(requested=None, host_constants: str = "tempo") -> str:
    """The limiter a call runs: the one named, else "upstream" in strict numerics, else "closed".

    One rule for every runtime, GFS v17's (``host_constants = "gfs"``, RunConfig ``tempo_profile = "gfs_v17"``)
    included.  Until 3.0.20 GFS v17 ran "upstream" in fast numerics too.  Breakage this removes (2,048 real 60 km
    columns of NOAA's own run, 21 May 2024 03Z, 360 s calls): TEMPO as written made 2.0 % of the precipitation from
    nothing in one call, nearly all of it in the semi-Lagrangian fall of rain and graupel, and ten calls rained
    11.7 % more than 360 calls of 10 s; closed makes 0.03 % and rains 1.2 % more."""
    if requested is None or requested == "auto":
        from woof import numerics
        return "upstream" if numerics.mode() == "strict" else "closed"
    if requested not in RAIN_SNOW_LIMITERS:
        raise ValueError(f"tempo_rain_snow_limiter must be one of {list(RAIN_SNOW_LIMITERS)} "
                         f"or \"auto\", got {requested!r}")
    return requested


def ctx_dtype(version: str = TEMPO_DEFAULT_VERSION, fast_float: bool = False) -> np.dtype:
    kernel_dir(version)
    dtype = CTX_DTYPE_325 if version == "v3.2.5" else CTX_DTYPE
    if fast_float:
        # woof.core.tempo_fast: TempoCtx's binary64 members are binary32.
        dtype = np.dtype([(n, "<f4" if dtype[n] == np.float64 else dtype[n].str) for n in dtype.names])
    return dtype


def plain_column_text(code: str) -> str:
    """TEMPO's plain column (``_KERNEL``: v3.0.3's whole run, and the effective radii of a binary32 v3.2.5 run) as a default
    run compiles it: as written, by a mark in the text itself (:data:`woof.fp32.OWN_WIDTHS`), which every thread, every
    recorded plan and every cache key sees.  Strict numerics gets the text unchanged.

    THE BREAKAGE THIS PREVENTS: the host lays out its TempoCtx and parameter blob in binary64, and the kernel reaches the
    parameters by a cast (``reinterpret_cast<const TempoBlob*>(blob)``).  woof.fp32_source keeps the pointer and narrows
    the struct, so every constant is read at half its offset, and v3.0.3's context size check refuses the module.  Until
    3.0.20's cut a flag of the process held the pass off for this one compile.  woof hex compiles a recorded run's texts
    ahead in other threads, which did not see it: on the 120 km globe every run but the first of a command had 50 um
    droplets, 125 um ice and 5 um snow wherever there was any, and 12.6 W/m2 too much sun at the ground.

    The radii call costs 1.29 ms as written against 1.03 ms in binary32 (4,096 columns of 64 levels, an sm_120 card)."""
    from woof import fp32
    return "#define %s %d\n" % fp32.OWN_WIDTHS + code if fp32.active() else code


#: The kernels :meth:`TempoRuntime.gfs_radii` starts.
RADII_ENTRY_POINTS = ("tempo_pack_f32", "tempo_pack_f64", "tempo_pack_adapter", "tempo_gfs_radii", "tempo_sizes")
#: One kernel of ``_KERNEL``: from its first line to the first line that closes it at the margin.
_ENTRY = re.compile(r'^extern "C" __global__ void (\w+)\((?:[^\n]*\}\n|(?:[^\n]*\n)*?\}\n)', re.M)


def radii_text(code: str) -> str:
    """The plain column (``_KERNEL``, headers in it or not) with the radii call's own kernels only.

    THE BREAKAGE THIS PREVENTS: GFS v17's cloud sizes need 5 of the 13 kernels, and a run without the shipped images
    compiled the other 8, the whole binary64 column among them, for nothing: 182 s and 1.9 GiB against 5 s on an sm_120
    card, 76 s against 0.6 s on an sm_89 one, for the same instructions."""
    kept = _ENTRY.sub(lambda entry: entry.group(0) if entry.group(1) in RADII_ENTRY_POINTS else "", code)
    if sorted(re.findall(r'extern "C" __global__ void (\w+)', kept)) != sorted(RADII_ENTRY_POINTS):
        raise ValueError("TEMPO's kernels are written in another shape: tempo_runtime.radii_text needs the change too")
    return kept


def fast_float_selected(version: str) -> bool:
    """Fast numerics runs TEMPO v3.2.5 in binary32 (woof.core.tempo_fast); strict never does.

    ``WOOF_TEMPO_FAST_FLOAT=0`` keeps the binary64 column in a fast process
    (the strict column with contraction allowed), for comparison runs.
    """
    import os
    from woof import numerics
    return (version == "v3.2.5" and numerics.mode() != "strict"
            and os.environ.get("WOOF_TEMPO_FAST_FLOAT", "1").strip() != "0")

def gfs_fast_selected(host_constants: str) -> bool:
    """Whether a binary32 call that meets the fused kernel's configuration (woof.core.tempo_gfs_fast: TEMPO
    v3.2.5, not aerosol- or hail-aware, semi_sedi 1, float32 theta interface with direct outputs) takes it.

    ``WOOF_TEMPO_GFS_FAST`` unset or empty: yes for GFS v17's TEMPO (``host_constants = "gfs"``, RunConfig
    ``tempo_profile = "gfs_v17"``), no for every other runtime.  ``0`` keeps the unfused binary32 column
    (tempo_columns / tempo_columns_perm) for GFS v17 too; any other value takes the fused kernel for every
    runtime that meets its configuration.  Against NOAA's Fortran on the 2,048 real 60 km columns (s1x, s2x,
    s2r) the fused kernel equals the unfused column in every species and is closer in the
    frozen fraction, at 14.5 ms a 163,842 x 55 call."""
    import os
    raw = os.environ.get("WOOF_TEMPO_GFS_FAST", "").strip()
    if not raw:
        return host_constants == "gfs"
    return raw != "0"


_KERNEL = r"""
#include "tempo_column.cuh"
#include "tempo_cloud_ml.cuh"
#include "../glibc_flt32.cuh"
#define NFLD 17
struct ColState { double f[NFLD][TEMPO_NZP]; };

// fields: NFLD device pointers to (nz, ny, nx) arrays of T, column = j*nx+i
template <typename T>
__device__ void pack_impl(const T* const* fields, int nz, int ncol_total, int col0, int ncol,
                          ColState* S) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  long long g = col0 + c;
  for (int j = 0; j < NFLD; ++j) {
    const T* a = fields[j];
    S[c].f[j][0] = 0.0;
    for (int k = 1; k <= nz; ++k) S[c].f[j][k] = (double)a[(long long)(k - 1) * ncol_total + g];
    for (int k = nz + 1; k < TEMPO_NZP; ++k) S[c].f[j][k] = 0.0;
  }
}
template <typename T>
__device__ void unpack_impl(T* const* fields, const int* which, int nwhich, int nz,
                            int ncol_total, int col0, int ncol, const ColState* S,
                            const TempoWork* W, double* sfc, double* coldiag) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  long long g = col0 + c;
  for (int m = 0; m < nwhich; ++m) {
    T* a = fields[m];
    int j = which[m];
    for (int k = 1; k <= nz; ++k) a[(long long)(k - 1) * ncol_total + g] = (T)S[c].f[j][k];
  }
  const TempoWork& w = W[c];
  double mh = w.max_hail_diameter[1];
  for (int k = 2; k <= nz; ++k) mh = w.max_hail_diameter[k] > mh ? w.max_hail_diameter[k] : mh;
  double s[8] = {w.rain_precip, w.ice_liquid_equiv_precip, w.snow_liquid_equiv_precip,
                 w.graupel_liquid_equiv_precip, w.frz_rain_precip, w.frozen_fraction,
                 w.max_hail_diameter[1], mh};
  for (int m = 0; m < 8; ++m) sfc[(long long)m * ncol_total + g] = s[m];
  if (coldiag != nullptr) {
    long long plane = (long long)nz * ncol_total;
    for (int k = 1; k <= nz; ++k) {
      long long o = (long long)(k - 1) * ncol_total + g;
      coldiag[o] = w.refl10cm[k];
      coldiag[plane + o] = w.re_cloud[k];
      coldiag[2 * plane + o] = w.re_ice[k];
      coldiag[3 * plane + o] = w.re_snow[k];
    }
  }
}
extern "C" __global__ void tempo_pack_f32(const float* const* f, int nz, int nt, int c0, int n, ColState* S) { pack_impl<float>(f, nz, nt, c0, n, S); }
extern "C" __global__ void tempo_pack_f64(const double* const* f, int nz, int nt, int c0, int n, ColState* S) { pack_impl<double>(f, nz, nt, c0, n, S); }
extern "C" __global__ void tempo_unpack_f32(float* const* f, const int* wh, int nw, int nz, int nt, int c0, int n, const ColState* S, const TempoWork* W, double* sfc, double* cd) { unpack_impl<float>(f, wh, nw, nz, nt, c0, n, S, W, sfc, cd); }
extern "C" __global__ void tempo_unpack_f64(double* const* f, const int* wh, int nw, int nz, int nt, int c0, int n, const ColState* S, const TempoWork* W, double* sfc, double* cd) { unpack_impl<double>(f, wh, nw, nz, nt, c0, n, S, W, sfc, cd); }

// Host float32 theta/Exner and m3/kg volume, TEMPO float64 column arithmetic.
// Keep the temperature and volume intermediates in the column, as the
// public tempo_run(theta, pii) interface does. Round only on host writeback.
extern "C" __global__ void tempo_pack_adapter(const float* const* f, const float* pii,
        const float* emission, double dt,
        int nz, int nt, int c0, int n, ColState* S) {
  pack_impl<float>(f, nz, nt, c0, n, S);
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + c0 + c;
    S[c].f[0][k] *= (double)pii[o];
    S[c].f[16][k] *= 1000.0;
  }
  if (emission) S[c].f[13][1] = __dadd_rn(S[c].f[13][1],
                          __dmul_rn((double)emission[c0+c], dt));
}
extern "C" __global__ void tempo_unpack_adapter(float* const* f, const int* wh, int nw,
        const float* pii, const float* emission, double dt,
        int nz, int nt, int c0, int n, ColState* S, const TempoWork* W,
        double* sfc, double* cd) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  // tempo_aerosol_surface_emissions after tempo_run, before float32 storage.
  if (emission) S[c].f[13][1] = __dadd_rn(S[c].f[13][1],
                          __dmul_rn((double)emission[c0+c], dt));
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + c0 + c;
    S[c].f[0][k] /= (double)pii[o];
    S[c].f[16][k] *= 1.0e-3;
  }
  unpack_impl<float>(f, wh, nw, nz, nt, c0, n, S, W, sfc, cd);
}
extern "C" __global__ void tempo_unpack_adapter_direct(float* const* f, const int* wh, int nw,
        const float* pii, const float* emission, double dt,
        int nz, int nt, int c0, int n, ColState* S, const TempoWork* W,
        double* sfc, float* refl_out, float* effc_out, float* effi_out, float* effs_out) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  // tempo_aerosol_surface_emissions after tempo_run, before float32 storage.
  if (emission) S[c].f[13][1] = __dadd_rn(S[c].f[13][1],
                          __dmul_rn((double)emission[c0+c], dt));
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + c0 + c;
    S[c].f[0][k] /= (double)pii[o];
    S[c].f[16][k] *= 1.0e-3;
  }
  unpack_impl<float>(f, wh, nw, nz, nt, c0, n, S, W, sfc, nullptr);
  if (refl_out || effc_out || effi_out || effs_out) {
    const TempoWork& w = W[c];
    long long g = (long long)c0 + c;
    for (int k = 1; k <= nz; ++k) {
      long long o = (long long)(k - 1) * nt + g;
      if (refl_out) refl_out[o] = (float)w.refl10cm[k];
      if (effc_out) effc_out[o] = (float)(w.re_cloud[k] * 1.0e6);
      if (effi_out) effi_out[o] = (float)(w.re_ice[k] * 1.0e6);
      if (effs_out) effs_out[o] = (float)(w.re_snow[k] * 1.0e6);
    }
  }
}
extern "C" __global__ void tempo_adapter_exner(const float* p, float* pii, int n,
                                               float p0, float rcp) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pii[i] = gfk_pow(__fdiv_rn(p[i], p0), rcp);
}

extern "C" __global__ void tempo_columns(const double* blob, TempoCtx C, int ncol, int nz,
                                         int first_global_col, ColState* S, TempoWork* W,
                                         const float* qc_bl, const float* fraction_bl, int nt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ncol) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  TempoCtx c = C;
#if TEMPO_GEN < 325
  if (first_global_col + i != 0) c.first_call_main = 0;  // Fortran SAVE flag: first column only
#endif
  ColState& s = S[i];
  tempo_main_column(P, c, nz, W[i], s.f[4], s.f[5], s.f[7], s.f[6], s.f[8], s.f[9],
                    c.hailaware_flag ? s.f[16] : nullptr, s.f[10], s.f[11],
                    c.aerosolaware_flag ? s.f[12] : nullptr,
                    c.hailaware_flag ? s.f[15] : nullptr,
                    c.aerosolaware_flag ? s.f[13] : nullptr,
                    c.aerosolaware_flag ? s.f[14] : nullptr,
                    s.f[0], s.f[1], s.f[2], s.f[3]);
  if (qc_bl && fraction_bl)
    tempo_subgrid_cloud_radii(P, c, nz, W[i], s.f[5], s.f[6], s.f[7], s.f[8],
                             s.f[12], s.f[2], qc_bl, fraction_bl, nt, first_global_col+i);
}
// Initial-state radar diagnosis: prepare only the native PSDs, then call
// the same reflectivity_10cm used by tempo_main_column. Packed fields are
// private copies; no tendencies, sedimentation or model writes occur.
extern "C" __global__ void tempo_initial_refl(const double* blob, TempoCtx C,
    int n, int nz, int c0, int nt, ColState* S, TempoWork* work, float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  ColState& s = S[i];
  TempoWork& W = work[i];
  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = s.f[0][k];
    W.qv[k] = tmax(PS(min_qv), s.f[4][k]);
    W.pres[k] = s.f[1][k];
    W.rho[k] = PS(roverrv) * W.pres[k] /
      (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    W.refl10cm[k] = -35.0;
  }
  rain_check_and_update(P, C, nz, W.rho, W.l_qr, s.f[6], s.f[11],
    W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, s.f[8], W.rs, W.qsten);
  double sq = 0.0, sn = 0.0, sb = 0.0;
  for (int k = 1; k <= nz; ++k) {
    sq += s.f[9][k]; sn += s.f[15][k]; sb += s.f[16][k];
    if (W.l_qs[k]) {
      double tc = tmin(-0.1, W.temp[k] - PS(t0));
      snow_moments(P, W.rs[k], tc, &W.smob[k], &W.smoc[k], nullptr,
        nullptr, nullptr, &W.smo2[k], nullptr, nullptr, nullptr, &W.smoz[k]);
    }
  }
  // Without hail awareness (tempo_profile gfs_v17) TEMPO carries no graupel number or volume: the
  // check forms them from the mass, as tempo_main does when the host passes neither.
  if (C.hailaware_flag && sq > PS(r1) && sn < PS(eps) && sb < PS(eps))
    graupel_init(P, nz, W.rho, s.f[9], s.f[15], s.f[16]);
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, s.f[9], C.hailaware_flag ? s.f[15] : nullptr,
    C.hailaware_flag ? s.f[16] : nullptr,
    W.rg, W.ng, W.rb, W.idx_bg, W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
#if TEMPO_GEN >= 325
  // The initial state carries no split hail: graupel holds it all.
  for (int k = 0; k < TEMPO_NZP; ++k) W.l_qh[k] = false;
  reflectivity_10cm(P, C, nz, C.refl10cm_from_melting_flag, W.temp,
    W.l_qr, W.rr, W.nr, W.ilamr, W.l_qs, W.rs, W.smoc, W.smob, W.smoz,
    W.l_qg, W.rg, W.ng, W.idx_bg, W.ilamg, W.l_qh, W.nh, W.ilamh, W.refl10cm);
#else
  reflectivity_10cm(P, C, nz, C.refl10cm_from_melting_flag, W.temp,
    W.l_qr, W.rr, W.nr, W.ilamr, W.l_qs, W.rs, W.smoc, W.smob, W.smoz,
    W.l_qg, W.rg, W.ng, W.idx_bg, W.ilamg, W.refl10cm);
#endif
  for (int k = 1; k <= nz; ++k)
    out[(long long)(k-1)*nt+c0+i] = (float)W.refl10cm[k];
}
// GFS v17's TEMPO radii for radiation (tempo_profile "gfs_v17"): the sequence ccpp-physics
// GFS_rrtmg_pre.F90 runs for imp_physics_tempo (8b1a00854f, :793-819 and :984-1003): droplet number
// from TEMPO get_constant_cloud_number on the land mask (land: nt_c_l, else nt_c_o), handed to
// cloud_check_and_update as nc1d; ice and snow check_and_update; all with dt = 1; TEMPO
// effective_radius; then Thompson's bounds (module_mp_thompson.F90:230-235) times 1e6 and the top
// layer at the minimum.  Inputs are the packed state (temperature, pressure, qv, qc, qi, qs, ni);
// nothing of the state is written.  Without a land mask the radii are those a step leaves: the state's own
// droplet number and effective_radius's words, no bounds after them (gpuwm.core.tempo.start_radii).  out64 (3 planes, metres x 1e6, float64) or the float32 triple.
extern "C" __global__ void tempo_gfs_radii(const double* blob, TempoCtx C, int n, int nz, int c0,
    int nt, ColState* S, TempoWork* work, const float* land, double* out64,
    float* effc, float* effi, float* effs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  ColState& s = S[i];
  TempoWork& W = work[i];
  const long long g = (long long)c0 + i;
  const bool gfs = land != nullptr;
  const double ncon = (gfs && land[g] == 1.0f) ? PS(nt_c_l) : PS(nt_c_o);
  double* qc = s.f[5]; double* qi = s.f[7]; double* qs = s.f[8]; double* ni = s.f[10];
  double* nc1d = s.f[12];
  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = s.f[0][k];
    const double qv = s.f[4][k];
    W.rho[k] = PS(roverrv) * s.f[1][k] / (PS(rdry) * W.temp[k] * (qv + PS(roverrv)));
    if (gfs) nc1d[k] = ncon;
    W.qcten[k] = 0.0; W.ncten[k] = 0.0; W.qiten[k] = 0.0; W.niten[k] = 0.0; W.qsten[k] = 0.0;
  }
  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc, nc1d, nullptr, W.rc, W.nc, W.qcten,
                         W.ncten, W.ilamc, W.mvd_c);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi, ni, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs, W.rs, W.qsten);
  effective_radius(P, C, nz, W.temp, W.l_qc, W.nc, W.ilamc, W.l_qi, W.ilami, W.l_qs, W.rs,
                   W.re_cloud, W.re_ice, W.re_snow);
  for (int k = 1; k <= nz; ++k) {
    double rc_ = tmax(2.50e-6, tmin(W.re_cloud[k], 50.0e-6)) * 1.e6;
    double ri_ = tmax(2.50e-6, tmin(W.re_ice[k], 125.0e-6)) * 1.e6;
    double rs_ = tmax(5.00e-6, tmin(W.re_snow[k], 999.0e-6)) * 1.e6;
    if (k == nz) { rc_ = 2.50e-6 * 1.e6; ri_ = 2.50e-6 * 1.e6; rs_ = 5.00e-6 * 1.e6; }
    if (!gfs) { rc_ = W.re_cloud[k] * 1.0e6; ri_ = W.re_ice[k] * 1.0e6; rs_ = W.re_snow[k] * 1.0e6; }
    const long long o = (long long)(k - 1) * nt + g;
    if (out64 != nullptr) {
      const long long plane = (long long)nz * nt;
      out64[o] = rc_; out64[plane + o] = ri_; out64[2 * plane + o] = rs_;
    } else {
      effc[o] = (float)rc_; effi[o] = (float)ri_; effs[o] = (float)rs_;
    }
  }
}
extern "C" __global__ void tempo_sizes(long long* out) {
  out[0] = sizeof(TempoWork); out[1] = sizeof(ColState); out[2] = sizeof(TempoCtx);
  out[3] = TEMPO_NZ_MAX;
}
// NOAA MPAS 1d6e370e mpas_atmphys_init_tempo.F:172-178. Input climatology
// is retained; bounds apply to its emissions only. Host storage is float32.
extern "C" __global__ void tempo_mpas_emission_init(const double* blob,
    const float* nwfa, const double* depth, const double* area, float* emission, int n) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  double dz = tmax(9.0, (double)depth[i]);
  emission[i] = (float)(tmax(PS(nwfa_default), tmin(PS(aero_max), (double)nwfa[i]))
                      * 0.000196 * (5.0/dz) * (area[i]/9.0e6));
}
"""


def blob_layout(header_text: str) -> list[tuple[str, int]]:
    """(name, count) in TEMPO_FIELDS order from tempo_common.cuh."""
    body = header_text.split("#define TEMPO_FIELDS(TX)", 1)[1].split("struct TempoBlob", 1)[0]
    out = []
    for m in re.finditer(r"TX\((\w+),(\d+),(\d+),(\d+),(\d+),(\d+)\)", body.replace(" ", "")):
        n = 1
        for d in m.groups()[1:]:
            n *= int(d)
        out.append((m.group(1), n))
    if not out:
        raise RuntimeError("tempo_common.cuh: TEMPO_FIELDS not found")
    return out


def load_blob(path: str | Path, layout: list[tuple[str, int]]) -> np.ndarray:
    """Read a named-record blob (48-byte name, int64 count, float64 data)."""
    offs, total = {}, 0
    for name, n in layout:
        offs[name] = (total, n)
        total += n
    blob = np.zeros(total, dtype=np.float64)
    seen = set()
    with open(path, "rb") as f:
        while True:
            nm = f.read(48)
            if len(nm) < 48:
                break
            name = nm.decode().strip()
            n = int(np.frombuffer(f.read(8), dtype="<i8")[0])
            if name not in offs:
                raise ValueError(f"TEMPO blob {path}: unknown field {name}")
            o, cnt = offs[name]
            if cnt != n:
                raise ValueError(f"TEMPO blob {path}: {name} has {n} values, layout says {cnt}")
            blob[o:o + n] = np.frombuffer(f.read(8 * n), dtype="<f8")
            seen.add(name)
    missing = [n for n, _ in layout if n not in seen]
    if missing:
        raise ValueError(f"TEMPO blob {path}: missing fields {missing}")
    return blob


def build_blob(table_dir: str | Path, *, hailaware: bool = True,
               refl10cm_from_melting: bool = False,
               max_hail_diameter: bool = True,
               version: str = TEMPO_DEFAULT_VERSION,
               host_constants: str = "tempo") -> np.ndarray:
    """TEMPO's tempo_init state from the Rust port (woof.core.tempo_rust),
    in TEMPO_FIELDS order; bitwise TEMPO's own Fortran init
    (tests/test_tempo_rust_init.py).

    The Rust init is v3.0.3's.  v3.2.5's initialize_parameters differs from
    it in one value only (params.F90:451, v3.1.0 #32): ``roverrv = rdry / rv``
    replaces the constant 0.622; the tables and every other parameter are
    the same (the table builder changed only verbosity and plumbing).
    """
    from woof.core import tempo_rust

    if host_constants not in HOST_CONSTANT_SETS:
        raise ValueError(f"TEMPO host_constants must be one of {list(HOST_CONSTANT_SETS)}, got "
                         f"{host_constants!r}; another name would run constants nobody selected")
    blob = tempo_rust.build_blob(table_dir, hailaware=hailaware,
                                 refl10cm_from_melting=refl10cm_from_melting,
                                 max_hail_diameter=max_hail_diameter)
    layout = blob_layout((kernel_dir(version) / "tempo_common.cuh").read_text())
    if tempo_rust.layout() != layout:
        raise RuntimeError("rw-tempo blob layout differs from tempo_common.cuh; rebuild rw-tempo")
    if version == "v3.2.5":
        blob = with_v325_parameters(blob, layout)
    if host_constants == "gfs":
        blob = with_gfs_host_constants(blob, layout)
    return blob


def with_v325_parameters(blob: np.ndarray, layout) -> np.ndarray:
    """v3.0.3 tempo_init state -> v3.2.5's (roverrv = rdry / rv, in float64)."""
    offset, o = {}, 0
    for name, n in layout:
        offset[name] = o
        o += n
    out = np.array(blob, dtype=np.float64, copy=True)
    out[offset["roverrv"]] = float(out[offset["rdry"]]) / float(out[offset["rv"]])
    return out


#: Named sets of host physical constants TEMPO can run with.  "tempo": TEMPO's own
#: module defaults (MPAS and WRF leave them).  "gfs": the GFS physics constants
#: (ccpp-physics physics/hooks/physcons.F90) that ccpp-physics mp_tempo_init hands
#: to TEMPO before it recomputes initialize_parameters (mp_tempo.F90:137-149).
HOST_CONSTANT_SETS = ("tempo", "gfs")
GFS_HOST_CONSTANTS = {
    "pi": 4.0 * math.atan(1.0),      # con_pi = 4.0d0*atan(1.0d0)
    "lvap0": 2.5000e+6,              # con_hvap
    "lfus": 3.3358e+5,               # con_hfus
    "rv": 4.6150e+2,                 # con_rv
    "rdry": 2.8705e+2,               # con_rd
    "cp": 1.0046e+3,                 # con_cp
    "t0": 2.7315e+2,                 # con_t0c
    "r_uni": 8.314472,               # con_rgas
    "rho_w": 1000.0,                 # rhowater
}


def with_gfs_host_constants(blob: np.ndarray, layout) -> np.ndarray:
    """TEMPO's tempo_init state -> the state GFS runs TEMPO with.

    ccpp-physics mp_tempo_init (8b1a00854f, physics/MP/TEMPO/mp_tempo.F90:136-149)
    calls tempo_init, then sets pi, lvap0, lfus, lsub = lvap0 + lfus, rv, rdry, cp, t0,
    r_uni and rho_w from the host and calls initialize_parameters() again; the tables
    tempo_init built keep TEMPO's own constants.  This repeats that: the host values,
    then every initialize_parameters line whose value depends on them
    (module_mp_tempo_params.F90, v3.2.5), in the same operation order, in float64.
    Proven bitwise against that Fortran's own dump (tests/test_tempo_gfs_settings.py).
    The blob record ``r`` (v3.0.3's rdry, read by no kernel) follows rdry, as the
    referee dump writes it.
    """
    offset, o = {}, 0
    for name, n in layout:
        offset[name] = (o, n)
        o += n
    out = np.array(blob, dtype=np.float64, copy=True)

    def get(name, i=0):
        return float(out[offset[name][0] + i])

    def put(name, value, i=0):
        out[offset[name][0] + i] = value

    h = GFS_HOST_CONSTANTS
    pi = h["pi"]
    for name in ("pi", "lvap0", "rv", "rdry", "cp", "t0", "r_uni", "rho_w"):
        put(name, h[name])
    lsub = h["lvap0"] + h["lfus"]
    put("lsub", lsub)
    put("r", h["rdry"])
    rho_w, rdry, rv, t0 = h["rho_w"], h["rdry"], h["rv"], h["t0"]
    am_i = pi * get("rho_i") / 6.0
    am_r = pi * rho_w / 6.0
    put("am_i", am_i)
    put("am_r", am_r)
    nrhg_all = offset["am_g"][1]
    am_g = [pi * get("rho_g", m) / 6.0 for m in range(nrhg_all)]
    for m, v in enumerate(am_g):
        put("am_g", v, m)
    put("ar_volume", 4.0 / 3.0 * pi * (2.5e-6) ** 3)
    lfus = lsub - h["lvap0"]
    olfus = 1.0 / lfus
    put("lfus", lfus)
    put("olfus", olfus)
    put("roverrv", rdry / rv)
    put("orv", 1.0 / rv)
    put("rho_not", 101325.0 / (rdry * 298.0))
    put("rho_not0", 101325.0 / (rdry * t0))
    put("d0i", (get("xm0i") / am_i) ** (1.0 / get("bm_i")))
    nrhg = int(get("nrhg"))
    put("xm0g", am_g[nrhg - 1] * get("d0g") ** get("bm_g"))
    obmg = 1.0 / get("bm_g")
    for m in range(nrhg):
        oamg = 1.0 / am_g[m]
        put("oamg", oamg, m)
        put("ocmg", oamg ** obmg, m)
    av_r, av_s = get("av_r"), get("av_s")
    crg9, crg8 = get("crg", 8), get("crg", 7)
    put("t1_qr_qc", pi * 0.25 * av_r * crg9)
    put("t1_qr_qi", pi * 0.25 * av_r * crg9)
    put("t2_qr_qi", pi * 0.25 * am_r * av_r * crg8)
    put("t1_qs_qc", pi * 0.25 * av_s)
    put("t1_qs_qi", pi * 0.25 * av_s)
    c_sqrd, c_cube, sc3 = get("c_sqrd"), get("c_cube"), get("sc3")
    cgg_10_1 = get("cgg", 9)          # cgg(10,1), Fortran order (12, 9)
    put("t1_qs_me", pi * 4.0 * c_sqrd * olfus * 0.86)
    put("t2_qs_me", pi * 4.0 * c_sqrd * olfus * 0.28 * sc3 * math.sqrt(av_s))
    put("t1_qg_me", pi * 4.0 * c_cube * olfus * 0.86 * cgg_10_1)
    return out


@dataclass(frozen=True)
class TempoConfig:
    """ty_tempo_cfgs flags.  Defaults are TEMPO's (and the RRFS v2 profile)."""
    aerosolaware: bool = True
    hailaware: bool = True
    #: Semi-Lagrangian sedimentation (Juang and Hong 2010): 0/False explicit; 1/True TEMPO's own for rain,
    #: graupel and hail (GFS sedi_semi); 2 also snow and cloud ice (woof.core.tempo_substep).
    semi_sedi: bool | int = False
    #: Its sub-step Courant limit (GFS decfl, TEMPO's semi_sedi_factor); 0 is TEMPO's 10.
    semi_sedi_decfl: int = 0
    refl10cm_from_melting: bool = False
    cloud_condensation: bool = True
    refl10cm: bool = True
    re_cloud: bool = True
    re_ice: bool = True
    re_snow: bool = True
    max_hail_diameter: bool = True
    ml_for_bl_nc: bool = False
    surface_emission_before: bool = False
    #: v3.2.x hail-hyperaware (graupel/hail split), TEMPO's default; read
    #: by v3.2.5 only, and forced off without hail-aware as tempo_init does.
    hailhyperaware: bool = True
    #: "closed", "upstream", or None / "auto": upstream in strict numerics,
    #: closed otherwise (:func:`rain_snow_limiter`).
    rain_snow_limiter: str | None = None


class TempoRuntime:
    """Device blob plus compiled module; one ``step`` per microphysics call."""

    def __init__(self, blob_path: str | Path | None = None, *, table_dir: str | Path | None = None,
                 hailaware: bool = True, nz_max: int = 100,
                 max_work_bytes: int = 4 << 30, fmad: bool = False,
                 version: str = TEMPO_DEFAULT_VERSION, precision: str | None = None,
                 host_constants: str = "tempo", snow_moments: str | None = None):
        """``table_dir`` (the four TEMPO table files) builds the blob through
        the Rust tempo_init (:func:`build_blob`); ``blob_path`` reads a
        named-record blob file instead (the Fortran reference dump of the
        same generation).  ``version`` selects the TEMPO generation;
        ``host_constants`` the physical constants (:data:`HOST_CONSTANT_SETS`).
        ``precision`` is the run's ``tempo_precision`` (None: ``"auto"``;
        ``"mixed"`` is woof.core.tempo_mixed, experimental and opt-in).
        ``snow_moments``: None takes TEMPO's corrected snow moments with the rain-snow table built for them
        wherever the binary32 column runs (woof.tempo_assets.corrected_snow_tables); ``"upstream"`` keeps
        v3.2.5's own, as strict numerics and the adjoint's runtimes do."""
        from woof.core.tempo_mixed import use_mixed
        self.version = version
        self.host_constants = host_constants
        directory = kernel_dir(version)
        self.mixed = use_mixed(precision)
        self.fast_float = not self.mixed and fast_float_selected(version)
        #: Both binary32 columns use the tiled layout and the binary32 blob.
        self.tiled = self.fast_float or self.mixed
        self.ctx_dtype = ctx_dtype(version, self.tiled)
        header = (directory / "tempo_common.cuh").read_text()
        self.layout = blob_layout(header)
        if (blob_path is None) == (table_dir is None):
            raise ValueError("TempoRuntime needs exactly one of blob_path or table_dir")
        #: "mass" (corrected) or "upstream": the moments and the rain-snow table are always the same pair.
        self.snow_moments = "upstream"
        if table_dir is not None:
            if self.tiled and snow_moments in (None, "mass"):
                from woof.tempo_assets import corrected_snow_tables
                corrected = corrected_snow_tables(table_dir)
                if corrected is not None:
                    table_dir, self.snow_moments = corrected, "mass"
            blob = build_blob(table_dir, hailaware=hailaware, version=version,
                              host_constants=host_constants)
        else:
            blob = load_blob(blob_path, self.layout)
        blob64 = blob
        self._radii = None
        self._blob64_prefix = None
        self._directory = directory
        self._nz_max = int(nz_max)
        if self.tiled:
            # gfs_radii's binary64 kernel reads parameters only, all stored ahead of the first lookup
            # table (TEMPO_FIELDS order); keep that prefix, not the 1 GB of tables.
            o, first_table = 0, None
            for name, count in self.layout:
                if count >= 100000 and first_table is None:
                    first_table = o
                o += count
            self._blob64_prefix = np.array(blob64[:first_table], dtype=np.float64, copy=True)
            from woof.core.tempo_fast import float_blob
            blob = float_blob(blob, self.layout)
        self.blob = cp.asarray(blob)
        opts = ["-std=c++17", f"-I{directory}", f"-DTEMPO_NZ_MAX={int(nz_max)}"]
        if version != "v3.0.3" or self.mixed:
            # The pinned generation compiles with exactly its old options
            # (the mixed column is not the pinned generation's code).
            opts.append(f"-DTEMPO_GEN={_TEMPO_GEN[version]}")
        # NVRTC/CuPy keys the cache on code and options, not included bytes.
        # A corrected header must never replay an older compiled kernel.
        opts.append(f"-DTEMPO_SOURCE_FINGERPRINT=0x{_source_fingerprint(directory)}")
        if not fmad:
            opts.append("--fmad=false")
        code = _KERNEL
        if self.mixed:
            from woof.core.tempo_mixed import kernel_source
            code = kernel_source(directory, self.snow_moments)
            opts.append("-DGPUWM_TEMPO_MIXED_PRECISION=1")
        elif self.fast_float:
            from woof.core.tempo_fast import kernel_source
            code = kernel_source(directory, self.snow_moments)
            opts.append("-DTEMPO_FAST_FLOAT=1")
            _maxr = os.environ.get("WOOF_TEMPO_MAXRREG", "").strip()
            if _maxr and _maxr != "0":
                opts.append(f"--maxrregcount={int(_maxr)}")
            if os.environ.get("WOOF_TEMPO_DEFER_ZERO", "1").strip() != "0":
                opts.append("-DTEMPO_DEFER_ZERO=1")
        else:
            code = plain_column_text(code)
        self.module = cp.RawModule(code=code, options=tuple(opts))
        if self.mixed:
            from woof.core.tempo_mixed import upload_constant_banks
            upload_constant_banks(self.module, blob64, self.layout)
        sizes = cp.zeros(4, dtype=cp.int64)
        self.module.get_function("tempo_sizes")((1,), (1,), (sizes,))
        self.work_bytes, self.col_bytes, ctx_bytes, self.nz_max = (int(x) for x in sizes.get())
        if ctx_bytes != self.ctx_dtype.itemsize:
            raise RuntimeError(f"TempoCtx size {ctx_bytes} != host {self.ctx_dtype.itemsize}")
        per_col = self.work_bytes + self.col_bytes
        self._max_work_bytes = int(max_work_bytes)
        self._fmad = bool(fmad)
        self.batch = max(1, int(max_work_bytes // per_col))
        self.first_call = True
        self._work = None
        self._cols = None
        self._gfs_fast_mod = None
        self._gfs_fast_work_bytes = 0
        self._gfs_fast_work = None
        self._pointers = {}
        #: Columns per block of the column kernel (one thread per column).
        tpb_raw = os.environ.get("WOOF_TEMPO_TPB", "").strip()
        self.threads_per_block = max(1, int(tpb_raw)) if tpb_raw else 64

    def _pointer_tables(self, arrs, outs, which):
        """Device copies of the field pointer tables, kept per pointer set.

        Breakage this removes: three pageable host-to-device copies per call,
        each of which waits for every kernel already queued (a host sync per
        microphysics call on the forecast path).  A table holds the pointer
        values themselves, so a hit is always the right table.
        """
        key = tuple(a.data.ptr for a in arrs) + tuple(a.data.ptr for a in outs)
        tables = self._pointers.get(key)
        if tables is None:
            if len(self._pointers) >= 8:
                self._pointers.clear()
            tables = (cp.asarray(np.array([a.data.ptr for a in arrs], dtype=np.uint64)),
                      cp.asarray(np.array([a.data.ptr for a in outs], dtype=np.uint64)),
                      cp.asarray(np.array(which, dtype=np.int32)))
            self._pointers[key] = tables
        return tables

    def _gfs_fast_parts(self, ncol):
        if self._gfs_fast_mod is None:
            from woof.core.tempo_gfs_fast import gfs_fast_fingerprint, gfs_fast_source
            code = gfs_fast_source(self._directory, self.snow_moments)
            opts = [
                "-std=c++17", f"-I{self._directory}", f"-DTEMPO_NZ_MAX={self._nz_max}",
                f"-DTEMPO_GEN={_TEMPO_GEN[self.version]}",
                f"-DTEMPO_SOURCE_FINGERPRINT=0x{_source_fingerprint(self._directory)}",
                f"-DTEMPO_GFS_FAST_FP=0x{gfs_fast_fingerprint()}",
            ]
            if not self._fmad:
                opts.append("--fmad=false")
            maxr = os.environ.get("WOOF_TEMPO_GFS_FAST_MAXRREG", "128").strip()
            if maxr and maxr != "0":
                opts.append(f"--maxrregcount={int(maxr)}")
            mod = cp.RawModule(code=code, options=tuple(opts))
            sizes = cp.zeros(3, dtype=cp.int64)
            mod.get_function("tempo_gfs_fast_sizes")((1,), (1,), (sizes,))
            work_bytes, ctx_bytes = (int(x) for x in sizes.get()[:2])
            if ctx_bytes != self.ctx_dtype.itemsize:
                raise RuntimeError(f"TempoCtx size {ctx_bytes} != host {self.ctx_dtype.itemsize}")
            self._gfs_fast_mod = mod
            self._gfs_fast_work_bytes = work_bytes
        budget = self._max_work_bytes
        if "WOOF_TEMPO_WORK_BYTES" not in os.environ:
            try:
                free_mem = cp.cuda.Device().mem_info[0]
                budget = max(budget, min(2 << 30, free_mem // 4))
            except Exception:
                pass
        batch = max(32, int(budget // self._gfs_fast_work_bytes))
        n_alloc = min(ncol, batch)
        n_tiles = -(-n_alloc // 32) * 32
        need_bytes = n_tiles * self._gfs_fast_work_bytes
        if self._gfs_fast_work is None or self._gfs_fast_work.nbytes < need_bytes:
            self._gfs_fast_work = cp.empty(need_bytes // 4, dtype=cp.float32)
        return self._gfs_fast_mod, batch, self._gfs_fast_work

    def _buffers(self, n):
        """The packed columns and the work slots of one batch, borrowed from the card's shared column-scheme arena
        (woof.core.column_scratch) for the batch only: the pack kernel writes every column slot and the column
        kernel writes every work slot before reading it (the reflectivity path, which needs zeros, fills its own),
        and TEMPO runs after the dynamics, when SA-TKE-EDMF, GFS SAS and NSCV are not using the arena.  Held for the
        whole run they were 0.92 GiB of the 60 km 127-level card (MEASURED 1 Dec 2026, CuPy pool census)."""
        from woof.core import column_scratch
        if self.tiled:
            n = -(-n // 32) * 32  # whole tiles (woof.core.tempo_fast, tempo_mixed)
        ncols = n * self.col_bytes // 8
        nwork = n * self.work_bytes // 8
        start = -(-ncols // 64) * 64  # the work slots start on a 512-byte boundary, as their own block did
        buf = column_scratch.borrow((start + nwork) * 8).view(cp.float64)
        return buf[:ncols], buf[start:start + nwork]

    def exner(self, pressure, output):
        """Float32 host Exner, using WOOF's own power routine in both modes."""
        from woof.core import constants as c
        if (pressure.dtype != np.float32 or output.dtype != np.float32
                or pressure.shape != output.shape or not pressure.flags.c_contiguous
                or not output.flags.c_contiguous):
            raise ValueError("TEMPO Exner requires matching contiguous float32 arrays to prevent incorrect addressing")
        n = pressure.size
        self.module.get_function("tempo_adapter_exner")(((n + 127) // 128,), (128,),
            (pressure, output, np.int32(n), np.float32(c.P0), np.float32(c.RCP)))

    def reflectivity(self, state, cfg):
        """Current-state native radar kernel, with bounded column work storage."""
        nz, ny, nx = state.p.shape
        thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
        theta = cp.ascontiguousarray(state.total_theta() if getattr(state, "use_theta_m", 0)
                              else thb + state.thp)
        exner = cp.empty_like(state.p)
        self.exner(state.p, exner)
        # Only temperature, pressure, qv and precipitating moments are read.
        gfs = getattr(cfg, "tempo_profile", "") == "gfs_v17"
        fields = {"t": theta, "p": state.p, "qv": state.qv,
                  "qr": state.qr, "nr": state.nr, "qs": state.qs,
                  "qg": state.qg}
        if not gfs:
            fields.update(ng=state.ng, qb=state.volg)
        ptrs = cp.asarray(np.array([fields.get(n, state.qv).data.ptr
                                    for n in STATE_FIELDS], dtype=np.uint64))
        ctx = np.zeros(1, dtype=self.ctx_dtype)
        ctx["global_dt"] = float(cfg.dt)
        ctx["global_inverse_dt"] = 1 / float(cfg.dt)
        # tempo_profile gfs_v17 runs TEMPO without hail awareness (no ng / volg in the state).
        ctx["hailaware_flag"] = 0 if gfs else 1
        ctx["refl10cm_from_melting_flag"] = int(
            getattr(state, "refl10cm_from_melting", False))
        output = state.scratch((nz, ny, nx), "refl_10cm")
        nt = ny * nx
        pack = self.module.get_function("tempo_pack_adapter")
        kernel = self.module.get_function("tempo_initial_refl")
        for c0 in range(0, nt, self.batch):
            n = min(self.batch, nt - c0)
            cols, work = self._buffers(n)
            work.fill(0)
            grid = ((n + 63) // 64,)
            dims = (np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n))
            pack(grid, (64,), (ptrs, exner, np.uint64(0), np.float64(cfg.dt),
                              *dims, cols))
            kernel(grid, (64,), (self.blob, ctx, np.int32(n), np.int32(nz),
                                np.int32(c0), np.int32(nt), cols, work, output))
        return output

    def gfs_radii(self, fields: dict, land, *, exner=None, eff_out=None, out64=None):
        """GFS v17's TEMPO effective radii for radiation, in microns (kernel tempo_gfs_radii: the
        GFS_rrtmg_pre sequence for imp_physics_tempo).  ``fields`` as for :meth:`step` (only t, p, qv,
        qc, qi, qs, ni are read; with ``exner`` the float32 theta interface); ``land`` a float32
        (ny, nx) mask, 1 where GFS's nint(slmsk) is 1; None: the radii a step leaves, with the state's own nc.  Writes ``eff_out`` (float32 triple) or
        ``out64`` (float64, (3, nz, ny, nx))."""
        arrs = [fields[n] for n in STATE_FIELDS]
        nz, ny, nx = arrs[0].shape
        nt = ny * nx
        adapter = exner is not None
        if (eff_out is None) == (out64 is None):
            raise ValueError("gfs_radii writes exactly one of eff_out or out64")
        module, blob, ctx_dtype, buffers = self._radii_parts()
        suffix = "f32" if arrs[0].dtype == np.float32 else "f64"
        pack = module.get_function("tempo_pack_adapter" if adapter else f"tempo_pack_{suffix}")
        kernel = module.get_function("tempo_gfs_radii")
        ptrs = cp.asarray(np.array([a.data.ptr for a in arrs], dtype=np.uint64))
        ctx = np.zeros(1, dtype=ctx_dtype)
        ctx["global_dt"] = 1.0
        ctx["global_inverse_dt"] = 1.0
        null = np.uint64(0)
        land = null if land is None else cp.ascontiguousarray(land, dtype=cp.float32)
        batch, get = buffers
        for c0 in range(0, nt, batch):
            n = min(batch, nt - c0)
            cols, work = get(n)
            grid = ((n + 63) // 64,)
            dims = (np.int32(nz), np.int32(nt), np.int32(c0), np.int32(n))
            if adapter:
                pack(grid, (64,), (ptrs, exner, null, np.float64(1.0), *dims, cols))
            else:
                pack(grid, (64,), (ptrs, *dims, cols))
            effc, effi, effs = eff_out if eff_out is not None else (None, None, None)
            kernel(grid, (64,), (blob, ctx, np.int32(n), np.int32(nz), np.int32(c0), np.int32(nt),
                                cols, work, land, out64 if out64 is not None else null,
                                effc if effc is not None else null, effi if effi is not None else null,
                                effs if effs is not None else null))

    def _radii_parts(self):
        """(module, device blob, ctx dtype, (batch, buffer getter)) for tempo_gfs_radii: this runtime's own in
        binary64; in a binary32 runtime a binary64 build of the same kernels (radii_text) over the parameter prefix."""
        if not self.tiled:
            return self.module, self.blob, self.ctx_dtype, (self.batch, self._buffers)
        if self._radii is None:
            opts = ["-std=c++17", f"-I{self._directory}", f"-DTEMPO_NZ_MAX={self._nz_max}",
                    f"-DTEMPO_GEN={_TEMPO_GEN[self.version]}",
                    f"-DTEMPO_SOURCE_FINGERPRINT=0x{_source_fingerprint(self._directory)}", "--fmad=false"]
            code = _KERNEL
            if self.snow_moments == "mass":
                from woof.core.tempo_fast import corrected_snow_moments
                code = composed_source(_KERNEL, self._directory, {"tempo_common.cuh": corrected_snow_moments})
            module = cp.RawModule(code=plain_column_text(radii_text(code)), options=tuple(opts))
            sizes = cp.zeros(4, dtype=cp.int64)
            module.get_function("tempo_sizes")((1,), (1,), (sizes,))
            work_bytes, col_bytes = (int(x) for x in sizes.get()[:2])
            batch = max(1, int((1 << 30) // (work_bytes + col_bytes)))
            state = {}

            def get(n):
                if state.get("n", 0) < n:
                    state["cols"] = cp.empty(n * col_bytes, dtype=cp.uint8)
                    state["work"] = cp.empty(n * work_bytes, dtype=cp.uint8)
                    state["n"] = n
                return state["cols"], state["work"]

            self._radii = (module, cp.asarray(self._blob64_prefix), ctx_dtype(self.version, False), (batch, get))
        return self._radii

    def initialize_mpas_surface_emission(self, nwfa, depth, area, output):
        depth = cp.ascontiguousarray(depth, dtype=cp.float64)
        if (nwfa.dtype != np.float32 or output.dtype != np.float32
                or area.dtype != np.float64 or nwfa.size != area.size
                or depth.size != area.size or output.size != area.size):
            raise ValueError("TEMPO surface emission needs matching aerosol, depth and cell-area columns")
        n = area.size
        self.module.get_function("tempo_mpas_emission_init")(((n+127)//128,), (128,),
            (self.blob, nwfa, depth, area, output, np.int32(n)))

    def step(self, fields: dict, dt: float, cfg: TempoConfig = TempoConfig(), *,
             exner=None, surface_emission=None, qc_bl=None, fraction_bl=None,
             eff_out=None, refl_out=None, skip_coldiag: bool = False, land=None) -> dict:
        """Run TEMPO on (nz, ny, nx) fields in place.

        ``fields`` maps every name in STATE_FIELDS to a C-contiguous cupy
        array (float32 or float64, all the same dtype): temperature in K,
        pressure in Pa, w and dz on mass levels, mixing ratios in kg/kg,
        numbers per kg, qb in L/kg.  The UPDATED_FIELDS are written back.
        Returns surface diagnostics (ny, nx) and column diagnostics
        (nz, ny, nx) as float64 cupy arrays.

        With ``exner`` present, float32 host fields instead hold theta and
        graupel volume in m3/kg. Conversion takes place inside the float64
        column. ``surface_emission`` is nwfa2d; the public TEMPO emission
        call runs after physics and before rounding nwfa to host storage.
        ``land`` (float32, 1 on land) gives the fused GFS kernel's single-moment
        cloud TEMPO's sea droplet number off land; without it, and in every other
        kernel, a column has the land number.
        """
        arrs = [fields[n] for n in STATE_FIELDS]
        dtype = arrs[0].dtype
        if any(a.dtype != dtype or not a.flags.c_contiguous for a in arrs):
            raise ValueError("TEMPO fields must share one dtype and be C-contiguous")
        nz, ny, nx = arrs[0].shape
        adapter = exner is not None
        if adapter and (dtype != np.float32 or exner.dtype != dtype
                        or exner.shape != arrs[0].shape or not exner.flags.c_contiguous):
            raise ValueError("TEMPO theta interface requires contiguous float32 Exner matching host fields")
        if surface_emission is not None and (not adapter or surface_emission.dtype != dtype
                or surface_emission.shape != (ny, nx) or not surface_emission.flags.c_contiguous):
            raise ValueError("TEMPO emission requires the float32 theta interface and matching surface shape")
        if cfg.ml_for_bl_nc:
            for array in (qc_bl, fraction_bl):
                if (not adapter or array is None or array.dtype != np.float32
                        or array.shape != arrs[0].shape or not array.flags.c_contiguous):
                    raise ValueError("TEMPO ML cloud radii require supplied contiguous float32 PBL cloud mass and fraction matching the host column; omitting them drops the requested cloud effect")
        if nz > self.nz_max:
            raise ValueError(f"nz={nz} exceeds TEMPO_NZ_MAX={self.nz_max}")
        ncol = ny * nx
        suffix = "f32" if dtype == np.float32 else "f64"
        use_direct = adapter and (eff_out is not None or refl_out is not None or skip_coldiag)
        if use_direct and self.mixed:
            # woof.core.tempo_mixed defines no tempo_unpack_adapter_direct (tempo_fast.DIRECT_ENTRY_POINTS).
            raise ValueError("TEMPO direct outputs (eff_out, refl_out, skip_coldiag) are not offered by the "
                             "mixed column (tempo_precision = \"mixed\"); it writes its column diagnostics")
        effc_out = effi_out = effs_out = None
        if eff_out is not None:
            if not adapter or len(eff_out) != 3:
                raise ValueError("TEMPO direct effective radii require the float32 adapter and a 3-tuple (effc, effi, effs)")
            effc_out, effi_out, effs_out = eff_out
            for arr in (effc_out, effi_out, effs_out):
                if arr is not None and (arr.dtype != np.float32 or arr.shape != arrs[0].shape
                                        or not arr.flags.c_contiguous):
                    raise ValueError("TEMPO direct effective radius outputs must be contiguous float32 matching host fields")
        if refl_out is not None:
            if (not adapter or refl_out.dtype != np.float32 or refl_out.shape != arrs[0].shape
                    or not refl_out.flags.c_contiguous):
                raise ValueError("TEMPO direct reflectivity output must be contiguous float32 matching host fields")
        if land is not None and (land.dtype != np.float32 or land.size != ncol or not land.flags.c_contiguous):
            raise ValueError("TEMPO's land mask must be contiguous float32, one value per column")
        pack = self.module.get_function("tempo_pack_adapter" if adapter else f"tempo_pack_{suffix}")
        if use_direct:
            unpack = self.module.get_function("tempo_unpack_adapter_direct")
        else:
            unpack = self.module.get_function("tempo_unpack_adapter" if adapter else f"tempo_unpack_{suffix}")
        kern = self.module.get_function("tempo_columns")
        which = [STATE_FIELDS.index(n) for n in UPDATED_FIELDS]
        ptrs, out_ptrs, which_d = self._pointer_tables(arrs, [fields[n] for n in UPDATED_FIELDS], which)
        sfc = cp.empty((len(SURFACE_DIAGS), ny, nx), dtype=cp.float64)
        if use_direct or skip_coldiag:
            coldiag = None
        else:
            coldiag = cp.empty((len(COLUMN_DIAGS), nz, ny, nx), dtype=cp.float64)

        ctx = np.zeros(1, dtype=self.ctx_dtype)
        ctx["global_dt"] = dt
        ctx["global_inverse_dt"] = 1.0 / dt
        ctx["aerosolaware_flag"] = int(cfg.aerosolaware)
        ctx["hailaware_flag"] = int(cfg.hailaware)
        ctx["semi_sedi_flag"] = int(cfg.semi_sedi)
        ctx["semi_sedi_decfl"] = int(cfg.semi_sedi_decfl)
        ctx["refl10cm_from_melting_flag"] = int(cfg.refl10cm_from_melting)
        ctx["cloud_condensation_flag"] = int(cfg.cloud_condensation)
        ctx["refl10cm_flag"] = int(cfg.refl10cm)
        ctx["re_cloud_flag"] = int(cfg.re_cloud)
        ctx["re_ice_flag"] = int(cfg.re_ice)
        ctx["re_snow_flag"] = int(cfg.re_snow)
        ctx["max_hail_diameter_flag"] = int(cfg.max_hail_diameter)
        ctx["first_call_main"] = int(self.first_call)
        self.limiter = rain_snow_limiter(cfg.rain_snow_limiter, self.host_constants)
        ctx["rain_snow_closed_flag"] = closed_flag(self.limiter, self.host_constants)
        if self.version == "v3.2.5":
            # tempo_init forces hyperaware off when hail-aware is off.
            ctx["hailhyperaware_flag"] = int(cfg.hailaware and cfg.hailhyperaware)
            ctx["diagnostic_aerosols_flag"] = 0

        tpb = self.threads_per_block
        null_ptr = np.uint64(0)
        use_gfs_fast = (
            self.fast_float and adapter and use_direct
            and self.version == "v3.2.5"
            and not cfg.aerosolaware and not cfg.hailaware and not cfg.hailhyperaware
            and int(cfg.semi_sedi) == 1
            and not cfg.ml_for_bl_nc and not cfg.refl10cm_from_melting
            and surface_emission is None
            and nz <= 190
            and gfs_fast_selected(self.host_constants)
        )
        if use_gfs_fast:
            gmod, gbatch, gwork = self._gfs_fast_parts(ncol)
            gkern = gmod.get_function("tempo_gfs_fast_step")
            gtpb_raw = os.environ.get("WOOF_TEMPO_GFS_FAST_TPB", "").strip()
            gtpb = max(32, int(gtpb_raw)) if gtpb_raw else 128
            for c0 in range(0, ncol, gbatch):
                n = min(gbatch, ncol - c0)
                grid = ((n + gtpb - 1) // gtpb,)
                gkern(grid, (gtpb,), (
                    self.blob, ctx, np.int32(n), np.int32(nz), np.int32(c0), np.int32(ncol),
                    gwork,
                    fields["t"], fields["p"], fields["w"], fields["dz"], exner,
                    fields["qv"], fields["qc"], fields["qr"], fields["qi"],
                    fields["qs"], fields["qg"], fields["ni"], fields["nr"],
                    sfc,
                    refl_out if refl_out is not None else null_ptr,
                    effc_out if effc_out is not None else null_ptr,
                    effi_out if effi_out is not None else null_ptr,
                    effs_out if effs_out is not None else null_ptr,
                    land if land is not None else null_ptr,
                ))
            self.first_call = False
            col_dict = {} if coldiag is None else dict(zip(COLUMN_DIAGS, coldiag))
            return {"surface": dict(zip(SURFACE_DIAGS, sfc)), "column": col_dict}

        use_compact = (
            self.fast_float and adapter and use_direct
            and os.environ.get("WOOF_TEMPO_COMPACT", "1").strip() != "0"
        )
        perm = None
        if use_compact:
            if getattr(self, "_compact_ncol", 0) != ncol:
                self._compact_bucket = cp.empty(ncol, dtype=cp.uint8)
                self._compact_perm = cp.empty(ncol, dtype=cp.int32)
                self._compact_counts = cp.empty(3, dtype=cp.int32)
                self._compact_cursors = cp.empty(3, dtype=cp.int32)
                self._compact_ncol = ncol
            self._compact_counts.fill(0)
            cgrid = ((ncol + 255) // 256,)
            self.module.get_function("tempo_classify_3bucket")(
                cgrid, (256,),
                (fields["qc"], fields["qr"], fields["qi"], fields["qs"], fields["qg"],
                 np.int32(nz), np.int32(ncol), self._compact_bucket, self._compact_counts))
            self.module.get_function("tempo_prefix_3bucket")(
                (1,), (1,), (self._compact_counts, self._compact_cursors))
            self.module.get_function("tempo_scatter_3bucket")(
                cgrid, (256,),
                (self._compact_bucket, np.int32(ncol), self._compact_cursors, self._compact_perm))
            perm = self._compact_perm
            pack = self.module.get_function("tempo_pack_adapter_perm")
            kern = self.module.get_function("tempo_columns_perm")
            unpack = self.module.get_function("tempo_unpack_adapter_direct_perm")
        for c0 in range(0, ncol, self.batch):
            n = min(self.batch, ncol - c0)
            cols, work = self._buffers(n)
            grid = ((n + tpb - 1) // tpb,)
            dims = (np.int32(nz), np.int32(ncol), np.int32(c0), np.int32(n))
            before = surface_emission if cfg.surface_emission_before else None
            after = None if cfg.surface_emission_before else surface_emission
            if use_compact:
                pack(grid, (tpb,), (ptrs, exner, before if before is not None else null_ptr,
                                    np.float64(dt), *dims, perm, cols))
                kern(grid, (tpb,), (self.blob, ctx, np.int32(n), np.int32(nz), np.int32(c0),
                                    perm, cols, work,
                                    qc_bl if cfg.ml_for_bl_nc else null_ptr,
                                    fraction_bl if cfg.ml_for_bl_nc else null_ptr, np.int32(ncol)))
                unpack(grid, (tpb,), (out_ptrs, which_d, np.int32(len(which)),
                                      exner, after if after is not None else null_ptr,
                                      np.float64(dt), *dims, perm, cols, work, sfc,
                                      refl_out if refl_out is not None else null_ptr,
                                      effc_out if effc_out is not None else null_ptr,
                                      effi_out if effi_out is not None else null_ptr,
                                      effs_out if effs_out is not None else null_ptr))
                continue
            pack_args = (ptrs, exner, before if before is not None else null_ptr,
                         np.float64(dt), *dims, cols) if adapter else (ptrs, *dims, cols)
            pack(grid, (tpb,), pack_args)
            kern(grid, (tpb,), (self.blob, ctx, np.int32(n), np.int32(nz), np.int32(c0), cols, work,
                qc_bl if cfg.ml_for_bl_nc else null_ptr,
                fraction_bl if cfg.ml_for_bl_nc else null_ptr, np.int32(ncol)))
            unpack_args = (out_ptrs, which_d, np.int32(len(which)))
            if adapter:
                unpack_args += (exner, after if after is not None else null_ptr,
                                np.float64(dt))
            if use_direct:
                unpack(grid, (tpb,), (*unpack_args, *dims, cols, work, sfc,
                    refl_out if refl_out is not None else null_ptr,
                    effc_out if effc_out is not None else null_ptr,
                    effi_out if effi_out is not None else null_ptr,
                    effs_out if effs_out is not None else null_ptr))
            else:
                unpack(grid, (tpb,), (*unpack_args, *dims, cols, work, sfc,
                    coldiag if coldiag is not None else null_ptr))
        self.first_call = False
        col_dict = {} if coldiag is None else dict(zip(COLUMN_DIAGS, coldiag))
        return {"surface": dict(zip(SURFACE_DIAGS, sfc)), "column": col_dict}


#: One quoted ``#include "..."`` line.  System includes (``<cmath>``) are left
#: for NVRTC, exactly as the ``-I`` compile leaves them.
_QUOTED_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"[ \t]*$', re.M)


def composed_source(code: str = _KERNEL, kernel_dir: Path = KERNEL_DIR, edit: dict | None = None) -> str:
    """``code`` with every quoted ``#include`` replaced by the header's text.

    Each TEMPO header is ``#pragma once``, so expanding a header at its first
    include and dropping its later includes is what the preprocessor does with
    ``-I{kernel_dir}``.  Quoted paths resolve against ``kernel_dir``, as every
    TEMPO include is written (``"tempo_common.cuh"``, ``"../glibc_flt64.cuh"``).

    The runtime compiles ``_KERNEL`` through ``-I`` and binds its compile cache
    to the header bytes with ``TEMPO_SOURCE_FINGERPRINT``.  This one-string
    form is for the checks that compile a TEMPO probe without an include path
    (``tests/test_tempo_device_libm.py``,
    ``tools/tempo_ref/oracle/refute/libm_edge_probe.py``);
    ``tests/test_tempo_runtime_gpu.py`` proves it compiles to the same PTX as
    the ``-I`` build, so what those checks measure is the code the runtime runs.
    ``edit`` maps a header name to a function of its text (the corrected snow moments).
    """

    seen: set[str] = set()

    def expand(source: str) -> str:
        def one(match: re.Match) -> str:
            name = match.group(1)
            if name in seen:
                return ""
            seen.add(name)
            text = (kernel_dir / name).read_text(encoding="utf-8")
            return expand(edit[name](text) if edit and name in edit else text)
        return _QUOTED_INCLUDE.sub(one, source)

    return expand(code)
