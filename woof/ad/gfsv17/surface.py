# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of the GFS v17 surface group (suite ``gfs_v17``; experimental, opt-in).

What is differentiated, as gfs_v17 binds it (woof.core.gfs_v17_bind):

* the surface kernels of ``woof/core/kernels/gfs_surface.cu``: GFS_surface_generic_pre,
  GFS_surface_composites_pre / _inter / _post, sfc_diff (both passes of the surface loop),
  GFS_surface_loop_control_part1 / _part2, sfc_diag, sfc_diag_post, GFS_surface_generic_post
  (and the unbound sfc_ocean / sfc_sice of that file, which compile with them);
* NSST, ``woof/ocean/nsst/nsst.cu`` (sfc_nst_pre + sfc_nst + sfc_nst_post, one pass);
* the GFS sea ice, ``woof/core/kernels/gfs_sice_ocean.cu`` gfs_sfc_sice (Winton three-layer, kice 2).

How (the house method, woof/ad/headers/ad_dual_rev.cuh): each twin is the forward kernel's own
source, compiled again with the active type ``ad::Dual<double>`` (tangent-linear) or
``ad::RevVar<double>`` on a per-thread tape (adjoint).  The forward's trajectory is recorded by the
adjoint's own forward sweep (the tape), which evaluates every value with the forward's binary64
primitives, so the branches it takes are the forward's.  At a switch (sfc_diff's stability regimes and
iteration flags, the loop-control guess/redo flags, the ice melt and snow phase changes, limiters,
fpvs table bins) the derivative is the one of the branch the forward took (exact-against-held.md).
The forward sources are never edited: the twins read their bytes at build time, and
:data:`FORWARD_SHA256` pins them, so an edit of any of them refuses the twin until it is re-proven
(``tests/test_ad_gfsv17_surface.py``).  Two forward texts are rewritten mechanically for the
derivative build only, each rewrite counted (a changed forward text refuses): NSST's state pointers
and stores carry the active type, and the sea-ice kernel becomes a device body with a binary64 table, taking the
snow-melt test's second branch at its tie with no snow (:data:`_SICE_TIE_REWRITES`: the same words, the derivative of
both sides).

Nothing here is imported by a forecast.  All arrays are binary64 CuPy arrays.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
_HERE = Path(__file__).resolve().parent
_AD_HEADER = _ROOT / "woof" / "ad" / "headers" / "ad_dual_rev.cuh"
_SHIMS = _HERE / "surface_shims.cuh"

#: Forward sources the twins are compiled from, as proven (engine int/308-gfsv17 4ba46af5bc).
FORWARD_SHA256 = {
    "woof/core/kernels/gfs_surface.cu": "65bf7423d5a389491df56aa40d19171297f0c6e2429083b18a32d092d72e984a",
    "woof/core/kernels/satmedmf_common.cuh": "30b68fcd2d146c08f20c1ca5f419216c4edd614f372873bd8b43611eb82ee1f2",
    "woof/core/kernels/gfs_physcons.cuh": "fcdecf5a266c9f84b364599e6d6025be48f2b95f664f0b915cd1688e9ac3c461",
    "woof/core/kernels/glibc_flt64.cuh": "a14aff39d4acc74d9c782726d17d0bf7ef726c40235ddeb86d6a1a0bd7c4fcb8",
    "woof/core/kernels/glibc_flt32.cuh": "a8676c8fe5c52073cdb730bb615f71e728ae8e5f1497a74f543476c4aa94e4cb",
    "woof/core/kernels/gfs_sice_ocean.cu": "c0a3fc94ceaa044637e7a73e4c7c3b00b39ea1a9da324afd7fdb3ef04f9f0d09",
    "woof/ocean/nsst/nsst.cu": "71d94b13c9d64058dffd8d8d2b09145f968cc1ed4c858f367b6e2f51ded72aa1",
    "woof/ad/headers/ad_dual_rev.cuh": "85b7d2826f5e72d66f3dc0352d0d8ff62cbf0eb771edb4e6d6a34315ee3dfcbe",
}


class ForwardChanged(RuntimeError):
    """A forward source of the surface twins changed since they were proven."""


def forward_changes(root: Path = _ROOT) -> dict:
    """{path: (pinned, found)} for every pinned forward source whose bytes differ."""
    out = {}
    for rel, pin in FORWARD_SHA256.items():
        p = root / rel
        found = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
        if found != pin:
            out[rel] = (pin, found)
    return out


def check_pins() -> None:
    bad = forward_changes()
    if bad:
        raise ForwardChanged(
            "the GFS v17 surface twins are pinned to forward sources that changed: "
            + ", ".join(f"{k} (pinned {v[0][:12]}, found {v[1][:12]})" for k, v in bad.items())
            + "; re-prove the twins (tools/ad/gfsv17/surface_gates.py) and update FORWARD_SHA256")


_ORIG_FORWARD_CHANGES = forward_changes
_ORIG_CHECK_PINS = check_pins
_PINS_STAT_SIG: tuple | None = None


def _check_pins_cached() -> None:
    """Verify surface forward pins on every call, caching SHA-256 across unchanged file stats."""
    global _PINS_STAT_SIG
    if forward_changes is not _ORIG_FORWARD_CHANGES or check_pins is not _ORIG_CHECK_PINS:
        check_pins()
        return
    fstats = []
    for rel, pin in FORWARD_SHA256.items():
        p = _ROOT / rel
        if p.exists():
            st = p.stat()
            fstats.append((rel, pin, st.st_mtime_ns, st.st_size))
        else:
            fstats.append((rel, pin, -1, -1))
    sig = (str(_ROOT), tuple(fstats))
    if _PINS_STAT_SIG == sig:
        return
    check_pins()
    _PINS_STAT_SIG = sig


def _replace(text: str, old: str, new: str, count: int) -> str:
    n = text.count(old)
    if n != count:
        raise ForwardChanged(f"derivative build of the surface twins: expected {count} of {old!r}, found {n}")
    return text.replace(old, new)


# ------------------------------------------------------------------------------------------------
# gfs_surface.cu
# ------------------------------------------------------------------------------------------------
_SFC_DERIV = r"""
// ===== gpuwm.ad.gfsv17.surface: derivative entries of gfs_surface.cu (the forward's own entries) =====
#ifndef GFSAD_REAL
#define GFSAD_REAL double
#endif
using GFSAD_DT = ad::Dual<GFSAD_REAL>;
using GFSAD_RV = ad::RevVar<GFSAD_REAL>;
template <> __device__ __forceinline__ GFSAD_DT gs_fpvs<GFSAD_DT>(GFSAD_DT t, const double* table) {
  return ad::gfsad_fpvs(t, table);
}
template <> __device__ __forceinline__ GFSAD_RV gs_fpvs<GFSAD_RV>(GFSAD_RV t, const double* table) {
  return ad::gfsad_fpvs(t, table);
}

// tangent-linear: the forward's entry points, T = Dual<GFSAD_REAL> (S holds value, derivative pairs)
GS_ENTRIES(GFSAD_DT, tl)

// adjoint: one column per thread; every field a tape leaf, the forward's column function on the
// active type, every field seeded with its adjoint, one reverse sweep into Xb (accumulated).
#define GFSAD_REV_ARGS const GFSAD_REAL* ad_X, const GFSAD_REAL* ad_Yb, GFSAD_REAL* ad_Y, GFSAD_RV* ad_R, GFSAD_REAL* const* ad_G, \
    int nf, ad::RevNode<GFSAD_REAL>* nodes, GFSAD_REAL* adj, unsigned int max_nodes, int* overflow,        \
    unsigned int* nn, unsigned int* peak, long long n
#define GFSAD_REV_BEGIN                                                                            \
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;              \
  ad::RevTape<GFSAD_REAL> tape(nodes, adj, (size_t)i, (size_t)n, max_nodes, overflow, nn, peak);       \
  for (int f = 0; f < nf; ++f) ad_R[(long long)f * n + i] = tape.input((unsigned int)f, (unsigned long long)i, ad_X[(long long)f * n + i]);
#define GFSAD_REV_END                                                                              \
  for (int f = 0; f < nf; ++f) {                                                                   \
    const GFSAD_RV r = ad_R[(long long)f * n + i];                                                    \
    ad_Y[(long long)f * n + i] = r.v;                                                                 \
    tape.seed(r.idx, ad_Yb[(long long)f * n + i]);                                                    \
  }                                                                                                \
  tape.reverse_sweep(ad_G, false);

extern "C" __global__ void gfs_generic_pre_ad(GFSAD_REV_ARGS, int ivegsrc, int isot) {
  GFSAD_REV_BEGIN GsGenericParams p{ivegsrc, isot}; gs_generic_pre_col<GFSAD_RV>(ad_R, n, i, p); GFSAD_REV_END }
extern "C" __global__ void gfs_composites_pre_ad(GFSAD_REV_ARGS, int frac_grid, int cplflx, int cplice, int kdt,
    double min_lakeice, double min_seaice) {
  GFSAD_REV_BEGIN
  ad_R[(long long)GF_dry * n + i] = GFSAD_RV(0.0); ad_R[(long long)GF_wet * n + i] = GFSAD_RV(0.0);
  ad_R[(long long)GF_icy * n + i] = GFSAD_RV(0.0); ad_R[(long long)GF_flag_cice * n + i] = GFSAD_RV(0.0);
  GsCompPreParams p{frac_grid, cplflx, cplice, kdt, min_lakeice, min_seaice};
  gs_composites_pre_col<GFSAD_RV>(ad_R, n, i, p); GFSAD_REV_END }
extern "C" __global__ void gfs_composites_inter_ad(GFSAD_REV_ARGS) {
  GFSAD_REV_BEGIN gs_composites_inter_col<GFSAD_RV>(ad_R, n, i); GFSAD_REV_END }
extern "C" __global__ void gfs_sfc_diff_ad(GFSAD_REV_ARGS, int ivegsrc, int sfc_z0_type, int redrag, int use_oceanuv,
    int thsfc_loc, int* err) {
  GFSAD_REV_BEGIN GsDiffParams p{ivegsrc, sfc_z0_type, redrag, use_oceanuv, thsfc_loc};
  if (gs_sfc_diff_col<GFSAD_RV>(ad_R, n, i, p)) atomicOr(err, 1); GFSAD_REV_END }
extern "C" __global__ void gfs_loop_part1_ad(GFSAD_REV_ARGS, int iter) {
  GFSAD_REV_BEGIN gs_loop_part1_col<GFSAD_RV>(ad_R, n, i, iter); GFSAD_REV_END }
extern "C" __global__ void gfs_loop_part2_ad(GFSAD_REV_ARGS, int iter, int lsm_is_noahmp, int nstf_name1) {
  GFSAD_REV_BEGIN gs_loop_part2_col<GFSAD_RV>(ad_R, n, i, iter, lsm_is_noahmp, nstf_name1); GFSAD_REV_END }
extern "C" __global__ void gfs_sfc_ocean_ad(GFSAD_REV_ARGS, int lseaspray, int use_oceanuv, const double* table) {
  GFSAD_REV_BEGIN GsOceanParams p{lseaspray, use_oceanuv}; gs_sfc_ocean_col<GFSAD_RV>(ad_R, n, i, p, table); GFSAD_REV_END }
extern "C" __global__ void gfs_sfc_sice_ad(GFSAD_REV_ARGS, double delt, int thsfc_loc, const double* table) {
  GFSAD_REV_BEGIN GsSiceParams p{delt, thsfc_loc}; gs_sfc_sice_col<GFSAD_RV>(ad_R, n, i, p, table); GFSAD_REV_END }
extern "C" __global__ void gfs_composites_post_ad(GFSAD_REV_ARGS, int frac_grid, int thsfc_loc, int lheatstrg,
    double h0facu, double h0facs) {
  GFSAD_REV_BEGIN GsCompPostParams p{frac_grid, thsfc_loc, lheatstrg, h0facu, h0facs};
  gs_composites_post_col<GFSAD_RV>(ad_R, n, i, p); GFSAD_REV_END }
extern "C" __global__ void gfs_sfc_diag_ad(GFSAD_REV_ARGS, int use_oceanuv, int thsfc_loc, const double* table) {
  GFSAD_REV_BEGIN GsDiagParams p{use_oceanuv, thsfc_loc}; gs_sfc_diag_col<GFSAD_RV>(ad_R, n, i, p, table); GFSAD_REV_END }
extern "C" __global__ void gfs_sfc_diag_post_ad(GFSAD_REV_ARGS, int lsm_is_noahmp, int opt_diag, int lssav) {
  GFSAD_REV_BEGIN GsDiagPostParams p{lsm_is_noahmp, opt_diag, lssav}; gs_sfc_diag_post_col<GFSAD_RV>(ad_R, n, i, p); GFSAD_REV_END }
extern "C" __global__ void gfs_generic_post_ad(GFSAD_REV_ARGS, int lssav, int lheatstrg, double dtf, double h0facu,
    double h0facs) {
  GFSAD_REV_BEGIN GsGenericPostParams p{lssav, lheatstrg, dtf, h0facu, h0facs};
  gs_generic_post_col<GFSAD_RV>(ad_R, n, i, p); GFSAD_REV_END }
"""

#: the derivative build of sfc_diag_post: its lssav block evaluates the 10 m wind maximum and the 2 m
#: dew point in binary64 locals whatever T is; in the derivative unit those locals are decltype(T() + 0.0),
#: which is binary64 for T = double and float (the forward's entries in that unit are unchanged) and the
#: active type for the derivative types.
_DIAG_POST_REWRITES = (
    ("__device__ void gs_sfc_diag_post_col(T* S, long long n, long long i, GsDiagPostParams p) {\n",
     "__device__ void gs_sfc_diag_post_col(T* S, long long n, long long i, GsDiagPostParams p) {\n"
     "  using gfsad_w = decltype(T() + 0.0);   // binary64 for double and float, the active type otherwise\n", 1),
    ("    double u = (double)V(u10m), v = (double)V(v10m);\n    double tem = sm_sqrt(",
     "    gfsad_w u = (gfsad_w)V(u10m), v = (gfsad_w)V(v10m);\n    gfsad_w tem = sm_sqrt(", 1),
    ("if (tem > (double)V(wind10mmax))", "if (tem > (gfsad_w)V(wind10mmax))", 1),
    ("    double q = (double)V(q2m);\n    tem = sm_max(sm_div(sm_mul((double)V(ps), q), sm_sub(eps, sm_mul(epsm1, q))), 1.e-8);",
     "    gfsad_w q = (gfsad_w)V(q2m);\n"
     "    tem = sm_max(sm_div(sm_mul((gfsad_w)V(ps), q), sm_sub(eps, sm_mul(epsm1, q))), gfsad_w(1.e-8));", 1),
)


def surface_source() -> str:
    """The derivative unit of gfs_surface.cu: the forward's exact module source, the AD types, the
    shims, and the derivative entries."""
    from woof.core.kernels import module_source
    fwd = module_source("gfs_surface")
    for old, new, count in _DIAG_POST_REWRITES:
        fwd = _replace(fwd, old, new, count)
    return (fwd + "\n" + _AD_HEADER.read_text(encoding="utf-8") + "\n"
            + _SHIMS.read_text(encoding="utf-8") + "\n" + _SFC_DERIV)


def surface_options() -> tuple:
    from woof.core.kernels import module_options
    opts = tuple(module_options("gfs_surface"))
    opts = tuple(o for o in opts if not o.startswith("-std="))
    # no contraction in the derivative build in either numerics mode (a contracted tangent-linear and adjoint
    # differ by more than their transposition allows; woof.numerics keeps --fmad=false only with this marker)
    opts = tuple(o for o in opts if not o.startswith("--fmad="))
    return ("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1") + opts


# ------------------------------------------------------------------------------------------------
# NSST
# ------------------------------------------------------------------------------------------------
_NSST_M = r"""
namespace nsst {
#ifndef GFSAD_REAL
#define GFSAD_REAL double
#endif
#ifdef AD_PURE_FP32
template <typename A> struct GfsadM {
  __device__ static __forceinline__ A exp_(A x) { const float v = ::expf((float)ad::gfsad_v(x)); return ad::gfsad_mk1(x, v, v); }
  __device__ static __forceinline__ A log_(A x) { const float a = (float)ad::gfsad_v(x); return ad::gfsad_mk1(x, ::logf(a), 1.0f / a); }
  __device__ static __forceinline__ A sqrt_(A x) { const float v = ::sqrtf((float)ad::gfsad_v(x)); return ad::gfsad_mk1(x, v, 0.5f / v); }
  __device__ static __forceinline__ A cos_(A x) { const float a = (float)ad::gfsad_v(x); return ad::gfsad_mk1(x, ::cosf(a), -::sinf(a)); }
  __device__ static __forceinline__ A asin_(A x) { const float a = (float)ad::gfsad_v(x); return ad::gfsad_mk1(x, ::asinf(a), 1.0f / ::sqrtf(1.0f - a * a)); }
  __device__ static __forceinline__ A pow_(A x, A y) {
    const float a = (float)ad::gfsad_v(x), b = (float)ad::gfsad_v(y), v = ::powf(a, b);
    return ad::gfsad_mk2(x, y, v, b == 0.0f ? 0.0f : b * ::powf(a, b - 1.0f), a > 0.0f ? v * ::logf(a) : 0.0f);
  }
  __device__ static __forceinline__ A fmod_(A x, A y) {
    const float a = (float)ad::gfsad_v(x), b = (float)ad::gfsad_v(y), v = ::fmodf(a, b);
    return ad::gfsad_mk2(x, y, v, 1.0f, -::rintf((a - v) / b));
  }
};
template <> struct M<ad::Dual<float>> : GfsadM<ad::Dual<float>> {};
template <> struct M<ad::RevVar<float>> : GfsadM<ad::RevVar<float>> {};
#else
template <typename A> struct GfsadM {
  __device__ static __forceinline__ A exp_(A x) { const double v = M<double>::exp_(ad::gfsad_v(x)); return ad::gfsad_mk1(x, v, v); }
  __device__ static __forceinline__ A log_(A x) { const double a = ad::gfsad_v(x); return ad::gfsad_mk1(x, M<double>::log_(a), 1.0 / a); }
  __device__ static __forceinline__ A sqrt_(A x) { const double v = M<double>::sqrt_(ad::gfsad_v(x)); return ad::gfsad_mk1(x, v, 0.5 / v); }
  __device__ static __forceinline__ A cos_(A x) { const double a = ad::gfsad_v(x); return ad::gfsad_mk1(x, M<double>::cos_(a), -::sin(a)); }
  __device__ static __forceinline__ A asin_(A x) { const double a = ad::gfsad_v(x); return ad::gfsad_mk1(x, M<double>::asin_(a), 1.0 / ::sqrt(1.0 - a * a)); }
  __device__ static __forceinline__ A pow_(A x, A y) {
    const double a = ad::gfsad_v(x), b = ad::gfsad_v(y), v = M<double>::pow_(a, b);
    return ad::gfsad_mk2(x, y, v, b == 0.0 ? 0.0 : b * M<double>::pow_(a, b - 1.0), a > 0.0 ? v * M<double>::log_(a) : 0.0);
  }
  __device__ static __forceinline__ A fmod_(A x, A y) {
    const double a = ad::gfsad_v(x), b = ad::gfsad_v(y), v = M<double>::fmod_(a, b);
    return ad::gfsad_mk2(x, y, v, 1.0, -::rint((a - v) / b));
  }
};
template <> struct M<ad::Dual<double>> : GfsadM<ad::Dual<double>> {};
template <> struct M<ad::RevVar<double>> : GfsadM<ad::RevVar<double>> {};
#endif
}  // namespace nsst
"""

_NSST_DERIV = r"""
using GFSAD_DT = ad::Dual<GFSAD_REAL>;
using GFSAD_RV = ad::RevVar<GFSAD_REAL>;
#define GFSAD_NSST_SCALARS const unsigned char* flags, const double* tbpvs, double timestep, double solhr,      \
    double hvap, double cp, double eps, double epsm1, double rvrdm1, double rd, double tgice, double sbc,    \
    int kdt, int nstf_name1, int nstf_name4, int nstf_name5, int lseaspray, int thsfc_loc, int n
#define GFSAD_NSST_C NsstScalars c{timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd, tgice, sbc,             \
    kdt, nstf_name1, nstf_name4, nstf_name5, lseaspray, thsfc_loc, n};

// rows of ad_X: the I_COUNT inputs, then the S_COUNT state fields; ad_Y: the S_COUNT state fields
extern "C" __global__ void gfs_nsst_tl(const GFSAD_REAL* ad_X, const GFSAD_REAL* ad_dX, GFSAD_REAL* ad_Y, GFSAD_REAL* ad_dY, GFSAD_DT* ad_W,
                                       GFSAD_NSST_SCALARS) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  GFSAD_DT* pin[I_COUNT]; GFSAD_DT* pst[S_COUNT];
  for (int k = 0; k < I_COUNT + S_COUNT; ++k) ad_W[(long long)k * n + i] = GFSAD_DT(ad_X[(long long)k * n + i], ad_dX[(long long)k * n + i]);
  for (int k = 0; k < I_COUNT; ++k) pin[k] = ad_W + (long long)k * n;
  for (int k = 0; k < S_COUNT; ++k) pst[k] = ad_W + (long long)(I_COUNT + k) * n;
  GFSAD_NSST_C
  nsst_point_twin<GFSAD_DT>(i, pin, pst, flags, tbpvs, c);
  for (int k = 0; k < S_COUNT; ++k) { ad_Y[(long long)k * n + i] = pst[k][i].v; ad_dY[(long long)k * n + i] = pst[k][i].d; }
}

extern "C" __global__ void gfs_nsst_ad(const GFSAD_REAL* ad_X, const GFSAD_REAL* ad_Yb, GFSAD_REAL* ad_Y, GFSAD_RV* ad_W, GFSAD_REAL* const* ad_G,
                                       ad::RevNode<GFSAD_REAL>* nodes, GFSAD_REAL* adj, unsigned int max_nodes, int* overflow,
                                       unsigned int* nn, unsigned int* peak, GFSAD_NSST_SCALARS) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  ad::RevTape<GFSAD_REAL> tape(nodes, adj, (size_t)i, (size_t)n, max_nodes, overflow, nn, peak);
  GFSAD_RV* pin[I_COUNT]; GFSAD_RV* pst[S_COUNT];
  for (int k = 0; k < I_COUNT + S_COUNT; ++k)
    ad_W[(long long)k * n + i] = tape.input((unsigned int)k, (unsigned long long)i, ad_X[(long long)k * n + i]);
  for (int k = 0; k < I_COUNT; ++k) pin[k] = ad_W + (long long)k * n;
  for (int k = 0; k < S_COUNT; ++k) pst[k] = ad_W + (long long)(I_COUNT + k) * n;
  GFSAD_NSST_C
  nsst_point_twin<GFSAD_RV>(i, pin, pst, flags, tbpvs, c);
  for (int k = 0; k < S_COUNT; ++k) {
    const GFSAD_RV r = pst[k][i];
    ad_Y[(long long)k * n + i] = r.v;
    tape.seed(r.idx, ad_Yb[(long long)k * n + i]);
  }
  tape.reverse_sweep(ad_G, false);
}
"""


def _nsst_point_twin(text: str) -> str:
    start = text.index("template <typename R>\n__device__ void nsst_point(")
    end = text.index("#undef ST\n}\n", start) + len("#undef ST\n}\n")
    body = text[start:end]
    body = _replace(body, "__device__ void nsst_point(", "__device__ void nsst_point_twin(", 1)
    body = _replace(body, "const double* const* __restrict__ in, double* const* __restrict__ st,",
                    "const R* const* __restrict__ in, R* const* __restrict__ st,", 1)
    body = _replace(body, "double dtzm = 0.0;", "R dtzm = R(0.0);", 1)
    body = _replace(body, "= double(", "= R(", body.count("= double("))
    if "double(" in body:
        raise ForwardChanged("derivative build of NSST: a binary64 conversion is left in nsst_point")
    return body


def nsst_source() -> str:
    from woof.ocean import nsst
    fwd = nsst.module_source(False)
    # Work around CUDA 13.2 cicc mis-folding fmin_(fmin_(fmax_(x, 1), 7501), 7500) on RevVar<double>
    # into (x > 1 ? 7500 : 1); integer clamping after truncation is identical on [1, 7501].
    fwd = _replace(fwd, "int jx = (int)fmin_(xj, R(7500.));",
                   "int jx = (int)xj; if (jx < 1) jx = 1; if (jx > 7500) jx = 7500;", 1)
    return (fwd + "\n" + _AD_HEADER.read_text(encoding="utf-8") + "\n#define GFSAD_NO_SM 1\n"
            + _SHIMS.read_text(encoding="utf-8") + "\n" + _NSST_M + "\n" + _nsst_point_twin(fwd) + "\n" + _NSST_DERIV)


# ------------------------------------------------------------------------------------------------
# sea ice (gfs_sice_ocean.cu)
# ------------------------------------------------------------------------------------------------
_SICE_DERIV = r"""
#define GFSAD_SP(k) (ad_W + (long long)(k) * n)
#define GFSAD_SICE_CALL                                                                               \
  SioConst kc{T(hvap), T(cp), T(rd), T(eps), T(epsm1), T(rvrdm1), T(sbc), T(tgice), T(t0c)};          \
  gfsad_sice_body(n, kc, T(delt), thsfc_loc, tb, T(c1), T(c2),                                         \
      GFSAD_SP(0), GFSAD_SP(1), GFSAD_SP(2), GFSAD_SP(3), GFSAD_SP(4), GFSAD_SP(5), GFSAD_SP(6),           \
      GFSAD_SP(7), GFSAD_SP(8), GFSAD_SP(9), GFSAD_SP(10), GFSAD_SP(11), GFSAD_SP(12), GFSAD_SP(13),       \
      GFSAD_SP(14), flag_iter, use_lake_model, islmsk,                                                 \
      GFSAD_SP(15), GFSAD_SP(16), GFSAD_SP(17), GFSAD_SP(18), GFSAD_SP(19), GFSAD_SP(20), GFSAD_SP(21),    \
      GFSAD_SP(22), GFSAD_SP(23), GFSAD_SP(24), GFSAD_SP(25), GFSAD_SP(26), GFSAD_SP(27), GFSAD_SP(28),    \
      GFSAD_SP(29), GFSAD_SP(30), GFSAD_SP(31), GFSAD_SP(32), GFSAD_SP(33), GFSAD_SP(34));
#define GFSAD_SICE_ARGS const unsigned char* flag_iter, const int* use_lake_model, const int* islmsk,        \
    double hvap, double cp, double rd, double eps, double epsm1, double rvrdm1, double sbc, double tgice,      \
    double t0c, double delt, int thsfc_loc, const double* tb, double c1, double c2, long long n
// rows of ad_X: SICE_IN (15) then SICE_INOUT (20); ad_Y: SICE_INOUT
#ifndef GFSAD_REAL
#define GFSAD_REAL double
#endif
#if GFSAD_SICE_MODE == 1
extern "C" __global__ void gfs_sfc_sice_tl(const GFSAD_REAL* ad_X, const GFSAD_REAL* ad_dX, GFSAD_REAL* ad_Y, GFSAD_REAL* ad_dY, T* ad_W, GFSAD_SICE_ARGS) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  for (int k = 0; k < 35; ++k) ad_W[(long long)k * n + i] = T(ad_X[(long long)k * n + i], ad_dX[(long long)k * n + i]);
  GFSAD_SICE_CALL
  for (int k = 0; k < 20; ++k) { ad_Y[(long long)k * n + i] = ad_W[(long long)(15 + k) * n + i].v; ad_dY[(long long)k * n + i] = ad_W[(long long)(15 + k) * n + i].d; }
}
#else
extern "C" __global__ void gfs_sfc_sice_ad(const GFSAD_REAL* ad_X, const GFSAD_REAL* ad_Yb, GFSAD_REAL* ad_Y, T* ad_W, GFSAD_REAL* const* ad_G,
    ad::RevNode<GFSAD_REAL>* nodes, GFSAD_REAL* adj, unsigned int max_nodes, int* overflow, unsigned int* nn,
    unsigned int* peak, GFSAD_SICE_ARGS) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  ad::RevTape<GFSAD_REAL> tape(nodes, adj, (size_t)i, (size_t)n, max_nodes, overflow, nn, peak);
  for (int k = 0; k < 35; ++k) ad_W[(long long)k * n + i] = tape.input((unsigned int)k, (unsigned long long)i, ad_X[(long long)k * n + i]);
  GFSAD_SICE_CALL
  for (int k = 0; k < 20; ++k) {
    const T r = ad_W[(long long)(15 + k) * n + i];
    ad_Y[(long long)k * n + i] = r.v;
    tape.seed(r.idx, ad_Yb[(long long)k * n + i]);
  }
  tape.reverse_sweep(ad_G, false);
}
#endif
"""


#: The derivative build's rule at a tie of the snow-melt test.  ``tmelt <= snowd * dsli`` holds with equality on
#: every ice point with no snow and no surface melt (tmelt = snowd = 0, common on real columns); there both branches
#: give the same words (snowmt 0, snow 0, h1 unchanged), so the forward is untouched,
#: but the first branch's derivative (snow kept: d snow = d snowd) is the derivative of neither side: any snow melts
#: at once (the snow branch sets the surface to melting), and less than none is melted too, so both one-sided
#: derivatives are the second branch's (snow all melted).  The twin takes the second branch at that tie; elsewhere
#: the forward's.
_SICE_TIE_REWRITES = (
    ("    if (tmelt <= snowd * dsli) {\n",
     "    if (tmelt < snowd * dsli || (tmelt == snowd * dsli && snowd > zero)) {   // the tie at no snow: second branch\n",
     1),
)


def sice_source(mode: str, precision: str = "float64") -> str:
    """mode 'tl' or 'ad': the derivative unit of gfs_sice_ocean.cu (T = Dual or RevVar)."""
    from woof.core import gfs_sice_ocean as so
    fwd = Path(so.__file__).resolve().parent.joinpath("kernels", "gfs_sice_ocean.cu").read_text(encoding="utf-8")
    fwd = _replace(fwd, "const T* __restrict__ tb", "const double* __restrict__ tb", fwd.count("const T* __restrict__ tb"))
    # Work around CUDA 13.2 cicc mis-folding sio_min(sio_min(sio_max(x, 1), 7501), 7500) on RevVar<double>
    # into (x > 1 ? 7500 : 1); integer clamping after truncation is identical on [1, SIO_NXPVS].
    fwd = _replace(fwd, "int jx = (int)sio_min(xj, (T)(SIO_NXPVS - 1));",
                   "int jx = (int)xj; if (jx < 1) jx = 1; if (jx > SIO_NXPVS - 1) jx = SIO_NXPVS - 1;", 1)
    fwd = _replace(fwd, 'extern "C" __global__ void gfs_sfc_sice(', "__device__ void gfsad_sice_body(", 1)
    fwd = _replace(fwd, 'extern "C" __global__ void gfs_sfc_ocean(', "__device__ void gfsad_ocean_body(", 1)
    for old, new, count in _SICE_TIE_REWRITES:
        fwd = _replace(fwd, old, new, count)
    sc = "float" if precision == "float32" else "double"
    typ = f"ad::Dual<{sc}>" if mode == "tl" else f"ad::RevVar<{sc}>"
    head = _AD_HEADER.read_text(encoding="utf-8") + "\n#define GFSAD_NO_SM 1\n" + _SHIMS.read_text(encoding="utf-8")
    return (head + f"\n#define SIO_T {typ}\n#define GFSAD_SICE_MODE {1 if mode == 'tl' else 2}\n"
            + fwd + "\n" + _SICE_DERIV)


SICE_OPTIONS = ("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1")

# ------------------------------------------------------------------------------------------------
_MODS: dict = {}
_SHARED_TAPES: dict = {}
_SHARED_WORK: dict = {}


def _module(kind: str, precision: str = "float64"):
    import cupy as cp
    _check_pins_cached()
    f32 = (precision == "float32")
    key = (int(cp.cuda.Device().id), kind, precision)
    if key not in _MODS:
        extra = ("-DGFSAD_REAL=float", "-DAD_PURE_FP32=1") if f32 else ()
        if kind == "surface":
            opts = surface_options()
            if f32:
                opts = tuple(o for o in opts if o != "--fmad=false") + ("--fmad=true",) + extra
            _MODS[key] = cp.RawModule(code=surface_source(), options=opts)
        elif kind == "nsst":
            from woof.ocean import nsst
            opts = tuple(nsst.STRICT_OPTIONS) + ("-DGPUWM_AD_NO_CONTRACTION=1",)
            if f32:
                opts = tuple(o for o in opts if o != "--fmad=false") + ("--fmad=true",) + extra
            _MODS[key] = cp.RawModule(code=nsst_source(), options=opts)
        elif kind in ("sice_tl", "sice_ad"):
            opts = SICE_OPTIONS
            if f32:
                opts = tuple(o for o in opts if o != "--fmad=false") + ("--fmad=true",) + extra
            _MODS[key] = cp.RawModule(code=sice_source(kind[5:], precision=precision), options=opts)
        else:
            raise KeyError(kind)
    return _MODS[key]


class Tape:
    """Per-thread tape storage for ``n`` threads; grows (doubling) when a sweep overflows."""

    def __init__(self, n: int, max_nodes: int = 1024, precision: str = "float64"):
        self.n, self.max_nodes, self.precision = int(n), int(max_nodes), str(precision)
        self.node_bytes = 16 if self.precision == "float32" else 24
        self.adj_dtype = np.float32 if self.precision == "float32" else np.float64
        self.adj_bytes = 4 if self.precision == "float32" else 8
        self._alloc()

    def _alloc(self):
        import cupy as cp
        self.nodes = cp.empty(self.n * self.max_nodes * self.node_bytes, dtype=cp.uint8)
        self.adj = cp.empty(self.n * self.max_nodes, dtype=self.adj_dtype)
        self.overflow = cp.zeros(1, dtype=cp.int32)
        self.nn = cp.zeros(self.n, dtype=cp.uint32)
        self.peak = cp.zeros(1, dtype=cp.uint32)

    def ensure_n(self, n: int):
        if int(n) > self.n:
            self.n = int(n)
            self._alloc()

    def args(self):
        self.overflow[...] = 0
        self.peak[...] = 0
        return (self.nodes, self.adj, np.uint32(self.max_nodes), self.overflow, self.nn, self.peak)

    def grow(self) -> None:
        self.max_nodes *= 2
        self._alloc()

    @property
    def bytes(self) -> int:
        return int(self.n * self.max_nodes * (self.node_bytes + self.adj_bytes))

    def overflowed(self) -> bool:
        return bool(int(self.overflow.get()[0]))

    def peak_nodes(self) -> int:
        return int(self.peak.get()[0])


def _get_shared_tape(n: int, precision: str = "float64", start_nodes: int = 1024) -> Tape:
    import threading
    import cupy as cp
    sptr = int(cp.cuda.get_current_stream().ptr)
    tid = threading.get_ident() if sptr <= 2 else 0
    key = (int(cp.cuda.Device().id), sptr, tid, precision)
    t = _SHARED_TAPES.get(key)
    if t is None:
        if len(_SHARED_TAPES) >= 16:
            _SHARED_TAPES.clear()
        t = Tape(n, start_nodes, precision=precision)
        _SHARED_TAPES[key] = t
    else:
        t.ensure_n(n)
    return t


def _get_shared_work(nbytes: int):
    import threading
    import cupy as cp
    sptr = int(cp.cuda.get_current_stream().ptr)
    tid = threading.get_ident() if sptr <= 2 else 0
    key = (int(cp.cuda.Device().id), sptr, tid)
    w = _SHARED_WORK.get(key)
    if w is None or int(w.nbytes) < int(nbytes):
        if len(_SHARED_WORK) >= 16:
            _SHARED_WORK.clear()
        w = cp.empty(int(nbytes), dtype=cp.uint8)
        _SHARED_WORK[key] = w
    return w


def _grad_table(Xb, nrows: int, n: int):
    import cupy as cp
    esz = int(Xb.dtype.itemsize)
    return cp.asarray(np.asarray([Xb.data.ptr + esz * k * n for k in range(nrows)], dtype=np.uint64))


def _launch(fn, n, args, block=128):
    fn(((n + block - 1) // block,), (block,), args)


# ------------------------------------------------------------------------------------------------
class SurfaceTwin:
    """TL and AD of one gfs_surface.cu scheme on the whole surface buffer S (fields x columns)."""

    def __init__(self, n: int, precision: str = "float64"):
        from woof.core.gfs_surface import FIELDS
        self.n = int(n)
        self.nf = len(FIELDS)
        self.precision = str(precision)
        self.rev_bytes = 16 if self.precision == "float32" else 24
        self.tape = _get_shared_tape(self.n, precision=self.precision, start_nodes=1024)

    def tl(self, scheme: str, X, dX, args):
        import cupy as cp
        dt = cp.float32 if self.precision == "float32" else cp.float64
        Sd = cp.stack([cp.asarray(X, dtype=dt), cp.asarray(dX, dtype=dt)], axis=-1).copy()
        _launch(_module("surface", self.precision).get_function(scheme + "_tl"), self.n, (Sd, np.int64(self.n)) + tuple(args))
        return Sd[..., 0].copy(), Sd[..., 1].copy()

    def ad(self, scheme: str, X, Yb, args):
        import cupy as cp
        dt = cp.float32 if self.precision == "float32" else cp.float64
        Xc = cp.ascontiguousarray(X, dtype=dt)
        Ybc = cp.ascontiguousarray(Yb, dtype=dt)
        fn = _module("surface", self.precision).get_function(scheme + "_ad")
        R = _get_shared_work(self.nf * self.n * self.rev_bytes)
        Y = cp.empty_like(Xc)
        while True:
            Xb = cp.zeros_like(Xc)
            G = _grad_table(Xb, self.nf, self.n)
            _launch(fn, self.n, (Xc, Ybc, Y, R, G, np.int32(self.nf)) + self.tape.args() + (np.int64(self.n),) + tuple(args))
            if not self.tape.overflowed():
                return Y, Xb
            self.tape.grow()


class NsstTwin:
    """TL and AD of one NSST pass: X = (23 inputs, 29 state) rows, Y = the 29 state rows."""

    def __init__(self, n: int, precision: str = "float64"):
        from woof.ocean import nsst
        self.n = int(n)
        self.nin, self.nst = len(nsst.INPUTS), len(nsst.STATE)
        self.precision = str(precision)
        self.rev_bytes = 16 if self.precision == "float32" else 24
        self.tape = _get_shared_tape(self.n, precision=self.precision, start_nodes=1024)

    @staticmethod
    def scalars(flags, *, timestep, kdt, solhr, nstf_name1=2, nstf_name4=0, nstf_name5=0, lseaspray=True,
                thsfc_loc=True, table=None):
        from woof.ocean import nsst
        table = nsst.fpvs_table() if table is None else table
        return (flags, table, np.float64(timestep), np.float64(solhr), np.float64(nsst.CON_HVAP),
                np.float64(nsst.CON_CP), np.float64(nsst.CON_EPS), np.float64(nsst.CON_EPSM1),
                np.float64(nsst.CON_FVIRT), np.float64(nsst.CON_RD), np.float64(nsst.CON_TICE),
                np.float64(nsst.CON_SBC), np.int32(kdt), np.int32(nstf_name1), np.int32(nstf_name4),
                np.int32(nstf_name5), np.int32(bool(lseaspray)), np.int32(bool(thsfc_loc)), np.int32(flags.size))

    def tl(self, X, dX, scal):
        import cupy as cp
        dt = cp.float32 if self.precision == "float32" else cp.float64
        Xc, dXc = cp.ascontiguousarray(X, dtype=dt), cp.ascontiguousarray(dX, dtype=dt)
        Y = cp.empty((self.nst, self.n), dtype=dt); dY = cp.empty((self.nst, self.n), dtype=dt)
        W = cp.empty((self.nin + self.nst) * self.n * 2, dtype=dt)
        _launch(_module("nsst", self.precision).get_function("gfs_nsst_tl"), self.n, (Xc, dXc, Y, dY, W) + tuple(scal))
        return Y, dY

    def ad(self, X, Yb, scal):
        import cupy as cp
        dt = cp.float32 if self.precision == "float32" else cp.float64
        Xc, Ybc = cp.ascontiguousarray(X, dtype=dt), cp.ascontiguousarray(Yb, dtype=dt)
        fn = _module("nsst", self.precision).get_function("gfs_nsst_ad")
        W = _get_shared_work((self.nin + self.nst) * self.n * self.rev_bytes)
        Y = cp.empty((self.nst, self.n), dtype=dt)
        while True:
            Xb = cp.zeros_like(Xc)
            G = _grad_table(Xb, self.nin + self.nst, self.n)
            _launch(fn, self.n, (Xc, Ybc, Y, W, G) + self.tape.args() + tuple(scal))
            if not self.tape.overflowed():
                return Y, Xb
            self.tape.grow()


class SiceTwin:
    """TL and AD of gfs_sfc_sice: X = SICE_IN (15) + SICE_INOUT (20) rows, Y = the SICE_INOUT rows."""

    def __init__(self, n: int, precision: str = "float64"):
        self.n = int(n)
        self.precision = str(precision)
        self.rev_bytes = 16 if self.precision == "float32" else 24
        self.tape = _get_shared_tape(self.n, precision=self.precision, start_nodes=1024)

    def scalars(self, flag_iter, use_lake_model, islmsk, *, delt, thsfc_loc=True):
        import cupy as cp
        from woof.core import gfs_sice_ocean as so
        tb, c1, c2 = so._table("float64", cp.cuda.Device().id)
        return (cp.ascontiguousarray(flag_iter).astype(cp.uint8), cp.ascontiguousarray(use_lake_model).astype(cp.int32),
                cp.ascontiguousarray(islmsk).astype(cp.int32), np.float64(so.CON_HVAP), np.float64(so.CON_CP),
                np.float64(so.CON_RD), np.float64(so.CON_EPS), np.float64(so.CON_EPSM1), np.float64(so.CON_FVIRT),
                np.float64(so.CON_SBC), np.float64(so.CON_TICE), np.float64(so.CON_T0C), np.float64(delt),
                np.int32(bool(thsfc_loc)), tb, np.float64(c1), np.float64(c2), np.int64(self.n))

    def tl(self, X, dX, scal):
        import cupy as cp
        dt = cp.float32 if self.precision == "float32" else cp.float64
        Xc, dXc = cp.ascontiguousarray(X, dtype=dt), cp.ascontiguousarray(dX, dtype=dt)
        Y = cp.empty((20, self.n), dtype=dt); dY = cp.empty((20, self.n), dtype=dt)
        W = cp.empty(35 * self.n * 2, dtype=dt)
        _launch(_module("sice_tl", self.precision).get_function("gfs_sfc_sice_tl"), self.n, (Xc, dXc, Y, dY, W) + tuple(scal))
        return Y, dY

    def ad(self, X, Yb, scal):
        import cupy as cp
        dt = cp.float32 if self.precision == "float32" else cp.float64
        Xc, Ybc = cp.ascontiguousarray(X, dtype=dt), cp.ascontiguousarray(Yb, dtype=dt)
        fn = _module("sice_ad", self.precision).get_function("gfs_sfc_sice_ad")
        W = _get_shared_work(35 * self.n * self.rev_bytes)
        Y = cp.empty((20, self.n), dtype=dt)
        while True:
            Xb = cp.zeros_like(Xc)
            G = _grad_table(Xb, 35, self.n)
            _launch(fn, self.n, (Xc, Ybc, Y, W, G) + self.tape.args() + tuple(scal))
            if not self.tape.overflowed():
                return Y, Xb
            self.tape.grow()
