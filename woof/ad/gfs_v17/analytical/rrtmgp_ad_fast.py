# SPDX-License-Identifier: Apache-2.0
"""Source-generated pure-FP32 + Dekker df32 (0 .f64 PTX ops) twin for GFS v17 RRTMGP radiation.

Compiles the SHA256-pinned forward source ``woof/core/kernels/gfs_rrtmgp.cu`` directly with:
  * Forward: ``R = float``, ``D = gad_f32::df32`` (48-bit Dekker double-float for SW 2-stream),
    compensated ``df32`` ``lw_sources`` and ``gfs_rad_reduce``, and exact integer McICA masks.
  * Tangent-linear (``mode='tl'``): ``R = gad_f32::DualF32``, ``D = gad_f32::DualDf32`` (48-bit
    primal and tangent for SW 2-stream, compensated ``DualDf32`` ``lw_sources`` and ``gfs_rad_reduce``).
  * Adjoint (``mode='ad'``): ``R = gad_f32::AV`` (8-byte pure-FP32 reverse scalar) with warp-local
    L1/L2-hot tape for ``gfs_rad_lw_rev_f32`` / ``gfs_rad_sw_rev_f32`` (calling pinned ``gfs_rrtmgp.cu``
    device functions directly) and 48-bit ``df32`` ``sw_2stream`` reverse + ``df32`` warp reductions.

Zero forward files are modified and ``check_pins()`` is enforced on every build.
"""
from __future__ import annotations

import ctypes
import hashlib
import re
from pathlib import Path

import numpy as np

from woof.core import gfs_radiation as gr
from woof.ad.gfs_v17.radiation import twin as RT

_RAD_DIR = Path(RT.__file__).resolve().parent
_ROOT = RT._ROOT

# Exact integer/df32 replacements for the 3 double-only McICA routines in pinned gfs_rrtmgp.cu
# so the entire compiled module emits 0 .f64 PTX instructions while preserving McICA sampling.
_OLD_MT_NEXT = """  // UFS physics is built with default reals promoted to 8 bytes: both branches of the
  // Fortran give the unsigned value over 2**32 - 1.
  return (double)y / 4294967295.0;
}"""

_NEW_MT_NEXT_U32 = """  return y;
}"""

_OLD_MT_SIG = "__device__ __forceinline__ double mt_next(MT& s) {"
_NEW_MT_SIG = "__device__ __forceinline__ unsigned int mt_next(MT& s) {"

_OLD_SEEDS_LOOP = """    const double h = mt_next(s);
    double c = ceil(h * (double)ipsdlim);
    int v = (int)c; if (v < 1) v = 1;"""

_NEW_SEEDS_LOOP = """    const unsigned int y = mt_next(s);
    const unsigned long long num = (unsigned long long)y * (unsigned long long)ipsdlim;
    int v = (int)((num + 4294967294ULL) / 4294967295ULL);
    if (v < 1) v = 1;"""

_OLD_SEEDS_COOP = """      const double h = (double)y / 4294967295.0;
      int val = (int)ceil(h * (double)ipsdlim);
      if (val < 1) val = 1;"""

_NEW_SEEDS_COOP = """      const unsigned long long num = (unsigned long long)y * (unsigned long long)ipsdlim;
      int val = (int)((num + 4294967294ULL) / 4294967295ULL);
      if (val < 1) val = 1;"""

_OLD_MASK_BODY = """extern "C" __global__ void gfs_rad_mask(int nc, int nlay, int ngpt, const int* seeds,
                                        const double* cf64, const double* alpha64,
                                        const int* active, unsigned int* mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;
  const int words = (ngpt + 31) / 32;
  unsigned int* m = mask + (size_t)i * nlay * words;
  for (int w = 0; w < nlay * words; ++w) m[w] = 0u;
  if (!active[i]) return;
  int fst = -1, lst = -1;
  for (int k = 0; k < nlay; ++k) if (cf64[(size_t)k * nc + i] > 0.0) { if (fst < 0) fst = k; lst = k; }
  if (fst < 0) return;
  MT s;
  mt_seed(s, seeds[i]);
  double prev[NGPT_LW], cur[NGPT_LW];
  for (int k = 0; k <= lst; ++k) {
    for (int g = 0; g < ngpt; ++g) cur[g] = mt_next(s);
    if (k >= fst) {
      const double thr = 1.0 - cf64[(size_t)k * nc + i];
      for (int g = 0; g < ngpt; ++g) {
        bool c;
        if (k == fst) c = cur[g] > thr;
        else {
          const double rho = alpha64[(size_t)(k - 1) * nc + i];   // overlap_param(ilay-1)
          c = (cur[g] <= rho) ? (prev[g] > thr) : (cur[g] > thr);
        }
        if (c) m[k * words + (g >> 5)] |= (1u << (g & 31));
      }
    }
    for (int g = 0; g < ngpt; ++g) prev[g] = cur[g];
  }
}"""

_NEW_MASK_BODY = """extern "C" __global__ void gfs_rad_mask(int nc, int nlay, int ngpt, const int* seeds,
                                        const float* cf32, const float* alpha32,
                                        const int* active, unsigned int* mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;
  const int words = (ngpt + 31) / 32;
  unsigned int* m = mask + (size_t)i * nlay * words;
  for (int w = 0; w < nlay * words; ++w) m[w] = 0u;
  if (!active[i]) return;
  int fst = -1, lst = -1;
  for (int k = 0; k < nlay; ++k) if (cf32[(size_t)k * nc + i] > 0.0f) { if (fst < 0) fst = k; lst = k; }
  if (fst < 0) return;
  MT s;
  mt_seed(s, seeds[i]);
  unsigned int prev[NGPT_LW], cur[NGPT_LW];
  for (int k = 0; k <= lst; ++k) {
    for (int g = 0; g < ngpt; ++g) cur[g] = mt_next(s);
    if (k >= fst) {
      const unsigned int thr = gad_f32::df32_to_u32_scale(gad_f32::df32(1.0f) - cf32[(size_t)k * nc + i]);
      const unsigned int rho = (k == fst) ? 0u : gad_f32::df32_to_u32_scale(gad_f32::df32(alpha32[(size_t)(k - 1) * nc + i]));
      for (int g = 0; g < ngpt; ++g) {
        const bool c = (k == fst) ? (cur[g] > thr) : ((cur[g] <= rho) ? (prev[g] > thr) : (cur[g] > thr));
        if (c) m[k * words + (g >> 5)] |= (1u << (g & 31));
      }
    }
    for (int g = 0; g < ngpt; ++g) prev[g] = cur[g];
  }
}"""

_OLD_LW_SOURCES = """__device__ __forceinline__ void lw_sources(int L, const R* lsrc, const R* lev, const R* tl, const R* tr,
                                           R* sdn, R* sup) {
  const R thr = sqrt(sqrt((R)R_EPS));
  for (int k = 0; k < L; ++k) {
    const R t = tl[k], x = tr[k];
    R fact;
    if (t > thr) fact = ((R)1 - x) / t - x;
    else fact = t * ((R)0.5 + t * (-((R)1 / (R)3) + t * (R)1 / (R)8));
    sup[k] = ((R)1 - x) * lev[k + 1] + (R)2 * fact * (lsrc[k] - lev[k + 1]);
    sdn[k] = ((R)1 - x) * lev[k] + (R)2 * fact * (lsrc[k] - lev[k]);
  }
}"""

_NEW_LW_SOURCES_FWD = """__device__ __forceinline__ void lw_sources(int L, const R* lsrc, const R* lev, const R* tl, const R* tr,
                                           R* sdn, R* sup) {
  using gad_f32::df32;
  const float thr = 1.220703125e-4f;
  for (int k = 0; k < L; ++k) {
    const df32 t(tl[k]), x = gad_f32::exp(-t);
    df32 fact;
    if (tl[k] > thr) fact = (df32(1.0f) - x) / t - x;
    else {
      const df32 c13(0.3333333432674408f, -9.934107459914723e-9f);
      fact = t * (df32(0.5f) + t * (-c13 + t * 0.125f));
    }
    const df32 omx = df32(1.0f) - x;
    const df32 f2 = fact * 2.0f;
    sup[k] = (float)(omx * lev[k + 1] + f2 * (df32(lsrc[k]) - lev[k + 1]));
    sdn[k] = (float)(omx * lev[k] + f2 * (df32(lsrc[k]) - lev[k]));
  }
}"""

_NEW_LW_SOURCES_TL = """__device__ __forceinline__ void lw_sources(int L, const R* lsrc, const R* lev, const R* tl, const R* tr,
                                           R* sdn, R* sup) {
  using gad_f32::df32;
  using gad_f32::DualDf32;
  const float thr = 1.220703125e-4f;
  for (int k = 0; k < L; ++k) {
    const DualDf32 t(tl[k]), x = gad_f32::exp(-t);
    DualDf32 fact;
    if (tl[k].v > thr) fact = (DualDf32(1.0f) - x) / t - x;
    else {
      const DualDf32 c13(df32(0.3333333432674408f, -9.934107459914723e-9f));
      fact = t * (DualDf32(0.5f) + t * (-c13 + t * 0.125f));
    }
    const DualDf32 omx = DualDf32(1.0f) - x;
    const DualDf32 f2 = fact * 2.0f;
    const DualDf32 ls(lsrc[k]), l0(lev[k]), l1(lev[k + 1]);
    sup[k] = (R)(omx * l1 + f2 * (ls - l1));
    sdn[k] = (R)(omx * l0 + f2 * (ls - l0));
  }
}"""

_OLD_REDUCE = """  R tot = 0;
  for (int b = 0; b < nbnd; ++b) {
    const int s = band_lims[b * 2] - 1, e = band_lims[b * 2 + 1] - 1;
    R bs = gflux[((size_t)lv * ng + s) * nc + i];
    for (int g = s + 1; g <= e; ++g) bs = bs + gflux[((size_t)lv * ng + g) * nc + i];
    if (b == 0) tot = bs; else tot = tot + bs;
    if (bands_out && lv == band_level) bands_out[(size_t)b * ntot + col0 + i] = bs;
  }
  out[(size_t)lv * ntot + col0 + i] = tot;"""

_NEW_REDUCE_COMP = """  D tot = (D)0;
  for (int b = 0; b < nbnd; ++b) {
    const int s = band_lims[b * 2] - 1, e = band_lims[b * 2 + 1] - 1;
    D bs = (D)gflux[((size_t)lv * ng + s) * nc + i];
    for (int g = s + 1; g <= e; ++g) bs = bs + (D)gflux[((size_t)lv * ng + g) * nc + i];
    if (b == 0) tot = bs; else tot = tot + bs;
    if (bands_out && lv == band_level) bands_out[(size_t)b * ntot + col0 + i] = (R)bs;
  }
  out[(size_t)lv * ntot + col0 + i] = (R)tot;"""


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise RuntimeError(f"rrtmgp_ad_fast: expected 1 occurrence of {label}, found {n}")
    return src.replace(old, new)


def _strip_sw_double_literals(src: str) -> str:
    """Replace double literals inside sw_2stream with exact float32 / df32 literals (0 .f64 PTX ops)."""
    subs = (
        ("const D min_k = (D)1.e4 * (D)2.220446049250313e-16;",
         "const D min_k = (D)1.0e4f * (D)2.220446049250313e-16f;"),
        ("const D min_mu0 = sqrt((D)2.220446049250313e-16);",
         "const D min_mu0 = sqrt((D)2.220446049250313e-16f);"),
        ("const D gamma1 = ((D)8 - w0 * ((D)5 + (D)3 * gs)) * (D).25;",
         "const D gamma1 = ((D)8 - w0 * ((D)5 + (D)3 * gs)) * (D)0.25f;"),
        ("const D gamma2 = (D)3 * (w0 * ((D)1 - gs)) * (D).25;",
         "const D gamma2 = (D)3 * (w0 * ((D)1 - gs)) * (D)0.25f;"),
        ("RT = w0 * RT / ((fabs((D)1 - k_mu * k_mu) >= (D)2.220446049250313e-16) ? d1 : (D)2.220446049250313e-16);",
         "RT = w0 * RT / ((fabs((D)1 - k_mu * k_mu) >= (D)2.220446049250313e-16f) ? d1 : (D)2.220446049250313e-16f);"),
        ("const D gamma3 = ((D)2 - (D)3 * mu * gs) * (D).25;",
         "const D gamma3 = ((D)2 - (D)3 * mu * gs) * (D)0.25f;"),
        ("(D)2.0 * (kg3 - alpha2 * k_mu) * e1 * Tn);",
         "(D)2.0f * (kg3 - alpha2 * k_mu) * e1 * Tn);"),
        ("(D)2.0 * (kg4 + alpha1 * k_mu) * e1);",
         "(D)2.0f * (kg4 + alpha1 * k_mu) * e1);"),
        ("Rdir = dmax((D)0.0, dmin(Rdir, ((D)1.0 - Tn)));",
         "Rdir = dmax((D)0.0f, dmin(Rdir, ((D)1.0f - Tn)));"),
        ("Tdir = dmax((D)0.0, dmin(Tdir, ((D)1.0 - Tn - Rdir)));",
         "Tdir = dmax((D)0.0f, dmin(Tdir, ((D)1.0f - Tn - Rdir)));"),
    )
    for a, b in subs:
        src = _replace_once(src, a, b, f"sw_2stream literal {a!r}")
    return src


def _strip_r_double_literals(src: str) -> str:
    """Ensure every (R) literal in gfs_rrtmgp.cu is float32 so no .f64 constants or casts appear."""
    # Convert (R)1.23e-4 style double literals to float literals (still exact in FP32)
    src = _replace_once(src, "#define DEPS 2.220446049250313e-16", "#define DEPS 2.220446049250313e-16f", "DEPS")
    src = _replace_once(src, "#define R_PI ((R)3.141592653589793)", "#define R_PI ((R)3.141592653589793f)", "R_PI")
    src = _replace_once(src, "const R amdw = (R)(28.9644 / 18.0154), amdo3 = (R)(28.9644 / 47.9982);",
                        "const R amdw = (R)(28.9644f / 18.0154f), amdo3 = (R)(28.9644f / 47.9982f);", "amdw/amdo3")
    src = _replace_once(src, "const R D = (R)(1.0 / 0.6096748751);",
                        "const R D = (R)(1.0f / 0.6096748751f);", "LW D")
    # Convert remaining `(R)<double_literal>` patterns (including 1e-6 without dot) to `(R)<float_literal>f`
    src = re.sub(r"\(R\)((\d+\.\d*|\.\d+)([eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![fF\w])", lambda m: f"(R){m.group(1)}f", src)
    return src


def _replace_trig_pure(src: str) -> str:
    """Replace sin()/cos() in gfs_rad_prep and gfs_dcyc2t3 with pure-FP32 Cody-Waite (0 .f64 PTX ops)."""
    subs = (
        ("const R sinl = sin(in.lat[i]), cosl = cos(in.lat[i]);",
         "const R sinl = gad_f32::sin_pure(in.lat[i]), cosl = gad_f32::cos_pure(in.lat[i]);"),
        ("const R czn = C.sdec * sinl + C.cdec * cosl * cos(cns + in.lon[i]);",
         "const R czn = C.sdec * sinl + C.cdec * cosl * gad_f32::cos_pure(cns + in.lon[i]);"),
        ("xcosz = C.sdec * sinl + C.cdec * cosl * cos(cns + in.lon[i]);",
         "xcosz = C.sdec * sinl + C.cdec * cosl * gad_f32::cos_pure(cns + in.lon[i]);"),
    )
    for old, new in subs:
        if old not in src:
            raise RuntimeError(f"rrtmgp_ad_fast: trig pattern not found: {old!r}")
        src = src.replace(old, new)
    return src


def build_lw_sw_rev_source() -> str:
    """Generate zero-tape pure-FP32 + DualN<6/7/8> + df32 LW/SW reverse source from pinned gfs_rrtmgp.cu."""
    RT.check_pins()
    src = (_ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text()

    def _slice(start_marker: str, end_marker: str, include_end: bool = False) -> str:
        i0 = src.index(start_marker)
        i1 = src.index(end_marker, i0)
        if include_end:
            i1 += len(end_marker)
        return src[i0:i1]

    # Extract passive float32 table structs verbatim from pinned gfs_rrtmgp.cu
    structs_src = _slice("struct GasTab {", "__device__ __forceinline__ R rmax(")
    structs_src = re.sub(r"\bR\b", "float", structs_src)

    # Extract pinned gas + Planck + cloud + inc2 device functions verbatim
    gas_funcs = _slice("__device__ __forceinline__ R rmax(", "// Column inputs, chunk view.")
    # Strip trailing comment header line if any
    gas_funcs = gas_funcs.rstrip()
    if gas_funcs.endswith("// ------------------------------------------------------------------------------------------"):
        gas_funcs = gas_funcs[:gas_funcs.rfind("// ---")]
    cld_funcs = _slice("__device__ __forceinline__ void lut_one(", "struct GasVmr {")
    cld_funcs = cld_funcs.rstrip()
    # Strip leading comment block before GasVmr
    idx_c = cld_funcs.rfind("// Column gas amounts")
    if idx_c != -1:
        cld_funcs = cld_funcs[:idx_c]

    # Strip double literals and adapt table pointers to passive const float*
    funcs_tpl = gas_funcs + "\n\n" + cld_funcs
    funcs_tpl = re.sub(r"\(R\)((\d+\.\d*|\.\d+)([eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![fF\w])",
                       lambda m: f"(R){m.group(1)}f", funcs_tpl)
    for old, new in (
        ("const R* vr = T.vmr_ref", "const float* vr = T.vmr_ref"),
        ("const R* k,", "const float* k,"),
        ("const R* b = k", "const float* b = k"),
        ("const R* tb = T.totplnk", "const float* tb = T.totplnk"),
        ("const R* tt,", "const float* tt,"),
        ("const R* ts, const R* ta,", "const float* ts, const float* ta,"),
        ("__device__ __forceinline__ R kmaj(", "__device__ __forceinline__ float kmaj("),
        ("#ifdef GFS_FP64\n#define OP_EPS (3.0 * 2.2250738585072014e-308)\n#else\n#define OP_EPS (3.0f * 1.17549435e-38f)\n#endif", ""),
    ):
        if old not in funcs_tpl:
            raise RuntimeError(f"rrtmgp_ad_fast: build_lw_sw_rev_source missing {old!r}")
        funcs_tpl = funcs_tpl.replace(old, new)

    # Instantiate verbatim pinned optics functions for passive float, DualF32, DualN<6/7/8>
    ns_blocks = []
    for ns, rtype in (
        ("fwd_f32", "float"),
        ("d1", "gad_f32::DualF32"),
        ("dn6", "gad_f32::DualN<6>"),
        ("dn7", "gad_f32::DualN<7>"),
        ("dn8", "gad_f32::DualN<8>"),
    ):
        ns_blocks.append(f"namespace {ns} {{\ntypedef {rtype} R;\n{funcs_tpl}\n}}  // namespace {ns}\n")

    df_sha = hashlib.sha256((_RAD_DIR / "gfs_rad_df32.cuh").read_bytes()).hexdigest()
    krn_sha = hashlib.sha256((_RAD_DIR / "gfs_rad_rev_kernels_f32.cuh").read_bytes()).hexdigest()
    return (
        f"// gfs_rad_df32.cuh sha256 {df_sha}\n"
        f"// gfs_rad_rev_kernels_f32.cuh sha256 {krn_sha}\n"
        '#include "gfs_rad_df32.cuh"\n'
        "#ifndef MAXLAY\n#define MAXLAY 55\n#endif\n"
        "#define OP_EPS (3.0f * 1.17549435e-38f)\n\n"
        + structs_src
        + "\nstruct GasVmr { float ch4, n2o, o2; };\n"
        + "struct SwPrecip { float a0r, a0s, a1s; const float* b0r; const float* b0s; "
        + "const float* b1s; const float* c0r; const float* c0s; };\n\n"
        + "\n".join(ns_blocks)
        + '\n#include "gfs_rad_rev_kernels_f32.cuh"\n'
    )


_FUSED_LW_FWD_CLEAR_ZERO = """  if (!clear_sky) {
    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.upc[idx] = 0; o.dnc[idx] = 0;
    }
  } else {"""

_FUSED_LW_FWD_CLEAR_ZERO_NEW = """  __shared__ float sh_hi[4], sh_lo[4];
  if (!clear_sky) {
    if (threadIdx.x == 0) {
      for (int k = 0; k <= L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        o.upc[ki] = 0.0f; o.dnc[ki] = 0.0f;
      }
    }
  } else {"""

_FUSED_LW_FWD_CLEAR_OUT = """    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.upc[idx] = R_PI * (R)1 * rup[k];
      o.dnc[idx] = R_PI * (R)1 * rdn[k];
    }"""

_FUSED_LW_FWD_CLEAR_OUT_NEW = """    for (int k = 0; k <= L; ++k) {
      const float su = gad_f32::block128_sum_comp(R_PI * rup[k], sh_hi, sh_lo);
      const float sd = gad_f32::block128_sum_comp(R_PI * rdn[k], sh_hi, sh_lo);
      if (threadIdx.x == 0) {
        const size_t ki = (size_t)k * nc + i;
        o.upc[ki] = su; o.dnc[ki] = sd;
      }
    }"""

_FUSED_LW_FWD_ALL_OUT = """    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.up[idx] = R_PI * (R)1 * rup[k];
      o.dn[idx] = R_PI * (R)1 * rdn[k];
    }"""

_FUSED_LW_FWD_ALL_OUT_NEW = """    for (int k = 0; k <= L; ++k) {
      const float su = gad_f32::block128_sum_comp(R_PI * rup[k], sh_hi, sh_lo);
      const float sd = gad_f32::block128_sum_comp(R_PI * rdn[k], sh_hi, sh_lo);
      if (threadIdx.x == 0) {
        const size_t ki = (size_t)k * nc + i;
        o.up[ki] = su; o.dn[ki] = sd;
      }
    }"""

_OLD_LW_CLD_GATE = """      if (cloudy) {
        R ct, cs, cg;
        cloud_band(Cl, band, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
        R ptau = 0;
        if (A(w.cf, k) > (R)1.0e-6) {
          const R tau_rain = (R)0.33e-3 * A(w.rwp, k);
          const R swp = A(w.swp, k), rs = A(w.resnow, k);
          R tau_snow;
          if (swp > (R)0 && rs > (R)10) tau_snow = (R)1.5 * (R)1.05756 * swp / rs;
          else tau_snow = 0;
          ptau = tau_rain + tau_snow;
        }
        inc2(ct, cs, cg, ptau, (R)0, (R)0);
        if (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) { tc = ct; sc = cs; gc = cg; }
      }"""

_NEW_LW_CLD_GATE = """      if (cloudy && (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31)))) {
        R ct, cs, cg;
        cloud_band(Cl, band, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
        R ptau = 0;
        if (A(w.cf, k) > (R)1.0e-6) {
          const R tau_rain = (R)0.33e-3 * A(w.rwp, k);
          const R swp = A(w.swp, k), rs = A(w.resnow, k);
          R tau_snow;
          if (swp > (R)0 && rs > (R)10) tau_snow = (R)1.5 * (R)1.05756 * swp / rs;
          else tau_snow = 0;
          ptau = tau_rain + tau_snow;
        }
        inc2(ct, cs, cg, ptau, (R)0, (R)0);
        tc = ct; sc = cs; gc = cg;
      }"""

_FUSED_SW_FWD_BODY = """struct SwOut { R* up; R* dn; R* dir; R* upc; R* dnc; R* bdn; R* bdir; R* bdnc; };
struct SwPrecip { R a0r, a0s, a1s; const R* b0r; const R* b0s; const R* b1s; const R* c0r; const R* c0s; };
extern "C" __global__ void gfs_rad_sw(const GasTab* Tp, const CldTab* Clp, const ColWork* wp, int nc, int nlay,
                                      const int* gas_src, const GasVmr* Vp, const unsigned int* mask,
                                      const R* aer_tau, const R* aer_ssa, const R* aer_g,
                                      const R* alb4, const SwPrecip* Pp, const SwOut* op,
                                      int col0, int nck, int clear_sky) {
  const GasTab T = *Tp; const CldTab Cl = *Clp; const ColWork w = *wp;
  const GasVmr V = *Vp; const SwPrecip P = *Pp; const SwOut o = *op;
  const int il = blockIdx.x;
  const int i = col0 + il;
  const int g1 = threadIdx.x + 1;
  if (il >= nck || i >= nc) return;
  const int L = nlay, ng = T.ngpt;
  const bool act = (g1 <= ng);
  const R mu0 = w.coszen[i];
  if (!(mu0 >= (R)0.0001f)) {
    if (threadIdx.x == 0) {
      for (int k = 0; k <= L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        o.up[ki] = 0.0f; o.dn[ki] = 0.0f; o.upc[ki] = 0.0f; o.dnc[ki] = 0.0f;
      }
      for (int b = 0; b < T.nbnd; ++b) {
        const size_t bi = (size_t)b * nc + i;
        o.bdn[bi] = 0.0f; o.bdir[bi] = 0.0f; o.bdnc[bi] = 0.0f;
      }
    }
    return;
  }
  __shared__ float sh_hi[4], sh_lo[4], sh_v[128];
  const int band = act ? T.gpt_band[g1 - 1] : 0;
  const int words = (ng + 31) / 32;
  R ta[MAXLAY], sa[MAXLAY], ga[MAXLAY], t2[MAXLAY], s2[MAXLAY], q2[MAXLAY];
  D up[MAXLAY + 1], dn[MAXLAY + 1], dir[MAXLAY + 1], Rdif[MAXLAY], Tdif[MAXLAY], sdn[MAXLAY], sup[MAXLAY];
  D alb[MAXLAY + 1], src[MAXLAY + 1], den[MAXLAY];
  R colgas[16];
  R adir = 0.0f, adif = 0.0f, toa = 0.0f;
#define A(a, k) a[(size_t)(k) * nc + i]
  if (act) {
    for (int k = 0; k < L; ++k) {
      const R p = A(w.p_lay, k), t = A(w.t_lay, k);
      fill_colgas(w, nc, i, k, T.ngas, gas_src, V, colgas);
      int jt, jp, itr; R ft, fp;
      layer_prepass(T, p, t, jt, ft, jp, fp, itr);
      Interp Im;
      const R tabs = gas_tau(T, g1, p, t, colgas, jt, ft, jp, fp, itr, Im);
      const R kr = interp2d(T.krayl + (size_t)(itr - 1) * T.ngpt * T.neta * T.ntemp, T.neta, T.ntemp, g1, Im, jt);
      const R tray = kr * (colgas[T.idx_h2o] + colgas[0]);
      const R tt = tabs + tray;
      const R tiny2 = (R)(2.0f * 1.17549435e-38f);
      R s = (tt > tiny2) ? tray / tt : (R)0;
      R gg = 0, tv = tt;
      inc2(tv, s, gg, aer_tau[((size_t)band * L + k) * nc + i], aer_ssa[((size_t)band * L + k) * nc + i],
           aer_g[((size_t)band * L + k) * nc + i]);
      ta[k] = tv; sa[k] = s; ga[k] = gg;
    }
    const R wn1 = T.band_wn[band * 2 + 0];
    const R nd = alb4[0 * (size_t)nc + i], nf = alb4[1 * (size_t)nc + i];
    const R vd = alb4[2 * (size_t)nc + i], vf = alb4[3 * (size_t)nc + i];
    if (wn1 < (R)12850) { adir = nd; adif = nf; }
    else if (wn1 == (R)12850) { adir = (R)0.5f * (nd + vd); adif = (R)0.5f * (nf + vf); }
    else { adir = vd; adif = vf; }
    toa = T.toa[g1 - 1];
  }
  const bool cloudy = w.cloudy_lw[i] != 0;
  if (!cloudy || clear_sky) {
    if (act) sw_2stream(L, ta, sa, ga, mu0, toa, adir, adif, up, dn, dir, Rdif, Tdif, sdn, sup, alb, src, den);
    for (int k = 0; k <= L; ++k) {
      const float su = gad_f32::block128_sum_comp(act ? (float)up[k] : 0.0f, sh_hi, sh_lo);
      const float sd = gad_f32::block128_sum_comp(act ? (float)dn[k] : 0.0f, sh_hi, sh_lo);
      if (threadIdx.x == 0) {
        const size_t ki = (size_t)k * nc + i;
        o.upc[ki] = su; o.dnc[ki] = sd;
      }
    }
    sh_v[threadIdx.x] = act ? (float)dn[0] : 0.0f;
    __syncthreads();
    if (threadIdx.x < T.nbnd) {
      const int b = threadIdx.x;
      const int s = T.band_lims[b * 2] - 1, e = T.band_lims[b * 2 + 1] - 1;
      gad_f32::df32 bs(sh_v[s]);
      for (int g = s + 1; g <= e; ++g) bs = bs + sh_v[g];
      o.bdnc[(size_t)b * nc + i] = (float)bs;
    }
    __syncthreads();
  } else {
    if (threadIdx.x == 0) {
      for (int k = 0; k <= L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        o.upc[ki] = 0.0f; o.dnc[ki] = 0.0f;
      }
      for (int b = 0; b < T.nbnd; ++b) o.bdnc[(size_t)b * nc + i] = 0.0f;
    }
  }
  if (cloudy) {
    if (act) {
      const unsigned int* m = mask + (size_t)i * L * words;
      for (int k = 0; k < L; ++k) {
        R tc = 0, sc = 0, gc = 0;
        if (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) {
          R ct, cs, cg;
          cloud_band(Cl, band, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
          R pt = 0, ps = 0, pg = 0;
          if (A(w.cf, k) > (R)1.0e-12f) {
            const R rwp = A(w.rwp, k), swp = A(w.swp, k), rs = A(w.resnow, k);
            const R tau_rain = rwp * P.a0r;
            R tau_snow;
            if (swp > (R)0 && rs > (R)10) tau_snow = swp * (R)1.09087f * (P.a0s + P.a1s / ((R)1.0315f * rs));
            else tau_snow = 0;
            const R ssa_rain = tau_rain * ((R)1 - P.b0r[band]);
            const R asy_rain = ssa_rain * P.c0r[band];
            const R ssa_snow = tau_snow * ((R)1 - (P.b0s[band] + P.b1s[band] * (R)1.0315f * rs));
            const R asy_snow = ssa_snow * P.c0s[band];
            const R tau_prec = rmax((R)1.e-12f, tau_rain + tau_snow);
            const R ssa_prec = rmax((R)1.e-12f, ssa_rain + ssa_snow);
            const R asy_prec = rmax((R)1.e-12f, asy_rain + asy_snow);
            const R asyw = asy_prec / rmax((R)1.e-12f, ssa_prec);
            const R ssaw = rmin((R)1 - (R)0.000001f, ssa_prec / tau_prec);
            const R za1 = asyw * asyw;
            const R za2 = ssaw * za1;
            pt = ((R)1 - za2) * tau_prec;
            ps = (ssaw - za2) / ((R)1 - za2);
            pg = asyw / ((R)1 + asyw);
          }
          inc2(ct, cs, cg, pt, ps, pg);
          tc = ct; sc = cs; gc = cg;
        }
        R tv = ta[k], sv = sa[k], gv = ga[k];
        inc2(tv, sv, gv, tc, sc, gc);
        t2[k] = tv; s2[k] = sv; q2[k] = gv;
      }
      sw_2stream(L, t2, s2, q2, mu0, toa, adir, adif, up, dn, dir, Rdif, Tdif, sdn, sup, alb, src, den);
    }
    for (int k = 0; k <= L; ++k) {
      const float su = gad_f32::block128_sum_comp(act ? (float)up[k] : 0.0f, sh_hi, sh_lo);
      const float sd = gad_f32::block128_sum_comp(act ? (float)dn[k] : 0.0f, sh_hi, sh_lo);
      if (threadIdx.x == 0) {
        const size_t ki = (size_t)k * nc + i;
        o.up[ki] = su; o.dn[ki] = sd;
      }
    }
    sh_v[threadIdx.x] = act ? (float)dn[0] : 0.0f;
    __syncthreads();
    if (threadIdx.x < T.nbnd) {
      const int b = threadIdx.x;
      const int s = T.band_lims[b * 2] - 1, e = T.band_lims[b * 2 + 1] - 1;
      gad_f32::df32 bs(sh_v[s]);
      for (int g = s + 1; g <= e; ++g) bs = bs + sh_v[g];
      o.bdn[(size_t)b * nc + i] = (float)bs;
    }
    __syncthreads();
  } else {
    if (threadIdx.x == 0) {
      for (int k = 0; k <= L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        o.up[ki] = o.upc[ki]; o.dn[ki] = o.dnc[ki];
      }
      for (int b = 0; b < T.nbnd; ++b) o.bdn[(size_t)b * nc + i] = o.bdnc[(size_t)b * nc + i];
    }
  }
  sh_v[threadIdx.x] = act ? (float)dir[0] : 0.0f;
  __syncthreads();
  if (threadIdx.x < T.nbnd) {
    const int b = threadIdx.x;
    const int s = T.band_lims[b * 2] - 1, e = T.band_lims[b * 2 + 1] - 1;
    gad_f32::df32 bs(sh_v[s]);
    for (int g = s + 1; g <= e; ++g) bs = bs + sh_v[g];
    o.bdir[(size_t)b * nc + i] = (float)bs;
  }
#undef A
}"""


def _fuse_fwd_lw_sw_reduction(src: str) -> str:
    """Fuse block-wide df32 g-point reduction into gfs_rad_lw & gfs_rad_sw for fwd mode (eliminates scratch & 9 reduce launches)."""
    src = _replace_once(src, _FUSED_LW_FWD_CLEAR_ZERO, _FUSED_LW_FWD_CLEAR_ZERO_NEW, "fwd lw clear zero")
    src = _replace_once(src, _FUSED_LW_FWD_CLEAR_OUT, _FUSED_LW_FWD_CLEAR_OUT_NEW, "fwd lw clear out")
    src = _replace_once(src, _FUSED_LW_FWD_ALL_OUT, _FUSED_LW_FWD_ALL_OUT_NEW, "fwd lw all out")
    src = _replace_once(src, _OLD_LW_CLD_GATE, _NEW_LW_CLD_GATE, "fwd lw cloud gate")
    i0 = src.index("struct SwOut {")
    i1 = src.index("// sum_byband then the sum over bands")
    # trim separator line right before comment
    head = src[:i0]
    tail = src[i1:]
    return head + _FUSED_SW_FWD_BODY + "\n\n// ------------------------------------------------------------------------------------------\n" + tail


def build_f32_source(mode: str) -> str:
    """Generate pure-FP32 + df32 CUDA source from SHA256-pinned gfs_rrtmgp.cu."""
    RT.check_pins()
    src = (_ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text()

    # Exact integer/df32 McICA (0 .f64 ops)
    src = _replace_once(src, _OLD_MT_SIG, _NEW_MT_SIG, "mt_next sig")
    src = _replace_once(src, _OLD_MT_NEXT, _NEW_MT_NEXT_U32, "mt_next return")
    src = _replace_once(src, _OLD_SEEDS_LOOP, _NEW_SEEDS_LOOP, "gfs_rad_seeds")
    src = _replace_once(src, _OLD_SEEDS_COOP, _NEW_SEEDS_COOP, "gfs_rad_seeds_coop")
    src = _replace_once(src, _OLD_MASK_BODY, _NEW_MASK_BODY, "gfs_rad_mask")

    # Replace trig calls in prep & dcyc2t3 with pure-FP32 Cody-Waite (0 .f64 ops)
    src = _replace_trig_pure(src)

    # Substitute lw_sources and gfs_rad_reduce BEFORE literal stripping
    if mode == "tl":
        src = _replace_once(src, _OLD_LW_SOURCES, _NEW_LW_SOURCES_TL, "lw_sources (tl)")
        src = _replace_once(src, _OLD_REDUCE, _NEW_REDUCE_COMP, "gfs_rad_reduce (tl)")
    elif mode == "fwd":
        src = _replace_once(src, _OLD_LW_SOURCES, _NEW_LW_SOURCES_FWD, "lw_sources (fwd)")
        src = _replace_once(src, _OLD_REDUCE, _NEW_REDUCE_COMP, "gfs_rad_reduce (fwd)")
        src = _fuse_fwd_lw_sw_reduction(src)
    elif mode != "ad":
        raise ValueError(f"mode {mode!r}: expected 'fwd', 'tl', or 'ad'")

    # Strip double literals in sw_2stream and R expressions
    src = _strip_sw_double_literals(src)
    src = _strip_r_double_literals(src)

    # Substitute D and dmax/dmin (dmax/dmin appear 4 lines before typedef D in gfs_rrtmgp.cu)
    d_type = {"fwd": "gad_f32::df32", "tl": "gad_f32::DualDf32", "ad": "R"}[mode]
    src = _replace_once(src, "typedef double D;", f"typedef {d_type} D;", "typedef D")
    if mode == "tl":
        src = _replace_once(
            src,
            "Rdir = dmax((D)0.0f, dmin(Rdir, ((D)1.0f - Tn)));",
            "gsb_df32::gfs_sw_beam_tl(ts, w0, gs, mu, k_mu, Rdir, Tdir);\n    Rdir = dmax((D)0.0f, dmin(Rdir, ((D)1.0f - Tn)));",
            "tl sw_beam",
        )
    src = _replace_once(src, "__device__ __forceinline__ double dmax(double a, double b)",
                        f"__device__ __forceinline__ {d_type} dmax({d_type} a, {d_type} b)", "dmax")
    src = _replace_once(src, "__device__ __forceinline__ double dmin(double a, double b)",
                        f"__device__ __forceinline__ {d_type} dmin({d_type} a, {d_type} b)", "dmin")

    # Substitute R
    if mode == "tl":
        src = _replace_once(src, "typedef float R;", "typedef gad_f32::DualF32 R;", "typedef R (tl)")
    elif mode == "ad":
        src = _replace_once(src, "typedef float R;", "typedef gad_f32::AV R;", "typedef R (ad)")

    df_sha = hashlib.sha256((_RAD_DIR / "gfs_rad_df32.cuh").read_bytes()).hexdigest()
    if mode == "ad":
        rev_sha = hashlib.sha256((_RAD_DIR / "gfs_rad_rev_f32.cuh").read_bytes()).hexdigest()
        return (
            f'// gfs_rad_df32.cuh sha256 {df_sha}\n'
            f'// gfs_rad_rev_f32.cuh sha256 {rev_sha}\n'
            '#include "gfs_rad_rev_f32.cuh"\n'
            + src
        )
    return (
        f'// gfs_rad_df32.cuh sha256 {df_sha}\n'
        '#include "gfs_rad_df32.cuh"\n'
        + src
    )


class _Real8(ctypes.Structure):
    """8-byte real: (float v, float d) for TL, (float v, int32 idx) for AD."""
    _fields_ = [("v", ctypes.c_float), ("w", ctypes.c_int32)]


class _CtxF32Struct(ctypes.Structure):
    _fields_ = [
        ("pa", ctypes.c_void_p), ("pb", ctypes.c_void_p),
        ("da", ctypes.c_void_p), ("db", ctypes.c_void_p),
        ("adj", ctypes.c_void_p), ("cnt", ctypes.c_void_p),
        ("cap", ctypes.c_int), ("stride", ctypes.c_int), ("warp_local", ctypes.c_int),
        ("outs", ctypes.c_void_p), ("nout", ctypes.c_void_p),
        ("ocap", ctypes.c_int),
        ("overflow", ctypes.c_void_p), ("maxcnt", ctypes.c_void_p),
    ]


def _ctx_f32_bytes(pool: dict, cap: int, stride: int, ocap: int, *, warp_local: int = 0) -> bytes:
    c = _CtxF32Struct(
        pool["pa"].data.ptr, pool["pb"].data.ptr,
        pool["da"].data.ptr, pool["db"].data.ptr,
        pool["adj"].data.ptr, pool["cnt"].data.ptr,
        int(cap), int(stride), int(warp_local),
        pool["outs"].data.ptr if ocap > 0 else 0,
        pool["nout"].data.ptr if ocap > 0 else 0,
        int(ocap),
        pool["overflow"].data.ptr, pool["maxcnt"].data.ptr,
    )
    return bytes(c)


def _set_ctx_f32(raw, ctx: bytes):
    g = raw.get_global("gad_ctx_f32")
    host = np.frombuffer(ctx, np.uint8).copy()
    g.copy_from_host(host.ctypes.data, len(ctx))


def _to_av_f32(a, passive: bool = False):
    import cupy as cp
    z = cp.zeros(a.shape, dtype=np.complex64)
    z.real[...] = cp.asarray(a, dtype=np.float32)
    if passive:
        z.view(np.int32).reshape(-1)[1::2] = -1
    return z


def _complexify_f32(a, t=None):
    import cupy as cp
    z = cp.zeros(a.shape, dtype=np.complex64)
    z.real[...] = cp.asarray(a, dtype=np.float32)
    if t is not None:
        z.imag[...] = cp.asarray(t, dtype=np.float32)
    return z


class _FwdRunnerF32(gr.GfsRadiation):
    """Pure-FP32 + df32-SW forward runner compiled from pinned gfs_rrtmgp.cu (0 .f64 PTX ops)."""

    def __init__(self, twin, chunk: int = 8192):
        self.nlay = twin.nlay
        self.precision = "single"
        self.chunk = int(chunk)
        self.data_dir = twin.data_dir
        self.cp = twin.cp
        self.dir = twin.dir
        self.lw = twin.lw
        self.sw = twin.sw
        self.cl = twin.cl
        self.cs = twin.cs
        self.tbpvs, self.c1xpvs, self.c2xpvs, self.nxpvs = twin.tbpvs, twin.c1xpvs, twin.c2xpvs, twin.nxpvs
        self._src = build_f32_source("fwd")
        self._opts = ("-std=c++17", f"-DMAXLAY={self.nlay}", f"-DNGPT_LW={self.lw['ngpt']}",
                      f"-DNGPT_SW={self.sw['ngpt']}", f"-I{_RAD_DIR}")
        self.mod = self.cp.RawModule(code=self._src, options=self._opts)
        self.dt = np.float32
        self._dev = []
        gr.GfsRadiation._build_structs(self)
        self._bl_lw = self._arr(self.lw["band_lims"], np.int32)
        self._bl_sw = self._arr(self.sw["band_lims"], np.int32)
        self._band_wn_sw = self._arr(self.sw["band_wn"], np.float32)
        self._gaslw_d = self._upload_const(self.gas_lw)
        self._gassw_d = self._upload_const(self.gas_sw)
        self._cldlw_d = self._upload_const(self.cld_lw)
        self._cldsw_d = self._upload_const(self.cld_sw)
        self._V_d = self._upload_const_spec(
            [("ch4", "R"), ("n2o", "R"), ("o2", "R")],
            dict(ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF),
        )
        self._P_d = self._upload_const_spec(
            [("a0r", "R"), ("a0s", "R"), ("a1s", "R")] + [(n, "P") for n in ("b0r", "b0s", "b1s", "c0r", "c0s")],
            dict(a0r=3.07e-3, a0s=0.0, a1s=1.5, **self.sw_precip),
        )
        self._captured_post = None

    def _upload_const(self, st):
        b = np.frombuffer(bytes(st), dtype=np.uint8).copy()
        d = self.cp.asarray(b)
        self._dev.append(d)
        return d

    def _upload_const_spec(self, spec, values):
        self._keep = []
        d = self._struct(spec, values)
        self._dev.append(d)
        return d

    def run_fast(self, cols, ts, cells, nmesh, aer=None, clear_sky=True):
        """Fast zero-f64 forward pass matching GfsRadiation.run with float32 masks and pre-uploaded tables."""
        cp = self.cp
        self._keep = []
        dt = np.float32
        L = self.nlay
        nc = int(cols["tsfc"].size)
        A = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=dt))
        c = {k: A(v) for k, v in cols.items()}
        w = {n: cp.empty((L, nc), dt) for n in self.COLWORK_LAY}
        w["p_lev"] = cp.empty((L + 1, nc), dt)
        w["t_lev"] = cp.empty((L + 1, nc), dt)
        for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
            w[n] = cp.empty(nc, dt)
        w["cloudy_lw"] = cp.empty(nc, cp.int32)
        colin = self._struct(self.COLIN, dict(nc=nc, nlay=L, **c))
        colwork = self._struct(self.COLWORK, w)
        co2map = cp.asarray(np.ascontiguousarray(ts["co2map"], dtype=dt))
        self._keep.append(co2map)
        cfg = dict(
            lw_tmin=self.lw["temp_ref_min"], lw_tmax=self.lw["temp_ref_max"],
            lw_pmin=self.lw["press_ref_min"], lw_pmax=self.lw["press_ref_max"],
            radliq_lwr=self.cl["radliq_lwr"], radliq_upr=self.cl["radliq_upr"],
            radice_lwr=self.cl["radice_lwr"], radice_upr=self.cl["radice_upr"],
            con_g=gr.CON_G, con_rd=gr.CON_RD, con_eps=gr.CON_EPS, con_epsm1=gr.CON_EPSM1,
            con_fvirt=gr.CON_FVIRT, con_epsqs=gr.CON_EPSQS, con_ttp=gr.CON_TTP, con_pi=gr.CON_PI,
            alpha0=200.0, smear=1, tbpvs=self.tbpvs_dev, nxpvs=self.nxpvs,
            c1xpvs=self.c1xpvs, c2xpvs=self.c2xpvs, co2map=co2map,
            co2_glb_cyc=ts["co2glb"], prsco2=788.0, resco2_tmp=(180.0 / gr.CON_PI) / 15.0,
            hfpi=0.5 * gr.CON_PI, ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF,
            sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"], solhr=ts["solhr"],
            anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"],
        )
        prepcfg = self._struct(self.PREPCFG, cfg)
        f = self.mod.get_function
        f("gfs_rad_prep")(((nc + 127) // 128,), (128,), (colin, colwork, prepcfg))
        sdsw = cp.empty(nmesh, cp.int32)
        sdlw = cp.empty(nmesh, cp.int32)
        f("gfs_rad_seeds_coop")((1,), (624,), (np.int32(nmesh), np.int32(ts["ipseed"]), np.int32(100000000), sdsw, sdlw))
        cells_d = cp.asarray(np.asarray(cells, dtype=np.int64))
        seeds_lw, seeds_sw = sdlw[cells_d], sdsw[cells_d]
        day = (w["coszen"] >= 0.0001).astype(cp.int32)
        act_sw = w["cloudy_lw"] * day
        ngl, ngs = self.lw["ngpt"], self.sw["ngpt"]
        mlw = cp.zeros(nc * L * ((ngl + 31) // 32), cp.uint32)
        msw = cp.zeros(nc * L * ((ngs + 31) // 32), cp.uint32)
        f("gfs_rad_mask")(((nc + 63) // 64,), (64,), (np.int32(nc), np.int32(L), np.int32(ngl), seeds_lw,
                                                     w["cf"], w["alpha"], w["cloudy_lw"], mlw))
        f("gfs_rad_mask")(((nc + 63) // 64,), (64,), (np.int32(nc), np.int32(L), np.int32(ngs), seeds_sw,
                                                     w["cf"], w["alpha"], act_sw, msw))
        nbl, nbs = self.lw["nbnd"], self.sw["nbnd"]
        aer_d = {} if aer is None else aer
        z = lambda nb: cp.zeros((nb, L, nc), dt)
        alw = A(aer_d["lw_tau"]) if "lw_tau" in aer_d else z(nbl)
        ast = A(aer_d["sw_tau"]) if "sw_tau" in aer_d else z(nbs)
        ass = A(aer_d["sw_ssa"]) if "sw_ssa" in aer_d else z(nbs)
        asg = A(aer_d["sw_g"]) if "sw_g" in aer_d else z(nbs)
        alb4 = cp.stack([c["alb_nir_dir"], c["alb_nir_dif"], c["alb_vis_dir"], c["alb_vis_dif"]])
        self._toa_dev[...] = cp.asarray(gr.toa_flux(self.sw["solar_source"], ts["solcon"]).astype(dt))

        out = {n: cp.empty((L + 1, nc), dt) for n in ("flwu", "flwd", "flwuc", "flwdc", "fswu", "fswd", "fswuc", "fswdc")}
        sw_bdn = cp.empty((nbs, nc), dt)
        sw_bdir = cp.empty((nbs, nc), dt)
        sw_bdnc = cp.empty((nbs, nc), dt)
        lwo = self._struct([(n, "P") for n in ("up", "dn", "upc", "dnc")],
                           dict(up=out["flwu"], dn=out["flwd"], upc=out["flwuc"], dnc=out["flwdc"]))
        swo = self._struct([(n, "P") for n in ("up", "dn", "dir", "upc", "dnc", "bdn", "bdir", "bdnc")],
                           dict(up=out["fswu"], dn=out["fswd"], dir=None, upc=out["fswuc"], dnc=out["fswdc"],
                                bdn=sw_bdn, bdir=sw_bdir, bdnc=sw_bdnc))
        cs_i = np.int32(1 if clear_sky else 0)
        f("gfs_rad_lw")((nc,), (128,), (self._gaslw_d, self._cldlw_d, colwork, np.int32(nc), np.int32(L),
                                        self.gas_src_lw, self._V_d, c["semis"], mlw, alw, lwo,
                                        np.int32(0), np.int32(nc), cs_i))
        f("gfs_rad_sw")((nc,), (128,), (self._gassw_d, self._cldsw_d, colwork, np.int32(nc), np.int32(L),
                                        self.gas_src_sw, self._V_d, msw, ast, ass, asg, alb4, self._P_d, swo,
                                        np.int32(0), np.int32(nc), cs_i))
        post = {n: cp.empty((L, nc), dt) for n in ("htrlw", "htrsw")}
        for n in ("nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0", "sfcdlw", "sfculw", "sfcdsw", "sfcnsw",
                  "sfcdswc", "topflw_up", "topfsw_up", "topfsw_dn"):
            post[n] = cp.empty(nc, dt)
        pin = self._struct(
            [(n, "P") for n in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir",
                                "sw_bdnc", "band_wn")] + [("nbs", "I")],
            dict(sw_bdn=sw_bdn, sw_bdir=sw_bdir, sw_bdnc=sw_bdnc, band_wn=self._band_wn_sw, nbs=nbs,
                 **{k: out[k] for k in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc")}),
        )
        pout = self._struct(
            [(n, "P") for n in ("htrlw", "htrsw", "nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0",
                                "sfcdlw", "sfculw", "sfcdsw", "sfcnsw", "sfcdswc", "topflw_up",
                                "topfsw_up", "topfsw_dn")],
            post,
        )
        f("gfs_rad_post")(((nc + 127) // 128,), (128,), (colwork, np.int32(nc), np.int32(L), pin, pout))
        res = dict(w)
        res.update(out)
        res.update(post)
        res["icsdsw"], res["icsdlw"] = seeds_sw, seeds_lw
        res["mask_lw"], res["mask_sw"] = mlw, msw
        self._captured_post = (sw_bdn, sw_bdir, sw_bdnc)
        self._last_c = c
        return res


class RrtmgpAnalyticalF32Twin(gr.GfsRadiation):
    """Pure-FP32 + Dekker df32 (0 .f64 PTX ops) twin for GFS v17 RRTMGP radiation (LW + SW + dcyc2t3).

    Drop-in compatible with ``woof.ad.gfs_v17.radiation.twin.GfsRadiationTwin`` (both direct methods
    and via ``twin.tangent_linear`` / ``twin.adjoint`` / ``twin.dcyc2t3_tl`` / ``twin.dcyc2t3_ad``).
    """

    def __init__(self, nlay: int = 55, *, mode: str = "ad", chunk: int = 8192,
                 data_dir=None, max_warps_rev: int = 2048, prep_tile: int = 16384):
        import cupy as cp
        if mode not in ("tl", "ad"):
            raise ValueError(f"mode {mode!r}: expected 'tl' or 'ad'")
        self.nlay = int(nlay)
        self.mode = mode
        self.precision = "single_df32"
        self.chunk = int(chunk)
        self.data_dir = data_dir
        self.max_warps_rev = int(max_warps_rev)
        self.prep_tile = int(prep_tile)
        self.cp = cp
        d = self.data_dir or gr._data_dir()
        self.dir = d
        self.lw = gr.load_gas_table(gr._pinned(d, "rrtmgp-data-lw-g128-210809.nc"), "lw")
        self.sw = gr.load_gas_table(gr._pinned(d, "rrtmgp-data-sw-g112-210809.nc"), "sw")
        self.cl = gr.load_cloud_table(gr._pinned(d, "rrtmgp-cloud-optics-coeffs-lw.nc"))
        self.cs = gr.load_cloud_table(gr._pinned(d, "rrtmgp-cloud-optics-coeffs-sw.nc"))
        self.tbpvs, self.c1xpvs, self.c2xpvs, self.nxpvs = gr.fpvs_table()

        self._src = build_f32_source(self.mode)
        self._opts = ("-std=c++17", f"-DMAXLAY={self.nlay}", f"-DNGPT_LW={self.lw['ngpt']}",
                      f"-DNGPT_SW={self.sw['ngpt']}", f"-I{_RAD_DIR}")
        self._raw = cp.RawModule(code=self._src, options=self._opts)
        self._dev = []
        self.dt = np.float32
        gr.GfsRadiation._build_structs(self)
        self._widen_tables()
        self.dt = np.complex64
        self._bl_lw = self._arr(self.lw["band_lims"], np.int32)
        self._bl_sw = self._arr(self.sw["band_lims"], np.int32)
        self._band_wn_sw = self._wide_passive(cp.asarray(self.sw["band_wn"], dtype=np.float32))
        nl = self.nlay + 8
        self._caps = dict({k: v * nl for k, v in RT.CAPS_PER_LAYER.items()}, **RT.CAPS_FIXED)
        self._ocaps = dict({k: v * nl for k, v in RT.OUT_CAP_PER_LAYER.items()}, **RT.OUT_CAP_FIXED)
        self._fwd = None
        self._raw_lw_sw = None
        self._src_lw_sw = None
        self._pool = None
        if self.mode == "ad":
            self._fwd = _FwdRunnerF32(self, chunk=self.chunk)
            self._src_lw_sw = build_lw_sw_rev_source()
            self._raw_lw_sw = cp.RawModule(code=self._src_lw_sw, options=self._opts)
            self._init_tape_pool()
        self._reset_ad()
        self.mod = _AdModuleF32(self) if self.mode == "ad" else self._raw

    def _upload_const(self, st):
        b = np.frombuffer(bytes(st), dtype=np.uint8).copy()
        d = self.cp.asarray(b)
        self._dev.append(d)
        return d

    def _pack_const_struct(self, spec, values):
        types = {"R": _Real8, "P": ctypes.c_void_p, "I": ctypes.c_int}
        cls = type("SC8", (ctypes.Structure,), {"_fields_": [(n, types[t]) for n, t in spec]})
        st = cls()
        for n, t in spec:
            v = values[n]
            if t == "P":
                v = 0 if v is None else (v.data.ptr if hasattr(v, "data") else int(v))
            elif t == "R":
                v = _Real8(float(v), -1 if self.mode == "ad" else 0)
            setattr(st, n, v)
        return self.cp.asarray(np.frombuffer(bytes(st), dtype=np.uint8).copy())

    def _upload_const_struct(self, spec, values):
        d = self._pack_const_struct(spec, values)
        self._dev.append(d)
        return d

    def _init_tape_pool(self):
        cp = self.cp
        rev_slots = self.max_warps_rev * 32 * 168
        total_slots = max(rev_slots, 32 * self._caps["gfs_rad_prep"])
        max_thr = max(self.max_warps_rev * 32, 4096)
        max_out_slots = max(256 * self._ocaps["gfs_rad_prep"], 512 * self._ocaps["gfs_rad_post"])
        self._pool = {
            "total_slots": int(total_slots),
            "max_out_slots": int(max_out_slots),
            "pa": cp.empty(total_slots, np.int32),
            "pb": cp.empty(total_slots, np.int32),
            "da": cp.empty(total_slots, np.float32),
            "db": cp.empty(total_slots, np.float32),
            "adj": cp.zeros(total_slots, np.float32),
            "cnt": cp.zeros(max_thr, np.int32),
            "nout": cp.zeros(max_thr, np.int32),
            "outs": cp.empty(max_out_slots, np.uint64),
            "onode": cp.empty(max_out_slots, np.int32),
            "overflow": cp.zeros(1, np.int32),
            "maxcnt": cp.zeros(1, np.int32),
            "missing": cp.zeros(1, np.int32),
            "next_col": cp.zeros(1, np.int32),
        }

    @property
    def tape_bytes(self) -> int:
        if self._pool is None:
            return 0
        return sum(v.nbytes for v in self._pool.values() if hasattr(v, "nbytes"))

    def _ensure_pool(self, need_slots: int, need_thr: int, need_out_slots: int = 0):
        cp = self.cp
        p = self._pool
        if need_slots > p["total_slots"]:
            p["total_slots"] = int(need_slots)
            p["pa"] = cp.empty(need_slots, np.int32)
            p["pb"] = cp.empty(need_slots, np.int32)
            p["da"] = cp.empty(need_slots, np.float32)
            p["db"] = cp.empty(need_slots, np.float32)
            p["adj"] = cp.zeros(need_slots, np.float32)
        if need_thr > p["cnt"].size:
            p["cnt"] = cp.zeros(need_thr, np.int32)
            p["nout"] = cp.zeros(need_thr, np.int32)
        if need_out_slots > p["max_out_slots"]:
            p["max_out_slots"] = int(need_out_slots)
            p["outs"] = cp.empty(need_out_slots, np.uint64)
            p["onode"] = cp.empty(need_out_slots, np.int32)

    def _widen_tables(self):
        cp = self.cp
        by_ptr = {a.data.ptr: a for a in self._dev if a.dtype == np.float32}
        self._tables = []
        self._table_ptrs = set()
        wide = {}

        def W(ptr):
            if ptr in (None, 0) or ptr not in by_ptr:
                return ptr
            if ptr not in wide:
                a = by_ptr[ptr]
                z = cp.zeros(a.size, np.complex64)
                z.real[...] = a.reshape(-1)
                if self.mode == "ad":
                    z.view(np.int32)[1::2] = -1
                self._tables.append(z)
                self._table_ptrs.add(z.data.ptr)
                wide[ptr] = z
            return wide[ptr].data.ptr

        def convert(st):
            fields = [(n, _Real8 if t is ctypes.c_float else t) for n, t in st._fields_]
            cls = type(type(st).__name__ + "8", (ctypes.Structure,), {"_fields_": fields})
            out = cls()
            for n, t in st._fields_:
                v = getattr(st, n)
                if t is ctypes.c_float:
                    setattr(out, n, _Real8(float(v), -1 if self.mode == "ad" else 0))
                elif t is ctypes.c_void_p:
                    setattr(out, n, W(v))
                elif hasattr(t, "_length_") and t._type_ is ctypes.c_void_p:
                    arr = getattr(out, n)
                    for j in range(t._length_):
                        arr[j] = W(v[j])
                else:
                    setattr(out, n, v)
            return out

        self.gas_lw, self.gas_sw = convert(self.gas_lw), convert(self.gas_sw)
        self.cld_lw, self.cld_sw = convert(self.cld_lw), convert(self.cld_sw)
        self._toa_dev = wide[self._toa_dev.data.ptr] if self._toa_dev.data.ptr in wide else self._toa_dev
        self.tbpvs_dev = self._wide_passive(self.tbpvs_dev)
        self.sw_precip = {k: self._wide_passive(v) for k, v in self.sw_precip.items()}

    def _wide_passive(self, a):
        cp = self.cp
        z = cp.zeros(a.size, np.complex64)
        z.real[...] = cp.asarray(a, dtype=np.float32).reshape(-1)
        if self.mode == "ad":
            z.view(np.int32)[1::2] = -1
        self._tables.append(z)
        self._table_ptrs.add(z.data.ptr)
        return z

    def _struct(self, spec, values):
        types = {"R": _Real8, "P": ctypes.c_void_p, "I": ctypes.c_int}
        cls = type("S8", (ctypes.Structure,), {"_fields_": [(n, types[t]) for n, t in spec]})
        st = cls()
        for n, t in spec:
            v = values[n]
            if t == "P":
                if v is not None and hasattr(v, "data") and v.dtype == np.complex64:
                    self._track(v, n)
                v = 0 if v is None else (v.data.ptr if hasattr(v, "data") else int(v))
            elif t == "R":
                v = _Real8(float(v), -1 if self.mode == "ad" else 0)
            setattr(st, n, v)
        return self._upload(st)

    def _reset_ad(self):
        self._tracked = []
        self._tracked_ptr = {}
        self._ntracked = 0
        self._launches = []
        self._named = {}

    def _track(self, a, name=None):
        if self.mode != "ad":
            return
        p = a.data.ptr
        if p in self._table_ptrs:
            return
        if p in self._tracked_ptr:
            if name is not None:
                self._named.setdefault(name, a)
            return
        self._tracked_ptr[p] = len(self._tracked)
        self._tracked.append((a, self._ntracked, name))
        self._ntracked += a.size
        if name is not None:
            self._named.setdefault(name, a)

    def gid0(self, a):
        return self._tracked[self._tracked_ptr[a.data.ptr]][1]

    def audit_ptx(self, arch: str = "compute_120") -> dict:
        """Compile module(s) to PTX via NVRTC and count all .f64 instructions."""
        from cupy.cuda.compiler import _NVRTCProgram
        out = {}
        checks = [(self.mode, self._src, self._opts)]
        if self._fwd is not None:
            checks.append(("fwd", self._fwd._src, self._fwd._opts))
        if self._src_lw_sw is not None:
            checks.append(("ad_lw_sw", self._src_lw_sw, self._opts))
        for tag, src, opts in checks:
            ptx = _NVRTCProgram(src, f"rrtmgp_{tag}.cu", headers=(), include_names=()).compile(
                tuple(opts) + (f"--gpu-architecture={arch}",)
            )[0].decode()
            f64_ops = re.findall(r"\b[a-z0-9_.]+\.f64\b", ptx)
            out[tag] = {
                "f64_op_count": len(f64_ops),
                "f64_ops_sample": f64_ops[:10],
                "ptx_bytes": len(ptx),
            }
        out["total_f64_ops"] = sum(v["f64_op_count"] for v in out.values())
        return out

    # ----------------------------------------------------------------------- TL front door
    def tangent_linear(self, cols, dcols, ts, cells, nmesh, aer=None, daer=None, clear_sky=True):
        """Pure-FP32 + DualDf32-SW tangent linear (0 .f64 PTX ops)."""
        import cupy as cp
        assert self.mode == "tl"
        self._keep = []
        L = self.nlay
        nc = int(cols["tsfc"].size)
        dt = np.complex64
        dcols = dcols or {}
        c = {k: _complexify_f32(v, dcols.get(k)) for k, v in cols.items()}
        w = {n: cp.empty((L, nc), dt) for n in self.COLWORK_LAY}
        w["p_lev"] = cp.empty((L + 1, nc), dt)
        w["t_lev"] = cp.empty((L + 1, nc), dt)
        for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
            w[n] = cp.empty(nc, dt)
        w["cloudy_lw"] = cp.empty(nc, cp.int32)
        colin = self._struct(self.COLIN, dict(nc=nc, nlay=L, **c))
        colwork = self._struct(self.COLWORK, w)
        co2map = _complexify_f32(cp.asarray(ts["co2map"], dtype=np.float32))
        self._keep.append(co2map)
        cfg = dict(
            lw_tmin=self.lw["temp_ref_min"], lw_tmax=self.lw["temp_ref_max"],
            lw_pmin=self.lw["press_ref_min"], lw_pmax=self.lw["press_ref_max"],
            radliq_lwr=self.cl["radliq_lwr"], radliq_upr=self.cl["radliq_upr"],
            radice_lwr=self.cl["radice_lwr"], radice_upr=self.cl["radice_upr"],
            con_g=gr.CON_G, con_rd=gr.CON_RD, con_eps=gr.CON_EPS, con_epsm1=gr.CON_EPSM1,
            con_fvirt=gr.CON_FVIRT, con_epsqs=gr.CON_EPSQS, con_ttp=gr.CON_TTP, con_pi=gr.CON_PI,
            alpha0=200.0, smear=1, tbpvs=self.tbpvs_dev, nxpvs=self.nxpvs,
            c1xpvs=self.c1xpvs, c2xpvs=self.c2xpvs, co2map=co2map,
            co2_glb_cyc=ts["co2glb"], prsco2=788.0, resco2_tmp=(180.0 / gr.CON_PI) / 15.0,
            hfpi=0.5 * gr.CON_PI, ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF,
            sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"], solhr=ts["solhr"],
            anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"],
        )
        prepcfg = self._struct(self.PREPCFG, cfg)
        f = self._raw.get_function
        f("gfs_rad_prep")(((nc + 127) // 128,), (128,), (colin, colwork, prepcfg))
        sdsw = cp.empty(nmesh, cp.int32)
        sdlw = cp.empty(nmesh, cp.int32)
        f("gfs_rad_seeds_coop")((1,), (624,), (np.int32(nmesh), np.int32(ts["ipseed"]), np.int32(100000000), sdsw, sdlw))
        cells_d = cp.asarray(np.asarray(cells, dtype=np.int64))
        seeds_lw, seeds_sw = sdlw[cells_d], sdsw[cells_d]
        cf32 = cp.ascontiguousarray(w["cf"].real)
        al32 = cp.ascontiguousarray(w["alpha"].real)
        day = (w["coszen"].real >= 0.0001).astype(cp.int32)
        act_sw = w["cloudy_lw"] * day
        ngl, ngs = self.lw["ngpt"], self.sw["ngpt"]
        mlw = cp.zeros(nc * L * ((ngl + 31) // 32), cp.uint32)
        msw = cp.zeros(nc * L * ((ngs + 31) // 32), cp.uint32)
        f("gfs_rad_mask")(((nc + 63) // 64,), (64,), (np.int32(nc), np.int32(L), np.int32(ngl), seeds_lw,
                                                     cf32, al32, w["cloudy_lw"], mlw))
        f("gfs_rad_mask")(((nc + 63) // 64,), (64,), (np.int32(nc), np.int32(L), np.int32(ngs), seeds_sw,
                                                     cf32, al32, act_sw, msw))
        nbl, nbs = self.lw["nbnd"], self.sw["nbnd"]
        aer_d = {} if aer is None else aer
        daer_d = {} if daer is None else daer
        z = lambda nb: cp.zeros((nb, L, nc), dt)
        alw = _complexify_f32(aer_d["lw_tau"], daer_d.get("lw_tau")) if "lw_tau" in aer_d else z(nbl)
        ast = _complexify_f32(aer_d["sw_tau"], daer_d.get("sw_tau")) if "sw_tau" in aer_d else z(nbs)
        ass = _complexify_f32(aer_d["sw_ssa"], daer_d.get("sw_ssa")) if "sw_ssa" in aer_d else z(nbs)
        asg = _complexify_f32(aer_d["sw_g"], daer_d.get("sw_g")) if "sw_g" in aer_d else z(nbs)
        alb4 = cp.stack([c["alb_nir_dir"], c["alb_nir_dif"], c["alb_vis_dir"], c["alb_vis_dif"]])
        self._toa_dev.real[...] = cp.asarray(gr.toa_flux(self.sw["solar_source"], ts["solcon"]).astype(np.float32))
        self._toa_dev.imag[...] = 0.0
        gaslw, gassw = self._upload(self.gas_lw), self._upload(self.gas_sw)
        cldlw, cldsw = self._upload(self.cld_lw), self._upload(self.cld_sw)
        V = self._struct([("ch4", "R"), ("n2o", "R"), ("o2", "R")],
                         dict(ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF))
        P = self._struct([("a0r", "R"), ("a0s", "R"), ("a1s", "R")] + [(n, "P") for n in ("b0r", "b0s", "b1s", "c0r", "c0s")],
                         dict(a0r=3.07e-3, a0s=0.0, a1s=1.5, **self.sw_precip))
        out = {n: cp.empty((L + 1, nc), dt) for n in ("flwu", "flwd", "flwuc", "flwdc", "fswu", "fswd", "fswuc", "fswdc")}
        sw_bdn = cp.empty((nbs, nc), dt)
        sw_bdir = cp.empty((nbs, nc), dt)
        sw_bdnc = cp.empty((nbs, nc), dt)
        dummy = cp.empty((L + 1, nc), dt)
        ch = min(self.chunk, nc)
        sc = {n: cp.empty(((L + 1) * max(ngl, ngs) * ch,), dt) for n in ("a", "b", "c", "d", "e")}
        lwo = self._struct([(n, "P") for n in ("up", "dn", "upc", "dnc")],
                           dict(up=sc["a"], dn=sc["b"], upc=sc["c"], dnc=sc["d"]))
        swo = self._struct([(n, "P") for n in ("up", "dn", "dir", "upc", "dnc")],
                           dict(up=sc["a"], dn=sc["b"], dir=sc["c"], upc=sc["d"], dnc=sc["e"]))
        fn_lw = f("gfs_rad_lw")
        fn_sw = f("gfs_rad_sw")
        fn_red = f("gfs_rad_reduce")
        cs_i = np.int32(1 if clear_sky else 0)
        for c0 in range(0, nc, ch):
            nck = min(ch, nc - c0)
            nt = nck * (L + 1)
            fn_lw((nck,), (ngl,), (gaslw, cldlw, colwork, np.int32(nc), np.int32(L), self.gas_src_lw, V,
                                   c["semis"], mlw, alw, lwo, np.int32(c0), np.int32(nck), cs_i))
            for src_k, dst in (("a", "flwu"), ("b", "flwd"), ("c", "flwuc"), ("d", "flwdc")):
                fn_red(((nt + 255) // 256,), (256,), (sc[src_k], np.int32(nck), np.int32(L + 1), np.int32(ngl),
                                                      np.int32(nbl), self._bl_lw, out[dst], np.uint64(0),
                                                      np.int32(-1), np.int32(nc), np.int32(c0)))
            fn_sw((nck,), (ngs,), (gassw, cldsw, colwork, np.int32(nc), np.int32(L), self.gas_src_sw, V, msw,
                                   ast, ass, asg, alb4, P, swo, np.int32(c0), np.int32(nck), cs_i))
            for src_k, dst, bo in (("a", "fswu", None), ("b", "fswd", sw_bdn), ("c", None, sw_bdir),
                                   ("d", "fswuc", None), ("e", "fswdc", sw_bdnc)):
                o_arr = out[dst] if dst else dummy
                fn_red(((nt + 255) // 256,), (256,), (sc[src_k], np.int32(nck), np.int32(L + 1), np.int32(ngs),
                                                      np.int32(nbs), self._bl_sw, o_arr,
                                                      (bo if bo is not None else np.uint64(0)),
                                                      np.int32(0), np.int32(nc), np.int32(c0)))
        post = {n: cp.empty((L, nc), dt) for n in ("htrlw", "htrsw")}
        for n in ("nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0", "sfcdlw", "sfculw", "sfcdsw", "sfcnsw",
                  "sfcdswc", "topflw_up", "topfsw_up", "topfsw_dn"):
            post[n] = cp.empty(nc, dt)
        pin = self._struct(
            [(n, "P") for n in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir",
                                "sw_bdnc", "band_wn")] + [("nbs", "I")],
            dict(sw_bdn=sw_bdn, sw_bdir=sw_bdir, sw_bdnc=sw_bdnc, band_wn=self._band_wn_sw, nbs=nbs,
                 **{k: out[k] for k in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc")}),
        )
        pout = self._struct(
            [(n, "P") for n in ("htrlw", "htrsw", "nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0",
                                "sfcdlw", "sfculw", "sfcdsw", "sfcnsw", "sfcdswc", "topflw_up",
                                "topfsw_up", "topfsw_dn")],
            post,
        )
        f("gfs_rad_post")(((nc + 127) // 128,), (128,), (colwork, np.int32(nc), np.int32(L), pin, pout))
        res = dict(w)
        res.update(out)
        res.update(post)
        res["icsdsw"], res["icsdlw"] = seeds_sw, seeds_lw
        res["mask_lw"], res["mask_sw"] = mlw, msw
        val, tan = {}, {}
        for k, v in res.items():
            if getattr(v, "dtype", None) == np.complex64:
                val[k] = v.real.astype(np.float64)
                tan[k] = v.imag.astype(np.float64)
            else:
                val[k] = v
        return val, tan

    # ----------------------------------------------------------------------- Tiled legacy reverse (prep/post)
    def _run_tiled_legacy_rev_f32(self, name, nthr, grid, block, args, tracked_arrays, seed_pairs, read_pairs):
        cp = self.cp
        raw = self._raw
        cap, ocap = self._caps[name], self._ocaps[name]
        self._ensure_pool(nthr * cap, nthr, nthr * ocap)
        p = self._pool

        tag = raw.get_function("gad_f32_tag")
        ranges = np.zeros((len(tracked_arrays), 3), np.int64)
        ntracked = 0
        g0_map = {}
        for j, (key, arr, passive) in enumerate(tracked_arrays):
            if passive:
                arr.view(np.int32).reshape(-1)[1::2] = -1
                ranges[j] = (arr.data.ptr, arr.data.ptr + 8 * arr.size, -1)
            else:
                g0 = ntracked
                g0_map[key] = g0
                tag(((arr.size + 255) // 256,), (256,), (np.int64(arr.size), np.int32(g0), arr.view(np.int32)))
                ranges[j] = (arr.data.ptr, arr.data.ptr + 8 * arr.size, g0)
                ntracked += arr.size
        assert ntracked < 2_000_000_000

        p["cnt"][:nthr] = 0
        p["nout"][:nthr] = 0
        ctx = _ctx_f32_bytes(p, cap, nthr, ocap, warp_local=0)
        _set_ctx_f32(raw, ctx)
        raw.get_function(name)(grid, block, args)

        blocks = (nthr + 127) // 128
        raw.get_function("gad_f32_capture")((blocks,), (128,), (np.int64(nthr), p["onode"]))

        A = cp.zeros(ntracked, np.float32)
        for key, src_adj in seed_pairs:
            g0 = g0_map[key]
            A[g0:g0 + src_adj.size] += src_adj.reshape(-1)

        valid_ranges = ranges[ranges[:, 2] >= 0]
        rg = cp.asarray(valid_ranges.view(np.int64))
        raw.get_function("gad_f32_seed")((blocks,), (128,),
                                         (np.int64(nthr), rg, np.int32(len(valid_ranges)), A, p["missing"], p["onode"]))
        raw.get_function("gad_f32_sweep")((blocks,), (128,), (np.int64(nthr), A))

        for key, dst_adj in read_pairs:
            g0 = g0_map[key]
            dst_adj[...] += A[g0:g0 + dst_adj.size].reshape(dst_adj.shape)

    def _reverse_post_tiled(self, res, sw_bdn, sw_bdir, sw_bdnc, adj_post, adj_flux, adj_cw, nc, L):
        cp = self.cp
        p = self._pool
        nbs = self.sw["nbnd"]
        cap = self._caps["gfs_rad_post"]
        ocap = self._ocaps["gfs_rad_post"]
        tile = max(32, min(nc, self.prep_tile * 2))
        tile = ((tile + 31) // 32) * 32
        tile = min(nc, tile)
        p["overflow"][0] = 0
        p["missing"][0] = 0
        p["maxcnt"][0] = 0

        for c0 in range(0, nc, tile):
            c1 = min(nc, c0 + tile)
            nt = c1 - c0
            s = slice(c0, c1)
            nthr = ((nt + 127) // 128) * 128

            p_lev_t = _to_av_f32(cp.ascontiguousarray(res["p_lev"][:, s]))
            coszen_t = _to_av_f32(cp.ascontiguousarray(res["coszen"][s]), passive=True)
            cloudy_t = cp.ascontiguousarray(res["cloudy_lw"][s])
            cw_vals = {n: None for n, _ in gr.GfsRadiation.COLWORK}
            cw_vals["p_lev"] = p_lev_t
            cw_vals["coszen"] = coszen_t
            cw_vals["cloudy_lw"] = cloudy_t
            colwork_s = RT._pack_ptr_struct(cp, [n for n, _ in gr.GfsRadiation.COLWORK],
                                            [cw_vals[n] for n, _ in gr.GfsRadiation.COLWORK])

            fl_names = ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc")
            fl_t = {n: _to_av_f32(cp.ascontiguousarray(res[n][:, s])) for n in fl_names}
            bdn_t = _to_av_f32(cp.ascontiguousarray(sw_bdn[:, s]))
            bdir_t = _to_av_f32(cp.ascontiguousarray(sw_bdir[:, s]))
            bdnc_t = _to_av_f32(cp.ascontiguousarray(sw_bdnc[:, s]))

            class _PostInS(ctypes.Structure):
                _fields_ = [(n, ctypes.c_void_p) for n in (
                    "flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir", "sw_bdnc", "band_wn"
                )] + [("nbs", ctypes.c_int)]

            pin_st = _PostInS(
                fl_t["flwu"].data.ptr, fl_t["flwd"].data.ptr, fl_t["fswu"].data.ptr,
                fl_t["fswd"].data.ptr, fl_t["fswuc"].data.ptr, fl_t["fswdc"].data.ptr,
                bdn_t.data.ptr, bdir_t.data.ptr, bdnc_t.data.ptr, self._band_wn_sw.data.ptr, int(nbs),
            )
            pin_d = cp.asarray(np.frombuffer(bytes(pin_st), dtype=np.uint8).copy())

            post_t = {n: cp.empty((L, nt), np.complex64) for n in RT._POST_OUTS_2D}
            for n in RT._POST_OUTS_1D:
                post_t[n] = cp.empty(nt, np.complex64)
            pout_d = RT._pack_ptr_struct(cp, RT._POST_OUTS, [post_t[n] for n in RT._POST_OUTS])

            tracked = [("p_lev", p_lev_t, False), ("sw_bdn", bdn_t, False),
                       ("sw_bdir", bdir_t, False), ("sw_bdnc", bdnc_t, False)]
            tracked += [(n, fl_t[n], False) for n in fl_names]
            tracked += [(n, post_t[n], False) for n in RT._POST_OUTS]

            seed_pairs = []
            for n in RT._POST_OUTS_2D:
                if n in adj_post:
                    seed_pairs.append((n, cp.ascontiguousarray(adj_post[n][:, s])))
            for n in RT._POST_OUTS_1D:
                if n in adj_post:
                    seed_pairs.append((n, cp.ascontiguousarray(adj_post[n][s])))

            read_pairs = [("p_lev", adj_cw["p_lev"][:, s]),
                          ("sw_bdn", adj_flux["sw_bdn"][:, s]),
                          ("sw_bdir", adj_flux["sw_bdir"][:, s]),
                          ("sw_bdnc", adj_flux["sw_bdnc"][:, s])]
            read_pairs += [(n, adj_flux[n][:, s]) for n in fl_names]

            self._run_tiled_legacy_rev_f32(
                "gfs_rad_post", nthr, ((nt + 127) // 128,), (128,),
                (colwork_s, np.int32(nt), np.int32(L), pin_d, pout_d),
                tracked, seed_pairs, read_pairs,
            )
        if int(p["overflow"].get()[0]):
            raise RuntimeError(f"RrtmgpAnalyticalF32Twin: gfs_rad_post overflowed (cap {cap}, ocap {ocap})")
        if int(p["missing"].get()[0]):
            raise RuntimeError("RrtmgpAnalyticalF32Twin: gfs_rad_post stored into untracked array")
        return int(p["maxcnt"].get()[0])

    def _reverse_prep_tiled(self, cols, ts, adj_cw, grads, nc, L):
        cp = self.cp
        p = self._pool
        cap = self._caps["gfs_rad_prep"]
        ocap = self._ocaps["gfs_rad_prep"]
        tile = max(32, min(nc, self.prep_tile))
        co2map_av = _to_av_f32(cp.asarray(ts["co2map"], dtype=np.float32), passive=True)
        cfg_vals = dict(
            lw_tmin=self.lw["temp_ref_min"], lw_tmax=self.lw["temp_ref_max"],
            lw_pmin=self.lw["press_ref_min"], lw_pmax=self.lw["press_ref_max"],
            radliq_lwr=self.cl["radliq_lwr"], radliq_upr=self.cl["radliq_upr"],
            radice_lwr=self.cl["radice_lwr"], radice_upr=self.cl["radice_upr"],
            con_g=gr.CON_G, con_rd=gr.CON_RD, con_eps=gr.CON_EPS, con_epsm1=gr.CON_EPSM1,
            con_fvirt=gr.CON_FVIRT, con_epsqs=gr.CON_EPSQS, con_ttp=gr.CON_TTP, con_pi=gr.CON_PI,
            alpha0=200.0, smear=1, tbpvs=self.tbpvs_dev, nxpvs=self.nxpvs,
            c1xpvs=self.c1xpvs, c2xpvs=self.c2xpvs, co2map=co2map_av,
            co2_glb_cyc=ts["co2glb"], prsco2=788.0, resco2_tmp=(180.0 / gr.CON_PI) / 15.0,
            hfpi=0.5 * gr.CON_PI, ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF,
            sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"], solhr=ts["solhr"],
            anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"],
        )
        prepcfg_d = self._pack_const_struct(gr.GfsRadiation.PREPCFG, cfg_vals)

        colin_names = [n for n, t in gr.GfsRadiation.COLIN if t == "P"]
        prep_active_inputs = ("prsl", "tgrs", "prsi", "q", "o3", "qc", "qi", "qr", "qs",
                              "effc", "effi", "effs", "cnvw", "tsfc")
        p["overflow"][0] = 0
        p["missing"][0] = 0
        p["maxcnt"][0] = 0

        for c0 in range(0, nc, tile):
            c1 = min(nc, c0 + tile)
            nt = c1 - c0
            s = slice(c0, c1)
            nthr = ((nt + 127) // 128) * 128

            c_t = {}
            tracked = []
            for k in colin_names:
                v = cols[k]
                sl = cp.ascontiguousarray(cp.asarray(v[:, s] if v.ndim == 2 else v[s], dtype=np.float32))
                passive = k not in prep_active_inputs
                av = _to_av_f32(sl, passive=passive)
                c_t[k] = av
                tracked.append((f"in:{k}", av, passive))

            class _ColInS(ctypes.Structure):
                _fields_ = [("nc", ctypes.c_int), ("nlay", ctypes.c_int)] + [(n, ctypes.c_void_p) for n in colin_names]

            colin_st = _ColInS(int(nt), int(L), *[c_t[n].data.ptr for n in colin_names])
            colin_d = cp.asarray(np.frombuffer(bytes(colin_st), dtype=np.uint8).copy())

            w_t = {n: cp.empty((L, nt), np.complex64) for n in gr.GfsRadiation.COLWORK_LAY}
            w_t["p_lev"] = cp.empty((L + 1, nt), np.complex64)
            w_t["t_lev"] = cp.empty((L + 1, nt), np.complex64)
            for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
                w_t[n] = cp.empty(nt, np.complex64)
            w_t["cloudy_lw"] = cp.empty(nt, cp.int32)
            colwork_d = RT._pack_ptr_struct(cp, [n for n, _ in gr.GfsRadiation.COLWORK],
                                            [w_t[n] for n, _ in gr.GfsRadiation.COLWORK])

            for n in RT._CW_FLOAT:
                tracked.append((f"w:{n}", w_t[n], False))

            seed_pairs = []
            for n in RT._CW_FLOAT:
                a = adj_cw[n]
                sl = cp.ascontiguousarray(a[:, s] if a.ndim == 2 else a[s])
                seed_pairs.append((f"w:{n}", sl))

            read_pairs = []
            for k in prep_active_inputs:
                g = grads[k]
                read_pairs.append((f"in:{k}", g[:, s] if g.ndim == 2 else g[s]))

            self._run_tiled_legacy_rev_f32(
                "gfs_rad_prep", nthr, ((nt + 127) // 128,), (128,),
                (colin_d, colwork_d, prepcfg_d),
                tracked, seed_pairs, read_pairs,
            )
        if int(p["overflow"].get()[0]):
            raise RuntimeError(f"RrtmgpAnalyticalF32Twin: gfs_rad_prep overflowed (cap {cap}, ocap {ocap})")
        if int(p["missing"].get()[0]):
            raise RuntimeError("RrtmgpAnalyticalF32Twin: gfs_rad_prep stored into untracked array")
        return int(p["maxcnt"].get()[0])

    # ----------------------------------------------------------------------- AD front door
    def adjoint(self, cols, ts, cells, nmesh, seeds, aer=None, clear_sky=True, cw_seeds_fn=None, timers=None):
        """Pure-FP32 + Dekker df32-SW adjoint (0 .f64 PTX ops)."""
        import cupy as cp
        assert self.mode == "ad"
        self._reset_ad()
        L = self.nlay
        nc = int(cols["tsfc"].size)
        nbl, nbs = self.lw["nbnd"], self.sw["nbnd"]

        def _mark(label):
            if timers is not None:
                ev = cp.cuda.Event(); ev.record(); timers.append((label, ev))

        _mark("start")
        # 1. Pure-FP32 + df32-SW forward
        fwd = self._fwd
        fwd._captured_post = None
        res = fwd.run_fast(cols, ts, cells, nmesh, aer=aer, clear_sky=clear_sky)
        sw_bdn, sw_bdir, sw_bdnc = fwd._captured_post
        _mark("fwd")

        # Sync TOA into 8-byte passive _toa_dev
        self._toa_dev.real[...] = fwd._toa_dev
        self._toa_dev.view(np.int32)[1::2] = -1

        # 2. Validate recognized seed shapes (never pack empty/undersized buffers into raw CUDA pointers)
        #    and normalize dynamically in a single batched host sync preserving mixed-NaN semantics.
        seed_f64 = {}
        expected_shapes = {}
        for k in RT._POST_OUTS:
            if k in res:
                expected_shapes[k] = tuple(res[k].shape)
        for k in RT._FLUX_OUTS:
            expected_shapes[k] = (L + 1, nc)
        for k in RT._CW_FLOAT:
            expected_shapes[k] = tuple(res[k].shape)
        for k, v in seeds.items():
            arr = cp.ascontiguousarray(cp.asarray(v, dtype=cp.float64))
            exp = expected_shapes.get(k)
            if exp is not None:
                if arr.size == 0 or tuple(arr.shape) != exp:
                    raise ValueError(
                        f"RrtmgpAnalyticalF32Twin.adjoint: seed {k!r} has shape {tuple(arr.shape)}, expected {exp}"
                    )
            elif arr.size == 0:
                raise ValueError(f"RrtmgpAnalyticalF32Twin.adjoint: seed {k!r} is empty")
            seed_f64[k] = arr
        if seed_f64:
            max_vals = []
            for v in seed_f64.values():
                m = cp.max(cp.abs(v))
                # Match legacy Python `if m > max_seed:` which skipped NaN fields while preserving +inf
                max_vals.append(cp.where(cp.isnan(m), 0.0, m))
            max_seed = float(cp.max(cp.stack(max_vals)).item())
        else:
            max_seed = 0.0
        seed_scale = (1.0e4 / max_seed) if (max_seed > 0.0 and np.isfinite(max_seed)) else 1.0
        if not (np.isfinite(seed_scale) and seed_scale > 0.0):
            seed_scale = 1.0
        inv_seed_scale = 1.0 / seed_scale

        # Allocate float32 adjoint arrays
        adj_post = {}
        has_post_seed = False
        for k in RT._POST_OUTS:
            if k in seed_f64:
                adj_post[k] = (seed_f64[k] * seed_scale).astype(np.float32)
                has_post_seed = True

        adj_flux = {}
        for k in RT._FLUX_OUTS:
            if k in seed_f64:
                adj_flux[k] = (seed_f64[k] * seed_scale).astype(np.float32)
            else:
                adj_flux[k] = cp.zeros((L + 1, nc), dtype=np.float32)
        adj_flux["sw_bdn"] = cp.zeros((nbs, nc), dtype=np.float32)
        adj_flux["sw_bdir"] = cp.zeros((nbs, nc), dtype=np.float32)
        adj_flux["sw_bdnc"] = cp.zeros((nbs, nc), dtype=np.float32)

        adj_cw = {}
        for k in RT._CW_FLOAT:
            if k in seed_f64:
                adj_cw[k] = (seed_f64[k] * seed_scale).astype(np.float32)
            else:
                adj_cw[k] = cp.zeros_like(res[k], dtype=np.float32)

        grads = {k: cp.zeros(cols[k].shape, dtype=np.float32) for k in RT.INPUT_COLS}
        adj_semis = cp.zeros(nc, dtype=np.float32)
        adj_alb4 = cp.zeros((4, nc), dtype=np.float32)

        if aer is not None:
            alw_f = cp.ascontiguousarray(cp.asarray(aer["lw_tau"], dtype=np.float32)) if "lw_tau" in aer else None
            ast_f = cp.ascontiguousarray(cp.asarray(aer["sw_tau"], dtype=np.float32)) if "sw_tau" in aer else None
            ass_f = cp.ascontiguousarray(cp.asarray(aer["sw_ssa"], dtype=np.float32)) if "sw_ssa" in aer else None
            asg_f = cp.ascontiguousarray(cp.asarray(aer["sw_g"], dtype=np.float32)) if "sw_g" in aer else None
            adj_alw = cp.zeros((nbl, L, nc), dtype=np.float32)
            adj_ast = cp.zeros((nbs, L, nc), dtype=np.float32)
            adj_ass = cp.zeros((nbs, L, nc), dtype=np.float32)
            adj_asg = cp.zeros((nbs, L, nc), dtype=np.float32)
        else:
            alw_f = ast_f = ass_f = asg_f = None
            adj_alw = adj_ast = adj_ass = adj_asg = None

        # 3. Reverse gfs_rad_post (tiled)
        mx_post = 0
        if has_post_seed:
            mx_post = self._reverse_post_tiled(res, sw_bdn, sw_bdir, sw_bdnc, adj_post, adj_flux, adj_cw, nc, L)
        self._launches.append(("gfs_rad_post", nc, None, None, mx_post))
        _mark("post_rev")

        cw_f32_d = RT._pack_ptr_struct(cp, RT._CW_F64_FIELDS, [res[k] for k in RT._CW_F64_FIELDS])
        cw_adj_d = RT._pack_ptr_struct(cp, RT._CW_ADJ_FIELDS, [adj_cw[k] for k in RT._CW_ADJ_FIELDS])

        # 4. ZERO-TAPE fused 128-thread reverse of gfs_rad_sw (pure FP32 + DualN<6/7> + df32 sw_2stream)
        alb4_f = cp.ascontiguousarray(cp.stack([
            cp.asarray(cols["alb_nir_dir"], dtype=np.float32),
            cp.asarray(cols["alb_nir_dif"], dtype=np.float32),
            cp.asarray(cols["alb_vis_dir"], dtype=np.float32),
            cp.asarray(cols["alb_vis_dif"], dtype=np.float32),
        ]))
        sw_seeds_d = RT._pack_ptr_struct(
            cp, ("fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir", "sw_bdnc"),
            [adj_flux[k] for k in ("fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir", "sw_bdnc")],
        )
        self._raw_lw_sw.get_function("gfs_rad_sw_rev_f32")(
            (nc,), (128,),
            (fwd._gassw_d, fwd._cldsw_d, cw_f32_d, cw_adj_d, np.int32(nc), np.int32(L),
             self.gas_src_sw, fwd._V_d, res["mask_sw"],
             np.uint64(0 if ast_f is None else ast_f.data.ptr),
             np.uint64(0 if ass_f is None else ass_f.data.ptr),
             np.uint64(0 if asg_f is None else asg_f.data.ptr),
             np.uint64(0 if adj_ast is None else adj_ast.data.ptr),
             np.uint64(0 if adj_ass is None else adj_ass.data.ptr),
             np.uint64(0 if adj_asg is None else adj_asg.data.ptr),
             alb4_f, adj_alb4, fwd._P_d, sw_seeds_d, np.int32(1 if clear_sky else 0)),
        )
        self._launches.append(("gfs_rad_sw", nc * 128, None, None, 0))
        _mark("sw_rev")

        # 5. ZERO-TAPE fused 128-thread reverse of gfs_rad_lw (pure FP32 + DualN<6/8> + df32 lw_sources)
        semis_f = cp.ascontiguousarray(cp.asarray(cols["semis"], dtype=np.float32))
        lw_seeds_d = RT._pack_ptr_struct(
            cp, ("flwu", "flwd", "flwuc", "flwdc"),
            [adj_flux[k] for k in ("flwu", "flwd", "flwuc", "flwdc")],
        )
        self._raw_lw_sw.get_function("gfs_rad_lw_rev_f32")(
            (nc,), (128,),
            (fwd._gaslw_d, fwd._cldlw_d, cw_f32_d, cw_adj_d, np.int32(nc), np.int32(L),
             self.gas_src_lw, fwd._V_d, semis_f, adj_semis, res["mask_lw"],
             np.uint64(0 if alw_f is None else alw_f.data.ptr),
             np.uint64(0 if adj_alw is None else adj_alw.data.ptr),
             lw_seeds_d, np.int32(1 if clear_sky else 0)),
        )
        self._launches.append(("gfs_rad_lw", nc * 128, None, None, 0))
        _mark("lw_rev")

        # 5b. Optional aerosol-optics prep-state seeds (RadiationStep)
        if cw_seeds_fn is not None:
            if aer is None:
                raise ValueError("RrtmgpAnalyticalF32Twin: cw_seeds_fn needs aer")
            for k, v in cw_seeds_fn({
                "lw_tau": adj_alw.astype(np.float64) * inv_seed_scale,
                "sw_tau": adj_ast.astype(np.float64) * inv_seed_scale,
                "sw_ssa": adj_ass.astype(np.float64) * inv_seed_scale,
                "sw_g": adj_asg.astype(np.float64) * inv_seed_scale,
            }).items():
                adj_cw[k] += (cp.asarray(v, dtype=np.float64) * seed_scale).astype(np.float32)

        # 6. Reverse gfs_rad_prep (tiled, reusing float32 GPU inputs from fwd)
        mx_prep = self._reverse_prep_tiled(fwd._last_c, ts, adj_cw, grads, nc, L)
        self._launches.append(("gfs_rad_prep", nc, None, None, mx_prep))
        _mark("prep_rev")

        # 7. Finalize gradients (float64 outward contract matching GfsRadiationTwin, unscaled)
        grads["semis"] = grads["semis"] + adj_semis
        for j, k in enumerate(("alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif")):
            grads[k] = grads[k] + adj_alb4[j]
        out_grads = {k: v.astype(np.float64) * inv_seed_scale for k, v in grads.items()}
        if aer is not None:
            out_grads["lw_tau"] = adj_alw.astype(np.float64) * inv_seed_scale
            out_grads["sw_tau"] = adj_ast.astype(np.float64) * inv_seed_scale
            out_grads["sw_ssa"] = adj_ass.astype(np.float64) * inv_seed_scale
            out_grads["sw_g"] = adj_asg.astype(np.float64) * inv_seed_scale
        out_res = {k: (v.astype(np.float64) if getattr(v, "dtype", None) == np.float32 else v) for k, v in res.items()}
        return out_res, out_grads

    # ----------------------------------------------------------------------- dcyc2t3 TL & AD
    def dcyc2t3_tl(self, inp, dinp, *scal):
        import cupy as cp
        assert self.mode == "tl"
        z = {k: (v if k == "surf" else _complexify_f32(v, (dinp or {}).get(k))) for k, v in inp.items()}
        o = gr.GfsRadiation.dcyc2t3(self, z, *scal)
        return (
            {k: v.real.astype(np.float64) for k, v in o.items()},
            {k: v.imag.astype(np.float64) for k, v in o.items()},
        )

    def dcyc2t3_ad(self, inp, seeds, *scal):
        import cupy as cp
        assert self.mode == "ad"
        self._reset_ad()
        z = {k: (v if k == "surf" else _to_av_f32(v, passive=False)) for k, v in inp.items()}
        o = gr.GfsRadiation.dcyc2t3(self, z, *scal)
        seed_f64 = {}
        for k, s in seeds.items():
            arr = cp.ascontiguousarray(cp.asarray(s, dtype=np.float64))
            exp = tuple(o[k].shape)
            if arr.size == 0 or tuple(arr.shape) != exp:
                raise ValueError(
                    f"RrtmgpAnalyticalF32Twin.dcyc2t3_ad: seed {k!r} has shape {tuple(arr.shape)}, expected {exp}"
                )
            seed_f64[k] = arr
        if seed_f64:
            max_vals = [cp.where(cp.isnan(m := cp.max(cp.abs(s))), 0.0, m) for s in seed_f64.values()]
            max_seed = float(cp.max(cp.stack(max_vals)).item())
        else:
            max_seed = 0.0
        seed_scale = (1.0e2 / max_seed) if (max_seed > 0.0 and np.isfinite(max_seed)) else 1.0
        if not (np.isfinite(seed_scale) and seed_scale > 0.0):
            seed_scale = 1.0
        inv_seed_scale = 1.0 / seed_scale
        A = cp.zeros(self._ntracked, np.float32)
        for k, s in seed_f64.items():
            g0 = self.gid0(o[k])
            A[g0:g0 + o[k].size] += (s * seed_scale).astype(np.float32).reshape(-1)
        self._reverse_legacy(A)
        grads = {}
        for k in RT.DCYC_ACTIVE:
            a = self._named[k]
            g0 = self.gid0(a)
            grads[k] = A[g0:g0 + a.size].reshape(a.shape).astype(np.float64) * inv_seed_scale
        return {k: v.real.astype(np.float64) for k, v in o.items()}, grads

    def _reverse_legacy(self, A):
        import cupy as cp
        seed = self._raw.get_function("gad_f32_seed")
        sweep = self._raw.get_function("gad_f32_sweep")
        ranges = np.zeros((len(self._tracked), 3), np.int64)
        for j, (a, g0, _) in enumerate(self._tracked):
            ranges[j] = (a.data.ptr, a.data.ptr + 8 * a.size, g0)
        rg = cp.asarray(ranges.view(np.int64))
        missing = cp.zeros(1, np.int32)
        for name, nthr, p, ctx, _ in reversed(self._launches):
            _set_ctx_f32(self._raw, ctx)
            blocks = (nthr + 127) // 128
            seed((blocks,), (128,), (np.int64(nthr), rg, np.int32(len(ranges)), A, missing, p["onode"]))
            sweep((blocks,), (128,), (np.int64(nthr), A))
        if int(missing.get()[0]):
            raise RuntimeError("RrtmgpAnalyticalF32Twin: legacy kernel stored into untracked array")


class _AdModuleF32:
    """Coalesced FP32 tape launcher for dcyc2t3."""

    def __init__(self, twin):
        self.t = twin

    def get_function(self, name):
        t = self.t
        fn = t._raw.get_function(name)
        if name not in RT.TAPED:
            return fn

        def launch(grid, block, args):
            for j, a in enumerate(args):
                if hasattr(a, "data") and getattr(a, "dtype", None) == np.complex64:
                    t._track(a, f"{name}:{j}")
            tag = t._raw.get_function("gad_f32_tag")
            for a, g0, _ in t._tracked:
                tag(((a.size + 255) // 256,), (256,), (np.int64(a.size), np.int32(g0), a.view(np.int32)))
            nthr = int(np.prod(grid)) * int(np.prod(block))
            cap, ocap = t._caps[name], t._ocaps[name]
            t._ensure_pool(nthr * cap, nthr, nthr * ocap)
            p = t._pool
            p["cnt"][:nthr] = 0
            p["nout"][:nthr] = 0
            p["overflow"][0] = 0
            p["maxcnt"][0] = 0
            ctx = _ctx_f32_bytes(p, cap, nthr, ocap, warp_local=0)
            _set_ctx_f32(t._raw, ctx)
            fn(grid, block, args)
            ov = int(p["overflow"].get()[0])
            if ov:
                raise RuntimeError(f"RrtmgpAnalyticalF32Twin: {name} overflowed tape (cap {cap}, ocap {ocap})")
            t._raw.get_function("gad_f32_capture")(((nthr + 127) // 128,), (128,), (np.int64(nthr), p["onode"]))
            t._launches.append((name, nthr, p, ctx, 0))
        return launch
