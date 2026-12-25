#!/usr/bin/env python3
"""Write the tangent-linear and adjoint twin of the GFS v17 convection chain and cnvc90 from the forward kernels.

  python tools/ad/samf_twin_gen.py            # (re)write woof/ad/kernels/samf/
  python tools/ad/samf_twin_gen.py --check    # exit 1 if the committed twin is not what the forward gives today

The forward is woof.core.samf_ccpp.SamfGfsV17.chain + SamfGfsV17.cnvc90 as gfs_v17 runs them:
  samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv -> GFS_SCNV_generic_post
  (kernels/samf_deep_ccpp.cuh, samf_shal_ccpp.cuh, samf_post.cu, glibc_flt64.cuh), plus cnvc90 (samf_post.cu).

The twin is the SAME statements: the scheme bodies are copied from the forward sources with the working real type
``double`` replaced by ``R`` (and cnvc90 extracted directly from samf_post.cu).  Compiled with R = ad::Dual<double>
it is the tangent-linear; with R = ad::RevVar<double> on a per-thread tape it is the adjoint
(woof/ad/headers/ad_dual_rev.cuh); with R = double it is the forward again (the primal check).
Under -DSAMF_TWIN_STRICT (GPUWM_NUMERICS=strict, --fmad=false), transcendental values go through the forward's own
glibc_flt64.cuh routines (glibc_exp, glibc_log, glibc_pow) so the primal trajectory is bitwise identical to the
strict forward.  Under -DSAMF_TWIN_HELD_MF (opt-in, off by default), the final cloud-base mass flux xmb[0] is held
at its trajectory value (zero tangent/adjoint through the closure) for bounded multi-hour tangent validity.

Every branch, trigger, cloud base and top index, closure and limiter is taken on the trajectory's values, so the
derivative is the one along the branches the forecast took (the house rule, docs/adjoint-exact-against-held.md).

The forward sources are pinned by sha256 in the generated headers and in MANIFEST.json: an edit of a forward
kernel turns tests/test_ad_samf_twin.py::test_twin_is_generated_from_the_forward red until this tool is rerun and
the twin re-proven.

WOOF-ArWen contribution, Apache-2.0.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KDIR = ROOT / "woof" / "core" / "kernels"
OUT = ROOT / "woof" / "ad" / "kernels" / "samf"
FWD = {
    "deep": KDIR / "samf_deep_ccpp.cuh",
    "deep_json": KDIR / "samf_deep_ccpp.json",
    "shal": KDIR / "samf_shal_ccpp.cuh",
    "shal_json": KDIR / "samf_shal_ccpp.json",
    "post": KDIR / "samf_post.cu",
    "glibc64": KDIR / "glibc_flt64.cuh",
}

# Active real arrays of the chain twin, in id order: name -> words per column (expression in km, nn, ntrac).
ACTIVE = [
    ("gt0", "km"), ("gu0", "km"), ("gv0", "km"), ("gq0", "ntrac*km"), ("clw", "nn*km"),
    ("prsl", "km"), ("delp", "km"), ("phil", "km"), ("dot", "km"), ("q", "km"), ("prevsq", "km"),
    ("qmicro", "km"), ("tkeh", "km+1"), ("tmf", "ntrac*km"), ("psp", "1"), ("garea", "1"), ("hpbl", "1"),
    ("sigmain", "km"), ("sigmaout", "km"), ("ca_deep", "1"), ("cnvw_phy_f3d", "km"), ("rainc", "1"),
    ("cldwrk", "1"),
    ("ten_t", "km"), ("ten_u", "km"), ("ten_v", "km"), ("ten_q", "ntrac*km"), ("dqtr", "nn*km"),
    ("ud_mf", "km"), ("dd_mf", "km"), ("dt_mf", "km"), ("cnvw", "km"), ("cnvc", "km"), ("omegain", "km"),
    ("omegaout", "km"), ("qlcn", "km"), ("qicn", "km"), ("w_upi", "km"), ("cf_upi", "km"), ("cnv_mfd", "km"),
    ("cnv_dqldt", "km"), ("clcn", "km"), ("cnv_fice", "km"), ("cnv_ndrop", "km"), ("cnv_nice", "km"),
    ("cldwrk_b", "1"), ("rn", "1"), ("rainevap", "1"), ("maxmf", "1"),
    ("rn_deep", "1"), ("ud_mf_deep", "km"), ("dt_mf_deep", "km"),
]
INTS = ["kcnv", "islimsk", "kbot", "ktop", "kbot_deep", "ktop_deep"]

# forward parameter name -> twin array (the forward chain's ``arrays`` dict: q1 is gq0's first tracer).
PARAM_MAP = {"prslp": "prsl", "qtr": "clw", "t1": "gt0", "u1": "gu0", "v1": "gv0", "q1": "gq0",
             "cldwrk": "cldwrk_b"}
EXTENT = {"tkeh": ["km + 1"], "qtr": ["km", "nn"], "dqtr": ["km", "nn"], "tmf": ["km", "ntrac"],
          "ten_q": ["km", "ntrac"]}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def split_forward(path: Path):
    src = path.read_text()
    a = src.index("#ifndef SAMF_PRELUDE")
    b = src.index("#endif", a) + len("#endif")
    k = src.index('extern "C" __global__')
    return src[a:b], src[b:k]


def to_r(text: str) -> str:
    """The forward's working real is double; the twin's is R.  The saturation table stays a passive double."""
    t = re.sub(r"\bdouble\b", "R", text)
    for passive in ("const R* __restrict__ fpvs_tb", "const R* __restrict__ tb", "const R* tbp"):
        t = t.replace(passive, passive.replace("R*", "double*"))
    return t


def inject_held_mf(body: str, label: str) -> str:
    """Optional regularized mode (-DSAMF_TWIN_HELD_MF, off by default): hold cloud-base mass flux xmb[0]
    at its trajectory value after its final clamp, keeping primal values identical."""
    target = "xmb[0] = samf_fmin(xmb[0], xmbmax[0]);"
    cnt = body.count(target)
    if cnt != 1:
        raise SystemExit(f"inject_held_mf({label}): expected 1 occurrence of {target!r}, found {cnt}")
    replacement = (
        target
        + "\n#ifdef SAMF_TWIN_HELD_MF\n"
        + "            xmb[0] = samf_hold(xmb[0]);\n"
        + "#endif"
    )
    return body.replace(target, replacement, 1)


def call(side: dict, ns: str, scal_d: str, scal_i: str, ws: str):
    """The forward run routine's argument list, mapped onto the twin's arrays; returns (code, scalar order)."""
    args, dorder, iorder = [], [], []
    for p in side["params"]:
        n = p["name"]
        if p["array"]:
            if n == "fscav":
                args.append("fscav_l")
            elif p["ctype"] == "int":
                args.append(f"I_{n}")
            else:
                args.append(f"A_{PARAM_MAP.get(n, n)}")
        elif "extent_of" in p:
            ex = EXTENT.get(p["extent_of"], ["km"])
            args.append(f"({ex[p['dim'] - 2]})" if p["dim"] - 2 < len(ex) else "1")
        elif p["ctype"] == "double":
            args.append(f"{scal_d}[{len(dorder)}]")
            dorder.append(n)
        else:
            cast = "(bool)" if p["ctype"] == "bool" else ""
            args.append(f"{cast}{scal_i}[{len(iorder)}]")
            iorder.append(n)
    args += ["fpvs_tb", "ct", "NT", "ct", "NT", ws]
    return f"{ns}::{side['routine']}(" + ", ".join(args) + ");", dorder, iorder


SHIMS = r"""
// ---- active-type helpers and strict-numerics primal-exact transcendental shims ----
__device__ __forceinline__ double samf_val(double x) { return x; }
template <typename T> __device__ __forceinline__ T samf_val(const ad::Dual<T>& x) { return x.v; }
template <typename T> __device__ __forceinline__ T samf_val(const ad::RevVar<T>& x) { return x.v; }

__device__ __forceinline__ double samf_hold(double x) { return x; }
template <typename T> __device__ __forceinline__ ad::Dual<T> samf_hold(const ad::Dual<T>& x) {
    return ad::Dual<T>(x.v, T(0));
}
template <typename T> __device__ __forceinline__ ad::RevVar<T> samf_hold(const ad::RevVar<T>& x) {
    return ad::RevVar<T>(x.v);
}

#ifdef SAMF_TWIN_STRICT
#include "glibc_flt64.cuh"
namespace samf_strict_math {
template <typename A> struct is_ad { static constexpr bool value = false; };
template <typename T> struct is_ad<ad::Dual<T>> { static constexpr bool value = true; };
template <typename T> struct is_ad<ad::RevVar<T>> { static constexpr bool value = true; };
template <typename A, typename B, bool AAD = is_ad<A>::value> struct common { using type = A; };
template <typename A, typename B> struct common<A, B, false> { using type = B; };

__device__ __forceinline__ double mk1(double, double v, double) { return v; }
template <typename T> __device__ __forceinline__ ad::Dual<T> mk1(const ad::Dual<T>& x, T v, T w) {
    return ad::Dual<T>(v, x.d != T(0) ? w * x.d : T(0));
}
template <typename T> __device__ __forceinline__ ad::RevVar<T> mk1(const ad::RevVar<T>& x, T v, T w) {
    if (x.tape == nullptr || x.idx == ad::AD_NONE) return ad::RevVar<T>(v);
    return ad::RevVar<T>(v, x.tape->push_unary(x.idx, w), x.tape);
}

__device__ __forceinline__ double mk2(double, double, double v, double, double) { return v; }
template <typename T> __device__ __forceinline__ ad::Dual<T> mk2(
    const ad::Dual<T>& x, const ad::Dual<T>& y, T v, T wx, T wy) {
    const T a = x.d != T(0) ? wx * x.d : T(0);
    const T b = y.d != T(0) ? wy * y.d : T(0);
    return ad::Dual<T>(v, a + b);
}
template <typename T> __device__ __forceinline__ ad::RevVar<T> mk2(
    const ad::RevVar<T>& x, const ad::RevVar<T>& y, T v, T wx, T wy) {
    ad::RevTape<T>* t = x.tape != nullptr ? x.tape : y.tape;
    if (t == nullptr) return ad::RevVar<T>(v);
    const bool ax = x.idx != ad::AD_NONE, ay = y.idx != ad::AD_NONE;
    if (!ax && !ay) return ad::RevVar<T>(v);
    return ad::RevVar<T>(v, t->push_binary(x.idx, y.idx, ax ? wx : T(0), ay ? wy : T(0)), t);
}

__device__ __forceinline__ double s_exp(double x) { return ::glibc_exp(x); }
template <typename A, typename = typename ad::enable_if<is_ad<A>::value>::type>
__device__ __forceinline__ A s_exp(const A& a) {
    const double x = samf_val(a);
    const double v = ::glibc_exp(x);
    return mk1(a, v, v);
}

__device__ __forceinline__ double s_log(double x) { return ::glibc_log(x); }
template <typename A, typename = typename ad::enable_if<is_ad<A>::value>::type>
__device__ __forceinline__ A s_log(const A& a) {
    const double x = samf_val(a);
    const double v = ::glibc_log(x);
    return mk1(a, v, 1.0 / x);
}

__device__ __forceinline__ double s_sqrt(double x) { return ::sqrt(x); }
template <typename A, typename = typename ad::enable_if<is_ad<A>::value>::type>
__device__ __forceinline__ A s_sqrt(const A& a) {
    const double x = samf_val(a);
    const double v = ::sqrt(x);
    return mk1(a, v, v > 0.0 ? 0.5 / v : 0.0);
}

__device__ __forceinline__ double s_pow(double x, double y) { return ::glibc_pow(x, y); }
template <typename A, typename B,
          typename = typename ad::enable_if<is_ad<A>::value || is_ad<B>::value>::type>
__device__ __forceinline__ typename common<A, B>::type s_pow(const A& a, const B& b) {
    using RR = typename common<A, B>::type;
    const RR ra(a), rb(b);
    const double x = samf_val(ra), y = samf_val(rb);
    const double v = ::glibc_pow(x, y);
    const double wx = (y == 0.0) ? 0.0 : (x == 0.0 ? (y == 1.0 ? 1.0 : 0.0) : y * ::glibc_pow(x, y - 1.0));
    const double wy = (x > 0.0 && v != 0.0) ? v * ::glibc_log(x) : 0.0;
    return mk2(ra, rb, v, wx, wy);
}
} // namespace samf_strict_math
#define SAMF_EXP samf_strict_math::s_exp
#define SAMF_LOG samf_strict_math::s_log
#define SAMF_POW samf_strict_math::s_pow
#define SAMF_SQRT samf_strict_math::s_sqrt
#else
#define SAMF_EXP exp
#define SAMF_LOG log
#define SAMF_POW pow
#define SAMF_SQRT sqrt
#endif
"""


POST = r"""
// ---- GFS_DCNV_generic_post / GFS_SCNV_generic_post: samf_cnv_post and samf_cnv_post_col of samf_post.cu,
// statement for statement, for the one column this thread owns (arena layout: word j of a column at j*NT + ct).
__device__ void samf_twin_post(int km, int ntrac, int ntrans, const int* __restrict__ trmap, int ntcw, int ntiw,
    int refill_clw12, double delt, R* gt0, R* gu0, R* gv0, R* gq0, const R* ten_t, const R* ten_u, const R* ten_v,
    R* ten_q, const R* dclw, R* clw, R* cnvw, R* cnvw_phy_f3d, int deep, double frain, double dtf, const R* rain1,
    const R* cld1d, R* rainc, R* cldwrk, int ct, int NT)
{
    const long long plane = (long long)km * NT;
    for (int k = 0; k < km; ++k) {
        const long long idx = (long long)k * NT + ct;
        for (int j = 0; j < ntrans; ++j) {
            const int n = trmap[j];
            ten_q[(long long)(n - 1) * plane + idx] = dclw[(long long)(j + 2) * plane + idx];
        }
        if (ntcw > 0) {
            if (ntiw > 0) {
                ten_q[(long long)(ntiw - 1) * plane + idx] = dclw[idx];
                ten_q[(long long)(ntcw - 1) * plane + idx] = dclw[plane + idx];
            } else {
                ten_q[(long long)(ntcw - 1) * plane + idx] = dclw[idx] + dclw[plane + idx];
            }
        }
        gt0[idx] = gt0[idx] + delt * ten_t[idx];
        gu0[idx] = gu0[idx] + delt * ten_u[idx];
        gv0[idx] = gv0[idx] + delt * ten_v[idx];
        for (int n = 1; n <= ntrac; ++n) {
            const long long o = (long long)(n - 1) * plane + idx;
            gq0[o] = gq0[o] + delt * ten_q[o];
        }
        if (deep) {
            for (int j = 0; j < ntrans; ++j) {
                const int n = trmap[j];
                clw[(long long)(j + 2) * plane + idx] = gq0[(long long)(n - 1) * plane + idx];
            }
            if (refill_clw12) {
                clw[idx] = gq0[(long long)(ntiw - 1) * plane + idx];
                clw[plane + idx] = gq0[(long long)(ntcw - 1) * plane + idx];
            }
            cnvw_phy_f3d[idx] = cnvw[idx];
            cnvw[idx] = 0.0;
        } else {
            cnvw_phy_f3d[idx] = cnvw_phy_f3d[idx] + cnvw[idx];
        }
    }
    if (deep) {
        rainc[ct] = frain * rain1[ct];
        cldwrk[ct] = cldwrk[ct] + cld1d[ct] * dtf;
    } else {
        rainc[ct] = rainc[ct] + frain * rain1[ct];
    }
}
"""

WRAP = r"""
// ---- the chain, one column per thread.  pv/po: value arrays in/out (full size, column fastest, ncol stride);
// TL: pd = tangent in, pg = tangent out.  AD: pd = adjoint of the outputs (seed), pg = adjoint of the inputs
// (accumulated).  pin/pout: int arrays in/out.  Arena: every active array of this tile, NT-strided.
extern "C" __global__ void samf_chain_twin(
    const long long* __restrict__ pv, const long long* __restrict__ pd, const long long* __restrict__ po,
    const long long* __restrict__ pg, const int* __restrict__ words, const long long* __restrict__ pin,
    const long long* __restrict__ pout, const double* __restrict__ dsd, const int* __restrict__ dsi,
    const double* __restrict__ ssd, const int* __restrict__ ssi, int km, int nn, int ntrac,
    const int* __restrict__ trmap, int ntrans, int ntcw, int ntiw, int refill_clw12, double delt, double dtf,
    double frain, const double* __restrict__ fpvs_tb, int ncol, int col0, int NT, char* arena, char* iarena,
    char* ws, long long ws_shal_off
#ifdef SAMF_TWIN_AD
    , ad::RevNode<double>* tape_nodes, double* tape_adj, unsigned max_nodes, int* overflow,
    unsigned* n_nodes, unsigned* peak_nodes
#endif
    )
{
    const int ct = blockIdx.x * blockDim.x + threadIdx.x;
    if (ct >= NT) return;
    const int c = col0 + ct;
    if (c >= ncol) return;
#ifdef SAMF_TWIN_AD
    ad::RevTape<double> tape(tape_nodes, tape_adj, (size_t)ct, (size_t)NT, max_nodes, overflow, n_nodes, peak_nodes);
#endif
    R* A[SAMF_TWIN_NACT];
    {
        long long off = 0;
        for (int a = 0; a < SAMF_TWIN_NACT; ++a) { A[a] = (R*)arena + off; off += (long long)(words[a] + SAMF_TWIN_GAP) * NT; }
    }
    int* I[SAMF_TWIN_NINT];
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) I[a] = (int*)iarena + (long long)a * NT;
    for (int a = 0; a < SAMF_TWIN_NACT; ++a) {
        const double* v = (const double*)pv[a];
        for (int j = 0; j < words[a]; ++j) {
            const long long g = (long long)j * ncol + c;
#if defined(SAMF_TWIN_TL)
            A[a][(long long)j * NT + ct] = R(v[g], ((const double*)pd[a])[g]);
#elif defined(SAMF_TWIN_AD)
            A[a][(long long)j * NT + ct] = tape.input((uint32_t)a, (uint64_t)g, v[g]);
#else
            A[a][(long long)j * NT + ct] = v[g];
#endif
        }
    }
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) I[a][ct] = pin[a] ? ((const int*)pin[a])[c] : 0;
    R fscav_l[1] = {0};
SAMF_TWIN_NAMES
    SAMF_TWIN_DEEP_CALL
    for (int k = 0; k < km; ++k) {
        A_ud_mf_deep[(long long)k * NT + ct] = A_ud_mf[(long long)k * NT + ct];
        A_dt_mf_deep[(long long)k * NT + ct] = A_dt_mf[(long long)k * NT + ct];
    }
    A_rn_deep[ct] = A_rn[ct];
    I_kbot_deep[ct] = I_kbot[ct];
    I_ktop_deep[ct] = I_ktop[ct];
    samf_twin_post(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt, A_gt0, A_gu0, A_gv0, A_gq0, A_ten_t,
                   A_ten_u, A_ten_v, A_ten_q, A_dqtr, A_clw, A_cnvw, A_cnvw_phy_f3d, 1, frain, dtf, A_rn, A_cldwrk_b,
                   A_rainc, A_cldwrk, ct, NT);
    SAMF_TWIN_SHAL_CALL
    samf_twin_post(km, ntrac, ntrans, trmap, ntcw, ntiw, refill_clw12, delt, A_gt0, A_gu0, A_gv0, A_gq0, A_ten_t,
                   A_ten_u, A_ten_v, A_ten_q, A_dqtr, A_clw, A_cnvw, A_cnvw_phy_f3d, 0, frain, dtf, A_rn, A_cldwrk_b,
                   A_rainc, A_cldwrk, ct, NT);
    for (int a = 0; a < SAMF_TWIN_NINT; ++a) if (pout[a]) ((int*)pout[a])[c] = I[a][ct];
    for (int a = 0; a < SAMF_TWIN_NACT; ++a) {
        double* o = (double*)po[a];
        for (int j = 0; j < words[a]; ++j) {
            const long long g = (long long)j * ncol + c;
            const R& x = A[a][(long long)j * NT + ct];
#if defined(SAMF_TWIN_TL)
            o[g] = x.v;
            ((double*)pg[a])[g] = x.d;
#elif defined(SAMF_TWIN_AD)
            o[g] = x.v;
            if (x.tape) tape.seed(x.idx, ((const double*)pd[a])[g]);
#else
            o[g] = x;
#endif
        }
    }
#ifdef SAMF_TWIN_AD
    tape.reverse_sweep((double* const*)pg, false);
#endif
}
"""


def extract_cnvc90_body(post_path: Path) -> str:
    """Extract samf_cnvc90's exact body from woof/core/kernels/samf_post.cu and adapt it mechanically to R."""
    src = post_path.read_text()
    m = re.search(r'extern "C" __global__ void samf_cnvc90\([^)]*\)\s*\{', src)
    if not m:
        raise SystemExit("samf_cnvc90 not found in samf_post.cu")
    body = src[m.end():].rstrip()
    if not body.endswith("}"):
        raise SystemExit("samf_cnvc90 closing brace not found in samf_post.cu")
    body = body[:-1].rstrip()
    # Drop the thread-index preamble (wrapper supplies i)
    lines = body.splitlines()
    out_lines = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("const int i = blockIdx.x") or s == "if (i >= ncol) return;":
            continue
        out_lines.append(ln)
    b = "\n".join(out_lines)
    # Replace per-column array accesses with active locals and lazy prsi_read
    b = b.replace("prsi[(long long)itop * ncol + i]", "prsi_read((long long)itop * ncol + i)")
    b = b.replace("prsi[(long long)(ibot - 1) * ncol + i]", "prsi_read((long long)(ibot - 1) * ncol + i)")
    for nm in ("rn", "kbot", "ktop", "acv", "acvb", "acvt", "cv", "cvb", "cvt"):
        b = re.sub(rf"\b{nm}\[i\]", f"{nm}_i", b)
    # Branch-held integer indices from trajectory values
    b = b.replace("round(acvt_i)", "round(cnvc90_val(acvt_i))")
    b = b.replace("round(acvb_i)", "round(cnvc90_val(acvb_i))")
    # Active intermediates (constants cc, p, cvb0, ah, cc1, cc2, p1, p2 stay passive double)
    b = b.replace("const double rb = (double)kbot_i;", "const R rb = R((double)kbot_i);")
    b = b.replace("const double rt = (double)ktop_i;", "const R rt = R((double)ktop_i);")
    b = b.replace("const double pmd =", "const R pmd =")
    b = b.replace("acvb_i != acvb_i", "cnvc90_isnan(acvb_i)")
    b = b.replace("acvt_i != acvt_i", "cnvc90_isnan(acvt_i)")
    return b


def generate_cnvc90(pins: dict) -> str:
    body = extract_cnvc90_body(FWD["post"])
    return f"""// Generated by tools/ad/samf_twin_gen.py from woof/core/kernels/samf_post.cu (samf_cnvc90). Do not edit: regenerate.
// Tangent-linear (-DSAMF_TWIN_TL), adjoint (-DSAMF_TWIN_AD) and primal (neither) of cnvc90, one column per thread.
// forward pin post: {FWD['post'].relative_to(ROOT).as_posix()} sha256 {pins['post']}
// ccpp-physics 8b1a00854f (Apache-2.0, notice in licenses/NOTICE-CCPP-SAMF.txt). WOOF-ArWen contribution, Apache-2.0.
#pragma once
#include "ad_dual_rev.cuh"
#if defined(SAMF_TWIN_TL)
typedef ad::Dual<double> R;
#elif defined(SAMF_TWIN_AD)
typedef ad::RevVar<double> R;
#else
typedef double R;
#endif
using namespace ad;

__device__ __forceinline__ double cnvc90_val(double x) {{ return x; }}
template <typename T> __device__ __forceinline__ T cnvc90_val(const ad::Dual<T>& x) {{ return x.v; }}
template <typename T> __device__ __forceinline__ T cnvc90_val(const ad::RevVar<T>& x) {{ return x.v; }}
__device__ __forceinline__ bool cnvc90_isnan(const R& x) {{ const double v = cnvc90_val(x); return v != v; }}

// Active arrays in order: 0:rn, 1:prsi, 2:acv, 3:acvb, 4:acvt, 5:cv, 6:cvb, 7:cvt
// Outputs written (in order): 0:acv, 1:acvb, 2:acvt, 3:cv, 4:cvb, 5:cvt
extern "C" __global__ void samf_cnvc90_twin(
    int ncol, int km, double clstp,
    const long long* __restrict__ pv, const long long* __restrict__ pd,
    const long long* __restrict__ po, const long long* __restrict__ pg,
    const int* __restrict__ kbot, const int* __restrict__ ktop
#ifdef SAMF_TWIN_AD
    , ad::RevNode<double>* tape_nodes, double* tape_adj, unsigned max_nodes, int* overflow,
    unsigned* n_nodes, unsigned* peak_nodes
#endif
    )
{{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
#ifdef SAMF_TWIN_AD
    ad::RevTape<double> tape(tape_nodes, tape_adj, (size_t)i, (size_t)ncol, max_nodes, overflow, n_nodes, peak_nodes);
#endif
    auto load_scalar = [&](int a) -> R {{
        const double v = ((const double*)pv[a])[i];
#if defined(SAMF_TWIN_TL)
        return R(v, ((const double*)pd[a])[i]);
#elif defined(SAMF_TWIN_AD)
        return tape.input((uint32_t)a, (uint64_t)i, v);
#else
        return v;
#endif
    }};
    auto prsi_read = [&](long long idx) -> R {{
        const double v = ((const double*)pv[1])[idx];
#if defined(SAMF_TWIN_TL)
        return R(v, ((const double*)pd[1])[idx]);
#elif defined(SAMF_TWIN_AD)
        return tape.input((uint32_t)1, (uint64_t)idx, v);
#else
        return v;
#endif
    }};
    const R rn_i = load_scalar(0);
    R acv_i  = load_scalar(2);
    R acvb_i = load_scalar(3);
    R acvt_i = load_scalar(4);
    R cv_i   = load_scalar(5);
    R cvb_i  = load_scalar(6);
    R cvt_i  = load_scalar(7);
    const int kbot_i = kbot[i];
    const int ktop_i = ktop[i];
{body}
    R outs[6] = {{acv_i, acvb_i, acvt_i, cv_i, cvb_i, cvt_i}};
    for (int k = 0; k < 6; ++k) {{
        ((double*)po[k])[i] = cnvc90_val(outs[k]);
#if defined(SAMF_TWIN_TL)
        ((double*)pg[k])[i] = outs[k].d;
#elif defined(SAMF_TWIN_AD)
        if (outs[k].tape) tape.seed(outs[k].idx, ((const double*)pd[k])[i]);
#endif
    }}
#ifdef SAMF_TWIN_AD
    tape.reverse_sweep((double* const*)pg, false);
#endif
}}
"""


def engine_words(text: str) -> str:
    """The engine's own names in the comments.  THE BREAKAGE THIS PREVENTS: a prebuilt kernel is found by the sha256 of its
    source, comments included; with WOOF's folder names here the twins matched none and compiled for minutes."""
    return (text.replace("woof/core/", "gpuwm/core/").replace("woof.core.", "gpuwm.core.")
            .replace("WOOF-ArWen contribution", "ArWen contribution"))


def generate():
    pins = {k: sha(p) for k, p in FWD.items()}
    pre_d, body_d = split_forward(FWD["deep"])
    pre_s, body_s = split_forward(FWD["shal"])
    if pre_d != pre_s:
        raise SystemExit("the deep and shallow preludes differ: the twin shares one")
    body_d = inject_held_mf(body_d, "deep")
    body_s = inject_held_mf(body_s, "shal")
    sd = json.loads(FWD["deep_json"].read_text())
    ss = json.loads(FWD["shal_json"].read_text())
    dcall, dd, di = call(sd, "samf_deep_twin", "dsd", "dsi", "ws")
    scall, sd_, si_ = call(ss, "samf_shal_twin", "ssd", "ssi", "ws + ws_shal_off")
    names = []
    for a, (n, _) in enumerate(ACTIVE):
        names.append(f"    R* const A_{n} = A[{a}];")
    for a, n in enumerate(INTS):
        names.append(f"    int* const I_{n} = I[{a}];")
    wrap = (WRAP.replace("SAMF_TWIN_NAMES", "\n".join(names))
            .replace("SAMF_TWIN_DEEP_CALL", dcall).replace("SAMF_TWIN_SHAL_CALL", scall))
    head = [
        "// Generated by tools/ad/samf_twin_gen.py from the GFS v17 convection forward. Do not edit: regenerate.",
        "// Tangent-linear (-DSAMF_TWIN_TL), adjoint (-DSAMF_TWIN_AD) and primal (neither) of the chain",
        "// samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv -> GFS_SCNV_generic_post, one column per thread.",
    ] + [f"// forward pin {k}: {FWD[k].relative_to(ROOT).as_posix()} sha256 {v}" for k, v in pins.items()] + [
        "// ccpp-physics 8b1a00854f (Apache-2.0, notice in licenses/NOTICE-CCPP-SAMF.txt). WOOF-ArWen contribution, Apache-2.0.",
        "#pragma once",
        '#include "ad_dual_rev.cuh"',
        "#if defined(SAMF_TWIN_TL)",
        "typedef ad::Dual<double> R;",
        "#elif defined(SAMF_TWIN_AD)",
        "typedef ad::RevVar<double> R;",
        "#else",
        "typedef double R;",
        "#endif",
        "using namespace ad;",
        f"#define SAMF_TWIN_NACT {len(ACTIVE)}",
        f"#define SAMF_TWIN_NINT {len(INTS)}",
        "#ifndef SAMF_TWIN_GAP",
        "#define SAMF_TWIN_GAP 0",
        "#endif",
        "",
    ]
    src = ("\n".join(head) + SHIMS + "\n" + to_r(pre_d) + "\n\nnamespace samf_deep_twin {\n" + to_r(body_d)
           + "\n} // namespace samf_deep_twin\n\nnamespace samf_shal_twin {\n" + to_r(body_s)
           + "\n} // namespace samf_shal_twin\n" + POST + wrap)
    src, cnvc_src = engine_words(src), engine_words(generate_cnvc90(pins))
    # Also generate pure-FP32 zero-Wengert-tape source-to-source reverse twins from the exact same forward AST
    import importlib.util
    _rc_spec = importlib.util.spec_from_file_location("samf_rev_codegen", Path(__file__).with_name("samf_rev_codegen.py"))
    _rc = importlib.util.module_from_spec(_rc_spec)
    sys.modules['samf_rev_codegen'] = _rc
    _rc_spec.loader.exec_module(_rc)
    _pin_lines = [f"// forward pin {k}: {FWD[k].relative_to(ROOT).as_posix()} sha256 {v}" for k, v in pins.items()]
    f32_chain_src = _rc.generate_chain_f32_rev(
        FWD["deep"].read_text(),
        FWD["shal"].read_text(),
        {"double_scalars": dd, "int_scalars": di},
        {"double_scalars": sd_, "int_scalars": si_},
        ACTIVE,
        INTS,
        _pin_lines,
    )
    f32_cnvc_src = _rc.generate_cnvc90_f32_rev(FWD["post"].read_text(), _pin_lines)
    f32_chain_src, f32_cnvc_src = engine_words(f32_chain_src), engine_words(f32_cnvc_src)
    meta = {
        "what": "TL/AD twin of woof.core.samf_ccpp.SamfGfsV17.chain and .cnvc90 (GFS v17 convection)",
        "generator": "tools/ad/samf_twin_gen.py",
        "forward_sha256": {FWD[k].relative_to(ROOT).as_posix(): v for k, v in pins.items()},
        "active": [{"name": n, "words": w} for n, w in ACTIVE],
        "ints": INTS,
        "cnvc90_inputs": ["rn", "prsi", "acv", "acvb", "acvt", "cv", "cvb", "cvt"],
        "cnvc90_outputs": ["acv", "acvb", "acvt", "cv", "cvb", "cvt"],
        "deep_scalars": {"double": dd, "int": di},
        "shal_scalars": {"double": sd_, "int": si_},
        "deep_locals": sd["locals"],
        "shal_locals": ss["locals"],
        "twin_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "cnvc90_twin_sha256": hashlib.sha256(cnvc_src.encode()).hexdigest(),
        "chain_f32_rev_sha256": hashlib.sha256(f32_chain_src.encode()).hexdigest(),
        "cnvc90_f32_rev_sha256": hashlib.sha256(f32_cnvc_src.encode()).hexdigest(),
    }
    return src, cnvc_src, f32_chain_src, f32_cnvc_src, engine_words(json.dumps(meta, indent=1, sort_keys=True) + "\n")


def main(argv):
    src, cnvc_src, f32_chain_src, f32_cnvc_src, meta = generate()
    cuh = OUT / "samf_chain_twin.cuh"
    cnvc = OUT / "samf_cnvc90_twin.cuh"
    f32_cuh = OUT / "samf_chain_f32_rev.cuh"
    f32_cnvc = OUT / "samf_cnvc90_f32_rev.cuh"
    man = OUT / "MANIFEST.json"
    if "--check" in argv:
        ok = (cuh.exists() and cnvc.exists() and f32_cuh.exists() and f32_cnvc.exists() and man.exists()
              and cuh.read_text() == src and cnvc.read_text() == cnvc_src
              and f32_cuh.read_text() == f32_chain_src and f32_cnvc.read_text() == f32_cnvc_src
              and man.read_text() == meta)
        print("samf twin: in step with the forward" if ok else
              "samf twin: OUT OF STEP with the forward kernels (rerun tools/ad/samf_twin_gen.py and re-prove)")
        return 0 if ok else 1
    OUT.mkdir(parents=True, exist_ok=True)
    cuh.write_text(src)
    cnvc.write_text(cnvc_src)
    f32_cuh.write_text(f32_chain_src)
    f32_cnvc.write_text(f32_cnvc_src)
    man.write_text(meta)
    print(f"wrote {cuh.relative_to(ROOT)} ({len(src.splitlines())} lines), "
          f"{cnvc.relative_to(ROOT)} ({len(cnvc_src.splitlines())} lines), "
          f"{f32_cuh.relative_to(ROOT)} ({len(f32_chain_src.splitlines())} lines), "
          f"{f32_cnvc.relative_to(ROOT)} ({len(f32_cnvc_src.splitlines())} lines), and {man.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
