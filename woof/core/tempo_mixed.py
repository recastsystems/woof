# SPDX-License-Identifier: Apache-2.0
"""RunConfig ``tempo_precision = "mixed"``: TEMPO in binary32 with binary64 where it is sensitive.

Experimental and opt-in, fast numerics only, both generations (v3.2.5 and
v3.0.3); it changes the forecast's values.  The default, ``"auto"``, runs the
column each generation runs today: v3.2.5 in binary32 (woof.core.tempo_fast)
and v3.0.3 in binary64 in fast numerics, both in binary64 in strict numerics.
The developer word ``WOOF_TEMPO_MIXED_PRECISION=1`` selects ``"mixed"`` when
the run named nothing; strict numerics ignores the word and refuses a run that
names ``"mixed"``.

A checked source transform of the same headers (no second copy of the
physics), so every fix in them (the closed depletion limiters and
sedimentation, cloud fallout booked as rain, the absent droplet-number and
graupel-volume arrays when their flags are off) is the mixed column's too:

* binary32 (``mp_real``): the packed column state, the work area and the
  tendencies, tiled 32 columns to a tile as in woof.core.tempo_fast; the
  lookup tables (read through ``__ldg`` with 32-bit indices); a constant-bank
  copy of the scalar parameters (``tempo_kf``); the process rates and the
  sedimentation substeps, with CUDA's binary32 ``__expf``, ``__logf``,
  ``__log10f`` and ``exp2f(y * __log2f(x))``;
* binary64 (``mp_acc``), with the card's binary64 maths and a binary64
  constant bank (``tempo_kd``): the saturation mixing ratios (``calc_rslf``,
  ``calc_rsif``), the condensation Newton balance (``cloud_condensation``),
  the snow moments (``snow_moments``), the incomplete gamma functions
  (``calc_gamma_series``, ``calc_gamma_cf``, ``calc_gamma_p``), Koop
  nucleation (``koop_nucleation``), the Berry-Reinhardt autoconversion
  difference in ``warm_rain``, the radar reflectivity (``reflectivity_10cm``),
  freezing rain (``freezing_rain``), and the surface precipitation totals the
  column accumulates (rain, ice, snow, graupel, hail, cloud fallout).

The depletion limiters and the sedimentation fluxes run in binary32, as in
the fast column, whose water closure was proven in binary32 too.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

#: Functions whose scalar arithmetic stays in ``mp_acc`` (binary64) while they read
#: and write the tiled ``mp_real`` (binary32) column arrays.  The process loops,
#: thermo_vars, the check-and-update passes and the sedimentation substeps stay
#: binary32; warm_rain's autoconversion difference and the sedimentation's surface
#: totals are promoted in place (_transform_functions_mixed).
GUARDRAIL_FUNCTIONS = frozenset((
    "calc_rslf",
    "calc_rsif",
    "calc_gamma_series",
    "calc_gamma_cf",
    "calc_gamma_p",
    "snow_moments",
    "koop_nucleation",
    "cloud_condensation",
    "reflectivity_10cm",
    "freezing_rain",
))


#: RunConfig ``tempo_precision`` values.
PRECISIONS = ("auto", "mixed")
#: The developer word that selects "mixed" for a run that names nothing.
WORD = "WOOF_TEMPO_MIXED_PRECISION"


def use_mixed(precision=None) -> bool:
    """True when this call runs the mixed column (see the module docstring)."""
    from woof.numerics import is_strict
    named = precision is not None and precision != "auto"
    if precision is None or precision == "auto":
        precision = "mixed" if os.environ.get(WORD, "0").strip() == "1" else "auto"
    if precision not in PRECISIONS:
        raise ValueError(f"tempo_precision must be one of {list(PRECISIONS)}, got {precision!r}: "
                         "another name would run a column nobody selected")
    if precision == "auto":
        return False
    if is_strict():
        if named:
            raise ValueError(
                "tempo_precision = 'mixed' is a fast-numerics option; strict numerics runs "
                "the binary64 TEMPO column the oracle proves")
        return False
    return True

_MATH_START = '#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n#include "../glibc_flt64.cuh"\n#endif\n'
_MATH_END = "#ifndef TEMPO_NZ_MAX"

_MATH_MIXED = r"""// Opt-in mixed-precision TEMPO (gpuwm.core.tempo_mixed, -DGPUWM_TEMPO_MIXED_PRECISION=1).
// Bulk slabs/tables/processes run in mp_real (float) with CUDA binary32 intrinsics;
// the sensitive routines (saturation, condensation, snow moments, gamma, nucleation, reflectivity,
// freezing rain) and the surface precipitation totals run in mp_acc (double).
using mp_real = float;
using mp_acc = double;

__device__ __noinline__ float tempo_pow_slow(float x, float y) { return powf(x, y); }
TEMPO_HD float tempo_exp(float x) { return __expf(x); }
TEMPO_HD float tempo_log(float x) { return __logf(x); }
TEMPO_HD float tempo_log10(float x) { return __log10f(x); }
TEMPO_HD float tempo_pow(float x, float y) {
  return x > 0.0f ? exp2f(y * __log2f(x)) : tempo_pow_slow(x, y);
}
// Hardware binary64 overloads for mp_acc guardrail blocks (not software glibc_flt64).
// Marked __noinline__ so libdevice FP64 routines never bloat tempo_columns' register file.
__device__ __noinline__ double tempo_exp(double x) { return exp(x); }
__device__ __noinline__ double tempo_log(double x) { return log(x); }
__device__ __noinline__ double tempo_log10(double x) { return log10(x); }
__device__ __noinline__ double tempo_pow(double x, double y) { return pow(x, y); }
template <class A, class B>
TEMPO_HD auto tempo_pow(A x, B y) -> decltype(x + y) {
  using T = decltype(x + y);
  return tempo_pow((T)x, (T)y);
}

#ifndef TEMPO_TILE
#define TEMPO_TILE 32
#endif
// A column array argument: element k lives s elements after element k-1.
template <class T> struct TSP {
  T* p; int s;
  TEMPO_HD TSP() : p(nullptr), s(1) {}
  TEMPO_HD TSP(decltype(nullptr)) : p(nullptr), s(1) {}
  TEMPO_HD TSP(T* q) : p(q), s(1) {}
  TEMPO_HD TSP(T* q, int st) : p(q), s(st) {}
  template <class U> TEMPO_HD TSP(const TSP<U>& o) : p(o.p), s(o.s) {}
  TEMPO_HD T& operator[](int k) const { return p[k * s]; }
  TEMPO_HD T& operator*() const { return *p; }
  TEMPO_HD explicit operator bool() const { return p != nullptr; }
  TEMPO_HD bool operator==(decltype(nullptr)) const { return p == nullptr; }
  TEMPO_HD bool operator!=(decltype(nullptr)) const { return p != nullptr; }
};
"""

_NZP_DEFINE = "#define TEMPO_NZP (TEMPO_NZ_MAX + 3)\n"

_TILE_TYPES = r"""// Warp-coalesced 32-column tile types (4-byte stride per lane).
#define TEMPO_LEVEL_BYTES (4 * TEMPO_TILE)
template <class T> struct TCol {
  alignas(16) unsigned char raw[TEMPO_NZP * TEMPO_LEVEL_BYTES];
  TEMPO_HD T& operator[](int k) { return *reinterpret_cast<T*>(raw + k * TEMPO_LEVEL_BYTES); }
  TEMPO_HD const T& operator[](int k) const {
    return *reinterpret_cast<const T*>(raw + k * TEMPO_LEVEL_BYTES);
  }
  TEMPO_HD operator TSP<T>() { return TSP<T>(&(*this)[0], TEMPO_LEVEL_BYTES / (int)sizeof(T)); }
  TEMPO_HD operator TSP<const T>() const {
    return TSP<const T>(&(*this)[0], TEMPO_LEVEL_BYTES / (int)sizeof(T));
  }
};
// Aligned coalesced mp_acc (double) scalar inside a 4-byte-strided tile view:
// splits 64-bit double into two 4-byte-aligned 32-lane arrays (lo[32], hi[32]).
struct TAccScalar;
struct TAccPtr {
  TAccScalar* p;
  TEMPO_HD TAccPtr() : p(nullptr) {}
  TEMPO_HD TAccPtr(decltype(nullptr)) : p(nullptr) {}
  TEMPO_HD TAccPtr(TAccScalar* q) : p(q) {}
  TEMPO_HD TAccScalar& operator*() const { return *p; }
  TEMPO_HD explicit operator bool() const { return p != nullptr; }
  TEMPO_HD bool operator==(decltype(nullptr)) const { return p == nullptr; }
  TEMPO_HD bool operator!=(decltype(nullptr)) const { return p != nullptr; }
};
struct TAccScalar {
  unsigned int lo[TEMPO_TILE];
  unsigned int hi[TEMPO_TILE];
  TEMPO_HD mp_acc load() const { return __hiloint2double((int)hi[0], (int)lo[0]); }
  TEMPO_HD void store(mp_acc v) {
    lo[0] = (unsigned int)__double2loint(v);
    hi[0] = (unsigned int)__double2hiint(v);
  }
  TEMPO_HD operator mp_acc() const { return load(); }
  TEMPO_HD TAccScalar& operator=(mp_acc v) { store(v); return *this; }
  TEMPO_HD TAccPtr operator&() { return TAccPtr(this); }
};
#define TEMPO_VIEW(type, tile, lane) \
  (*reinterpret_cast<type*>(reinterpret_cast<char*>(tile) + 4 * (lane)))
#define TEMPO_CVIEW(type, tile, lane) \
  (*reinterpret_cast<const type*>(reinterpret_cast<const char*>(tile) + 4 * (lane)))

"""

_BLOB_OLD = "#define TEMPO_TX_MEMBER(name, d1, d2, d3, d4, d5) double name[(d1) * (d2) * (d3) * (d4) * (d5)];"
_BLOB_NEW = "#define TEMPO_TX_MEMBER(name, d1, d2, d3, d4, d5) mp_real name[(d1) * (d2) * (d3) * (d4) * (d5)];"
_BLOB_END = "  TEMPO_FIELDS(TEMPO_TX_MEMBER)\n#undef TEMPO_TX_MEMBER\n};\n"

_ACCESSORS_OLD = """#define PS(name) (P.L->name[0])
#define PI(name) ((int)(P.L->name[0]))
#define PA1(name, i) (P.L->name[(long long)(i) - 1])
#define PA2(name, i, j) (P.L->name[((long long)(i) - 1) + TD1_##name * ((long long)(j) - 1)])
#define PA3(name, i, j, k) (P.L->name[((long long)(i) - 1) + TD1_##name * (((long long)(j) - 1) + \\
    TD2_##name * ((long long)(k) - 1))])
#define PA4(name, i, j, k, l) (P.L->name[((long long)(i) - 1) + TD1_##name * (((long long)(j) - 1) + \\
    TD2_##name * (((long long)(k) - 1) + TD3_##name * ((long long)(l) - 1)))])
#define PA5(name, i, j, k, l, m) (P.L->name[((long long)(i) - 1) + TD1_##name * (((long long)(j) - 1) + \\
    TD2_##name * (((long long)(k) - 1) + TD3_##name * (((long long)(l) - 1) + \\
    TD4_##name * ((long long)(m) - 1))))])"""

_ACCESSORS_NEW = """#define PS(name) (tempo_kf.name)
#define PSA(name) (tempo_kd.name)
#define PI(name) ((int)tempo_kf.name)
#define TEMPO_TI(i) ((int)(i) - 1)
#define TEMPO_TD(d, name) ((int)d##_##name)
#define PA1(name, i) (__ldg(&P.L->name[TEMPO_TI(i)]))
#define PA2(name, i, j) (__ldg(&P.L->name[TEMPO_TI(i) + TEMPO_TD(TD1, name) * TEMPO_TI(j)]))
#define PA3(name, i, j, k) (__ldg(&P.L->name[TEMPO_TI(i) + TEMPO_TD(TD1, name) * (TEMPO_TI(j) + \\
    TEMPO_TD(TD2, name) * TEMPO_TI(k))]))
#define PA4(name, i, j, k, l) (__ldg(&P.L->name[TEMPO_TI(i) + TEMPO_TD(TD1, name) * (TEMPO_TI(j) + \\
    TEMPO_TD(TD2, name) * (TEMPO_TI(k) + TEMPO_TD(TD3, name) * TEMPO_TI(l)))]))
#define PA5(name, i, j, k, l, m) (__ldg(&P.L->name[TEMPO_TI(i) + TEMPO_TD(TD1, name) * (TEMPO_TI(j) + \\
    TEMPO_TD(TD2, name) * (TEMPO_TI(k) + TEMPO_TD(TD3, name) * (TEMPO_TI(l) + \\
    TEMPO_TD(TD4, name) * TEMPO_TI(m))))]))"""

_HELPERS_START = "// Fortran intrinsic helpers"
_HELPERS_END = "// module_mp_tempo_utils (column-callable parts)"

_HELPERS_MIXED = r"""// Fortran intrinsic helpers (overloaded for mp_real and mp_acc)
// ---------------------------------------------------------------------------
TEMPO_HD float tmax(float a, float b) { return a > b ? a : b; }
TEMPO_HD double tmax(double a, double b) { return a > b ? a : b; }
template <class A, class B>
TEMPO_HD auto tmax(A a, B b) -> decltype(a + b) {
  using T = decltype(a + b);
  return tmax((T)a, (T)b);
}
TEMPO_HD float tmin(float a, float b) { return a < b ? a : b; }
TEMPO_HD double tmin(double a, double b) { return a < b ? a : b; }
template <class A, class B>
TEMPO_HD auto tmin(A a, B b) -> decltype(a + b) {
  using T = decltype(a + b);
  return tmin((T)a, (T)b);
}
template <class A, class B, class C>
TEMPO_HD auto tmax3(A a, B b, C c) -> decltype(a + b + c) { return tmax(tmax(a, b), c); }
template <class A, class B, class C>
TEMPO_HD auto tmin3(A a, B b, C c) -> decltype(a + b + c) { return tmin(tmin(a, b), c); }
TEMPO_HD float tempo_cap_scale(float scale, float rate, float floor_v) {
  return rate < floor_v ? tmin(scale, floor_v / rate) : scale;
}
TEMPO_HD double tempo_cap_scale(double scale, double rate, double floor_v) {
  return rate < floor_v ? tmin(scale, floor_v / rate) : scale;
}
template <class A, class B, class C>
TEMPO_HD auto tempo_cap_scale(A scale, B rate, C floor_v) -> decltype(scale + rate + floor_v) {
  using T = decltype(scale + rate + floor_v);
  return tempo_cap_scale((T)scale, (T)rate, (T)floor_v);
}
TEMPO_HD int imax(int a, int b) { return a > b ? a : b; }
TEMPO_HD int imin(int a, int b) { return a < b ? a : b; }
TEMPO_HD int tnint(float x) {
  float t = truncf(x);
  float f = x - t;
  if (f >= 0.5f) t += 1.0f;
  else if (f <= -0.5f) t -= 1.0f;
  return (int)t;
}
TEMPO_HD int tnint(double x) {
  double t = trunc(x);
  double f = x - t;
  if (f >= 0.5) t += 1.0;
  else if (f <= -0.5) t -= 1.0;
  return (int)t;
}
TEMPO_HD float tsign(float a, float b) { return copysignf(fabsf(a), b); }
TEMPO_HD double tsign(double a, double b) { return copysign(fabs(a), b); }
template <class A, class B>
TEMPO_HD auto tsign(A a, B b) -> decltype(a + b) {
  using T = decltype(a + b);
  return tsign((T)a, (T)b);
}
TEMPO_HD float tpowi(float x, int m) {
  unsigned int n = m < 0 ? (unsigned int)(-m) : (unsigned int)m;
  float y = (n % 2) ? x : 1.0f;
  while (n >>= 1) {
    x = x * x;
    if (n % 2) y = y * x;
  }
  return m < 0 ? 1.0f / y : y;
}
TEMPO_HD double tpowi(double x, int m) {
  unsigned int n = m < 0 ? (unsigned int)(-m) : (unsigned int)m;
  double y = (n % 2) ? x : 1.0;
  while (n >>= 1) {
    x = x * x;
    if (n % 2) y = y * x;
  }
  return m < 0 ? 1.0 / y : y;
}

// ---------------------------------------------------------------------------
"""

_TEND_OLD = """struct TempoTend {
#define TEMPO_TT_MEMBER(name) double name[TEMPO_NZP];
  TEMPO_TEND_FIELDS(TEMPO_TT_MEMBER)
#undef TEMPO_TT_MEMBER
};
"""
_TEND_NEW = """struct TempoTend {
#define TEMPO_TT_MEMBER(name) TCol<mp_real> name;
  TEMPO_TEND_FIELDS(TEMPO_TT_MEMBER)
#undef TEMPO_TT_MEMBER
};
"""

_WORK_HEAD = "struct TempoWork {\n"
_WORK_MEMBERS_325 = """#define TEMPO_WA_MEMBER(name) double name[TEMPO_NZP];
  TEMPO_WORK_ARRAYS(TEMPO_WA_MEMBER)
#undef TEMPO_WA_MEMBER
  bool l_qc[TEMPO_NZP], l_qi[TEMPO_NZP], l_qr[TEMPO_NZP], l_qs[TEMPO_NZP], l_qg[TEMPO_NZP],
      l_qh[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  TempoTend T;
  // ty_tempo_main_diags scalars
  double rain_precip, cloud_precip, ice_liquid_equiv_precip, snow_liquid_equiv_precip,
      graupel_liquid_equiv_precip, hail_liquid_equiv_precip, frozen_fraction, frz_rain_precip;
  int did_micro;  // 0 when tempo_main returned early (no hydrometeors, no supersaturation)
};
"""
_WORK_MEMBERS_303 = """#define TEMPO_WA_MEMBER(name) double name[TEMPO_NZP];
  TEMPO_WORK_ARRAYS(TEMPO_WA_MEMBER)
#undef TEMPO_WA_MEMBER
  bool l_qc[TEMPO_NZP], l_qi[TEMPO_NZP], l_qr[TEMPO_NZP], l_qs[TEMPO_NZP], l_qg[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  TempoTend T;
  // ty_tempo_main_diags scalars
  double rain_precip, cloud_precip, ice_liquid_equiv_precip, snow_liquid_equiv_precip,
      graupel_liquid_equiv_precip, frozen_fraction, frz_rain_precip;
  int did_micro;  // 0 when tempo_main returned early (no hydrometeors, no supersaturation)
};
"""

_FLAGS_325 = ("l_qc", "l_qi", "l_qr", "l_qs", "l_qg", "l_qh")
_FLAGS_303 = ("l_qc", "l_qi", "l_qr", "l_qs", "l_qg")
_SCALARS_325 = ("rain_precip", "cloud_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                "graupel_liquid_equiv_precip", "hail_liquid_equiv_precip", "frozen_fraction", "frz_rain_precip")
_SCALARS_303 = ("rain_precip", "cloud_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                "graupel_liquid_equiv_precip", "frozen_fraction", "frz_rain_precip")


def _make_work_new(flags, scalars) -> str:
    return "".join([
        "// A tile of TEMPO_TILE columns (mp_real slabs + aligned mp_acc surface accumulators).\n",
        "struct TempoWork {\n",
        "#define TEMPO_WA_MEMBER(name) TCol<mp_real> name;\n",
        "  TEMPO_WORK_ARRAYS(TEMPO_WA_MEMBER)\n",
        "#undef TEMPO_WA_MEMBER\n",
        *[f"  TCol<bool> {n};\n" for n in flags],
        "  TCol<int> idx_bg;\n",
        "  TempoTend T;\n",
        *[f"  TAccScalar {n};\n" for n in scalars],
        "  int did_micro; int did_micro_lanes[TEMPO_TILE - 1];\n",
        "};\n",
    ])


_ANY_OLD = """TEMPO_HD bool tempo_any(const bool* l, int nz) {
  for (int k = 1; k <= nz; ++k)
    if (l[k]) return true;
  return false;
}
"""
_ANY_NEW = """TEMPO_HD bool tempo_any(const bool* l, int nz) {
  bool a = false;  // gpuwm.core.tempo_mixed: branch-free (sm_120), same value
  for (int k = 1; k <= nz; ++k) a = a | l[k];
  return a;
}
"""

_FLOAT_LITERAL = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
_DOUBLE = re.compile(r"\bdouble\b")
_LINE_COMMENT = re.compile(r"//[^\n]*")
_POINTER = re.compile(r"\b(const\s+)?(double|bool|int)\s*\*\s*(\w+)")
_FUNC_DECL = re.compile(r"^(?:TEMPO_HDN\s+inline|TEMPO_HD)\s+[\w:*&<>\s]+?\b(\w+)\s*\(", re.M)
_PS_CALL = re.compile(r"\bPS\((\w+)\)")
_FIELDS_RE = re.compile(r"TX\((\w+),(\d+),(\d+),(\d+),(\d+),(\d+)\)")


def scalar_names_and_offsets(layout: list[tuple[str, int]]) -> tuple[list[str], list[int]]:
    """Names and flat word offsets of extent-1 blob fields in layout order."""
    names, offsets, off = [], [], 0
    for name, count in layout:
        if count == 1:
            names.append(name)
            offsets.append(off)
        off += count
    return names, offsets


def _matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("TEMPO mixed: unbalanced braces while partitioning guardrails")


def _matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("TEMPO mixed: unbalanced parens while partitioning guardrails")


def _narrow_to_mp_real(segment: str) -> str:
    """Convert binary64 locals/types/literals in a non-guardrail segment to mp_real (float)."""
    segment = _DOUBLE.sub("mp_real", segment)
    return _FLOAT_LITERAL.sub(lambda m: m.group(1) + "f", segment)


_NOINLINE_GUARDRAILS = frozenset((
    "calc_gamma_series",
    "calc_gamma_cf",
    "snow_moments",
    "koop_nucleation",
    "reflectivity_10cm",
))


def _replace_once(text: str, old: str, new: str, where: str, times: int = 1) -> str:
    """A checked edit: the anchor must occur exactly ``times`` times (header drift is refused by name)."""
    if text.count(old) != times:
        raise ValueError(f"TEMPO mixed: {where} anchor found {text.count(old)} times, "
                         f"expected {times} (header drift)")
    return text.replace(old, new)


def _promote_guardrail_function(name: str, sig: str, body: str) -> tuple[str, str]:
    """Keep internal arithmetic in mp_acc (double) while column arrays stay TSP<mp_real>."""
    sig_new = sig
    if name in _NOINLINE_GUARDRAILS:
        sig_new = sig_new.replace("TEMPO_HDN inline", "__device__ __noinline__", 1)
        sig_new = sig_new.replace("TEMPO_HD", "__device__ __noinline__", 1)
    if name in ("sedimentation", "semilagrangian_sedimentation"):
        sig_new = sig_new.replace("TSP<mp_real> precip", "TAccPtr precip")
    elif name == "freezing_rain":
        sig_new = sig_new.replace("TSP<mp_real> frz_rain", "TAccPtr frz_rain")
    # Convert remaining `double` in signature (non-TSP scalars, return types) -> mp_acc.
    sig_new = _DOUBLE.sub("mp_acc", sig_new)
    # In the body, keep literals as double, promote PS(...) -> PSA(...), double -> mp_acc.
    body_new = _PS_CALL.sub(r"PSA(\1)", body)
    body_new = _DOUBLE.sub("mp_acc", body_new)
    if name == "snow_moments":
        # 10^loga_ as exp(loga_ * ln 10) in binary64: one exp per moment in place of a pow.
        body_new = _replace_once(body_new, "tempo_pow(10.0, loga_)",
                                 "tempo_exp(loga_ * 2.30258509299404568402)", "snow_moments 10^loga_",
                                 times=4)
    return sig_new, body_new


def _transform_functions_mixed(text: str) -> str:
    """Partition functions into mp_acc guardrails vs mp_real bulk routines."""
    pieces: list[str] = []
    pos = 0
    for m in _FUNC_DECL.finditer(text):
        start = m.start()
        if start < pos:
            continue
        fname = m.group(1)
        lp = m.end() - 1
        rp = _matching_paren(text, lp)
        after = text[rp + 1:rp + 40].lstrip()
        if not after.startswith("{"):
            continue
        lb = text.index("{", rp)
        rb = _matching_brace(text, lb)
        # Non-function gap before this function: narrow to mp_real (struct defs etc. already handled)
        gap = text[pos:start]
        pieces.append(_narrow_to_mp_real(gap))
        sig = text[start:lb]
        body = text[lb:rb + 1]
        if fname in GUARDRAIL_FUNCTIONS:
            sig_t, body_t = _promote_guardrail_function(fname, sig, body)
            pieces.append(sig_t)
            pieces.append(body_t)
        else:
            sig_n = _narrow_to_mp_real(sig)
            body_n = _narrow_to_mp_real(body)
            if fname in ("sedimentation", "semilagrangian_sedimentation"):
                # Keep hot vertical substep loops in fast mp_real (float32), while
                # accumulating the surface precipitation in mp_acc (binary64) through TAccPtr.
                sig_n = sig_n.replace("TSP<mp_real> precip", "TAccPtr precip")
                if "inflow;" in body_n or "sl_net_flx[j]" in body_n:
                    pass
                elif fname == "sedimentation":
                    body_n = _replace_once(
                        body_n,
                        "*precip = *precip + sed_r[1] * C.global_dt * (1.0f / (mp_real)steps);",
                        "*precip = *precip + (mp_acc)sed_r[1] * (mp_acc)C.global_dt * (1.0 / (mp_acc)steps);",
                        "sedimentation surface total")
                else:
                    body_n = _replace_once(body_n, "*precip = *precip + qa[k] * dza[k];",
                                           "*precip = *precip + (mp_acc)qa[k] * (mp_acc)dza[k];",
                                           "semi-Lagrangian surface total")
                    body_n = _replace_once(body_n, "*precip = *precip + qqh * dza[k];",
                                           "*precip = *precip + (mp_acc)qqh * (mp_acc)dza[k];",
                                           "semi-Lagrangian surface total (qqh)")
            elif fname == "warm_rain":
                # Guard Berry-Reinhardt 6th-power difference against cancellation/negative-base NaN.
                body_n = _replace_once(
                    body_n,
                    "dc_b = tempo_pow((xdc * xdc * xdc * dc_g * dc_g * dc_g - xdc * xdc * xdc * xdc * xdc * xdc),\n"
                    "                   (1.0f / 6.0f));",
                    "dc_b = (mp_real)pow(tmax(0.0, (mp_acc)xdc * xdc * xdc * dc_g * dc_g * dc_g "
                    "- (mp_acc)xdc * xdc * xdc * xdc * xdc * xdc), (1.0 / 6.0));",
                    "warm_rain autoconversion difference",
                )
            pieces.append(sig_n)
            pieces.append(body_n)
        pos = rb + 1
    pieces.append(_narrow_to_mp_real(text[pos:]))
    return "".join(pieces)


def _tile_and_pointers(text: str, name: str) -> str:
    """Transform TempoTend / TempoWork / tempo_any / defer-zero / pointers to TSP<mp_real>."""
    if name == "tempo_common.cuh":
        if text.count(_TEND_OLD) != 1:
            raise ValueError("TEMPO mixed: TempoTend struct not found once")
        text = text.replace(_TEND_OLD, _TEND_NEW)
    if name == "tempo_column.cuh":
        if text.count(_ANY_OLD) != 1:
            raise ValueError("TEMPO mixed: tempo_any not found once")
        text = text.replace(_ANY_OLD, _ANY_NEW)
        if text.count(_WORK_HEAD) != 1:
            raise ValueError("TEMPO mixed: TempoWork struct not found once")
        if _WORK_MEMBERS_325 in text:
            wm, work_new = _WORK_MEMBERS_325, _make_work_new(_FLAGS_325, _SCALARS_325)
        elif _WORK_MEMBERS_303 in text:
            wm, work_new = _WORK_MEMBERS_303, _make_work_new(_FLAGS_303, _SCALARS_303)
        else:
            raise ValueError("TEMPO mixed: TempoWork members did not match v3.2.5 or v3.0.3")
        a = text.index(_WORK_HEAD)
        b = text.index(wm)
        arrays = text[a + len(_WORK_HEAD):b]
        if not arrays.startswith("#define TEMPO_WORK_ARRAYS(WA)"):
            raise ValueError("TEMPO mixed: TEMPO_WORK_ARRAYS does not open TempoWork")
        text = text[:a] + arrays + work_new + text[b + len(wm):]

    def _ptr_repl(m: re.Match) -> str:
        c = m.group(1) or ""
        t = "mp_real" if m.group(2) == "double" else m.group(2)
        return f"TSP<{c}{t}> {m.group(3)}"

    return _POINTER.sub(_ptr_repl, text)


def _mixed_header(text: str, name: str) -> str:
    """Apply the checked mixed-precision transform to one TEMPO header."""
    if re.search(r"\b__(?:d(?:add|mul|div|sub|sqrt)|fma)_rn\b|__double_as|__longlong_as",
                 _LINE_COMMENT.sub("", text)):
        if name != "tempo_common.cuh":
            raise ValueError(f"TEMPO mixed: {name} carries a binary64 intrinsic the transform cannot narrow")

    if name == "tempo_common.cuh":
        # 1. Replace glibc_flt64 math block with mixed-precision mp_real/mp_acc math
        if text.count(_MATH_START) != 1 or text.count(_MATH_END) != 1:
            raise ValueError("TEMPO mixed: tempo_common.cuh maths block not found once")
        a = text.index(_MATH_START)
        b = text.index(_MATH_END)
        text = text[:a] + _MATH_MIXED + text[b:]

        # 2. Insert TCol & TAccScalar tile types after TEMPO_NZP
        if text.count(_NZP_DEFINE) != 1:
            raise ValueError("TEMPO mixed: TEMPO_NZP not found once")
        text = text.replace(_NZP_DEFINE, _NZP_DEFINE + _TILE_TYPES, 1)

        # 3. Extract scalar names and inject __constant__ TempoScalarsF + TempoScalarsD
        fstart = text.index("#define TEMPO_FIELDS(TX)")
        fend = text.index("struct TempoBlob {", fstart)
        snames = [
            m.group(1)
            for m in _FIELDS_RE.finditer(text[fstart:fend].replace(" ", ""))
            if int(m.group(2)) * int(m.group(3)) * int(m.group(4)) * int(m.group(5)) * int(m.group(6)) == 1
        ]
        if not snames:
            raise ValueError("TEMPO mixed: no extent-1 scalar fields parsed from TEMPO_FIELDS")
        const_banks = (
            "\n// Mixed-precision constant banks: mp_real (tempo_kf) and mp_acc (tempo_kd).\n"
            "struct TempoScalarsF {\n" + "".join(f"  mp_real {n};\n" for n in snames) + "};\n"
            "struct TempoScalarsD {\n" + "".join(f"  mp_acc {n};\n" for n in snames) + "};\n"
            "__constant__ TempoScalarsF tempo_kf;\n"
            "__constant__ TempoScalarsD tempo_kd;\n"
        )
        if text.count(_BLOB_OLD) != 1 or text.count(_BLOB_END) != 1:
            raise ValueError("TEMPO mixed: TempoBlob anchors not found once")
        text = text.replace(_BLOB_OLD, _BLOB_NEW, 1)
        text = text.replace(_BLOB_END, _BLOB_END + const_banks, 1)

        # 4. Replace PS/PI/PA1..PA5 with constant-bank + __ldg 32-bit index accessors
        if text.count(_ACCESSORS_OLD) != 1:
            raise ValueError("TEMPO mixed: blob accessor macros not found once")
        text = text.replace(_ACCESSORS_OLD, _ACCESSORS_NEW, 1)

        # 5. Replace Fortran intrinsic helpers with overloaded mp_real/mp_acc helpers
        if text.count(_HELPERS_START) != 1 or text.count(_HELPERS_END) != 1:
            raise ValueError("TEMPO mixed: helper block markers not found once")
        ha = text.index(_HELPERS_START)
        hb = text.index(_HELPERS_END)
        # Transform only the part AFTER _HELPERS_END (the utils functions) + TempoTend/TempoCtx before it
        head = text[:ha]
        tail = text[hb:]
        head = _tile_and_pointers(head, name)
        # Narrow TempoCtx's double dt fields to float (mp_real) so non-guardrail functions don't promote
        # (guardrail functions promote C.global_dt to mp_acc cleanly).
        head = head.replace("  double global_dt;\n  double global_inverse_dt;",
                            "  mp_real global_dt;\n  mp_real global_inverse_dt;")
        tail = _tile_and_pointers(tail, "__tail__")
        tail = _transform_functions_mixed(tail)
        return head + _HELPERS_MIXED + tail

    text = _tile_and_pointers(text, name)
    return _transform_functions_mixed(text)


#: The mixed module's runtime kernels: the entry points of tempo_runtime._KERNEL
#: (woof.core.tempo_fast.ENTRY_POINTS, same names and arguments) over the tiled
#: binary32 column state and work area.  As in the other two kernels, an array
#: whose flag is off (aerosol-aware: nc, nwfa, nifa; hail-aware: ng, qb) is passed
#: absent, as TEMPO's own driver leaves it.
KERNEL = r"""
#include "tempo_column.cuh"
#include "tempo_cloud_ml.cuh"
#include "../glibc_flt32.cuh"
#define NFLD 17
struct ColTile { TCol<mp_real> f[NFLD]; };
#define TEMPO_COL(s, j, l) (s).f[j]

template <typename T>
__device__ void pack_impl(const T* const* fields, int nz, int ncol_total, int col0, int ncol,
                          ColTile* S) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  long long g = col0 + c;
  ColTile& s = TEMPO_VIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
  for (int j = 0; j < NFLD; ++j) {
    const T* a = fields[j];
    s.f[j][0] = 0.0f;
    for (int k = 1; k <= nz; ++k) s.f[j][k] = (mp_real)a[(long long)(k - 1) * ncol_total + g];
    for (int k = nz + 1; k < TEMPO_NZP; ++k) s.f[j][k] = 0.0f;
  }
}
template <typename T>
__device__ void unpack_impl(T* const* fields, const int* which, int nwhich, int nz,
                            int ncol_total, int col0, int ncol, const ColTile* S,
                            const TempoWork* WT, double* sfc, double* coldiag) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  long long g = col0 + c;
  const ColTile& s = TEMPO_CVIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
  const TempoWork& w = TEMPO_CVIEW(TempoWork, &WT[c / TEMPO_TILE], c % TEMPO_TILE);
  for (int m = 0; m < nwhich; ++m) {
    T* a = fields[m];
    int j = which[m];
    for (int k = 1; k <= nz; ++k) a[(long long)(k - 1) * ncol_total + g] = (T)s.f[j][k];
  }
  mp_real mh = w.max_hail_diameter[1];
  for (int k = 2; k <= nz; ++k) mh = w.max_hail_diameter[k] > mh ? w.max_hail_diameter[k] : mh;
  // The surface totals are binary64 (TAccScalar) in the work area and leave it unrounded.
  double v[8] = {(double)w.rain_precip, (double)w.ice_liquid_equiv_precip,
                 (double)w.snow_liquid_equiv_precip, (double)w.graupel_liquid_equiv_precip,
                 (double)w.frz_rain_precip, (double)w.frozen_fraction,
                 (double)w.max_hail_diameter[1], (double)mh};
  for (int m = 0; m < 8; ++m) sfc[(long long)m * ncol_total + g] = v[m];
  long long plane = (long long)nz * ncol_total;
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * ncol_total + g;
    coldiag[o] = (double)w.refl10cm[k];
    coldiag[plane + o] = (double)w.re_cloud[k];
    coldiag[2 * plane + o] = (double)w.re_ice[k];
    coldiag[3 * plane + o] = (double)w.re_snow[k];
  }
}
extern "C" __global__ void tempo_pack_f32(const float* const* f, int nz, int nt, int c0, int n, ColTile* S) { pack_impl<float>(f, nz, nt, c0, n, S); }
extern "C" __global__ void tempo_pack_f64(const double* const* f, int nz, int nt, int c0, int n, ColTile* S) { pack_impl<double>(f, nz, nt, c0, n, S); }
extern "C" __global__ void tempo_unpack_f32(float* const* f, const int* wh, int nw, int nz, int nt, int c0, int n, const ColTile* S, const TempoWork* W, double* sfc, double* cd) { unpack_impl<float>(f, wh, nw, nz, nt, c0, n, S, W, sfc, cd); }
extern "C" __global__ void tempo_unpack_f64(double* const* f, const int* wh, int nw, int nz, int nt, int c0, int n, const ColTile* S, const TempoWork* W, double* sfc, double* cd) { unpack_impl<double>(f, wh, nw, nz, nt, c0, n, S, W, sfc, cd); }

// Host float32 theta/Exner and m3/kg volume -> TEMPO temperature and L/kg in the column.
// The surface aerosol emission is added in binary64 and rounded once.
extern "C" __global__ void tempo_pack_adapter(const float* const* f, const float* pii,
        const float* emission, double dt, int nz, int nt, int c0, int n, ColTile* S) {
  pack_impl<float>(f, nz, nt, c0, n, S);
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  ColTile& s = TEMPO_VIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + c0 + c;
    s.f[0][k] *= pii[o];
    s.f[16][k] *= 1000.0f;
  }
  if (emission) s.f[13][1] = (mp_real)((double)s.f[13][1] + (double)emission[c0 + c] * dt);
}
extern "C" __global__ void tempo_unpack_adapter(float* const* f, const int* wh, int nw,
        const float* pii, const float* emission, double dt,
        int nz, int nt, int c0, int n, ColTile* S, const TempoWork* W,
        double* sfc, double* cd) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  ColTile& s = TEMPO_VIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
  // tempo_aerosol_surface_emissions after tempo_run, before float32 storage.
  if (emission) s.f[13][1] = (mp_real)((double)s.f[13][1] + (double)emission[c0 + c] * dt);
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + c0 + c;
    s.f[0][k] /= pii[o];
    s.f[16][k] *= 1.0e-3f;
  }
  unpack_impl<float>(f, wh, nw, nz, nt, c0, n, S, W, sfc, cd);
}
extern "C" __global__ void tempo_adapter_exner(const float* p, float* pii, int n,
                                               float p0, float rcp) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pii[i] = gfk_pow(__fdiv_rn(p[i], p0), rcp);
}

extern "C" __global__ void tempo_columns(const mp_real* blob, TempoCtx C, int ncol, int nz,
                                         int first_global_col, ColTile* S, TempoWork* WT,
                                         const float* qc_bl, const float* fraction_bl, int nt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ncol) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  TempoCtx c = C;
#if TEMPO_GEN < 325
  if (first_global_col + i != 0) c.first_call_main = 0;  // Fortran SAVE flag: first column only
#endif
  ColTile& s = TEMPO_VIEW(ColTile, &S[i / TEMPO_TILE], i % TEMPO_TILE);
  TempoWork& W = TEMPO_VIEW(TempoWork, &WT[i / TEMPO_TILE], i % TEMPO_TILE);
  tempo_main_column(P, c, nz, W, TEMPO_COL(s, 4, l), TEMPO_COL(s, 5, l), TEMPO_COL(s, 7, l),
                    TEMPO_COL(s, 6, l), TEMPO_COL(s, 8, l), TEMPO_COL(s, 9, l),
                    c.hailaware_flag ? TSP<mp_real>(TEMPO_COL(s, 16, l)) : TSP<mp_real>(nullptr),
                    TEMPO_COL(s, 10, l), TEMPO_COL(s, 11, l),
                    c.aerosolaware_flag ? TSP<mp_real>(TEMPO_COL(s, 12, l)) : TSP<mp_real>(nullptr),
                    c.hailaware_flag ? TSP<mp_real>(TEMPO_COL(s, 15, l)) : TSP<mp_real>(nullptr),
                    c.aerosolaware_flag ? TSP<mp_real>(TEMPO_COL(s, 13, l)) : TSP<mp_real>(nullptr),
                    c.aerosolaware_flag ? TSP<mp_real>(TEMPO_COL(s, 14, l)) : TSP<mp_real>(nullptr),
                    TEMPO_COL(s, 0, l), TEMPO_COL(s, 1, l), TEMPO_COL(s, 2, l), TEMPO_COL(s, 3, l));
  if (qc_bl && fraction_bl)
    tempo_subgrid_cloud_radii(P, c, nz, W, TEMPO_COL(s, 5, l), TEMPO_COL(s, 6, l), TEMPO_COL(s, 7, l),
                             TEMPO_COL(s, 8, l), TEMPO_COL(s, 12, l), TEMPO_COL(s, 2, l),
                             qc_bl, fraction_bl, nt, first_global_col + i);
}
// Initial-state radar diagnosis (tempo_runtime._KERNEL's, over the tiles).
extern "C" __global__ void tempo_initial_refl(const mp_real* blob, TempoCtx C,
    int n, int nz, int c0, int nt, ColTile* S, TempoWork* work, float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  ColTile& s = TEMPO_VIEW(ColTile, &S[i / TEMPO_TILE], i % TEMPO_TILE);
  TempoWork& W = TEMPO_VIEW(TempoWork, &work[i / TEMPO_TILE], i % TEMPO_TILE);
  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = s.f[0][k];
    W.qv[k] = tmax(PS(min_qv), s.f[4][k]);
    W.pres[k] = s.f[1][k];
    W.rho[k] = PS(roverrv) * W.pres[k] /
      (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    W.refl10cm[k] = -35.0f;
  }
  rain_check_and_update(P, C, nz, W.rho, W.l_qr, TEMPO_COL(s, 6, l), TEMPO_COL(s, 11, l),
    W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, TEMPO_COL(s, 8, l), W.rs, W.qsten);
  mp_acc sq = 0.0, sn = 0.0, sb = 0.0;
  for (int k = 1; k <= nz; ++k) {
    sq += s.f[9][k]; sn += s.f[15][k]; sb += s.f[16][k];
    if (W.l_qs[k]) {
      mp_acc tc = tmin(-0.1, (mp_acc)W.temp[k] - PSA(t0));
      snow_moments(P, W.rs[k], tc, &W.smob[k], &W.smoc[k], nullptr,
        nullptr, nullptr, &W.smo2[k], nullptr, nullptr, nullptr, &W.smoz[k]);
    }
  }
  if (sq > PSA(r1) && sn < PSA(eps) && sb < PSA(eps))
    graupel_init(P, nz, W.rho, TEMPO_COL(s, 9, l), TEMPO_COL(s, 15, l), TEMPO_COL(s, 16, l));
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, TEMPO_COL(s, 9, l), TEMPO_COL(s, 15, l),
    TEMPO_COL(s, 16, l), W.rg, W.ng, W.rb, W.idx_bg, W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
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
    out[(long long)(k - 1) * nt + c0 + i] = (float)W.refl10cm[k];
}
// Bytes per column (a tile holds TEMPO_TILE columns; the host rounds to whole tiles).
extern "C" __global__ void tempo_sizes(long long* out) {
  out[0] = (sizeof(TempoWork) + TEMPO_TILE - 1) / TEMPO_TILE;
  out[1] = (sizeof(ColTile) + TEMPO_TILE - 1) / TEMPO_TILE;
  out[2] = sizeof(TempoCtx);
  out[3] = TEMPO_NZ_MAX;
}
// NOAA MPAS mpas_atmphys_init_tempo.F, as tempo_runtime._KERNEL; the bounds from the binary64 bank.
extern "C" __global__ void tempo_mpas_emission_init(const mp_real* blob,
    const float* nwfa, const double* depth, const double* area, float* emission, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double dz = depth[i] > 9.0 ? depth[i] : 9.0;
  double e = (double)nwfa[i];
  e = e < PSA(aero_max) ? e : PSA(aero_max);
  e = e > PSA(nwfa_default) ? e : PSA(nwfa_default);
  emission[i] = (float)(e * 0.000196 * (5.0 / dz) * (area[i] / 9.0e6));
}
"""


def kernel_source(directory: Path, snow_moments: str = "upstream") -> str:
    """Expand :data:`KERNEL` with every TEMPO header transformed to mixed precision."""
    from woof.core.tempo_runtime import _QUOTED_INCLUDE

    directory = directory.resolve()
    seen: set[Path] = set()

    def expand(source: str, base: Path) -> str:
        def one(match: re.Match) -> str:
            path = (base / match.group(1)).resolve()
            if path in seen:
                return ""
            seen.add(path)
            text = path.read_text(encoding="utf-8")
            if path.parent == directory:
                if path.name == "tempo_common.cuh" and snow_moments == "mass":
                    from woof.core.tempo_fast import corrected_snow_moments
                    text = corrected_snow_moments(text)
                from woof.core.tempo_fast import taken_whole
                text = _mixed_header(taken_whole(text, path.name), path.name)
            return expand(text, path.parent)
        return _QUOTED_INCLUDE.sub(one, source)

    from woof.core.pass_bound import bounded
    return bounded(expand(KERNEL, directory))


def upload_constant_banks(module, blob_f64, layout: list[tuple[str, int]]) -> None:
    """Populate __constant__ tempo_kf (float32) and tempo_kd (float64) once at init."""
    import cupy as cp
    import numpy as np

    _, offsets = scalar_names_and_offsets(layout)
    arr_f64 = np.ascontiguousarray(np.asarray(blob_f64, dtype=np.float64)[offsets], dtype=np.float64)
    arr_f32 = np.ascontiguousarray(arr_f64.astype(np.float32), dtype=np.float32)

    sym_f = module.get_global("tempo_kf")
    sym_d = module.get_global("tempo_kd")
    d_f = cp.asarray(arr_f32)
    d_d = cp.asarray(arr_f64)
    ptr_f = int(getattr(sym_f, "ptr", sym_f))
    ptr_d = int(getattr(sym_d, "ptr", sym_d))
    cp.cuda.runtime.memcpy(ptr_f, d_f.data.ptr, d_f.nbytes, cp.cuda.runtime.memcpyDeviceToDevice)
    cp.cuda.runtime.memcpy(ptr_d, d_d.data.ptr, d_d.nbytes, cp.cuda.runtime.memcpyDeviceToDevice)
