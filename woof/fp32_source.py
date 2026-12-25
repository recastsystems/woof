"""CUDA source in binary32: what a fast-numerics run compiles in place of a unit's binary64 words.

Strict numerics exists to match WRF, so it keeps the binary64 kernels byte for byte.  A default run has no
use for them: on cards of compute capability 12.0 a binary64 instruction runs at 1/64 of the binary32 rate.
:func:`rewrite` turns one composed CUDA source into its binary32 form, at the last step before NVRTC sees it
(:mod:`woof.core.fp32` decides when), so every route that compiles a kernel is covered and no ``.cu`` file
changes on disk.

What the rewrite does, in order:

1. The software libm bodies that emulate glibc in binary64 (``gfk_*``, ``glibc_*``, ``mynn_glibc_*``,
   ``msf_*``, ``r_*``, ``rlw_*``, ``rsw_*``, ``rrtmgp_*``, ``p3_native_*``, ``thompson_aa_*``, ``plm_*`` ...) are
   replaced by CUDA's binary32 libm.  They could not simply be retyped: their bit tricks (a 2^52 shift to round
   an exponent, a table of high and low words) only work in binary64.
2. ``double`` becomes ``float``, binary64 intrinsics their binary32 twins, unsuffixed literals get an ``f``
   (an unsuffixed literal promotes the whole expression to binary64), and ``pow(x, 2)`` and its like call the
   binary32 function by name (C++ promotes a mixed float and int call to binary64).
3. A kernel's own binary64 parameters keep their 8 bytes, because the caller passes them: they become
   ``gpuwm_w64``, a binary64 word held as an integer that converts to and from binary32 with integer
   instructions.  Structs passed to a kernel and device globals the host fills are kept the same way.

A literal below the smallest normal binary32 number (a floor such as ``1.0e-300``) becomes that number, and one
above the largest binary32 number becomes that number; :func:`rewrite_report` lists them.
"""
from __future__ import annotations

import re
import struct

#: Marks a source this module wrote, so it is not rewritten twice and tests can find it.
MARKER = "// gpuwm: binary32 form (gpuwm.core.fp32_source)\n"     # (WOOF) gpuwm's words: the ready-made kernels are found by a sum of the whole text

FLT_MIN = 1.1754943508222875e-38
FLT_MAX = 3.4028234663852886e38

PRELUDE = MARKER + r"""
#ifndef GPUWM_W64_DEFINED
#define GPUWM_W64_DEFINED 1
// A binary64 word the host passes, held as its bits; its value is read and written in binary32.
struct gpuwm_w64 {
    unsigned long long bits;
    gpuwm_w64() = default;
    __host__ __device__ explicit gpuwm_w64(float f) : bits(widen(f)) {}
    __host__ __device__ static float narrow(unsigned long long b) {
        unsigned int s = (unsigned int)(b >> 32) & 0x80000000u;
        int e = (int)((b >> 52) & 0x7ffu);
        unsigned long long m = b & 0xfffffffffffffULL;
        union { unsigned int u; float f; } r;
        if (e == 0x7ff) { r.u = s | 0x7f800000u | (m ? 0x400000u : 0u); return r.f; }
        int x = e - 1023 + 127;
        if (x >= 255) { r.u = s | 0x7f800000u; return r.f; }
        if (x <= 0) {
            if (x < -24) { r.u = s; return r.f; }
            m |= (e ? 0x10000000000000ULL : 0ULL);
            int shift = 30 - x + (e ? 0 : 1);
            unsigned long long q = m >> shift, rem = m & ((1ULL << shift) - 1ULL), half = 1ULL << (shift - 1);
            if (rem > half || (rem == half && (q & 1ULL))) q++;
            r.u = s | (unsigned int)q; return r.f;
        }
        unsigned int q = (unsigned int)(m >> 29); unsigned int rem = (unsigned int)(m & 0x1fffffffULL);
        q += ((unsigned int)x << 23);
        if (rem > 0x10000000u || (rem == 0x10000000u && (q & 1u))) q++;
        r.u = s | q; return r.f;
    }
    __host__ __device__ static unsigned long long widen(float f) {
        union { float f; unsigned int u; } r; r.f = f;
        unsigned long long s = (unsigned long long)(r.u & 0x80000000u) << 32;
        int e = (int)((r.u >> 23) & 0xffu); unsigned int m = r.u & 0x7fffffu;
        if (e == 255) return s | 0x7ff0000000000000ULL | ((unsigned long long)m << 29);
        if (e == 0) {
            if (m == 0) return s;
            e = 1; while (!(m & 0x800000u)) { m <<= 1; e--; } m &= 0x7fffffu;
        }
        return s | ((unsigned long long)(e - 127 + 1023) << 52) | ((unsigned long long)m << 29);
    }
    __host__ __device__ operator float() const { return narrow(bits); }
    __host__ __device__ gpuwm_w64& operator=(float f) { bits = widen(f); return *this; }
    __host__ __device__ gpuwm_w64& operator+=(float f) { return *this = narrow(bits) + f; }
    __host__ __device__ gpuwm_w64& operator-=(float f) { return *this = narrow(bits) - f; }
    __host__ __device__ gpuwm_w64& operator*=(float f) { return *this = narrow(bits) * f; }
    __host__ __device__ gpuwm_w64& operator/=(float f) { return *this = narrow(bits) / f; }
};
__device__ __forceinline__ void gpuwm_store_bits(gpuwm_w64* p, unsigned long long b) { p->bits = b; }
__device__ __forceinline__ void gpuwm_store_bits(float* p, unsigned long long b) { *p = gpuwm_w64::narrow(b); }
__device__ __forceinline__ float atomicAdd(gpuwm_w64* p, float v) {
    unsigned long long seen = p->bits, was;
    do { was = seen; seen = atomicCAS(&p->bits, was, gpuwm_w64::widen(gpuwm_w64::narrow(was) + v)); } while (seen != was);
    return gpuwm_w64::narrow(was);
}
#endif

#ifndef GPUWM_TRIG32_DEFINED
#define GPUWM_TRIG32_DEFINED 1
// sinf and cosf reduce an angle beyond 105615 radians in binary64; these keep the binary32 reduction for every angle.
// Same three-part reduction and polynomials as CUDA's own path below that angle.
__device__ __forceinline__ float gpuwm_trig_reduce(float a, int *q) {
    float j = rintf(a * 0.636619747f); *q = (int)j;
    float t = fmaf(j, -1.57079601e+00f, a); t = fmaf(j, -3.13916473e-07f, t); return fmaf(j, -5.39030253e-15f, t);
}
__device__ __forceinline__ float gpuwm_trig_eval(float x, int i) {
    float s = x * x, r;
    if (i & 1) { r = fmaf(2.44331571e-5f, s, -1.38873162e-3f); r = fmaf(r, s, 4.16666456e-2f); r = fmaf(r, s, -0.5f); r = fmaf(r, s, 1.0f); }
    else { r = fmaf(-1.95152959e-4f, s, 8.33216087e-3f); r = fmaf(r, s, -1.66666546e-1f); r = fmaf(r, s * x, x); }
    return (i & 2) ? -r : r;
}
__device__ __forceinline__ float gpuwm_sinf(float a) { int q; float t = gpuwm_trig_reduce(a, &q); return gpuwm_trig_eval(t, q); }
__device__ __forceinline__ float gpuwm_cosf(float a) { int q; float t = gpuwm_trig_reduce(a, &q); return gpuwm_trig_eval(t, q + 1); }
__device__ __forceinline__ float gpuwm_tanf(float a) { int q; float t = gpuwm_trig_reduce(a, &q); return gpuwm_trig_eval(t, q) / gpuwm_trig_eval(t, q + 1); }
__device__ __forceinline__ void gpuwm_sincosf(float a, float *s, float *c) { int q; float t = gpuwm_trig_reduce(a, &q); *s = gpuwm_trig_eval(t, q); *c = gpuwm_trig_eval(t, q + 1); }
#endif
"""

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

#: Base libm name -> (CUDA binary32 function, number of arguments).
_LIBM = {
    "exp": ("expf", 1), "exp2": ("exp2f", 1), "exp10": ("exp10f", 1), "expm1": ("expm1f", 1),
    "log": ("logf", 1), "log2": ("log2f", 1), "log10": ("log10f", 1), "log1p": ("log1pf", 1),
    "pow": ("powf", 2), "sqrt": ("sqrtf", 1), "cbrt": ("cbrtf", 1), "sin": ("gpuwm_sinf", 1), "cos": ("gpuwm_cosf", 1),
    "tan": ("gpuwm_tanf", 1), "asin": ("asinf", 1), "acos": ("acosf", 1), "atan": ("atanf", 1), "atan2": ("atan2f", 2),
    "sinh": ("sinhf", 1), "cosh": ("coshf", 1), "tanh": ("tanhf", 1), "hypot": ("hypotf", 2),
    "tgamma": ("tgammaf", 1), "lgamma": ("lgammaf", 1), "erf": ("erff", 1), "erfc": ("erfcf", 1),
    "abs": ("fabsf", 1), "fabs": ("fabsf", 1),
}

#: Prefixes of the software libm families.  A function named ``<prefix><base>[f][suffix]`` whose body holds
#: binary64 is that family's emulation of ``base``.
_SHIM_PREFIXES = (
    "gfk_", "glibc_", "mynn_glibc_", "msf_", "nmp_sfc2_", "nmp_", "noahmp_native_", "noah_", "r_", "SL_",
    "thompson_aa_", "rrtmgp_", "rlw_", "rsw_", "p3_native_", "plm_", "uw_", "sm_", "gd_", "g4_cr_", "g4_",
    "owp_", "wrf471_", "nssl1_", "nssl2_", "tempo_device_", "sfire_", "tc_", "mo_", "temf_", "u_", "ubm_",
    "gt_", "vp_glibc_", "wrf_", "ma_", "g64_", "tr_", "mav_", "farms_", "gfl_", "gf_wrf_", "gf_", "ish_", "keps_", "lake_", "wcr_",
    "hz_", "ntu_", "")
_SHIM_SUFFIXES = ("", "f", "d", "_fma", "f_fma", "_d", "_pos", "f_pos", "f_positive", "_core_float", "f239")
_SHIM_NAME = {}
for _prefix in _SHIM_PREFIXES:
    for _base, _target in _LIBM.items():
        for _suffix in _SHIM_SUFFIXES:
            _name = f"{_prefix}{_base}{_suffix}"
            if _prefix or _suffix:
                _SHIM_NAME.setdefault(_name, (*_target,))
#: Helpers of the same families whose binary32 form is one operator.
_SHIM_NAME.update({"plm_negd": ("-", 1), "gt_abs": ("fabsf", 1), "tc_abs": ("fabsf", 1)})
_SHIM_NAME.update({"ish_log64": ("logf", 1)})
#: Helpers that do one binary64 operation and only guard which NaN payload comes out.
_OPERATOR = {"real_add": "+", "real_sub": "-", "real_mul": "*", "real_div": "/",
             "real_fadd": "+", "real_fsub": "-", "real_fmul": "*", "real_fdiv": "/"}
_SHIM_NAME.update({"real_quiet64": ("(float)", 1), "real_double": ("(float)", 1), "real_widen_word": ("(float)", 1)})
_SHIM_NAME.update({name: (op, 2) for name, op in _OPERATOR.items()})
# the narrowing helpers: binary64 to binary32 under round-to-nearest
_NARROW = re.compile(r"^(?:\w+_)?(?:d2f(?:_rn)?|narrow|real_float|d2f_rn)$")

#: Binary64 device intrinsics and functions -> binary32.
_INTRINSICS = {
    "__dadd_rn": "__fadd_rn", "__dsub_rn": "__fsub_rn", "__dmul_rn": "__fmul_rn", "__ddiv_rn": "__fdiv_rn",
    "__dadd_rz": "__fadd_rz", "__dsub_rz": "__fsub_rz", "__dmul_rz": "__fmul_rz", "__ddiv_rz": "__fdiv_rz",
    "__dadd_ru": "__fadd_ru", "__dsub_ru": "__fsub_ru", "__dmul_ru": "__fmul_ru", "__ddiv_ru": "__fdiv_ru",
    "__dadd_rd": "__fadd_rd", "__dsub_rd": "__fsub_rd", "__dmul_rd": "__fmul_rd", "__ddiv_rd": "__fdiv_rd",
    "__dsqrt_rn": "__fsqrt_rn", "__dsqrt_rz": "__fsqrt_rz", "__drcp_rn": "__frcp_rn", "__drcp_rz": "__frcp_rz",
    "__fma_rn": "__fmaf_rn", "__fma_rz": "__fmaf_rz", "__fma_ru": "__fmaf_ru", "__fma_rd": "__fmaf_rd",
    "__double2float_rn": "(float)", "__double2float_rz": "(float)", "__double2float_ru": "(float)",
    "__double2float_rd": "(float)",
    "__double2int_rn": "__float2int_rn", "__double2int_rz": "__float2int_rz", "__double2int_ru": "__float2int_ru",
    "__double2int_rd": "__float2int_rd", "__double2uint_rn": "__float2uint_rn", "__double2uint_rz": "__float2uint_rz",
    "__double2ll_rn": "__float2ll_rn", "__double2ll_rz": "__float2ll_rz", "__double2ull_rn": "__float2ull_rn",
    "__double2ull_rz": "__float2ull_rz",
    "__int2double_rn": "__int2float_rn", "__uint2double_rn": "__uint2float_rn", "__ll2double_rn": "__ll2float_rn",
    "__ull2double_rn": "__ull2float_rn",
    "DBL_EPSILON": "FLT_EPSILON", "DBL_MIN": "FLT_MIN", "DBL_MAX": "FLT_MAX", "HUGE_VAL": "HUGE_VALF",
    "double2": "float2", "double3": "float3", "double4": "float4", "make_double2": "make_float2",
    "make_double3": "make_float3", "make_double4": "make_float4", "double_t": "float_t",
    # correctly rounded or extended binary64 forms with a binary32 twin
    "fma": "fmaf", "rint": "rintf", "nearbyint": "nearbyintf", "round": "roundf", "trunc": "truncf",
    "floor": "floorf", "ceil": "ceilf", "fmod": "fmodf", "remainder": "remainderf", "copysign": "copysignf",
    "fmax": "fmaxf", "fmin": "fminf", "fdim": "fdimf", "ldexp": "ldexpf", "scalbn": "scalbnf", "frexp": "frexpf",
    "modf": "modff", "rsqrt": "rsqrtf", "rcbrt": "rcbrtf", "erfcinv": "erfcinvf", "erfinv": "erfinvf",
    "sinpi": "sinpif", "cospi": "cospif", "logb": "logbf", "ilogb": "ilogbf", "nextafter": "nextafterf",
}
for _base, (_f, _n) in _LIBM.items():
    if _base != "abs":
        _INTRINSICS.setdefault(_base, _f)

_INTRINSICS.update({"sinf": "gpuwm_sinf", "cosf": "gpuwm_cosf", "tanf": "gpuwm_tanf", "sincosf": "gpuwm_sincosf",
                    "sincos": "gpuwm_sincosf"})

#: Math macro constants <math.h> defines in binary64.
_MATH_CONSTANTS = {
    "M_E": "2.7182818284590452f", "M_LOG2E": "1.4426950408889634f", "M_LOG10E": "0.43429448190325183f",
    "M_LN2": "0.69314718055994531f", "M_LN10": "2.3025850929940457f", "M_PI": "3.1415926535897932f",
    "M_PI_2": "1.5707963267948966f", "M_PI_4": "0.78539816339744831f", "M_1_PI": "0.31830988618379067f",
    "M_2_PI": "0.63661977236758134f", "M_2_SQRTPI": "1.1283791670955126f", "M_SQRT2": "1.4142135623730950f",
    "M_SQRT1_2": "0.70710678118654752f",
}

#: Functions a call is renamed for only when followed by "(" (they are also common local names).
_CALL_ONLY = frozenset(_LIBM) | {"fma", "rint", "nearbyint", "round", "trunc", "floor", "ceil", "fmod", "remainder",
                                 "copysign", "fmax", "fmin", "fdim", "ldexp", "scalbn", "frexp", "modf", "rsqrt",
                                 "rcbrt", "erfcinv", "erfinv", "sinpi", "cospi", "logb", "ilogb", "nextafter"}
_CALL_ONLY = (_CALL_ONLY | {"sinf", "cosf", "tanf", "sincosf", "sincos"}) - {"abs"}

#: Bit-level binary64 access: a function still holding one after the rewrite cannot be right in binary32.
_TRICKS = re.compile(
    r"\b(?:__double_as_longlong|__longlong_as_double|__double2hiint|__double2loint|__hiloint2double|__hi_word"
    r"|__lo_word|__double_as_\w+|asuint64|asdouble)\b|0x1\.8p\+?5\d|\"[=+&]*d\"\s*\(")

#: The same access spelled as a union of a binary64 word and a 64-bit integer: the pass makes the word binary32 and the
#: integer keeps its bits, so the value read back is another number (the surface layer of TEMF was 1.2 K too warm).
_UNION = r"union\b[^{};()]*\{[^{}]*\b(?:long\s+long|u?int64_t)\b[^{}]*\}"
_UNION_TYPE = re.compile(r"\btypedef\s+" + _UNION + r"\s*(\w+)\s*;")

# ---------------------------------------------------------------------------
# Lexing
# ---------------------------------------------------------------------------

_COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)
_NUMBER = (r"(?:0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)[pP][+-]?\d+|(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?"
           r"|\d+[eE][+-]?\d+)")
_TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\''
                    r"|(?<![\w.])(?P<num>" + _NUMBER + r")(?P<suf>[fFlL]?)(?![\w.])"
                    r"|(?P<id>[A-Za-z_]\w*)")
_QUALIFIER_MACRO = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+[^\n]*__device__", re.M)


class _Functions:
    """Finds device functions, those declared through a qualifier macro (``LAKE_HD float f(...)``) included."""

    def __init__(self, text: str):
        macros = "".join("|" + re.escape(m) for m in sorted(set(_QUALIFIER_MACRO.findall(text)), key=len, reverse=True))
        head = (r"(?P<quals>(?:\b(?:static|inline|constexpr|extern|__device__|__host__|__forceinline__|__noinline__"
                r"|__attribute__\s*\(\([^)]*\)\)" + macros + r")\s+)+)"
                r"(?P<type>(?:const\s+)?(?:unsigned\s+)?[A-Za-z_]\w*(?:\s+long)?(?:\s*<[^<>;{}()]*>)?(?:\s*[&*]+)?)\s*"
                r"(?<![\w])(?P<name>[A-Za-z_]\w*)\s*\((?P<params>(?:[^(){};]|\(\s*&\s*\w*\s*\))*)\)\s*")
        self.body = re.compile(head + r"(?P<body>\{)")
        self.any = re.compile(head + r"(?P<body>\{|;|=\s*delete\s*;)")

    def finditer(self, text: str):
        for m in self.body.finditer(text):
            if "__device__" in m.group("quals") or "__host__" not in m.group("quals"):
                yield m


def strip_comments(source: str) -> str:
    """``source`` with comments replaced by one space (line numbers kept for ``//``)."""
    def one(m):
        text = m.group(0)
        return text if text[0] in "\"'" else (" " if text.startswith("//") else "\n" * text.count("\n") + " ")
    return _COMMENT.sub(one, source)


_DIRECTIVE_LINE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|else|elif|endif)\b", re.M)
_DIRECTIVE = re.compile(r"[ \t]*#[ \t]*(if|ifdef|ifndef|else|elif|endif)\b")


def _match_brace(text: str, at: int, open_="{", close="}") -> int:
    """The index just past the bracket that closes the one at ``at``.  Of ``#if`` branches, each is counted from the
    depth the ``#if`` began at, so two branches that each open the same brace count it once."""
    depth = 0
    i, n = at, len(text)
    stack = []
    while i < n:
        c = text[i]
        if c == "\n":
            m = _DIRECTIVE.match(text, i + 1)
            if m is not None:
                word = m.group(1)
                if word.startswith("if"):
                    stack.append(depth)
                elif word == "endif":
                    if stack:
                        stack.pop()
                elif stack:
                    depth = stack[-1]
                else:
                    # the bracket opened inside the branch that ends here: the other branches are not its body
                    level = 1
                    for d in _DIRECTIVE_LINE.finditer(text, m.end()):
                        level += 1 if d.group(1).startswith("if") else -1 if d.group(1) == "endif" else 0
                        if level == 0:
                            i = d.end()
                            break
                    else:
                        i = m.end()
                    continue
                i = m.end()
                continue
        elif c == '"' or c == "'":
            q = c
            i += 1
            while i < n and text[i] != q and text[i] != "\n":
                i += 2 if text[i] == "\\" else 1
        elif c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth <= 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced brackets in a CUDA source")


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------

def _functions(text: str) -> _Functions:
    return _Functions(text)


_ALIAS = re.compile(r"^(?P<lead>[ \t]*)(?:typedef[ \t]+(?P<t1>double|float)[ \t]+(?P<n1>[A-Za-z_]\w*)[ \t]*;"
                    r"|using[ \t]+(?P<n2>[A-Za-z_]\w*)[ \t]*=[ \t]*(?P<t2>double|float)[ \t]*;"
                    r"|\#[ \t]*define[ \t]+(?P<n3>[A-Za-z_]\w*)[ \t]+(?P<t3>double|float)[ \t]*$)", re.M)


def _aliases(text: str, report: dict) -> tuple[str, dict]:
    """Names some branch of the source makes a word for ``double`` (``typedef double SD``), each given a twin that is
    ``gpuwm_w64`` in that branch and ``float`` in a branch that made it ``float``.  A kernel parameter spelled with
    the name takes the twin: spelled as the name itself it would become binary32 while the host passes binary64."""
    found = {}
    for m in _ALIAS.finditer(text):
        name, word = m.group("n1") or m.group("n2") or m.group("n3"), m.group("t1") or m.group("t2") or m.group("t3")
        found.setdefault(name, set()).add(word)
    wide = {name: name + "_gpuwm_w64" for name, words in found.items() if "double" in words}
    if not wide:
        return text, {}

    def twin(m):
        name = m.group("n1") or m.group("n2") or m.group("n3")
        if name not in wide:
            return m.group(0)
        word = m.group("t1") or m.group("t2") or m.group("t3")
        host = "gpuwm_w64" if word == "double" else "float"
        if m.group("n3"):
            return f"{m.group(0)}\n#define {wide[name]} {host}"
        return f"{m.group(0)} typedef {host} {wide[name]};"
    report["aliases"] = sorted(wide)
    return _ALIAS.sub(twin, text), wide

def _shim_target(name: str):
    if _NARROW.match(name) and not name.startswith(("real_float_as",)):
        return ("(float)", 1)
    return _SHIM_NAME.get(name)


def _param_names(params: str) -> list[str]:
    out = []
    for p in (q.strip() for q in params.split(",")):
        if not p or p == "void":
            continue
        m = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$", p)
        out.append(m.group(1) if m else "")
    return out


def _replace_shims(text: str, report: dict) -> str:
    """Software libm bodies that hold binary64 -> CUDA's binary32 libm."""
    out, pos = [], 0
    # THE BREAKAGE THIS PREVENTS: TEMPO's complex square root ``tcplx tc_sqrt(tcplx a)`` carries a family prefix and a
    # libm name, and became ``return sqrtf((float)(a));``, which does not compile, so the whole TEMPO module stayed in
    # binary64.  A routine that takes or gives a struct is not a scalar libm routine.
    structs = set(_STRUCT.findall(text))
    own = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, sorted(structs)))) if structs else None
    for m in _functions(text).finditer(text):
        if m.start() < pos:
            continue
        end = _match_brace(text, m.end() - 1)
        body = text[m.end() - 1:end]
        target = _shim_target(m.group("name"))
        if target is None or not (re.search(r"\bdouble\b", body + m.group("params") + m.group("type"))
                                  or _TRICKS.search(body)):
            continue
        if own is not None and own.search(m.group("params") + " " + m.group("type")):
            continue
        names = _param_names(m.group("params"))
        if len(names) != target[1] or not all(names):
            continue
        fn, _ = target
        if fn in _OPERATOR.values() and len(names) == 2:
            out.append(text[pos:m.end() - 1] + f"{{ return (float)({names[0]}) {fn} (float)({names[1]}); }}")
            report.setdefault("shims", []).append(m.group("name"))
            pos = end
            continue
        call = (f"return ({m.group('type').replace('const', '').strip()})({fn}({names[0]}));" if fn in ("(float)", "-")
                else f"return {fn}({', '.join('(float)(' + n + ')' for n in names)});")
        out.append(text[pos:m.end() - 1] + "{ " + call + " }")
        report.setdefault("shims", []).append(m.group("name"))
        pos = end
    out.append(text[pos:])
    return "".join(out)


#: ``g64_log::log(x)``: a software libm function called by its namespace rather than through a named shim.
_NAMESPACED_LIBM = re.compile(r"\bg64_\w+\s*::\s*(?:cr_)?(%s)\s*\(" % "|".join(sorted(_LIBM, key=len, reverse=True)))


class BitCodeLeft(ValueError):
    """A binary64 bit trick that something still calls: its binary32 form would compute another number."""


_ATOMIC_MAX = re.compile(r"(?P<head>\bvoid\s+(?P<name>\w*atomic_max)\s*\(\s*double\s*\*\s*(?P<at>\w+)\s*,\s*double\s+(?P<v>\w+)\s*\)\s*)\{")


def _atomic_max(text: str, report: dict) -> str:
    """A compare-and-swap maximum on a word the host reads as binary64: compared in binary32, stored widened."""
    m = _ATOMIC_MAX.search(text)
    if m is None:
        return text
    end = _match_brace(text, m.end() - 1)
    body = (f"{{ unsigned long long* a_ = (unsigned long long*){m.group('at')}; unsigned long long old_ = *a_, seen_;"
            f" do {{ seen_ = old_; if (gpuwm_w64::narrow(seen_) >= {m.group('v')}) return;"
            f" old_ = atomicCAS(a_, seen_, gpuwm_w64::widen({m.group('v')})); }} while (seen_ != old_); }}")
    report.setdefault("shims", []).append(m.group("name"))
    return text[:m.end() - 1] + body + _atomic_max(text[end:], report)


#: A helper that only reads a 64-bit integer as the binary64 number of the same bits (``ntu_bits_d``).
_READS_BITS = re.compile(
    r"\bdouble\s+(\w+)\s*\(\s*unsigned\s+long\s+long\s+(\w+)\s*\)\s*\{\s*union\s*\{\s*unsigned\s+long\s+long\s+"
    r"(\w+)\s*;\s*double\s+(\w+)\s*;\s*\}\s*(\w+)\s*;\s*\5\.\3\s*=\s*\2\s*;\s*return\s+\5\.\4\s*;\s*\}")


def _fold_bits(text: str) -> str:
    """Constants and comparisons written through binary64 bits, in binary32: a NaN or infinity spelled as a word, a
    constant given by its bits, and two values compared, or one value's sign read, by their bits."""
    def constant(m):
        value = struct.unpack("<d", struct.pack("<Q", int(m.group(1), 0)))[0]
        if value != value:
            return "__int_as_float(0x7fc00000)"
        if value in (float("inf"), float("-inf")):
            return "__int_as_float((int)0x%08xu)" % (0x7f800000 if value > 0 else 0xff800000)
        return f"({value!r})"
    readers = "|".join(["__longlong_as_double", *(re.escape(m.group(1)) for m in _READS_BITS.finditer(text))])
    text = re.sub(rf"\b(?:{readers})\s*\(\s*(?:\(\s*long\s+long\s*\)\s*)?(0x[0-9a-fA-F]+)[uUlL]*\s*\)", constant, text)
    value = r"__double_as_longlong\s*\(((?:[^()]|\([^()]*\))*)\)"
    text = re.sub(value + r"\s*(==|!=)\s*" + value,
                  r"__float_as_int((float)(\1)) \2 __float_as_int((float)(\3))", text)
    return re.sub(value + r"\s*(<|>=)\s*0(?:LL|ll|L)?(?![\w.])", r"__float_as_int((float)(\1)) \2 0", text)


def _drop_dead_macros(text: str, report: dict) -> str:
    """Remove the ``#define`` lines that hold a binary64 bit trick, or name one that does, and that nothing outside
    them names (``#define SHIFT 0x1.8p+52``)."""
    lines = list(_MACRO.finditer(text))
    held = {m.group(1) for m in lines if _TRICKS.search(m.group(3))}
    while held:
        names = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, sorted(held))))
        more = {m.group(1) for m in lines if m.group(1) not in held and names.search(m.group(3))}
        if not more:
            break
        held |= more
    while held:
        rest, pos = [], 0
        for m in lines:
            if m.group(1) in held:
                rest.append(text[pos:m.start()])
                pos = m.end()
        rest.append(text[pos:])
        used = {n for n in held if re.search(rf"\b{re.escape(n)}\b", "".join(rest))}
        if not used:
            report.setdefault("dropped", []).extend("#define " + n for n in sorted(held))
            return "".join(rest)
        held -= used
    return text


def _drop_dead_tricks(text: str, report: dict) -> str:
    """Remove the device functions that hold binary64 bit tricks, and those that call them, once nothing outside
    them does; raise :class:`BitCodeLeft` when something still does."""
    for _once in (None,):
        found = [(m.group("name"), m.start(), _match_brace(text, m.end() - 1), m.end() - 1)
                 for m in _functions(text).finditer(text)]
        macros = [m.group(1) for m in _MACRO.finditer(text) if _TRICKS.search(m.group(3))]
        named = macros + _UNION_TYPE.findall(text)
        spelled = re.compile(_TRICKS.pattern + "|\\b" + _UNION
                             + ("|\\b(?:%s)\\b" % "|".join(map(re.escape, named)) if named else ""))
        tricks = {n for n, _s, e, b in found if spelled.search(text[b:e])}
        if not tricks:
            break
        while True:
            more = {n for n, _s, e, b in found if n not in tricks
                    and re.search(r"\b(?:%s)\s*\(" % "|".join(map(re.escape, tricks)), text[b:e])}
            if not more:
                break
            tricks |= more
        spans = [(s_, e) for n, s_, e, _b in found if n in tricks]
        kept, pos = [], 0
        for s_, e in spans:
            kept.append(text[pos:s_])
            pos = e
        kept.append(text[pos:])
        outside = "".join(kept)
        live = {n for n in tricks if re.search(rf"\b{re.escape(n)}\b", outside)}
        # what the live ones call is live too
        while True:
            more = {n for n, _s, e, b in found if n in tricks and n not in live
                    and any(o in live and re.search(rf"\b{re.escape(n)}\b", text[b2:e2]) for o, _s2, e2, b2 in found)}
            if not more:
                break
            live |= more
        drop = [(s_, e) for n, s_, e, _b in found if n in tricks and n not in live]
        report.setdefault("dropped", []).extend(sorted(tricks - live))
        for s_, e in drop[::-1]:
            text = text[:s_] + text[e:]
        gone = tricks - live
        for m in reversed([m for m in _functions(text).any.finditer(text) if m.group("body") == ";" and m.group("name") in gone]):
            text = text[:m.start()] + text[m.end():]
        report["tricks_left"] = sorted(live)
        break
    text = _drop_dead_macros(text, report)
    if report.get("tricks_left"):
        raise BitCodeLeft(", ".join(report["tricks_left"][:12]))
    at = _TRICKS.search(text) or re.search(r"\b" + _UNION, _UNION_TYPE.sub(lambda m: " " * len(m.group(0)), text))
    if at:
        report["tricks_left"] = [text[max(0, at.start() - 40):at.end() + 40].strip()]
        raise BitCodeLeft(report["tricks_left"][0])
    return text


_NAMESPACE = re.compile(r"\bnamespace\s+([A-Za-z_]\w*)\s*\{")


def _drop_dead_namespaces(text: str, report: dict) -> str:
    """Remove the namespaces that carried a replaced libm function's tables and helpers (``g64_exp`` ...)."""
    at = 0
    while True:
        m = _NAMESPACE.search(text, at)
        if m is None:
            return text
        end = _match_brace(text, m.end() - 1)
        rest = text[:m.start()] + text[end:]
        if (m.group(1).startswith("g64_") or _TRICKS.search(text[m.start():end])) and not re.search(
                rf"\b{m.group(1)}\s*::|using\s+namespace\s+{m.group(1)}\b", rest):
            report.setdefault("dropped", []).append("namespace " + m.group(1))
            text = rest
            at = m.start()
        else:
            at = m.end()


_KERNEL = re.compile(r"\b__global__\b[^;{(]*?\b([A-Za-z_]\w*)\s*\(")
_LAUNCH_BOUNDS = re.compile(r"__launch_bounds__\s*\((?:[^()]|\([^()]*\))*\)")
_STRUCT = re.compile(r"\b(?:struct|class)\s+(?:alignas\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*(?:final\s*)?(?::[^{;]*)?\{")
_TYPEDEF_STRUCT = re.compile(r"\btypedef\s+struct\s*(?:[A-Za-z_]\w*\s*)?\{")
_GLOBAL = re.compile(
    r"(?:^|(?<=[;}\n]))\s*(?:extern\s+)?(?:static\s+)?(?:__device__|__constant__|__managed__)(?:\s+(?:static|extern"
    r"|const|__device__|__constant__|__managed__))*\s+(?:const\s+)?double\b[^;={(]*;")
_MACRO = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(\([^)]*\))?((?:[^\n\\]|\\\n|\\.)*)", re.M)


def _host_words(text: str, wide: dict) -> str:
    """``text`` with each binary64 word, spelled out or through an alias, as the host lays it out."""
    text = re.sub(r"\bdouble\b", "gpuwm_w64", text)
    for name, twin in wide.items():
        text = re.sub(rf"\b{re.escape(name)}\b", twin, text)
    return text


def _kernels(text: str):
    """``(name, first index of the parameters, index past them)`` of each kernel, launch bounds skipped."""
    blank = _LAUNCH_BOUNDS.sub(lambda m: " " * len(m.group(0)), text)
    for m in _KERNEL.finditer(blank):
        yield m.group(1), m.end(), _match_brace(text, m.end() - 1, "(", ")") - 1


def _widths(text: str, report: dict, wide: dict) -> str:
    """Words whose layout the host decides become ``gpuwm_w64``: kernel parameters (their macros and aliases
    included), the structs they carry and device globals without an initializer (the host fills them)."""
    is_wide = re.compile(r"\b(?:double%s)\b" % "".join("|" + re.escape(n) for n in wide))
    kernel_types, in_params = set(), set()
    out, pos = [], 0
    for name, start, end in _kernels(text):
        if start < pos:
            continue
        params = text[start:end]
        in_params.update(re.findall(r"[A-Za-z_]\w*", params))
        for p in params.split(","):
            words = [w for w in re.findall(r"[A-Za-z_]\w*", p) if w not in ("const", "volatile", "restrict",
                                                                            "__restrict__", "__restrict", "struct")]
            if words:
                kernel_types.add(words[0])
        if is_wide.search(params):
            report.setdefault("w64_params", []).append((name, [p.strip() for p in params.split(",")
                                                               if is_wide.search(p)]))
        out.append(text[pos:start] + _host_words(params, wide))
        pos = end
    out.append(text[pos:])
    text = "".join(out)

    # a macro spelled in a kernel's parameter list holds host words; one that writes whole kernels takes them as
    # its arguments
    def macro(m):
        if m.group(1) in in_params and is_wide.search(m.group(3)):
            report.setdefault("w64_macros", []).append(m.group(1))
            return m.group(0)[:m.start(3) - m.start()] + _host_words(m.group(3), wide)
        return m.group(0)
    writers = {m.group(1) for m in _MACRO.finditer(text) if "__global__" in m.group(3) and m.group(2)}
    text = _MACRO.sub(macro, text)
    if writers:
        def use(m):
            return m.group(0) if m.group("define") else m.group("name") + _host_words(m.group("args"), wide)
        text = re.sub(r"(?P<define>#[ \t]*define[ \t]+)?(?P<name>\b(?:%s))(?P<args>\s*\([^()]*\))"
                      % "|".join(sorted(map(re.escape, writers))), use, text)

    # structs the host lays out, with the structs inside them
    frontier, done = set(kernel_types), set()
    while frontier:
        name = frontier.pop()
        done.add(name)
        for m in _STRUCT.finditer(text):
            if m.group(1) != name:
                continue
            end = _match_brace(text, m.end() - 1)
            body = text[m.end() - 1:end]
            for w in re.findall(r"\b([A-Za-z_]\w*)\s+[A-Za-z_]\w*\s*(?:\[[^\]]*\]\s*)*[;,]", body):
                if w not in done:
                    frontier.add(w)
            if is_wide.search(body):
                report.setdefault("w64_structs", []).append(name)
                text = text[:m.end() - 1] + _host_members(body, wide) + text[end:]
            break
    for m in list(_TYPEDEF_STRUCT.finditer(text))[::-1]:
        end = _match_brace(text, m.end() - 1)
        tail = re.match(r"\s*([A-Za-z_]\w*)", text[end:])
        if tail and tail.group(1) in done | kernel_types and is_wide.search(text[m.start():end]):
            report.setdefault("w64_structs", []).append(tail.group(1))
            text = text[:m.start()] + _host_members(text[m.start():end], wide) + text[end:]
    # a struct the device fills with the kernel's own pointers (views and table sets) points at host words
    done_view = set()
    while True:
        for m in _STRUCT.finditer(text):
            if m.group(1) in done or (m.group(1), m.start()) in done_view:
                continue
            end = _match_brace(text, m.end() - 1)
            body = text[m.end() - 1:end]
            new = re.sub(r"(^|[;{}])(\s*(?:const\s+)?)double(\s*(?:const\s*)?\*[^;(){}=]*;)",
                         r"\1\2gpuwm_w64\3", re.sub(r";(?=\s*(?:const\s+)?double\s*(?:const\s*)?\*)", ";;", body))
            new = new.replace(";;", ";")
            # an element handed out by reference is the host's word too
            for held in set(re.findall(r"\bgpuwm_w64\s*(?:const\s*)?\*\s*(\w+)\s*;", new)):
                new = re.sub(r"\bdouble(\s*&\s*operator\s*\(\s*\)\s*\([^()]*\)\s*(?:const\s*)?\{\s*return\s+%s\s*\[)"
                             % re.escape(held), r"gpuwm_w64\1", new)
            done_view.add((m.group(1), m.start()))
            if new != body:
                report.setdefault("w64_views", []).append(m.group(1))
                text = text[:m.end() - 1] + new + text[end:]
                break
        else:
            break

    def keep(m):
        report.setdefault("w64_globals", []).append(m.group(0).strip()[:80])
        return _host_words(m.group(0), wide)
    return _GLOBAL.sub(keep, text)


def _host_members(body: str, wide: dict) -> str:
    """The data members of a host-laid struct as host words; its member functions' own arithmetic is left."""
    out, i, n = [], 0, len(body)
    first = body.index("{") + 1
    out.append(body[:first])
    i = first
    while i < n:
        j = i
        while j < n and body[j] not in ";{":
            j += 1
        if j < n and body[j] == "{":
            end = _match_brace(body, j)
            out.append(body[i:end])
            i = end
        else:
            out.append(_host_words(body[i:j + 1], wide) if "(" not in body[i:j] else body[i:j + 1])
            i = j + 1
    return "".join(out)


_TEMPLATE_HEAD = re.compile(r"template\s*<(?P<args>(?:[^<>]|<[^<>]*>)*)>\s*$")
_LOCAL_POINTER = re.compile(r"(?<![\w<(,:])(?P<const>(?:static\s+)?(?:const\s+)?)double(?P<c2>\s+const)?"
                            r"(?P<rest>\s*(?:\*\s*(?:const\b|__restrict__\b|__restrict\b|restrict\b)?|&)\s*[A-Za-z_]\w*\s*=)(?!=)")
_BARE_POINTER = re.compile(r"(?P<lead>[;{}]\s*(?:const\s+)?)double(?P<rest>\s*\*\s*(?:const\s+)?(?:__restrict__\s+)?"
                           r"[A-Za-z_]\w*(?:\s*\[[^\]]*\])?\s*(?:;|,|=\s*\{))")


#: ``const double *T = temperature + c * nz, *S = salinity + c * nz;``
_POINTER_LIST = re.compile(r"(?P<lead>[;{}]\s*)(?P<const>const\s+)?double(?P<rest>\s*\*\s*[A-Za-z_]\w*\s*=[^;{}]*,\s*\*[^;{}]*);")


def _split_pointer_lists(text: str) -> str:
    """Pointers declared in one statement, each set to something, take a statement each: some point at the host's words."""
    def one(m):
        if _in_struct(m.string, m.start("rest")):
            return m.group(0)
        names, depth, at, rest = [], 0, 0, m.group("rest")
        for i, c in enumerate(rest):
            depth += (c in "([") - (c in ")]")
            if c == "," and depth == 0:
                names.append(rest[at:i])
                at = i + 1
        names.append(rest[at:])
        if not all(re.match(r"\s*\*\s*[A-Za-z_]\w*\s*=", n) for n in names):
            return m.group(0)
        return m.group("lead") + " ".join(f"{m.group('const') or ''}double {n.strip()};" for n in names)
    return _POINTER_LIST.sub(one, text)


_POINTER_NAME = re.compile(r"(?P<lead>\busing[ \t]+[A-Za-z_]\w*[ \t]*=[ \t]*(?:const[ \t]+)?|\btypedef[ \t]+(?:const[ \t]+)?)double"
                           r"(?P<rest>[ \t]*\*[ \t]*(?:const[ \t]*)?(?:[A-Za-z_]\w*[ \t]*)?;)")


def _several_names(text: str, at: int) -> bool:
    """The declaration whose first initializer begins at ``at`` declares more than one name."""
    depth = 0
    for i in range(at, len(text)):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth < 0:
                return False
        elif depth == 0 and c == ",":
            return True
        elif depth == 0 and c == ";":
            return False
    return False


def _in_struct(text: str, at: int) -> bool:
    """The innermost open brace before ``at`` opens a struct or class."""
    depth = 0
    for i in range(at - 1, -1, -1):
        c = text[i]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                return re.search(r"\b(?:struct|class)\b[^;{}()]*$", text[max(0, i - 200):i]) is not None
            depth -= 1
    return False


#: A constructor that takes a binary64 array: the object then holds a pointer to the host's words, which its members
#: read as the element type.
_WIDE_CONSTRUCTOR = re.compile(r"__device__\s+(?:__forceinline__\s+)?(?P<name>[A-Z]\w*)\s*\(\s*double\s*\*\s*\w+[^()]*\)\s*:")


_PLAIN_LINE = r"(?:(?![ \t]*#[ \t]*(?:if|el|endif))[^\n]*\n)*"
_IF_ELSE = re.compile(r"^[ \t]*#[ \t]*if[^\n]*\n(?P<first>" + _PLAIN_LINE + r")[ \t]*#[ \t]*else[^\n]*\n(?P<other>"
                      + _PLAIN_LINE + r")[ \t]*#[ \t]*endif[^\n]*$", re.M)


#: Inline PTX with a binary64 operand.
_ASM_DOUBLE = re.compile(r'"[=+&]*d"\s*\(')


def _plain_branch(text: str) -> str:
    """Where one branch of an ``#if`` is inline PTX on binary64 words and the other states the same in plain arithmetic, the
    plain one (Thompson's limiter selections are inline PTX on 64-bit words for one card class)."""
    def pick(m):
        first, other = (_ASM_DOUBLE.search(m.group(g)) is not None for g in ("first", "other"))
        return m.group("other" if first else "first").rstrip("\n") if first != other else m.group(0)
    return _IF_ELSE.sub(pick, text)


#: ``*(T*)(base + ...)``: the pointer counts eight-byte slots and each slot holds one value of the reader's own type.
_SLOT_CAST = re.compile(r"(?:reinterpret_cast<\s*T\s*\*\s*>|\(\s*T\s*\*\s*\))\s*\(\s*(\w+)\s*\+")


def _keep_slot_storage(text: str) -> str:
    """A work array whose elements are cast to the reader's type keeps its eight-byte slots.

    THE BREAKAGE THIS PREVENTS: columns share such an array in interleaved lanes counted in slots.  A binary32
    pointer would step half a slot and one column would write over another's values."""
    names = set(_SLOT_CAST.findall(text))
    if not names:
        return text
    member = re.compile(r"\bdouble(\s*\*\s*(?:%s)\s*[;,])" % "|".join(map(re.escape, sorted(names))))
    # the constructor first: its own first argument is often spelled as the member is, and all its arrays are the host's
    text = _WIDE_CONSTRUCTOR.sub(lambda m: re.sub(r"\bdouble(\s*\*)", r"gpuwm_w64\1", m.group(0)), text)
    return member.sub(lambda m: "gpuwm_w64" + m.group(1) if _in_struct(m.string, m.start()) else m.group(0), text)


#: ``TfCol<double> c = {d + offset, stride}``: a view made over a pointer into a work array the host sized.
_VIEW_OF_SLOTS = re.compile(r"\b([A-Za-z_]\w*)\s*<\s*double\s*>\s+\w+\s*=\s*\{\s*\w+\s*\+")


def _keep_views(text: str) -> str:
    """A view of the host's binary64 work array keeps its element's eight bytes; each value is binary32.

    THE BREAKAGE THIS PREVENTS: the view's pointer is the array's, so a binary32 element would not compile, and cast to
    one it would put one column's level on another column's."""
    names = sorted(set(_VIEW_OF_SLOTS.findall(text)))
    if not names:
        return text
    return re.sub(r"\b(%s)\s*<\s*double\s*>" % "|".join(map(re.escape, names)), r"\1<gpuwm_w64>", text)


#: Entries only strict numerics or an oracle comparison launches; each has a binary32 twin in its unit.
_STRICT_ENTRY = re.compile(r'\bextern\s+"C"\s+__global__\s+void\s+(fsbm_\w+_f64)\s*\(')
_STRICT_ENTRIES = re.compile(r"^[ \t]*(GS_ENTRIES\(\s*double\s*,\s*f64\s*\))[ \t]*$", re.M)


def _drop_strict_entries(text: str, report: dict) -> str:
    """The spectral-bin microphysics and the GFS v17 surface group keep strict numerics' entries beside the default's.

    THE BREAKAGE THIS PREVENTS: those entries read whole binary64 states, so their unit had no binary32 form, and a
    default run took the ordinary text, whose ``_f32`` entries still did binary64 arithmetic."""
    gone = [m.group(1) for m in _STRICT_ENTRIES.finditer(text)]
    text = _STRICT_ENTRIES.sub("", text)
    while (m := _STRICT_ENTRY.search(text)) is not None:
        gone.append(m.group(1))
        body = text.index("{", _match_brace(text, m.end() - 1, "(", ")"))
        text = text[:m.start()] + text[_match_brace(text, body):]
    if gone:
        report["strict_entries"] = gone
    return text


_TYPED_CALL = re.compile(r"(\b[A-Za-z_]\w*\s*<)([\w\s,]+)(>\s*\()")
_CALC = """template <class T> struct gpuwm_calc { typedef T type; };
template <> struct gpuwm_calc<gpuwm_w64> { typedef float type; };
"""


def _entries_over_templates(text: str, report: dict) -> str:
    """A macro writes one kernel per word and hands that word to a template (``GP_ENTRY(name, double, double)`` over
    ``gp_column<S, R>``).  The kernel keeps the host's words, the template computes in binary32, and each pointer the
    template takes has the word of the array it is given."""
    started = False
    for m in reversed(list(_MACRO.finditer(text))):
        if not m.group(2) or "__global__" not in m.group(3):
            continue
        given = [w.strip() for w in m.group(2)[1:-1].split(",")]
        typed = set()
        for use in re.finditer(rf"^[ \t]*{re.escape(m.group(1))}\s*\(([^()]*)\)", text, re.M):
            typed.update(w for w, a in zip(given, use.group(1).split(",")) if a.strip() == "gpuwm_w64")
        if not typed:
            continue
        kernel = m.group(3)
        at = _match_brace(kernel, kernel.index("(", kernel.index("__global__")), "(", ")")
        words = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, sorted(typed))))
        body, n = _TYPED_CALL.subn(lambda c: c.group(1) + words.sub(lambda w: f"gpuwm_calc<{w.group(0)}>::type", c.group(2))
                                   + c.group(3), kernel[at:])
        if n:
            started = True
            report.setdefault("typed_entries", []).append(m.group(1))
            text = text[:m.start(3)] + kernel[:at] + body + text[m.end(3):]
    if not started:
        return text
    out, pos, declared = [], 0, set()
    for m in _functions(text).any.finditer(text):
        head = _TEMPLATE_HEAD.search(text[pos:m.start()]) if m.start() >= pos else None
        if head is None or "__global__" in m.group("quals"):
            continue
        own = re.findall(r"\b(?:typename|class)\s+(\w+)", head.group("args"))
        if not own:
            continue
        pointee, extra, params = re.compile(r"\b(?:%s)\b(?=\s*(?:const\s*)?\*)" % "|".join(map(re.escape, own))), [], []
        for p in m.group("params").split(","):
            p, n = pointee.subn(f"GpuwmQ{len(extra)}", p, count=1)
            if n:
                extra.append(f"GpuwmQ{len(extra)}")
            params.append(p)
        if not extra:
            continue
        first = (m.group("name"), len(params)) not in declared
        declared.add((m.group("name"), len(params)))
        cut = pos + head.end("args")
        out.append(text[pos:cut] + "".join(f", class {q}{' = float' if first else ''}" for q in extra)
                   + text[cut:m.start("params")] + ",".join(params) + text[m.end("params"):m.end()])
        pos = m.end()
    out.append(text[pos:])
    return _CALC + "".join(out)


_WIDE_SPECIALIZATION = re.compile(r"\btemplate\s*<\s*>\s*[^;{}()]*?\b(?P<name>[A-Za-z_]\w*)\s*<\s*double\s*>\s*\([^()]*\)\s*\{")


def _drop_wide_specializations(text: str) -> str:
    """``f<double>`` and ``f<float>`` are one specialization after the rewrite: the binary32 one stays."""
    at = 0
    while (m := _WIDE_SPECIALIZATION.search(text, at)) is not None:
        if re.search(rf"\btemplate\s*<\s*>\s*[^;{{}}()]*?\b{re.escape(m.group('name'))}\s*<\s*float\s*>\s*\(", text):
            text, at = text[:m.start()] + text[_match_brace(text, m.end() - 1):], m.start()
        else:
            at = m.end()
    return text


def _split_out_pointer_pairs(text: str, report: dict) -> str:
    """``void f(float, float*)`` beside ``float f(float, double*)``: the pointer's word chose between two different
    functions.  The one that returns a value takes a name of its own, and so do the calls that use the value."""
    seen: dict[str, dict] = {}
    for m in _functions(text).any.finditer(text):
        if "*" in m.group("params"):
            kind = (m.group("type").strip() == "void", bool(re.search(r"\bdouble\s*\*", m.group("params"))))
            shape = tuple(re.sub(r"\bdouble\b", "float", " ".join(re.findall(r"\b(?:float|double|int|size_t|unsigned)\b|\*", p)))
                          for p in m.group("params").split(","))
            seen.setdefault((m.group("name"), shape), set()).add(kind)
    pairs = {name for (name, _shape), kinds in seen.items() if (True, False) in kinds and (False, True) in kinds}
    for name in pairs:
        report.setdefault("renamed", []).append(name)
        def one(m):
            before = text[max(0, m.start() - 160):m.start()].rstrip()
            words = re.search(r"([A-Za-z_]\w*)\s*$", before)
            if words and words.group(1) == "void":
                return m.group(0)
            if before.endswith((";", "{", "}", ")")) and not before.endswith("__forceinline__"):
                return m.group(0)
            return m.group(0).replace(name, name + "_value")
        text = re.sub(rf"\b{re.escape(name)}\b(?=\s*\()", one, text)
    return text


def _type_null_arguments(text: str, spots: dict) -> str:
    """``f(a, nullptr)`` where the parameter's word is now deduced: a null of the binary32 word."""
    if not spots or "nullptr" not in text:
        return text
    calls = re.compile(r"\b(%s)\s*(?:<[^<>;(){}]*>\s*)?\(" % "|".join(sorted(map(re.escape, spots), key=len, reverse=True)))
    edits = []
    for m in calls.finditer(text):
        try:
            end = _match_brace(text, m.end() - 1, "(", ")") - 1
        except ValueError:
            continue
        depth, at, index = 0, m.end(), 0
        for i in range(m.end(), end + 1):
            c = text[i]
            if c in "([{":
                depth += 1
            elif c in ")]}" and i < end:
                depth -= 1
            elif (c == "," and depth == 0) or i == end:
                if index in spots[m.group(1)] and re.fullmatch(r"nullptr(?:\s+[A-Z_][A-Z0-9_]*)?", text[at:i].strip()):
                    word = text.index("nullptr", at)
                    edits.append((word, word + 7))
                at, index = i + 1, index + 1
    for a, b in sorted(set(edits), reverse=True):
        text = text[:a] + "(float*)nullptr" + text[b:]
    return text


def _pointers(text: str, report: dict, wide: dict) -> str:
    """Device functions that take a pointer or reference to a binary64 word take one to either word: a kernel's own
    ``gpuwm_w64`` array, or a local binary32 one.  Local pointers take the type of what they are set to."""
    names = "|".join(["double", *map(re.escape, wide)])
    word = re.compile(rf"\b(?:{names})\b")
    functions = _functions(text)
    declared: set[tuple[str, int]] = set()
    null_spots: dict[str, set[int]] = {}
    out, pos = [], 0
    for m in functions.any.finditer(text):
        if m.start() < pos or "__global__" in m.group("quals"):
            continue
        params, types = [], []
        for p in m.group("params").split(","):
            if word.search(p) and re.search(r"[*&\[]", p) and "<" not in p:
                types.append(f"GpuwmP{len(types)}")
                p = word.sub(types[-1], p, count=1)
            params.append(p)
        kind = m.group("type")
        if not types and not ("*" in kind and word.search(kind)):
            continue
        start = m.start()
        head = _TEMPLATE_HEAD.search(text[pos:start])
        # "= float" serves a call that leaves a defaulted pointer out; one that passes nullptr is typed below
        first = (m.group("name"), len(params)) not in declared
        declared.add((m.group("name"), len(params)))
        extra = ", ".join(f"class {t}{' = float' if first else ''}" for t in types)
        if types:
            spots = [i for i, p in enumerate(params) if "GpuwmP" in p and "*" in p]
            null_spots.setdefault(m.group("name"), set()).update(spots)
        before = text[pos:start]
        if types:
            if head is not None and head.group("args").strip():
                cut = head.start("args") + len(head.group("args"))
                before = before[:cut] + ", " + extra + before[cut:]
            elif head is None:
                before += f"template <{extra}> "
            report.setdefault("either_word", []).append(m.group("name"))
        if "*" in kind and word.search(kind):
            kind = word.sub("auto", kind).replace("const auto", "const auto")
        a, b = m.start("params"), m.end("params")
        out.append(before + text[start:m.start("type")] + kind + text[m.end("type"):a] + ",".join(params) + text[b:m.end()])
        pos = m.end()
    out.append(text[pos:])
    text = "".join(out)
    text = _type_null_arguments(text, null_spots)
    text = re.sub(rf"(?P<lead>[;{{}}]\s*(?:const\s+)?)(?P<box>[A-Za-z_]\w*)<(?:{names})>(?P<rest>\s+[A-Za-z_]\w*\s*=\s*[A-Za-z_]\w*\s*(?:<[^<>;]*>)?\()",
                  r"\g<lead>auto\g<rest>", text)
    def local(m):
        # auto takes the word of what the pointer is set to; a declaration of several names, or a member with an
        # initializer, cannot be auto and points at the pass's own binary32 arrays (anything else does not compile)
        whole = m.string
        word = "float" if _several_names(whole, m.end()) or _in_struct(whole, m.start()) else "auto"
        # a pointer that starts out null has no word to take (``auto* p = nullptr`` does not compile, which kept TEMPO's
        # plain column in binary64); it is one of the pass's own binary32 arrays, as a null argument is below
        if word == "auto" and re.match(r"\s*(?:nullptr|NULL)\s*;", whole[m.end():]):
            word = "float"
        return f"{m.group('const')}{word}{m.group('rest')}"
    text = _LOCAL_POINTER.sub(local, _split_pointer_lists(text))
    if wide:
        text = re.sub(_LOCAL_POINTER.pattern.replace("double", "(?:%s)" % "|".join(map(re.escape, wide))), local, text)
    for _ in range(2):
        text = _BARE_POINTER.sub(lambda m: f"{m.group('lead')}gpuwm_w64{m.group('rest')}", text)
        if wide:
            text = re.sub(_BARE_POINTER.pattern.replace("double", "(?:%s)" % "|".join(map(re.escape, wide))),
                          lambda m: f"{m.group('lead')}gpuwm_w64{m.group('rest')}", text)
    # a null pointer points at nobody's words, so it is one of the binary32 word
    text = re.sub(rf"(\(\s*(?:const\s+)?)(?:{names})(\s*\*\s*\)\s*(?:nullptr|NULL|0)\b)", r"\1float\2", text)
    # a name for a pointer to binary64 words is how a kernel hands the host's array on (satmedmf's table)
    text = _POINTER_NAME.sub(r"\g<lead>gpuwm_w64\g<rest>", text)
    # memory reached by a cast was laid out by the host, or is handed on to a pointer that may have been
    text, casts = re.subn(rf"(?P<open>\(\s*(?:const\s+)?|_cast\s*<\s*(?:const\s+)?)(?:{names})(?P<close>\s*\*\s*[)>])",
                          r"\g<open>gpuwm_w64\g<close>", text)
    if casts:
        report["pointer_casts"] = casts
    return text


_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"\n]+)"[^\n]*$', re.M)


def expand_includes(source: str, options=()) -> str:
    """``source`` with each quoted include found under its ``-I`` folders written out once, as the preprocessor does
    for a ``#pragma once`` header: a header left as an include keeps its binary64 text."""
    from pathlib import Path
    folders, take = [], False
    for option in options or ():
        if take:
            folders.append(option)
            take = False
        elif option in ("-I", "--include-path"):
            take = True
        elif option.startswith("-I"):
            folders.append(option[2:])
        elif option.startswith("--include-path="):
            folders.append(option.split("=", 1)[1])
    if not folders or not _INCLUDE.search(source):
        return source
    seen = set()

    def expand(text, here):
        def one(m):
            for folder in ([here] if here is not None else []) + [Path(f) for f in folders]:
                path = (folder / m.group(1)).resolve()
                if path.is_file():
                    if path in seen:
                        return ""
                    seen.add(path)
                    return expand(path.read_text(encoding="utf-8"), path.parent)
            return m.group(0)
        return _INCLUDE.sub(one, re.sub(r"^[ \t]*#[ \t]*pragma[ \t]+once[^\n]*$", "", text, flags=re.M))
    return expand(source, None)


def _literal(number: str, report: dict) -> str:
    value = float.fromhex(number) if number[:2] in ("0x", "0X") else float(number)
    if value != 0.0 and abs(value) < FLT_MIN:
        report.setdefault("clamped", []).append(number)
        return "1.17549435e-38f"
    if abs(value) > FLT_MAX:
        report.setdefault("clamped", []).append(number)
        return "3.40282347e38f"
    if number[:2] in ("0x", "0X"):
        # a hexadecimal literal with more than 24 bits is refused as inexact: write the nearest binary32 number
        return struct.unpack("<f", struct.pack("<f", value))[0].hex() + "f"
    return number + "f"


#: ``std::exp(x)`` was renamed to ``std::expf(x)``; CUDA's binary32 functions are global.
_STD_PREFIX = re.compile(r"\bstd::(?=(?:%s)\s*\()" % "|".join(sorted(
    {f for f, _ in _LIBM.values()} | {_INTRINSICS[n] for n in _CALL_ONLY if n in _INTRINSICS}, key=len, reverse=True)))


def _retype(text: str, report: dict) -> str:
    text = re.sub(r"\blong\s+double\b", "double", text)
    # "#define SL(x) (x##f)" suffixes a literal this pass has already suffixed
    text = re.sub(r"(\b[A-Za-z_]\w*)\s*##\s*[fF]\b", r"\1", text)
    # inside a kernel an explicit <double> argument names the type of the host's array
    text = re.sub(r"\b([A-Za-z_]\w*_impl)<double\b", r"\1<gpuwm_w64", text)
    defined = {m.group("name") for m in _functions(text).finditer(text)}
    defined |= set(re.findall(r"#\s*define\s+([A-Za-z_]\w*)\(", text))

    def one(m):
        if m.group("num") is not None:
            return _literal(m.group("num"), report) if not m.group("suf") or m.group("suf") in "lL" else m.group(0)
        name = m.group("id")
        if name is None:
            return m.group(0)
        if name == "double":
            return "float"
        if name in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[name]
        if name not in _INTRINSICS or name in defined:
            return name
        start = m.start()
        if name in _CALL_ONLY:
            rest = text[m.end():m.end() + 8].lstrip()
            if not rest.startswith("("):
                line = text[text.rfind("\n", 0, start) + 1:start]
                # "#define TSIN sinf" names the function without calling it
                if not (re.match(r"\s*#\s*define\s+\w+\s+$", line) and text[m.end():m.end() + 1] in ("\n", "")):
                    return name
            before = text[max(0, start - 8):start].rstrip()
            if before.endswith((".", "->")) or (before.endswith("::") and not before.endswith("std::")):
                return name
        return _INTRINSICS[name]
    text = _TOKEN.sub(one, text)
    return _STD_PREFIX.sub("", text)


def _drop_duplicate_overloads(original: str, text: str, report: dict) -> str:
    """An overload pair ``f(double)`` and ``f(float)`` is one function after the rewrite: keep the binary32 one.
    So is a template's pair of specializations."""
    same = {m.group("n1") or m.group("n2") or m.group("n3") for m in _ALIAS.finditer(original)}

    def key(params, one_word=True):
        types = []
        for p in params.split(","):
            words = re.findall(r"[A-Za-z_]\w*|[&*]", p)
            words = [("float" if one_word and (w in same or w == "double") else w) for w in words
                     if w not in ("const", "__restrict__", "restrict", "volatile")]
            if words:
                types.append(" ".join(words[:-1] if len(words) > 1 and re.match(r"[A-Za-z_]", words[-1]) else words))
        return tuple(types)

    def spelled(m):
        # the words of its types: a declaration may name an argument differently from the definition it announces
        return (" ".join(re.findall(r"[A-Za-z_]\w*|[&*]", re.sub(r"\bconst\b", " ", m.group("type")))),
                *key(m.group("params"), one_word=False))

    def rank(m):
        """Lower is kept: a binary32 definition, then a binary64 one, then a deleted overload."""
        return (2 if "delete" in m.group("body") else 0) + bool(
            re.search(r"\b(?:double%s)\b" % "".join("|" + re.escape(n) for n in same_wide),
                      m.group("params") + m.group("type")))
    same_wide = {m.group("n1") or m.group("n2") or m.group("n3") for m in _ALIAS.finditer(original)
                 if "double" in (m.group("t1") or m.group("t2") or m.group("t3") or "")}
    order = {}
    for m in _functions(original).any.finditer(original):
        order.setdefault((m.group("name"), key(m.group("params"))), []).append((rank(m), spelled(m)))
    kept_spelling = {}
    for k, rows in order.items():
        if len({sp for _r, sp in rows}) > 1:
            kept_spelling[k] = min(rows, key=lambda row: row[0])[1]
    count, out, pos = {}, [], 0
    for m in _functions(text).any.finditer(text):
        k = (m.group("name"), key(m.group("params")))
        if k not in kept_spelling:
            continue
        n = count.get(k, 0)
        count[k] = n + 1
        rows = order[k]
        if n < len(rows) and rows[n][1] != kept_spelling[k] and m.start() >= pos:
            end = _match_brace(text, m.end() - 1) if m.group("body") == "{" else m.end()
            head = _TEMPLATE_HEAD.search(text[pos:m.start()])
            out.append(text[pos:pos + head.start()] if head else text[pos:m.start()])
            pos = end
            report.setdefault("overloads", []).append(m.group("name"))
    out.append(text[pos:])
    text = "".join(out)
    # template <> struct M<double> {...}; beside template <> struct M<float> {...};
    special = re.compile(r"template\s*<\s*>\s*(?:struct|class)\s+([A-Za-z_]\w*)\s*<\s*(double|float)\s*>\s*\{")
    kinds = [(m.group(1), m.group(2)) for m in special.finditer(original)]
    after = list(special.finditer(text))
    if len(after) == len(kinds):
        for (name, word), m in list(zip(kinds, after))[::-1]:
            if word == "double" and (name, "float") in kinds:
                end = _match_brace(text, m.end() - 1)
                tail = re.match(r"\s*;", text[end:])
                text = text[:m.start()] + text[end + (tail.end() if tail else 0):]
                report.setdefault("overloads", []).append(name)
    return text


def needs_rewrite(source: str) -> bool:
    if MARKER in source:
        return False
    text = strip_comments(source)
    return bool(re.search(r"\b(?:double|doublereal|M_PI|DBL_\w+|__d\w+_r[nzud])\b", text)
                or any(m.group("num") is not None and not m.group("suf") for m in _TOKEN.finditer(text))
                or re.search(r"\b(?:%s)\s*\(" % "|".join(sorted(_CALL_ONLY)), text))


def rewrite_report(source: str, options=()) -> tuple[str, dict]:
    """The binary32 form of ``source`` and what was done to it."""
    report: dict = {}
    given, source = source, expand_includes(source, options)
    if not needs_rewrite(source):
        return given, report
    text = _drop_strict_entries(strip_comments(source), report)
    text = _atomic_max(text, report)
    text = re.sub(r"(\b\w+\s*\[[^\[\]]+\])\s*=\s*__longlong_as_double\s*\(\s*\(long long\)\s*(\w+)\s*\)\s*;",
                  r"gpuwm_store_bits(&\1, \2);", text)
    text = _NAMESPACED_LIBM.sub(lambda m: _LIBM[m.group(1)][0] + "(", text)
    text = _plain_branch(_keep_views(_keep_slot_storage(text)))
    found = _WIDE_CONSTRUCTOR.search(text)
    if found:
        report["tricks_left"] = [found.group("name")]
        raise BitCodeLeft(f"{found.group('name')} is built on a binary64 work array")
    text = _fold_bits(text)
    text = _replace_shims(text, report)
    text = _drop_dead_namespaces(text, report)
    text = _drop_dead_tricks(text, report)
    text = re.sub(r"\blong\s+double\b", "double", text)
    text, wide = _aliases(text, report)
    text = _widths(text, report, wide)
    text = _drop_wide_specializations(_entries_over_templates(text, report))
    text = _split_out_pointer_pairs(text, report)
    text = _pointers(text, report, wide)
    original = text
    text = _retype(text, report)
    text = _drop_duplicate_overloads(original, text, report)
    return PRELUDE + text, report


def rewrite(source: str, options=()) -> str:
    return rewrite_report(source, options)[0]
