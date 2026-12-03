"""Single-source f32 -> binary64 (f64) CUDA kernel generator for MPAS v8.4.1 / GFS v17.

Takes the EXACT CUDA source strings from the shipped ``woof.hex`` modules (ZERO hand
copies of kernel bodies, ZERO modifications to shipped ``woof.hex`` files or default
f32 byte-identity) and mechanically transforms them to pure IEEE-754 ``binary64``
(``double``), compiled with strict IEEE-754 NVRTC flags:
    ``--fmad=false --ftz=false --prec-div=true --prec-sqrt=true -std=c++17``

Key design guarantees:
  1. Single source of truth: every kernel body comes directly from the shipped
     ``woof.hex`` module source strings at transform time.
  2. Exact IEEE-754 binary64 helpers replacing ``CUDA_FTZ_HELPERS`` (``cuda_fp32.py``)
     and ``CUDA_NATIVE_POWF`` (``native_powf.py``), with ``MPAS_FTZ_FALLBACK_ENABLED=0``.
  3. Audited semantic rewrites for EVERY f32 bit-manipulation / DAZ / FTZ / sign-bit
     site across all shipped modules (zero naive 32-bit mask truncation on 64-bit words!).
  4. Comment-, string-, and hex-literal-safe tokenizer for ``float`` -> ``double``,
     single-precision math intrinsics -> ``double`` math, and float literal suffixes.
  5. Strict post-transform static audit asserting ZERO leftover f32 arithmetic/bitop
     hazards before NVRTC compilation.
"""

from __future__ import annotations

#: Read by woof.hex.cuda_backend.aot_build: the opt-in --check-precision f64 comparison builds each binary64 twin
#: from a shipped kernel string at its first launch (f64_kernel_gen), so the ahead-of-time pack does not hold them.
#: THE BREAKAGE THIS PREVENTS: this module's cache forwards raw_kernel/raw_kernels with run-time sources, the
#: inventory could not resolve them, and every wheel inventory (four G0 tests) failed on it.
AOT_FIRST_USE_ONLY = "opt-in --check-precision f64: binary64 twins generated from the shipped kernels at their first launch"

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Sequence

from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
from woof.hex.native_powf import CUDA_NATIVE_POWF

__all__ = [
    "F64_CUPY_CACHE_DIR",
    "F64_MPAS_HELPERS",
    "F64_NATIVE_POWF",
    "F64_NVRTC_OPTIONS",
    "SHIPPED_CUDA_MODULES",
    "TransformAudit",
    "F64TransformError",
    "F64KernelCache",
    "transform_f32_to_f64",
    "transform_cuda_f32_to_f64",
    "compile_f64_module",
    "compile_f64_kernel",
]

#: where the binary64 modules are cached: None is the process's own CuPy cache (CUPY_CACHE_DIR, or CuPy's default
#: under the home directory), left as it is. The binary64 sources have their own text and options, so they never
#: meet a binary32 entry there. A caller may name a directory; only then is CUPY_CACHE_DIR set to it.
F64_CUPY_CACHE_DIR: str | None = None

F64_NVRTC_OPTIONS: tuple[str, ...] = (
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "-std=c++17",
)

# Exact IEEE-754 binary64 replacement for woof.hex.cuda_fp32.CUDA_FTZ_HELPERS.
# Uses CUDA round-to-nearest-even double intrinsics (__dadd_rn, __dsub_rn,
# __dmul_rn, __ddiv_rn, __dsqrt_rn) and disables all FP32 FTZ/DAZ fallback paths.
F64_MPAS_HELPERS = r"""
#ifndef MPAS_FTZ_FALLBACK_ENABLED
#define MPAS_FTZ_FALLBACK_ENABLED 0
#endif

__device__ __forceinline__ unsigned int mpas_f32_magnitude_bits(
    const double value)
{
    (void)value;
    return 0u;
}

__device__ __forceinline__ bool mpas_is_subnormal_f32(const double value)
{
    (void)value;
    return false;
}

__device__ __forceinline__ double mpas_f32_to_f64_ieee(const double value)
{
    return value;
}

__device__ __forceinline__ double mpas_f64_to_f32_ieee(const double value)
{
    return value;
}

__device__ __forceinline__ double mpas_add(
    const double left, const double right)
{
    return __dadd_rn(left, right);
}

__device__ __forceinline__ double mpas_sub(
    const double left, const double right)
{
    return __dsub_rn(left, right);
}

__device__ __forceinline__ double mpas_mul(
    const double left, const double right)
{
    return __dmul_rn(left, right);
}

__device__ __forceinline__ double mpas_div(
    const double left, const double right)
{
    return __ddiv_rn(left, right);
}

__device__ __forceinline__ double mpas_sqrt(const double value)
{
    return __dsqrt_rn(value);
}

__device__ __forceinline__ double mpas_abs(const double value)
{
    return fabs(value);
}

__device__ __forceinline__ double mpas_copysign(
    const double magnitude, const double sign)
{
    return copysign(magnitude, sign);
}

__device__ __forceinline__ double mpas_min(
    const double left, const double right)
{
    return fmin(left, right);
}

__device__ __forceinline__ double mpas_max(
    const double left, const double right)
{
    return fmax(left, right);
}

__device__ __forceinline__ double mpas_fma(
    const double a, const double b, const double c)
{
    return fma(a, b, c);
}
"""

# Exact IEEE-754 binary64 replacement for woof.hex.native_powf.CUDA_NATIVE_POWF.
F64_NATIVE_POWF = r"""
__device__ __forceinline__ double mpas_native_powf_positive(
    const double x, const double power)
{
    return pow(x, power);
}
"""

# Exact IEEE-754 binary64 replacement for the 4 prep bit-helpers in
# woof.hex.cuda_physics_prep_v841 (preserves prep_positive_q_bits_v841 in 64-bit
# so validate_prep_v841_f32 checks exact 64-bit bit patterns!).
_F64_PREP_HELPERS = r"""__device__ __forceinline__ unsigned long long prep_positive_q_bits_v841(
    const double raw)
{
    const unsigned long long bits =
        (unsigned long long)__double_as_longlong(raw);
    return (bits & 0x8000000000000000ULL) == 0ULL ? bits : 0ULL;
}

__device__ __forceinline__ double prep_positive_q_v841(const double raw)
{
    return __longlong_as_double((long long)prep_positive_q_bits_v841(raw));
}

__device__ __forceinline__ bool prep_finite_bits_v841(const double raw)
{
    return isfinite(raw);
}

__device__ __forceinline__ bool prep_negative_nonzero_bits_v841(
    const double raw)
{
    return signbit(raw) && raw != 0.0;
}"""

# All shipped hexcore CUDA modules and their source string attributes.
# Covers all 11 primary dycore/mixing/handover modules + recovery + acoustic/transport
# base modules + rrfs/partition helpers (100% superset of all live kernels).
SHIPPED_CUDA_MODULES: tuple[tuple[str, str], ...] = (
    ("woof.hex.cuda_driver", "_CUDA_SOURCE"),
    ("woof.hex.cuda_driver", "CUDA_V841_PHYSICS_DRIVER_SOURCE"),
    ("woof.hex.cuda_dynamics_v841", "_CUDA_SOURCE"),
    ("woof.hex.cuda_horizontal_v841", "_CUDA_SOURCE"),
    ("woof.hex.cuda_horizontal", "_CUDA_SOURCE"),
    ("woof.hex.cuda_horizontal", "_SCALING_GNU_SOURCE"),
    ("woof.hex.cuda_acoustic_v841", "_CUDA_SOURCE"),
    ("woof.hex.cuda_acoustic", "_CUDA_SOURCE"),
    ("woof.hex.cuda_transport_v841", "_CUDA_SOURCE"),
    ("woof.hex.cuda_transport", "_CUDA_SOURCE"),
    ("woof.hex.cuda_physics_v841", "_CUDA_SOURCE"),
    ("woof.hex.cuda_physics_v841", "_MPAS_V842_SOURCE"),
    ("woof.hex.cuda_physics_prep_v841", "_CUDA_SOURCE"),
    ("woof.hex.cuda_physics_prep_v841", "_MPAS_NUMBER_CARRIERS_V842_SOURCE"),
    ("woof.hex.cuda_upper_damping_v841", "_CUDA_SOURCE"),
    ("woof.hex.lagged_heating_v841", "LAGGED_HEATING_SOURCE"),
    ("woof.hex.ad.external_tendency", "SOURCE"),
    ("woof.hex.cuda_backend.recovery", "RECOVERY_CUDA_SOURCE"),
    ("woof.hex.cuda_horizontal_rrfs", "_CUDA_SOURCE"),
    ("woof.hex.partition_overlap_v841", "_CUDA_SOURCE"),
    ("woof.hex.partition_overlap_v841", "_HORIZONTAL_SOURCE"),
)


class F64TransformError(RuntimeError):
    """Raised when single-source f32 -> f64 transformation encounters a hazard."""


@dataclass
class TransformAudit:
    """Exact accounting of every rewrite applied to a CUDA translation unit."""

    ftz_helpers_replaced: int = 0
    native_powf_replaced: int = 0
    prep_helpers_replaced: int = 0
    clamp_wsm6_rewritten: int = 0
    clamp_v842_rewritten: int = 0
    qv_signbit_rewritten: int = 0
    validate_prep_bitops_rewritten: int = 0
    int4_pack_adapted: int = 0
    u32_carrier_widened: int = 0
    template_f32_removed: int = 0
    fdividef_rewritten: int = 0
    float_tokens_converted: int = 0
    math_intrinsics_converted: int = 0
    float_literals_converted: int = 0
    leftover_hazards: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ftz_helpers_replaced": self.ftz_helpers_replaced,
            "native_powf_replaced": self.native_powf_replaced,
            "prep_helpers_replaced": self.prep_helpers_replaced,
            "clamp_wsm6_rewritten": self.clamp_wsm6_rewritten,
            "clamp_v842_rewritten": self.clamp_v842_rewritten,
            "qv_signbit_rewritten": self.qv_signbit_rewritten,
            "validate_prep_bitops_rewritten": self.validate_prep_bitops_rewritten,
            "int4_pack_adapted": self.int4_pack_adapted,
            "u32_carrier_widened": self.u32_carrier_widened,
            "template_f32_removed": self.template_f32_removed,
            "fdividef_rewritten": self.fdividef_rewritten,
            "float_tokens_converted": self.float_tokens_converted,
            "math_intrinsics_converted": self.math_intrinsics_converted,
            "float_literals_converted": self.float_literals_converted,
            "leftover_hazards": list(self.leftover_hazards),
        }


# Single-precision math intrinsics -> exact IEEE-754 double equivalents.
_MATH_INTRINSIC_MAP: dict[str, str] = {
    "fminf": "fmin",
    "fmaxf": "fmax",
    "sqrtf": "sqrt",
    "powf": "pow",
    "fabsf": "fabs",
    "expf": "exp",
    "exp2f": "exp2",
    "expm1f": "expm1",
    "logf": "log",
    "log2f": "log2",
    "log10f": "log10",
    "log1pf": "log1p",
    "sinf": "sin",
    "cosf": "cos",
    "tanf": "tan",
    "asinf": "asin",
    "acosf": "acos",
    "atanf": "atan",
    "atan2f": "atan2",
    "sinhf": "sinh",
    "coshf": "cosh",
    "tanhf": "tanh",
    "floorf": "floor",
    "ceilf": "ceil",
    "rintf": "rint",
    "roundf": "round",
    "truncf": "trunc",
    "copysignf": "copysign",
    "fmaf": "fma",
    "cbrtf": "cbrt",
    "hypotf": "hypot",
    "erff": "erf",
    "erfcf": "erfc",
    "fmodf": "fmod",
    "ldexpf": "ldexp",
    "rsqrtf": "rsqrt",
    "__frsqrt_rn": "rsqrt",
    "__fsqrt_rn": "sqrt",
    "__fsqrt_rz": "__dsqrt_rz",
    "__fsqrt_ru": "__dsqrt_ru",
    "__fsqrt_rd": "__dsqrt_rd",
    "__fadd_rn": "__dadd_rn",
    "__fadd_rz": "__dadd_rz",
    "__fadd_ru": "__dadd_ru",
    "__fadd_rd": "__dadd_rd",
    "__fsub_rn": "__dsub_rn",
    "__fsub_rz": "__dsub_rz",
    "__fsub_ru": "__dsub_ru",
    "__fsub_rd": "__dsub_rd",
    "__fmul_rn": "__dmul_rn",
    "__fmul_rz": "__dmul_rz",
    "__fmul_ru": "__dmul_ru",
    "__fmul_rd": "__dmul_rd",
    "__fdiv_rn": "__ddiv_rn",
    "__fdiv_rz": "__ddiv_rz",
    "__fdiv_ru": "__ddiv_ru",
    "__fdiv_rd": "__ddiv_rd",
    "__fmaf_rn": "fma",
    "__fmaf_rz": "__fma_rz",
    "__fmaf_ru": "__fma_ru",
    "__fmaf_rd": "__fma_rd",
    "__sinf": "sin",
    "__cosf": "cos",
    "__tanf": "tan",
    "__expf": "exp",
    "__exp10f": "exp10",
    "__logf": "log",
    "__log2f": "log2",
    "__log10f": "log10",
    "__powf": "pow",
    "__double2float_rn": "(double)",
}

_TYPE_TOKEN_MAP: dict[str, str] = {
    "float": "double",
    "float2": "double2",
    "float3": "double3",
    "float4": "double4",
    "make_float2": "make_double2",
    "make_float3": "make_double3",
    "make_float4": "make_double4",
}

# Precompiled regexes for audited bit-level f32 idioms.
_RE_PREP_HELPERS = re.compile(
    r"__device__\s+__forceinline__\s+unsigned\s+int\s+prep_positive_q_bits_v841"
    r"[\s\S]*?&&\s*\(bits\s*&\s*0x7fffffffu\)\s*!=\s*0u;\s*\}"
)

_RE_CLAMP_WSM6_BODY = re.compile(
    r"const\s+unsigned\s+int\s+bits\s*=\s*__float_as_uint\(values\[i\]\);\s*"
    r"const\s+unsigned\s+int\s+magnitude\s*=\s*bits\s*&\s*0x7fffffffu;\s*"
    r"if\s*\(magnitude\s*>=\s*0x7f800000u\)\s*\{\s*"
    r"atomicExch\(invalid,\s*1\);\s*"
    r"return;\s*"
    r"\}"
    r"[\s\S]*?"
    r"if\s*\(apply_clamp\s*!=\s*0\s*&&\s*\(bits\s*&\s*0x80000000u\)\s*!=\s*0u\)\s*"
    r"values\[i\]\s*=\s*__uint_as_float\(0u\);"
)

# cuda_physics_v841.py clamp_mpas_scalars_v842_f32 (Fortran WHERE (< 0): clamps
# negative finite/inf/subnormal to +0 while preserving -0.0 and NaN).
_RE_CLAMP_V842_BODY = re.compile(
    r"const\s+unsigned\s+int\s+word\s*=\s*__float_as_uint\(([^)]+)\);\s*"
    r"const\s+unsigned\s+int\s+magnitude\s*=\s*word\s*&\s*0x7fffffffu;\s*"
    r"if\s*\(\(word\s*&\s*0x80000000u\)\s*&&\s*magnitude\s*!=\s*0u\s*&&\s*magnitude\s*<=\s*0x7f800000u\)\s*"
    r"([^;]+)=\s*0\.0f;"
)

# recover_wsm6_v841_f32 & lagged_theta_m_rate_v842_f32 sign-bit qv check.
_RE_QV_SIGNBIT = re.compile(
    r"const\s+unsigned\s+int\s+qv_bits\s*=\s*__float_as_uint\(([^)]+)\);\s*"
    r"const\s+float\s+qv_coupled\s*=\s*"
    r"\(qv_bits\s*&\s*0x80000000u\)\s*!=\s*0u\s*\?\s*0\.0f\s*:\s*([^;]+);"
)

# validate_prep_v841_f32 expected bit comparison + signbit check.
_RE_PREP_EXPECTED = re.compile(
    r"const\s+unsigned\s+int\s+expected\s*=\s*prep_positive_q_bits_v841\(raw\);"
)
_RE_PREP_VAL_EQ_EXPECTED = re.compile(
    r"__float_as_uint\(([^)]+)\)\s*!=\s*expected\b"
)
_RE_SIGNBIT_CHECK = re.compile(
    r"\(__float_as_uint\(([^)]+)\)\s*&\s*0x80000000u\)\s*!=\s*0u"
)
# Exact-bit equality comparisons between two float values in validate_prep_v841_f32
# and geometry seal checks: __float_as_uint(A) != __float_as_uint(B)
_RE_FLOAT_AS_UINT_PAIR = re.compile(
    r"__float_as_uint\(([^()]+(?:\([^()]*\)[^()]*)*)\)\s*([!=]=)\s*__float_as_uint\(([^()]+(?:\([^()]*\)[^()]*)*)\)"
)

# cuda_horizontal_v841.py int4 stencil packing -> pure binary64 WFilterFactor64 struct
# (eliminates all 32-bit float rounding on w-filter geometry factors; paired with 24-byte
# allocation in F64ComparisonShadow._w_mixing_geometry_v841).
_W_FILTER_STRUCT_DECL = (
    "struct WFilterFactor64 { int x; int y; int z; int pad; double w; };\n"
)
_RE_WFILTER_INT4_PTR = re.compile(r"\bint4\s*\*\s*factors\b")
_RE_WFILTER_INT4_STENCIL = re.compile(r"\bconst\s+int4\s+stencil\s*=\s*factors\[")
_RE_WFILTER_MAKE_ZERO = re.compile(r"make_int4\(\s*0\s*,\s*0\s*,\s*0\s*,\s*0\s*\)")
_RE_WFILTER_MAKE_VAL = re.compile(
    r"make_int4\(\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*__float_as_int\(([^)]+)\)\s*\)"
)
_RE_WFILTER_UNPACK = re.compile(r"__int_as_float\(\s*stencil\.w\s*\)")
_RE_SATURATEF = re.compile(r"\b__saturatef\s*\(([^()]+(?:\([^()]*\)[^()]*)*)\)")

# cuda_backend/recovery.py explicit <float> template specializations that would
# collide with existing <double> specializations or generic <T> definitions.
_RE_TEMPLATE_FLOAT_SPEC = re.compile(
    r"^[ \t]*template\s*<\s*>\s*__device__\s+__forceinline__\s+float\s+\w+\s*<\s*float\s*>[^\n]*\n?",
    re.MULTILINE,
)

# Single-pass lexer tokenizing C++/CUDA source while preserving comments, strings,
# and hex integer literals verbatim.
_CUDA_TOKEN_RE = re.compile(
    r"(?P<block_comment>/\*[\s\S]*?\*/)"
    r"|(?P<line_comment>//[^\n]*)"
    r"|(?P<string>\"(?:\\.|[^\"\\])*\")"
    r"|(?P<char>'(?:\\.|[^'\\])*')"
    r"|(?P<hex_float>0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+[fF]?)"
    r"|(?P<hex_int>0[xX][0-9a-fA-F]+[uUlL]*)"
    r"|(?P<float_lit>(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?[fF]|\d+[eE][+-]?\d+[fF])"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
)

_STRIP_COMMENTS_STRINGS_RE = re.compile(
    r"/\*[\s\S]*?\*/|//[^\n]*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'"
)

# Sentinel placeholder so explicitly audited __float_as_int((float)(...)) survives
# Pass 4 without turning (float) into (double) and passes Pass 5 audit cleanly.
_SENTINEL_INT4_FLOAT_CAST = "__HEX_F64_KEEP_INT4_F32_CAST__"


def _rewrite_fdividef(src: str) -> tuple[str, int]:
    """Rewrite __fdividef(a, b) -> ((a) / (b)) with balanced parentheses."""
    count = 0
    needle = "__fdividef("
    out: list[str] = []
    pos = 0
    n = len(src)
    while True:
        idx = src.find(needle, pos)
        if idx == -1:
            out.append(src[pos:])
            break
        out.append(src[pos:idx])
        i = idx + len(needle)
        depth = 1
        comma_pos = -1
        while i < n and depth > 0:
            ch = src[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "," and depth == 1 and comma_pos == -1:
                comma_pos = i
            i += 1
        if depth != 0 or comma_pos == -1:
            raise F64TransformError(f"Unbalanced __fdividef( at offset {idx}")
        arg1 = src[idx + len(needle):comma_pos].strip()
        arg2 = src[comma_pos + 1:i].strip()
        out.append(f"(({arg1}) / ({arg2}))")
        pos = i + 1
        count += 1
    return "".join(out), count


def _widen_prep_numbers_u32(src: str) -> tuple[str, int]:
    """Widen prep_numbers_v842_u32 raw word copies from 32-bit to 64-bit."""
    if "prep_numbers_v842_u32" not in src:
        return src, 0
    m = re.search(
        r"(__global__\s+void\s+prep_numbers_v842_u32\s*\([\s\S]*?\n\})",
        src,
    )
    if not m:
        return src, 0
    block = m.group(1)
    widened = block.replace("unsigned int *", "unsigned long long *")
    widened = widened.replace("=0u;", "=0ULL;")
    widened = widened.replace("= 0u;", "= 0ULL;")
    return src[:m.start(1)] + widened + src[m.end(1):], 1


def _strip_comments_and_strings(src: str) -> str:
    return _STRIP_COMMENTS_STRINGS_RE.sub(" ", src)


def _audit_transformed_source(f64_src: str) -> list[str]:
    """Return a list of any leftover f32 arithmetic/bitop hazards in f64_src."""
    hazards: list[str] = []
    code = _strip_comments_and_strings(f64_src)

    for forbidden in (
        "__float_as_uint",
        "__uint_as_float",
        "__float_as_int",
        "__int_as_float",
        "__fdividef",
        "__frsqrt_rn",
        "__fsqrt_rn", "__fsqrt_rz", "__fsqrt_ru", "__fsqrt_rd",
        "__fadd_rn", "__fadd_rz", "__fadd_ru", "__fadd_rd",
        "__fsub_rn", "__fsub_rz", "__fsub_ru", "__fsub_rd",
        "__fmul_rn", "__fmul_rz", "__fmul_ru", "__fmul_rd",
        "__fdiv_rn", "__fdiv_rz", "__fdiv_ru", "__fdiv_rd",
        "__fmaf_rn", "__fmaf_rz", "__fmaf_ru", "__fmaf_rd",
        "__sinf",
        "__cosf",
        "__tanf",
        "__expf",
        "__exp10f",
        "__logf",
        "__log2f",
        "__log10f",
        "__powf",
        "__saturatef",
        "__double2float_rn",
        "0x7f800000",
        "0x7fffffff",
        "0x80000000u",
    ):
        if forbidden in code:
            hazards.append(f"forbidden token remaining: {forbidden}")

    if re.search(r"\bfloat\b", code):
        hazards.append("leftover standalone `float` type token")

    for fn in _MATH_INTRINSIC_MAP:
        if re.search(rf"\b{re.escape(fn)}\s*\(", code):
            hazards.append(f"leftover f32 math intrinsic: {fn}()")

    # Check for leftover decimal float literals ending in f/F (ignoring hex ints).
    for m in _CUDA_TOKEN_RE.finditer(code):
        if m.lastgroup == "float_lit":
            hazards.append(f"leftover f32 literal: {m.group(0)}")
            break

    return hazards


def transform_f32_to_f64(
    source: str,
    *,
    strict_audit: bool = True,
) -> tuple[str, TransformAudit]:
    """Mechanically transform a shipped hexcore f32 CUDA source string to binary64.

    Returns ``(f64_source, audit)``. Raises :class:`F64TransformError` when
    ``strict_audit=True`` and any un-audited f32 arithmetic/bitop hazard remains.
    """
    audit = TransformAudit()
    s = source

    # Pass 1: Replace CUDA_FTZ_HELPERS (cuda_fp32.py) with exact binary64 helpers.
    if CUDA_FTZ_HELPERS in s:
        audit.ftz_helpers_replaced = s.count(CUDA_FTZ_HELPERS)
        s = s.replace(CUDA_FTZ_HELPERS, F64_MPAS_HELPERS)

    # Pass 2: Replace CUDA_NATIVE_POWF (native_powf.py) with exact binary64 pow().
    if CUDA_NATIVE_POWF in s:
        audit.native_powf_replaced = s.count(CUDA_NATIVE_POWF)
        s = s.replace(CUDA_NATIVE_POWF, F64_NATIVE_POWF)

    # Pass 3: Rewrite every audited f32 bit-manipulation / DAZ / FTZ idiom cleanly.
    # 3a. cuda_physics_prep_v841.py 4 bit-helpers.
    s, n = _RE_PREP_HELPERS.subn(_F64_PREP_HELPERS, s)
    audit.prep_helpers_replaced += n

    # 3b. cuda_physics_v841.py clamp_wsm6_v841_f32 body.
    s, n = _RE_CLAMP_WSM6_BODY.subn(
        "const double raw_val = values[i];\n"
        "    if (!isfinite(raw_val)) {\n"
        "        atomicExch(invalid, 1);\n"
        "        return;\n"
        "    }\n"
        "    if (apply_clamp != 0 && signbit(raw_val))\n"
        "        values[i] = 0.0;",
        s,
    )
    audit.clamp_wsm6_rewritten += n

    # 3c. cuda_physics_v841.py clamp_mpas_scalars_v842_f32 (Fortran WHERE (< 0)).
    s, n = _RE_CLAMP_V842_BODY.subn(
        r"if (\1 < 0.0)\n            \2= 0.0;",
        s,
    )
    audit.clamp_v842_rewritten += n

    # 3d. recover_wsm6_v841_f32 & lagged_theta_m_rate_v842_f32 sign-bit qv check.
    s, n = _RE_QV_SIGNBIT.subn(
        r"const double qv_coupled = signbit(\1) ? 0.0 : \2;",
        s,
    )
    audit.qv_signbit_rewritten += n

    # 3e. validate_prep_v841_f32 and geometry-seal bitwise checks.
    s, n1 = _RE_PREP_EXPECTED.subn(
        "const unsigned long long expected = prep_positive_q_bits_v841(raw);", s
    )
    s, n2 = _RE_PREP_VAL_EQ_EXPECTED.subn(
        r"(unsigned long long)__double_as_longlong(\1) != expected", s
    )
    s, n3 = _RE_SIGNBIT_CHECK.subn(r"signbit(\1)", s)
    s, n4 = _RE_FLOAT_AS_UINT_PAIR.subn(
        r"__double_as_longlong(\1) \2 __double_as_longlong(\3)", s
    )
    audit.validate_prep_bitops_rewritten += n1 + n2 + n3 + n4

    # 3f. cuda_horizontal_v841.py int4 stencil packing -> pure binary64 WFilterFactor64.
    if "w_filter_geometry_v841_f32" in s or "w_filter_lap2_v841_f32" in s:
        s, n_ptr = _RE_WFILTER_INT4_PTR.subn("WFilterFactor64* factors", s)
        s, n_st = _RE_WFILTER_INT4_STENCIL.subn("const WFilterFactor64 stencil = factors[", s)
        s, n_z = _RE_WFILTER_MAKE_ZERO.subn("WFilterFactor64{0, 0, 0, 0, 0.0}", s)
        s, n_v = _RE_WFILTER_MAKE_VAL.subn(r"WFilterFactor64{\1, \2, \3, 0, \4}", s)
        s, n_u = _RE_WFILTER_UNPACK.subn("stencil.w", s)
        if (n_ptr + n_st + n_z + n_v + n_u) > 0:
            s = _W_FILTER_STRUCT_DECL + s
            audit.int4_pack_adapted += n_v + n_u

    # 3f2. __saturatef(x) -> fmin(fmax((x), 0.0), 1.0)
    s, n_sat = _RE_SATURATEF.subn(r"fmin(fmax((\1), 0.0), 1.0)", s)
    audit.math_intrinsics_converted += n_sat

    # 3g. cuda_physics_prep_v841.py prep_numbers_v842_u32 raw word copy widening.
    s, n_u32 = _widen_prep_numbers_u32(s)
    audit.u32_carrier_widened += n_u32

    # 3h. cuda_backend/recovery.py duplicate <float> template specializations.
    s, n_tpl = _RE_TEMPLATE_FLOAT_SPEC.subn("", s)
    audit.template_f32_removed += n_tpl

    # 3i. __fdividef(a, b) -> ((a) / (b)).
    s, n_fdiv = _rewrite_fdividef(s)
    audit.fdividef_rewritten += n_fdiv

    # Pass 4: Comment-, string-, and hex-literal-safe token rewrite.
    out: list[str] = []
    pos = 0
    src_len = len(s)
    for m in _CUDA_TOKEN_RE.finditer(s):
        start, end = m.span()
        if start > pos:
            out.append(s[pos:start])
        kind = m.lastgroup
        tok = m.group(0)
        if kind in ("block_comment", "line_comment", "string", "char", "hex_int"):
            out.append(tok)
        elif kind == "hex_float":
            if tok.endswith(("f", "F")):
                out.append(tok[:-1])
                audit.float_literals_converted += 1
            else:
                out.append(tok)
        elif kind == "float_lit":
            out.append(tok[:-1])
            audit.float_literals_converted += 1
        elif kind == "ident":
            if tok in _TYPE_TOKEN_MAP:
                out.append(_TYPE_TOKEN_MAP[tok])
                audit.float_tokens_converted += 1
            elif tok in _MATH_INTRINSIC_MAP:
                # Only rewrite math intrinsics when actually invoked as a function.
                j = end
                while j < src_len and s[j] in " \t":
                    j += 1
                if j < src_len and s[j] == "(":
                    out.append(_MATH_INTRINSIC_MAP[tok])
                    audit.math_intrinsics_converted += 1
                else:
                    out.append(tok)
            else:
                out.append(tok)
        else:
            out.append(tok)
        pos = end
    if pos < src_len:
        out.append(s[pos:])

    result = "".join(out)

    # Pass 5: Strict post-transform static audit.
    audit.leftover_hazards = _audit_transformed_source(result)
    if strict_audit and audit.leftover_hazards:
        raise F64TransformError(
            "Leftover f32 hazards after transform: "
            + "; ".join(audit.leftover_hazards)
        )

    return result, audit


def transform_cuda_f32_to_f64(source: str, *, strict_audit: bool = True) -> str:
    """Convenience wrapper returning only the transformed binary64 CUDA source."""
    f64_src, _ = transform_f32_to_f64(source, strict_audit=strict_audit)
    return f64_src


def _sanitize_extra_options(extra_options: Sequence[str]) -> tuple[str, ...]:
    """Keep caller defines/includes (-D/-I) while enforcing strict IEEE-754 f64 flags."""
    blocked_prefixes = (
        "--fmad",
        "-fmad",
        "--ftz",
        "-ftz",
        "--prec-div",
        "-prec-div",
        "--prec-sqrt",
        "-prec-sqrt",
        "--use_fast_math",
        "-use_fast_math",
        "-std=",
        "--std=",
        "-DHEX_NUMERICS_FAST",
        "-DMPAS_FTZ_FALLBACK_ENABLED",
    )
    kept: list[str] = []
    for opt in extra_options:
        s = str(opt)
        if any(s.startswith(pfx) for pfx in blocked_prefixes):
            continue
        if s not in kept:
            kept.append(s)
    return (*F64_NVRTC_OPTIONS, *kept)


def _ensure_f64_cache_dir(cache_dir: str | Path | None) -> Path:
    """THE BREAKAGE THIS PREVENTS: the default was one machine's directory under /work, made and written into
    CUPY_CACHE_DIR on first use: on any other machine --check-precision f64 stopped on a permission error, or moved
    the whole process's kernel cache there."""
    if cache_dir is None:
        return Path(os.environ.get("CUPY_CACHE_DIR") or Path.home() / ".cupy" / "kernel_cache").expanduser()
    path = Path(cache_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    os.environ["CUPY_CACHE_DIR"] = str(path)
    return path


def compile_f64_module(
    source: str,
    *,
    cache_dir: str | Path | None = F64_CUPY_CACHE_DIR,
    extra_options: Sequence[str] = (),
    strict_audit: bool = True,
) -> tuple[Any, str, TransformAudit]:
    """Transform ``source`` to binary64 and compile a CuPy ``RawModule`` with IEEE-754 flags."""
    import cupy as cp

    _ensure_f64_cache_dir(cache_dir)
    f64_source, audit = transform_f32_to_f64(source, strict_audit=strict_audit)
    opts = _sanitize_extra_options(extra_options)
    module = cp.RawModule(code=f64_source, options=opts, backend="nvrtc")
    module.compile()
    return module, f64_source, audit


def compile_f64_kernel(
    source: str,
    kernel_name: str,
    *,
    cache_dir: str | Path | None = F64_CUPY_CACHE_DIR,
    extra_options: Sequence[str] = (),
    strict_audit: bool = True,
) -> Any:
    """Transform ``source`` to binary64, compile, and return ``kernel_name``."""
    module, _, _ = compile_f64_module(
        source,
        cache_dir=cache_dir,
        extra_options=extra_options,
        strict_audit=strict_audit,
    )
    return module.get_function(kernel_name)


class F64KernelCache:
    """Drop-in KernelCache-compatible cache compiling single-source f32 kernels as binary64.

    Intercepts ``raw_kernel(name, source, *, module_key, options=())`` and
    ``raw_kernels(...)``, transforms ``source`` via :func:`transform_f32_to_f64`,
    and compiles with strict IEEE-754 binary64 NVRTC options into ``cache_dir``.
    """

    def __init__(
        self,
        *,
        capability: Any = None,
        cache_dir: str | Path | None = F64_CUPY_CACHE_DIR,
        strict_audit: bool = True,
    ) -> None:
        self.capability = capability
        self._cache_dir_arg = cache_dir
        self.cache_directory = _ensure_f64_cache_dir(cache_dir)
        self.strict_audit = strict_audit
        self.base_options = F64_NVRTC_OPTIONS
        self._modules: dict[tuple[str, tuple[str, ...]], Any] = {}
        self._kernels: dict[tuple[str, tuple[str, ...], str], Any] = {}
        self._audits: dict[str, TransformAudit] = {}
        self._compiled_names: set[str] = set()

    def raw_kernel(
        self,
        name: str,
        source: str,
        *,
        module_key: str = "",
        options: Sequence[str] = (),
    ) -> Any:
        opts = _sanitize_extra_options(options)
        src_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        mod_key = (src_hash, opts)
        kern_key = (src_hash, opts, name)
        fn = self._kernels.get(kern_key)
        if fn is not None:
            return fn
        mod = self._modules.get(mod_key)
        if mod is None:
            mod, _, audit = compile_f64_module(
                source,
                cache_dir=self._cache_dir_arg,
                extra_options=opts,
                strict_audit=self.strict_audit,
            )
            self._modules[mod_key] = mod
            self._audits[module_key or src_hash] = audit
        fn = mod.get_function(name)
        self._kernels[kern_key] = fn
        self._compiled_names.add(name)
        return fn

    def raw_kernels(
        self,
        names: Sequence[str],
        source: str,
        *,
        module_key: str = "",
        options: Sequence[str] = (),
    ) -> dict[str, Any]:
        return {
            n: self.raw_kernel(n, source, module_key=module_key, options=options)
            for n in names
        }

    @property
    def compiled_kernel_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._compiled_names))

    def clear_memory_cache(self) -> None:
        self._modules.clear()
        self._kernels.clear()
        self._compiled_names.clear()


def run_self_check(*, compile_gpu: bool = False) -> dict[str, Any]:
    """Audit all shipped hexcore CUDA translation units (and optionally compile on GPU)."""
    import importlib
    total_units = 0
    total_kernels = 0
    failed = []
    for mod_name, attr_name in SHIPPED_CUDA_MODULES:
        mod = importlib.import_module(mod_name)
        src = getattr(mod, attr_name)
        f64_src, audit = transform_f32_to_f64(src, strict_audit=True)
        total_units += 1
        knames = re.findall(
            r"__global__\s+(?:[A-Za-z_][A-Za-z0-9_]*\s+)*void\s+([A-Za-z_][A-Za-z0-9_]*)",
            _strip_comments_and_strings(f64_src),
        )
        total_kernels += len(knames)
        if not knames:
            failed.append(f"{mod_name}.{attr_name}: 0 __global__ kernels found")
        if audit.leftover_hazards:
            failed.append(f"{mod_name}.{attr_name}: {audit.leftover_hazards}")
        if compile_gpu:
            compile_f64_module(src, strict_audit=True)
    return {
        "units": total_units,
        "kernels": total_kernels,
        "leftover_hazards": len(failed),
        "failed": failed,
        "compile_gpu": compile_gpu,
        "pass": (
            len(failed) == 0
            and total_units == len(SHIPPED_CUDA_MODULES)
            and total_kernels > 0
        ),
    }


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Verify f32 -> binary64 CUDA kernel generator")
    ap.add_argument("--check", action="store_true", help="Transform & statically audit all shipped CUDA units")
    ap.add_argument("--compile", action="store_true", help="Also NVRTC-compile every unit on GPU")
    ns = ap.parse_args()
    if not (ns.check or ns.compile):
        ap.error("pass --check (and optionally --compile)")
    res = run_self_check(compile_gpu=ns.compile)
    status = "PASS" if res["pass"] else "FAIL"
    print(
        f"f64_kernel_gen --check: {status}: {res['units']}/{len(SHIPPED_CUDA_MODULES)} shipped units, "
        f"{res['kernels']} kernels transformed, {res['leftover_hazards']} leftover f32 hazards"
        + (" (NVRTC compiled)" if res["compile_gpu"] else " (CPU static audit)"),
        flush=True,
    )
    if not res["pass"]:
        print(json.dumps(res, indent=2), flush=True)
        raise SystemExit(1)
