# SPDX-License-Identifier: Apache-2.0
"""Double-precision build of a released float32 CUDA source (text transform).

The transform turns every float into double, f-suffixed maths into the
generic overloads, float literals into decimal double literals, float32 PTX
in inline asm into float64, drops float/double overload pairs that became
identical, and replaces the bodies of helper functions that reinterpret float
bits (hand-written float32 maths routines) with the libm call they implement.
Whatever bit reinterpretation is left afterwards is reported, and the run
also compares the double build's output with the float32 output.
"""
import re

_FNS = ("sqrt exp exp2 exp10 expm1 log log2 log10 log1p pow sin cos tan asin acos atan atan2 sinh cosh "
        "tanh asinh acosh atanh cbrt rcbrt rsqrt fabs fmin fmax floor ceil trunc round rint nearbyint fmod "
        "remainder copysign erf erfc erfinv tgamma lgamma hypot fma ldexp frexp modf fdim").split()
_BITS = re.compile(r"__(?:float_as_u?int|u?int_as_float|float2half|half2float)\b|reinterpret_cast<\s*(?:const\s+)?u?int(?:32_t)?\s*\*|\bunion\b")
_OPS = [("log10", 1), ("log1p", 1), ("log2", 1), ("expm1", 1), ("exp10", 1), ("exp2", 1), ("atan2", 2),
        ("pow", 2), ("exp", 1), ("log", 1), ("atan", 1), ("asin", 1), ("acos", 1), ("sinh", 1),
        ("cosh", 1), ("tanh", 1), ("sin", 1), ("cos", 1), ("tan", 1), ("cbrt", 1), ("rsqrt", 1),
        ("sqrt", 1), ("erfc", 1), ("erf", 1), ("fmod", 2), ("hypot", 2), ("floor", 1), ("ceil", 1),
        ("round", 1), ("trunc", 1), ("tgamma", 1), ("lgamma", 1)]

_PRE = """
#ifndef GPUWM_DBL_HELPERS
#define GPUWM_DBL_HELPERS
__device__ __forceinline__ double __gpuwm_ddiv(double a, double b) { return a / b; }
__device__ __forceinline__ double __gpuwm_sat(double a) { return a < 0.0 ? 0.0 : (a > 1.0 ? 1.0 : a); }
#endif
"""


def _match_brace(s, i):
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j
    return -1


# float32 maths ports (glibc-style routines and their per-scheme aliases): replaced by libm by name
_MATHPORT = re.compile(r"^(gfk|glibc|gt|owp|plm|lake|fx|gd_real|noah|sfc_classic|sf|ysu|eos|thompson|tmp|rrtmgp|rte)_\w*?"
                       r"(log10|log1p|log2|expm1|exp10|exp2|atan2|pow|exp|log|atan|asin|acos|sinh|cosh|tanh|sin|cos|tan|"
                       r"cbrt|rsqrt|sqrt|erfc|erf|tgamma|lgamma)f?$")
_FUNC_HDR = re.compile(r"(__device__[^;{}()]*?\b(?:double|float|real)\s+)([A-Za-z_]\w*)\s*\(([^()]*)\)\s*\{")


def replace_bit_helpers(s):
    """Replace bodies of float-bit maths helpers with libm calls. Returns (s, replaced, unmapped)."""
    replaced, unmapped = [], []
    pos = 0
    out = []
    while True:
        m = _FUNC_HDR.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        b0 = m.end() - 1
        b1 = _match_brace(s, b0)
        if b1 < 0:
            out.append(s[pos:])
            break
        body = s[b0:b1 + 1]
        name = m.group(2)
        if _BITS.search(body) or _MATHPORT.match(name):
            params = [p.strip() for p in m.group(3).split(",") if p.strip()]
            pnames = [re.findall(r"[A-Za-z_]\w*", p)[-1] for p in params]
            lname = name.lower()
            op = None
            fl_params = bool(params) and all(re.search(r"\b(float|double|real)\b", p) for p in params)
            if fl_params:
                if len(pnames) == 1 and ("d2f" in lname or "f2d" in lname):
                    op = ""
                if op is None:
                    for cand, ar in _OPS:
                        if cand in lname and ar == len(pnames):
                            op = cand
                            break
                if op is None and len(pnames) == 1 and re.search(r"(^|_)ln($|_)", lname):
                    op = "log"
            if op is not None:
                out.append(s[pos:m.start()])
                out.append(f"{m.group(1)}{name}({m.group(3)}) {{ return {op}({', '.join(pnames)}); }}")
                pos = b1 + 1
                replaced.append(f"{name}->{op or 'identity'}")
                continue
            unmapped.append(name)
        out.append(s[pos:b1 + 1])
        pos = b1 + 1
    return "".join(out), replaced, unmapped


_ANYDEF = re.compile(r"((?:static\s+)?(?:__device__|__host__\s+__device__)[^;{}()]*?\b([A-Za-z_]\w*)\s*\(([^()]*)\)\s*)\{")


def dedupe(s):
    """Drop a second definition with the same name and parameter types (float and double overloads
    that became identical)."""
    seen = set()
    out = []
    pos = 0
    dropped = []
    while True:
        m = _ANYDEF.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        b0 = m.end() - 1
        b1 = _match_brace(s, b0)
        if b1 < 0:
            out.append(s[pos:])
            break
        name = m.group(2)
        types = tuple(" ".join(re.findall(r"[A-Za-z_]\w*|\*|&", p)[:-1]) for p in m.group(3).split(",") if p.strip())
        key = (name, types)
        if name not in ("if", "for", "while", "switch", "return") and key in seen:
            out.append(s[pos:m.start()])
            dropped.append(name)
            pos = b1 + 1
            continue
        seen.add(key)
        out.append(s[pos:b1 + 1])
        pos = b1 + 1
    return "".join(out), dropped


def fix_asm(s):
    def rep(m):
        t = m.group(0)
        t = t.replace(".f32", ".f64")
        t = re.sub(r'"(=|\+)?f"', lambda k: '"' + (k.group(1) or "") + 'd"', t)
        return t
    return re.sub(r"\basm\s*(?:volatile\s*)?\((?:[^()]|\([^()]*\))*\)", rep, s)


def to_double(src):
    s = src
    s, replaced, unmapped = replace_bit_helpers(s)
    s = re.sub(r"\bmake_float([234])\b", r"make_double\1", s)
    s = re.sub(r"\bfloat([234])\b", r"double\1", s)
    s = re.sub(r"\bfloat\b", "double", s)
    s = re.sub(r"\b(" + "|".join(_FNS) + r")f\s*\(", r"\1(", s)
    s = re.sub(r"\b__(exp|log|log2|log10|pow|sin|cos|tan|exp10|tanh)f\s*\(", r"\1(", s)
    s = re.sub(r"\b__fdividef\s*\(", "__gpuwm_ddiv(", s)
    s = re.sub(r"\b__saturatef\s*\(", "__gpuwm_sat(", s)
    s = re.sub(r"\b__f(add|sub|mul|div)_r([nzdu])\b", r"__d\1_r\2", s)
    s = re.sub(r"\b__fmaf_r([nzdu])\b", r"__fma_r\1", s)
    s = re.sub(r"\b__fsqrt_r([nzdu])\b", r"__dsqrt_r\1", s)
    s = re.sub(r"\b__frcp_r([nzdu])\b", r"__drcp_r\1", s)
    s = re.sub(r"\b__frsqrt_rn\b", "rsqrt", s)
    s = re.sub(r"\b__float2(u?int|u?ll)_r([nzdu])\b", r"__double2\1_r\2", s)
    s = re.sub(r"\b(l|ll)(round|rint)f\b", r"\1\2", s)
    s = re.sub(r"\b__double2float_r[nzdu]\s*\(", "(double)(", s)
    s = re.sub(r"\bsincosf\b", "sincos", s)
    # float literals -> decimal double literals
    s = re.sub(r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)[fF]\b", r"\1", s)
    s = fix_asm(s)
    s, dropped = dedupe(s)
    left = sorted(set(_BITS.findall(s)))
    return _PRE + s, replaced, unmapped, left
