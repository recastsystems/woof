"""Binary32 forms of the MPAS column schemes' CUDA text (fast numerics, the default).

Strict numerics exists to match the reference, so its text keeps every binary64 word of the native
Fortran. A default run takes no binary64: the text :func:`binary32` returns is the strict statements with
every ``double`` made ``float``, every floating literal a binary32 literal and every math call CUDA's own
binary32 function. The strict constants are never edited; each scheme composes its fast text from them, so
the two cannot drift apart. CPU only: no card, mesh, date or environment word enters the text.
"""
from __future__ import annotations

import collections
import functools
import re

FLOAT_MIN, FLOAT_MAX = 1.1754943508222875e-38, 3.4028234663852886e+38

_TOKEN = re.compile(
    r"(?P<skip>//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
    r"|(?P<hex>(?<![\w.])0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+(?![\w.]))"
    r"|(?P<lit>(?<![\w.])(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.]))"
    r"|(?P<word>(?<![\w.])[A-Za-z_]\w*)", re.S)

#: Binary64 names and the binary32 name each becomes. A bare ``pow(float, int)`` or ``fmax(float, int)`` is a
#: binary64 call in C++, so the generic names are replaced too, not only the binary64 intrinsics.
WORDS = {
    "double": "float", "double2": "float2", "double3": "float3", "double4": "float4", "make_double2": "make_float2",
    "__dadd_rn": "__fadd_rn", "__dsub_rn": "__fsub_rn", "__dmul_rn": "__fmul_rn", "__ddiv_rn": "__fdiv_rn",
    "__dsqrt_rn": "__fsqrt_rn", "__drcp_rn": "__frcp_rn", "__fma_rn": "__fmaf_rn", "__double2float_rn": "(float)",
    **{name: name + "f" for name in (
        "fabs", "fmax", "fmin", "sqrt", "rsqrt", "cbrt", "exp", "exp2", "exp10", "expm1", "log", "log2", "log10",
        "log1p", "pow", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh",
        "atanh", "erf", "erfc", "tgamma", "lgamma", "hypot", "fmod", "floor", "ceil", "trunc", "round", "rint",
        "nearbyint", "copysign", "ldexp", "frexp", "fma", "remainder", "modf")},
}

#: What may not remain in a default text: a binary64 type or intrinsic, or the software copies of glibc's functions
#: (their binary32 entry points evaluate in binary64 inside).
BINARY64_WORDS = re.compile(
    r"\bdouble[234]?\b|\b__d(?:add|sub|mul|div|sqrt|rcp)_r[nzud]\b|\b__fma_r[nzud]\b|\b__double\w+|\b__longlong_as_double\b"
    r"|\bgfk_\w+|\bglibc_\w+|\bthompson_aa_\w+|\bp12_core\w*|\bflt64_\w+|\bfloat64\b")


def code_only(text: str) -> str:
    """``text`` without its comments and string literals (what a compiler reads)."""

    return _TOKEN.sub(lambda m: " " if m.group("skip") else m.group(0), text)


def binary64_words(text: str) -> tuple[str, ...]:
    """The distinct binary64 words left in the code of ``text`` (:data:`BINARY64_WORDS`), and any floating literal
    without a binary32 suffix, which C++ types as binary64."""

    code = code_only(text)
    literals = {m.group(0) for m in _TOKEN.finditer(code) if m.group("lit") or m.group("hex")}
    return tuple(sorted({m.group(0) for m in BINARY64_WORDS.finditer(code)} | literals))


def _literal(text: str, clamp: bool) -> str:
    value = float.fromhex(text) if text[:2].lower() == "0x" else float(text)
    size = abs(value)
    if value != 0.0 and not FLOAT_MIN <= size <= FLOAT_MAX:
        if not clamp:
            raise ValueError(f"literal {text} has no normal binary32 value")
        return ("-" if value < 0 else "") + ("1.17549435e-38f" if size < FLOAT_MIN else "3.4028234e+38f")
    return text + "f"


def binary32(text: str, *, clamp: bool = False, words: dict | None = None) -> str:
    """``text`` with every binary64 word made binary32; comments and strings are kept as written.

    ``clamp``: a literal below binary32's normal range becomes its smallest normal value and one above it the largest (a
    floor such as 1e-300 keeps a divisor from being 0); without it such a literal is refused, because it may be data. ``words`` adds scheme names."""

    table = WORDS if not words else {**WORDS, **words}

    def one(match):
        if match.group("skip"):
            return match.group(0)
        if match.group("word"):
            if match.string.endswith("thrust::", 0, match.start()):
                return match.group(0)                    # thrust's own overloads take their argument's precision
            return table.get(match.group(0), match.group(0))
        return _literal(match.group(0), clamp)
    return cold_saturation(_TOKEN.sub(one, text))


#: The saturation pressure fits every MPAS column scheme shares (RSLF and RSIF, mpas_atmphys_functions.F:156-217):
#: eighth-degree polynomials in the temperature about 0 C, held at -80 C.
_SATURATION = {
    "liquid": ("611583699E03", "444606896E02", "143177157E01", "264224321E-1", "299291081E-3", "203154182E-5",
               "702620698E-8", "379534310E-11", "-321582393E-13"),
    "ice": ("609868993E03", "499320233E02", "184672631E01", "402737184E-1", "565392987E-3", "521693933E-5",
            "307839583E-7", "105785160E-9", "161444444E-12"),
}
#: The statement that takes the temperature from 0 C: ``x = max(-80, t - 273.16)``, MYNN's ``xc`` with its own ``t0c``.
_FROM_0C = re.compile(r"\bxc?\s*=\s*\w+(?:<float>)?\([^;]*?\b80\.0?f[^;]*;")


@functools.lru_cache(maxsize=1)
def _about_m60c():
    """(pattern of a coefficient about 0 C, the same polynomial's coefficient about -60 C). The eighth is the same."""
    from fractions import Fraction
    from math import comb
    out = []
    for fit in _SATURATION.values():
        about_0 = [Fraction(("-." + c[1:]) if c[0] == "-" else "." + c) for c in fit]
        for k, old in enumerate(fit[:8]):
            digits, power = old.split("E")
            sign, power = ("-", power[1:]) if power[0] == "-" else (r"\+?", power)
            new = sum(comb(n, k) * about_0[n] * Fraction(-60) ** (n - k) for n in range(k, 9))
            out.append((re.compile(rf"(?<![\w.])0?\.{digits}[eE]{sign}0?{int(power)}f"), f"{float(new):.9e}f"))
    return out


def cold_saturation(text: str) -> str:
    """``text`` with MPAS's saturation pressure fits written about -60 C instead of 0 C: the same polynomials.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026): about 0 C terms of up to 4,000 Pa cancel to less than 0.1 Pa in the cold, more
    than binary32's coefficients hold. Saturation over ice came out 2.0 percent high on average at 190-195 K, 0.75 at 195-200
    K and 0.27 at 200-205 K, always the same way, so ice near the tropopause took up too little vapour. Native MPAS built in
    single precision has the same error, and strict numerics keeps its words. About -60 C the binary32 sum is within 2e-6.
    """
    if "499320233" not in text and "444606896" not in text:
        return text
    for old, new in _about_m60c():
        text = old.sub(new, text)
    text, count = _FROM_0C.subn(lambda found: re.sub(r"\b(273\.16f|t0c)\b", r"(\1 - 60.f)",
                                                     re.sub(r"\b80\.0?f", "20.f", found.group(0))), text)
    if not count or "499320233" in text or "444606896" in text:
        raise ValueError("binary32: a saturation fit is written in a way cold_saturation does not know")
    return text


#: MYNN's search for z/L (MPAS-A physics_mmm/sf_mynn.F90:1894-1964 zolrib, and MYNN-SFC's for land, water and ice): its
#: step, from the guess ``zolold`` to ``result``, and what it does when 19 steps were not enough.
_ZOL_SEARCH = re.compile(
    r"zolold = result;\n\}\n(?P<step>zol20 = .*?\nresult = [^\n]*\n)n = \(n\+1\);\n\}\n(?P<failed>if [^\n]*n==20[^\n]*\{\n)"
    r"m_(?:land_|water_|ice_)?li_etal_2010\(result,ri,[^\n]*\);\n", re.S)
_ZOL_SOLVED = "float zol_low = 0.f, zol_high = "


def surface_root(text: str) -> str:
    """``text`` with MYNN's search for z/L finished by halving where its own steps do not settle.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026): over rough ground in light wind the search creeps down to the answer in ever
    smaller steps. Where 19 were not enough the scheme takes its first guess, a z/L about five times too large, so the
    heat flux jumped by up to 146 W/m2 between two columns a few thousandths of a degree apart. That was 1,801 of the
    846,671 stable land columns of one winter night at 3 km. The answer is where a step returns its own guess, between 0
    and the 20 that the scheme allows; past that, it is the 20. A search that settles keeps its value, and strict
    numerics keeps the scheme's."""
    if "zolrib(" not in text or _ZOL_SOLVED in text:
        return text

    def solved(found):
        step = found["step"]
        return found[0][:found.start("failed") - found.start()] + found["failed"] + (
            f"{_ZOL_SOLVED}ri < 0.f ? -20.f : 20.f;\n"
            "zolold = zol_high;\n"
            "for (n = 0; n < 40; ++n) {\n"
            f"{step}"
            "if (fabsf(result) > fabsf(zolold)) zol_low = zolold; else zol_high = zolold;\n"
            "if (zol_low == zol_high) break;\n"
            "zolold = 0.5f * (zol_low + zol_high);\n"
            "}\n"
            "result = zolold;\n")
    text, count = _ZOL_SEARCH.subn(solved, text)
    if count != len(re.findall(r"^__device__ [^;\n]*\bm_\w*zolrib\([^;\n]*\{$", text, re.M)) or not count:
        raise ValueError(f"binary32: {count} of MYNN's searches for z/L are written in the way surface_root knows")
    return text


def drop_lines(text: str, pattern: str, count: int, what: str) -> str:
    """``text`` without its lines matching ``pattern``; the number found must be ``count``."""

    text, found = re.subn(r"^(?:" + pattern + r")[^\n]*\n", "", text, flags=re.M)
    if found != count:
        raise ValueError(f"{what}: expected {count} lines, found {found}")
    return text


def replace(text: str, old: str, new: str, count: int, what: str) -> str:
    """``text.replace`` that refuses when ``old`` does not occur exactly ``count`` times."""

    found = text.count(old)
    if found != count:
        raise ValueError(f"{what}: expected {count} of {old[:60]!r}, found {found}")
    return text.replace(old, new)


def device_tables(tables, names, cp):
    """Make the binary64 lookup tables ``names`` of the mapping ``tables`` binary32 on their card, in place, once.

    The binary64 copy is released as its binary32 copy takes its place, so a default run does not hold both."""

    for name in names:
        value = tables[name]
        if value.dtype == cp.float64:
            order = "F" if value.flags.f_contiguous and not value.flags.c_contiguous else "C"
            tables[name] = cp.array(value, dtype=cp.float32, order="F" if value.flags.f_contiguous else order)
    return tables


def body_end(text: str, open_brace: int) -> int:
    """Index just past the brace that closes the one at ``open_brace`` (comments and strings skipped)."""

    depth, at = 0, open_brace
    while at < len(text):
        match = _TOKEN.match(text, at)
        if match and match.group("skip"):
            at = match.end()
            continue
        if text[at] == "{":
            depth += 1
        elif text[at] == "}":
            depth -= 1
            if depth == 0:
                return at + 1
        at += 1
    raise ValueError("unbalanced CUDA source")


_BINARY64_FUNCTION = re.compile(
    r"^(?:template<[^>\n]*>\s*)?(?:static )?__device__ (?:__forceinline__ |__noinline__ )?\w+ (\w+)"
    r"\((?=[^)]*\bdouble\b)[^)]*\)\s*\{", re.M)


def drop_binary64_functions(text: str, names, what: str) -> str:
    """``text`` without the device functions ``names`` in the form that takes ``double`` arguments.

    For support code that defines the same helper in both precisions: made binary32, the two would be one signature.
    Every name must be found, once."""

    out, at, found = [], 0, []
    for match in _BINARY64_FUNCTION.finditer(text):
        if match.start() < at or match.group(1) not in names:
            continue
        out.append(text[at:match.start()])
        at = body_end(text, match.end() - 1)
        found.append(match.group(1))
    if sorted(found) != sorted(names):
        raise ValueError(f"{what}: binary64 helpers changed, found {sorted(found)}")
    return "".join(out) + text[at:]


#: Every software copy of a C library function in the shared device headers, and the binary32 function each becomes.
MATHS = {
    **{f"gfk_{name}": name + "f" for name in ("log", "exp", "pow", "tgamma")}, "gfk_exp_fma": "expf",
    **{f"glibc_{name}": name for name in ("asinf", "acosf", "atanf")},
    **{f"glibc_{name}": name + "f" for name in ("log", "exp", "pow")},
    **{f"mynn_glibc_{name}": name for name in ("logf", "expf", "powf", "atanf")},
    **{f"thompson_aa_{name}": name for name in ("logf", "expf", "powf", "log10f")},
    **{f"thompson_aa_{name}": name + "f" for name in ("log", "exp", "pow", "log10", "hypot", "log1p", "atan2")},
    "ubm_log10f": "log10f", "sfire_tanhf": "tanhf", "uw_acos": "acosf", "cm_atan2f": "atan2f", "native_powf": "powf",
    "mpas_native_powf_positive": "powf", "mpas_f32_to_f64_ieee": "(float)", "mpas_f64_to_f32_ieee": "(float)",
    **{f"g64_{name}": name + "f" for name in ("pow", "exp", "log", "acos")}, "g64_cos": "cos32",
    "glibc_sinf": "sin32", "glibc_cosf": "cos32", "glibc_tanf": "tan32", "uw_cos": "cos32",
    "sinf": "sin32", "cosf": "cos32", "tanf": "tan32", "sin": "sin32", "cos": "cos32", "tan": "tan32",
}

#: CUDA's sinf/cosf/tanf hold a binary64 multiply in their path for arguments above 105,615. These reduce by 1/pi in
#: two binary32 parts and call the half-turn functions, so no binary64 instruction is left in a default kernel. Held to
#: 2.4e-7 for arguments up to 1,000 radians (the schemes pass latitudes, longitudes, hour and orbit angles).
TRIG32 = """
__device__ __forceinline__ float turn32(float x, float *rest) {
    const float t = x * 0.318309873f;
    *rest = (fmaf(x, 0.318309873f, -t) + x * 1.28412766e-08f) * 3.14159274f;
    return t;
}
__device__ __forceinline__ float sin32(float x) { float r; const float t = turn32(x, &r); return fmaf(r, cospif(t), sinpif(t)); }
__device__ __forceinline__ float cos32(float x) { float r; const float t = turn32(x, &r); return fmaf(-r, sinpif(t), cospif(t)); }
__device__ __forceinline__ float tan32(float x) { return sin32(x) / cos32(x); }
"""

_TRIG_CALL = re.compile(r"\b(?:sin|cos|tan)f?\s*\(")

#: The arithmetic words the shared headers define, in binary32: one correctly rounded operation each, never contracted
#: (the land and surface schemes are written in them; their drying fluxes are small differences).
_ARITHMETIC = "\n".join(
    ["#undef " + p + n for p in ("F", "D") for n in ("ADD", "SUB", "MUL", "DIV", "SQRT")]
    + [f"#define {p}{n}(a, b) __f{n.lower()}_rn((a), (b))" for p in ("F", "D", "MYNN_", "MYNN_D")
       for n in ("ADD", "SUB", "MUL", "DIV") if (p, n) != ("MYNN_D", "DIV")]
    + ["#define FSQRT(a) __fsqrt_rn(a)", "#define DSQRT(a) __fsqrt_rn(a)"]
    + [f"__device__ __forceinline__ float mynn_{n}(float a, float b) {{ return __f{n}_rn(a, b); }}"
       for n in ("add", "sub", "mul", "div")]
    + ["__device__ __forceinline__ bool mynn_gt(float a, float b) { return a > b; }",
       "__device__ __forceinline__ float mynn_max2(float a, float b) { return b > a ? b : a; }",
       "__device__ __forceinline__ float mynn_min2(float a, float b) { return a > b ? b : a; }", ""])


@functools.lru_cache(maxsize=1)
def _software_headers() -> tuple[str, ...]:
    """The shared device headers whose functions evaluate in binary64, longest first."""

    from importlib import resources
    from ..native_powf import CUDA_NATIVE_POWF

    kernels = resources.files("woof").joinpath("core/kernels")
    found = [CUDA_NATIVE_POWF.strip()]
    for name in ("glibc_flt32", "glibc_trig_flt32", "mynn_libm", "sfire_libm", "flt32_expf_fma", "glibc_flt64",
                 "thompson_aerosol_libm"):
        path = kernels.joinpath(name + ".cuh")
        if path.is_file():
            found.append(path.read_text(encoding="utf-8").strip())
    urban = kernels.joinpath("urban_bem.cuh")
    if urban.is_file():
        text = urban.read_text(encoding="utf-8")
        first, last = text.find("// log10f: CORE-MATH"), text.find("__device__ void bem_bem")
        if 0 <= first < last:
            found.append(text[first:last].strip())
    for name in ("data/mpasphys-maths/core_math_atan2f.cuh", "mpasphys/rrfs/nssl_sunpro.cuh"):
        found.append(resources.files("woof.hex").joinpath(name).read_text(encoding="utf-8").strip())
    return tuple(sorted(found, key=len, reverse=True))


_DEFINITION = re.compile(
    r"(?:^|(?<=[};]))[ \t]*(?:template\s*<[^>\n]*>\s*)?(?:(?:static|inline|__host__)\s+)*(?:__device__|TEMPO_HD|SDDEV)\s+"
    r"(?:(?:__forceinline__|__noinline__|inline|static)\s+)*[\w:]+[\s*&]+(\w+)\s*\(([^)]*)\)\s*(?:const\s*)?([{;])", re.M)
_TABLE = re.compile(r"^[ \t]*(?:(?:static|constexpr|const|__constant__|__device__)\s+)+"
                    r"(?:double|uint64_t|unsigned long long|\w+_data|gt_sincos_t)\s+(\w+)\s*(?:\[[^\]\n]*\]\s*)*=", re.M)
_STRUCT = re.compile(r"^(?:typedef )?struct (\w+)\s*\{", re.M)
_SOFTWARE = re.compile(r"(?:gfk|gt|glibc|mynn_glibc|thompson_aa|g64)_\w+|mynn_d2f_rn|sfire_tanhf|ubm_log10f|cm_atan2f"
                       r"|mpas_native_powf_positive")


def _drop_binary64_helpers(text: str) -> str:
    """``text`` without its own copies of the software math functions and without the binary64 overload of a helper
    that also has a binary32 one (made binary32, the two would be one signature)."""

    found = [m for m in _DEFINITION.finditer(text)]
    plain = {m.group(1) for m in found if not re.search(r"\bdouble\b", m.group(2))}
    out, at = [], 0
    for match in found:
        name, binary64 = match.group(1), re.search(r"\bdouble\b", match.group(2))
        if match.start() < at or not (_SOFTWARE.fullmatch(name) or (binary64 and name in plain)):
            continue
        out.append(text[at:match.start()])
        at = match.end() if match.group(3) == ";" else body_end(text, match.end() - 1)
    return _drop_unread("".join(out) + text[at:])


def _drop_unread(text: str) -> str:
    """``text`` without the functions and coefficient tables that hold binary64 and that nothing reads (what is left of
    the software math functions once their callers use CUDA's)."""

    while True:
        count = collections.Counter(re.findall(r"\w+", code_only(text)))
        found = list(_DEFINITION.finditer(text))
        same = collections.Counter(m.group(1) for m in found)
        dead = [(m.start(), text.index(";", m.end()) + 1) for m in _TABLE.finditer(text) if count[m.group(1)] == 1]
        for m in found:
            if count[m.group(1)] == same[m.group(1)] and m.group(3) == "{":
                end = body_end(text, m.end() - 1)
                if binary64_words(text[m.start():end]):
                    dead.append((m.start(), end))
        dead += [(m.start(), text.index(";", body_end(text, m.end() - 1)) + 1) for m in _STRUCT.finditer(text)
                 if count[m.group(1)] == 1 and _SOFTWARE.fullmatch(m.group(1))]
        if not dead:
            return text
        out, at = [], 0
        for first, end in sorted(dead):
            if first >= at:
                out.append(text[at:first])
                at = end
        text = "".join(out) + text[at:]


_BINARY64_KERNEL = re.compile(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s*)?void\s+\w+\s*\([^{;)]*\bdouble\b")


@functools.lru_cache(maxsize=None)
def default_text(text: str, numerics: str | None = None) -> str:
    """``text``, one scheme's composed module text, in the form this process runs (:func:`form`): :func:`fast_text`
    in a default run, unchanged under strict numerics and with the binary32 part off. The kernel packs name the form.

    A text whose own kernel takes binary64 arguments is returned as it is: its caller holds binary64 arrays, so such a
    scheme is converted with its caller (none is on a default path; tests/test_default_is_binary32.py holds that)."""

    if form(numerics) != "fast":
        return text
    wide = _BINARY64_KERNEL.search(text)
    if numerics is None:                # a run's own compile, not a pack naming the form
        from ..turbo_controls import fast_part_not_taken, fast_part_taken
        if wide:
            fast_part_not_taken(f"the binary32 form of a kernel taking binary64 arguments ({_kernel_name(text, wide)})",
                                "its caller holds binary64 arrays")
        else:
            fast_part_taken("the column schemes in binary32")
    return text if wide else fast_text(text)


def _kernel_name(text: str, match) -> str:
    found = re.search(r"__global__\s+void\s+(\w+)", text[match.start():])
    return found.group(1) if found else "unnamed"


def fast_text(text: str, words=None, *, clamp: bool = False) -> str:
    """The binary32 form of one scheme's composed module text: the shared headers' software functions replaced by
    CUDA's binary32 ones (:data:`MATHS`), the headers' arithmetic words by single binary32 operations, the
    subnormal helpers by their fast branch, every other binary64 word and literal by its binary32 one. A text that
    holds none of those, and no trigonometric call, is returned as it is (so a second pass changes nothing)."""

    text = surface_root(text)
    if TRIG32 in text or not (binary64_words(text) or _TRIG_CALL.search(code_only(text))):
        return cold_saturation(text)

    from ..cuda_fp32 import CUDA_FTZ_HELPERS

    text = text.replace(_edmf_software(), _edmf_binary32()).replace("#define TEMPO_SHARED_POW 1\n", "")
    text = _DELETED.sub("", _BINARY64_TRAIT.sub("", text))
    text = re.sub(r"\bp12_core_(erff|log10f|tanhf)::cr_\w+", r"\1", text)
    while (space := re.search(r"\bnamespace p12_core_(?:erff|log10f|tanhf)\s*\{", text)):
        text = text[:space.start()] + text[body_end(text, space.end() - 1):]
    for old, new in (*_COMPLEX, *_EIGHT_BYTE_STRUCTS):
        text = text.replace(old, new)
    replay = text.find('extern "C" __global__ void wsm6_initialized_state(')     # the strict replay's view, in its widths
    if replay >= 0:
        text = text[:replay] + text[body_end(text, text.index("{", replay)):]
    cut = 0
    for header in _software_headers():          # whole headers first: their tables go with their functions
        if header in text:
            text = text.replace(header, "")
            cut += 1
    text = text.replace(CUDA_FTZ_HELPERS, fast_helpers())
    if "MPAS_FTZ_FALLBACK_ENABLED" in text:
        text = without_fallback(text)
    text = _drop_binary64_helpers(text)
    words_of = "" if re.search(r"typedef[^;]*\buint32_t\s*;", text) or not re.search(r"\bu?int(?:32|64)_t\b", text) else (
        "typedef int int32_t; typedef unsigned int uint32_t; typedef unsigned long long uint64_t;\n")
    return TRIG32 + words_of + (_ARITHMETIC if cut else "") + binary32(text, clamp=clamp, words={**MATHS, **(words or {})})


_DELETED = re.compile(r"__device__\s+double\s+\w+\(double\)\s*=\s*delete;[ \t]*")
_BINARY64_TRAIT = re.compile(r"^template<> struct is_arithmetic<double>[^\n]*\n", re.M)


#: WSM6's radar routines take complex<double> helpers from the software library; in binary32 its two complex types are
#: one, and thrust's own functions serve it.
_COMPLEX = (
    ("__device__ cx mp_log(cx x) {auto r=thompson_aa_clog(thompson_aa_cmake(x.real(),x.imag()));return cx(r.re,r.im);}",
     "__device__ cx mp_log(cx x) {return thrust::log(x);}"),
    ("__device__ cx mp_sqrt(cx x) {auto r=thompson_aa_csqrt(thompson_aa_cmake(x.real(),x.imag()));return cx(r.re,r.im);}\n", ""),
    ("__device__ double mp_abs(cx x) {return thompson_aa_cabs(thompson_aa_cmake(x.real(),x.imag()));}",
     "__device__ float mp_abs(cx x) {return thrust::abs(x);}"),
    ("__device__ cx mp_complex_div(cx x,cx y) {auto r=thompson_aa_cdiv(thompson_aa_cmake(x.real(),x.imag()),"
     "thompson_aa_cmake(y.real(),y.imag()));return cx(r.re,r.im);}\n", ""),
)

#: Work structs their kernels clear in 8-byte words. Of doubles they start and end on such a word by themselves; of floats
#: only on an even number of levels, and the word across the edge would be left as it was.
_EIGHT_BYTE_STRUCTS = (("struct TempoTend {", "struct alignas(8) TempoTend {"),)


@functools.lru_cache(maxsize=1)
def _edmf_software() -> str:
    from ..mynn_glibc_math import mynn_glibc_source
    return mynn_glibc_source()


def _edmf_binary32() -> str:
    from ..mynn_glibc_math import mynn_fast_math_source
    return mynn_fast_math_source()


def without_fallback(text: str) -> str:
    """``text`` as fast numerics compiles it: each ``#if MPAS_FTZ_FALLBACK_ENABLED`` block resolved to its other
    branch, and the two binary64 converters only those blocks call removed. For the binary32 forms of the column
    schemes, whose text is held free of binary64 words; the values are those of ``-DMPAS_FTZ_FALLBACK_ENABLED=0``."""

    out, stack = [], []        # stack: None for another conditional, else whether this branch is kept
    for line in text.split("\n"):
        word = line.strip()
        if word in ("#if MPAS_FTZ_FALLBACK_ENABLED", "#ifndef MPAS_FTZ_FALLBACK_ENABLED"):
            stack.append(False)
            continue
        if word.startswith("#if"):
            stack.append(None)
        elif word.startswith(("#else", "#endif")) and stack and stack[-1] is not None:
            if word.startswith("#else"):
                stack[-1] = not stack[-1]
            else:
                stack.pop()
            continue
        elif word.startswith("#endif") and stack:
            if all(state is not False for state in stack):
                out.append(line)
            stack.pop()
            continue
        if all(state is not False for state in stack):
            out.append(line)
    text = "\n".join(out)
    for name in ("double mpas_f32_to_f64_ieee", "float mpas_f64_to_f32_ieee"):
        match = re.search(r"__device__ __forceinline__ " + name + r"\(", text)
        if match:
            text = text[:match.start()] + text[body_end(text, text.index("{", match.end())):]
    return text


@functools.lru_cache(maxsize=1)
def fast_helpers() -> str:
    """``cuda_fp32.CUDA_FTZ_HELPERS`` for a binary32 form (:func:`without_fallback`). That file is part of the admitted
    kernel set (cuda_backend.regional_admission), so its text is read here and never edited."""

    from ..cuda_fp32 import CUDA_FTZ_HELPERS
    return without_fallback(CUDA_FTZ_HELPERS)


def form(numerics: str | None = None) -> str:
    """Which text a column scheme composes: ``"strict"``, ``"fast"`` or ``"fast64"``.

    ``"fast"`` is the default run's binary32 text. ``"fast64"`` is the fast text up to 0.7.13, contraction and CUDA's
    libm around native's DOUBLE PRECISION statements: a run takes it when the binary32 part is switched off
    (``WOOF_HEX_FAST_PHYSICS=0``, or ``WOOF_HEX_FAST_DEFAULT=0`` for the whole default). A ``numerics`` given by name
    (the kernel packs compose every form in one process) is that form, whatever the environment holds."""

    from woof.hex import numerics as _numerics
    if numerics == "fast64":
        return numerics
    if numerics is not None:
        return _numerics.normalise(numerics)
    if _numerics.is_strict():
        return "strict"
    from woof.hex.turbo_controls import fast_physics_enabled
    return "fast" if fast_physics_enabled() else "fast64"
