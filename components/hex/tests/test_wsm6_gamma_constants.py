"""The plain WSM6 runs with WSM6's own gamma constants.

Breakage: rgmma (mp_wsm6.F90:1483-1492) multiplies 10,000 binary32 factors, so its answer is the sum of its roundings: 2e-3 below
the true gamma function for the largest argument. Compiled with contraction, approximate division and another exp the constants
came out 1.1 to 1.5 parts in ten thousand below WSM6's own, and with them every fall speed and collection rate: 5,794 of 5,798
raining columns of a 3 km region had less rain at the ground in one step than exact numerics gives.
"""
import re

import numpy as np
import pytest

from woof.hex import numerics, rkind_libm
from woof.hex.mpasphys import wsm6_refl_start_v842 as start_radar
from woof.hex.mpasphys.binary32_source import default_text
from woof.hex.mpasphys import wsm6_v842 as w

KERNEL = """
extern "C" __global__ void gamma_of(const float *x, float *out) { Wsm6State *none = nullptr; out[0] = rgmma(*none, x[0]); }
"""


def _rgmma(source):
    start = source.index(w._GAMMA_HEAD)
    return source[start:source.index("\n}\n", start)]


def test_the_plain_text_asks_for_wsm6s_own_operations():
    header = rkind_libm.wsm6_device_math_header()
    # default_text is the last step before NVRTC: it once turned the shared software exp back into the card's.
    column, radar = (default_text(text, "fast") for text in (w.cuda_source(header, max_levels=55, numerics="fast"),
                                                             start_radar.source(header, 55, numerics="fast")))
    exact = w.cuda_source(header, max_levels=55, numerics="strict")
    for text in (column, radar):
        body = _rgmma(text)
        assert not re.search(r"\b(?:add|mul|div|mp_exp|expf?)\(", body)
        assert body.count("w6_exp(") == 2 and "w6_div(1.f, result)" in body
    # The same expressions as the exact text, which holds none of the helpers.
    plain = re.sub(r"\bw6_(add|mul|div)\(", r"\1(", _rgmma(column)).replace("w6_exp(", "mp_exp(")
    assert plain == _rgmma(exact) and "w6_mul" not in exact


def _w6_exp(z):
    """The operators' w6_exp, statement by statement, in binary32."""
    f = np.float32
    fma = lambda a, b, c: f(f(a).astype(np.float64) * f(b).astype(np.float64) + f(c).astype(np.float64))    # one rounding but for ties
    text = re.search(r"float w6_exp\(float z\) \{(.*?)\n\}", w._EXACT_OPERATORS, re.S).group(1)
    names = {"z": f(z), "rintf": np.rint, "__fmul_rn": lambda a, b: f(f(a) * f(b)), "__fadd_rn": lambda a, b: f(f(a) + f(b)),
             "__fsub_rn": lambda a, b: f(f(a) - f(b)), "__fmaf_rn": fma, "ldexpf": lambda a, b: f(np.ldexp(a, b))}
    for statement in filter(None, (part.strip() for part in text.replace("(int)k", "int(k)").split(";"))):
        statement = re.sub(r"(\d)f\b", r"\1", statement)
        if statement.startswith("return "):
            return eval(statement[7:], names)
        for one in re.split(r",\s*(?=\w+ = )", statement.removeprefix("float ")):
            name, value = one.split(" = ", 1)
            names[name] = f(eval(value, names))


@pytest.mark.parametrize("x, native", [(1.8, 0.93122524), (3.8, 4.6907897), (4.8, 17.817297), (1.41, 0.8866756)])
def test_the_gamma_product_gives_the_constants_wsm6_runs_with(x, native):
    """``native``: mp_wsm6.F90:1483-1492 compiled with the C library's expf. With the card's exp they are 1.4e-4 lower."""
    f = np.float32
    x = f(x)
    result = f(x * _w6_exp(f(f(0.577215664901532) * x)))
    for i in range(1, 10001):
        y = f(i)
        result = f(f(result * f(f(1.0) + f(x / y))) * _w6_exp(f(-x / y)))
    assert f(f(1.0) / result) == pytest.approx(native, rel=1.5e-6)


def test_the_compiled_gamma_rounds_every_operation():
    """Under the options a plain run compiles with (needs no card)."""
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    source = default_text(w.cuda_source(rkind_libm.wsm6_device_math_header(), max_levels=2, numerics="fast"), "fast")
    source = source[:source.index('extern "C" __global__')] + KERNEL
    program = nvrtc.createProgram(source, "gamma.cu", (), ())
    try:
        nvrtc.compileProgram(program, ("--gpu-architecture=compute_89", *w.compiler_options("fast")))
        ptx = nvrtc.getPTX(program).decode()
    except nvrtc.NVRTCError:
        pytest.fail(nvrtc.getProgramLog(program)[-3000:])
    finally:
        nvrtc.destroyProgram(program)
    body = ptx[ptx.index("gamma_of("):]
    assert not re.search(r"\bdiv\.(?:approx|full)", body)
    fused = len(re.findall(r"\bfma\.rn(?:\.ftz)?\.f32", body))
    assert fused and fused % 7 == 0         # w6_exp's own seven, at each place the compiler puts it
    assert re.search(r"\bdiv\.rn(?:\.ftz)?\.f32", body)
