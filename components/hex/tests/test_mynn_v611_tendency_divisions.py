"""The plain MYNN-EDMF v6.1.1 column forms its tendencies with correctly rounded divisions.

Breakage: with the hardware's approximate division the round trip vapour, specific humidity, vapour came back one step low
more often than high. Nearly half of the points of a 3 km region got a small drying where nothing had mixed, never the reverse.
"""
import re

import pytest

from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as mynn
from woof.hex.mpasphys.rrfs import mynn_fast_v611 as fast

CONVERSIONS = ("f_mynnedmf_qv_to_sqv", "f_mynnedmf_sqv_to_qv", "f_mynnedmf_post_run")
ENTRIES = pytest.mark.parametrize("hrrrv5_only", [True, False], ids=["hrrrv5", "generic"])


def _function(source, name):
    start = re.search(rf"void {name}\(int kte[^;{{]*\{{", source).start()
    end = source.find("\n__device__ ", start)
    return source[start:len(source) if end < 0 else end]


@ENTRIES
def test_every_division_of_the_moisture_conversions_is_rounded(hrrrv5_only):
    source, _, _ = fast.image_request(hrrrv5_only)
    for name in CONVERSIONS:
        body = _function(source, name)
        assert "r6_div_rn(" in body and "r6_div(" not in body, name


@ENTRIES
def test_the_column_solvers_take_rounded_pivots(hrrrv5_only):
    # Breakage: the pivots came out low, so the mixed layer lost 1.4e-8 K/s and some of its aerosol, always the same way.
    source, _, _ = fast.image_request(hrrrv5_only)
    solvers = [name for name in ("f_tridiag2", "f_tridiag2_factor_solve", "f_tridiag2_pure_diff", "f_tridiag3")
               if re.search(rf"void {name}\(int kte[^;{{]*\{{", source)]
    assert len(solvers) >= 2
    for name in solvers:
        body = _function(source, name)
        assert re.search(r"__f(rcp|div)_rn\(|r6_div_rn\(", body), name
        assert " / " not in body and "r6_div(" not in body, name


@ENTRIES
def test_the_division_by_the_time_step_is_rounded_everywhere(hrrrv5_only):
    source, _, _ = fast.image_request(hrrrv5_only)
    assert not re.findall(r"(?<!_rn)\br6_div\((?:[^()]|\([^()]*\))*,\s*delt\)", source)


@ENTRIES
def test_the_compiled_conversion_divides_exactly(hrrrv5_only):
    """The instruction a plain run executes, under the options a plain run compiles with (needs no card)."""
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    source, options, _ = fast.image_request(hrrrv5_only)
    kernel = '\nextern "C" __global__ void divide(float* x, float y) { x[0] = r6_div%s(x[0], y); }\n'
    body = _function(source, "f_mynnedmf_qv_to_sqv")
    name = "_rn" if "r6_div_rn(" in body else ""
    end = source.index("template<int R> struct MynnIndices")
    program = nvrtc.createProgram(source[:end] + kernel % name, "divide.cu", (), ())
    try:
        nvrtc.compileProgram(program, ("--gpu-architecture=compute_89", *options))
        ptx = nvrtc.getPTX(program).decode()
    except nvrtc.NVRTCError:
        pytest.fail(nvrtc.getProgramLog(program)[-2000:])
    finally:
        nvrtc.destroyProgram(program)
    entry = ptx[ptx.index(".entry divide"):]
    assert not re.search(r"\bdiv\.(?:approx|full)", entry)
    assert re.search(r"\bdiv\.rn(?:\.ftz)?\.f32\b", entry)


def test_the_exact_column_is_not_touched():
    assert "r6_div_rn" not in mynn.MODULE_CUDA
