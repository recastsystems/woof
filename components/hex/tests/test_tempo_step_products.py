"""TEMPO rounds every product with the time step on its own in fast numerics, as TEMPO itself does.

Breakage: a process that uses up a species takes ``q * inverse_dt`` for a rate, and the end of the column adds
``rate * dt``. With that product fused into the add, 11 percent of untouched clouds that froze whole below -38 C kept a last
place of themselves above TEMPO's 1e-12 limit at an 18 s step, where TEMPO keeps none; each such trace is a species the next
step's branches find. A first repair rounded only the products of the freezing itself and left the last update fused.
"""
import re

import pytest

from woof.hex import numerics
from woof.hex.mpasphys.rrfs import tempo_v303, tempo_v325
from woof.hex.mpasphys.rrfs.tempo_fastdp_v303 import rounded_step_source

TEMPOS = pytest.mark.parametrize("tempo", [tempo_v303, tempo_v325], ids=["v303", "v325"])
CLEANUP, UPDATE = "void freeze_cloud_melt_ice(", "void cloud_check_and_update("
#: A product that ends in the time step or its inverse; one with more factors behind it ends in another multiplication.
LAST_FACTOR = re.compile(r"\*\s*(?:C\.global_dt|C\.global_inverse_dt|dt_|odt_)\b(?!\s*[*/])")
KERNEL = r'''
extern "C" __global__ void freeze_and_update(const TempoBlob* L, int n, float dt, const float* in, float* out) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n) return;
  TempoParams P={L}; TempoCtx C{};
  C.global_dt = dt; C.global_inverse_dt = 1.0f / dt;
  float t[TEMPO_NZP], rho[TEMPO_NZP], ocp[TEMPO_NZP], lvap[TEMPO_NZP], qi[TEMPO_NZP], ni[TEMPO_NZP], qc[TEMPO_NZP], nc[TEMPO_NZP];
  float qiten[TEMPO_NZP], niten[TEMPO_NZP], qcten[TEMPO_NZP], ncten[TEMPO_NZP], tten[TEMPO_NZP];
  float rc[TEMPO_NZP], ncv[TEMPO_NZP], mvd[TEMPO_NZP]; ILAMC ilamc[TEMPO_NZP]; bool l_qc[TEMPO_NZP];
  for (int k = 0; k < TEMPO_NZP; ++k) {
    t[k] = 225.0f; rho[k] = 0.5f; ocp[k] = 1.0f / 1004.0f; lvap[k] = 2.5e6f; qi[k] = ni[k] = 0.0f; qc[k] = in[i]; nc[k] = 1.0e8f;
    qiten[k] = niten[k] = ncten[k] = tten[k] = 0.0f; qcten[k] = in[n + i];
  }
  freeze_cloud_melt_ice(P, C, 1, t, rho, ocp, lvap, qi, ni, qiten, niten, qc, nc, qcten, ncten, tten, nullptr);
  cloud_check_and_update(P, C, 1, rho, l_qc, qc, nc, nullptr, rc, ncv, qcten, ncten, ilamc, mvd);
  out[i] = qc[1];
}
'''


def _code(source):
    return re.sub(r"//[^\n]*", "", source)


@TEMPOS
def test_every_product_with_the_time_step_is_rounded_on_its_own(tempo):
    exact, fast = _code(tempo._column_source("strict")), _code(tempo._column_source("fast"))
    wanted = len(LAST_FACTOR.findall(exact))
    assert wanted > 100 and not LAST_FACTOR.findall(fast)
    assert len(re.findall(r"\btempo_round_product\((?!float a)", fast)) == wanted
    assert "tempo_round_product" not in exact
    for name in (CLEANUP, UPDATE):
        assert "tempo_round_product(" in fast[fast.index(name):fast.index("\n}\n", fast.index(name))]


@pytest.mark.parametrize("phase", ["tempo_phase_v303", "tempo_phase_v325"])
def test_the_phase_kernels_round_theirs_too(phase):
    module = __import__(f"woof.hex.mpasphys.rrfs.{phase}", fromlist=["_PHASES"])
    assert len(LAST_FACTOR.findall(_code(module._PHASES))) == 10
    text = _code(module._tp6_phases(module._PHASES, ()))
    assert not LAST_FACTOR.findall(text) and text.count("tempo_round_product(") == 10


def test_the_rounding_takes_the_whole_chain_and_nothing_else():
    head = "TEMPO_HDN void f() {\n"
    for text, wanted in (("a = b - x[k] * 0.99f * y / z * C.global_dt;", "a = b - tempo_round_product(x[k] * 0.99f * y / z, C.global_dt);"),
                         ("a = tmin(-q[k] * odt_, (u + v) * w(k, 1) * odt_);",
                          "a = tmin(-tempo_round_product(q[k], odt_), tempo_round_product((u + v) * w(k, 1), odt_));"),
                         ("a = b + 1.0e-5f * dt_;", "a = b + tempo_round_product(1.0e-5f, dt_);"),
                         ("a = b - s * C.global_dt * (1.0f / n) + c * dt_ / d;", "a = b - s * C.global_dt * (1.0f / n) + c * dt_ / d;")):
        got = rounded_step_source(head + text + "\nz = q * dt_;\n}")
        assert got.endswith(head + wanted + "\nz = tempo_round_product(q, dt_);\n}"), got


def _program(tempo, mode):
    from woof.hex.mpasphys import resources_build as resources
    source = tempo.cuda_source(resources.tempo_maths(resources._vendored_maths()), max_levels=59, numerics=mode)
    end = max(source.index("\n}\n", source.index(name)) for name in (CLEANUP, UPDATE)) + 3
    slope = re.search(r"cloud_check_and_update\([^)]*?(\w+)\s*\*\s*ilamc", source).group(1)      # binary64 in the exact column
    return source[:end] + KERNEL.replace("ILAMC", slope), numerics.options(tempo_v303.COMPILE_OPTIONS, numerics=mode)


def _operations(tempo, mode):
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    source, options = _program(tempo, mode)
    program = nvrtc.createProgram(source, "tempo_update.cu", (), ())
    try:
        nvrtc.compileProgram(program, ("--gpu-architecture=compute_89", *options))
        ptx = nvrtc.getPTX(program).decode()
    except nvrtc.NVRTCError:
        pytest.fail(nvrtc.getProgramLog(program)[-3000:])
    finally:
        nvrtc.destroyProgram(program)
    body = ptx[ptx.index("freeze_and_update("):]
    return len(re.findall(r"\bfma\.rn", body)), len(re.findall(r"\bmul\.rn(?:\.ftz)?\.f32\b", body))


@TEMPOS
def test_the_compiled_update_fuses_nothing(tempo):
    """From the freezing to the last update, under the options a plain run compiles with (needs no card)."""
    fused, separate = _operations(tempo, "fast")
    print("fast", fused, separate, "strict", _operations(tempo, "strict"))
    assert fused == 0 and separate >= 4
