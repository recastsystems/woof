"""A trace of cloud ice in dry air does not stop snow and graupel from sublimating in the plain WSM6.

Breakage: with the mass of one crystal flushed to zero the ice rate is 0, the native test ``pidep < 0`` fails, and the growth
branch hands the trace the whole saturation deficit. ``ifsat`` then ends the step's sublimation: snow kept up to 4e-5 kg/kg a
step that the ordinary form returns to vapour. The block is taken from the text a plain run compiles and run on the CPU.
"""
import ctypes
import shutil
import subprocess

import pytest

from woof.hex.mpasphys import wsm6_v842 as w

HEADER = ("__device__ float mp_exp(float x) {return thompson_aa_expf(x);}\n"
          "__device__ float mp_log(float x) {return thompson_aa_logf(x);}\n"
          "__device__ float mp_log10(float x) {return ubm_log10f(x);}\n"
          "__device__ float mp_pow(float x,float y) {return tc_pow(x,y);}\n")
C = """#include <cmath>
template<class A,class B> static auto add(A a,B b) {return a+b;}
template<class A,class B> static auto sub(A a,B b) {return a-b;}
template<class A,class B> static auto mul(A a,B b) {return a*b;}
template<class A,class B> static auto div(A a,B b) {return a/b;}
static float mp_max(float a,float b) {return a>b?a:b;}
static float mp_min(float a,float b) {return a<b?a:b;}
static float mp_abs(float a) {return std::fabs(a);}
extern "C" int block(float diameter, float humidity, float ice, float satdt, float *rate) {
int i=1,its=1,ite=1,k=1,kts=1,kte=1,ifsat=0; float supice, dtcld=18.f;
float pidep[1]={0.f}, prevp[1]={0.f}, xni[1]={1.e3f}, qi[1]={ice}, rh[2]={humidity,humidity}, work1[2]={1.e5f,1.e5f};
%s
*rate=pidep[0]; return ifsat;
}
"""


def _block(numerics):
    text = w.cuda_source(HEADER, max_levels=55, numerics=numerics)
    start = text.index("// mp_wsm6.F90:1093")
    start = text.rindex("\n", 0, start) + 1
    end = text.index("\n", text.index("// mp_wsm6.F90:1102", start))
    return text[start:end] + "\n}"


@pytest.fixture(scope="module", params=["fast", "strict"])
def block(request, tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("needs g++")
    folder = tmp_path_factory.mktemp("ice")
    (folder / "block.cpp").write_text(C % _block(request.param))
    subprocess.run([compiler, "-O1", "-shared", "-fPIC", "-o", str(folder / "block.so"), str(folder / "block.cpp")], check=True)
    call = ctypes.CDLL(str(folder / "block.so")).block
    call.argtypes = [ctypes.c_float] * 4 + [ctypes.POINTER(ctypes.c_float)]

    def run(diameter, humidity, ice, satdt):
        rate = ctypes.c_float()
        return call(diameter, humidity, ice, satdt, ctypes.byref(rate)), rate.value
    return request.param, run


def test_a_trace_takes_no_more_than_it_has(block):
    numerics, run = block
    # one crystal's mass: 1e-36 kg/kg / 1e3 per m3, below the smallest normal number. Flushed it is a size of 0.
    diameter = 0.0 if numerics == "fast" else 3.8e-19
    done, rate = run(diameter, 0.6, 1e-36, -2.4e-6)
    assert done == 0, "a trace of ice ended the sublimation of snow and graupel"
    assert abs(rate) <= 1e-36 / 18.0 * 1.0001


def test_real_ice_is_as_before(block):
    _, run = block
    done, rate = run(1e-4, 0.6, 1e-3, -1e-4)
    assert done == 0 and rate == pytest.approx(4 * 1e-4 * 1e3 * -0.4 / 1e5, rel=1e-6)
    done, rate = run(1e-4, 1.2, 1e-3, 1e-4)
    assert done == 0 and rate == pytest.approx(4 * 1e-4 * 1e3 * 0.2 / 1e5, rel=1e-6)


def test_the_strict_text_keeps_the_native_test():
    assert w._ICE_SUBLIMES in w.CUDA_MODULES
    assert _block("strict").count("by the humidity") == 0 and _block("fast").count("by the humidity") == 1
