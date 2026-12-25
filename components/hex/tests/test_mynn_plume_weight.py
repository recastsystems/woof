# SPDX-License-Identifier: Apache-2.0
"""PB7: a cloudy plume of MPAS-A's MYNN weighs what its own temperature and water say.

THE BREAKAGE: ``condensation_edmf`` adds the latent heat of a plume's cloud to its potential temperature without the Exner
function, so the plume is too heavy (0.22 K with 1.9 g/kg at 850 hPa, 0.72 K with 2.7 g/kg at 700 hPa) and stops too low.
The routine and its own inverse, ``condensation_edmf_r``, are taken from the text the scheme compiles and run on the CPU:
there and back has to give the plume that went in.
"""
import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys import bl_mynn_v842 as v842
from woof.hex.mpasphys.driver_v842 import resolve_namelist
from woof.hex.mpasphys.rrfs import bl_mynnedmf_c6d08709 as pin6, bl_mynnedmf_c942418 as pin9, bl_mynnedmf_v611 as v611

CXX = shutil.which("c++")
XLVCP, RCP = 2.5e6 / 1004.5, 287.0 / 1004.5
HEAD = """#include <cmath>
struct MynnFrame {MynnFrame(int) {}}; static const int arena=0;
template<class T> static T mynn_max(T a,T b) {return a>b?a:b;}
template<class T> static T mynn_min(T a,T b) {return a<b?a:b;}
static float mynn_abs(float a) {return std::fabs(a);} static float mynn_pow(float a,float b) {return std::pow(a,b);}
static float mpas_add(float a,float b) {return a+b;} static float mpas_sub(float a,float b) {return a-b;}
static float mpas_mul(float a,float b) {return a*b;} static float mpas_div(float a,float b) {return a/b;}
struct None_ {}; static const float t0c=273.15f, tice=240.f, p1000mb=1.e5f, rcp=287.f/1004.5f, cp=1004.5f, xlv=2.5e6f;
static const float xlvcp=xlv/cp, rvovrd=461.6f/287.f;
/* over water, Bolton: the same curve for both routines is all this test needs */
static float f_qsat_blend(float t,float,float,float p,None_) {float e=611.2f*std::exp(17.67f*(t-273.15f)/(t-29.65f)); return 0.622f*e/(p-e);}
#define __device__ static
#define __noinline__
"""


def _routine(source, name):
    lines = source.split("\n")
    first = next(i for i, line in enumerate(lines) if f"void {name}(" in line)
    last = next(i for i in range(first + 1, len(lines)) if "__device__" in lines[i])
    return "\n".join(lines[first:last]) + "\n"


@pytest.fixture(scope="module")
def plume(tmp_path_factory):
    if CXX is None:
        pytest.skip("needs a C++ compiler")

    def build(corrections):
        source = v842.module_source("", corrections, numerics="fast")
        text = HEAD + _routine(source, "f_condensation_edmf") + _routine(source, "f_condensation_edmf_r") + """
extern "C" void there(float qt,float thl,float p,float *thv,float *qc) {*qc=0.f; f_condensation_edmf(qt,thl,p,2000.f,*thv,*qc);}
extern "C" void back(float qt,float thv,float p,float *thl,float *qc) {*qc=0.f; f_condensation_edmf_r(qt,*thl,p,2000.f,thv,*qc);}
"""
        where = tmp_path_factory.mktemp("plume")
        (where / "p.cpp").write_text(text)
        subprocess.run([CXX, "-O1", "-shared", "-fPIC", "-o", str(where / "p.so"), str(where / "p.cpp")], check=True)
        lib = ctypes.CDLL(str(where / "p.so"))

        def run(qt, thl, p):
            out = [ctypes.c_float() for _ in range(4)]
            f = ctypes.c_float
            lib.there(f(qt), f(thl), f(p), ctypes.byref(out[0]), ctypes.byref(out[1]))
            lib.back(f(qt), out[0], f(p), ctypes.byref(out[2]), ctypes.byref(out[3]))
            return [o.value for o in out]
        return run
    return build


# total water, liquid-water potential temperature, pressure: 1.9 g/kg of cloud at 850 hPa and 2.7 g/kg at 700 hPa
PLUMES = [(13.8e-3, 296.0, 85000.0), (12.4e-3, 304.0, 70000.0)]


@pytest.mark.parametrize("qt, thl, p", PLUMES)
def test_a_plume_there_and_back_is_the_plume_that_went_in(plume, qt, thl, p):
    exner = (p / 1.0e5) ** RCP
    thv, qc, again, _ = plume({"PB3", "PB4", "PB5", "PB6", "PB7", "RP7"})(qt, thl, p)
    assert qc > 1.0e-3
    assert thv == pytest.approx((thl + XLVCP / exner * qc) * (1 + qt * (461.6 / 287 - 1) - 461.6 / 287 * qc), abs=2e-3)
    assert again == pytest.approx(thl, abs=0.02)
    old, old_qc, old_again, _ = plume(())(qt, thl, p)
    assert old_qc == qc and thv - old == pytest.approx(XLVCP * qc * (1 / exner - 1), rel=0.02) and thv - old > 0.2
    assert thl - old_again > 0.4


@pytest.mark.parametrize("text", [pin6, pin9, v611])
def test_the_mynn_edmf_versions_have_it_in_their_own_text(text):
    lines = re.findall(r"^thv = .*xlvcp.*$", text.module_cuda(()), re.M)
    assert len(lines) == 2 and all("r6_div(xlvcp, exn)" in line for line in lines)


def test_it_is_on_by_default_and_never_in_exact_mode():
    deck = "&physics\nconfig_physics_suite='convection_permitting'\n/"
    on, off = (resolve_namelist(deck, default_backend="hex-cuda", physics_mode=mode) for mode in ("correct", "exact"))
    assert "PB7" in on.corrections and not off.corrections
    exact = "thv = mpas_mul(mpas_add(thl, mpas_mul(xlvcp, qc)), "
    assert v842.MYNN_MODULE_CUDA.count(exact) == 1 and exact not in v842.module_source("", {"PB7"}, numerics="strict")
