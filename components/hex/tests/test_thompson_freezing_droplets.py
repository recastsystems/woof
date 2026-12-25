"""Freezing the last of a cloud below -38 C takes no crystals from the ice, and makes none without water.

Breakage: with a fixed droplet number the sources and then the evaporation each take the whole number of a used-up cloud, so
the number left is minus 100 to minus 300 per cm3. Where rounding leaves a trace of cloud water, the freezing of that trace
(module_mp_thompson.F:3561-3569) took as many crystals from the ice of the layer. The block is taken from the text a run
compiles and run on the processor.
"""
import ctypes
import re
import shutil
import subprocess

import pytest

from woof.hex.mpasphys import thompson_aero_v842 as aero, thompson_v842 as classic
from woof.hex.mpasphys.driver_v842 import resolve_namelist
from test_mpasphys_correct_mode_v842 import deck

HARNESS = """#include <algorithm>
#include <cmath>
using std::round;
#define tc_add(a,b) ((a)+(b))
#define tc_sub(a,b) ((a)-(b))
#define tc_mul(a,b) ((a)*(b))
#define tc_mul_rn(a,b) ((a)*(b))
#define tc_div(a,b) ((a)/(b))
template<class A,class B> static auto tc_max(A a,B b) {using T=decltype(a+b);return std::max(T(a),T(b));}
template<class A,class B> static auto tc_min(A a,B b) {using T=decltype(a+b);return std::min(T(a),T(b));}
%s
extern "C" void freeze(float cloud, float droplets, float taken, float crystals, float *out) {
 int k=1, kts=1, ifdry=0; float dt=18.f, odt=1.f/18.f, hgfr=235.16f, lsub=2.834e6f, lfus2, xnc, xrc;
 float qc1d[1]={cloud}, qcten[1]={0.f}, nc1d[1]={droplets}, ncten[1]={-taken/18.f}, qiten[1]={0.f}, niten[1]={0.f};
 float tten[1]={0.f}, temp[1]={225.f}, lvap[1]={2.6e6f}, ocp[1]={1.f/1004.f}, rho[1]={0.45f};
%s
 out[0]=crystals+niten[0]*dt; out[1]=qiten[0]*dt; out[2]=(nc1d[0]+ncten[0]*dt);
}
"""


def _applied(module):
    scheme = "mp_thompson" if module is classic else "mp_thompson_aerosols"
    run = resolve_namelist(deck("none", mode="correct", config_microp_scheme=scheme), backends={"microphysics": "hex-cuda"})
    assert not run.gaps
    return tuple(sorted(set(run.corrections) & set(classic.CORRECT_MODE_SOURCE)))


def _block(text):
    mark = "// MPAS module_mp_thompson.F:"
    assert text.count(mark + "3561\n") == 1
    body = text.split(mark + "3561\n", 1)[1].split(mark + "3570\n", 1)[0]
    tables = re.findall(r"__device__ __constant__ (?:float|double) tc_(?:ccg|cce|ocg2)\[.*?;", text, re.S)
    constants = re.findall(r"static constexpr (?:float|double) (?:am_r|d0c) = .*?;", text)
    assert len(tables) == 3 and len(constants) == 2
    return "\n".join(tables).replace("__device__ __constant__", "static const").replace(" tc_", " ") + "\n" + "\n".join(constants), body + "}"


@pytest.fixture(scope="module", params=[(m, n, w) for m in (classic, aero) for n in ("strict", "fast") for w in (False, True)],
                ids=lambda p: f"{p[0].__name__.split('.')[-1]}-{p[1]}-{'workspace' if p[2] else 'column'}")
def freeze(request, tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("needs g++")
    module, numerics, workspace = request.param
    text = module.cuda_source(device_math_source="// maths", max_levels=55, numerics=numerics, workspace=workspace,
                              corrections=_applied(module))
    folder = tmp_path_factory.mktemp("freeze")
    (folder / "f.cpp").write_text(HARNESS % _block(text))
    subprocess.run([compiler, "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(folder / "f.so"), str(folder / "f.cpp")], check=True)
    call = ctypes.CDLL(str(folder / "f.so")).freeze
    call.argtypes = [ctypes.c_float] * 4 + [ctypes.POINTER(ctypes.c_float)]

    def run(cloud, droplets, taken, crystals):
        out = (ctypes.c_float * 3)()
        call(cloud, droplets, taken, crystals, out)
        return tuple(out)
    return run


N = 100.0e6 / 0.45   # 100 droplets per cm3, by mass of air


def test_a_trace_of_an_evaporated_cloud_takes_no_crystals(freeze):
    crystals, ice, droplets = freeze(3.0e-11, N, 2.0 * N, 4.0e5)
    assert crystals == pytest.approx(4.0e5, rel=0.25) and crystals >= 4.0e5
    assert ice == pytest.approx(3.0e-11, rel=1e-5)


def test_a_cloud_freezes_with_every_droplet(freeze):
    crystals, ice, droplets = freeze(1.0e-3, N, 0.0, 4.0e5)
    assert crystals == pytest.approx(N + 4.0e5, rel=1e-5)
    assert ice == pytest.approx(1.0e-3, rel=1e-5) and abs(droplets) < 1e-4 * N


def test_a_trace_makes_no_more_crystals_than_droplets_of_a_micron(freeze):
    crystals, _, _ = freeze(1.0e-12, N, 0.0, 0.0)
    assert 0.0 < crystals < 1.0e4


@pytest.mark.parametrize("module", (classic, aero))
@pytest.mark.parametrize("numerics", ("strict", "fast"))
def test_exact_physics_keeps_mpas_s_words(module, numerics):
    kept = dict(device_math_source="// maths", max_levels=55, numerics=numerics, workspace=True)
    exact, corrected = module.cuda_source(**kept), module.cuda_source(**kept, corrections=("WB9",))
    assert "frz_most" not in exact and corrected.replace(classic._FREEZING_DROPLETS, "") == exact
