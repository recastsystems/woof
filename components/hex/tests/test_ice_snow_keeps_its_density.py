"""New snow leaves the pack on ice the density its mass gives (SD1: Noah's land ice; SD2: sea ice).

THE BREAKAGE THIS PREVENTS: MPAS-A's SFLX_GLACIAL and SFLX_SEAICE work out the density of the pack with the new snow in it and
then set it to 200 kg/m3. A tenth of a millimetre of snow made a pack of 400 kg/m3 twice as deep in one step, and the
surface of Antarctic sea ice stood 0.46 K too cold after 6 hours. The emitted text of each mode runs on the processor here.
"""
import ctypes
import re
import shutil
import subprocess
from functools import partial

import numpy as np
import pytest

from woof.hex.mpasphys import noah_v842 as noah, seaice_v842 as seaice
from woof.hex.mpasphys.driver_v842 import Backend, resolve_namelist, table_declarations
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist
from test_noah_ground_v842 import FLOATS, GRASS, HOST, column, tables

LAND_ICE = 15
SEA_HOST = """#include <cmath>
#include <cstring>
#include <algorithm>
#define __device__
#define __global__
#define __forceinline__ inline
#define __constant__ static const
struct Cell { int x; }; static Cell blockDim{1}, threadIdx{0}, blockIdx{0};
static float __fadd_rn(float a,float b){return a+b;} static float __fsub_rn(float a,float b){return a-b;}
static float __fmul_rn(float a,float b){return a*b;} static float __fdiv_rn(float a,float b){return a/b;}
static float __fsqrt_rn(float a){return sqrtf(a);} static float __fmaf_rn(float a,float b,float c){return fmaf(a,b,c);}
static double __dadd_rn(double a,double b){return a+b;} static double __dsub_rn(double a,double b){return a-b;}
static double __dmul_rn(double a,double b){return a*b;} static double __ddiv_rn(double a,double b){return a/b;}
static double __fma_rn(double a,double b,double c){return fma(a,b,c);} static float __double2float_rn(double a){return (float)a;}
template<class To,class From> static To bits(From a){To b;std::memcpy(&b,&a,sizeof b);return b;}
static unsigned int __float_as_uint(float a){return bits<unsigned int>(a);} static int __float_as_int(float a){return bits<int>(a);}
static float __uint_as_float(unsigned int a){return bits<float>(a);} static float __int_as_float(int a){return bits<float>(a);}
static long long __double_as_longlong(double a){return bits<long long>(a);}
static double __longlong_as_double(long long a){return bits<double>(a);}
static int atomicMax(int* p,int v){int o=*p;*p=std::max(o,v);return o;}
"""
#: The shared math header writes a few single operations in the card's own language.
IN_C = {"add.rn.f32": "r = a + b;", "sub.rn.f32": "r = a - b;", "mul.rn.f32": "r = a * b;", "div.rn.f32": "r = a / b;",
        "setp.gt.f32": "p = a > b;", "xor.b32": ""}


def in_c(match):
    return next(line for name, line in IN_C.items() if name in match.group(1))


def built(folder, name, text):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    (folder / f"{name}.cc").write_text(text)
    subprocess.run([compiler, "-O1", "-shared", "-fPIC", "-ffp-contract=off", "-w", str(folder / f"{name}.cc"), "-o",
                    str(folder / f"{name}.so")], check=True)
    return ctypes.CDLL(str(folder / f"{name}.so"))


def address(array):
    return array.ctypes.data_as(ctypes.c_void_p)


@pytest.fixture(scope="module")
def land(tmp_path_factory):
    folder, table, made = tmp_path_factory.mktemp("land"), tables(), {}

    def run(corrected, vegetation, *, snow, density, fall, air, ground):
        if corrected not in made:
            text = noah.cuda_source(("SD1",) * corrected)
            text = text[text.index(noah._CORE_CUDA[:200]):text.index(noah._LANDUSE_CUDA)]
            made[corrected] = built(folder, f"noah{corrected:d}", HOST + text.replace(
                "fminf(", "std::fmin(").replace("fmaxf(", "std::fmax(") + """
extern "C" void land(float* x,int* ix,const NoahTables* t,int* status) { replay_driver(x,ix,t,status,1); }
""").land
        x, ix = column(vegetation, SNOW=snow, SNOWH=snow / density, SNOWC=1.0, ALBEDO=0.7, air=air, TSK=ground, RAINBL=fall,
                       soil=(ground + 2.0, ground + 5.0, 268.0, 270.0))
        status = np.zeros(1, np.int32)
        made[corrected](*map(address, (x, ix, table, status)))
        assert status[0] == 0
        return {name: float(x[0, k]) for name, k in FLOATS.items()}
    return run


@pytest.fixture(scope="module")
def sea(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("sea"), {}

    def run(corrected, *, snow, density, fall, air, ground):
        if corrected not in made:
            text = re.sub(r"asm\s*(?:volatile\s*)?\(\s*(\".*?\")\s*:.*?\)\);", in_c, seaice.cuda_source(4, ("SD2",) * corrected), flags=re.S)
            made[corrected] = built(folder, f"seaice{corrected:d}", SEA_HOST + text).seaice_noah
        values = {"t3d": air, "qv3d": 0.0005, "dz8w": 30.0, "sr": 1.0, "glw": 170.0, "qgh": 0.0006, "swdown": 0.0, "rainbl": fall,
                  "snoalb2d": 0.7, "xice": 1.0, "rib": 0.0, "chs": 0.002, "cqs2": 0.002, "emiss": 0.98, "albedo": 0.8, "z02d": 0.05,
                  "snow": snow, "tsk": ground, "snowc": 1.0, "snowh2d": snow / density, "qsfc": 0.0005}
        a = [np.full(4, values.get(name, 0.0), np.float32) for name in seaice.FIELDS]
        a[seaice.FIELDS.index("tslb")][:] = ground + 2.0, ground + 5.0, 268.0, 270.0
        a[seaice.FIELDS.index("p8w3d")][:2] = 98000.0, 97600.0
        pointers = (ctypes.c_void_p * len(a))(*[address(v) for v in a])
        errors, last = np.zeros(1, np.int32), np.zeros(1, np.int32)
        f, i = ctypes.c_float, ctypes.c_int
        made[corrected](pointers, i(1), i(4), f(18.0), i(0), f(0.65), i(0), f(3.0), i(0), f(1e10), f(1e-3), f(0.5), i(0), i(7),
                        address(errors), address(last))
        assert errors[0] == 0
        out = {name.upper(): float(v[0]) for name, v in zip(seaice.FIELDS, a)}
        out["SNOWH"] = out["SNOWH2D"]
        return out
    return run


COLD = dict(air=255.0, ground=253.0)


@pytest.fixture(params=("land ice", "sea ice"))
def ice(request, land, sea):
    return (lambda corrected, **c: land(corrected, LAND_ICE, **c)) if request.param == "land ice" else sea


def test_a_tenth_of_a_millimetre_of_snow_keeps_the_pack(ice):
    pack = dict(snow=120.0, density=400.0, fall=0.1, **COLD)
    was, now = ice(False, **pack), ice(True, **pack)
    for state in (was, now):
        assert state["SNOW"] == pytest.approx(120.1, abs=0.02)
    assert was["SNOW"] / was["SNOWH"] == pytest.approx(200.0, abs=2.0)
    # The new snow lies at its own density, about 50 kg/m3; the mean of the two is what the pack has.
    assert now["SNOW"] / now["SNOWH"] == pytest.approx(400.0, rel=0.02)
    # The deeper pack hid the ground's heat: its surface was colder.
    assert was["TSK"] < now["TSK"] - 0.01


def test_without_new_snow_every_word_is_the_same(ice):
    for weather in (dict(fall=0.0, **COLD), dict(fall=0.0, air=275.0, ground=272.0)):
        pack = dict(snow=120.0, density=400.0, **weather)
        assert ice(False, **pack) == ice(True, **pack)


def test_the_land_without_ice_has_no_such_line(land):
    pack = dict(snow=120.0, density=400.0, fall=0.1, **COLD)
    assert land(False, GRASS, **pack) == land(True, GRASS, **pack)


@pytest.mark.parametrize("suite", ["convection_permitting", "mesoscale_reference", "rrfs_convection_permitting",
                                   "rrfs_mesoscale_reference"])
def test_every_plain_run_with_noah_ice_has_both(suite):
    resolve = route_namelist if suite.startswith("rrfs") else partial(resolve_namelist, default_backend="hex-cuda")
    text = f"&physics\nconfig_physics_suite='{suite}'\n/"
    assert {"SD1", "SD2"} <= resolve(text, physics_mode="correct").corrections
    assert not {"SD1", "SD2"} & resolve(text, physics_mode="exact").corrections
    one = resolve(text, physics_mode="correct", correct_skip=("SD2",)).corrections
    assert "SD2" not in one and "SD1" in one


def test_the_slots_declare_them():
    assert "SD1" in table_declarations("land_surface", "sf_noah", Backend.HEX_CUDA)
    assert all("SD2" in table_declarations("seaice", scheme, Backend.HEX_CUDA) for scheme in ("sf_noah", "sf_noahmp"))
