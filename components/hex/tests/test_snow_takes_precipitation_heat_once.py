"""Rain and snowfall give a snow surface their heat once (LB1: Noah's snow and land ice; LB2: sea ice).

THE BREAKAGE THIS PREVENTS: MPAS-A's Noah counts it twice. With the air 9 C warmer than the snow, 6 mm of snowfall an hour
warmed the surface by 32 W/m2 more than it holds, and snowfall colder than the pack cooled it twice. NOAHRES, the scheme's
own residual of the surface balance, showed the doubled part. The emitted text of each mode is run on the processor here.
"""
import ctypes
import re
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import noah_ground, noah_v842 as noah, seaice_v842 as seaice
from woof.hex.mpasphys.driver_v842 import Backend, resolve_namelist, table_declarations
from test_noah_ground_v842 import FLOATS, GRASS, HOST, INTEGERS, column, tables

LAND_ICE, CP_WATER, CP_ICE = 15, 4218.0, 2106.0
OTHERS = tuple(sorted(set(noah_ground.CORRECT_MODE_SOURCE) - {"LB1"}))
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
    """(corrections, changes to the column, steps) -> the driver's column after its last step, as a card would leave it."""
    folder, table, made = tmp_path_factory.mktemp("land"), tables(), {}

    def run(corrections, steps=1, **changes):
        if corrections not in made:
            text = noah.cuda_source(corrections)
            text = text[text.index(noah._CORE_CUDA[:200]):text.index(noah._LANDUSE_CUDA)]
            made[corrections] = built(folder, "noah" + "".join(corrections), HOST + text.replace(
                "fminf(", "std::fmin(").replace("fmaxf(", "std::fmax(") + """
extern "C" void land(float* x,int* ix,const NoahTables* t,int* status) { replay_driver(x,ix,t,status,1); }
""").land
        x, ix = column(changes.pop("vegetation"), **{"SNOW": 60.0, "SNOWH": 0.24, "SNOWC": 1.0, "ALBEDO": 0.6, **changes})
        for _ in range(steps):
            x[0, [FLOATS["CHS"], FLOATS["CQS2"]]] = 0.002
            status = np.zeros(1, np.int32)
            made[corrections](*map(address, (x, ix, table, status)))
            assert status[0] == 0
        return {name: float(x[0, k]) for name, k in FLOATS.items()}
    return run


@pytest.fixture(scope="module")
def sea(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("sea"), {}

    def run(corrections, steps=1, **changes):
        if corrections not in made:
            text = re.sub(r"asm\s*(?:volatile\s*)?\(\s*(\".*?\")\s*:.*?\)\);", in_c, seaice.cuda_source(4, corrections), flags=re.S)
            made[corrections] = built(folder, "seaice" + "".join(corrections), SEA_HOST + text).seaice_noah
        values = {"t3d": 265.0, "qv3d": 0.0015, "dz8w": 30.0, "sr": 0.0, "glw": 194.5, "qgh": 0.002, "swdown": 0.0, "rainbl": 0.0,
                  "snoalb2d": 0.7, "xice": 1.0, "rib": 0.0, "chs": 0.002, "cqs2": 0.002, "emiss": 0.95, "albedo": 0.65, "z02d": 0.05,
                  "snow": 60.0, "tsk": 262.0, "snowc": 1.0, "snowh2d": 0.24, "qsfc": 0.0015, **changes}
        # One cell: its levels and layers follow each other.
        a = [np.full(4, values.get(name, 0.0), np.float32) for name in seaice.FIELDS]
        a[seaice.FIELDS.index("tslb")][:] = 265.0, 268.0, 270.0, 271.0
        a[seaice.FIELDS.index("p8w3d")][:2] = 98000.0, 97600.0
        pointers = (ctypes.c_void_p * len(a))(*[address(v) for v in a])
        for _ in range(steps):
            a[seaice.FIELDS.index("cqs2")][:] = 0.002
            errors, last = np.zeros(1, np.int32), np.zeros(1, np.int32)
            f, i = ctypes.c_float, ctypes.c_int
            made[corrections](pointers, i(1), i(4), f(18.0), i(0), f(0.65), i(0), f(3.0), i(0), f(1e10), f(1e-3), f(0.5), i(0), i(7),
                              address(errors), address(last))
            assert errors[0] == 0
        return {name.upper(): float(v[0]) for name, v in zip(seaice.FIELDS, a)}
    return run


SURFACES = ("snow", "land ice", "sea ice")
WEATHER = [dict(rain=6.0, air=258.0, ground=263.0, sun=300.0),      # snowfall colder than the pack
           dict(rain=6.0, air=268.0, ground=262.0, sky=150.0),      # and warmer
           dict(rain=1.2, air=274.0, ground=262.0, sky=150.0)]      # freezing rain


@pytest.fixture
def step(land, sea):
    def run(surface, once, *, rain, air, ground, sun=0.0, sky=230.0, steps=1, others=()):
        vapour = 0.9 * 0.622 * 611.2 * np.exp(17.67 * (air - 273.15) / (air - 29.65)) / 98000.0
        if surface == "sea ice":
            out = sea(("LB2",) * once, steps, t3d=air, qv3d=vapour, qgh=vapour / 0.9, glw=sky, swdown=sun, rainbl=rain / 200.0, tsk=ground)
            out["SNOWH"] = out["SNOWH2D"]
            return out
        return land(tuple(sorted(("LB1",) * once + others)), steps, vegetation=LAND_ICE if surface == "land ice" else GRASS, air=air,
                    vapour=vapour, QGH=vapour / 0.9, GLW=sky, SWDOWN=sun, RAINBL=rain / 200.0, TSK=ground, soil=(265.0, 268.0, 270.0, 271.0))
    return run


def heat_and_curve(state, rain, air):
    """W/m2: what the precipitation brings the surface, and the curve of its radiation that Noah's straight line leaves out."""
    skin = state["TSK"]
    curve = state["EMISS"] * 5.67e-8 * (skin ** 4 - air ** 4 - 4.0 * air ** 3 * (skin - air))
    return (CP_ICE if air <= 273.15 else CP_WATER) * rain / 3600.0 * (air - skin), curve


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("weather", WEATHER)
def test_the_heat_of_the_precipitation_is_taken_once(step, surface, weather):
    exact, now = step(surface, False, **weather), step(surface, True, **weather)
    for state, times in ((exact, 1.0), (now, 0.0)):
        heat, curve = heat_and_curve(state, weather["rain"], weather["air"])
        assert state["TSK"] < 273.15 and abs(heat) > 4.0
        assert state["NOAHRES"] == pytest.approx(-curve - times * heat, abs=0.2), (surface, times)
    assert (now["TSK"] - exact["TSK"]) * (weather["air"] - exact["TSK"]) < 0.0       # it was pulled too far toward the air
    assert now["SNOW"] == pytest.approx(exact["SNOW"], abs=2e-3)


@pytest.mark.parametrize("surface", SURFACES[:2])
def test_a_plain_run_takes_it_once_too(step, surface):
    # There the snow holds heat as well (RP12): what the step leaves over is that heat, and nothing of the snowfall's.
    weather = dict(rain=6.0, air=268.0, ground=262.0, sky=150.0, others=OTHERS)
    for once, times in ((False, 1.0), (True, 0.0)):
        before, state = (step(surface, once, steps=steps, **weather) for steps in (40, 41))
        heat, curve = heat_and_curve(state, weather["rain"], weather["air"])
        held = state["SNOW"] * min(1.0, 0.05 / state["SNOWH"]) * CP_ICE * state["SNOWC"] / 18.0 * (state["TSK"] - before["TSK"])
        assert heat > 5.0 and state["NOAHRES"] == pytest.approx(held - curve - times * heat, abs=0.5), (surface, once)


@pytest.mark.parametrize("surface", SURFACES)
def test_a_dry_step_and_bare_ground_keep_every_word(step, land, surface):
    for weather in (dict(rain=0.0, air=258.0, ground=262.0), dict(rain=0.0, air=278.0, ground=273.0, sky=330.0)):
        assert step(surface, False, **weather) == step(surface, True, **weather)
    if surface == "snow":
        bare = dict(vegetation=GRASS, SNOW=0.0, SNOWH=0.0, SNOWC=0.0, TSK=278.0, air=280.0, RAINBL=0.03, soil=(280.0, 280.0, 280.0, 280.0))
        assert land((), **bare) == land(("LB1",), **bare)


@pytest.mark.parametrize("pins, suite", [(None, "convection_permitting"), (None, "mesoscale_reference")])
def test_every_plain_run_with_noah_takes_both(pins, suite):
    text = f"&physics\nconfig_physics_suite='{suite}'\n/"
    run = resolve_namelist(text, physics_mode="correct", default_backend="hex-cuda")
    assert {"LB1", "LB2"} <= run.corrections and not {gap.finding for gap in run.gaps} & {"LB1", "LB2"}
    assert not {"LB1", "LB2"} & resolve_namelist(text, physics_mode="exact", default_backend="hex-cuda").corrections
    one = resolve_namelist(text, physics_mode="correct", correct_skip=("LB1",), default_backend="hex-cuda").corrections
    assert "LB1" not in one and "LB2" in one
    assert "LB1" in table_declarations("land_surface", "sf_noah", Backend.HEX_CUDA)
