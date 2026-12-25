"""Rain on cold, patchy snow warms the ground to 0 C and no further (the Noah land surface, woof.core.noah_rain).

THE BREAKAGE THIS PREVENTS: Noah froze all the rain that fell on ground below freezing and gave its latent heat to the surface, so
spots of a winter 2 m map stood 10 to 20 C over their surroundings in the rain. The kernel's own text is compiled for the CPU
here and stepped on one column, once as WRF has it and once as a run compiles it.
"""
import ctypes
import shutil
import subprocess
import sys

import numpy as np
import pytest

from woof import numerics
from woof.core import kernels, noah, noah_rain
from woof.core.noah import load_tables, pack_params

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ to compile the kernel text for the CPU")

SHIM = r"""#include <cmath>
#include <cstring>
#include <algorithm>
#define __device__
#define __host__
#define __global__
#define __constant__ static const
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(...)
struct Id { int x, y, z; };
static Id blockIdx{0,0,0}, threadIdx{0,0,0}, blockDim{64,1,1}, gridDim{1,1,1};
template<class A, class B> static inline A as(B b) { A a; std::memcpy(&a, &b, sizeof a); return a; }
static inline unsigned __float_as_uint(float x) { return as<unsigned>(x); }
static inline int __float_as_int(float x) { return as<int>(x); }
static inline float __uint_as_float(unsigned x) { return as<float>(x); }
static inline float __int_as_float(int x) { return as<float>(x); }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fsqrt_rn(float a) { return sqrtf(a); }
static inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
static inline double __dadd_rn(double a, double b) { return a + b; }
static inline double __dsub_rn(double a, double b) { return a - b; }
static inline double __dmul_rn(double a, double b) { return a * b; }
static inline double __ddiv_rn(double a, double b) { return a / b; }
static inline double __fma_rn(double a, double b, double c) { return fma(a, b, c); }
static inline float __double2float_rn(double a) { return (float)a; }
static inline float __double2float_rz(double a) { return (float)a; }
static inline long long __double_as_longlong(double x) { return as<long long>(x); }
static inline double __longlong_as_double(long long x) { return as<double>(x); }
static inline unsigned long long __double_as_ulonglong(double x) { return as<unsigned long long>(x); }
static inline int __double2hiint(double x) { return (int)(as<unsigned long long>(x) >> 32); }
static inline int __double2loint(double x) { return (int)(as<unsigned long long>(x)); }
static inline double __hiloint2double(int h, int l) { return as<double>(((unsigned long long)(unsigned)h << 32) | (unsigned)l); }
static inline int atomicExch(int* p, int v) { int old = *p; *p = v; return old; }
using std::isfinite; using std::isnan;
"""
SNOW, DT, DZS = 1.0, 18.0, (0.1, 0.3, 0.6, 1.0)


@pytest.fixture(scope="module")
def params():
    return pack_params(load_tables())


@pytest.fixture(scope="module")
def columns(tmp_path_factory):
    """(WRF's column, the column a run compiles), each a function of the launch arguments."""
    made = []
    with pytest.MonkeyPatch.context() as patch:
        for limit in (False, True):
            patch.setattr(noah_rain, "applies", lambda: limit)
            where = tmp_path_factory.mktemp("limit" if limit else "wrf")
            (where / "column.cpp").write_text(SHIM + kernels.module_source("noah"), encoding="utf-8")
            subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-fPIC", "-shared", "-o", str(where / "column.so"),
                            str(where / "column.cpp")], check=True)
            made.append(ctypes.CDLL(str(where / "column.so")).noah_column)
    return made


@pytest.fixture
def step(columns, params, monkeypatch):
    """Both columns stepped once: [state by name, ...]."""
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(noah, "_device_tables", lambda params, dzs: tuple(
        np.ascontiguousarray(a, np.float32) for a in (params.veg, params.soil, params.gen, dzs)))

    def run(*, rain_mm_h, air=273.65, ground=272.5, snow=SNOW, glw=290.0, swdown=0.0):
        out = []
        for column in columns:
            qgh = 0.622 * 611.2 * np.exp(17.67 * (air - 273.15) / (air - 29.65)) / 90000.0
            col = dict(psfc=90200.0, sfcprs=90000.0, sfctmp=air, qv1=0.95 * qgh, qgh=qgh, dz8w1=40.0, glw=glw, swdown=swdown,
                       rainbl=rain_mm_h / 3600.0 * DT, sr=0.0, chs=0.01, cqs2=0.02, chs2=0.01, rib=0.0, vegfra=60.0,
                       shdmin=10.0, shdmax=90.0, tmn=279.0, xland=1.0, xice=0.0, snoalb=0.65, embck=0.95, tsk=ground,
                       canwat=0.0, snow=snow, snowh=snow * 0.005, snowc=0.05, smois=np.full(4, 0.25), sh2o=np.full(4, 0.25),
                       tslb=np.array([273.4, 274.5, 276.5, 278.5]), albedo=0.19, albbck=0.19, emiss=0.95, z0=0.1, znt=0.1,
                       lai=2.0)
            state = {name: (np.full((4, 1, 1), 0, np.float32) if name in noah._F3D else np.zeros((1, 1), np.float32))
                     for name in (*noah._F2D, *noah._F3D)}
            state.update(ivgtyp=np.array([[10]], np.int32), isltyp=np.array([[6]], np.int32), ebal=np.zeros((1, 1), np.int32))
            for name, value in col.items():
                if name in state:
                    state[name][...] = np.asarray(value).reshape(state[name].shape)

            def kernel(grid, block, args, column=column):
                column(*(a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray)
                         else ctypes.c_int(int(a)) if isinstance(a, np.integer) else ctypes.c_float(float(a)) for a in args))
            monkeypatch.setattr(kernels, "get_kernel", lambda module, name: kernel)
            noah.launch_noah(state, params, DT, DZS)
            out.append({name: np.array(value).ravel().astype(float) for name, value in state.items()})
        return out
    return run


@pytest.mark.parametrize("rain", [2.0, 10.0, 25.0])
def test_rain_on_cold_patchy_snow_stops_at_freezing(step, rain):
    wrf, now = step(rain_mm_h=rain)
    # The air is at 273.65 K. The heaviest rain is warmer than the ground and brings it a little above.
    assert 273.0 <= now["tsk"][0] <= 273.9 and wrf["tsk"][0] > 273.15 + 0.7 * rain, (wrf["tsk"], now["tsk"])
    # Every drop is still there: what did not freeze went from the snow to the leaves, the soil or the runoff.
    held = lambda state: state["snow"][0] + state["canwat"][0] + (state["smois"] * np.asarray(DZS) * 1000.0).sum()
    fell = rain / 3600.0 * DT
    for state in (wrf, now):
        gone = state["sfcrunoff"][0] + state["udrunoff"][0] + state["qfx"][0] * DT
        assert held(state) + gone == pytest.approx(SNOW + 500.0 + fell, abs=2e-3)
    assert now["snow"][0] < SNOW + 0.5 * fell
    if now["ebal"][0] != 3:                                    # WRF's own clipped case, which no residual is asked of
        assert abs(now["reslin"][0]) < 0.5                     # W/m2: the surface balance still closes


def test_ground_that_stays_frozen_and_a_dry_column_are_as_before(step):
    wrf, now = step(rain_mm_h=0.5, air=273.3, ground=262.0, snow=40.0, glw=200.0)
    assert wrf["tsk"][0] < 273.15
    for name in ("tsk", "snow", "hfx", "smois", "tslb"):
        np.testing.assert_allclose(now[name], wrf[name], rtol=1e-6)
    for ground in (262.0, 272.5, 274.0):
        wrf, now = step(rain_mm_h=0.0, ground=ground)
        for name, value in wrf.items():
            np.testing.assert_array_equal(now[name], value)


@pytest.mark.parametrize("name", sorted(noah_rain.UNITS))
def test_strict_numerics_and_the_adjoint_compile_wrfs_text(monkeypatch, name):
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    wrf = kernels.module_source(name)
    assert "gpuwm.core.noah_rain" not in wrf
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    if not kernels_exact():
        assert kernels.module_source(name).count("gpuwm.core.noah_rain") >= 1
    from woof.core import regional_speed
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert kernels.module_source(name) == wrf


def kernels_exact():
    from woof.wrf_exact import ENABLED
    return ENABLED
