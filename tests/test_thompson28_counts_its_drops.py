"""Thompson 28 takes no more droplets from a level than it has.  CPU only: the two kernels' own text, compiled for the
processor in its 32-bit form.

Breakage this prevents: WRF's sinks may add up to more than the droplets of a level; where hardly any cloud is left the
level then ended with fewer than none, and freezing gave that number, or droplets of no water, to the ice crystals.
"""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof import numerics
from woof.core import kernels, thompson_f32

SHIM = """
#include <cmath>
#include <cstring>
#include <cstdint>
using namespace std;
#define __device__ static inline
#define __forceinline__
#define __noinline__
#define __global__
#define __constant__ static const
#define __restrict__
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fsqrt_rn(float a) { return sqrtf(a); }
static inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
struct Dim { int x, y, z; };
static Dim blockIdx, threadIdx; static const Dim blockDim = {1, 1, 1};
"""
CALLS = {
    "thompson_aerosol_warm": """
extern "C" void run(const float *qc0, const float *qc, const float *nc, const float *rho, float *ncten, float dt, int n) {
  for (blockIdx.x = 0; blockIdx.x < n; ++blockIdx.x) thompson_aa_ncten_balance(qc0, qc, nc, rho, ncten, dt, n); }""",
    "thompson_aerosol_sed": """
extern "C" void run(float *qc, float *qi, float *ni, float *t, const float *nc, const float *ni0, float *ncten,
                    const float *p, const float *qv, float dt, int n) {
  for (blockIdx.x = 0; blockIdx.x < n; ++blockIdx.x) thompson_aa_final_phase_cleanup(qc, qi, ni, t, nc, ni0, ncten, p, qv,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dt, n); }""",
}
DROP = 523.5988 * 1e-18                                   # kg of a droplet 1 micron across


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    compiler, folder, built = shutil.which("c++"), tmp_path_factory.mktemp("aa"), {}
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")

    def build(unit, mode):
        if (unit, mode) not in built:
            was, numerics._mode = numerics._mode, mode
            try:
                text = thompson_f32.rewrite_aerosol_source(unit, kernels._KDIR)
            finally:
                numerics._mode = was
            source = folder / f"{unit}_{mode}.cc"
            source.write_text(SHIM + text + CALLS[unit])
            subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-w", str(source), "-o",
                            str(source.with_suffix(".so"))], check=True)
            built[unit, mode] = ctypes.CDLL(str(source.with_suffix(".so"))).run
        return built[unit, mode]
    return build


def _call(function, *args):
    pointer = ctypes.POINTER(ctypes.c_float)
    function(*(a.ctypes.data_as(pointer) if isinstance(a, np.ndarray) else ctypes.c_int(a) if isinstance(a, int)
               else ctypes.c_float(a) for a in args))


def _left(function, taken):
    """Droplets per kg left where thin cloud (1e-11 kg/kg) of 1000 droplets loses ``taken`` of them in a step."""
    n, dt = taken.size, 18.0
    full = lambda x: np.full(n, x, np.float32)
    nc, ncten = full(1000.0), (-1000.0 * taken / dt).astype(np.float32)
    _call(function, full(1.0e-11), full(1.0e-11), nc, full(0.5), ncten, dt, n)
    return nc + ncten * np.float32(dt)


def test_a_level_loses_no_more_droplets_than_it_has(kernel):
    taken = np.array([0.0, 0.5, 0.9, 1.0, 1.002, 1.5, 3.0])
    fast, strict = (_left(kernel("thompson_aerosol_warm", mode), taken) for mode in ("fast", "strict"))
    assert strict.min() < -1.0                             # WRF's words
    assert fast.min() >= -1e-3
    np.testing.assert_array_equal(fast[:4], strict[:4])    # nothing else moves


def _crystals(function, cloud, droplets, ncten):
    n = cloud.size
    full = lambda x: np.full(n, x, np.float32)
    ni = full(0.0)
    ncten = np.asarray(ncten, np.float32).copy()
    # Ice of 1e-6 kg/kg beside it, of 1000 crystals: its own size bound asks nothing of the number.
    ice, ni = full(1.0e-9), full(1000.0)
    _call(function, cloud.copy(), ice, ni, full(230.0), droplets, full(0.0), ncten, full(3.0e4), full(1.0e-4), 18.0, n)
    return ni - 1000.0


def test_what_freezes_is_the_droplets_of_the_water_that_is_there(kernel):
    cloud = np.array([1e-15, 1e-14, 1e-12, 1e-9, 1e-6], np.float32)
    droplets = np.full(5, 5.0e3, np.float32)
    fast, strict = (_crystals(kernel("thompson_aerosol_sed", mode), cloud, droplets, np.zeros(5)) for mode in ("fast", "strict"))
    np.testing.assert_allclose(strict, 5.0e3, rtol=1e-3)   # WRF: all of them, of 1e-15 kg of water
    np.testing.assert_allclose(fast, np.minimum(5.0e3, cloud / DROP), rtol=1e-3)
    less = _crystals(kernel("thompson_aerosol_sed", "fast"), cloud, droplets, np.full(5, -5.1e3 / 18.0))
    more = _crystals(kernel("thompson_aerosol_sed", "strict"), cloud, droplets, np.full(5, -5.1e3 / 18.0))
    assert (less == 0).all() and (more < -50.0).all()      # a level already short of droplets took crystals away
