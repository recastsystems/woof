"""Snow and graupel stop melting at the same wet bulb at every height in Milbrandt-Yau (TEMPO: test_tempo_melting_balance.py).
CPU only: the scheme's own text, compiled for the processor.

Breakage this prevents: a melting particle takes heat from the air and gives off vapour.  WRF weighs the vapour as a mixing
ratio where the balance needs a density, so its vapour term is a fifth too small at 1000 hPa, 13 percent too large at 700 and
twice too large at 400: snow and graupel in dry air aloft melted too slowly or not at all.
"""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof import numerics
from woof.core import kernels, regional_speed
from woof.core.milbrandt2_constants import ck_vector

SHIM = """
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
using namespace std;
#define __device__
#define __forceinline__
#define __noinline__
#define __global__
#define __constant__ const
#define __shared__
#define __restrict__
#define __launch_bounds__(...)
static inline void __syncthreads() {}
template <class A, class B> static inline B bits(A a) { B b; memcpy(&b, &a, sizeof b); return b; }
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
static inline float __double2float_rn(double a) { return (float)a; }
static inline int __clzll(unsigned long long a) { return a ? __builtin_clzll(a) : 64; }
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return (unsigned __int128)a * b >> 64; }
static inline double __dsqrt_rn(double a) { return sqrt(a); }
static inline double __fma_rn(double a, double b, double c) { return fma(a, b, c); }
static inline unsigned int __float_as_uint(float a) { return bits<float, unsigned int>(a); }
static inline int __float_as_int(float a) { return bits<float, int>(a); }
static inline float __uint_as_float(unsigned int a) { return bits<unsigned int, float>(a); }
static inline float __int_as_float(int a) { return bits<int, float>(a); }
static inline long long __double_as_longlong(double a) { return bits<double, long long>(a); }
static inline double __longlong_as_double(long long a) { return bits<long long, double>(a); }
struct Dim { int x, y, z; };
float fluxes[1];                                          // Milbrandt-Yau's fall, which is not called here
static Dim blockIdx, threadIdx; static const Dim blockDim = {1, 1, 1};
"""
#: One air parcel an index: snow or graupel, no cloud, no rain, so no collision table is opened.
HEAD = """
extern "C" void run(float *qr, float *qs, float *qg, float *t, const float *p, float *qv, float dt, int n) {
  float *zero[40]; for (int i = 0; i < 40; ++i) zero[i] = new float[n]();
  float *deep = new float[n], *one = new float[n]; for (int i = 0; i < n; ++i) { deep[i] = 1e7f; one[i] = 1.f; }
"""
CALL = """  static const float ck[] = {CONSTANTS}; float *many = new float[n], *de = new float[n], *ide = new float[n];
  float *gam = new float[n], *qsw = new float[n], *qsi = new float[n];
  for (int i = 0; i < n; ++i) { many[i] = 1e4f; de[i] = p[i] / (287.05f * t[i]); ide[i] = 1.f / de[i]; gam[i] = sqrtf(1.225f / de[i]);
    qsw[i] = my2_qsat(t[i], p[i], 0); qsi[i] = my2_qsat(t[i], p[i], 1); }
  for (int i = 0; i < n; ++i) { blockIdx.x = i;                       // two levels: the scheme leaves the top one out
    milbrandt2_cold(t, qv, zero[0], qr, zero[1], qs, qg, zero[2], zero[3], zero[4], zero[5], many, many, zero[6], zero[7], p, de, ide,
      gam, qsw, qsi, ck, dt, 2, 1, n); } }"""
PRESSURE = np.array([400.0, 550.0, 700.0, 850.0, 1000.0]) * 100.0
WARM = 2.0                                                # degrees C


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    compiler, folder, built = shutil.which("c++"), tmp_path_factory.mktemp("melting"), {}
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")

    def build(mode):
        if mode not in built:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(numerics, "_mode", mode)
                patch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1" if mode == "fast" else "0")
                text = kernels.module_source("milbrandt2")
            call = CALL.replace("CONSTANTS", ", ".join(repr(float(x)) for x in ck_vector()))
            source = folder / f"{mode}.cc"
            source.write_text(SHIM + text + HEAD + call)
            done = subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-w", "-fpermissive", str(source),
                                   "-o", str(source.with_suffix(".so"))], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr[:3000]
            built[mode] = ctypes.CDLL(str(source.with_suffix(".so"))).run
        return built[mode]
    return build


def _where_it_stops(run, ice):
    """How much less vapour than ice at 0 C asks for, kg/kg, stops 1 g/kg of ``ice`` at 2 C from making rain, by pressure."""
    deficit, stops = np.linspace(0.0, 1.2e-2, 1201), []
    for p in PRESSURE:
        qv = 0.622 * 611.2 / (p - 611.2) - deficit
        n = int((qv > 1e-6).sum())
        f = lambda x: np.array(np.broadcast_to(x, n), np.float32)
        qr, args = f(0.0), (f(1e-3 if ice == "qs" else 0.0), f(1e-3 if ice == "qg" else 0.0), f(273.15 + WARM), f(p), f(qv[:n]))
        run(*(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in (qr, *args)), ctypes.c_float(1.0), ctypes.c_int(n))
        rain = qr > 1e-9
        assert rain[0] and not rain[-1]
        stops.append(deficit[rain.sum()])
    return np.array(stops)


@pytest.mark.parametrize("ice", ("qs", "qg"))
def test_melting_stops_at_the_same_wet_bulb_at_every_height(kernel, ice):
    # Heat gained equals heat given off: k dT = L D rho dq, and D rho does not change with height.
    conductivity, diffusivity = (5.69 + 0.0168 * WARM) * 418.936e-5, 2.11e-5 * ((273.15 + WARM) / 273.15) ** 1.94
    stops = conductivity * WARM / (2.5e6 * diffusivity * 101325.0 / (287.0 * (273.15 + WARM)))
    np.testing.assert_allclose(_where_it_stops(kernel("fast"), ice), stops, rtol=0.04)
    wrf = _where_it_stops(kernel("strict"), ice)     # WRF's words, which strict numerics keeps
    assert wrf[0] < 0.6 * stops and wrf[-1] > 1.2 * stops
