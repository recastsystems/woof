"""The fast NSSL two-moment rates agree with the unit graded against WRF.

THE BREAKAGE THIS PREVENTS.  Two units compute the option-18 rates:
``nssl2_fused_gs.cu``, graded bit for bit against WRF v4.6.1 with WRF's four
typing errors corrected, and the older ``nssl2_fused_gs_default.cu``, which
every ordinary run compiles.  The older one still copied three of the errors.
The largest effect was on rain frozen by cloud ice: the graupel diameter stood
where the rain's belongs, and a one-moment rate ran for two-moment rain between
270.15 K and freezing.  Graupel path was 11.6 % higher after five minutes of a
storm column, hail 6.7 % and rain 2.7 % higher at the end.

Both units are compiled for the host from the text the loader hands to NVRTC,
so the test needs a C++ compiler and no GPU.
"""

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SHIM = r'''
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
using std::isfinite; using std::isnan; using std::isinf;
#define __device__ static
#define __global__
#define __host__
#define __forceinline__ inline
#define __constant__ static
#define __restrict__
struct Dim3 { int x, y, z; };
static Dim3 blockIdx, blockDim = {1, 1, 1}, threadIdx = {0, 0, 0}, gridDim = {1, 1, 1};
#define RN(name, type, op) static inline type name(type a, type b) { return a op b; }
RN(__fdiv_rn, float, /) RN(__fmul_rn, float, *) RN(__fadd_rn, float, +) RN(__fsub_rn, float, -)
RN(__ddiv_rn, double, /) RN(__dmul_rn, double, *) RN(__dadd_rn, double, +) RN(__dsub_rn, double, -)
static inline double __fma_rn(double a, double b, double c) { return fma(a, b, c); }
static inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
static inline float __fsqrt_rn(float a) { return sqrtf(a); }
static inline float __double2float_rn(double a) { return (float)a; }
template <class A, class B> static inline A bits(B b) { A a; memcpy(&a, &b, sizeof a); return a; }
static inline float __int_as_float(int a) { return bits<float>(a); }
static inline float __uint_as_float(unsigned a) { return bits<float>(a); }
static inline int __float_as_int(float a) { return bits<int>(a); }
static inline unsigned __float_as_uint(float a) { return bits<unsigned>(a); }
static inline long long __double_as_longlong(double a) { return bits<long long>(a); }
static inline double __longlong_as_double(long long a) { return bits<double>(a); }
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
'''
_DRIVE = r'''
extern "C" void drive(float* st, float* th, float* rho, float* p, float* ex, float* t, float* w, float* dz,
                      float* target, float dt, int nz, int ncol) {
    const int n = nz * ncol;
    INIT
    for (int i = 0; i < n; ++i) { blockIdx.x = i; nssl2_prepare_fused_gs(t, target, st, th, rho, p, ex, n); }
    for (int i = 0; i < n; ++i) { blockIdx.x = i;
        nssl2_fused_gs(st, th, rho, p, ex, t, w, target, dz, dt, nz, ncol, n, 1); }
}
'''
_ORDER = ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "nc", "nr", "ni", "ns", "ng", "nh", "nn", "vg", "vh")


def _library(directory, name, env):
    source = subprocess.run(
        [sys.executable, "-c", "from woof.core.kernels import module_source as m; print(m('nssl2_fused_gs'))"],
        env=dict({k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")},
                 PYTHONPATH=os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]), **env),
        cwd=_ROOT, capture_output=True, text=True, timeout=300)
    assert source.returncode == 0, source.stderr[-2000:]
    # Not WRF's, and only in the fast unit (3.0.20): its limits count what arrives, and ice sheds what it collects.  Compared
    # with WRF's rates they are left out; with them rain differs by 0.34 % of the step's change, in the cells a limit holds.
    text = re.sub(r"^#define (NSSL2_LIMITS_COUNT_ARRIVALS|NSSL2_SHED_WHAT_ARRIVES)\b.*$", "", source.stdout, flags=re.M)
    init = "nssl2_gs_init_tables();" if "nssl2_gs_init_tables" in text else ""
    path = directory / f"{name}.cpp"
    path.write_text(_SHIM + text + _DRIVE.replace("INIT", init), encoding="utf-8")
    library = directory / f"{name}.so"
    subprocess.run([shutil.which("g++"), "-O1", "-w", "-fPIC", "-shared", "-ffp-contract=off", "-o", str(library),
                    str(path)], check=True, timeout=300)
    return ctypes.CDLL(str(library))


def _cells(nz=4, ncol=1500):
    rng = np.random.default_rng(18)
    shape = (nz, ncol)
    t = rng.uniform(236.0, 285.0, shape)
    p = 1.0e5 * np.exp(-(300.0 - t) / 6.5e-3 / 8000.0)
    rho = p / (287.0 * t)

    def content(top):
        return top * 10.0 ** rng.uniform(-2.5, 0.0, shape) * (rng.random(shape) < 0.8)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    q = {"qv": rng.uniform(0.9, 1.02, shape) * 0.622 * es / (p - es), "qc": content(2e-3), "qr": content(4e-3),
         "qi": content(1e-3) * (t < 273.15), "qs": content(3e-3), "qg": content(6e-3), "qh": content(4e-3)}

    def number(mass, diameter, density):
        return rho * mass / (density * np.pi / 6.0 * (diameter * rng.uniform(0.6, 1.6, shape)) ** 3)
    n = {"nc": number(q["qc"], 18e-6, 1000.0), "nr": number(q["qr"], 7e-4, 1000.0),
         "ni": number(q["qi"], 1.2e-4, 500.0), "ns": number(q["qs"], 1e-3, 100.0),
         "ng": number(q["qg"], 1.5e-3, 500.0), "nh": number(q["qh"], 6e-3, 850.0),
         "nn": np.full(shape, 6e8)}
    v = {"vg": rho * q["qg"] / rng.uniform(250.0, 850.0, shape), "vh": rho * q["qh"] / rng.uniform(600.0, 890.0, shape)}
    state = {**q, **n, **v}
    exner = (p / 1.0e5) ** (287.04 / 1004.0)
    f = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    return (np.stack([f(state[k]) for k in _ORDER]), f(t / exner), f(rho), f(p), f(exner),
            f(np.full((nz + 1, ncol), 5.0)), f(np.full(shape, 300.0)))


def _advance(library, cells, dt=15.0):
    st, th, rho, p, ex, w, dz = (a.copy() for a in cells)
    t, target = th * ex, np.zeros_like(p)
    at = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    library.drive(*(at(a) for a in (st, th, rho, p, ex, t, w, dz, target)), ctypes.c_float(dt), *p.shape)
    return st.astype(np.float64), th.astype(np.float64)


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host C++ compiler")
def test_the_fast_rates_are_the_graded_rates(tmp_path):
    graded = _library(tmp_path, "graded", {"GPUWM_WRF_EXACT": "1"})
    fast = _library(tmp_path, "fast", {"GPUWM_NUMERICS": "fast", "WOOF_FAST_DEFAULTS": "1", "WOOF_BINARY32": "0"})
    cells = _cells()
    want, want_theta = _advance(graded, cells)
    got, got_theta = _advance(fast, cells)
    before = cells[0].astype(np.float64)
    for i, name in enumerate(_ORDER):
        change = np.abs(want[i] - before[i]).sum()
        assert np.abs(got[i] - want[i]).sum() <= 2.0e-3 * change, name
    assert np.abs(got_theta - want_theta).sum() < 2.0e-3 * np.abs(want_theta - cells[1]).sum()
