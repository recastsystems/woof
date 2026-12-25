"""WDM6 and WDM7 rain that carries mass and no drop number keeps the echo of its cell's snow and graupel.

THE BREAKAGE THIS PREVENTS.  ``refl10cm_wdm6`` and ``refl10cm_wdm7`` take the rain slope from the rain number; with
qr > 1e-9 and nr = 0 the slope is 0, its inverse is infinite and the rain term is 0*inf = NaN.  The driver's
max(-35., NaN) writes -35, so the cell's snow and graupel echo is lost and no NaN is left to see.  WRF v4.7.1 and v4.8.0
do it in the same cells (``wrf_raw`` and ``wrf_written`` below are their own routine's answers).  The schemes' own step
leaves no such rain; the first frame of a start from HRRR holds it: 9,131 of 364,003 rain cells of a 3 km, 50-level
domain (2026-11-18 06Z), 40 of them hiding a snow or graupel echo over 10 dBZ, the largest 32.2 dBZ.

By default rain at or below nrmin (1e-2) takes the number the scheme gives it: slope_rain caps its slope at lamdarmax,
so the number is den*qr*lamdarmax**3/pidnr.  Strict numerics sends the kernel a floor of -inf: WRF's words.

``tests/data/wdm_refl_numberless_rain_columns.npz`` holds three columns of that frame: t, p, qv, qr, qs, qg, qh, nr by
level, and WRF's answer, the same from both routines.  Two hide a graupel or snow echo of 32 dBZ; the third has rain
with no number and a cell with 0 < nr <= nrmin.  Every test compiles the SHIPPED source for the host.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_COLUMNS = _ROOT / "tests/data/wdm_refl_numberless_rain_columns.npz"
_NRMIN = np.float32(1.0e-2)                     # module_mp_wdm6.F, module_mp_wdm7.F
_STRICT = np.float32(-np.inf)

_SHIM = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
using std::fma; using std::isfinite; using std::isinf; using std::isnan; using std::max; using std::min;
#define __device__
#define __global__
#define __host__
#define __forceinline__ inline
#define __constant__ static const
struct udm_host_dim { int x; };
static udm_host_dim blockIdx{0}, threadIdx{0}, blockDim{1};
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fsqrt_rn(float a) { return std::sqrt(a); }
static inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
// a macro, not a function: glibc 2.39 (ubuntu 24.04) declares its own __fabsf in <cmath>, 2.43 does not
static inline float udm_host_fabsf(float a) { return std::fabs(a); }
#define __fabsf udm_host_fabsf
static inline double __dadd_rn(double a, double b) { return a + b; }
static inline double __dsub_rn(double a, double b) { return a - b; }
static inline double __dmul_rn(double a, double b) { return a * b; }
static inline double __ddiv_rn(double a, double b) { return a / b; }
static inline double __dsqrt_rn(double a) { return std::sqrt(a); }
static inline double __fma_rn(double a, double b, double c) { return std::fma(a, b, c); }
static inline float __double2float_rn(double a) { return (float)a; }
static inline int __float2int_ru(float a) { return (int)std::ceil(a); }
static inline int __double2int_ru(double a) { return (int)std::ceil(a); }
template <class To, class From> static inline To udm_host_bits(From a) { To x; std::memcpy(&x, &a, sizeof x); return x; }
static inline float __uint_as_float(uint32_t a) { return udm_host_bits<float>(a); }
static inline float __int_as_float(int32_t a) { return udm_host_bits<float>(a); }
static inline uint32_t __float_as_uint(float a) { return udm_host_bits<uint32_t>(a); }
static inline double __longlong_as_double(long long a) { return udm_host_bits<double>(a); }
static inline long long __double_as_longlong(double a) { return udm_host_bits<long long>(a); }
static inline int __clzll(unsigned long long a) { return a ? __builtin_clzll(a) : 64; }
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
    return (unsigned long long)(((unsigned __int128)a * b) >> 64);
}
'''
_WRAPPER = r'''
extern "C" void reflectivity(int nz, float* t, float* p, float* qv, float* qr, float* qs, float* qg, float* nr,
                             double* tables, float* words, double* words_d, float* dbz) {
    blockIdx.x = 0;
    refl10cm_wdm6_column(qv, qr, nr, qs, qg, t, p, tables, words, words_d, dbz, nz, 1, 1);
}
'''


def _build(directory: Path, module: str):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("the CPU mirror needs a C++ compiler")
    from woof.core.kernels import module_source
    from woof.core.refl import radar_init, wdm6_radar_words
    unit, library = directory / f"{module}.cpp", directory / f"{module}.so"
    unit.write_text(_SHIM + module_source(module) + _WRAPPER, encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", "-O1", "-shared", "-fPIC", "-w", "-ffp-contract=off", str(unit), "-o",
                    str(library)], check=True, capture_output=True, text=True)
    function = ctypes.CDLL(str(library)).reflectivity
    single, double = (np.ctypeslib.ndpointer(dtype=kind, flags="C_CONTIGUOUS") for kind in (np.float32, np.float64))
    function.argtypes = [ctypes.c_int] + [single] * 7 + [double, single, double, single]
    function.restype = None
    radar, (words, words_d) = radar_init(), wdm6_radar_words(0)
    tables = np.concatenate([radar.xxds, radar.xdts, radar.xxdg, radar.xdtg, radar.simpson]).astype(np.float64)

    def run(columns: np.ndarray, floor=_NRMIN) -> np.ndarray:
        """``columns`` is (column, field, level), fields in the order t p qv qr qs qg qh nr; returns the written dBZ."""
        dbz = np.zeros((len(columns), columns.shape[2]), np.float32)
        table = np.append(words, np.float32(floor)).astype(np.float32)
        for column, row in zip(columns, dbz):
            fields = [np.ascontiguousarray(column[n]).copy() for n in (0, 1, 2, 3, 4, 5, 7)]
            function(columns.shape[2], *fields, tables, table, words_d, row)
        return dbz
    return run


@pytest.fixture(scope="module", params=["wdm6_refl", "wdm7_refl"])
def reflectivity(request, tmp_path_factory):
    return _build(tmp_path_factory.mktemp(request.param), request.param)


@pytest.fixture(scope="module")
def captured():
    return np.load(_COLUMNS)


def _same(a, b):
    return a.view("u4") == b.view("u4")


def _without_rain(columns, cells):
    bare = columns.copy()
    bare[:, 3][cells] = 0.0
    return bare


def test_the_captured_columns_keep_their_snow_and_graupel_echo(reflectivity, captured):
    columns, raw, written = captured["columns"], captured["wrf_raw"], captured["wrf_written"]
    none = (columns[:, 3] > 1.0e-9) & (columns[:, 7] <= 0.0)
    low = (columns[:, 3] > 1.0e-9) & (columns[:, 7] <= _NRMIN)
    iced = none & ((columns[:, 4] > 1.0e-9) | (columns[:, 5] > 1.0e-9))
    # Teeth: WRF's own routine makes the NaN in every such cell and nowhere else, and its driver writes -35 there.
    assert (np.isnan(raw) == none).all() and none.any(axis=1).all() and (written[none] == -35.0).all()
    ice_alone = reflectivity(_without_rain(columns, none))
    assert ice_alone[iced].max() > 30.0
    dbz = reflectivity(columns)
    assert np.isfinite(dbz).all()
    assert (np.abs(dbz - ice_alone)[iced & (ice_alone > 10.0)] < 0.5).all()
    # Every other cell keeps WRF's word to the last bit.
    assert _same(dbz, written)[~low].all()


def test_strict_numerics_keeps_wrfs_words(reflectivity, captured):
    assert _same(reflectivity(captured["columns"], _STRICT), captured["wrf_written"]).all()


def _warm_column(nr: float, qg: float = 0.0) -> np.ndarray:
    column = np.zeros((1, 8, 3), np.float32)
    column[0, 0], column[0, 1], column[0, 2] = (290.0, 286.0, 282.0), (95000.0, 90000.0, 85000.0), 0.008
    column[0, 3], column[0, 5], column[0, 7] = 5.0e-4, qg, (800.0, nr, 800.0)
    return column


def test_the_number_is_the_one_the_limiter_writes(reflectivity):
    column = _warm_column(0.0)
    t, p, qv, qr = (float(column[0, n, 1]) for n in range(4))
    rho = 0.622 * p / (287.0 * t * (qv + 0.622))
    number = rho * qr * 5.0e4 ** 3 / (4.0 * np.pi * 1000.0)
    assert abs(reflectivity(column)[0, 1] - reflectivity(_warm_column(number))[0, 1]) < 1.0e-4


def test_a_number_at_or_below_the_schemes_floor_counts_as_none(reflectivity):
    none = reflectivity(_warm_column(0.0))
    for nr in (1.0e-20, float(_NRMIN)):
        # Teeth: WRF's arithmetic turns a number this small into an echo no storm has.
        assert reflectivity(_warm_column(nr), _STRICT)[0, 1] > 80.0
        assert _same(reflectivity(_warm_column(nr)), none).all()
    above = _warm_column(float(np.nextafter(_NRMIN, np.float32(1.0))))
    assert _same(reflectivity(above), reflectivity(above, _STRICT)).all()


@pytest.mark.parametrize("module", ["wdm6_refl", "wdm7_refl"])
def test_the_launcher_sends_the_floor_the_numerics_mode_asks_for(module, monkeypatch):
    import sys
    from woof import numerics
    from woof.core import refl
    from woof.core.kernels import module_source
    count = len(refl.wdm6_radar_words(0)[0])
    source = module_source(module)
    assert f"#define WDM6_RW_NRMIN  {count} " in source and f"#define WDM6_RW_COUNT  {count + 1}\n" in source
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=np.asarray))
    for strict, floor in ((False, _NRMIN), (True, _STRICT)):
        monkeypatch.setattr(numerics, "is_strict", lambda strict=strict: strict)
        words, _ = refl._wdm6_device_words.__wrapped__(0)
        assert words.dtype == np.float32 and len(words) == count + 1 and words[-1] == floor
        assert _same(words[:-1], refl.wdm6_radar_words(0)[0]).all()
