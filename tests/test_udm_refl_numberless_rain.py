"""UDM rain that carries mass and no drop number keeps a finite reflectivity (LAST-MILE 605).

THE BREAKAGE THIS PREVENTS.  mp_physics = 27 wrote NaN into REFL_10CM with every prognostic field finite: on 7aa16d7222,
30 cells of a 3 km, 50-level run at +1 h (HRRR 2026-11-18 06Z).  ``udm_mp_reflectivity`` takes the rain slope from the
rain number; with qr > 1e-9 and nr = 0 the slope is 0, its inverse is infinite and the rain term is 0*inf.  The echo of
the cell's hail, graupel and snow goes with it.  All 30 cells were such rain, and WRF v4.7.1 and v4.8.0 make the NaN in
the same 30 (``wrf_raw`` below is their own routine's answer); their driver's max(-35., NaN) writes -35.

The default build gives rain at or below nrmin the number the scheme itself gives it (adjust_number_concent, the
number of 1 mm drops).  Strict numerics compiles WRF's arithmetic alone.

``tests/data/udm_refl_numberless_rain_columns.npz`` holds three of that run's columns as the reflectivity received
them: t, p, qv, qr, qs, qg, qh, nr by level, and WRF's answer for them.  One has no hail at any level.  Every test compiles the SHIPPED source for
the host; the strict build is the twin that still makes the NaN, so each assertion that the defect is gone is paired
with one that the columns still produce it.
"""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_COLUMNS = _ROOT / "tests/data/udm_refl_numberless_rain_columns.npz"
_HEADER = _ROOT / "woof/core/kernels/udm_generated.cuh"
_GENERATOR = _ROOT / "tools/udm_wrf471_oracle/translate.py"
_NRMIN = np.float32(1.0e-6)                     # module_mp_udm.F:68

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
extern "C" void reflectivity(int nz, float* t, float* p, float* qv, float* qr, float* qs, float* qg, float* qh,
                             float* nr, float* dbz) {
    static UdmColumn m; m.nz = nz;
    m.udm_mp_reflectivity(qv, qr, qs, qg, nr, qh, t, p, dbz, 1, nz, 1, 1);
}
'''


def _build(directory: Path, version: str, strict: bool):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("the CPU mirror needs a C++ compiler")
    from woof.core.udm import module_source
    name = f"{version}-{'strict' if strict else 'default'}"
    unit, library = directory / f"{name}.cpp", directory / f"{name}.so"
    unit.write_text(_SHIM + module_source(64, version) + _WRAPPER, encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", "-O1", "-shared", "-fPIC", "-w", "-ffp-contract=off",
                    f"-DGPUWM_WRF_EXACT={int(strict)}", str(unit), "-o", str(library)],
                   check=True, capture_output=True, text=True)
    function = ctypes.CDLL(str(library)).reflectivity
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    function.argtypes, function.restype = [ctypes.c_int] + [array] * 9, None

    def run(columns: np.ndarray) -> np.ndarray:
        """``columns`` is (column, field, level), fields in the order t p qv qr qs qg qh nr; returns the raw dBZ."""
        dbz = np.zeros((len(columns), columns.shape[2]), np.float32)
        for column, row in zip(columns, dbz):
            function(columns.shape[2], *(np.ascontiguousarray(field).copy() for field in column), row)
        return dbz
    return run


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    directory, made = tmp_path_factory.mktemp("udm-refl-numberless-rain"), {}

    def get(version="wrf_480", strict=False):
        if (version, strict) not in made:
            made[version, strict] = _build(directory, version, strict)
        return made[version, strict]
    return get


@pytest.fixture(scope="module")
def captured():
    return np.load(_COLUMNS)


def _same(a, b):
    return (a.view("u4") == b.view("u4")) | (np.isnan(a) & np.isnan(b))


@pytest.mark.parametrize("version", ["wrf_480", "wrf_471"])
def test_the_captured_columns_have_a_finite_reflectivity(build, captured, version):
    columns, wrf = captured["columns"], captured["wrf_raw"]
    numberless = (columns[:, 3] > 1.0e-9) & (columns[:, 7] <= _NRMIN)
    # Teeth: WRF's own routine makes the NaN in every one of these columns, and only in numberless rain.
    assert np.isnan(wrf).any(axis=1).all() and numberless[np.isnan(wrf)].all()
    dbz = build(version)(columns)
    assert np.isfinite(dbz).all()
    # Every cell without rain keeps WRF's word to the last bit; numbered rain is the scheme's own drops (below).
    dry = columns[:, 3] <= 1.0e-9
    assert dry.any() and _same(dbz, wrf)[dry].all()
    assert dbz[numberless].max() < 80.0


def test_strict_numerics_keeps_wrfs_words(build, captured):
    dbz = build(strict=True)(captured["columns"])
    assert np.isnan(dbz).any()
    assert _same(dbz, captured["wrf_raw"]).all()
    # udm.cu's strict statement, tc_max(dbz, -35): WRF's driver writes -35 at its NaN.
    assert _same(np.where(dbz > -35.0, dbz, np.float32(-35.0)), captured["wrf_written"]).all()


def _warm_column(nr: float, qh: float = 0.0) -> np.ndarray:
    column = np.zeros((1, 8, 3), np.float32)
    column[0, 0], column[0, 1], column[0, 2] = (290.0, 286.0, 282.0), (95000.0, 90000.0, 85000.0), 0.008
    column[0, 3], column[0, 6], column[0, 7] = 5.0e-4, qh, (800.0, nr, 800.0)
    return column


def _own_drops(columns: np.ndarray) -> np.ndarray:
    """dB between the echo of the scheme's drops and WRF's, whose routine multiplies a number per cubic metre by the
    air density again and takes a narrower spectrum (xmu_r = 2 for 1)."""
    t, p, qv = (columns[:, i].astype(float) for i in range(3))
    return 10.0 * np.log10(0.622 * p / (287.0 * t * (qv + 0.622)) / 0.64)


def test_hail_is_not_the_condition_and_its_echo_survives(build):
    shipped, wrf = build(), build(strict=True)
    for qh in (0.0, 1.0e-3):
        assert np.isnan(wrf(_warm_column(0.0, qh))[0, 1])
    rain, hail = shipped(_warm_column(0.0))[0], shipped(_warm_column(0.0, 1.0e-3))[0]
    # The 1 mm drops' rain sits within 3 dB of its numbered neighbours, and 1 g/kg of hail is seen over it.
    assert abs(rain[1] - rain[0]) < 3.0 and abs(rain[1] - rain[2]) < 3.0
    assert hail[1] > rain[1] + 10.0


def test_a_number_at_or_below_the_schemes_floor_counts_as_none(build):
    shipped, wrf = build(), build(strict=True)
    none = shipped(_warm_column(0.0))
    for nr in (1.0e-20, float(_NRMIN)):
        # Teeth: WRF's arithmetic turns a number this small into an echo no storm has.
        assert wrf(_warm_column(nr))[0, 1] > 100.0
        assert _same(shipped(_warm_column(nr)), none).all()
    above = _warm_column(float(np.nextafter(_NRMIN, np.float32(1.0))))
    assert shipped(above) == pytest.approx(wrf(above) + _own_drops(above), abs=1.0e-3)


def test_the_echo_of_numbered_rain_is_that_of_the_schemes_own_drops(build):
    column = _warm_column(800.0)
    assert build()(column) == pytest.approx(build(strict=True)(column) + _own_drops(column), abs=1.0e-3)
    t, p, qv, qr, nr = (column[0, i].astype(float) for i in (0, 1, 2, 3, 7))
    rho = 0.622 * p / (287.0 * t * (qv + 0.622))
    lam = (4.0e3 * np.pi * nr / (rho * qr)) ** (1.0 / 3.0)            # pidnr: the slope the rain falls with
    assert build()(column)[0] == pytest.approx(10.0 * np.log10(5040.0 * nr / lam ** 6 * 1.0e18), abs=0.01)


def test_the_generator_still_adds_the_repair():
    spec = importlib.util.spec_from_file_location("udm_translation_under_test", _GENERATOR)
    generator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = generator
    spec.loader.exec_module(generator)
    header = _HEADER.read_text(encoding="utf-8")
    repaired = generator.REFL_RAIN_NUMBER + generator.REFL_RAIN_NUMBER_REPAIR
    assert header.count(repaired) == 1
    assert generator.repair_reflectivity_rain_number(
        header.replace(repaired, generator.REFL_RAIN_NUMBER)) == header
    with pytest.raises(ValueError, match="moved"):
        generator.repair_reflectivity_rain_number("// no reflectivity here\n")
    assert header.count(generator.DRY_DENSITY_REPAIR) == 1
    assert generator.repair_dry_density(header.replace(generator.DRY_DENSITY_REPAIR, generator.DRY_DENSITY)) == header


@pytest.mark.parametrize("repair, plain, repaired", [
    ("repair_ice_rate_sign", "ICE_RATE_SIGN", "ICE_RATE_SIGN_REPAIR"),
    ("repair_clear_level_heat", "", "CLEAR_LEVEL_REPAIR"),
])
def test_the_generator_still_adds_the_other_repairs(repair, plain, repaired):
    spec = importlib.util.spec_from_file_location("udm_translation_under_test", _GENERATOR)
    generator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = generator
    spec.loader.exec_module(generator)
    header = _HEADER.read_text(encoding="utf-8")
    plain, repaired = getattr(generator, plain) if plain else "", getattr(generator, repaired)
    assert header.count(repaired) == 1
    assert getattr(generator, repair)(header.replace(repaired, plain)) == header
    with pytest.raises(ValueError, match="moved"):
        getattr(generator, repair)("// nothing here\n")
