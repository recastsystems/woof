"""RUC's soil water adds up: the runoff totals hold what leaves at the bottom (ruc_tier.drainage_counted), and bare soil gives
what the air receives (ruc_tier.soil_books).

THE BREAKAGE THIS PREVENTS: RUC keeps the moisture of its deepest level, and the water its solve moved into that level was in no
output: wet sand lost ten millimetres an hour that neither runoff total had, and rivers fed by RUC got none of it.  By day ground
wetter than field capacity lost up to 1.6 times the vapour the air received.  The kernel's own text is compiled for the CPU here
and solved for columns of every soil, once as WRF has it and once as a run compiles it.
"""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.core import regional_speed, ruc_tier
from woof.hydro.noahowp import coupling
from test_noah_rain_on_snow import SHIM

needs_compiler = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ to compile the kernel text for the CPU")
SHIM += """static inline long long __double2ll_rn(double x) { return llrint(x); }
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return ((unsigned __int128)a * b) >> 64; }
static inline double __dsqrt_rn(double x) { return sqrt(x); }
static inline int __float2int_rz(float x) { return (int)x; }
static inline float __int2float_rn(int x) { return (float)x; }
extern "C" void at(int column) { threadIdx.x = column; }
"""
LEVELS = {9: (0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.00, 1.60, 3.00), 6: (0.0, 0.05, 0.20, 0.40, 1.60, 3.00)}
N, DT = 2000, 20.0
#: sand, sandy loam, loam, clay loam, clay: porosity over the residual, field capacity, conductivity (m/s), exponent, suction (m)
SOILS = np.array([(0.32, 0.17, 1.7e-4, 4.05, 0.12), (0.36, 0.20, 3.5e-5, 4.9, 0.22), (0.39, 0.24, 7.0e-6, 5.4, 0.48),
                  (0.38, 0.28, 2.5e-6, 8.5, 0.63), (0.42, 0.34, 1.3e-6, 11.4, 0.40)])


def compiled(folder, source):
    (folder / "unit.cpp").write_text(SHIM + source, encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-fPIC", "-shared", "-o", str(folder / "unit.so"), str(folder / "unit.cpp")],
                   check=True)
    return ctypes.CDLL(str(folder / "unit.so"))


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    """(levels, drainage counted, soil books) -> RUC's kernels, compiled once."""
    made = {}

    def build(*forms):
        if forms not in made:
            levels, counted, books = forms
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(ruc_tier, "drainage_counted", lambda: counted)
                patch.setattr(ruc_tier, "soil_books", lambda: books)
                made[forms] = compiled(tmp_path_factory.mktemp("ruc"), ruc_tier.ruc_kernel_source(levels))
        return made[forms]
    return build


def launch(library, entry, count, *arguments):
    """The kernel over ``count`` columns, one after the other."""
    call = [a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray) else a for a in arguments]
    for column in range(count):
        library.at(column)
        getattr(library, entry)(*call)


def one_step(library, levels, *, filled, rain, sun=False):
    """One step of ``N`` columns of mixed soils: (water no output has, in mm; what the next step reads; vapour the air gets)."""
    zs = np.array(LEVELS[levels])
    thick = np.diff(np.r_[0.0, 0.5 * (zs[1:] + zs[:-1]), zs[-1]])[:, None]
    rng = np.random.default_rng(5)
    pore, field, ksat, power, suction = SOILS[rng.integers(0, len(SOILS), N)].T
    wet = rng.uniform(*filled, (levels, N))
    between = 0.5 * (wet[1:] + wet[:-1])
    diffusion, roots = np.zeros((levels, N)), np.zeros((levels, N))
    diffusion[:-1] = ksat * power * suction / pore * between ** (power + 2.0)
    roots[:3] = -rng.uniform(0.0, 3.0e-8, (3, N))                                                             # m/s
    word = lambda value: np.ascontiguousarray(np.broadcast_to(value, (N,)), np.float32)
    column = lambda value: np.ascontiguousarray(value, np.float32)
    water = column(wet * pore)
    fields = [column(diffusion), column(ksat * wet ** (2.0 * power + 2.0) / pore), column(roots), column(0.0 * wet), water, water]
    # Saturation at the skin, and the vapour there: the wet share of it up to field capacity, all of it from there on.
    air, skin, exchange, green, resistance, ras = 0.01, 0.02 if sun else 0.01, 0.015 if sun else 0.0, 0.3, 0.8, 1.1e-3
    ground = air + (skin - air) * np.minimum(1.0, water[0] / (field - 0.05))
    vapour = 1.0e3 * DT * (1.0 - green) * resistance * exchange * ras * (ground - air)                          # mm
    # rain, no drip, dew, melt or snow
    weather = [word(v) for v in (skin, ground, 0.0, 0.0, air, -rain / 3.6e6, exchange, 0.0, 0.0, 0.0, green, 0.0)]
    soil = [word(v) for v in (resistance, pore, 0.05, field, ksat, ras)]
    out = [np.zeros((levels, N), np.float32) for _ in range(2)] + [np.zeros(N, np.float32) for _ in range(5)]
    launch(library, "ruc_soil_moisture_step", N, *fields, *weather, *soil, ctypes.c_float(DT), *out, ctypes.c_int(N))
    depth = lambda rate: 1.0e3 * DT * rate.astype(float)
    gained = 1.0e3 * ((out[0].astype(float) - water) * thick).sum(0)
    left = rain / 3600.0 * DT - gained - depth(-fields[2]).sum(0) - depth(out[3]) - depth(out[4]) - vapour
    return left, (out[0], out[2], out[3], out[5], out[6]), vapour


@needs_compiler
@pytest.mark.parametrize("levels", (9, 6))
@pytest.mark.parametrize("filled, rain", [((0.3, 0.9), 0.0), ((0.05, 0.4), 0.0), ((0.9, 1.0), 40.0)], ids=["moist", "dry", "soaked"])
def test_what_leaves_the_soil_is_in_the_runoff_totals(solve, levels, filled, rain):
    wrf, state, _ = one_step(solve(levels, False, True), levels, filled=filled, rain=rain)
    now, same, _ = one_step(solve(levels, True, True), levels, filled=filled, rain=rain)
    print(levels, filled, "WRF mean %.5f max %.5f | now mean %.6f max %.6f" % (
        wrf.mean(), np.abs(wrf).max(), now.mean(), np.abs(now).max()))
    assert np.abs(now).max() < 1.0e-3                                  # 3 m of soil water in binary32
    if filled[1] > 0.5:
        assert wrf.max() > 0.1 and wrf.mean() > 50.0 * np.abs(now).mean()
    for one, other in zip(state, same):                                # nothing but the total changes
        np.testing.assert_array_equal(one, other)


def _dry_over_wet(library, levels, *, hours=6):
    """Six hours of dry ground over wet ground, one column a wetness of sand and loamy sand, without weather: RUC's own
    diffusion and conductivity, then its solve.  Returns the water made in mm (what falls through the lowest layer by the
    solve's own words, against the drainage booked for it) and the largest hole in the budget."""
    zs = np.array(LEVELS[levels], np.float32)
    thick = np.diff(np.r_[0.0, 0.5 * (zs[1:] + zs[:-1]), zs[-1]])[:, None]
    fill = np.tile(np.array([0.5, 0.6, 0.7, 0.8, 0.95]), 2)
    n, sandy = fill.size, np.arange(10) < 5
    pore, residual, ksat, power, suction = (np.where(sandy, *pair).astype(np.float32) for pair in (
        (0.395 - 0.020, 0.410 - 0.035), (0.020, 0.035), (1.76e-4, 1.56e-4), (4.05, 4.38), (-0.121, -0.09)))
    water = np.full((levels, n), 1.0e-4, np.float32)
    water[-3:] = fill * pore
    start, zeros = water.copy(), np.zeros((levels, n), np.float32)
    word = lambda value: np.full(n, value, np.float32)
    half = lambda a: np.concatenate([0.5 * (a[1:] + a[:-1]), np.zeros((1, n), np.float32)]).astype(np.float32)
    booked, made = np.zeros(n), np.zeros(n)
    for _ in range(int(hours * 3600 / DT)):
        middle, warm = half(water), np.full((levels, n), 290.0, np.float32)
        full = np.broadcast_to(pore + residual, (levels, n)).astype(np.float32).copy()
        conduct, diffusion, weight, heat = (np.zeros((levels, n), np.float32) for _ in range(4))
        launch(library, "ruc_soil_properties", n, zeros, full, warm, zeros, water, water, zeros, middle, middle, zeros, word(0.6),
               word(1.4e6), pore, residual, suction, power, ksat, ctypes.c_float(0.9), conduct, diffusion, weight, heat,
               ctypes.c_int(n))
        out = [np.zeros((levels, n), np.float32) for _ in range(2)] + [np.zeros(n, np.float32) for _ in range(5)]
        weather = [word(v) for v in (0.01, 0.01, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
        launch(library, "ruc_soil_moisture_step", n, diffusion, weight, zeros, zeros, water, water, *weather, word(1.0), pore,
               residual, word(0.2), ksat, word(1.1e-3), ctypes.c_float(DT), *out, ctypes.c_int(n))
        above, last, gap = out[0][-2].astype(float), water[-1].astype(float), float(zs[-1] - zs[-2])
        share = np.minimum(0.5, diffusion[-2] / np.maximum(gap * weight[-1], 1.0e-30))
        fall = [diffusion[-2] / gap * (above - last) + (1.0 - part) * weight[-2] * above + part * weight[-1] * last
                for part in (0.5, share)]                                 # solved once, or again with the smaller share
        made += 1.0e3 * DT * np.min(np.abs(np.array(fall) - out[4]), axis=0)
        booked += 1.0e3 * DT * out[4].astype(float)
        water = out[0]
    hole = 1.0e3 * ((water.astype(float) - start) * thick).sum(0) + booked
    return made, np.abs(hole).max()


@needs_compiler
@pytest.mark.parametrize("levels", (9, 6))
def test_dry_sand_over_wet_sand_makes_no_water(solve, levels):
    made, hole = _dry_over_wet(solve(levels, True, True), levels)
    print(levels, "made, mm in 6 h: sand", made[:5].round(3), "loamy sand", made[5:].round(3), "hole %.4f" % hole)
    assert made.max() < 0.01 and hole < 0.05


@needs_compiler
@pytest.mark.parametrize("levels", (9, 6))
def test_bare_soil_gives_what_the_air_receives(solve, levels):
    wrf, _, vapour = one_step(solve(levels, True, False), levels, filled=(0.05, 1.0), rain=0.0, sun=True)
    now, _, _ = one_step(solve(levels, True, True), levels, filled=(0.05, 1.0), rain=0.0, sun=True)
    print(levels, "vapour mean %.5f; left by WRF: mean %.5f, up to %.2f of the vapour; now mean %.6f max %.6f" % (
        vapour.mean(), wrf.mean(), (wrf / vapour).max(), now.mean(), np.abs(now).max()))
    assert np.abs(now).max() < 3.0e-4 < 0.2 * vapour.max()
    assert (wrf / vapour).max() > 0.5 and wrf.mean() > 0.05 * vapour.mean()


IRRIGATE = """
static const float ruc_soil_layer_depth[9] = {0.0f, 0.01f, 0.04f, 0.10f, 0.30f, 0.60f, 1.00f, 1.60f, 3.00f};
#define RUC_NZS 9
#define D_F(name) d_##name[i]
#define D_P(name,k) d_##name[(k)*n+i]
#define A(a,b) __fadd_rn((a),(b))
#define M(a,b) __fmul_rn((a),(b))
#define B(a,b) __fsub_rn((a),(b))
#define Q(a,b) __fdiv_rn((a),(b))
static float d_max(float a, float b) { return a > b ? a : b; }
static float d_min(float a, float b) { return a < b ? a : b; }
extern "C" void irrigate(int n, int irrigation, const int* integer, const float* landusef, const float* half, float dt, float* d_soilm1d,
    float* d_vegfra, float* d_shdmin, float* d_shdmax, float* d_wilt, float* d_qmin, float* d_dqm, float* d_lai, float* d_runoff1,
    float* d_runoff2, float* d_sfcrunoff, float* d_udrunoff, float* d_acrunoff, float* d_smavail) {
    const int mosaic_lu = 1, nlcat = 14, crop = 12, natural = 14;
    for (int i = 0; i < n; ++i) {
%s    }
}
"""


@needs_compiler
@pytest.mark.parametrize("form", (0, 1), ids=["wrf_45", "wrf_461"])
def test_the_total_falls_by_the_water_that_irrigation_puts_into_the_roots(tmp_path, monkeypatch, form):
    """RUC lifts the roots of crops towards their wilting point with water from nowhere, up to 50 mm in the first step of a run."""
    driver = Path(ruc_tier.__file__).with_name("kernels") / "ruc_fused_driver.cuh"
    n, rng, fall, water = 400, np.random.default_rng(3), {}, {}
    half = np.zeros(9, np.float32); half[1:] = 0.5 * (np.array(LEVELS[9])[1:] + np.array(LEVELS[9])[:-1])
    dry = rng.uniform(0.0, 0.08, (9, n)).astype(np.float32)
    share = np.zeros((14, n), np.float32); share[11], share[13] = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 0.4, n)
    share[11, ::4] = 0.0
    kind = np.zeros((4, n), np.int32); kind[0], kind[3] = np.where(np.arange(n) % 4, 12, 14), 7                   # land use, root levels
    for counted in (False, True):
        monkeypatch.setattr(ruc_tier, "drainage_counted", lambda: counted)
        text = ruc_tier.resolve_ruc_guards(driver.read_text(encoding="utf-8"))
        first, last = text.index("        if(irrigation==1) {"), text.index("        D_F(smmax)=M(maximum,1000.0f);")
        first = text.index("        float drawn=0.0f;") if counted else first
        (tmp_path / str(counted)).mkdir()
        library = compiled(tmp_path / str(counted), IRRIGATE % text[first:last])
        word = lambda value: np.full(n, value, np.float32)
        soil, total = dry.copy(), word(5.0)
        call = [soil, word(90.0), word(5.0), word(95.0), word(0.13), word(0.05), word(0.35), word(2.0), word(0.0), word(1.0e-8), word(0.0),
                total, word(0.0), word(0.0)]
        library.irrigate(ctypes.c_int(n), ctypes.c_int(form), *(a.ctypes.data_as(ctypes.c_void_p) for a in (kind, share, half)),
                         ctypes.c_float(DT), *(a.ctypes.data_as(ctypes.c_void_p) for a in call))
        fall[counted], water[counted] = 5.0 + 1.0e-8 * DT * 1.0e3 - total.astype(float), soil
    np.testing.assert_array_equal(water[False], water[True])                                   # the soil itself is as before
    put = 1.0e3 * ((water[True].astype(float) - dry)[:8] * np.diff(half.astype(float))[:, None]).sum(0)
    print(form, "put in: mean %.3f mm, most %.2f; columns %d" % (put.mean(), put.max(), (put > 0).sum()))
    assert put.max() > 10.0 and (put > 0).mean() > 0.5
    np.testing.assert_allclose(fall[True], put, atol=2.0e-5 * put.max())
    np.testing.assert_allclose(fall[False], 0.0, atol=1.0e-6)


@needs_compiler
def test_rivers_take_the_drainage_and_nothing_from_a_cell_that_draws_water_up(tmp_path):
    """The step depths a river model takes from the two totals: ordinary runoff, water drawn up from below, a restart from zero."""
    library = compiled(tmp_path, (Path(coupling.__file__).with_name("coupling.cu")).read_text(encoding="utf-8"))
    cases = np.array([  # surface before, now; underground before, now; the steps of both
        (3.0, 3.5, 10.0, 10.25, 0.5, 0.25), (3.0, 3.0, 10.0, 9.75, 0.0, 0.0), (0.0, 0.0, -1.0, -1.5, 0.0, 0.0),
        (0.0, 0.0, -1.0, -0.75, 0.0, 0.25), (3.0, 0.25, 10.0, 0.5, 0.25, 0.5), (3.0, 0.25, 10.0, -0.5, 0.25, 0.0)], np.float32)
    s0, s1, u0, u1, surface, underground = (np.ascontiguousarray(a) for a in cases.T)
    steps = np.zeros((2, len(cases)), np.float32)
    launch(library, "parent_accumulator_step", len(cases), ctypes.c_int(len(cases)), s1, u1, s0, u0, steps[0], steps[1])
    np.testing.assert_array_equal(steps, [surface, underground])
    np.testing.assert_array_equal((s0, u0), (s1, u1))


def test_the_total_is_whole_by_default_and_wrfs_where_a_run_is_wrfs(monkeypatch):
    name = ruc_tier.DRAINAGE_ENV                                         # SOIL_BOOKS: tests/test_ruc_snow_books.py
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(regional_speed.FAST_DEFAULTS_ENV, raising=False)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    assert name not in ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False)
    assert "drainage" not in ruc_tier.ruc_kernel_source(9)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    assert (name, 1) in ruc_tier.ruc_module_defines(9)
    assert "drainage" in ruc_tier.ruc_kernel_source(9)
    monkeypatch.setenv(name, "0")
    assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    monkeypatch.delenv(name)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    assert name in regional_speed.FIXES_ON_BY_DEFAULT_ENVS
