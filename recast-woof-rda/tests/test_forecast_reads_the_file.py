"""What an analysis file says of its rain, snow, graupel, cloud and ice is what the forecast makes of it.

Both writers write a state; the forecast's own reader reads the file; TEMPO's own column code (the text the forecast runs,
built here by the host compiler) takes its first step on it and forms its reflectivity. That must be the reflectivity the
solver's operator (its own kernel, built the same way) gives the same water, and TEMPO must find nothing to correct: a
number or volume it has to put on a bound was written wrongly. No card needed."""
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")
nc = pytest.importorskip("netCDF4")
from woof_rda.engines.fast import nl4dvar_solver_gpu as S, tempo_refl_gpu as T  # noqa: E402
from woof_rda.engines.fourdvar import obs_and_b_gpu as O  # noqa: E402

LITRES = 1000.0                                                    # in one m^3: the unit of volg in a model file is m^3 per kg
NZ, SPECIES = 10, ("qr", "qs", "qg", "qc", "qi")
NUMBERS = {"qr": ("nr",), "qs": (), "qg": ("ng", "volg"), "qc": ("nc",), "qi": ("ni",)}
KINDS = ("kept", "halved", "doubled", "added")                    # what the analysis did to the forecast's own water
N = len(SPECIES) * len(KINDS)                                      # one column for each species and kind
AT = {(q, k): i * len(KINDS) + j for i, q in enumerate(SPECIES) for j, k in enumerate(KINDS)}
AMOUNT = {"qr": 5.0e-5, "qs": 2.0e-4, "qg": 1.0e-4, "qc": 2.0e-4, "qi": 2.0e-5}

SHIM = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
using std::isnan; using std::isinf;
#define __global__
#define __device__
#define __forceinline__ inline
#define __constant__ static
struct Dim {int x;}; static Dim blockIdx{0}, blockDim{1}, threadIdx{0};
template <class A, class B> static inline A as_(B b) { A a; std::memcpy(&a, &b, sizeof a); return a; }
#define __float_as_uint(x) as_<unsigned>((float)(x))
#define __float_as_int(x) as_<int>((float)(x))
#define __int_as_float(x) as_<float>((int)(x))
#define __uint_as_float(x) as_<float>((unsigned)(x))
#define __double_as_longlong(x) as_<long long>((double)(x))
#define __longlong_as_double(x) as_<double>((long long)(x))
#define __dmul_rn(a, b) ((double)(a) * (double)(b))
#define __dadd_rn(a, b) ((double)(a) + (double)(b))
#define __dsub_rn(a, b) ((double)(a) - (double)(b))
#define __ddiv_rn(a, b) ((double)(a) / (double)(b))
#define __dsqrt_rn(a) std::sqrt((double)(a))
#define __fmul_rn(a, b) ((float)(a) * (float)(b))
#define __fadd_rn(a, b) ((float)(a) + (float)(b))
#define __fsub_rn(a, b) ((float)(a) - (float)(b))
#define __fdiv_rn(a, b) ((float)(a) / (float)(b))
#define __fsqrt_rn(a) std::sqrt((float)(a))
#define __fma_rn(a, b, c) std::fma((double)(a), (double)(b), (double)(c))
#define __fmaf_rn(a, b, c) std::fma((float)(a), (float)(b), (float)(c))
#define __double2float_rn(a) ((float)(a))
#define __double2ll_rn(a) ((long long)std::llrint((double)(a)))
#define __umul64hi(a, b) ((unsigned long long)(((unsigned __int128)(a) * (b)) >> 64))
#define __clz(x) __builtin_clz(x)
#define __clzll(x) __builtin_clzll(x)
#define __popc(x) __builtin_popcount(x)
#define __ffs(x) __builtin_ffs(x)
#define __any_sync(m, p) ((p) != 0)
#define __ballot_sync(m, p) ((p) ? 1u : 0u)
#define __shfl_sync(m, v, l) (v)
#define __shfl_xor_sync(m, v, l) (v)
#define __syncwarp() ((void)0)
"""
# The numbers per kg and the graupel volume (litres per kg) after TEMPO's first look at the state, and its graupel density.
FIRST_STEP = r"""
extern "C" void first_step(int nz, int n, const float* rho_, float* q[5], float* m[5], float* dens, const TempoBlob* blob) {
  TempoParams P = {blob}; TempoCtx C{}; C.global_dt = 1.0f; C.global_inverse_dt = 1.0f; C.hailaware_flag = 1;
  static float a[14][TEMPO_NZP], zero[2][TEMPO_NZP], mvd[TEMPO_NZP], rho[TEMPO_NZP]; static double il[TEMPO_NZP];
  static bool l[TEMPO_NZP]; static int idx[TEMPO_NZP];
  for (int c = 0; c < n; ++c) {
    for (int k = 1; k <= nz; ++k) { rho[k] = rho_[(k - 1) * n + c];
      for (int s = 0; s < 5; ++s) { a[s][k] = q[s][(k - 1) * n + c]; a[5 + s][k] = m[s][(k - 1) * n + c]; } }
    auto clear = [&] { std::memset(zero, 0, sizeof zero); };
    clear(); rain_check_and_update(P, C, nz, rho, l, a[0], a[5], a[10], a[11], zero[0], zero[1], il, mvd);
    clear(); cloud_check_and_update(P, C, nz, rho, l, a[3], a[8], nullptr, a[10], a[11], zero[0], zero[1], il, mvd);
    clear(); ice_check_and_update(P, C, nz, rho, l, a[4], a[9], a[10], a[11], zero[0], zero[1], il);
    static float qbt[TEMPO_NZP]; std::memset(qbt, 0, sizeof qbt);
    clear(); graupel_check_and_update(P, C, nz, rho, l, a[2], a[6], a[7], a[10], a[11], a[12], idx, zero[0], zero[1], qbt, il, mvd);
    for (int k = 1; k <= nz; ++k) { for (int s = 0; s < 5; ++s) m[s][(k - 1) * n + c] = a[5 + s][k];
      dens[(k - 1) * n + c] = PA1(rho_g, idx[k]); }
  }
}
"""

SOLVER = r"""
extern "C" void solver_dbz(int n, const float* r, const float* s, const float* g, const float* rho, const float* t,
                           const float* n0r, const float* n0g, const float* rhog, const float* hail, float* dbz) {
  for (threadIdx.x = 0; threadIdx.x < n; ++threadIdx.x)
    tempo_refl_fwd_grad_s_f32(n, r, s, g, rho, t, n0r, n0g, rhog, 0.0f, nullptr, dbz, nullptr, nullptr, nullptr, nullptr, nullptr, hail);
}
"""


def _build(folder, name, text):
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    lib = folder / f"{name}.so"
    subprocess.run([cxx, "-std=c++17", "-O1", "-w", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(lib), "-x", "c++", "-"],
                   input=SHIM + text, text=True, check=True)
    return ctypes.CDLL(str(lib))


def _p(a):
    return ctypes.c_void_p(a.ctypes.data)


@pytest.fixture(scope="module")
def tempo(tmp_path_factory):
    """TEMPO as the forecast runs it (its version, its corrections), and the solver's reflectivity kernel."""
    from woof.hex.mpasphys.driver_v842 import load_table
    from woof.hex.mpasphys.rrfs import tempo_refl_v303 as R
    from woof.hex.mpasphys.rrfs.driver_rrfs import TABLE_KEY

    folder = tmp_path_factory.mktemp("tempo")
    fixes = load_table()[TABLE_KEY]["slots"]["microphysics"]["cuda_entries"]["mp_tempo"]["corrections"]
    assert R._version(None) == "v3.2.5"                           # the kernel's argument list below is this version's
    so = _build(folder, "tempo", R.module_source(NZ, None, fixes) + FIRST_STEP)
    solver = _build(folder, "solver", "#define TEMPO_SNOW_MASS_MOMENT %d\n" % T.forecast_snow_mass_moment() + T._TEMPO_REFL_CUDA + SOLVER)
    try:
        blob = R.parameter_blob("rrfs-44c0849", True, False)
    except (FileNotFoundError, OSError, KeyError, RuntimeError) as why:
        pytest.skip(f"TEMPO's parameter words are not built here: {why}")
    litres = np.float32(LITRES)
    assert "TP9" in fixes

    def look(f, rho, temp):
        """(dBZ, numbers and volume after the first step, graupel density) of fields shaped (levels, columns)."""
        f = {k: np.ascontiguousarray(v, np.float32) for k, v in f.items()}
        n = rho.shape[1]
        sizes = (ctypes.c_ulonglong * 2)(); so.tempo_refl_sizes(sizes)
        work, dbz, dens = np.zeros(sizes[0], np.uint8), np.zeros((NZ, n), np.float32), np.zeros((NZ, n), np.float32)
        pres = np.ascontiguousarray(rho * temp * 287.0 * (f["qv"] * 461.6 / 287.0 + 1.0), np.float32)
        t = np.ascontiguousarray(temp, np.float32)
        for c in range(n):
            so.tempo_refl_state(NZ, n, c, 1, *(_p(a) for a in (t, pres, f["qv"], f["qr"], f["nr"], f["qs"], f["qg"], f["ng"], f["volg"])),
                                _p(blob), 1, 0, _p(work), _p(dbz), _p(f["qc"]), 1)
        q = [f[k].copy() for k in ("qr", "qs", "qg", "qc", "qi")]
        m = [f["nr"].copy(), f["ng"].copy(), f["volg"] * litres, f["nc"].copy(), f["ni"].copy()]
        five = ctypes.c_void_p * 5
        so.first_step(NZ, n, _p(np.ascontiguousarray(rho, np.float32)), five(*(a.ctypes.data for a in q)),
                      five(*(a.ctypes.data for a in m)), _p(dens), _p(blob))
        return dbz, dict(nr=m[0], ng=m[1], volg=m[2] / litres, nc=m[3], ni=m[4]), dens

    def solver_dbz(q, rho, temp, n0r, n0g, rhog, hail):
        a = [np.ascontiguousarray(x, np.float32) for x in (np.sqrt(q["qr"] + T.Q_EPS_R), np.sqrt(q["qs"] + T.Q_EPS_S),
                                                          np.sqrt(q["qg"] + T.Q_EPS_G), rho, temp, n0r, n0g, rhog, hail)]
        out = np.zeros(rho.shape, np.float32)
        solver.solver_dbz(ctypes.c_int(rho.size), *(_p(x) for x in a), _p(out))
        return out
    return SimpleNamespace(look=look, solver_dbz=solver_dbz)


# ---- the state: one column for each species and kind, (levels, columns) ----
Z = np.linspace(500.0, 9500.0, NZ)[:, None] * np.ones((1, N))
TEMP = 285.0 - 4.5e-3 * Z
RHO = 1.15 * np.exp(-Z / 9000.0)
QV = 0.001 * np.exp(-Z / 2500.0)
THETA = TEMP / (RHO * TEMP * (1.0 + 461.6 / 287.0 * QV) * 287.0 / 1.0e5) ** (287.0 / 1004.5)


def _exponential(q, mean_volume_m, density):
    """Particles per kg of an exponential distribution with this mean-volume diameter."""
    return q * (3.672 / mean_volume_m) ** 3 / (np.pi * density)


def _state():
    old, new = ({q: np.zeros((NZ, N)) for q in SPECIES} for _ in range(2))
    for (q, kind), c in AT.items():
        old[q][:, c] = 0.0 if kind == "added" else AMOUNT[q]
        new[q][:, c] = AMOUNT[q] * {"kept": 1.0, "halved": 0.5, "doubled": 2.0, "added": 1.0}[kind]
    own = dict(nr=_exponential(old["qr"], 0.9e-3, 1000.0), ng=_exponential(old["qg"], 1.5e-3, 200.0),
               volg=old["qg"] / 200.0 * 1000.0 / LITRES, nc=np.where(old["qc"] > 0, 2.0e8, 0.0),
               ni=_exponential(old["qi"], 3.672 / 4.0 * 150.0e-6, 890.0))
    return old, new, own


def _file(path, old, own):
    with nc.Dataset(str(path), "w", format="NETCDF3_64BIT_DATA") as ds:
        for d, m in (("Time", 1), ("nCells", N), ("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1), ("nEdges", N), ("TWO", 2)):
            ds.createDimension(d, m)
        for name, a in dict(theta=THETA, rho=RHO, qv=QV, nwfa=5.0e8 + 0 * RHO, **old, **own).items():
            ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[0] = a.T
        ds.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[0] = 5.0
        ds.createVariable("xland", "f4", ("Time", "nCells"))[0] = 1.0
        ds.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = np.stack([np.arange(N), (np.arange(N) + 1) % N], 1) + 1
        ds.createVariable("angleEdge", "f8", ("nEdges",))[:] = 0.0


def _by_the_4dvar(tmp_path, monkeypatch, old, new, own):
    monkeypatch.setattr(O, "cp", SimpleNamespace(asnumpy=np.asarray, asarray=np.asarray, zeros=np.zeros, float32=np.float32))
    monkeypatch.setattr(O, "file_vertical_wind", lambda model, rho, ru, rw: rw * 0.0)
    # The inner model's own numbers are no use where the analysis changed the water: rain without most of its drops, ice
    # without crystals.
    nr = np.where(new["qr"] != old["qr"], _exponential(new["qr"], 2.4e-3, 1000.0), own["nr"])
    sc = np.stack([QV, new["qc"], new["qr"], new["qi"], new["qs"], new["qg"], np.where(new["qi"] < old["qi"], 0.5, 1.0) * own["ni"], nr])
    model = SimpleNamespace(
        n_cells=N, n_edges=N, n_edges_pad=N, nz=NZ, vertical=SimpleNamespace(zz=np.ones((NZ, N))),
        coe_c0_d=np.zeros(N, int), coe_c1_d=np.ones(N, int), w0_e_d=np.full(N, 0.5), w1_e_d=np.full(N, 0.5),
        edge_to_cell_uv=lambda u: (np.zeros((NZ, N)), np.zeros((NZ, N))))
    end = dict(rho=RHO, rho_theta=RHO * THETA * (1.0 + 461.6 / 287.0 * QV), rho_u=np.zeros((NZ, N)), rho_w=np.zeros((NZ + 1, N)), scalars=sc)
    O.write_trajectory_endpoint_to_init_nc(model, end, tmp_path / "bg.nc", tmp_path / "an.nc", "2026-12-21_04:00:00")
    return (*T.extract_bg_n0_rhog(old["qr"], own["nr"], old["qg"], None, None, RHO), np.full((NZ, N), T.HAIL_SHARE_DEFAULT))


def _by_the_fast_engine(tmp_path, monkeypatch, old, new, own):
    card = lambda a: SimpleNamespace(get=lambda: np.asarray(a))
    monkeypatch.setattr(S, "cp", SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray))
    monkeypatch.setattr(S, "tempo_refl_exact_2m", lambda qr, *rest, **kw: np.zeros_like(qr))
    n0r, n0g, rhog = T.extract_bg_n0_rhog(old["qr"].T, own["nr"].T, old["qg"].T, own["ng"].T, own["volg"].T * LITRES, RHO.T)
    zeros, hail = np.zeros((N, NZ)), np.where(old["qg"].T > T.HAIL_FROM, 0.0, T.HAIL_SHARE_DEFAULT)      # its own is too light for hail
    geom = SimpleNamespace(nCells=N, nVert=NZ, bdyWeight=card(np.ones(N)), z_mid_np=Z.T, z_agl_np=Z.T)
    bg = SimpleNamespace(exner_sfc=card(np.ones(N)), z_bg_3d=card(zeros), n0r_np=n0r, n0g_np=n0g, rhog_np=rhog, hail_np=hail)
    an = {**{k: zeros for k in ("du", "dv", "dw", "dtheta", "dqv")}, **{q: new[q].T for q in ("qr", "qs", "qg")}}
    S.write_nl4dvar_analysis_to_init(tmp_path / "bg.nc", tmp_path / "an.nc", an, bg, geom)
    return n0r.T, n0g.T, rhog.T, hail.T


@pytest.fixture(params=[_by_the_4dvar, _by_the_fast_engine], ids=["4dvar", "fast"])
def seen(request, tempo, tmp_path, monkeypatch):
    from woof.hex import jedi_contract as contract                 # the reader of the forecast's restart

    old, new, own = _state()
    if request.param is _by_the_fast_engine:
        new.update(qc=old["qc"], qi=old["qi"])                     # this engine does not analyse them
    _file(tmp_path / "bg.nc", old, own)
    closure = request.param(tmp_path, monkeypatch, old, new, own)
    names = ("qv", *SPECIES, "nr", "ng", "volg", "nc", "ni")
    f = contract.read_contract_fields(tmp_path / "an.nc", ("rho", "theta", "scalars"), scalar_names=names)
    temp = f["theta"] * (f["rho"] * f["theta"] * (1.0 + 461.6 / 287.0 * f["qv"]) * 287.0 / 1.0e5) ** (287.0 / (1004.5 - 287.0))
    for q in SPECIES:
        np.testing.assert_allclose(f[q], new[q], rtol=1e-5)
    dbz, after, dens = tempo.look(f, f["rho"], temp)
    return SimpleNamespace(f=f, new=new, dbz=dbz, after=after, dens=dens, solver=tempo.solver_dbz(new, f["rho"], temp, *closure))


@pytest.mark.parametrize("species", ["qr", "qs", "qg"])
def test_added_water_echoes_as_the_solver_read_it(seen, species):
    c = AT[species, "added"]
    d = seen.dbz[:, c] - seen.solver[:, c]
    assert seen.solver[:, c].max() > 10.0 and np.abs(d).max() < 1.0, f"{species}: the forecast starts {d.min():+.1f} to {d.max():+.1f} dB off the solver"


def test_mixed_rain_is_near_what_the_solver_read(seen):
    """Half the forecast's rain, half the analysis': the split by mass gives slightly too many drops."""
    c = AT["qr", "doubled"]
    assert np.abs(seen.dbz[:, c] - seen.solver[:, c]).max() < 2.0


def test_the_first_step_corrects_no_number(seen):
    for q, names in NUMBERS.items():
        there = seen.new[q] > 0.0
        for name in names:
            file, scheme = seen.f[name][there], seen.after[name][there]
            off = np.abs(scheme / np.maximum(file, 1e-30) - 1.0)
            assert (file > 0).all() and off.max() < 0.02, f"{name}: TEMPO corrects {np.mean(off > 0.02):.0%} of the points"


def test_graupel_has_its_density(seen):
    assert np.all(seen.dens[:, AT["qg", "kept"]] == 200.0) and np.all(seen.dens[:, AT["qg", "halved"]] == 200.0)
    assert np.abs(seen.dens[:, AT["qg", "added"]] - T.RHO_G_DEFAULT).max() <= 50.0


@pytest.mark.parametrize("species, number", [("qr", "nr"), ("qc", "nc"), ("qi", "ni")])
def test_particles_have_a_size_the_forecast_makes(seen, species, number):
    mass = lambda kind: (seen.f[species] / np.maximum(seen.f[number], 1e-30))[:, AT[species, kind]]
    if seen.new[species][:, AT[species, "added"]].any():
        ratio = np.cbrt(mass("added") / mass("kept"))
        assert ratio.min() > 0.4 and ratio.max() < 2.0, f"{species}: diameters {ratio.min():.2f} to {ratio.max():.2f} of the forecast's own"
    np.testing.assert_allclose(mass("halved"), mass("kept"), rtol=1e-3)         # less water: fewer particles, not smaller ones


def test_the_file_says_it_brings_its_numbers(seen, tmp_path):
    with nc.Dataset(str(tmp_path / "an.nc")) as ds:
        assert ds.analysed_numbers.split() == ["nc", "ni", "nr", "ng", "volg"]
