"""TEMPO's depletion limiters close the water and energy budgets (tempo_rain_snow_limiter).

Breakage this prevents: upstream TEMPO's check_over_depletion (v3.0.3 and v3.2.5 alike) scales
the part of a collection that drains the limited species and not the parts it feeds.  Below
freezing the rain-snow collection is three parts that sum to zero (prr_rcs, prs_rcs, prg_rcs):
the rain limiter shrank only the rain part, the snow limiter only the snow part, and the
production clipped each part on its own, so one call created water.  On a T127 ``tempo_edmf``
call (gpuwm-global 0.5.0 gates, 26 Nov 2026) one column gained 36.8 kg m-2 and the run drained a
land column for days.  Rain-ice collection feeds graupel ``prg_rci = pri_rci + prr_rci`` and the
ice and rain limiters each shrank one addend.

The checks:

* the routine itself: check_over_depletion + sum_tendencies on randomised rates in which every
  limiter fires, per level.  Water (the sum of the seven mass tendencies) closes to rounding,
  and below freezing so does the energy (``tten / ocp = lvap (dqc + dqr) + lsub (dqi + dqs +
  dqg + dqh)``).  "upstream" fails both, so the test discriminates;
* the whole call on the saved columns of the failing T127 call, binary64 and the fast binary32
  column: "upstream" creates 36 kg m-2 in the failing column, "closed" creates none; and on
  randomised columns, where "upstream" creates water everywhere and "closed" does not;
* the default: "auto" is "closed" in fast numerics and "upstream" in strict numerics, where the
  column oracle holds the kernels bitwise to native TEMPO;
* the opt-in mixed column (``tempo_precision = "mixed"``, woof.core.tempo_mixed) is a transform
  of the same headers, so each whole-call check runs on it too, and it stays near the binary64
  column on the saved T127 call.
"""
import re
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.gpu

NZ = 40


def _runtime(version, monkeypatch, fast_float, hailaware=False, precision=None, nz=NZ, **kw):
    from woof.core import tempo_runtime as trt
    from woof.tempo_assets import ensure_tempo_tables
    from woof.numerics import is_strict
    monkeypatch.delenv("WOOF_TEMPO_MIXED_PRECISION", raising=False)
    if precision == "mixed" and is_strict():
        pytest.skip("the mixed column is a fast-numerics option (strict numerics refuses it)")
    if fast_float:
        monkeypatch.delenv("WOOF_TEMPO_FAST_FLOAT", raising=False)
    else:
        monkeypatch.setenv("WOOF_TEMPO_FAST_FLOAT", "0")
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, version=version, hailaware=hailaware,
                          precision=precision, **kw)
    if fast_float and version == "v3.2.5" and not rt.fast_float and precision != "mixed":
        pytest.skip("fast binary32 column not selected in this process (strict numerics)")
    assert rt.mixed == (precision == "mixed")
    return rt


#: The three columns a whole-call check runs on: binary64, the fast binary32 column, the mixed column.
COLUMNS = [pytest.param(False, None, id="binary64"), pytest.param(True, None, id="binary32"),
           pytest.param(False, "mixed", id="mixed")]


def _columns(n, seed):
    """Mixed-phase columns: a 290 K surface cooling 6.5 K/km, rain and snow side by side below
    freezing with rain small enough for the rain limiter to bind, graupel and ice above."""
    rng = np.random.default_rng(seed)
    z = np.cumsum(np.full(NZ, 250.0)) - 125.0
    dz = np.full((NZ, n), 250.0)
    t = (288.0 + rng.uniform(-6, 4, n))[None, :] - 0.0065 * z[:, None]
    p = 100000.0 * np.exp(-z[:, None] / 8000.0) * np.ones((1, n))
    lu = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), (NZ, n)))
    f = {"t": t, "p": p, "w": rng.normal(0, 0.5, (NZ, n)), "dz": dz,
         "qv": 0.6 * 0.622 * 610.78 * np.exp(17.27 * (t - 273.16) / (t - 35.86)) / p,
         "qc": lu(1e-7, 1e-3), "qr": lu(1e-6, 2e-3), "qi": lu(1e-7, 5e-4),
         "qs": lu(1e-5, 1e-2), "qg": lu(1e-6, 4e-3)}
    f["nr"] = f["qr"] / (1000 * np.pi / 6 * (5e-4) ** 3) * lu(0.3, 3.0)
    f["ni"] = lu(1e3, 1e6)
    f["nc"] = lu(5e7, 3e8)
    f["ng"] = f["qg"] / (400 * np.pi / 6 * (2e-3) ** 3) * lu(0.3, 3.0)
    f["qb"] = f["qg"] / 400.0 * 1000.0   # graupel volume, L/kg, density 400 kg m-3
    f["nwfa"] = np.full((NZ, n), 1.0e9)
    f["nifa"] = np.full((NZ, n), 1.0e6)
    return {k: v.reshape(NZ, n, 1) for k, v in f.items()}


def _q(f):
    return sum(f[s].astype(cp.float64) for s in ("qv", "qc", "qr", "qi", "qs", "qg"))


def _layer_mass(f):
    """What the model's layers weigh: rho dz of the state handed in, which a call does not change.  The
    closed form works its fall on it; upstream works it on the density after the phase changes, so its
    ground gets more or less than the layers lose."""
    t = f["t"].astype(cp.float64)
    qv = cp.maximum(f["qv"].astype(cp.float64), 1e-10)
    rho = f["p"].astype(cp.float64) / (287.0 * t * (1.0 + qv * 461.6 / 287.0))
    return rho * f["dz"].astype(cp.float64)


def _created(rt, columns, limiter, dtype, dt=300.0, **cfg):
    from woof.core.tempo_runtime import STATE_FIELDS, TempoConfig
    f = {k: cp.ascontiguousarray(cp.asarray(columns[k], dtype=dtype)) for k in STATE_FIELDS}
    q0, m = _q(f), _layer_mass(f)
    out = rt.step(f, dt, TempoConfig(rain_snow_limiter=limiter, **cfg))
    s = out["surface"]
    precip = (s["rain_precip"] + s["ice_liquid_equiv_precip"] + s["snow_liquid_equiv_precip"]
              + s["graupel_liquid_equiv_precip"])
    w0 = (q0 * m).sum(axis=0)
    return cp.asnumpy(((_q(f) - q0) * m).sum(axis=0) + precip).ravel(), cp.asnumpy(w0.ravel())


FIXTURE = Path(__file__).with_name("fixtures") / "tempo_t127_saved_columns.npz"
SUITE_CFG = dict(aerosolaware=False, hailaware=False, cloud_condensation=True, refl10cm=False,
                 re_cloud=True, re_ice=True, re_snow=True, max_hail_diameter=False)


@pytest.mark.parametrize("fast_float,precision", COLUMNS)
def test_saved_t127_columns_close_with_closed_limiter(fast_float, precision, monkeypatch):
    """The T127 tempo_edmf call that stopped the 5-day run (step 1,299, half 2, dt 150 s): its
    failing column and the 63 columns where upstream creates the most, as the suite handed them
    (float32 theta, Exner, one shared zero plane for w, nwfa, nifa, qb; hail- and aerosol-aware off)."""
    from woof.core import tempo_runtime as trt
    z = np.load(FIXTURE)
    nz = z["f_qv"].shape[0]
    rt = _runtime("v3.2.5", monkeypatch, fast_float, precision=precision, nz=nz, fmad=True)
    created = {}
    for limiter in ("upstream", "closed"):
        f = {k[2:]: cp.ascontiguousarray(cp.asarray(z[k])) for k in z.files if k.startswith("f_")}
        zero = cp.zeros_like(f["w"])
        for k in ("w", "nwfa", "nifa", "qb"):
            f[k] = zero
        q0 = _q(f)
        m = _layer_mass(dict(f, t=f["t"].astype(cp.float64) * cp.asarray(z["exner"]).astype(cp.float64)))
        out = rt.step(f, float(z["dt"]), trt.TempoConfig(rain_snow_limiter=limiter, **SUITE_CFG),
                      exner=cp.asarray(z["exner"]))
        s = out["surface"]
        precip = (s["rain_precip"] + s["ice_liquid_equiv_precip"] + s["snow_liquid_equiv_precip"]
                  + s["graupel_liquid_equiv_precip"])
        created[limiter] = cp.asnumpy((((_q(f) - q0) * m).sum(axis=0) + precip).ravel())
    up, closed = created["upstream"], created["closed"]
    assert up[0] > 30.0, f"the failing column created {up[0]:.2f} kg m-2 upstream (36 on the run's card)"
    # Closed: no column gains or loses water beyond rounding of a ~130 kg m-2 column.  Cloud water that
    # settles out of the column is booked as rain (upstream drops it: 1.4e-3 kg m-2 in one of these), and
    # the fall is worked on the layers' own mass (upstream's loses up to 5.5e-3 kg m-2 here).
    assert closed.max() < 1e-4, f"closed limiter still creates {closed.max():.3e} kg m-2"
    assert closed.min() > -1e-4, f"closed limiter loses {closed.min():.3e} kg m-2"


@pytest.mark.parametrize("precision", [pytest.param(None, id="binary64"), pytest.param("mixed", id="mixed")])
@pytest.mark.parametrize("version,dt,hail", [("v3.2.5", 60.0, False), ("v3.2.5", 300.0, False),
                                             ("v3.2.5", 300.0, True), ("v3.0.3", 300.0, False)])
def test_random_columns_closed_limiter_creates_no_water(version, dt, hail, precision, monkeypatch):
    """Synthetic mixed-phase columns, binary64: upstream creates water in every column (more than
    1 kg m-2 somewhere); closed neither creates nor loses any.  v3.0.3 at dt 300 s also needs the
    closed sedimentation (a substep moves at most what the level holds): without it graupel
    sedimentation created up to 56.5 kg m-2 in one of these columns.  Hail-aware at dt 300 s needs the
    limits in the order giver before taker: until 3.0.20 rain counted graupel that its own limit then
    cut, and 0.040 kg m-2 was created.  All of them need the fall on the layers' own mass: until 3.0.20
    up to 1e-2 kg m-2 was lost at dt 300 s."""
    rt = _runtime(version, monkeypatch, False, hailaware=hail, precision=precision)
    cols = _columns(2048, seed=7)
    up, _ = _created(rt, cols, "upstream", np.float64, dt=dt, hailaware=hail)
    closed, _ = _created(rt, cols, "closed", np.float64, dt=dt, hailaware=hail)
    assert up.max() > 1.0 and (up > 1e-2).mean() > 0.5
    assert closed.max() < 1e-4, f"closed creates {closed.max():.3e} kg m-2"
    assert closed.min() > -1e-4, f"closed loses {closed.min():.3e} kg m-2"


def test_auto_is_closed_in_fast_and_upstream_in_strict(monkeypatch):
    from woof import numerics
    from woof.core.tempo_runtime import rain_snow_limiter
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    assert rain_snow_limiter(None) == rain_snow_limiter("auto") == "closed"
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    assert rain_snow_limiter(None) == rain_snow_limiter("auto") == "upstream"
    assert rain_snow_limiter("closed") == "closed"
    with pytest.raises(ValueError, match="tempo_rain_snow_limiter"):
        rain_snow_limiter("clipped")


_PROBE = r"""
#include "tempo_column.cuh"
#define NS 12
extern "C" __global__ void limiter_probe(const double* blob, TempoCtx C, int ncol, int nz,
    const double* tend_in, const double* st, double* out) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  TempoTend T;
  int f = 0;
#define LOAD(n) for (int k = 0; k < TEMPO_NZP; ++k) T.n[k] = tend_in[((long long)c * NTEND + f) * TEMPO_NZP + k]; ++f;
  TEMPO_TEND_FIELDS(LOAD)
#undef LOAD
  const double* s = st + (long long)c * NS * TEMPO_NZP;
  const double *rho = s, *temp = s + TEMPO_NZP, *qvsi = s + 2 * TEMPO_NZP, *qv = s + 3 * TEMPO_NZP,
               *rc = s + 4 * TEMPO_NZP, *ri = s + 5 * TEMPO_NZP, *rr = s + 6 * TEMPO_NZP,
               *rs = s + 7 * TEMPO_NZP, *rg = s + 8 * TEMPO_NZP, *rh = s + 9 * TEMPO_NZP,
               *lvap = s + 10 * TEMPO_NZP, *ocp = s + 11 * TEMPO_NZP;
  bool lc[TEMPO_NZP], li[TEMPO_NZP], lr[TEMPO_NZP], ls[TEMPO_NZP], lg[TEMPO_NZP], lh[TEMPO_NZP];
  int idx[TEMPO_NZP];
  double ten[14][TEMPO_NZP];
  for (int k = 0; k < TEMPO_NZP; ++k) {
    lc[k] = rc[k] > 0; li[k] = ri[k] > 0; lr[k] = rr[k] > 0; ls[k] = rs[k] > 0; lg[k] = rg[k] > 0;
    lh[k] = rh[k] > 0; idx[k] = 5;
    for (int m = 0; m < 14; ++m) ten[m][k] = 0.0;
  }
  check_over_depletion(P, C, nz, rho, temp, qvsi, qv, lc, rc, li, ri, lr, rr, ls, rs, lg, rg, lh, rh, T);
  sum_tendencies(P, C, nz, rho, temp, idx, lvap, ocp, T, ten[0], ten[1], ten[2], ten[3], ten[4], ten[5],
                 ten[6], ten[7], ten[8], ten[9], ten[10], ten[11], ten[12]);
  double* o = out + (long long)c * 14 * TEMPO_NZP;
  for (int m = 0; m < 14; ++m) for (int k = 0; k < TEMPO_NZP; ++k) o[m * TEMPO_NZP + k] = ten[m][k];
}
"""


def _tend_names(version):
    from woof.core.tempo_runtime import kernel_dir
    text = (kernel_dir(version) / "tempo_common.cuh").read_text()
    body = text.split("#define TEMPO_TEND_FIELDS(TT)", 1)[1].split("struct TempoTend", 1)[0]
    return re.findall(r"TT\((\w+)\)", body)


def _random_rates(names, ncol, nzp, nz, temp, rng):
    """Rates with the structure the production code gives them, sized to make every limiter bind."""
    r = {n: rng.uniform(0.0, 1.0, (ncol, nzp)) * 1e-5 for n in names}
    cold = temp < 273.15
    a, b, c, d, e, g = (rng.uniform(0, 1, (ncol, nzp)) * 1e-5 for _ in range(6))
    r["prr_rcs"] = np.where(cold, -(a + b + c + d), r["prr_rcs"])
    r["prs_rcs"] = np.where(cold, a + b - e - g, -r["prr_rcs"])
    r["prg_rcs"] = np.where(cold, c + d + e + g, 0.0)
    r["pbg_rcs"] = r["prg_rcs"] / 400.0 * 1000.0
    r["prg_rci"] = r["pri_rci"] + r["prr_rci"]
    r["prr_rcg"] = -r["prg_rcg"]
    r["prr_rch"] = -r["prh_rch"]
    r["pri_ihm"] = r["prs_ihm"] + r["prg_ihm"]
    for n in ("prr_sml", "prr_gml", "prr_hml"):   # melting only above freezing
        r[n] = np.where(cold, 0.0, r[n])
    r["prv_rev"] = np.zeros_like(r["prv_rev"])
    r["prw_vcd"] = np.zeros_like(r["prw_vcd"])
    for n in r:
        r[n][:, 0] = 0.0
        r[n][:, nz + 1:] = 0.0
    return np.stack([r[n] for n in names], axis=1)


def test_limiter_routine_closes_water_and_energy_per_level():
    """v3.2.5 routine level, binary64: every limiter binds; "upstream" fails, "closed" closes."""
    from woof.core import tempo_runtime as trt
    from woof.tempo_assets import ensure_tempo_tables
    version = "v3.2.5"
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=NZ, version=version)
    names = _tend_names(version)
    directory = trt.kernel_dir(version)
    mod = cp.RawModule(code=_PROBE, options=("-std=c++17", f"-I{directory}", f"-DTEMPO_NZ_MAX={NZ}",
                                             "-DTEMPO_GEN=325", f"-DNTEND={len(names)}", "--fmad=false"))
    nzp = NZ + 3
    ncol = 64
    rng = np.random.default_rng(11)
    temp = np.zeros((ncol, nzp))
    temp[:, 1:NZ + 1] = rng.uniform(250.0, 285.0, (ncol, NZ))
    rates = _random_rates(names, ncol, nzp, NZ, temp, rng)
    st = np.zeros((ncol, 12, nzp))
    st[:, 0, 1:NZ + 1] = rng.uniform(0.5, 1.2, (ncol, NZ))              # rho
    st[:, 1] = temp
    st[:, 3, 1:NZ + 1] = rng.uniform(1e-4, 5e-3, (ncol, NZ))            # qv
    st[:, 2, 1:NZ + 1] = st[:, 3, 1:NZ + 1] * rng.uniform(0.9, 1.1, (ncol, NZ))   # qvsi
    for j in range(4, 10):                                                # rc ri rr rs rg rh (kg m-3)
        st[:, j, 1:NZ + 1] = np.exp(rng.uniform(np.log(1e-7), np.log(3e-3), (ncol, NZ)))
    st[:, 10, 1:NZ + 1] = 2.5e6 + (2106.0 - 4218.0) * (temp[:, 1:NZ + 1] - 273.15)   # lvap
    st[:, 11, 1:NZ + 1] = 1.0 / (1004.0 * (1.0 + 0.887 * st[:, 3, 1:NZ + 1]))       # ocp
    blob = rt.blob if rt.blob.dtype == cp.float64 else None
    if blob is None:   # a fast process converts the runtime's blob to binary32; build binary64 here
        blob = cp.asarray(trt.build_blob(ensure_tempo_tables(), version=version))
    offset = 0
    for name, count in rt.layout:
        if name == "lsub":
            break
        offset += count
    lsub = float(cp.asnumpy(blob)[offset])
    res = {}
    for limiter in ("upstream", "closed"):
        ctx = np.zeros(1, dtype=trt.ctx_dtype(version))
        ctx["global_dt"] = 300.0
        ctx["global_inverse_dt"] = 1.0 / 300.0
        ctx["hailaware_flag"] = 1
        ctx["hailhyperaware_flag"] = 1
        ctx["rain_snow_closed_flag"] = int(limiter == "closed")
        out = cp.zeros((ncol, 14, nzp))
        mod.get_function("limiter_probe")(((ncol + 31) // 32,), (32,),
            (blob, ctx, np.int32(ncol), np.int32(NZ), cp.asarray(rates), cp.asarray(st), out))
        o = cp.asnumpy(out)[:, :, 1:NZ + 1]
        tten, qv, qc, nc, qi, ni, qs, qr, nr, qg, ng, qb, qh = (o[:, m] for m in range(13))
        mass = qv + qc + qr + qi + qs + qg + qh
        scale = np.abs(np.stack([qv, qc, qr, qi, qs, qg, qh])).max(axis=0) + 1e-30
        cold = temp[:, 1:NZ + 1] < 273.15
        lvap = st[:, 10, 1:NZ + 1]
        ocp = st[:, 11, 1:NZ + 1]
        energy = tten / ocp - (lvap * (qc + qr) + lsub * (qi + qs + qg + qh))
        escale = lsub * scale
        res[limiter] = (np.abs(mass) / scale, np.where(cold, np.abs(energy) / escale, 0.0))
    up_mass, up_energy = res["upstream"]
    cl_mass, cl_energy = res["closed"]
    assert up_mass.max() > 1e-3 and up_energy.max() > 1e-3, "the rates no longer make the limiters bind"
    assert cl_mass.max() < 1e-12, f"closed: water off by {cl_mass.max():.2e} of the largest tendency"
    assert cl_energy.max() < 1e-6, f"closed: energy off by {cl_energy.max():.2e} below freezing"


@pytest.mark.parametrize("fast_float,precision", COLUMNS)
def test_flags_off_mean_the_arrays_are_absent(fast_float, precision, monkeypatch):
    """aerosolaware=False and hailaware=False mean what TEMPO's own driver means by them: the host has
    no droplet number, aerosol or graupel-volume arrays (upstream decides 1- or 2-moment cloud by
    present(nc1d)).  The column driver passed them anyway, so TEMPO ran 2-moment cloud from a zero
    aerosol plane and droplet number collapsed (ArWen Global tempo_edmf: median 2.74 per cm3).
    Off, those arrays are not read or written, and cloud droplets take TEMPO's 1-moment number."""
    from woof.core import tempo_runtime as trt
    z = np.load(FIXTURE)
    nz = z["f_qv"].shape[0]
    rt = _runtime("v3.2.5", monkeypatch, fast_float, precision=precision, nz=nz, fmad=True)
    f = {k[2:]: cp.ascontiguousarray(cp.asarray(z[k])) for k in z.files if k.startswith("f_")}
    f["nwfa"] = cp.zeros_like(f["w"]); f["nifa"] = cp.zeros_like(f["w"]); f["qb"] = cp.zeros_like(f["w"])
    f["nc"] = cp.where(f["qc"] > 1e-8, cp.float32(1.0), cp.float32(0.0)).astype(f["w"].dtype)
    before = {k: f[k].copy() for k in ("nc", "nwfa", "nifa", "ng", "qb")}
    out = rt.step(f, float(z["dt"]), trt.TempoConfig(**SUITE_CFG), exner=cp.asarray(z["exner"]))
    for k, v in before.items():
        assert bool((f[k] == v).all()), f"{k} was written with its flag off"
    qc = cp.asnumpy(f["qc"]); re = cp.asnumpy(out["column"]["re_cloud"]) * 1e6
    cloudy = qc > 1e-5
    assert cloudy.sum() > 10
    # 1-moment droplets (nt_c_l 100 per cm3): median radius in the 5-15 micron band; a collapsed
    # droplet number (about 1 per cm3, the pre-fix outcome here) gives tens of microns.
    assert 5.0 < float(np.median(re[cloudy])) < 15.0, float(np.median(re[cloudy]))


def _saved_call(rt):
    from woof.core import tempo_runtime as trt
    z = np.load(FIXTURE)
    f = {k[2:]: cp.ascontiguousarray(cp.asarray(z[k])) for k in z.files if k.startswith("f_")}
    zero = cp.zeros_like(f["w"])
    for k in ("w", "nwfa", "nifa", "qb"):
        f[k] = zero
    out = rt.step(f, float(z["dt"]), trt.TempoConfig(**SUITE_CFG), exner=cp.asarray(z["exner"]))
    s = out["surface"]
    f["precip"] = (s["rain_precip"] + s["ice_liquid_equiv_precip"] + s["snow_liquid_equiv_precip"]
                   + s["graupel_liquid_equiv_precip"])
    return {k: cp.asnumpy(v).astype(np.float64) for k, v in f.items()}


def test_mixed_column_stays_near_binary64_on_the_saved_call(monkeypatch):
    """One call of the saved T127 columns (closed limiters, the suite's flags), against the binary64
    column: the mixed column is finite, its temperature and vapour are within 1e-6 and 1e-5 of it, and
    no species or the surface precipitation is further from it than the default binary32 column is
    (with a 1e-4 floor).  A column that dropped a process or a tendency fails these (the call moves
    temperature by up to 1 % and precipitation by the whole fallout).  On an RTX 4090 the mixed column
    read T 2.8e-8, qv 1.9e-7, qi 6.4e-6 (binary32 1.8e-5), qg 0.245 (binary32 0.245).

    All three take v3.2.5's own snow moments.  In a fast process the two binary32 columns take the corrected
    ones by default and the binary64 column has only v3.2.5's, so the comparison read that change of
    formula instead of the precision, and failed."""
    z = np.load(FIXTURE)
    nz = z["f_qv"].shape[0]
    same = dict(nz=nz, fmad=True, snow_moments="upstream")
    ref = _saved_call(_runtime("v3.2.5", monkeypatch, False, **same))
    single = _saved_call(_runtime("v3.2.5", monkeypatch, True, **same))
    mixed = _saved_call(_runtime("v3.2.5", monkeypatch, False, precision="mixed", **same))

    def rel(run, k):
        return np.linalg.norm(run[k] - ref[k]) / max(np.linalg.norm(ref[k]), 1e-30)
    for k in ("t", "qv", "qc", "qr", "qi", "qs", "qg", "precip"):
        assert np.isfinite(mixed[k]).all(), k
    assert rel(mixed, "t") < 1e-6 and rel(mixed, "qv") < 1e-5, (rel(mixed, "t"), rel(mixed, "qv"))
    for k in ("qc", "qr", "qi", "qs", "qg", "precip"):
        assert rel(mixed, k) <= max(1.5 * rel(single, k), 1e-4), (k, rel(mixed, k), rel(single, k))


def test_default_runtime_is_the_column_it_was(monkeypatch):
    """Nothing named and the developer word unset: the runtime compiles the code it compiled before
    the option existed (the fast binary32 v3.2.5 column in fast numerics, with the corrected snow
    moments where their table is at hand, binary64 otherwise)."""
    from woof.core import tempo_fast, tempo_runtime as trt
    from woof.tempo_assets import corrected_snow_tables, ensure_tempo_tables
    monkeypatch.delenv("WOOF_TEMPO_MIXED_PRECISION", raising=False)
    for version in ("v3.2.5", "v3.0.3"):
        tables = ensure_tempo_tables()
        rt = trt.TempoRuntime(table_dir=tables, nz_max=NZ, version=version)
        assert rt.mixed is False
        assert rt.fast_float == trt.fast_float_selected(version)
        assert rt.snow_moments == ("mass" if rt.fast_float and corrected_snow_tables(tables) else "upstream")
        expected = (tempo_fast.kernel_source(trt.kernel_dir(version), rt.snow_moments) if rt.fast_float
                    else trt.plain_column_text(trt._KERNEL))
        assert rt.module.code == expected
        assert rt.blob.dtype == (cp.float32 if rt.fast_float else cp.float64)
