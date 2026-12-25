"""TEMPO's closed form at and above 0 C, and the hail particles it returns to graupel.

Breakages these prevent (3.0.20 cut, 21 Dec 2026), both in upstream TEMPO v3.2.5 and both in the default run of
the closed form until then:

* cloud water collected by snow, graupel or hail at or above 0 C became ice without its heat of fusion: at 3 C
  a layer whose snow collected 2.0 g/kg of cloud water came out of one 20 s call 0.7 K too cold;
* hail is split from graupel at the start of a call and joined again at the end, but its particles were
  returned only when the graupel number had not fallen in between.  A rounding-size loss dropped them, so the
  hail's mass was left on whatever graupel particles remained.

Layers are 1e7 m deep, so nothing falls from one to the next and each level is a case of its own.  "upstream"
(strict numerics) keeps both, so the checks discriminate.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.gpu

NZ, N = 40, 128


def _cases(seed=21):
    rng = np.random.default_rng(seed)
    u = lambda lo, hi: rng.uniform(lo, hi, (NZ, N))
    lu = lambda lo, hi: 10.0 ** u(lo, hi)
    t = u(262.0, 283.0)
    p = 1.0e5 * (t / 300.0) ** 5.2
    qvs = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    f = {"t": t, "p": p, "w": u(-1, 5), "dz": np.full((NZ, N), 1.0e7), "qv": qvs * u(0.95, 1.01),
         "qc": lu(-4, -2.5), "qr": lu(-6, -2.5), "qi": lu(-7, -4) * (t < 273.15), "qs": lu(-5, -2.3),
         "qg": lu(-5, -2)}
    f["nr"] = f["qr"] / (1000 * np.pi / 6 * lu(-3.7, -2.8) ** 3)
    f["ni"], f["nc"] = 1e4 * (t < 273.15), lu(7.5, 8.8)
    dens = u(200, 800)
    f["ng"] = f["qg"] / (dens * np.pi / 6 * lu(-3.3, -2.4) ** 3)
    f["qb"] = f["qg"] / dens * 1000.0
    f["nwfa"], f["nifa"] = np.full((NZ, N), 1e9), np.full((NZ, N), 1e6)
    return {k: v.reshape(NZ, N, 1) for k, v in f.items()}


def _wet_growth(seed=22):
    f = _cases(seed)
    rng = np.random.default_rng(seed)
    u = lambda lo, hi: rng.uniform(lo, hi, (NZ, N, 1))
    f["t"] = u(262.0, 271.0)
    f["p"] = 1.0e5 * (f["t"] / 300.0) ** 5.2
    f["qv"] = u(0.90, 0.99) * 0.622 * 611.2 * np.exp(21.8745584 * (f["t"] - 273.16) / (f["t"] - 7.66)) / f["p"]
    for name in ("qr", "nr", "qi", "ni", "qs"):
        f[name] = np.zeros((NZ, N, 1))
    f["qc"], f["qg"] = u(1e-3, 3e-3), 10.0 ** u(-3.0, -2.0)
    dens = u(300, 800)
    f["ng"], f["qb"] = f["qg"] / (dens * np.pi / 6 * u(2e-3, 5e-3) ** 3), f["qg"] / dens * 1000.0
    return f


def _step(monkeypatch, version, limiter, fast_float, hail, dt=20.0, cases=_cases):
    from woof import numerics
    from woof.core import tempo_runtime as trt
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.delenv("WOOF_TEMPO_MIXED_PRECISION", raising=False)
    monkeypatch.setenv("WOOF_TEMPO_FAST_FLOAT", "1" if fast_float else "0")
    if fast_float:                             # tests/conftest.py names strict numerics for the battery
        monkeypatch.setenv("GPUWM_NUMERICS", "fast")
        monkeypatch.setattr(numerics, "_mode", None)
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=NZ, version=version, hailaware=hail)
    if fast_float and not rt.fast_float:
        pytest.skip("fast binary32 column not selected in this process (strict numerics)")
    f0 = cases()
    f = {k: cp.ascontiguousarray(cp.asarray(f0[k], dtype=np.float32 if fast_float else np.float64))
         for k in trt.STATE_FIELDS}
    before = {k: cp.asnumpy(v)[:, :, 0].astype(np.float64) for k, v in f.items()}
    rt.step(f, dt, trt.TempoConfig(rain_snow_limiter=limiter, hailaware=hail))
    return before, {k: cp.asnumpy(v)[:, :, 0].astype(np.float64) for k, v in f.items()}


def _heat_residual(a, b):
    """K: what the temperature changed by beyond the latent heat of the mass that changed phase, with
    TEMPO's own coefficients (lvap at the start temperature, lfus = lsub - lvap below 0 C, lfus above)."""
    tc = a["t"] - 273.15
    lvap = 2.5e6 + (2106.0 - 4218.0) * tc
    lfus = np.where(tc < 0, 2.834e6 - lvap, 3.34e5)
    cpm = 1004.0 * (1.0 + 0.887 * a["qv"])
    ice = sum(b[k] - a[k] for k in ("qi", "qs", "qg"))
    return b["t"] - a["t"] + (lvap * (b["qv"] - a["qv"]) - lfus * ice) / cpm


@pytest.mark.parametrize("version,fast_float", [("v3.2.5", False), ("v3.2.5", True), ("v3.0.3", False)])
def test_collected_cloud_water_gives_its_fusion_heat_above_freezing(version, fast_float, monkeypatch):
    res = {}
    for limiter in ("upstream", "closed"):
        a, b = _step(monkeypatch, version, limiter, fast_float, hail=False)
        # levels where nothing evaporates or condenses to speak of, so the vapour term's own form is not judged
        warm = (a["t"] >= 273.16) & (np.abs(b["qv"] - a["qv"]) < 5e-5)
        assert warm.sum() > 200
        res[limiter] = _heat_residual(a, b)[warm]
        print("HEAT", version, limiter, "coldest %.3f K warmest %.3f K" % (res[limiter].min(), res[limiter].max()))
    assert res["upstream"].min() < -0.5
    assert np.abs(res["closed"]).max() < 0.03, float(np.abs(res["closed"]).max())


@pytest.mark.parametrize("fast_float", [False, True])
def test_hail_particles_come_back_with_the_hail_mass(fast_float, monkeypatch):
    """Graupel growing wet on cloud water below 0 C in air just short of ice saturation: no rain, no melting, so
    nothing but a sublimation of some 1e-4 takes particles.  Upstream lost up to all of the hail's."""
    left = {}
    for limiter in ("upstream", "closed"):
        a, b = _step(monkeypatch, "v3.2.5", limiter, fast_float, hail=True, cases=_wet_growth)
        held = (a["qg"] > 1e-3) & (b["qg"] >= a["qg"])
        assert held.sum() > 1000
        left[limiter] = (b["ng"] / a["ng"])[held]
        print("HAIL", limiter, "binary32" if fast_float else "binary64", "smallest share of the particles left %.4f," %
              left[limiter].min(), "levels under half", int((left[limiter] < 0.5).sum()), "of", int(held.sum()))
    assert (left["upstream"] < 0.5).sum() > 10
    assert left["closed"].min() > 0.9, float(left["closed"].min())
