"""The sea skin option (sst_skin = 1) under rain.

THE BREAKAGE THIS PREVENTS (23 December 2026): the scheme gave the skin no heat from rain, WRF neither.  Rain falls at the
air's wet-bulb temperature, several degrees below the sea; in a shower of 40 mm/h the skin stood 0.15 to 0.25 C too warm."""
import ctypes as ct
import shutil
import subprocess

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import kernels
from test_kf_closed_heat import _HOST, ROOT, _p


@pytest.fixture(scope="module")
def unit(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("needs a C++ compiler")
    work = tmp_path_factory.mktemp("skin")
    shim = (ROOT / "woof/verify/kfcup_host.cpp").read_text().split('#include "kfcup_module_source.cuh"', 1)[0]
    (work / "skin.cpp").write_text(shim + _HOST + kernels.module_source("sstskin") + (ROOT / "woof/core/kernels/sstskin_rain.cu").read_text())
    subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", str(work / "skin.cpp"), "-o",
                    str(work / "skin.so")], check=True)
    return ct.CDLL(str(work / "skin.so"))


one = lambda x: np.array([x], np.float32)


def _heat(unit, rain, *, sea=301.15, air=299.15, humid=0.80, frozen=0.0, convective=None, dt=60.0):
    """W/m2 the rain (mm/h) takes, the kernel's words."""
    es = 611.2 * np.exp(17.67 * (air - 273.15) / (air - 29.65))
    qv = humid * 0.622 * es / (1.0e5 - es)
    out = one(0.0)
    unit.sstskin_with_rain_heat(*map(_p, (one(2.0), one(0.0), one(sea), one(air), one(1.0e5), one(qv), one(rain * dt / 3600.0),
                                          one(frozen))), None if convective is None else _p(one(convective / 3600.0)), _p(out),
                                ct.c_float(dt), 1)
    return float(out[0])


def _by_hand(rain, sea=301.15, air=299.15, humid=0.80):
    """Rain at the air's wet-bulb temperature, warmed to the sea's: found by halving on the balance of a wet bulb."""
    es = lambda t: 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    sat = lambda t: 0.622 * es(t) / (1.0e5 - es(t))
    vapour = humid * 0.622 * es(air) / (1.0e5 - es(air))
    lo, hi = 250.0, air
    for _ in range(60):
        t = 0.5 * (lo + hi)
        lo, hi = (t, hi) if 1004.5 * (air - t) > 2.45e6 * (sat(t) - vapour) else (lo, t)
    return rain / 3600.0 * 4190.0 * (sea - t)


@pytest.mark.parametrize("case", [dict(), dict(air=297.0, humid=0.9), dict(sea=303.0, air=300.0, humid=0.7), dict(sea=285.0, air=282.0)])
def test_rain_arrives_at_the_wet_bulb(unit, case):
    got, want = _heat(unit, 10.0, **case), _by_hand(10.0, **case)
    print(case, round(got, 1), round(want, 1))
    assert got == pytest.approx(want, rel=0.01)
    assert _heat(unit, 10.0, dt=300.0, **case) == pytest.approx(got, rel=1e-5)
    assert _heat(unit, 0.0, convective=10.0, **case) == pytest.approx(got, rel=1e-5)
    assert _heat(unit, 0.0, **case) == 0.0


def test_snow_takes_its_heat_of_melting(unit):
    assert _heat(unit, 1.0, sea=275.0, air=272.0, frozen=1.0) == pytest.approx(3.34e5 / 3600.0, rel=1e-4)


def _skin(unit, rain, wind_stress=0.2, sst=301.15, hours=1.0, dt=60.0):
    """The skin after an hour of that rain, night, the fluxes of a shower."""
    names = dict(xland=2.0, glw=430.0, gsw=0.0, hfx=15.0, qfx=6e-5, tsk=sst, ust=wind_stress, emiss=0.98, sst=sst, dtw=0.0, sstsk=sst, tslb=sst)
    f = {k: one(v) for k, v in names.items()}
    for _ in range(int(hours * 3600 / dt)):
        given = dict(f, hfx=one(f["hfx"][0] + _heat(unit, rain, sea=float(f["tsk"][0]), dt=dt)))
        unit.sstskin_column(*map(_p, given.values()), ct.c_float(dt), ct.c_float(5.67051e-8), 0, 1)
    return float(f["sstsk"][0])


def test_the_skin_cools_in_heavy_rain(unit):
    cooler = {rain: _skin(unit, 0.0) - _skin(unit, rain) for rain in (5.0, 20.0, 40.0)}
    print({k: round(v, 3) for k, v in cooler.items()})
    assert 0.1 < cooler[40.0] < 0.4 and 0.0 < cooler[5.0] < cooler[20.0] < cooler[40.0]


@pytest.mark.gpu
@requires_gpu
def test_the_forecast_hands_the_rain_to_the_skin(monkeypatch):
    import cupy as cp
    from woof import numerics
    from test_physics_driver import _full_state
    skin = {}
    for mode, rain in (("fast", 0.0), ("fast", 0.5), ("strict", 0.0), ("strict", 0.5)):
        state, cfg, driver = _full_state(sst_skin=1, sf_surface_physics=0, bl_pbl_physics=0)
        monkeypatch.setattr(numerics, "_mode", mode)
        driver.fields["glw"][...] = cp.float32(400.0)
        driver.compute(state, cfg)
        driver.microphysics.rainncv[...] = cp.float32(rain)
        driver.compute(state, cfg)
        water = driver.fields["xland"] > 1.5
        skin[mode, rain] = float(driver.fields["sstsk"][water].mean())
    print(skin)
    assert skin["strict", 0.5] == skin["strict", 0.0]
    assert skin["fast", 0.0] - skin["fast", 0.5] > 0.02
