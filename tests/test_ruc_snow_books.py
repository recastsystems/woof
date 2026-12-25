"""The water RUC's snow loses is the water the soil, the runoff, the melt total and the air receive (ruc_tier.snow_books)."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

from woof.core import ruc_tier

FORMS = ("wrf_45", "wrf_461")
MELT = dict(air=278.0, vapour=0.004, sun=500.0, sky=300.0, exchange=0.012, soil=(272.5, 274.0))


@pytest.fixture
def fast(monkeypatch):
    """A fast-numerics process outside the doors; a call sets the books."""
    monkeypatch.setattr("woof.core.regional_speed._mode_now", lambda: "fast")
    monkeypatch.setattr("woof.core.regional_speed.wrf_exact_requested", lambda: False)
    monkeypatch.setenv(ruc_tier.CANOPY_DRIP_ENV, "1")
    monkeypatch.setenv(ruc_tier.SOIL_BOOKS_ENV, "1")
    monkeypatch.setenv(ruc_tier.HEAT_BOOKS_ENV, "0")         # the pace of a melt that is paid for: test_ruc_heat_books
    return lambda on: monkeypatch.setenv(ruc_tier.SNOW_BOOKS_ENV, "1" if on else "0")


def column(form, *, snow, steps, air, vapour, sun, sky, exchange, soil, green=40.0, water=0.25, dt=12.0):
    """Changes of one grass column on clay loam over ``steps`` calls of the shipped RUC, mm."""
    import cupy as cp
    import ruc_fused_fixture as fixture
    from woof.core.ruc_runtime import ruc_cold_start, ruc_lsm_step
    from woof.core.surface_forcing import SurfacePrecipitationForcing

    _state, _cfg, driver, atmosphere, _cold = fixture.build(8, 8, 40, 9, "warm", 3)
    f = driver.fields
    profile = np.linspace(*soil, 9).astype(np.float32)
    atmosphere["temperature"][0][...] = air
    atmosphere["qv"][0][...] = vapour
    for name, value in dict(ivgtyp=10, isltyp=6, xland=1, vegfra=green, smois=water, tsk=profile[0], tmn=profile[-1],
                            canwat=0.0).items():
        f[name][...] = value
    f["tslb"][...] = cp.asarray(profile)[:, None, None]
    ruc_cold_start(f, params=driver.ruc_params)
    for name, value in dict(snow=snow, snowh=snow / 200.0, snowc=1.0, soilt1=profile[0]).items():
        f[name][...] = value
    level = np.asarray(driver.ruc_params.zs, float)
    thickness = np.diff(np.r_[0.0, 0.5 * (level[1:] + level[:-1]), level[-1]])

    def one(name):
        return float(f[name][4, 4])

    def store():
        ground = 1000.0 * float((cp.asnumpy(f["smois"][:, 4, 4]).astype(float) * thickness).sum())
        return dict(soil=ground, snow=one("snow"), canopy=one("canwat"), melt=one("acsnom"), surface=one("sfcrunoff"),
                    base=one("udrunoff"))

    before, vapour_out = store(), 0.0
    air_heat = 1004.5 * (1.0 + 0.8 * vapour)
    density = atmosphere["rho"][0]
    for step in range(1, steps + 1):
        for name, value in dict(rainbl=0, surface_rainncv=0, surface_snowncv=0, surface_graupelncv=0, sr=0, swdown=sun,
                                glw=sky, chs=exchange, chs2=1.3 * exchange, cqs2=1.3 * exchange, cpm=air_heat).items():
            f[name][...] = value
        f["gsw"][...] = sun * (1.0 - f["albedo"])
        f["flhc"][...] = air_heat * exchange * density
        f["flqc"][...] = exchange * density * f["mavail"]
        ruc_lsm_step(f, atmosphere, params=driver.ruc_params, precipitation=SurfacePrecipitationForcing.from_fields(f),
                     dt=dt, itimestep=step, mosaic_lu=0, mosaic_soil=0, flag_sm_adj=0, spp_lsm=0, ruc_soilprop="wrf_45",
                     ruc_snow=form, ruc_2m_diagnostic="log_profile", ruc_qvg_cold_start="air", ruc_irrigation="wrf_461")
        vapour_out += one("qfx") * dt
    after = store()
    change = {name: after[name] - before[name] for name in before}
    change["air"] = vapour_out
    change["left over"] = sum(change[name] for name in ("soil", "snow", "canopy", "surface", "base", "air"))
    return change


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("form", FORMS)
def test_melt_of_patchy_snow_reaches_the_ground(fast, form):
    """5 mm of snow that covers a sixth of the cell on a sunny 5 C day.  WRF's words take what melts from the whole
    cell and give the soil a sixth of it."""
    fast(True)
    closed = column(form, snow=5.0, steps=300, **MELT)
    fast(False)
    wrf = column(form, snow=5.0, steps=300, **MELT)
    lost = -closed["snow"]
    assert lost > 0.05, closed
    assert abs(closed["left over"]) < 0.04 * lost + 0.002, closed
    assert closed["melt"] == pytest.approx(lost, rel=0.1), closed          # the pack also gains a little frost
    assert closed["soil"] + closed["surface"] + closed["air"] > 0.9 * lost, closed
    assert wrf["left over"] < -0.6 * -wrf["snow"], wrf
    assert closed["snow"] == pytest.approx(wrf["snow"], rel=0.1)       # the pace of the melt is the form's


COLD = dict(vapour=0.0005, sun=400.0, sky=230.0, exchange=0.02, soil=(266.0, 272.0), air=267.0)
FROST = dict(vapour=0.0036, sun=0.0, sky=300.0, exchange=0.02, soil=(262.0, 268.0), air=270.0)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("form,snow,weather", [
    ("wrf_45", 40.0, COLD), ("wrf_461", 40.0, COLD), ("wrf_45", 3.0, COLD), ("wrf_461", 3.0, COLD), ("wrf_45", 40.0, FROST),
    ("wrf_461", 40.0, FROST)])
def test_the_pack_loses_and_gains_the_vapour_the_air_gives_and_takes(fast, form, snow, weather):
    """Cold snow among plants.  WRF's words take the vapour of the whole cell's snow from the pack and give the air the
    share the plants leave free."""
    fast(True)
    closed = column(form, snow=snow, steps=100, **weather)
    fast(False)
    wrf = column(form, snow=snow, steps=100, **weather)
    moved = abs(closed["air"])
    assert moved > 0.015, closed
    assert abs(closed["left over"]) < 0.06 * moved + 0.003, closed          # 0.003: the soil water's binary32
    assert abs(wrf["left over"]) > 0.3 * moved, wrf


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("water", [0.25, 0.12])
def test_the_soil_takes_dew_once(fast, monkeypatch, water):
    """A humid clear night over thin grass.  WRF's words give the bare part of the ground its dew twice, less what its
    resistance to evaporation, which is not in the flux from the air, holds back on dry ground."""
    fast(True)
    night = dict(snow=0.0, steps=300, air=291.0, vapour=0.0128, sun=0.0, sky=300.0, exchange=0.02, soil=(286.0, 285.0),
                 green=10.0, water=water)
    closed = column("wrf_45", **night)
    monkeypatch.setenv(ruc_tier.SOIL_BOOKS_ENV, "0")
    wrf = column("wrf_45", **night)
    dew = -closed["air"]
    assert dew > 0.1, closed
    assert abs(closed["left over"]) < 0.03 * dew + 0.01, closed
    assert wrf["left over"] > 0.25 * -wrf["air"], wrf


@pytest.mark.parametrize("name", [ruc_tier.SNOW_BOOKS_ENV, ruc_tier.SOIL_BOOKS_ENV])
def test_the_books_are_a_fast_door_default_only(monkeypatch, name):
    """Strict, WRF-exact, the adjoint's tape, a process outside the doors and the snow closure compile no line of them."""
    from woof.core import regional_speed

    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(regional_speed.FAST_DEFAULTS_ENV, raising=False)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    plain = ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False)
    assert name not in plain
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    assert (name, 1) in ruc_tier.ruc_module_defines(9)
    with ruc_tier.ruc_snow_closure_scope(True):
        assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    assert (name, 1) not in ruc_tier.ruc_module_defines(9)
    assert name in regional_speed.FIXES_ON_BY_DEFAULT_ENVS
