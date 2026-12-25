"""The heat and water that cross the ground reach the column (woof.core.pbl_budget).

THE BREAKAGE THIS PREVENTS: a run with Noah or Noah-MP land and a boundary layer that diffuses potential temperature
warmed its columns by pi_s*HFX, 14% short at 600 hPa, and one with YSU or Shin-Hong lost 0.8% to 3% of its
evaporation in the coupling.  The driver runs its own radiation-free step on small columns; the budget is taken from
the tendencies it hands the dynamics, not from the scheme's own output.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]

from woof.core import pbl_budget  # noqa: E402

CP = 1004.5


@pytest.fixture
def arwen_door(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for name in (*pbl_budget.ENVS, "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    return monkeypatch


def _budget(pbl: int, p_surf: float, **overrides):
    """(land cells, HFX, QFX, column heat W/m2 of theta, column water kg/m2/s) of one driver step."""
    from test_physics_driver import _full_state
    from woof.core.physics import _prepare_atmosphere
    state, cfg, driver = _full_state(bl_pbl_physics=pbl, p_surf=p_surf, mp_physics=6, dt=60.0, **overrides)
    driver.compute(state, cfg)                        # the surface layer's cold start
    state.elapsed_seconds = float(cfg.dt)
    driver.compute(state, cfg)
    f, pbl_rates = driver.fields, driver.pbl_tendencies
    wide = lambda a: cp.asnumpy(a).astype(np.float64)
    dnw = np.abs(wide(state.dnw))[:, None, None] / 9.81
    p8w = wide(_prepare_atmosphere(state)["p_interface"])
    dry = (wide(state.c1h)[:, None, None] * wide(state.total_mu())[None] + wide(state.c2h)[:, None, None]) * dnw
    moist_over_dry = (p8w[:-1] - p8w[1:]) / 9.81 / dry
    heat = CP * (wide(pbl_rates.rtheta) * moist_over_dry * dnw).sum(0)
    water = sum((wide(r) * dnw).sum(0) for r in (pbl_rates.rqv, pbl_rates.rqc, pbl_rates.rqi) if r is not None)
    return wide(f["xland"]) < 1.5, wide(f["hfx"]), wide(f["qfx"]), heat, water, (p8w[0] / 1.0e5) ** (2.0 / 7.0)


# A tendency is a difference of two float32 values over dt: half a unit of 300 K in a 500 kg/m2 layer over 60 s is
# 0.13 W/m2, and of 10 g/kg 4e-9 kg/m2/s.
@pytest.mark.parametrize("pbl", [1, 11])
@pytest.mark.parametrize("p_surf", [80000.0, 60000.0])
def test_the_column_warms_by_the_land_heat_flux(arwen_door, pbl, p_surf):
    land, hfx, _, heat, _, pi_s = _budget(pbl, p_surf)
    assert land.any() and (~land).any() and (hfx[land] > 150.0).all()
    # Potential temperature's flux times pi_s is the energy that enters at the ground.
    assert (heat * pi_s)[land] == pytest.approx(hfx[land], rel=2e-3, abs=0.5)
    # The surface layer forms its water flux from potential temperature: nothing to correct.
    assert heat[~land] == pytest.approx(hfx[~land], rel=2e-3, abs=0.5)

    arwen_door.setenv(pbl_budget.LAND_HEAT_ENV, "0")
    land, hfx, _, heat, _, pi_s = _budget(pbl, p_surf)
    assert heat[land] == pytest.approx(hfx[land], rel=2e-3, abs=0.5)   # WRF: the energy arrives times pi_s
    assert (hfx - heat * pi_s)[land].min() > 9.0


@pytest.mark.parametrize("pbl,land,power", [(1, 2, (1, 0, 1)), (1, 3, (0, 0, 1)), (12, 3, (-1, 0, 0))])
def test_a_lake_column_s_heat_is_raised_beside_any_land_scheme(arwen_door, pbl, land, power):
    """THE BREAKAGE THIS PREVENTS: a lake's 300 W/m2 reached the air at 700 hPa as 271, the lake model being left out.
    Under a scheme that takes energy (GBM) the lake's flux is right as it is, and RUC's land flux is lowered."""
    from types import SimpleNamespace
    cfg = lambda **keys: SimpleNamespace(bl_pbl_physics=pbl, sf_surface_physics=land, correct_mode="correct", **keys)
    plane = lambda *values: cp.asarray([values], cp.float32)
    hfx, xland, lake = plane(300, 300, 300), plane(1, 2, 2), plane(0, 0, 1)      # land, sea, lake
    applies = pbl_budget.land_heat_applies
    arwen_door.setattr(pbl_budget, "_on", lambda env, cfg: True)
    assert applies(cfg(sf_lake_physics=1)) and applies(cfg(sf_lake_physics=0)) == (power[0] != 0)
    expect = [[300.0 * (1.0e5 / 7.0e4) ** (2.0 / 7.0 * p) for p in power]]
    out = pbl_budget.land_heat_flux(cfg(sf_lake_physics=1), hfx, xland, lake, plane(7e4, 7e4, 7e4), cp.empty_like(hfx))
    assert out.get() == pytest.approx(np.array(expect), rel=1e-6)
    # Without the lake model the surface layer wrote the lake's flux, as it did for water above SEA_TOP: potential
    # temperature's, which a scheme that takes energy needs times pi_s.
    inland = -1 if pbl == 12 else 0
    expect_dry = [[300.0 * (1.0e5 / 7.0e4) ** (2.0 / 7.0 * p) for p in (power[0], 0, inland)]]
    out = pbl_budget.land_heat_flux(cfg(), hfx, xland, lake, plane(7e4, 7e4, 7e4), cp.empty_like(hfx), ht=plane(60, 40, 0))
    assert out.get() == pytest.approx(np.array(expect_dry), rel=1e-6)
    out = pbl_budget.land_heat_flux(cfg(), hfx, xland, 0 * lake, plane(7e4, 7e4, 7e4), cp.empty_like(hfx), ht=plane(60, 40, 60))
    assert out.get() == pytest.approx(np.array(expect_dry), rel=1e-6)
    # Two members' rows over one member's masks (woof.ensemble.batch_physics).
    two = cp.concatenate([hfx, hfx])
    out = pbl_budget.land_heat_flux(cfg(sf_lake_physics=1), two, xland, lake, cp.full_like(two, 7e4), cp.empty_like(two))
    assert out.get() == pytest.approx(np.array(expect * 2), rel=1e-6)


@pytest.mark.parametrize("pbl", [1, 8, 11, 12, 901])
def test_the_column_gains_the_water_that_evaporated(arwen_door, pbl):
    _, _, qfx, _, water, _ = _budget(pbl, 60000.0)
    assert (np.abs(qfx) > 1.0e-5).all()
    assert water == pytest.approx(qfx, rel=1e-3, abs=3e-8)

    arwen_door.setenv(pbl_budget.COLUMN_WATER_ENV, "0")
    _, _, qfx, _, water, _ = _budget(pbl, 60000.0)
    assert (np.abs(water - qfx) / np.abs(qfx)).max() > 4e-3            # WRF's coupling


@pytest.mark.parametrize("pbl", [7, 16])
def test_mixing_carries_the_density_of_the_air(arwen_door, pbl):
    """ACM2 and EEPS conserved sum(dz*c): the column gained or lost water by the density change across the mixed layer."""
    _, _, qfx, _, water, _ = _budget(pbl, 100000.0)
    assert water == pytest.approx(qfx, rel=2e-3, abs=6e-8)
    arwen_door.setenv(pbl_budget.AIR_DENSITY_ENV, "0")
    _, _, qfx, _, water, _ = _budget(pbl, 100000.0)
    assert (np.abs(water - qfx) / np.abs(qfx)).max() > 1e-2            # WRF's mixing


@pytest.mark.parametrize("first_layer,mixed,made", [(30.0, 200.0, 20.0), (60.0, 300.0, 40.0)])
def test_boulac_counter_gradient_flux_leaves_the_lowest_layer(first_layer, mixed, made):
    """A morning mixed layer under 4 K/km and 200 W/m2 from the ground: the column gains what the ground gives it."""
    from woof.core.boulac import launch_boulac
    dz = np.repeat(np.minimum(first_layer * 1.12 ** np.arange(30), 500.0)[:, None, None], 4, 2)
    z = np.cumsum(dz, 0) - 0.5 * dz
    theta = 300.0 + np.maximum(z - mixed, 0.0) * 0.004 + np.maximum(30.0 - z, 0.0) * 0.02
    rho, card = 1.15 * np.exp(-z / 9000.0), lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32)
    zero, hfx = np.zeros_like(z), np.full((1, 4), 200.0)
    heat = {}
    for closed in (False, True):
        out = launch_boulac(
            {"dz": card(dz), "u": card(5.0 + zero), "v": card(zero), "th": card(theta), "rho": card(rho),
             "qv": card(0.008 * np.exp(-z / 2000.0)), "qc": card(zero)},
            {"hfx": card(hfx), "qfx": card(1.0e-4 + 0.0 * hfx), "ust": card(0.4 + 0.0 * hfx)},
            card(np.where(z < mixed, 0.5, 1.0e-4)), dt=60.0, cp_air=CP, g=9.81, column_heat=closed)
        heat[closed] = CP * (out["rthblten"].get().astype(np.float64) * rho * dz).sum(0)
    # The top level is held, so a little heat diffuses in through it (0.3 W/m2 here).
    assert heat[True] == pytest.approx(hfx, abs=1.0)
    assert (heat[False] - hfx).min() > made                             # WRF: heat made at the ground


@pytest.mark.parametrize("p_surf,jet", [(100000.0, 0.0), (100000.0, 10.0), (80000.0, 8.0), (80000.0, 10.0)])
def test_sase_slows_the_wind_by_the_stress_at_the_ground(arwen_door, p_surf, jet):
    """THE BREAKAGE THIS PREVENTS: SASE (suite wsm6-sase-revised-mm5-noah-closure-supplied-v1) mixed the wind with the depth
    of the layers and no density, so a night column under a low jet at 800 hPa lost 0.198 N/m2 where the ground took 0.221."""
    from test_physics_driver import _full_state
    from woof.core.physics import _prepare_atmosphere
    wide = lambda a: cp.asnumpy(a).astype(np.float64)
    def lost_over_taken():
        state, cfg, driver = _full_state(bl_pbl_physics=900, km_opt=0, p_surf=p_surf, mp_physics=6, dt=60.0, nz=48, nx=6, ny=6, ztop=16000.0)
        z = wide(state.height_half()).reshape(48, -1).mean(1)
        wind = 8.0 * np.minimum(1.0, z / 400.0) ** 0.15 + jet * np.exp(-((z - 400.0) / 200.0) ** 2)
        state.u[...] = cp.asarray(wind, cp.float32)[:, None, None]
        state.v[...] = 0.0
        energy = 0.2 * np.exp(-z / 200.0) if jet == 10.0 else 1.2 * np.sqrt(np.clip(1.0 - z / 1500.0, 0.0, 1.0))
        state.e_sgs[...] = cp.asarray(energy + 1e-3, cp.float32)[:, None, None]
        driver.compute(state, cfg)                    # the surface layer's cold start
        state.elapsed_seconds = float(cfg.dt)
        driver.compute(state, cfg)
        f, air, col = driver.fields, _prepare_atmosphere(state), (3, 2)
        mass = np.abs(wide(state.dnw)) / 9.81
        rate = wide(driver.pbl_tendencies.ru)[(slice(None), *col)]
        moist = wide(air["rho"] * air["dz"])[(slice(None), *col)]
        dry = (wide(state.c1h) * wide(state.total_mu())[col] + wide(state.c2h)) * mass
        t1, qv1, psfc = (wide(air[name])[(0, *col)] for name in ("temperature", "qv", "p_interface"))
        new = wide(state.u)[(0, *col)] + 60.0 * rate[0] * mass[0] / dry[0]
        ust, wspd = wide(f["ust"])[col], wide(f["wspd"])[col]
        taken = psfc / (287.0 * t1 * (1.0 + 0.608 * qv1)) * ust ** 2 * wide(state.u)[(0, *col)] / wspd ** 2 * new
        return -(rate * mass * moist / dry).sum() / taken
    assert lost_over_taken() == pytest.approx(1.0, abs=5e-3)
    arwen_door.setenv(pbl_budget.AIR_DENSITY_ENV, "0")
    assert abs(lost_over_taken() - 1.0) > 0.02


def test_evaporation_feeds_the_subgrid_energy_at_the_ground(arwen_door):
    """THE BREAKAGE THIS PREVENTS: the prognostic subgrid energy (km_opt = 2, the LES set-ups and suite
    wsm6-pbl-off-mm5-noah-tke-1-5-order-v1) made its buoyancy at the ground from the heat flux alone: over a warm sea
    half of the flux of virtual temperature was missing."""
    from test_physics_driver import _full_state
    from woof.core.dycore import launch_wrf_tke_km
    from woof.core.physics import _prepare_atmosphere
    state, cfg, driver = _full_state(bl_pbl_physics=0, km_opt=2, diff_opt=2, isfflx=1, mix_isotropic=1, mp_physics=6,
                                     dt=1.0, dx=100.0, dy=100.0, nz=40, nx=6, ny=6)
    driver.compute(state, cfg)
    state.tke[...] = 0.5
    f, shape = driver.fields, state.thp.shape
    f["qfx"][...] = 6.0e-5
    def source():
        rate = state.scratch(shape, "smag_rtke")
        rate[...] = 0.0
        launch_wrf_tke_km(state, cfg, *(state.scratch(shape, name) for name in ("smag_km", "smag_kh")), time_t=False)
        return cp.asnumpy(rate).astype(np.float64)
    wet = source()
    vapour = f["qfx"].copy()
    f["qfx"][...] = 0.0
    part = wet - source()
    f["qfx"][...] = vapour
    column = (cp.asnumpy(state.c1h)[0] * cp.asnumpy(state.total_mu()) + cp.asnumpy(state.c2h)[0]).astype(np.float64)
    rho = cp.asnumpy(_prepare_atmosphere(state)["rho"])[0]
    # Half of the lowest layer's buoyancy is the ground's: g/theta * 0.61*theta*QFX/rho.
    np.testing.assert_allclose(part[0], 0.5 * column * 9.81 * 0.61 * 6.0e-5 / rho, rtol=2e-3)
    assert not part[1:].any()
    arwen_door.setenv(pbl_budget.TKE_VAPOUR_ENV, "0")
    kept = source()
    np.testing.assert_allclose(wet[0] - kept[0], part[0], rtol=1e-6)


def test_strict_exact_and_untouched_schemes_keep_wrf(arwen_door):
    from types import SimpleNamespace
    from woof import correct_mode
    correct, exact = correct_mode.resolve("correct").settings, correct_mode.resolve("exact").settings
    cfg = lambda pbl=1, land=2, keys=correct: SimpleNamespace(bl_pbl_physics=pbl, sf_surface_physics=land, **keys)
    assert pbl_budget.land_heat_applies(cfg()) and pbl_budget.column_water_applies(cfg())
    assert not pbl_budget.land_heat_applies(cfg(keys=exact)) and not pbl_budget.column_water_applies(cfg(keys=exact))
    assert not pbl_budget.land_heat_applies(cfg(land=3))             # RUC divides by pi_s itself
    # GBM diffuses temperature: beside Noah it takes the land's flux as it is, and the sea's; only high water changes.
    assert pbl_budget.land_heat_applies(cfg(pbl=12)) and not pbl_budget.land_heat_applies(cfg(pbl=12, keys=exact))
    plane = lambda *v: cp.asarray([v], cp.float32)
    hfx = plane(300, 300, 300)
    out = pbl_budget.land_heat_flux(cfg(pbl=12), hfx, plane(1, 2, 2), plane(0, 0, 0), plane(7e4, 1e5, 7e4), cp.empty_like(hfx),
                                    ht=plane(3000, 0, 3000)).get()[0]
    assert out[0] == out[1] == 300.0 and out[2] == pytest.approx(300.0 * 0.7 ** (2.0 / 7.0), rel=1e-6)
    assert not pbl_budget.column_water_applies(cfg(pbl=5))           # MYNN's wrapper closes on dry mass
    assert pbl_budget.boulac_heat_applies(cfg(pbl=8)) and not pbl_budget.boulac_heat_applies(cfg())
    assert not pbl_budget.boulac_heat_applies(cfg(pbl=8, keys=exact))
    assert pbl_budget.air_density_applies(cfg(pbl=16)) and pbl_budget.column_water_applies(cfg(pbl=7))
    assert not pbl_budget.air_density_applies(cfg()) and not pbl_budget.air_density_applies(cfg(pbl=16, keys=exact))
    arwen_door.delenv("WOOF_FAST_DEFAULTS")
    assert not pbl_budget.land_heat_applies(cfg()) and not pbl_budget.column_water_applies(cfg())
    arwen_door.setenv("WOOF_FAST_DEFAULTS", "1")
    arwen_door.setenv("GPUWM_WRF_EXACT", "1")
    assert not pbl_budget.land_heat_applies(cfg()) and not pbl_budget.column_water_applies(cfg())
    arwen_door.setenv(pbl_budget.LAND_HEAT_ENV, "1")
    with pytest.raises(ValueError, match="refused under strict numerics"):
        pbl_budget.land_heat_applies(cfg())
