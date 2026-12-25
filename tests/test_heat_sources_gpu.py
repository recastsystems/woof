"""The heat of buildings reaches the air whole on high ground (woof.core.heat_sources).

THE BREAKAGE THIS PREVENTS: with a building model (BEP, BEM) every column of the run, open land included, hands its heat
to the boundary layer as a source of potential temperature, which WOOF_PBL_LAND_HEAT did not correct: at 700 hPa the air
got 90% of it.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _N = cp.cuda.runtime.getDeviceCount()
except Exception:                                     # pragma: no cover
    _N = 0
if not _N:
    pytest.skip("no CUDA device", allow_module_level=True)

pytestmark = pytest.mark.gpu

from woof.core import heat_sources, pbl_budget  # noqa: E402
from test_pbl_budget_gpu import CP, arwen_door  # noqa: E402,F401

URBAN, LAND, WATER = 0, 2, -1                         # columns of the small state


def _city(pbl, urban, land, p_surf=70000.0):
    """One surface and boundary-layer step of a small state: a city, open land and water."""
    from datetime import datetime
    from test_physics_driver import _base_config
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import _prepare_atmosphere, initialize_physics
    cfg = _base_config(bl_pbl_physics=pbl, sf_sfclay_physics=2 if pbl == 2 else 1, sf_surface_physics=land,
                       sf_urban_physics=urban, p_surf=p_surf, mp_physics=8, dt=60.0)
    coord = make_vertical_coord(cfg.nz)
    state = init_moist_balanced(cfg, coord, make_base_state(coord, lambda z: 298.0 + 0.004 * np.asarray(z), p_surf=p_surf,
                                                            ztop=cfg.ztop),
                                lambda z: 0.006 * np.exp(-np.asarray(z, np.float64) / 2400.0))
    state.u[...], state.v[...] = cp.float32(6.0), cp.float32(0.5)
    shape = (cfg.ny, cfg.nx)
    mask, kind, warm = np.ones(shape), np.full(shape, 10, np.int32), np.full(shape, 279.0)
    kind[:, :2], kind[:, WATER], mask[:, WATER], warm[:, WATER] = 13, 17, 0.0, 276.0
    soil = np.stack([warm] * 4)
    driver = initialize_physics(state, cfg, landmask=mask, tsk=warm, soil_temperature=soil, soil_moisture=0.25, liquid_moisture=0.25,
                                ivgtyp=kind, isltyp=np.where(mask, 6, 14), vegfra=30.0, tmn=278.0, glw=310.0, swdown=700.0,
                                frc_urb2d=np.where(kind == 13, 0.6, 0.0), radiation_start_time=datetime(2024, 7, 1, 18),
                                radiation_latitude=np.full(shape, 40.0), radiation_longitude=np.full(shape, -100.0))
    driver.compute(state, cfg)
    air = _prepare_atmosphere(state)
    wide = lambda a: cp.asnumpy(a).astype(np.float64)
    # A flux through the ground brings heat at the ground's own pressure, wherever the mixing carries it afterwards.
    layer = wide(air["rho"]) * wide(air["dz"]) * (wide(air["p_interface"])[0] / 1.0e5) ** (2.0 / 7.0)
    source = wide(driver.urban.pbl_terms["b_t_bep"])[:cfg.nz]
    mu = wide(state.c1h)[:, None, None] * wide(state.total_mu())[None] + wide(state.c2h)[:, None, None]
    warmed = CP * (wide(driver.pbl_tendencies.rtheta) / mu * layer).sum(0)
    return wide(driver.fields["hfx"]), CP * (source * layer).sum(0), warmed, source


@pytest.mark.parametrize("pbl,urban,land", [(1, 2, 2), (8, 3, 4), (2, 2, 4)])
def test_the_air_gets_the_heat_a_run_with_buildings_gives_up(arwen_door, pbl, urban, land):
    hfx, entered, warmed, source = _city(pbl, urban, land)
    assert hfx[:, LAND].min() > 60.0 and hfx[:, URBAN].min() > 30.0
    assert entered[:, LAND] == pytest.approx(hfx[:, LAND], rel=2e-3)
    # What the boundary layer hands the dynamics, to the rounding of a 32-bit temperature over one step.
    assert warmed[:, LAND] == pytest.approx(entered[:, LAND], rel=5e-3, abs=2.0)

    arwen_door.setenv(pbl_budget.LAND_HEAT_ENV, "0")
    was_hfx, was_entered, was_warmed, was = _city(pbl, urban, land)
    assert was_hfx.tobytes() == hfx.tobytes()
    assert was_entered[:, LAND] == pytest.approx(0.903 * hfx[:, LAND], rel=2e-3)      # WRF
    assert (warmed - was_warmed)[:, LAND].min() > 5.0
    # Roofs, walls and streets: each level by its own pressure.
    lifted, heated = source[:, :, URBAN], np.abs(was[:, :, URBAN]) > 0.0
    assert heated.any(0).all() and (lifted[heated] / was[:, :, URBAN][heated]).min() > 1.10
    assert (lifted[heated] / was[:, :, URBAN][heated]).max() < 1.14
    # The surface layer forms the water's flux from potential temperature: nothing to correct.
    assert source[:, :, WATER].tobytes() == was[:, :, WATER].tobytes()


def test_open_ground_hands_over_the_fluxes_the_surface_ended_with(arwen_door):
    """The lake model and Noah-MP's sea ice write after the coupling: their columns kept the flux of before."""
    from types import SimpleNamespace
    plane = lambda *values: cp.asarray([values], cp.float32)
    column = lambda value: cp.full((3, 1, 4), value, cp.float32)
    arwen_door.setattr(pbl_budget, "_on", lambda env, cfg: True)
    cfg = SimpleNamespace(sf_urban_physics=2, bl_pbl_physics=1, sf_surface_physics=4, sf_lake_physics=1)
    assert heat_sources.buildings_apply(cfg)
    sources = {"b_t_bep": column(1.0e-3), "b_q_bep": column(1.0e-7)}
    fields = dict(frc_urb2d=plane(0.5, 0, 0, 0), hfx=plane(100, 100, 100, 100), qfx=plane(1e-4, 1e-4, 1e-4, 1e-4),
                  xland=plane(1, 1, 2, 2), lakemask=plane(0, 0, 1, 0))
    heat_sources.buildings(cfg, sources, fields, dict(pressure=column(7.0e4), p_interface=column(7.0e4), rho=column(0.9),
                                                      dz=column(50.0)))
    up, open_sea = (1.0e5 / 7.0e4) ** (2.0 / 7.0), 100.0 / (50.0 * 0.9 * CP)
    assert sources["b_t_bep"][0, 0].get() == pytest.approx([1.0e-3 * up, open_sea * up, open_sea * up, open_sea], rel=1e-5)
    assert sources["b_t_bep"][1:, 0, 0].get() == pytest.approx(1.0e-3 * up, rel=1e-5)
    assert sources["b_q_bep"][0, 0].get() == pytest.approx([1.0e-7] + [1.0e-4 / 45.0] * 3, rel=1e-5)


def test_an_outside_closure_gets_the_whole_heat_of_land(arwen_door):
    from types import SimpleNamespace
    plane = lambda *values: cp.asarray([values], cp.float32)
    fields = dict(hfx=plane(300, 300, 300), xland=plane(1, 2, 2), lakemask=plane(0, 1, 0), psfc=plane(7e4, 7e4, 7e4))
    cfg = lambda land, lake=0: SimpleNamespace(bl_pbl_physics=0, sf_surface_physics=land, sf_lake_physics=lake,
                                               physics_mode="correct")
    up = 300.0 * (1.0 / 0.7) ** (2.0 / 7.0)
    given = lambda *a: heat_sources.closure_heat_flux(cfg(*a), fields).get()[0]
    arwen_door.setattr(pbl_budget, "_on", lambda env, cfg: True)
    assert given(4) == pytest.approx([up, 300, 300], rel=1e-6) and given(3, 1) == pytest.approx([300, up, 300], rel=1e-6)
    assert given(3).tolist() == [300, 300, 300]                                         # RUC divides its own
    arwen_door.setattr(pbl_budget, "_on", lambda env, cfg: False)
    assert given(4).tolist() == [300, 300, 300]


def test_the_air_gets_the_heat_a_fire_gives_up(arwen_door):
    """sfire_atm.close_fire_budget: WRF's fire warms the air by the Exner function of what it gives up."""
    from test_sfire_restart_coupled_gpu import _coupled_state
    from woof.core.physics import _prepare_atmosphere

    def burn():
        state, cfg, driver = _coupled_state(cp)
        driver.compute(state, cfg)
        fire, air = driver.fire.data, _prepare_atmosphere(state)
        wide = lambda a: cp.asnumpy(a).astype(np.float64)
        mu = wide(state.c1h)[:, None, None] * wide(state.total_mu())[None] + wide(state.c2h)[:, None, None]
        pi = (wide(air["pressure"]) / 1.0e5) ** (2.0 / 7.0)
        top = wide(air["z_interface"])[-2] - wide(state.ht)
        given = (wide(fire["grnhfx"]) + wide(fire["canhfx"]))[1:-1, 1:-1] * (1.0 - np.exp(-top / cfg.fire_ext_grnd))[1:-1, 1:-1]
        got = CP * (wide(fire["rthfrten"]) / mu * wide(air["rho"]) * wide(air["dz"]) * pi).sum(0)[1:-1, 1:-1]
        return given, got, pi[0, 0, 0]

    given, got, pi = burn()
    burning = given > 100.0
    assert burning.any() and got[burning] == pytest.approx(given[burning], rel=2e-3)
    assert pi < 0.996                                         # else 2e-3 tells nothing


def test_strict_exact_and_other_runs_are_left_alone(arwen_door):
    from types import SimpleNamespace
    from woof import correct_mode
    settings = {mode: correct_mode.resolve(mode).settings for mode in ("correct", "exact")}
    cfg = lambda urban=2, pbl=1, mode="correct": SimpleNamespace(
        sf_urban_physics=urban, bl_pbl_physics=pbl, sf_surface_physics=2, **settings[mode])
    applies = heat_sources.buildings_apply
    assert all(applies(cfg(urban, pbl)) for urban in (2, 3) for pbl in (1, 2, 8))
    assert not applies(cfg(urban=1)) and not applies(cfg(urban=0)) and not applies(cfg(pbl=17)) and not applies(cfg(mode="exact"))
    arwen_door.setenv("GPUWM_WRF_EXACT", "1")
    assert not applies(cfg())
