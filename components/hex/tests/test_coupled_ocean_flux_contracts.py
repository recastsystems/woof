# SPDX-License-Identifier: Apache-2.0
"""Comprehensive contracts for woof hex coupled ocean:
1. Per-flux sign, unit, and factor tests across gfs_v17, WOOF-ArWen Noah-MP, and MPAS native physics routes.
2. Cell ownership: land, inland lakes (Great Slave, Balkhash, Caspian), fractional coasts, unmapped sea cells.
3. Conservation gate: diurnal zero-crossing passes; injected heat or freshwater loss raises FloatingPointError.
4. Door guard: missing package, missing files, bad grid/init hash, non-dividing dt, missing pool keys, zero sea cells.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import ocean_coupled as OC
from woof.hex.mpasphys import ocean_coupled_v842 as OC_MPAS


def _gfs_pool(n: int = 5):
    """5-cell synthetic GFS v17 pool:
    0: pure open sea (daytime, positive wind, ocean current present, evaporation + precip)
    1: partial sea ice (cover=0.6, open leads=0.4)
    2: fractional coastal sea (landfrac=0.3 -> ocean_frac=0.7)
    3: inland lake / land (owned=False)
    4: pure sea with negative/westward wind & nighttime cooling
    """
    return {
        "reference_sea_surface_temperature": np.array([295.0, 272.0, 290.0, 275.0, 285.0], dtype=np.float64),
        "sea_surface_temperature": np.array([295.5, 272.0, 290.4, 275.0, 284.8], dtype=np.float64),
        "surface_skin_temperature_over_water": np.array([295.5, 272.0, 290.4, 275.0, 284.8], dtype=np.float64),
        "surface_skin_temperature_after_iteration_over_water": np.array([295.5, 272.0, 290.4, 275.0, 284.8], dtype=np.float64),
        "sea_ice_area_fraction_of_sea_area_fraction": np.array([0.0, 0.6, 0.0, 0.0, 0.0], dtype=np.float64),
        "sea_ice_thickness": np.array([0.0, 1.5, 0.0, 0.0, 0.0], dtype=np.float64),
        "surface_skin_temperature_over_ice": np.array([271.35, 255.0, 271.35, 271.35, 271.35], dtype=np.float64),
        "air_temperature_at_surface_adjacent_layer": np.array([294.0, 260.0, 289.0, 270.0, 284.0], dtype=np.float64),
        "air_pressure_at_surface_adjacent_layer": np.array([101300.0, 100500.0, 101000.0, 99000.0, 101200.0], dtype=np.float64),
        "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer": np.array([0.014, 0.002, 0.010, 0.005, 0.008], dtype=np.float64),
        "x_wind_at_surface_adjacent_layer": np.array([10.0, 6.0, 8.0, 5.0, -7.0], dtype=np.float64),
        "y_wind_at_surface_adjacent_layer": np.array([4.0, -3.0, -6.0, 2.0, 5.0], dtype=np.float64),
        "x_ocean_current": np.array([1.0, 0.0, 0.5, 0.0, -0.5], dtype=np.float64),
        "y_ocean_current": np.array([0.5, 0.0, -0.5, 0.0, 0.2], dtype=np.float64),
        "kinematic_surface_upward_sensible_heat_flux_over_water": np.array([0.03, 0.08, 0.02, 0.50, 0.04], dtype=np.float64),
        "kinematic_surface_upward_latent_heat_flux_over_water": np.array([4.0e-5, 2.0e-5, 3.0e-5, 1.0e-3, 5.0e-5], dtype=np.float64),
        "surface_wind_stress_over_water": np.array([0.16, 0.09, 0.12, 0.99, 0.10], dtype=np.float64),
        "surface_longwave_emissivity_over_water": np.array([0.97, 0.97, 0.97, 0.97, 0.97], dtype=np.float64),
        "surface_downwelling_longwave_flux": np.array([380.0, 220.0, 350.0, 300.0, 310.0], dtype=np.float64),
        "surface_downwelling_shortwave_flux": np.array([600.0, 150.0, 450.0, 500.0, 0.0], dtype=np.float64),
        "surface_net_downwelling_shortwave_flux": np.array([564.0, 60.0, 420.0, 400.0, 0.0], dtype=np.float64),
        "kinematic_surface_upward_sensible_heat_flux_over_ice": np.array([0.0, -0.02, 0.0, 0.0, 0.0], dtype=np.float64),
        "kinematic_surface_upward_latent_heat_flux_over_ice": np.array([0.0, 1.0e-6, 0.0, 0.0, 0.0], dtype=np.float64),
        "surface_wind_stress_over_ice": np.array([0.0, 0.15, 0.0, 0.0, 0.0], dtype=np.float64),
        "precipitation_type": np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# Item 1: Dedicated per-flux contracts (gfs_v17 route)
# ---------------------------------------------------------------------------
def test_gfs_v17_shortwave_flux_sign_and_lead_albedo():
    gf = _gfs_pool()
    owned = np.array([True, True, True, False, True])
    ofrac = np.array([1.0, 1.0, 0.7, 0.0, 1.0])
    rain = np.array([0.3, 0.1, 0.2, 5.0, 0.0])
    dt = 300.0
    out = OC.extract_gfs_v17_step_fluxes(gf, dt, rain, owned, np, ocean_frac=ofrac)
    # Cell 0: open water -> nsw * dt > 0
    assert out["acc_q_sw"][0] == pytest.approx(564.0 * dt, rel=1e-12)
    # Cell 1: iced (0.6) -> open_frac=0.4, lead SW = dsw * (1 - WATER_ALBEDO)
    assert out["acc_q_sw"][1] == pytest.approx(0.4 * 150.0 * (1.0 - OC.WATER_ALBEDO) * dt, rel=1e-12)
    # Cell 2: fractional coast (0.7)
    assert out["acc_q_sw"][2] == pytest.approx(0.7 * 420.0 * dt, rel=1e-12)
    # Cell 3: unowned land/lake -> strictly 0
    assert out["acc_q_sw"][3] == 0.0
    # Cell 4: nighttime -> 0
    assert out["acc_q_sw"][4] == 0.0


def test_gfs_v17_nonsolar_heat_flux_emissivity_sh_lh_signs():
    gf = _gfs_pool()
    owned = np.array([True, True, True, False, True])
    ofrac = np.array([1.0, 1.0, 0.7, 0.0, 1.0])
    rain = np.zeros(5)
    dt = 300.0
    out = OC.extract_gfs_v17_step_fluxes(gf, dt, rain, owned, np, ocean_frac=ofrac)

    # Hand-compute cell 0: lw_net = semis * (dlw - sigma * T^4), q_ns = lw_net - sh - lh
    rho0 = 101300.0 / (OC.CON_RD * 294.0 * (1.0 + OC.CON_FVIRT * 0.014))
    sh0 = rho0 * OC.CON_CP * 0.03
    lh0 = OC.CON_HVAP * rho0 * 4.0e-5
    lw0 = 0.97 * (380.0 - OC.SIGMA * (295.5 ** 4))
    want0 = (lw0 - sh0 - lh0) * dt
    assert out["acc_q_ns"][0] == pytest.approx(want0, rel=1e-12)
    # Specifically verify reflected LW (1 - semis)*dlw = 11.4 W/m2 is NOT leaked into ocean
    wrong_no_emis_dlw = (380.0 - 0.97 * OC.SIGMA * (295.5 ** 4) - sh0 - lh0) * dt
    assert abs(out["acc_q_ns"][0] - wrong_no_emis_dlw) > 3000.0
    # Cell 3 unowned -> strictly 0
    assert out["acc_q_ns"][3] == 0.0


def test_the_sea_gets_the_runoff_over_the_ground_and_through_the_soil():
    """0.7.14 took the first flux of the GFS physics it found and left out the water that drains from the soil."""
    fluxes = {"surface_runoff_flux": np.array([1.0e-4, 0.0, -1.0e-9]), "subsurface_runoff_flux": np.array([2.0e-4, 5.0e-5, 0.0])}
    np.testing.assert_allclose(OC._raw_runoff_increment_gfs(None, fluxes, 120.0, np), [0.036, 0.006, 0.0], atol=1e-15)


def test_water_that_the_soil_draws_up_is_not_sent_to_the_sea_twice():
    """RUC's drainage total falls and rises again; the increments of the total sent it to the sea both times."""
    from types import SimpleNamespace

    service = SimpleNamespace(owned={OC.PREFIX + "runoff_prev": np.zeros(2)})
    sent = np.zeros(2)
    for drained in (1.0, 0.8, 1.0, 1.3, 1.25):
        sent += OC._raw_runoff_increment_noahmp(service, {"sfcrunoff": np.array([0.5, 0.0]), "udrunoff": np.array([drained, -drained])}, np)
    np.testing.assert_allclose(sent, [1.8, 0.0], atol=1e-12)
    assert OC_MPAS.runoff_above_highest is OC.runoff_above_highest


def test_gfs_v17_freshwater_precip_minus_evap_and_runoff():
    gf = _gfs_pool()
    owned = np.array([True, True, True, False, True])
    ofrac = np.array([1.0, 1.0, 0.7, 0.0, 1.0])
    rain = np.array([0.5, 0.2, 0.4, 10.0, 0.0])
    runoff = np.array([0.0, 0.0, 0.15, 99.0, 0.0])
    dt = 300.0
    out = OC.extract_gfs_v17_step_fluxes(gf, dt, rain, owned, np, ocean_frac=ofrac, routed_runoff=runoff)

    rho0 = 101300.0 / (OC.CON_RD * 294.0 * (1.0 + OC.CON_FVIRT * 0.014))
    evap0 = rho0 * 4.0e-5
    assert out["acc_fw"][0] == pytest.approx(0.5 - evap0 * dt, rel=1e-12)
    # Cell 2: fractional sea (0.7) * (P - E*dt) + routed_runoff (0.15)
    rho2 = 101000.0 / (OC.CON_RD * 289.0 * (1.0 + OC.CON_FVIRT * 0.010))
    evap2 = rho2 * 3.0e-5
    assert out["acc_fw"][2] == pytest.approx(0.7 * (0.4 - evap2 * dt) + 0.15, rel=1e-12)
    # Cell 3: unowned -> strictly 0 (even though runoff=99.0!)
    assert out["acc_fw"][3] == 0.0
    # Cell 4: zero precip, positive evap -> negative fw (ocean loses freshwater)
    assert out["acc_fw"][4] < 0.0


def test_gfs_v17_wind_stress_direction_and_relative_ocean_current():
    gf = _gfs_pool()
    owned = np.array([True, True, True, False, True])
    ofrac = np.array([1.0, 1.0, 0.7, 0.0, 1.0])
    dt = 300.0
    out = OC.extract_gfs_v17_step_fluxes(gf, dt, np.zeros(5), owned, np, ocean_frac=ofrac)

    rho0 = 101300.0 / (OC.CON_RD * 294.0 * (1.0 + OC.CON_FVIRT * 0.014))
    du0, dv0 = 10.0 - 1.0, 4.0 - 0.5
    spd0 = np.hypot(du0, dv0)
    tau0 = rho0 * 0.16
    assert out["acc_taux"][0] == pytest.approx(tau0 * (du0 / spd0) * dt, rel=1e-12)
    assert out["acc_tauy"][0] == pytest.approx(tau0 * (dv0 / spd0) * dt, rel=1e-12)
    # Cell 4: westward wind (u=-7, u_ocn=-0.5 -> du=-6.5 < 0) -> taux < 0; northward wind -> tauy > 0
    assert out["acc_taux"][4] < 0.0 and out["acc_tauy"][4] > 0.0
    assert out["acc_taux"][3] == 0.0 and out["acc_tauy"][3] == 0.0


# ---------------------------------------------------------------------------
# Item 1: Dedicated per-flux contracts (ArWen Noah-MP & MPAS native physics routes)
# ---------------------------------------------------------------------------
def test_noahmp_route_all_fluxes_exact():
    n = 3
    f = {
        "xice": np.array([0.0, 0.5, 0.0]),
        "swdown": np.array([500.0, 200.0, 400.0]),
        "albedo": np.array([0.06, 0.45, 0.20]),
        "glw": np.array([360.0, 240.0, 300.0]),
        "emiss": np.array([0.98, 0.98, 0.95]),
        "tsk": np.array([292.0, 265.0, 280.0]),
        "hfx": np.array([25.0, -10.0, 50.0]),
        "lh": np.array([90.0, 5.0, 40.0]),
        "qfx": np.array([3.6e-5, 2.0e-6, 1.6e-5]),
        "ust": np.array([0.35, 0.25, 0.40]),
        "u10": np.array([8.0, -6.0, 3.0]),
        "v10": np.array([6.0, 8.0, 4.0]),
        "hex_seaice_hfx": np.array([25.0, 40.0, 0.0]),
        "hex_seaice_lh": np.array([90.0, 60.0, 0.0]),
        "hex_seaice_qfx": np.array([3.6e-5, 2.4e-5, 0.0]),
        "hex_seaice_ust": np.array([0.35, 0.30, 0.0]),
    }
    atm = {
        "temperature": np.array([[291.0, 264.0, 279.0]]),
        "qv": np.array([[0.012, 0.002, 0.006]]),
        "pressure": np.array([[101000.0, 100000.0, 98000.0]]),
    }
    sst = np.array([292.0, 272.0, 280.0])
    rain = np.array([0.4, 0.1, 2.0])
    owned = np.array([True, True, False])
    dt = 300.0
    out = OC.extract_noahmp_step_fluxes(f, atm, sst, dt, rain, owned, np)

    assert out["acc_q_sw"][0] == pytest.approx(500.0 * 0.94 * dt, rel=1e-12)
    assert out["acc_q_sw"][1] == pytest.approx(0.5 * 200.0 * (1.0 - OC.WATER_ALBEDO) * dt, rel=1e-12)
    assert out["acc_q_sw"][2] == 0.0

    lw0 = 0.98 * (360.0 - OC.SIGMA * 292.0 ** 4)
    assert out["acc_q_ns"][0] == pytest.approx((lw0 - 25.0 - 90.0) * dt, rel=1e-12)
    lw1 = OC.WATER_EMISSIVITY * (240.0 - OC.SIGMA * 272.0 ** 4)
    assert out["acc_q_ns"][1] == pytest.approx(0.5 * (lw1 - 40.0 - 60.0) * dt, rel=1e-12)

    assert out["acc_fw"][0] == pytest.approx(0.4 - 3.6e-5 * dt, rel=1e-12)
    assert out["acc_fw"][1] == pytest.approx(0.5 * (0.1 - 2.4e-5 * dt), rel=1e-12)
    assert out["acc_fw"][2] == 0.0

    rho0 = 101000.0 / (OC.RD * 291.0 * (1.0 + 0.608 * 0.012))
    assert out["acc_taux"][0] == pytest.approx(rho0 * 0.35 ** 2 * 0.8 * dt, rel=1e-12)
    assert out["acc_tauy"][0] == pytest.approx(rho0 * 0.35 ** 2 * 0.6 * dt, rel=1e-12)
    assert out["acc_taux"][1] < 0.0 and out["acc_tauy"][1] > 0.0


def test_mpas_native_route_all_fluxes_exact():
    sfc = {
        "xland": np.array([2.0, 2.0, 1.0]),
        "xice": np.array([0.0, 0.4, 0.0]),
        "sst": np.array([294.0, 272.0, 280.0]),
        "skintemp": np.array([294.0, 260.0, 280.0]),
    }
    dp = {
        "gsw": np.array([480.0, 90.0, 300.0]),
        "swdown": np.array([520.0, 200.0, 350.0]),
        "glw": np.array([370.0, 230.0, 310.0]),
        "sfc_emiss": np.array([0.98, 0.98, 0.95]),
        "hfx": np.array([20.0, 30.0, 80.0]),
        "lh": np.array([100.0, 40.0, 50.0]),
        "qfx": np.array([4.0e-5, 1.6e-5, 2.0e-5]),
        "ust": np.array([0.30, 0.20, 0.50]),
        "t2m": np.array([293.0, 262.0, 281.0]),
        "raincv": np.array([0.2, 0.0, 1.0]),
        "rainncv": np.array([0.3, 0.1, 2.0]),
    }
    u_bot = np.array([6.0, -3.0, 10.0])
    v_bot = np.array([8.0, -4.0, 0.0])
    psfc = np.array([101200.0, 100400.0, 97000.0])
    owned = np.array([True, True, False])
    runoff = np.array([0.05, 0.0, 50.0])
    dt = 300.0
    out = OC_MPAS.extract_mpas_step_fluxes(sfc, dp, u_bot, v_bot, psfc, dt, owned, np, routed_runoff=runoff)

    assert out["acc_q_sw"][0] == pytest.approx(480.0 * dt, rel=1e-12)
    assert out["acc_q_sw"][1] == pytest.approx(0.6 * 200.0 * (1.0 - OC.WATER_ALBEDO) * dt, rel=1e-12)
    assert out["acc_q_sw"][2] == 0.0

    lw0 = 0.98 * (370.0 - OC.SIGMA * 294.0 ** 4)
    assert out["acc_q_ns"][0] == pytest.approx((lw0 - 20.0 - 100.0) * dt, rel=1e-12)
    lw1 = OC.WATER_EMISSIVITY * (230.0 - OC.SIGMA * 272.0 ** 4)
    assert out["acc_q_ns"][1] == pytest.approx(0.6 * (lw1 - 30.0 - 40.0) * dt, rel=1e-12)

    assert out["acc_fw"][0] == pytest.approx((0.5 - 4.0e-5 * dt) + 0.05, rel=1e-12)
    assert out["acc_fw"][1] == pytest.approx(0.6 * (0.1 - 1.6e-5 * dt), rel=1e-12)
    assert out["acc_fw"][2] == 0.0

    rho0 = 101200.0 / (OC.RD * 293.0)
    assert out["acc_taux"][0] == pytest.approx(rho0 * 0.09 * 0.6 * dt, rel=1e-12)
    assert out["acc_tauy"][0] == pytest.approx(rho0 * 0.09 * 0.8 * dt, rel=1e-12)
    assert out["acc_taux"][1] < 0.0 and out["acc_tauy"][1] < 0.0


# ---------------------------------------------------------------------------
# Item 2: Cell ownership (lakes, coastal land, fractional sea, unmapped sea)
# ---------------------------------------------------------------------------
def test_cell_ownership_excludes_inland_lakes_and_coastal_land():
    """Connected global ocean (cells 0..5) is selected; disconnected Great Slave Lake (7,8),
    Lake Balkhash (9), explicit lakemask cell (5), and land (6) are excluded."""
    # Graph: 0-1-2-3-4-5 (ocean chain, 5 has lakemask=1), 6 (land), 7-8 (Great Slave), 9 (Balkhash)
    landmask = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.int32)
    lakemask = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int32)
    # 1-based MPAS cellsOnCell
    coc = np.array([
        [2, 0], [1, 3], [2, 4], [3, 5], [4, 6], [5, 0],
        [0, 0], [9, 0], [8, 0], [0, 0],
    ], dtype=np.int32)
    nec = np.array([1, 2, 2, 2, 2, 1, 0, 1, 1, 0], dtype=np.int32)
    gfs_landfrac = np.array([0.0, 0.0, 0.4, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    gfs_lakefrac = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    sea = OC.open_ocean_sea_mask(
        landmask, lakemask=lakemask, cells_on_cell=coc, n_edges_on_cell=nec,
        gfs_landfrac=gfs_landfrac, gfs_lakefrac=gfs_lakefrac,
    )
    # Connected sea with landfrac<1: {0, 1, 2} (cell 3 has landfrac=1 so breaks link to cell 4, cell 5 has lakemask=1)
    assert list(sea) == [True, True, True, False, False, False, False, False, False, False]
    ofrac = OC.cell_ocean_fraction(sea, gfs_landfrac=gfs_landfrac, gfs_lakefrac=gfs_lakefrac)
    np.testing.assert_allclose(ofrac, [1.0, 1.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


@pytest.mark.gpu
def test_gfs_v17_publish_fractional_ocean_and_zero_land_lake_overwrite():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no GPU")

    o = object.__new__(OC.CoupledOcean)
    # 0: full sea, 1: fractional coast (0.6), 2: unmapped hex sea (owned=False), 3: inland lake (owned=False), 4: land (owned=False)
    o.owned = cp.asarray([True, True, False, False, False])
    o.ocean_frac = cp.asarray([1.0, 0.6, 0.0, 0.0, 0.0], dtype=cp.float64)
    o.service = SimpleNamespace(owned={
        OC.PREFIX + "u_ocn_atm": cp.asarray([0.8, 0.5, 9.9, 9.9, 9.9], dtype=cp.float64),
        OC.PREFIX + "v_ocn_atm": cp.asarray([-0.4, 0.2, 9.9, 9.9, 9.9], dtype=cp.float64),
    })
    o._ice_atm = None
    gf = {
        "reference_sea_surface_temperature": cp.asarray([290.0, 290.0, 288.0, 274.0, 260.0], dtype=cp.float32),
        "sea_surface_temperature": cp.asarray([291.0, 290.5, 288.0, 274.0, 260.0], dtype=cp.float32),
        "surface_skin_temperature_over_water": cp.asarray([291.0, 290.5, 288.0, 274.0, 260.0], dtype=cp.float32),
        "x_ocean_current": cp.zeros(5, dtype=cp.float32),
        "y_ocean_current": cp.zeros(5, dtype=cp.float32),
    }
    o._publish_gfs_v17(gf, cp.asarray([295.0, 300.0, 310.0, 310.0, 310.0], dtype=cp.float64))

    ref = cp.asnumpy(gf["reference_sea_surface_temperature"])
    skin = cp.asnumpy(gf["sea_surface_temperature"])
    u_ocn = cp.asnumpy(gf["x_ocean_current"])
    # Cell 0: full ocean -> 295.0 (+1.0 skin = 296.0)
    assert ref[0] == pytest.approx(295.0, abs=1e-5)
    assert skin[0] == pytest.approx(296.0, abs=1e-5)
    assert u_ocn[0] == pytest.approx(0.8, abs=1e-5)
    # Cell 1: fractional ocean (0.6) -> 0.6*300 + 0.4*290 = 296.0 (+0.5 skin = 296.5), current = 0.6*0.5 = 0.3
    assert ref[1] == pytest.approx(296.0, abs=1e-5)
    assert skin[1] == pytest.approx(296.5, abs=1e-5)
    assert u_ocn[1] == pytest.approx(0.3, abs=1e-5)
    # Cells 2, 3, 4 (unmapped sea, inland lake, land): ZERO change!
    np.testing.assert_array_equal(ref[2:], [288.0, 274.0, 260.0])
    np.testing.assert_array_equal(skin[2:], [288.0, 274.0, 260.0])
    np.testing.assert_array_equal(u_ocn[2:], [0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# Item 3: Conservation gate (gross-flux scale + injected-loss refusal)
# ---------------------------------------------------------------------------
def test_conservation_gate_passes_zero_crossing_and_refuses_injected_loss():
    # Diurnal zero-crossing: net heat_rel = 1.0 (huge), but heat_gross_rel = 1e-15 -> PASSES!
    ok_book = {
        "heat_rel": 0.99, "heat_gross_rel": 2.0e-15,
        "water_rel": 0.85, "water_gross_rel": 3.0e-15,
        "ocean_surface_vs_atm_gross_rel": 2.5e-15,
    }
    OC.assert_books_close(ok_book, 1.0e-12, time_s=63000.0)

    # Injected heat loss -> FAILS!
    bad_heat = dict(ok_book, heat_gross_rel=1.0e-8)
    with pytest.raises(FloatingPointError, match="heat_gross_rel"):
        OC.assert_books_close(bad_heat, 1.0e-12, time_s=63000.0)

    # Injected freshwater loss -> FAILS!
    bad_water = dict(ok_book, water_gross_rel=5.0e-9)
    with pytest.raises(FloatingPointError, match="water_gross_rel"):
        OC.assert_books_close(bad_water, 1.0e-12, time_s=63000.0)

    # Injected ocean-side heat leak -> FAILS!
    bad_ocn = dict(ok_book, ocean_surface_vs_atm_gross_rel=1.0e-7)
    with pytest.raises(FloatingPointError, match="ocean_surface_vs_atm_gross_rel"):
        OC.assert_books_close(bad_ocn, 1.0e-12, time_s=63000.0)


# ---------------------------------------------------------------------------
# Item 8: It never pretends (door guards before step 0)

def _need_ocean_052():
    """The rest of a test needs the ocean package the coupler calls (woof hex[ocean]: gpuwm-global 0.5.2 or later).
    Without it, or with an older one, that part skips by name; the door's refusal of an older one is tested above."""
    pytest.importorskip("arwen_global")
    from woof.globe.ocean_dyn import exchange
    from woof.hex import ocean_coupled
    missing = ocean_coupled.exchange_api_missing(exchange)
    if missing:
        pytest.skip("the installed gpuwm-global predates 0.5.2 (lacks " + ", ".join(missing) + ")")

# ---------------------------------------------------------------------------
def test_door_guards_stop_before_step_0(monkeypatch, tmp_path):
    # 1. Missing ocean package -> CoupledOceanRefusal
    real_import = __import__

    def _no_ocean(name, *args, **kwargs):
        if name.startswith("arwen_global"):
            raise ImportError("simulated missing gpuwm-global")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _no_ocean)
    with pytest.raises(OC.CoupledOceanRefusal, match="not installed"):
        OC._exchange_module()
    monkeypatch.undo()

    # 2. Zero coupled sea cells -> coverage_refusal catches it
    msg = OC.coverage_refusal({"wet_area_m2": 3.6e14, "ocean_cells_fed_from_nearest_owned_area_m2": 0.0, "owned_cells": 0})
    assert msg is not None and "zero atmosphere sea cells" in msg

    # 3. Missing required GFS v17 pool keys -> validate_gfs_v17_pool stops before step 0
    with pytest.raises(OC.CoupledOceanRefusal, match="missing required fields"):
        OC.validate_gfs_v17_pool({"reference_sea_surface_temperature": np.zeros(2)})

    # 4. Bad sea_ice option -> refused
    g, i = tmp_path / "g.npz", tmp_path / "i.npz"
    g.write_bytes(b"x")
    i.write_bytes(b"y")
    monkeypatch.setenv(OC.ENV, json.dumps({"grid": str(g), "init": str(i), "sea_ice": "bogus"}))
    with pytest.raises(OC.CoupledOceanRefusal, match="sea-ice"):
        OC.options()

    # 5. Non-dividing dt -> door_preflight stops BEFORE step 0 using a real minimal ocean grid+init
    _need_ocean_052()
    from woof.globe.ocean_dyn.tripolar import idealized_tripolar
    from woof.globe.ocean_dyn.init import OceanInit

    grid = idealized_tripolar(nx=24, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, pole_island_deg=6.0)
    gpath = tmp_path / "tri.npz"
    grid.write(gpath)
    ipath = tmp_path / "init.npz"
    shape3 = (grid.nz, grid.ny, grid.nx)
    np.savez(
        ipath,
        schema=np.asarray("gpuwm.arwen-global-ocean-init/v1"),
        valid_utc=np.asarray("2026-12-04T00:00:00Z"),
        provenance_json=np.asarray(json.dumps({"grid_sha256": grid.sha256})),
        theta=np.full(shape3, 15.0, dtype=np.float64),
        salt=np.full(shape3, 35.0, dtype=np.float64),
        u=np.zeros(shape3, dtype=np.float32),
        v=np.zeros(shape3, dtype=np.float32),
        eta=np.zeros((grid.ny, grid.nx), dtype=np.float64),
    )
    opts = {"grid": str(gpath), "init": str(ipath), "coupling_seconds": 900.0, "sea_ice": "held"}
    # Valid dt=300 divides 900 -> passes
    info = OC.door_preflight(opts, dt_seconds=300.0)
    assert info["coupling_seconds"] == 900.0
    # Invalid dt=400 does NOT divide 900 -> stops at the door!
    with pytest.raises(OC.CoupledOceanRefusal, match="does not divide"):
        OC.door_preflight(opts, dt_seconds=400.0)
    # Mismatched grid_sha256 -> stops at the door!
    ipath_bad = tmp_path / "init_bad.npz"
    np.savez(
        ipath_bad,
        schema=np.asarray("gpuwm.arwen-global-ocean-init/v1"),
        valid_utc=np.asarray("2026-12-04T00:00:00Z"),
        provenance_json=np.asarray(json.dumps({"grid_sha256": "deadbeef"})),
        theta=np.full(shape3, 15.0, dtype=np.float64),
        salt=np.full(shape3, 35.0, dtype=np.float64),
        u=np.zeros(shape3, dtype=np.float32),
        v=np.zeros(shape3, dtype=np.float32),
        eta=np.zeros((grid.ny, grid.nx), dtype=np.float64),
    )
    with pytest.raises(OC.CoupledOceanRefusal, match="another ocean grid"):
        OC.door_preflight({**opts, "init": str(ipath_bad)}, dt_seconds=300.0)



def test_publish_gfs_v17_mevp_sea_ice_mask_transitions_and_invalidate():
    """Fail-first regression: when mEVP updates sea-ice cover on pure_ocn cells, _publish_gfs_v17 must
    update area_type and sea_land_ice_mask (2->0 and 0->2), initialize 0 K temperature_in_ice_layer on
    newly iced cells while preserving valid tiice, leave land/unowned cells untouched, and call
    gfs_host.invalidate_masks('coupled_ocean')."""
    cp = pytest.importorskip("cupy")
    from types import SimpleNamespace
    from woof.hex.ocean_coupled import CoupledOcean

    # 5 cells:
    # 0: owned pure ocean, previously iced (islmsk=2) -> melts below 0.15 (must become 0)
    # 1: owned pure ocean, previously open (islmsk=0, tiice=0) -> freezes to 0.60 (must become 2 + init tiice)
    # 2: owned pure ocean, stays iced (islmsk=2, valid tiice=260) -> stays 2 + preserves tiice=260
    # 3: land cell (owned=False, landfrac=1.0, islmsk=1) -> untouched
    # 4: owned coastal cell with landfrac=0.6 (not pure_ocn) -> area_type/islmsk untouched
    n = 5
    invalidations = []

    class FakeHost:
        def invalidate_masks(self, reason):
            invalidations.append(reason)

    obj = object.__new__(CoupledOcean)
    obj.owned = cp.asarray([True, True, True, False, True])
    obj.ocean_frac = cp.asarray([1.0, 1.0, 1.0, 0.0, 0.4], dtype=cp.float64)
    obj.service = SimpleNamespace(
        owned={},
        backend=SimpleNamespace(_seam=SimpleNamespace(_gfs_host=FakeHost())),
    )
    obj._ice_atm = {
        "ice_conc": cp.asarray([0.05, 0.60, 0.80, 0.90, 0.70], dtype=cp.float64),
        "ice_thickness_m": cp.asarray([0.10, 1.20, 1.80, 1.50, 1.00], dtype=cp.float64),
        "ice_tsfc_k": cp.asarray([271.0, 265.0, 262.0, 250.0, 266.0], dtype=cp.float64),
        "snow_weasd_kg_m2": cp.asarray([0.0, 10.0, 25.0, 50.0, 5.0], dtype=cp.float64),
    }
    gf = {
        "reference_sea_surface_temperature": cp.asarray([273.0, 272.0, 271.4, 260.0, 273.0], dtype=cp.float32),
        "sea_surface_temperature": cp.asarray([273.0, 272.0, 271.4, 260.0, 273.0], dtype=cp.float32),
        "min_sea_ice_area_fraction": 0.15,
        "land_area_fraction": cp.asarray([0.0, 0.0, 0.0, 1.0, 0.6], dtype=cp.float32),
        "area_type": cp.asarray([2.0, 0.0, 2.0, 1.0, 1.0], dtype=cp.float32),
        "sea_land_ice_mask": cp.asarray([2, 0, 2, 1, 1], dtype=cp.int32),
        "sea_ice_area_fraction_of_sea_area_fraction": cp.asarray([0.5, 0.0, 0.75, 0.0, 0.0], dtype=cp.float32),
        "sea_ice_thickness": cp.asarray([1.0, 0.0, 1.5, 0.0, 0.0], dtype=cp.float32),
        "surface_skin_temperature_over_ice": cp.asarray([268.0, 271.35, 263.0, 255.0, 271.35], dtype=cp.float32),
        "water_equivalent_accumulated_snow_depth_over_ice": cp.asarray([5.0, 0.0, 20.0, 0.0, 0.0], dtype=cp.float32),
        "temperature_in_ice_layer": cp.asarray(
            [[268.0, 0.0, 260.0, 0.0, 0.0], [269.0, 0.0, 261.0, 0.0, 0.0]], dtype=cp.float32
        ),
    }
    sst = cp.asarray([273.5, 271.4, 271.4, 290.0, 273.5], dtype=cp.float64)
    obj._publish_gfs_v17(gf, sst)

    im = cp.asnumpy(gf["sea_land_ice_mask"])
    at = cp.asnumpy(gf["area_type"])
    fice = cp.asnumpy(gf["sea_ice_area_fraction_of_sea_area_fraction"])
    ti = cp.asnumpy(gf["temperature_in_ice_layer"])

    assert im.tolist() == [0, 2, 2, 1, 1], f"unexpected islmsk: {im}"
    assert np.allclose(at, [0.0, 2.0, 2.0, 1.0, 1.0]), f"unexpected area_type: {at}"
    assert fice[0] == 0.0 and abs(fice[1] - 0.60) < 1e-6 and fice[3] == 0.0
    assert np.allclose(ti[:, 1], [265.0, 265.0]), f"newly iced cell tiice not initialized: {ti[:, 1]}"
    assert np.allclose(ti[:, 2], [260.0, 261.0]), f"existing valid tiice overwritten: {ti[:, 2]}"
    assert np.allclose(ti[:, 3], [0.0, 0.0]), "land cell tiice modified"
    assert invalidations == ["coupled_ocean"], f"invalidate_masks not called: {invalidations}"

    # Calling again with no mask change must not spuriously re-invalidate
    invalidations.clear()
    obj._publish_gfs_v17(gf, sst)
    assert invalidations == []


def test_door_names_the_ocean_it_needs_when_an_older_exchange_is_installed(monkeypatch, tmp_path):
    """gpuwm-global 0.5.1's exchange has the coastline spread but not the sea-ice option, the vector rotation, the
    runoff routing or the gross-flux books: the door refuses before step 0 and names the release it needs."""
    from types import SimpleNamespace

    class OldExchange:
        def __init__(self, grid, atm, *, atm_area_m2=None):
            pass

    def coupled_params(grid, dt_s):
        return None

    def coupling_books(ex, *, heat_atm_j_m2, water_atm_kg_m2, fc, window_s, own_area=False):
        return {}

    old = SimpleNamespace(Exchange=OldExchange, coupled_params=coupled_params, coupling_books=coupling_books)
    monkeypatch.setattr(OC, "_exchange_module", lambda: old)
    with pytest.raises(OC.CoupledOceanRefusal, match="gpuwm-global 0.5.2 or later") as err:
        OC.door_preflight({"grid": str(tmp_path / "g.npz"), "init": str(tmp_path / "i.npz"),
                           "coupling_seconds": 900.0, "sea_ice": "held"}, dt_seconds=300.0)
    for name in ("coupled_params(sea_ice=)", "Exchange.route_runoff", "Exchange.to_ocean_vector",
                 "coupling_books(heat_gross_j_m2=)"):
        assert name in str(err.value)
    _need_ocean_052()
    from woof.globe.ocean_dyn import exchange as current
    assert OC.exchange_api_missing(current) == []
