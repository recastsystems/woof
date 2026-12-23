"""Refractivity from an occultation and humidity reports against a global model state.

Real reports of 21 Dec 2026 12Z (30,569 at 2 to 22 km) against the GFS analysis of that time, report minus model in percent of
refractivity at 5-8, 8-12, 12-16, 16-19 and 19-22 km. On the 55 levels of gfs_v17 +0.26, +0.81, +0.76, +1.21, +1.24 before and
-0.06, +0.03, +0.18, +0.27, -0.15 now; on 13 pressure levels -2.07 at 16-19 km and -3.68 at 19-22 km before."""
from types import SimpleNamespace as NS

import numpy as np

from woof_rda.engines.global_4dvar import global_obs_ops as G

RD, G0 = 287.0, 9.80665


def _state(p_levels):
    """An atmosphere at one temperature, so that heights, pressure and refractivity are known everywhere."""
    lat = np.array([0.0, 0.5, 0.0, 60.0, 60.5, 60.0])
    lon = np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.5])
    p = np.repeat(np.asarray(p_levels, dtype=float)[:, None], lat.size, 1)
    t = np.full_like(p, 250.0)
    z = RD * 250.0 / G0 * np.log(101325.0 / p)                                            # geopotential height
    return G.latlon_to_unit_xyz(lat, lon), dict(p=p, T=t, z_mid=z, z_sfc=z[0], p_sfc=p[0], u=0 * p, v=0 * p)


def _truth(z_geometric, lat, q=0.0, eps=G.EPS_MOIST):
    s2 = np.sin(np.radians(lat)) ** 2
    g = 9.780325 * (1 + 0.00193185 * s2) / np.sqrt(1 - 0.00669435 * s2)
    r = 6378137.0 / (1.006803 - 0.006706 * s2)
    p = 1013.25 * np.exp(-(g / G0) * r * z_geometric / (r + z_geometric) * G0 / (RD * 250.0))
    return 77.6 * p / 250.0 + 3.73e5 * p * q / (eps + (1 - eps) * q) / 250.0 ** 2          # q is specific humidity


def test_refractivity_between_the_levels_is_right_at_every_height():
    xyz, phys = _state(100.0 * np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]))
    z = np.linspace(3000.0, 20000.0, 60)
    for lat in (0.0, 60.0):
        for kind, q in (("mixing ratio", 0.002), ("specific humidity", 0.002)):
            phys["qv"] = np.full_like(phys["p"], q / (1 - q) if kind == "mixing ratio" else q)
            slot = G.GlobalObsSlot(step=0, gpsro=G.GpsroObsSet(np.full(60, lat), np.zeros(60), z, _truth(z, lat, q), np.ones(60)))
            extra = {} if kind == "mixing ratio" else dict(specific_humidity=True)
            op = G.GlobalObsOperator(xyz, phys, slot, **extra).ops["global_gpsro"]
            hx, _ = op.forward_with_partials(phys)
            error = 100.0 * (hx / _truth(z, lat, q) - 1.0)
            assert np.abs(error).max() < 0.02, (lat, kind, np.abs(error).max())             # was 6.6 percent


def test_a_report_above_the_top_level_is_left_out():
    xyz, phys = _state(100.0 * np.array([1000, 700, 500, 300, 200, 100, 50]))
    phys["qv"] = 0.0 * phys["p"]
    z = np.array([10000.0, 21900.0, 24000.0])                                              # the top level stands at 22 km
    slot = G.GlobalObsSlot(step=0, gpsro=G.GpsroObsSet(np.zeros(3), np.zeros(3), z, _truth(z, 0.0), np.ones(3)))
    _, metrics, _ = G.GlobalObsOperator(xyz, phys, slot).eval_cost_and_cotangent(phys)
    assert metrics["global_gpsro"]["n_accepted"] == 2 and metrics["global_gpsro"]["rmse"] < 0.02


def test_the_cost_and_its_slope_belong_together():
    rng = np.random.default_rng(5)
    xyz, phys = _state(100.0 * np.array([1000, 850, 700, 500, 300, 200, 100, 50]))
    phys["qv"] = 0.004 * (phys["p"] / 1e5) ** 3
    z = rng.uniform(1500.0, 20000.0, 40)
    slot = G.GlobalObsSlot(step=0, gpsro=G.GpsroObsSet(np.zeros(40), np.zeros(40), z, _truth(z, 0.0) + rng.normal(0, 2, 40), np.ones(40)))
    op = G.GlobalObsOperator(xyz, phys, slot)
    d = dict(p=phys["p"] * rng.normal(0, 1e-3, phys["p"].shape), T=rng.normal(0, 1, phys["p"].shape), qv=phys["qv"] * rng.normal(0, 0.1, phys["p"].shape))
    at = lambda h: op.eval_cost_and_cotangent({**phys, **{k: phys[k] + h * d[k] for k in d}})
    slope = sum(float((at(0.0)[2][k] * d[k]).sum()) for k in d)
    assert abs((at(1e-4)[0] - at(-1e-4)[0]) / 2e-4 / slope - 1.0) < 1e-6


def test_humidity_reports_reach_mpas_as_mixing_ratio(tmp_path):
    from woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar import load_and_partition_train_obs_for_8gpu as load

    q = np.array([0.018, 0.004])
    one = dict(lat=np.zeros(2), lon=np.zeros(2), epoch=np.full(2, 1000.0), split_withheld=np.zeros(2, bool), station=np.array(["a", "b"]))
    nan = np.full(2, np.nan)
    np.savez(tmp_path / "global_raob.npz", **one, p_pa=np.array([9e4, 7e4]), z_m=nan, T_k=nan, qv=q, u=nan, v=nan)
    np.savez(tmp_path / "global_sfc.npz", **one, elev_m=np.zeros(2), psfc_pa=nan, T2m_k=nan, qv2m=q, u10=nan, v10=nan)
    np.savez(tmp_path / "global_aircraft.npz", **one, p_pa=nan, T_k=nan, u=nan, v=nan)
    np.savez(tmp_path / "global_satwnd.npz", **one, p_pa=nan, u=nan, v=nan)
    np.savez(tmp_path / "global_gpsro.npz", **one, z_m=nan, p_pa=nan, N_obs=nan)
    layout = NS(cell_l2g=np.arange(3), n_owned_cells=3)
    grid = dict(true_obs_time=True, dt_s=90.0, cell_lat_lon_deg=(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])))
    slot = load(tmp_path, None, [layout], 1000.0, (0,), **grid)[0][0][0]
    np.testing.assert_allclose(slot.raob.obs_val, q / (1 - q), rtol=1e-12)                 # 0.33 g/kg more at 18 g/kg
    np.testing.assert_allclose(slot.sfc.obs_val, q / (1 - q), rtol=1e-12)
    slot = load(tmp_path, None, [layout], 1000.0, (0,), specific_humidity=True, **grid)[0][0][0]
    np.testing.assert_allclose(slot.raob.obs_val, q, rtol=1e-12)
