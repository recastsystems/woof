"""The fast engine's echo volume and what it asks of the model, judged by what a radar sees."""
from types import SimpleNamespace as NS

import netCDF4 as nc
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceProperties(0)
except Exception:
    pytest.skip("needs CUDA", allow_module_level=True)

from woof_rda.engines.fast import multi_radar_obs_gpu as M

TAMPA = (27.705, -82.402)
END = 1_787_245_800.0
KM = 1 / 111.195


def mesh(step_km=3.0, n=20, levels=30, east_km=60.0):
    """n x n square cells whose middle lies ``east_km`` east of Tampa's radar, levels every 500 m from 250 m."""
    c = np.cos(np.radians(TAMPA[0]))
    y, x = [a.ravel() * step_km for a in np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing="ij")]
    z = np.repeat((250.0 + 500.0 * np.arange(levels))[None], n * n, 0)
    return NS(nCells=n * n, nVert=levels, lat_deg=TAMPA[0] + y * KM, lon_deg=TAMPA[1] + (x + east_km) * KM / c, z_mid_np=z, z_agl_np=z,
              areaCell=cp.full(n * n, (step_km * 1e3) ** 2, "f"), bdyWeight=cp.ones(n * n, "f")), x, y


def reports(tmp_path, geom, rows):
    """rows of (x km, y km from the mesh middle, height m, dBZ, seconds before the end)."""
    c = np.cos(np.radians(TAMPA[0]))
    x, y, h, z, age = np.array(rows, dtype=float).T
    lon0 = float(geom.lon_deg.reshape(-1).mean() + 0.5 * (geom.lon_deg[1] - geom.lon_deg[0]))
    with nc.Dataset(tmp_path / "radar_z.nc4", "w") as ds:
        ds.createDimension("n", len(x))
        for group, name, v in (("MetaData", "latitude", TAMPA[0] + y * KM), ("MetaData", "longitude", lon0 + x * KM / c), ("MetaData", "height", h),
                               ("MetaData", "dateTime", END - age), ("MetaData", "isClearAir", 0 * x), ("ObsValue", "reflectivity", z)):
            g = ds.groups.get(group) or ds.createGroup(group)
            g.createVariable(name, "f8", ("n",))[:] = v
    with nc.Dataset(tmp_path / "radar_vr.nc4", "w") as ds:                        # only the wind reports name their radar
        ds.createDimension("n", 1)
        ds.createGroup("MetaData").createVariable("stationIdentification", str, ("n",))[0] = "KTBW"
    return tmp_path


def volume(tmp_path, geom, rows, **kw):
    g = M.load_nexrad_3d_as_mrms_grid(reports(tmp_path, geom, rows), geom, M.build_mpas_kdtree(geom), END, **kw)
    return cp.asnumpy(g.z_obs_3d), np.asarray(g.comp_obs_2d)


def test_the_top_of_a_storm_seen_early_in_the_scan_is_kept(tmp_path):
    """One radar, one scan of 6 minutes: the high beams passed 5 minutes ago, the low ones just now."""
    geom, x, y = mesh()
    here = int(np.argmin(np.hypot(x, y)))
    z, comp = volume(tmp_path, geom, [(0, 0, 500 * k, 50 - k, 20 if k < 10 else 300) for k in range(1, 25)])
    assert z[here, 20] >= 25.0 and comp[here] == pytest.approx(49.0)
    assert z[here, 28] == 0.0                                                     # nothing over the top of 12 km, 60 km from the radar


def test_a_strong_core_is_neither_weakened_nor_widened(tmp_path):
    geom, x, y = mesh()
    here = int(np.argmin(np.hypot(x, y)))
    _, comp = volume(tmp_path, geom, [(3.0 * i, 3.0 * j, 3000.0, 55.0 if (i, j) == (0, 0) else 20.0, 30) for i in range(-4, 5) for j in range(-4, 5)])
    assert comp[here] == pytest.approx(55.0) and np.sum(comp >= 35.0) == 1


def test_two_boxes_in_one_cell_are_averaged_in_power_and_an_older_sweep_gives_way(tmp_path):
    geom, x, y = mesh()
    here = int(np.argmin(np.hypot(x, y)))
    _, comp = volume(tmp_path, geom, [(-0.5, 0, 3000.0, 50.0, 30), (0.5, 0, 3000.0, 20.0, 30), (0.0, 0, 3000.0, 60.0, 300)])
    assert comp[here] == pytest.approx(10 * np.log10((1e5 + 1e2) / 2), abs=0.01)


def test_cells_smaller_than_the_boxes_take_the_box_they_lie_in(tmp_path):
    geom, x, y = mesh(step_km=1.0)
    _, comp = volume(tmp_path, geom, [(3.0 * i, 3.0 * j, 3000.0, 50.0 if (i, j) == (0, 0) else 10.0, 30) for i in range(-2, 3) for j in range(-2, 3)])
    inside = np.maximum(np.abs(x), np.abs(y)) <= 6.0
    assert np.isfinite(comp[inside]).all() and 8 <= np.sum(comp >= 45.0) <= 10


def test_a_field_of_echo_has_no_pinholes(tmp_path):
    """Boxes stand where their gates lie on average, up to a kilometre off the middle, so that some cells hold none."""
    geom, x, y = mesh()
    off = np.random.default_rng(1).uniform(-1.0, 1.0, (19, 19, 2))
    _, comp = volume(tmp_path, geom, [(3.0 * i + off[i, j, 0], 3.0 * j + off[i, j, 1], 3000.0, 40.0, 30) for i in range(-9, 10) for j in range(-9, 10)])
    inside = np.maximum(np.abs(x), np.abs(y)) <= 24.0
    np.testing.assert_allclose(comp[inside], 40.0, atol=1e-3)


def test_nothing_is_said_above_the_highest_beam(tmp_path):
    """15 km from the radar its highest beam is 5.3 km up: a storm there has no top in the reports, which is not a storm of 5 km."""
    geom, x, y = mesh(east_km=15.0)
    here = int(np.argmin(np.hypot(x, y)))
    z, _ = volume(tmp_path, geom, [(0, 0, 500 * k, 45.0, 60) for k in range(1, 11)])
    assert (z[here, :10] > 40.0).all() and (z[here, 12:] == -999.0).all()


def test_between_two_beams_the_echo_is_a_straight_line():
    lev = np.arange(500.0, 5001.0, 500.0)
    col = np.full((1, 10), -999.0); col[0, 2], col[0, 6] = 40.0, 20.0
    assert M.fill_echo_columns(col, lev, np.array([4300.0]))[0].tolist() == [40.0, 40.0, 40.0, 35.0, 30.0, 25.0, 20.0, 0.0, -999.0, -999.0]


def columns(z_profile, comp=None, n=4):
    h = 250.0 + 500.0 * np.arange(30)
    z = np.repeat(np.interp(h, *np.array(z_profile, float).T)[None], n, 0).astype("f")
    one = np.ones_like(z)
    return NS(z_obs_3d=cp.asarray(z), valid_mask=cp.asarray(one), echo_mask=cp.asarray((z >= 15).astype("f")), clear_mask=cp.asarray((z < 5).astype("f")),
              comp_obs_2d=z.max(1)), cp.asarray(np.repeat(h[None], n, 0).astype("f"))


def air(h, melting_m):
    return cp.asarray((273.15 + 6.5e-3 * (melting_m - cp.asnumpy(h))).astype("f"))


def test_a_summer_shower_strongest_in_its_rain_is_not_lowered():
    m, h = columns([(0, 42), (2500, 44), (4500, 30), (6000, 5), (15000, 0)])
    assert float(M.bright_band_db(m, air(h, 4600.0), h).max()) == 0.0


def test_a_melting_layer_is_lowered_by_no_more_than_it_stands_over_the_rain():
    m, h = columns([(0, 30), (1250, 30), (2250, 36), (2750, 36), (3750, 22), (6000, 5), (15000, 0)])
    cut = float(M.bright_band_db(m, air(h, 2600.0), h).max())
    assert 1.5 < cut <= 6.0 and cut == pytest.approx(0.28 * (36.0 - 28.0), abs=0.05)
    assert float(M.bright_band_db(m, air(h, 400.0), h).max()) == 0.0               # snow down to the ground: no rain to stand over


def pushes(m, h, z_bg, w):
    aw, ath, aq = cp.zeros_like(h), cp.zeros_like(h), cp.zeros_like(h)
    one = cp.ones_like(h)
    M.eval_convective_core_dyn(m, w, one * 0, h, z_bg, aw, ath, w_core_dyn=1.0, w_up_scale=2.6, th_buoy_scale=0.4)
    M.eval_mrms_3d_grid_and_cloud_rh(m, one, one, one, one * 0.007, one * 0.01, one, one * 280, h, one, one, one, z_bg, None, None, None, aq,
                                     w_mrms_z=0, w_mrms_comp=0, w_cloud_rh=1.5, w_bg=w, cloud_base_agl=cp.full(h.shape[0], 2500.0, "f"))
    return [-cp.asnumpy(a) for a in (aw, ath, aq)]                                 # what each term asks for, up as positive


def test_a_storm_the_forecast_has_gets_no_lift_warmth_or_moisture_in_its_sinking_air():
    m, h = columns([(0, 50), (7000, 45), (12000, 10), (15000, 0)])
    w = cp.asarray(np.where(np.arange(4)[:, None] < 2, 3.0, -3.0) * np.ones(h.shape), "f")
    lift, warmth, moisture = pushes(m, h, m.z_obs_3d, w)
    assert not lift.any() and not warmth.any()
    assert (moisture[:2, 6:15] > 0).all() and not moisture[2:].any()
    assert not moisture[:, cp.asnumpy(h)[0] < 2500.0].any()


def test_a_storm_the_forecast_lacks_is_still_started():
    m, h = columns([(0, 50), (7000, 45), (12000, 10), (15000, 0)])
    lift, warmth, moisture = pushes(m, h, h * 0, h * 0)
    assert (lift[:, 5:13] > 0).all() and (warmth[:, 5:13] > 0).all() and (moisture[:, 6:15] > 0).all()
    assert not moisture[:, cp.asnumpy(h)[0] < 2500.0].any()


def test_the_column_cost_has_no_step():
    """Over the report the misfit counts 2.5 times: from no difference on. Set in at 0.15 dB the cost jumped there."""
    from woof_rda.engines.fast.tempo_refl_gpu import tempo_refl_fwd_adj_s

    m, h = columns([(0, 40), (3000, 40), (6000, 5), (15000, 0)])
    one = cp.ones_like(h)
    sr = one * 1e-6
    sr[:, 5] = 0.05
    state = (sr, one * 1e-6, one * 1e-6)
    has = (one * 8e6, one * 4e6, one * 400)
    model = cp.asnumpy(tempo_refl_fwd_adj_s(*state, one, one * 285, *has, None, z_floor=1.0)[0]).max(1)
    assert 30.0 < model[0] < 55.0

    def cost(over):
        m.comp_obs_2d = model - np.float32(over)
        return M.eval_mrms_3d_grid_and_cloud_rh(m, *state, one, one, one, one * 285, h, *has, one * 0, *[cp.zeros_like(h) for _ in range(4)],
                                                w_mrms_z=0, w_mrms_comp=5.0, w_cloud_rh=0)[0]
    over = np.array([0.1, 0.14, 0.16, 0.2, 0.4, 0.8])
    share = np.array([cost(v) for v in over]) / (len(model) * 0.5 * 5.0 * (over / 1.4) ** 2)
    np.testing.assert_allclose(share, 2.5, rtol=0.01)
    assert cost(-0.4) / (len(model) * 0.5 * 5.0 * (0.4 / 1.4) ** 2) == pytest.approx(1.0, rel=0.01)
