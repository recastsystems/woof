"""The fast engine: what it carries, what it may add, how often it reads a report, and what it refuses before it starts."""
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace as NS

import netCDF4 as nc
import numpy as np
import pytest
import yaml

from woof_rda.configs import CONFIGS_DIR
from woof_rda.engines.fast import cycle_driver as D
from woof_rda.errors import MissingDataError, RefusedInputError

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 8, 20, 17, 15, tzinfo=UTC)
RECIPE = yaml.safe_load((Path(CONFIGS_DIR) / "fast_2026-12-07.yaml").read_text())["solver"]


# ---- without a card ----

def test_the_window_asks_for_no_echo_at_its_end():
    """The end grid of the window put 10 Mt of snow into the start of 20 Aug 2026 (5.0 Mt before, 15.1 after)."""
    assert RECIPE["stage_b"]["w_gridded_nexrad_z"] == 0.0 and RECIPE["stage_b"]["w_gridded_nexrad_comp"] == 0.0
    assert RECIPE["polish_2b"]["w_gridded_nexrad_z"] > 0.0
    b = RECIPE["stage_b"]
    assert D.grid_if_weighed("grid", b["w_gridded_nexrad_z"], b["w_gridded_nexrad_comp"]) is None      # nor as a map of deep storms
    assert D.grid_if_weighed("grid", 0.0, 5.0) == "grid"


def test_the_spread_of_many_passes_is_not_counted_out():
    from woof_rda.engines.fourdvar.true_spread import hexagonal_diagonal

    assert hexagonal_diagonal(201, 0.45) == pytest.approx(hexagonal_diagonal(200, 0.45) * 200 / 201, rel=1e-3)
    assert hexagonal_diagonal(11520, 0.45) == pytest.approx(5.318e-5, rel=1e-3)                    # 250 m cells: hours before


def test_slots_half_an_hour_wide_leave_no_report_unread():
    a = RECIPE["stage_a"]
    for minutes in (15, 30):
        space = minutes * 60.0 / (a["n_slots"] - 1)
        half = min(a["half_slot_max_s"], max(a["half_slot_min_s"], space / 2))
        assert half == pytest.approx(space / 2)


def test_every_sweep_is_read_by_one_analysis():
    """A cold start of two windows, then a warm one: at each window's edge one reader, not three."""
    off = D.slots_read_elsewhere
    assert off(5, False, False) == set() and off(5, True, True) == {0, 4}                          # cold: the second takes up at slot 1
    assert off(5, False, True) == {4}


def radar_file(p, times):
    p.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(p, "w") as d:
        d.createDimension("n", len(times))
        d.createGroup("MetaData").createVariable("dateTime", "i8", ("n",))[:] = np.asarray(times, dtype=np.int64)
    return p


def test_radar_of_another_day_is_refused_by_name(tmp_path):
    tb = T0 - dt.timedelta(minutes=15)
    now = [tb.timestamp() + 60.0 * k for k in range(15)]
    D.refuse_radar_of_another_day(radar_file(tmp_path / "a/radar_z.nc4", now), tb, T0)
    D.refuse_radar_of_another_day(radar_file(tmp_path / "b/radar_z.nc4", []), tb, T0)            # a day without echo
    with pytest.raises(RefusedInputError, match="2026-08-13 17:00Z.*2026-08-20 17:00Z"):
        D.refuse_radar_of_another_day(radar_file(tmp_path / "c/radar_z.nc4", np.array(now) - 7 * 86400), tb, T0)


def test_a_missing_boundary_hour_is_named_before_the_first_search(tmp_path):
    for h in (17, 18, 19):
        (tmp_path / f"lbc.2026-08-20_{h}.00.00.nc").write_bytes(b"")
    start = T0 - dt.timedelta(minutes=15)
    D.require_boundary_files(tmp_path, start, start + dt.timedelta(hours=2))
    with pytest.raises(MissingDataError, match="2026-08-20 20:00Z"):                              # 19:15 needs the file of 20 Z
        D.require_boundary_files(tmp_path, start, T0 + dt.timedelta(hours=2))
    with pytest.raises(MissingDataError, match="2026-08-20 16:00Z"):
        D.require_boundary_files(tmp_path, start - dt.timedelta(minutes=30), T0)


def test_the_forecast_without_reports_starts_from_the_first_start_file(tmp_path):
    first, analysis = tmp_path / "init.nc", tmp_path / "anchor_init.nc"
    for p in (first, analysis):
        p.write_bytes(b"")
    warm = {"anchor_init_nc": str(analysis), "control_init_nc": str(first)}
    assert D.control_start(None, first) == (first, "")
    assert D.control_start(warm, tmp_path / "other.nc")[0] == first
    first.unlink()
    for w in (warm, {"anchor_init_nc": str(analysis)}):                                          # gone, or an older version's state
        path, why = D.control_start(w, tmp_path / "other.nc")
        assert path is None and "without the reports" in why


def test_the_dew_point_is_that_of_the_mixing_ratio(tmp_path):
    q, p = 0.020, 101325.0
    with nc.Dataset(tmp_path / "d.nc", "w") as d:
        d.createDimension("t", 1), d.createDimension("n", 1), d.createDimension("k", 3)
        for name, v in (("t2m", 303.0), ("q2", q), ("surface_pressure", p), ("u10", 1.0), ("v10", 1.0), ("refl10cm_max", 0.0), ("rainnc", 0.0)):
            d.createVariable(name, "f8", ("t", "n"))[:] = v
        for name in ("refl10cm", "rho", "qr", "qs", "qg"):
            d.createVariable(name, "f8", ("t", "n", "k"))[:] = 0.0
    got = D.extract_c2_frame(tmp_path / "d.nc", tmp_path / "d.nc", np.zeros(1, dtype=int), (1, 1))
    e = q * p / (0.622 + q) / 100.0
    want = 243.5 * np.log(e / 6.112) / (17.67 - np.log(e / 6.112))
    assert float(got["td2m"][0, 0]) == pytest.approx(want, abs=0.02)                             # 0.33 C too high before


# ---- on a card ----

@pytest.fixture(scope="module")
def S():
    pytest.importorskip("cupy")
    try:
        import cupy as cp

        cp.zeros(1, "f")
        from woof_rda.engines.fast import mpas_4dvar_dyn_gpu as dyn, multi_radar_obs_gpu as obs, nl4dvar_solver_gpu as sol
    except Exception as exc:                                                                      # no card here
        pytest.skip(f"no card: {exc}")
    return NS(cp=cp, dyn=dyn, obs=obs, sol=sol)


def hexagons(S, km=3.0, n=24, nz=30, lat=28.0):
    """n x n six-sided cells that meet themselves at the edges, levels every 500 m."""
    cp, a = S.cp, np.pi / 3 * np.arange(6)
    j, i = np.divmod(np.arange(n * n), n)
    step = [(0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1)]
    near = np.stack([(j + dj) % n * n + (i + di) % n for dj, di in step], axis=1).astype(np.int32)
    area = np.sqrt(3) / 2 * (km * 1e3) ** 2
    out = km * 1e3 / np.sqrt(3) * 0.5 / area
    x, y = np.tile(out * np.cos(a), (n * n, 1)).astype("f"), np.tile(out * np.sin(a), (n * n, 1)).astype("f")
    z = np.repeat((250.0 + 500.0 * np.arange(nz))[None], n * n, 0).astype("f")
    one, g = np.ones(n * n, "f"), cp.asarray
    return S.dyn.MpasGpuGeometry(
        nCells=n * n, nVert=nz, maxEdges=6, cellsOnCell=g(near), nEdgesOnCell=g(np.full(n * n, 6, np.int32)), invSqrtDeg=g(one / np.float32(6**0.5)),
        areaCell=g(one * np.float32(area)), bdyWeight=g(one), edgeFluxCos=g(x), edgeFluxSin=g(y), edgeCosArea=g(-x), edgeSinArea=g(-y),
        fCoriolis=g(one * np.float32(1.4584e-4 * np.sin(np.radians(lat)))), dz=g(z * 0 + 500), invDz=g(z * 0 + np.float32(1 / 500)), z_frac=g(z / z.max()),
        z_mid=g(z), z_agl=g(z), lat_deg=np.full(n * n, lat) + np.arange(n * n) * 1e-4, lon_deg=np.full(n * n, -81.0), z_mid_np=z, z_agl_np=z)


def air(S, g, u=12.0, v=5.0, storm=None):
    cp, a = S.cp, S.cp.ones((g.nCells, g.nVert), "f")
    z = g.z_agl
    q = [a * 0 for _ in range(3)] if storm is None else [cp.asarray(storm.astype("f")) for _ in range(3)]
    sr, ss, sg = S.sol.q_to_s(*q)
    return NS(theta=300 + 0.004 * z, dth_dz=a * 0.004, dqv_dz=-a * 1e-6, u=a * u, v=a * v, w=a * 0, rho=1.1 * cp.exp(-z / 8500), temp=300 - 0.006 * z,
              qvs=0.02 * cp.exp(-z / 3000), qv=0.014 * cp.exp(-z / 3000), sr=sr, ss=ss, sg=sg, n0r=a * 8e6, n0g=a * 4e6, rhog=a * 400, hail=a * 0,
              z_bg_3d=a * 0, exner_sfc=a[:, 0], cloud_base=None, t2m=None, q2=None, u10=None, v10=None)


def run(S, g, bg, steps, monkeypatch, vr=None, **cfg):
    """The states of the window's first pass, and what the search returns."""
    seen, fwd = [], S.dyn.Mpas4DVarTrajectory.step_fwd

    def spy(self, st, *k, **kw):
        out = fwd(self, st, *k, **kw)
        seen.append((st, out))
        return out

    monkeypatch.setattr(S.dyn.Mpas4DVarTrajectory, "step_fwd", spy)
    c = S.sol.NL4DVarConfig(n_steps=steps, dt_sec=18.0, max_iters=1, w_nexrad_z=0.0, w_cloud_rh=0.0, w_core_dyn=0.0, w_asos=0.0, **cfg)
    got = S.sol.solve_nl4dvar_window(g, bg, [None, None], [None, vr], [0, steps], None, None, c)
    return seen, got


def beams(S, g, vr, cells):
    cp, c = S.cp, S.cp.asarray(cells.astype(np.int32))
    o = cp.ones(c.size, "f")
    return S.obs.RadarVrSlotObs(
        interp=S.obs.GpuObsInterp3D(int(c.size), g.nVert, c, c, c, o, o * 0, o * 0, c * 0 + 6, c * 0 + 7, o * 0.5, o * 0.5),
        vr_obs=o * np.float32(vr), inv_sigma=o / 2, weight=o, sin_az_cos_el=o, cos_az_cos_el=o * 0, sin_el=o * 0)


def test_the_wind_of_the_forecast_is_not_turned(S, monkeypatch):
    g = hexagons(S)
    seen, _ = run(S, g, air(S, g), 50, monkeypatch, beams(S, g, 12.0, np.arange(g.nCells)))
    end = seen[49][1]
    assert abs(float(end[0].mean()) - 12.0) < 0.01 and abs(float(end[1].mean()) - 5.0) < 0.01     # 1.1 and 0.5 m/s before


def test_a_storm_carried_by_the_wind_keeps_its_water(S, monkeypatch):
    g = hexagons(S)
    storm = np.zeros((g.nCells, g.nVert))
    storm[[300, 301, 324, 325], 8:14] = 1.0e-3
    seen, _ = run(S, g, air(S, g, storm=storm), 50, monkeypatch, beams(S, g, 12.0, np.arange(g.nCells)))
    total = lambda st: [float(S.cp.maximum(q - f, 0).sum()) for q, f in zip(st[5:], (S.sol.Q_EPS_R, S.sol.Q_EPS_S, S.sol.Q_EPS_G))]
    first, last = total(seen[0][0]), total(seen[49][1])
    assert first == pytest.approx([24 * 1e-3] * 3, rel=0.01)                                      # the state is the water, not its root
    assert last[1] > 0.99 * first[1]                                                              # snow: the others reach the ground


def test_the_gradient_belongs_to_the_cost(S, monkeypatch):
    """Through 20 steps with a storm in the air: along the gradient the cost falls as the gradient says."""
    g = hexagons(S)
    storm = np.zeros((g.nCells, g.nVert))
    storm[280:330, 4:16] = 1.0e-3
    bg, cells = air(S, g, storm=storm), np.arange(270, 340)
    echo = S.obs.RadarZSlotObs(interp=beams(S, g, 0, cells).interp, z_obs=S.cp.full(cells.size, 45.0, "f"), inv_sigma=S.cp.full(cells.size, 0.3, "f"),
                               weight=S.cp.ones(cells.size, "f"), is_clear_air=S.cp.zeros(cells.size, bool), n_echo=cells.size, n_clear=0)
    c = S.sol.NL4DVarConfig(n_steps=20, dt_sec=18.0, max_iters=1, w_nexrad_z=1.0, w_cloud_rh=0.0, w_core_dyn=0.0, w_asos=0.0)
    d = S.cp.asarray(np.random.default_rng(3).normal(size=8 * g.nCells * g.nVert).astype("f"))
    _, diag = S.sol.solve_nl4dvar_window(g, bg, [None, echo], [None, beams(S, g, 20.0, cells)], [0, 20], None, None, c, check_direction=d)
    best = min(s["rel_err"] for s in diag["grad_check"]["samples"] if s["judged"])
    assert best < 0.02, diag["grad_check"]


def test_the_named_spread_of_the_wind_is_the_spread(S, monkeypatch):
    """One wind report 10 m/s off, error 2 m/s, forecast error 2 m/s: the analysis meets it half way there, not at 2 %."""
    g, cell = hexagons(S), np.array([300])
    r = RECIPE["polish_2a"]
    c = S.sol.NL4DVarConfig(n_steps=0, dt_sec=18.0, max_iters=60, w_nexrad_z=0.0, w_cloud_rh=0.0, w_core_dyn=0.0, w_asos=0.0, freeze_hyd=True, huber_vr=100.0, cont_scale=0.0,
                            sigma_u=2.0, sigma_v=2.0, scales_dyn=tuple(tuple(x) for x in r["scales_dyn"]))
    an, _ = S.sol.solve_nl4dvar_window(g, air(S, g), [None], [beams(S, g, 22.0, cell)], [0], None, None, c)
    assert 3.0 < 0.5 * (an["du"][300, 6] + an["du"][300, 7]) < 6.0


def grid(S, g, comp, clear=True):
    cp, a = S.cp, S.cp.ones((g.nCells, g.nVert), "f")
    return NS(valid_mask=a, clear_mask=a * float(clear), echo_mask=a * 0, z_obs_3d=a * 0, comp_obs_2d=np.full(g.nCells, comp, "f"))


def humidity_push(S, g, m, z_bg, rh, **kw):
    cp, a = S.cp, S.cp.ones((g.nCells, g.nVert), "f")
    back = [a * 0 for _ in range(4)]
    s = S.sol.q_to_s(a * 0, a * 0, a * 0)
    S.obs.eval_mrms_3d_grid_and_cloud_rh(m, *s, a * np.float32(rh * 0.01), a * 0.01, a, a * 280, g.z_agl, a * 8e6, a * 4e6, a * 400, z_bg, *back, w_mrms_z=0.0, w_mrms_comp=0.0, w_cloud_rh=1.5, **kw)
    return S.cp.asnumpy(back[3])


def test_no_echo_is_not_dry_air(S):
    """Radar without echo says no rain. It took 2.8 mm of vapour from the air over Florida."""
    g = hexagons(S)
    a = S.cp.ones((g.nCells, g.nVert), "f")
    assert not humidity_push(S, g, grid(S, g, 0.0), a * 0, 0.95).any()                             # neither has a storm
    assert not humidity_push(S, g, grid(S, g, 20.0, clear=False), a * 25, 0.95).any()              # light rain in both


def test_a_storm_only_the_forecast_has_is_dried_to_the_air_around_it(S):
    g = hexagons(S)
    a = S.cp.ones((g.nCells, g.nVert), "f")
    z_bg = a * 0
    z_bg[300:310] = 40
    m = grid(S, g, 0.0)
    around = S.obs.quiet_air_humidity(m, a * 0.80, z_bg)
    assert float(around.min()) == pytest.approx(0.80, abs=1e-4)
    push = humidity_push(S, g, m, z_bg, 0.95, rh_around=around)
    assert (push[300:310, 5:16] > 0).all() and not np.delete(push, np.arange(300, 310), axis=0).any()
    assert not humidity_push(S, g, m, z_bg, 0.79, rh_around=around).any()


def test_passes_reach_as_far_in_kilometres_on_every_mesh(S):
    recipe = tuple(tuple(x) for x in RECIPE["stage_a"]["scales_dyn"])
    for km, factor in ((3.0, 1.0), (3.02, 1.0), (15.0, 1.0), (2.25, 16 / 9), (1.5, 4.0)):
        B = S.dyn.MultiScaleMpasB(hexagons(S, km=km), recipe)
        assert B.scales == tuple((w, int(round(kh * factor)), kv) for w, kh, kv in recipe), km
        assert B.like(((1.0, 7, 0),)).scales == ((1.0, 7, 0),)                                     # given counts are not made more again


def test_a_mesh_split_over_cards_counts_the_same_passes(S):
    """Each card knows only its own cells: the width is read from the counts of all of them."""
    area = np.concatenate([np.full(900, 1.95e6), np.full(300, 6.0e6)])                             # 1.5 km cells inside coarser ones
    parts, counts = [area[:300], area[300:]], []
    for p in parts:
        S.dyn.fine_cell_km(p, total=lambda n: counts.append(n) or n)
    assert [S.dyn.fine_cell_km(p, total=lambda n: sum(counts)) for p in parts] == [S.dyn.fine_cell_km(area)] * 2 == [1.5, 1.5]


def test_a_change_beyond_a_limit_stops_and_the_forecast_keeps_its_own(S):
    held = S.sol.held
    old = np.array([25.0, -14.0, 3.0, 0.0, 9.0])
    assert (held(old, np.zeros(5), -10.0, 10.5) == old).all()                                      # a change of nothing changes nothing
    assert held(old, np.array([4.0, -4.0, 4.0, 0.0, 4.0]), -10.0, 10.5).tolist() == [25.0, -14.0, 7.0, 0.0, 10.5]
    assert held(old, np.array([-4.0, 4.0, 0.0, 0.0, 0.0]), -10.0, 10.5).tolist() == [21.0, -10.0, 3.0, 0.0, 9.0]
    assert {k: v for k, v in RECIPE["write_limits"].items()} == {"w_ms": [-10.0, 10.5], "qr": 0.0036, "qs": 0.0024, "qg": 0.0036}


def test_one_report_in_two_spans_counts_once(S, tmp_path):
    g = hexagons(S)
    n, t = 40, T0.timestamp()
    with nc.Dataset(tmp_path / "radar_z.nc4", "w") as d:
        d.createDimension("n", n)
        m = d.createGroup("MetaData")
        for k, v in (("latitude", g.lat_deg[:n]), ("longitude", g.lon_deg[:n]), ("height", np.full(n, 3000.0)), ("dateTime", t - 20.0 * np.arange(n))):
            m.createVariable(k, "f8", ("n",))[:] = v
    count = lambda spans: S.obs.reports_used(tmp_path, g, S.obs.build_mpas_kdtree(g), "radar_z", spans)
    assert count([(t - 100, t)]) == 6 and count([(t - 100, t), (t - 200, t - 60)]) == 11 and count([]) == 0
