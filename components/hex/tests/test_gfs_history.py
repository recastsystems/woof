"""The GFS v17 history stream (woof.hex.gfs_history): the table covers the public diag table, and the bucket
operations (ave, rate, acc, max/min, hourly max, resets) are exact on known step series."""

import json

import numpy as np
import pytest

from woof.hex import gfs_history as g


def test_table_rows_and_owners():
    t = g.load_table()
    rows = t["rows"]
    assert len(rows) == 186
    assert [r["line"] for r in rows] == sorted(r["line"] for r in rows)
    names = [r["name"] for r in rows if not r["duplicate_of_earlier_line"]]
    assert len(names) == len(set(names)) == 185          # pressfc is written by lines 81 and 177
    for r in rows:
        assert r["op"] in ("inst", "ave", "acc", "rate", "max", "min", "derived")
        assert r["reset"] in ("none", "fhzero", "fhzero_b", "hourly")
        assert r["owner"]
        # printed in the file's gfs_absent attribute and the receipt: a physics component in words, never a build label
        assert " " in r["owner"] and "lane" not in r["owner"].lower(), r
    for name in ("prate_ave", "dswrf_ave", "tmax_max2m", "wind10m_max", "tmp2m", "ugrd10m", "u-gwd_ave"):
        assert name in names


def _fields(n, t2, u10, v10, sw, rain_total, rainc):
    return {"t2": np.full(n, t2), "q2": np.full(n, 0.01), "u10": np.full(n, u10), "v10": np.full(n, v10),
            "wind10m": np.full(n, np.hypot(u10, v10)), "sswdn": np.full(n, sw), "precip_total": np.full(n, rain_total),
            "rainc": np.full(n, rainc)}


def test_buckets_exact():
    settings = {"fhzero_hours": 1.0, "fhzero_b_hours": 0.0, "hourly_seconds": 3600.0}
    s = g.GfsHistory(np, n_cells=3, settings=settings)
    dt = 600.0
    s.seed(_fields(3, 290.0, 0.0, 0.0, 0.0, 0.0, 0.0), t_seconds=0.0)
    out0, _ = s.take(0.0)
    assert out0["prate_ave"][0] == 0.0 and out0["tmp2m"][0] == 290.0
    t2s = [291, 295, 289, 293, 292, 290]        # hour 1
    sws = [100, 200, 300, 400, 500, 600]
    total = 0.0
    for i in range(6):
        total += 1.2
        s.update(_fields(3, t2s[i], 3.0 * (i == 2), 4.0 * (i == 2), sws[i], total, total / 2), t_seconds=dt * (i + 1),
                 dt_seconds=dt)
    out1, _ = s.take(3600.0)
    assert out1["tmax_max2m"][0] == 295 and out1["tmin_min2m"][0] == 289
    assert out1["dswrf_ave"][0] == pytest.approx(350.0)
    assert out1["prate_ave"][0] == pytest.approx(7.2 / 3600.0)          # mm == kg m-2
    assert out1["prateb_ave"][0] == pytest.approx(7.2 / 3600.0)
    assert out1["cnvprcp"][0] == pytest.approx(3.6)
    assert out1["wind10m_max"][0] == pytest.approx(5.0)
    assert out1["u10m_max"][0] == 3.0 and out1["v10m_max"][0] == 4.0
    assert out1["tprcp"][0] == pytest.approx(1.2e-3)
    # hour 2: bucket a was reset after the hour-1 frame; bucket b runs from the start
    for i in range(6):
        total += 0.6
        s.update(_fields(3, 280.0, 1.0, 0.0, 50.0, total, total / 2), t_seconds=3600.0 + dt * (i + 1), dt_seconds=dt)
    out2, _ = s.take(7200.0)
    assert out2["tmax_max2m"][0] == 280.0
    assert out2["dswrf_ave"][0] == pytest.approx(50.0)
    assert out2["prate_ave"][0] == pytest.approx(3.6 / 3600.0)
    assert out2["prateb_ave"][0] == pytest.approx(10.8 / 7200.0)
    assert out2["wind10m_max"][0] == pytest.approx(1.0)


def test_six_hour_bucket_keeps_running():
    settings = {"fhzero_hours": 6.0, "fhzero_b_hours": 0.0, "hourly_seconds": 3600.0}
    s = g.GfsHistory(np, n_cells=1, settings=settings)
    s.seed(_fields(1, 290.0, 0, 0, 0, 0, 0), t_seconds=0.0)
    for h in range(1, 3):
        s.update(_fields(1, 290.0 + 10 * (h == 1), 0, 0, 100.0 * h, 0, 0), t_seconds=3600.0 * h, dt_seconds=3600.0)
        out, _ = s.take(3600.0 * h)
    assert out["tmax_max2m"][0] == 300.0                 # the 0-6 h maximum still holds hour 1
    assert out["dswrf_ave"][0] == pytest.approx(150.0)


def test_frame_rows():
    nlev, n = 3, 2
    z = np.array([[0.0, 100.0], [100.0, 300.0], [300.0, 600.0], [600.0, 1000.0]])
    a = {"theta": np.full((nlev, n), 300.0), "pressure": np.full((nlev, n), 1.0e5), "qv": np.full((nlev, n), 0.01),
         "rho": np.full((nlev, n), 1.0), "w": np.ones((nlev + 1, n)), "u_zonal": np.full((nlev, n), 3.0),
         "v_meridional": np.full((nlev, n), 4.0), "u10": np.full(n, 3.0), "v10": np.full(n, 4.0),
         "smois": np.full((4, n), 0.3), "tslb": np.full((4, n), 280.0)}
    out = g.frame_rows(a, z)
    assert out["tmp"][0, 0] == pytest.approx(300.0)
    assert out["spfh"][0, 0] == pytest.approx(0.01 / 1.01)
    assert out["pwat"][0] == pytest.approx(0.01 * 100.0 * 1.0 + 0.01 * 200 + 0.01 * 300)
    assert out["delz"][0, 1] == pytest.approx(-200.0)
    assert out["f10m"][0] == pytest.approx(1.0)
    assert out["soilm"][0] == pytest.approx(0.3 * 2.0 * 1000.0)


def test_written_temperature_is_the_models_own():
    """MPAS: cp = 7/2 rgas = 1004.5 (mpas_constants.F). 1003 wrote air 0.08 K too cold at 500 hPa, 0.45 K at 10 hPa."""
    p = np.array([85000.0, 50000.0, 25000.0, 1000.0, 100.0, 10.0])[:, None]
    t = np.array([280.0, 253.0, 222.0, 227.0, 265.0, 235.0])[:, None]
    out = g.frame_rows({"theta": t * (1.0e5 / p) ** (2.0 / 7.0), "pressure": p}, None)
    assert np.abs(out["tmp"] - t).max() < 1.0e-3


def test_the_lowest_height_is_above_the_ground():
    """The breakage: hgt_hyblev1 was the height above the sea, 1,621 m over Denver for a layer middle 12 m up. GFS's
    zlvl is the layer's height above the ground."""
    ground = np.array([0.0, 1609.0, 2850.0])
    zgrid = np.stack([ground, ground + 24.0, ground + 60.0])
    out = g.frame_rows({}, zgrid)
    np.testing.assert_allclose(out["hgt_hyblev1"], 12.0, atol=1e-4)


def test_write_frame_names_absent_rows(tmp_path):
    pytest.importorskip("netCDF4")
    t = g.load_table()
    receipt = g.write_frame(tmp_path / "gfs-sfcf.x.nc", step_rows={"tmp2m": np.full(2, 290.0, np.float32)},
                            arrays={}, zgrid=None, lat=np.zeros(2), lon=np.zeros(2), ter=np.zeros(2),
                            xtime="2024-05-21_01:00:00", lead_hours=1.0, table=t, found={}, settings=t["settings"])
    assert "tmp2m" in receipt["present"] and "hgtsfc" in receipt["present"]
    absent = {a["name"]: a["owner"] for a in receipt["absent"]}
    assert absent["o3mr"] == "ozone and water-vapour photochemistry"
    assert absent["tref"] == "sea-surface skin temperature (NSST)"
    assert len(receipt["present"]) + len(receipt["absent"]) == 185


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(g.ENV, raising=False)
    assert g.for_arwen(np, n_cells=4) is None


def test_gfs_history_suite_row_key_and_env_override(monkeypatch):
    """Item #9: gfs_v17 suite row arms GFS history without WOOF_HEX_GFS_HISTORY=1; env var overrides."""
    from woof.hex import physics_suites
    assert physics_suites.suite_gfs_history("gfs_v17") is True
    assert physics_suites.suite_gfs_history("tempo_edmf") is False
    assert physics_suites.suite_gfs_history(None) is False

    monkeypatch.delenv(g.ENV, raising=False)
    assert g.enabled(suite_enabled=True) is True
    assert g.enabled(suite_enabled=False) is False
    assert g.enabled() is False

    # Explicit env var 0 overrides suite key off; 1 overrides any suite on.
    monkeypatch.setenv(g.ENV, "0")
    assert g.enabled(suite_enabled=True) is False
    monkeypatch.setenv(g.ENV, "1")
    assert g.enabled(suite_enabled=False) is True


def _series(n, steps, seed=11):
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    out = []
    for _ in range(steps + 1):
        total = total + rng.random(n)
        u10, v10 = rng.normal(0, 5, n), rng.normal(0, 5, n)
        out.append({"t2": 280.0 + 20 * rng.random(n), "q2": 0.02 * rng.random(n), "u10": u10, "v10": v10,
                    "wind10m": np.hypot(u10, v10), "sswdn": 900 * rng.random(n), "hfx": rng.normal(20, 30, n),
                    "lh": rng.normal(80, 40, n), "precip_total": total.copy(), "rainc": total / 3,
                    "rainnc": total * 2 / 3})
    return out


def _run(stream, series, frames, dt, steps, start=0, seed=True):
    rows = {}
    if seed:
        stream.seed(series[start], t_seconds=start * dt)
    for k in range(start + 1, steps + 1):
        stream.update(series[k], t_seconds=k * dt, dt_seconds=dt)
        if k in frames:
            rows[k] = stream.take(k * dt)[0]
    return rows


def test_resumed_stream_continues_the_checkpointed_buckets():
    # The 120 km gfs_v17 restart check's shape: 720 s steps, a frame every 3 steps, a checkpoint at step 9 (1.8 h),
    # 1 h buckets (a frame that is not on the hour leaves the bucket running across the resume).
    settings = {"fhzero_hours": 1.0, "fhzero_b_hours": 0.0, "hourly_seconds": 3600.0}
    n, dt, steps, ck = 4, 720.0, 15, 9
    frames = {3, 6, 9, 12, 15}
    series = _series(n, steps)
    straight = _run(g.GfsHistory(np, n_cells=n, settings=settings), series, frames, dt, steps)
    first = g.GfsHistory(np, n_cells=n, settings=settings)
    _run(first, series, frames, dt, ck)
    import pickle
    payload = pickle.loads(pickle.dumps(g.export_stream(first)))
    resumed = g.GfsHistory(np, n_cells=n, settings=settings)
    resumed.seed(series[ck], t_seconds=ck * dt)
    g.restore_stream(resumed, payload)
    after = _run(resumed, series, frames, dt, steps, start=ck, seed=False)
    assert set(after) == {12, 15}
    for k in after:
        assert set(after[k]) == set(straight[k])
        for name in straight[k]:
            assert np.array_equal(after[k][name], straight[k][name]), (k, name)
    # without the carried state the buckets start again at the resume, and the rows differ
    fresh = g.GfsHistory(np, n_cells=n, settings=settings)
    g.restore_stream(fresh, None)
    old = _run(fresh, series, frames, dt, steps, start=ck)
    assert not np.array_equal(old[12]["prateb_ave"], straight[12]["prateb_ave"])
    assert not np.array_equal(old[12]["tmax_max2m"], straight[12]["tmax_max2m"])


def test_resume_with_other_bucket_lengths_stops_the_stream_not_the_forecast():
    a = g.GfsHistory(np, n_cells=2, settings={"fhzero_hours": 1.0, "fhzero_b_hours": 0.0, "hourly_seconds": 3600.0})
    a.seed(_series(2, 1)[0], t_seconds=0.0)
    b = g.GfsHistory(np, n_cells=2, settings={"fhzero_hours": 6.0, "fhzero_b_hours": 0.0, "hourly_seconds": 3600.0})
    g.restore_stream(b, g.export_stream(a))
    assert b.error is not None and "bucket" in b.error
