# SPDX-License-Identifier: Apache-2.0
"""--radar-winds volume: a scan is unfolded with the wind found in the scan itself, whatever the model says or without one."""
from __future__ import annotations

import datetime as dt
import sys

import numpy as np
import pytest

from radar_volumes import AZ, volume
from woof_rda.obs import build_cycle_obs as C
from woof_rda.obs import radar_3d_obs_builder as B

BOX = (33.0, 37.6, -100.0, -94.6)
UTC = dt.timezone.utc
ALT = 370.0
NOON = dt.datetime(2025, 5, 8, 18, tzinfo=UTC).timestamp()
NIGHT = dt.datetime(2025, 10, 8, 4, tzinfo=UTC).timestamp()              # 23 h local time, October
LIMIT = 28.0                                                              # of the made-up volumes, m/s


def jet(z):
    """10 m/s from the south near the ground, turning to 65 m/s from the southwest at 10 km: folded twice at this limit."""
    f = np.clip(z / 10000.0, 0.0, 1.0)
    return 46.0 * f, 10.0 + 36.0 * f


def rain(wind=jet, rho=0.99, dbz=30.0, top=12000.0, pair=None):
    def fields(el, r):
        rng = np.random.default_rng(int(10 * el))
        s, h = r * np.cos(np.radians(el)), r * np.sin(np.radians(el)) + r * r / (2 * B.R_EFF_M)
        az = np.radians(AZ)[:, None]
        u, v = wind(h)
        vel = (u * np.sin(az) + v * np.cos(az)) * np.cos(np.radians(el)) + rng.normal(0.0, 0.7, (360, r.size))
        if pair is not None:                                              # a vortex: (east m, north m, speed, radius m)
            x, y, top_speed, core = pair
            dx, dy = s * np.sin(az) - x, s * np.cos(az) - y
            q = top_speed * core / np.maximum(core * core, dx * dx + dy * dy) ** 1.0
            vel = vel + q * (-dy * np.sin(az) + dx * np.cos(az))
        folded = (vel + LIMIT) % (2 * LIMIT) - LIMIT
        there = np.where(h < top, 1.0, np.nan) * np.ones((360, 1))
        return {"REF": there * dbz, "VEL": there * folded, "SW": there * 2.0, "RHO": there * np.where(rng.random((360, r.size)) < 0.8, rho, 0.97)}
    return fields


def hrrr(u, v):
    la, lo, z = np.linspace(32, 39, 5), np.linspace(-101, -93, 5), np.linspace(0.0, 15000.0, 31)
    g = np.ones((1, 5, 5))
    f = [np.broadcast_to(np.asarray(q, float), z.shape)[:, None, None] * g for q in (u(z), v(z))]
    return B.WindBackground3D(z, lats=la, lons=lo, u_grid=f[0], v_grid=f[1], source="HRRR")


def reports(t, fields, bg=None, how="volume", sweeps=None):
    dec = volume("KXXX", 35.3, -97.3, ALT, t + 60.0, fields)
    dec.sweeps = dec.sweeps[:sweeps]
    return C._decoded_to_vol_result(dec, *BOX, 3.0, 500.0, t, t + 900.0, bg, radar_winds=how)


def wrong(r, wind=jet):
    """Share of the reports more than 10 m/s off the wind they were made from, and their number."""
    q = r["vr"]
    u, v = wind(q["height"] - ALT)
    e = q["radialVelocity"] - (u * q["sinAzimuthCosTilt"] + v * q["cosAzimuthCosTilt"])
    return float(np.mean(np.abs(e) > 10.0)), len(e)


@pytest.mark.parametrize("sweeps", [None, 6, 2], ids=["whole scan", "six sweeps", "two sweeps"])
@pytest.mark.parametrize("bg", [None, hrrr(lambda z: jet(z)[0], lambda z: jet(z)[1]), hrrr(lambda z: -jet(z)[0], lambda z: -jet(z)[1])],
                         ids=["no model wind", "a good one", "one that blows the other way"])
def test_a_strong_jet_is_unfolded_whatever_the_model_says(bg, sweeps):
    r = reports(NOON, rain(), bg, sweeps=sweeps)
    bad, n = wrong(r)
    assert n > 3000 and bad < 0.005
    assert r["found_wind"]["facts"]["sweeps"] == (sweeps or 14)


def test_a_tornado_keeps_both_its_sides():
    pair = (15000.0, 30000.0, 55.0, 900.0)
    q = reports(NOON, rain(pair=pair), sweeps=1)["vr"]
    dec = volume("KXXX", 35.3, -97.3, ALT, NOON + 60.0, rain(pair=pair))
    from woof_rda.obs.volume_wind import clean_volume
    v = clean_volume(dec).speeds[id(dec.sweeps[0])]
    near = np.hypot(np.outer(np.sin(np.radians(AZ)), 250.0 + 500.0 * np.arange(v.shape[1])) - pair[0],
                    np.outer(np.cos(np.radians(AZ)), 250.0 + 500.0 * np.arange(v.shape[1])) - pair[1]) < 2500.0
    assert np.nanmax(v[near]) - np.nanmin(v[near]) > 70.0 and len(q["radialVelocity"]) > 1000


def test_birds_go_out_at_night_without_a_model_wind_and_insects_stay_by_day():
    calm = lambda z: (3.0 + 0 * z, -9.0 + 0 * z)
    fly = rain(calm, rho=0.80, dbz=15.0, top=2000.0)
    assert len(reports(NIGHT, fly)["vr"]["radialVelocity"]) < 0.05 * len(reports(NOON, fly)["vr"]["radialVelocity"])
    bad, n = wrong(reports(NIGHT, rain(calm, top=2000.0)), calm)          # rain of the same night
    assert n > 1000 and bad < 0.005


def test_the_echo_and_the_default_are_not_touched():
    f, bg = rain(), hrrr(lambda z: jet(z)[0], lambda z: jet(z)[1])
    a, b = reports(NOON, f, bg, how="model"), reports(NOON, f, bg)
    dec = volume("KXXX", 35.3, -97.3, ALT, NOON + 60.0, f)
    c = C._decoded_to_vol_result(dec, *BOX, 3.0, 500.0, NOON, NOON + 900.0, bg)
    for k, x in a["z"].items():
        assert np.array_equal(x, b["z"][k]), k
    for k, x in a["vr"].items():
        assert np.array_equal(x, c["vr"][k]), k
    assert a["found_wind"] is None and b["dealiasing"]["wind_bg_source"] == "volume, HRRR as one guess"


def test_no_other_name_is_taken():
    with pytest.raises(ValueError, match="radar_winds"):
        reports(NOON, rain(), how="vad")


def test_the_command_hands_it_on(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(C, "build_archive_cycle_obs", lambda **k: got.update(k) or {})
    line = ["build-obs", "--t0", "2025-03-15T19:00:00Z", "--bounds=-94,-82,31,40", "--out-dir", str(tmp_path)]
    for more, want in (([], "model"), (["--radar-winds", "volume"], "volume")):
        monkeypatch.setattr(sys, "argv", line + more)
        assert C.main() == 0 and got["radar_winds"] == want
    # A live order takes the wind of the scan itself unless told otherwise.
    monkeypatch.setattr(C, "collect_live_cycle_obs", lambda **k: got.update(k) or {})
    for more, want in (([], "volume"), (["--radar-winds", "model"], "model")):
        monkeypatch.setattr(sys, "argv", line + ["--live-chunks"] + more)
        assert C.main() == 0 and got["radar_winds"] == want
    C._init_worker("", "volume")
    try:
        assert C._WORKER_WINDS == {"radar_winds": "volume"}
    finally:
        C._WORKER_WINDS.clear()


def test_no_more_processes_than_the_memory_carries(monkeypatch):
    from woof_rda.obs import build_cycle_obs as b
    page = {"text": "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n"}
    monkeypatch.setattr(b.Path, "read_text", lambda self, *a, **k: page["text"])
    assert b.workers_that_fit(29, "volume") == 7           # 24 GiB free
    assert b.workers_that_fit(3, "volume") == 3
    assert b.workers_that_fit(29, "model") == 29
    page["text"] = "MemAvailable: 1048576 kB\n"
    assert b.workers_that_fit(29, "volume") == 1
