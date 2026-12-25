"""Radial winds unfolded against the wind of the run's own files, and the check of each report against the first guess."""
from __future__ import annotations

import datetime as dt
import struct
import sys
from types import ModuleType, SimpleNamespace as NS

import netCDF4 as nc
import numpy as np
import pytest

from test_radar_wind_operator import mesh, unit                                       # noqa: F401 (the fixture)
from woof_rda.errors import RefusedInputError
from woof_rda.obs import build_cycle_obs as B
from woof_rda.obs.radar_3d_obs_builder import _dealias_sweep_vr, write_obs_group_nc4
from woof_rda.obs.start_wind import wind_from_files

BOX = dict(south=34.0, north=36.0, west=-99.0, east=-97.0)
UTC = dt.timezone.utc


def hex_file(path, when, east=1.0, north=0.5, cells=True, edges=True):
    """Hexagons 4 km apart; the wind is ``east`` and ``north`` m/s for each km of height, the ground 1 km high in the west."""
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(34.4, 35.6, 0.036), np.arange(-98.6, -97.4, 0.044), indexing="ij"))
    n = lat.size
    ground = np.where(lon < -98.0, 1000.0, 200.0)
    zf = ground[:, None] + (20000.0 - ground[:, None]) * (np.arange(41) / 40.0) ** 1.5
    km = 0.0005 * (zf[:, 1:] + zf[:, :-1])
    angle = np.tile(np.radians([10.0, 70.0, 130.0, 190.0, 250.0, 310.0]), n)
    with nc.Dataset(path, "w") as ds:
        for k, v in dict(Time=1, nCells=n, nEdges=6 * n, maxEdges=7, nVertLevels=40, nVertLevelsP1=41, StrLen=64).items():
            ds.createDimension(k, v)

        def put(name, dims, v, t="f4"):
            ds.createVariable(name, t, dims)[:] = v
        put("latCell", ("nCells",), np.radians(lat))
        put("lonCell", ("nCells",), np.radians(lon) % (2 * np.pi))
        put("zgrid", ("nCells", "nVertLevelsP1"), zf)
        put("xtime", ("Time", "StrLen"), np.array([list(when.strftime("%Y-%m-%d_%H:%M:%S").ljust(64))], "S1"), "S1")
        if edges:
            put("nEdgesOnCell", ("nCells",), np.full(n, 6), "i4")
            put("edgesOnCell", ("nCells", "maxEdges"), np.c_[np.arange(6 * n).reshape(n, 6) + 1, np.zeros(n)], "i4")
            put("angleEdge", ("nEdges",), angle)
            put("u", ("Time", "nEdges", "nVertLevels"), np.repeat(km, 6, 0) * (east * np.cos(angle) + north * np.sin(angle))[:, None])
        if cells:
            put("uReconstructZonal", ("Time", "nCells", "nVertLevels"), km * east if not edges else 0.0 * km)
            put("uReconstructMeridional", ("Time", "nCells", "nVertLevels"), km * north if not edges else 0.0 * km)
    return path


def wps_file(path, when, kind=0):
    rec = lambda b: struct.pack(">i", len(b)) + b + struct.pack(">i", len(b))
    out = b""
    for level, h in ((100000.0, 100.0), (85000.0, 1500.0), (70000.0, 3000.0), (50000.0, 5600.0), (30000.0, 9000.0), (10000.0, 16000.0), (200100.0, 0.0)):
        for name, v in (("UU", h / 1000.0), ("TT", 280.0), ("VV", 0.5 * h / 1000.0), ("GHT", h)):
            head = when.strftime("%Y-%m-%d_%H:%M:%S").encode().ljust(24) + bytes(36) + name.encode().ljust(9) + bytes(71)
            out += rec(struct.pack(">i", 5)) + rec(head + struct.pack(">f3i", level, 41, 33, kind))
            out += rec(b"SWCORNER" + struct.pack(">5f", 31.0, -103.0, 0.25, 0.25, 6371.2)) + rec(bytes(4)) + rec(np.full(41 * 33, v, ">f4").tobytes())
    path.write_bytes(out)
    return path


def at(bg, lat, lon, h):
    return np.array([float(x[0]) for x in bg.eval_uv(*(np.array([float(q)]) for q in (lat, lon, h)))])


@pytest.mark.parametrize("what", ["edges", "cells", "wps"])
def test_the_wind_of_a_file_at_its_place_and_height(tmp_path, what):
    t = dt.datetime(2025, 3, 15, 1, tzinfo=UTC)
    f = wps_file(tmp_path / "FILE", t) if what == "wps" else hex_file(tmp_path / "start.nc", t, edges=what == "edges")
    bg = wind_from_files([f], t + dt.timedelta(minutes=37), **BOX)
    for lat, lon, h in ((35.0, -98.4, 2500.0), (35.2, -97.7, 6000.0), (34.1, -98.9, 9000.0)):     # the last one lies outside the hexagons
        np.testing.assert_allclose(at(bg, lat, lon, h), [h / 1000.0, h / 2000.0], atol=0.08)
    assert np.isfinite(bg.u_grid).all() and f.name in bg.source and "2025-03-15_01" in bg.source


def test_two_files_are_averaged_by_time_and_a_file_of_another_day_is_refused(tmp_path):
    t = dt.datetime(2025, 3, 15, 1, tzinfo=UTC)
    a, b = hex_file(tmp_path / "a.nc", t, east=2.0), hex_file(tmp_path / "b.nc", t + dt.timedelta(hours=1), east=6.0)
    bg = wind_from_files([b, a], t + dt.timedelta(minutes=15), **BOX)
    np.testing.assert_allclose(at(bg, 35.0, -98.4, 5000.0), [15.0, 2.5], atol=0.1)
    with pytest.raises(RefusedInputError, match="more than 3 hours"):
        wind_from_files([a], t + dt.timedelta(days=1), **BOX)
    with pytest.raises(RefusedInputError, match="no cell over"):
        wind_from_files([a], t, south=44.0, north=46.0, west=-99.0, east=-97.0)
    with pytest.raises(RefusedInputError, match="latitude-longitude"):
        wind_from_files([wps_file(tmp_path / "lambert", t, kind=3)], t, **BOX)


def test_named_files_come_before_hrrr(tmp_path):
    class NoDownload:
        def get(self, *a, **k):
            raise AssertionError("HRRR was asked for")
    t = dt.datetime(2025, 3, 15, 1, tzinfo=UTC)
    npz = B.wind_for_dealiasing(NoDownload(), tmp_path / "raw", t, t + dt.timedelta(minutes=15), (-99.0, -97.0, 34.0, 36.0), True,
                                [hex_file(tmp_path / "start.nc", t)])
    assert npz.is_file()
    assert B.wind_for_dealiasing(NoDownload(), tmp_path, t, t, (-99.0, -97.0, 34.0, 36.0), False) is None


def test_a_wind_of_two_folding_speeds_comes_out_right(tmp_path):
    """57 m/s at 8 km measured with 26 m/s: the start's wind, 8 m/s too weak, still names the fold."""
    t = dt.datetime(2025, 3, 15, 1, tzinfo=UTC)
    bg = wind_from_files([hex_file(tmp_path / "s.nc", t, east=6.0, north=3.0)], t, **BOX)
    az = np.arange(0.5, 360.0)
    h = np.broadcast_to(np.linspace(1500.0, 8000.0, 200), (360, 200))
    toward = lambda k: k * h / 1000.0 * (6.4 * np.sin(np.radians(az)) + 3.2 * np.cos(np.radians(az)))[:, None]
    true, vn = toward(1.0) , np.full(360, 26.0)
    raw = (true + 26.0) % 52.0 - 26.0
    u, v = bg.eval_uv(np.full(h.shape, 35.0), np.full(h.shape, -98.4), h)
    guess = u * np.sin(np.radians(az))[:, None] + v * np.cos(np.radians(az))[:, None]
    out, _ = _dealias_sweep_vr(raw, np.ones(h.shape, bool), guess, vn, az)
    assert np.abs(true).max() > 52.0 and np.abs(out - true).max() < 0.01


def west_wind_of_30(path, geom):
    with nc.Dataset(path, "w") as ds:
        for name, n in (("Time", 1), ("nCells", geom.nCells), ("nVertLevels", 80)):
            ds.createDimension(name, n)
        for name, v in dict(theta=300.0, rho=1.0, qv=0.0, uReconstructZonal=30.0, uReconstructMeridional=0.0).items():
            ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[:] = v


def test_a_report_a_fold_away_from_the_first_guess_is_left_out(mesh, tmp_path):
    geom, tree = mesh
    west_wind_of_30(tmp_path / "start.nc", geom)
    vr = np.array([33.0, 33.0 - 2 * 25.0, 2.0, 33.0 - 2 * 33.0])                       # right, a fold off, outflow of a storm, a fold off
    one = np.ones(4, "f4")

    def write(extra):
        write_obs_group_nc4(
            tmp_path / "radar_vr.nc4",
            {**{k: (np.asarray(v, "f4"), "") for k, v in dict(latitude=39.2 * one, longitude=-105.6 * one, height=6000.0 * one, sinTilt=0.02 * one,
                stationElevation=1700 * one, sinAzimuthCosTilt=one, cosAzimuthCosTilt=0 * one, **extra).items()},
             "dateTime": (np.full(4, 1000), "seconds since 1970-01-01T00:00:00Z"), "stationIdentification": (np.array(["KFTG"] * 4, dtype=object), "")},
            {"radialVelocity": (vr, one, "m s-1")})
        return unit.load_nexrad_window_slots(tmp_path, geom, tree, [1000.0], start_nc=tmp_path / "start.nc")[1][0].vr_obs
    np.testing.assert_allclose(write(dict(nyquistVelocity=[25.0, 25.0, 25.0, 33.0])), vr[[0, 2]])
    np.testing.assert_allclose(write({}), vr[[0, 2]])                                    # a file of before: 35 m/s


def test_a_wind_profile_level_far_from_the_first_guess_is_left_out(mesh, tmp_path, monkeypatch):
    from woof_rda.engines.fourdvar import runner
    geom, tree = mesh
    west_wind_of_30(tmp_path / "start.nc", geom)
    cp, ops = ModuleType("cupy"), ModuleType("ops")
    cp.asarray, cp.float32 = (lambda a, dtype=None: np.asarray(a, dtype)), np.float32
    cp.full, cp.ones, cp.zeros = np.full, np.ones, np.zeros
    for name in ("DenseSurfaceObs", "GoesGlmSlotObs", "UpperAir3DObs"):
        setattr(ops, name, lambda **kw: NS(**kw))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setitem(sys.modules, "woof_rda.engines.fourdvar.all7_obs_operators_gpu", ops)
    t0 = dt.datetime(2024, 5, 26, 2, 45, tzinfo=UTC)
    u = np.array([34.0, -1.0, 24.0, -2.0, 41.0])                        # Dyess, 26 May 2024: the heights where the echoes stand still give no wind
    np.savez(tmp_path / "vad_winds_20240526_0245Z.npz", epoch=np.full(5, t0.timestamp() - 600.0), qc_flag=np.zeros(5, int), u=u, v=np.array([5.0, -1.0, -8.0, -1.0, 6.0]),
             lat=np.full(5, 39.0), lon=np.full(5, -106.0), z_msl=np.linspace(5000.0, 9000.0, 5), se_u=np.full(5, 1.5), se_v=np.full(5, 1.5))
    slots = [t0.timestamp() - 900.0, t0.timestamp()]
    read = lambda **kw: np.concatenate([s.u_obs for s in runner._load_optional_aux_obs(tmp_path, geom, tree, slots[0], t0, slots, {}, 1.0, 1.0, **kw)["vad_s1"] if s is not None])
    np.testing.assert_allclose(read(), u)
    np.testing.assert_allclose(read(start_nc=tmp_path / "start.nc"), u[[0, 2, 4]])
