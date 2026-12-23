"""The radar receipt names the wind each volume was unfolded against, and a missing HRRR background is said."""
from __future__ import annotations

import builtins
import datetime as dt

import numpy as np

from woof_rda.obs import build_cycle_obs as obs
from woof_rda.obs.radar_3d_obs_builder import GridSpec3D

T0 = dt.datetime(2026, 4, 1, 0, 0, tzinfo=dt.timezone.utc)
BOX = (34.0, 36.0, -99.0, -97.0)


class _Session:
    def __init__(self, status):
        self.status = status

    def get(self, url, **_):
        return type("R", (), {"status_code": self.status, "text": ""})()


def _volume(icao, source, t=100.0):
    z = {k: np.array([v], dtype=np.float64) for k, v in
         dict(latitude=35.0, longitude=-98.0, height=1500.0, dateTime=t, reflectivity=40.0).items()}
    vr = {k: np.zeros(0) for k in (
        "latitude", "longitude", "height", "stationElevation", "beamAzimuthAngle", "beamTiltAngle", "sinTilt",
        "cosAzimuthCosTilt", "sinAzimuthCosTilt", "dateTime", "stationIdentification", "radialVelocity", "error")}
    return {"icao": icao, "lat": 35.0, "lon": -98.0, "alt_m": 300.0, "min_el": 0.5, "max_el": 19.5, "z": z, "vr": vr,
            "dealiasing": {"wind_bg_source": source}}


def _source(volumes, t_s=0.0, t_e=900.0):
    grid = GridSpec3D(south=BOX[0], north=BOX[1], west=BOX[2], east=BOX[3], dx_km=3.0, dz_m=500.0,
                      z_min_m=500.0, z_max_m=15000.0, dt_sec=120)
    res = obs.assemble_window_from_volume_results(volumes, grid=grid, t_s=t_s, t_e=t_e)
    return res["dealiasing"]["wind_bg_source"]


def test_the_receipt_names_every_background_its_volumes_used():
    hrrr = "HRRR_20260401_00Z_F000_3D"
    assert _source([_volume("KTLX", hrrr), _volume("KFDR", hrrr)]) == hrrr
    assert _source([_volume("KTLX", hrrr), _volume("KFDR", "auto_vad")]) == f"{hrrr}+auto_vad"


def test_a_window_with_no_volume_names_no_background():
    """It read VAD_or_HRRR_3D, whichever was used, or neither."""
    assert _source([_volume("KTLX", "auto_vad", t=5000.0)]) == "none"


def test_a_missing_hrrr_file_is_said_in_one_line(tmp_path, capsys):
    assert obs.try_build_hrrr_wind_bg(_Session(404), tmp_path, T0, *BOX) is None
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "2026-04-01 00Z: HTTP 404; 2026-03-31 23Z: HTTP 404" in err


def test_a_missing_decoder_is_said_in_one_line(tmp_path, capsys, monkeypatch):
    real = builtins.__import__

    def without(name, *a, **k):
        if name == "eccodes":
            raise ImportError("no eccodes here")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", without)
    assert obs.try_build_hrrr_wind_bg(_Session(200), tmp_path, T0, *BOX) is None
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "no eccodes here" in err and "own volume" in err


def _lambert_xy(lat, lon, lov=-97.5, lat0=38.5):
    """Lambert conformal, tangent at 38.5 N, on a sphere of radius 1: HRRR's grid."""
    n = np.sin(np.radians(lat0))
    f = np.cos(np.radians(lat0)) * np.tan(np.pi / 4 + np.radians(lat0) / 2) ** n / n
    r = f / np.tan(np.pi / 4 + np.radians(lat) / 2) ** n
    a = n * np.radians(lon - lov)
    return r * np.sin(a), -r * np.cos(a)


def test_the_hrrr_wind_is_turned_to_true_north(tmp_path, monkeypatch):
    """HRRR holds the wind along its own grid. 19 Dec 2026, 18:42Z, Norfolk's radar: 819 of 4,563 superobs unfolded to a
    wrong fold (median 23.4 m/s off) against the unturned wind, and the mean departure went from -0.56 to -4.06 m/s."""
    import sys
    import types

    lat, lon = np.meshgrid(np.arange(33.0, 40.0, 0.25), np.arange(-80.0, -72.0, 0.25), indexing="ij")
    ue, ve = np.full(lat.shape, 30.0), np.full(lat.shape, 25.0)                 # the true wind
    h = 1e-4
    x0, y0 = _lambert_xy(lat, lon)
    xe, ye = _lambert_xy(lat, lon + h)
    xn, yn = _lambert_xy(lat + h, lon)
    east, north = (np.hypot(xe - x0, ye - y0), np.hypot(xn - x0, yn - y0))
    ug = ue * (xe - x0) / east + ve * (xn - x0) / north                         # along the grid's own axes
    vg = ue * (ye - y0) / east + ve * (yn - y0) / north
    fields = {"U": ug, "V": vg}
    keys = dict(uvRelativeToGrid=1, gridType="lambert", LoVInDegrees=262.5, Latin1InDegrees=38.5, Latin2InDegrees=38.5,
                Ni=lat.shape[1], Nj=lat.shape[0])
    fake = types.SimpleNamespace(
        codes_new_from_message=lambda b: b.decode(), codes_get=lambda m, k: keys[k], codes_release=lambda m: None,
        codes_get_values=lambda m: fields[m[0]].ravel().copy(),
        codes_get_array=lambda m, k: (lat if k == "latitudes" else lon + 360.0).ravel(),
    )
    monkeypatch.setitem(sys.modules, "eccodes", fake)
    rows = [(v, mb) for mb in obs.HRRR_WIND_LEVELS_MB for v in ("UGRD", "VGRD")]
    idx = "\n".join(f"{i + 1}:{i}:d:{v}:{mb} mb:anl:" for i, (v, mb) in enumerate(rows))

    class Session:
        def get(self, url, headers=None, **_):
            at = 0 if headers is None else int(headers["Range"][6:].split("-")[0])
            return types.SimpleNamespace(status_code=200, text=idx, content=rows[at][0].encode())

    path = obs.try_build_hrrr_wind_bg(Session(), tmp_path, T0, 35.0, 38.0, -78.0, -74.0)
    got = np.load(path)
    # nearest HRRR point on a 0.1 degree grid: the turn between neighbours stays under 0.1 degree here
    np.testing.assert_allclose(got["u"], 30.0, atol=0.1)
    np.testing.assert_allclose(got["v"], 25.0, atol=0.1)
