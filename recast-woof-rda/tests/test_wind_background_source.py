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
