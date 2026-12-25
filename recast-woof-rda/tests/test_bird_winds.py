"""Birds of a migration night are not taken as wind, and the wind of a July day or of rain is kept."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from radar_volumes import AZ, volume
from woof_rda.obs import build_cycle_obs as C
from woof_rda.obs import radar_3d_obs_builder as B
from woof_rda.obs.radar_birds import sun_elevation_deg

BOX = (33.0, 37.6, -100.0, -94.6)
UTC = dt.timezone.utc


def hrrr(u=3.0, v=2.0):
    la, lo, z = np.linspace(32, 39, 5), np.linspace(-101, -93, 5), np.array([0.0, 5000.0, 15000.0])
    g = np.ones((3, 5, 5))
    return B.WindBackground3D(z, lats=la, lons=lo, u_grid=u * g, v_grid=v * g, source="HRRR")


def flying(u, v, rho, dbz, scatter=1.0):
    rng = np.random.default_rng(3)

    def fields(el, r):
        low = np.where(r * np.sin(np.radians(el)) + r * r / (2 * B.R_EFF_M) < 2000.0, 1.0, np.nan) * np.ones((360, 1))
        az = np.radians(AZ)[:, None]
        vel = (u * np.sin(az) + v * np.cos(az)) * np.cos(np.radians(el)) + rng.normal(0.0, scatter, (360, r.size))
        return {"REF": low * dbz, "VEL": low * vel, "SW": low * 2.0, "RHO": low * np.where(rng.random((360, r.size)) < 0.8, rho, 0.97)}
    return fields


def winds(t, fields, bg):
    dec = volume("KXXX", 35.3, -97.3, 370.0, t + 60.0, fields)
    r = C._decoded_to_vol_result(dec, *BOX, 3.0, 500.0, t, t + 900.0, bg)
    return len(r["vr"]["radialVelocity"]), r["dealiasing"]["n_boxes_vr_left_out_birds"]


NIGHT = dt.datetime(2025, 10, 8, 4, tzinfo=UTC).timestamp()              # 23 h local time, October
NOON = dt.datetime(2025, 5, 8, 18, tzinfo=UTC).timestamp()
JULY = dt.datetime(2025, 7, 8, 18, tzinfo=UTC).timestamp()


def test_birds_that_fly_in_good_order_at_night_are_left_out():
    kept, out = winds(NIGHT, flying(3.0, -9.0, 0.80, 15.0), hrrr())       # 11 m/s to the south through the air
    assert out > 2000 and kept < 0.02 * out


def test_birds_that_scatter_at_night_are_left_out_and_a_ragged_wind_at_noon_is_kept():
    ragged = flying(3.0, -2.5, 0.80, 15.0, scatter=3.6)
    assert winds(NIGHT, ragged, hrrr())[1] > 2000 and winds(NOON, ragged, hrrr())[1] == 0


@pytest.mark.parametrize("t, rho, dbz, v", [(NIGHT, 0.99, 25.0, -9.0), (JULY, 0.80, 15.0, 3.5), (JULY, 0.80, 15.0, -9.0)],
                         ids=["rain that HRRR has wrong", "insects of a July day", "orderly wind of a July day off HRRR"])
def test_wind_is_kept(t, rho, dbz, v):
    kept, out = winds(t, flying(3.0, v, rho, dbz), hrrr())
    assert out == 0 and kept > 2000


def test_without_hrrr_nothing_can_be_told():
    assert winds(NIGHT, flying(3.0, -9.0, 0.80, 15.0), None)[1] == 0


def test_the_sun():
    for t, lat, lon, up in (("2026-06-21T18:00", 35.0, -90.0, 78.4), ("2026-12-21T18:00", 35.0, -90.0, 31.6), ("2026-03-20T12:12", 40.0, 0.0, 49.9)):
        got, _ = sun_elevation_deg(lat, lon, dt.datetime.fromisoformat(t).replace(tzinfo=UTC).timestamp())
        assert abs(got - up) < 0.6
