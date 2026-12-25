"""The return of the ground under a clear night sky (velocity 0, width 0) is neither wind nor echo."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from woof_rda.obs import radar_3d_obs_builder as B
from woof_rda.obs.level2_decoder import DecodedRadarData, MomentGrid, SweepData

T0, U = 1.7e9, 10.0
NRAD, NG, DR = 360, 400, 500.0
AZ = np.arange(NRAD, dtype=np.float32) + 0.5
PATCH = (slice(60, 100), slice(200, 280))  # looking east, 100 to 140 km out: the wind blows 8 to 10 m/s away from the radar


def _moment(x):
    return MomentGrid(data=x.astype(np.float32), range_folded=np.zeros(x.shape, dtype=bool), first_gate_m=2000.0, gate_step_m=DR)


def _volume(width=2.5):
    """A split cut at 1.5 degrees: 15 dBZ and a 10 m/s west wind everywhere, the ground in one patch of both halves."""
    rng = np.random.default_rng(5)
    v = U * np.sin(np.radians(AZ))[:, None] + rng.normal(0.0, 0.7, (NRAD, NG))
    w = np.abs(rng.normal(width, 0.8, (NRAD, NG)))
    z = np.full((NRAD, NG), 15.0)
    v[PATCH], w[PATCH] = 0.5 * rng.integers(-1, 2, v[PATCH].shape), 0.5 * rng.integers(0, 2, v[PATCH].shape)
    z[PATCH] = 20.0

    def cut(n, t, moments):
        return SweepData(
            elev_num=n, elev_deg_mean=1.5, az_deg=AZ, el_deg=np.full(NRAD, 1.5, np.float32), timestamps_utc=np.full(NRAD, T0 + t),
            nyquist_ms=np.full(NRAD, 28.0, np.float32), site_lat=33.0, site_lon=-86.0, site_alt_m=200.0,
            moments={k: _moment(x) for k, x in moments.items()})

    sweeps = [cut(1, 100.0, {"REF": z, "RHO": np.ones_like(z)}), cut(2, 120.0, {"REF": z, "VEL": v, "SW": w})]
    return DecodedRadarData(icao="KXXX", site_lat=33.0, site_lon=-86.0, site_alt_m=200.0, vcp=212, sweeps=sweeps, n_radials_total=2 * NRAD, min_timestamp_utc=T0 + 100.0, max_timestamp_utc=T0 + 120.0)


@pytest.fixture(scope="module")
def built():
    grid = B.GridSpec3D(south=31.0, north=35.0, west=-88.5, east=-83.5, dx_km=3.0, dz_m=500.0, z_min_m=500.0, z_max_m=15000.0, dt_sec=120)
    wind = B.WindBackground3D(np.array([0.0, 15000.0]), u_1d=np.array([U, U]), v_1d=np.zeros(2), source="test")
    return B.build_multi_radar_3d_obs([_volume()], grid, T0, T0 + 900.0, wind_bg=wind)


def _in_patch(d):
    x = (d["longitude"] + 86.0) * 111.195 * np.cos(np.radians(33.0))
    y = (d["latitude"] - 33.0) * 111.195
    az, r = np.degrees(np.arctan2(x, y)) % 360.0, np.hypot(x, y)
    return (az > 64) & (az < 96) & (r > 106) & (r < 136)


def test_the_ground_gives_no_wind(built):
    vr = built["vr"]
    wrong = np.abs(vr["radialVelocity"] - U * vr["sinAzimuthCosTilt"])
    assert vr["radialVelocity"].size > 5000
    assert _in_patch(vr).sum() == 0
    assert wrong.max() < 4.0  # with the ground read as calm air: 10 m/s


def test_the_ground_gives_no_echo_and_no_clear_air(built):
    assert built["z"]["latitude"].size > 5000
    assert _in_patch(built["z"]).sum() == 0
    place = built["ground"]
    assert place["height"].size > 100
    ca = built["clear_air"]
    lo, hi = place["height"].min(), place["height"].max()
    assert not (_in_patch(ca) & (ca["height"] > lo) & (ca["height"] < hi)).any()


def _storm(width, tilts=(0.5, 0.9, 1.5, 3.1, 4.0), speed=0.5):
    """A storm of 45 dBZ alone, 48 to 72 km out, that hardly moves along the beam; nothing else in the sky."""
    rng = np.random.default_rng(7)
    sweeps, blob = [], (slice(80, 110), slice(92, 141))
    for n, el in enumerate(tilts):
        z = np.full((NRAD, NG), np.nan)
        v, w = z.copy(), z.copy()
        shape = z[blob].shape
        z[blob], v[blob], w[blob] = 45.0, speed + 0.5 * rng.integers(-1, 2, shape), width + 0.5 * rng.integers(-1, 1, shape)
        sweeps.append(SweepData(
            elev_num=n + 1, elev_deg_mean=el, az_deg=AZ, el_deg=np.full(NRAD, el, np.float32), timestamps_utc=np.full(NRAD, T0 + 100.0 + 20 * n),
            nyquist_ms=np.full(NRAD, 28.0, np.float32), site_lat=33.0, site_lon=-86.0, site_alt_m=200.0,
            moments={k: _moment(x) for k, x in {"REF": z, "RHO": np.where(np.isfinite(z), 0.99, np.nan), "VEL": v, "SW": w}.items()}))
    return DecodedRadarData(icao="KXXX", site_lat=33.0, site_lon=-86.0, site_alt_m=200.0, vcp=212, sweeps=sweeps, n_radials_total=len(tilts) * NRAD, min_timestamp_utc=T0 + 100.0, max_timestamp_utc=T0 + 200.0)


GRID = dict(south=31.0, north=35.0, west=-88.5, east=-83.5, dx_km=3.0, dz_m=500.0, z_min_m=500.0, z_max_m=15000.0, dt_sec=120)
WIND = B.WindBackground3D(np.array([0.0, 15000.0]), u_1d=np.zeros(2), v_1d=np.zeros(2), source="test")


def test_a_storm_that_hardly_moves_keeps_its_core():
    """Tampa, 5 Aug 2025: widths of 0.5 to 1 m/s and 0 to 1 m/s along the beam in cores of 45 dBZ. On the lowest beams a storm
    alone in an empty sky may lose five to eight gates at its rim, never its core."""
    dec = _storm(1.0)
    for sw in dec.sweeps:
        g = B._ground_of(sw).data > 0.5
        assert not g[88:102, 100:133].any()
        assert sw.elev_deg_mean < 1.6 or not g.any()
    d = B.build_multi_radar_3d_obs([dec], B.GridSpec3D(**GRID), T0, T0 + 900.0, wind_bg=WIND)
    assert d["z"]["latitude"].size > 400
    assert np.median(d["z"]["reflectivity"]) > 44.0


def test_a_high_beam_never_sees_the_ground():
    sw = _volume().sweeps[1]
    assert B._ground_of(sw).data.any()
    sw.elev_deg_mean = 3.1
    assert not B._ground_of(sw).data.any()


def test_echo_taken_as_ground_is_not_called_clear():
    """A storm marked whole (exactly 0 velocity and width, as the ground) leaves no echo and no clear-air report, in one
    volume and in a window put together from volumes."""
    from woof_rda.obs import build_cycle_obs as C

    dec = _storm(0.0, tilts=(0.5, 0.9, 1.5), speed=0.0)
    for sw in dec.sweeps:
        for k in ("VEL", "SW"):
            sw.moments[k].data[:] = np.where(np.isfinite(sw.moments[k].data), 0.0, np.nan)
    grid = B.GridSpec3D(**GRID)
    whole = B.build_multi_radar_3d_obs([dec], grid, T0, T0 + 900.0, wind_bg=WIND)
    vol = C._decoded_to_vol_result(dec, 31.0, 35.0, -88.5, -83.5, 3.0, 500.0, T0, T0 + 900.0, WIND)
    other = C._decoded_to_vol_result(_storm(2.0, tilts=(0.5, 0.9, 19.5)), 31.0, 35.0, -88.5, -83.5, 3.0, 500.0, T0, T0 + 900.0, WIND)
    for k in ("z", "vr"):                      # a second radar's volume keeps the window alive; its echo lies elsewhere
        other[k] = {n: (a[:1] if len(a) else a) for n, a in other[k].items()}
    other["z"]["latitude"] = other["z"]["latitude"] * 0 + 31.1
    window = C.assemble_window_from_volume_results([vol, other], grid, T0, T0 + 900.0)
    assert whole["z"]["latitude"].size == 0
    for ca, gnd in ((whole["clear_air"], whole["ground"]), (window["clear_air"], vol["ground"])):
        assert ca["height"].size > 1000 and gnd["height"].size > 100
        for la, lo, h in list(zip(gnd["latitude"], gnd["longitude"], gnd["height"]))[::7]:
            assert not ((np.abs(ca["latitude"] - la) < 0.015) & (np.abs(ca["longitude"] - lo) < 0.015) & (np.abs(ca["height"] - h) < 250)).any()


def test_a_surveillance_sweep_takes_the_doppler_half_of_its_own_tilt():
    s1, s2 = _volume().sweeps
    low, own = replace(s2, elev_deg_mean=0.52), replace(s2, elev_deg_mean=0.91)
    own.timestamps_utc = s2.timestamps_utc + 40.0
    sur = replace(s1, elev_deg_mean=0.91)
    sur.timestamps_utc = s2.timestamps_utc + 15.0
    assert B._find_doppler_sweep(sur, [low, sur, own]) is own
    assert B._find_doppler_sweep(sur, [low, sur]) is low


def test_the_wind_and_echo_halves_of_one_tilt_stay_together_at_close_tilts_and_repeats():
    """Charleston scans 0.35 and 0.48 degree one after the other: at 0.2 degree the echo half of the one took the wind half of
    the other. A tilt repeated in the volume took the correlation of whichever repeat was nearest to 0.001 degree, minutes away."""
    s1, s2 = _volume().sweeps

    def cut(half, elev, t):
        s = replace(half, elev_deg_mean=elev)
        s.timestamps_utc = np.full(NRAD, T0 + t)
        return s

    a1, a2, b1, b2 = cut(s1, 0.35, 0.0), cut(s2, 0.351, 33.0), cut(s1, 0.48, 50.0), cut(s2, 0.52, 83.0)
    r1, r2 = cut(s1, 0.352, 200.0), cut(s2, 0.349, 230.0)
    every = [a1, a2, b1, b2, r1, r2]
    for echo, wind in ((a1, a2), (b1, b2), (r1, r2)):
        assert B._find_doppler_sweep(echo, every) is wind
        assert B._find_paired_rho(wind, every)[0] is echo.moments["RHO"]
    assert B._find_paired_rho(b2, [a1, a2, b2])[0] is a1.moments["RHO"]          # its own half is missing: the nearest tilt
    assert B._find_paired_rho(b2, [b2]) is None


def test_the_band_of_no_wind_across_the_beam_stays(built):
    vr = built["vr"]
    north = (vr["beamAzimuthAngle"] > 355) | (vr["beamAzimuthAngle"] < 5)
    assert north.sum() > 100 and np.abs(vr["radialVelocity"][north]).mean() < 1.5


def test_smooth_narrow_wind_loses_little():
    """Light snow: widths near 1 m/s. Only the middle of the calm band can look like the ground."""
    sw = _volume(width=1.0).sweeps[1]
    g = B._ground_gates(sw.moments["VEL"].data, sw.moments["SW"].data, np.ones((NRAD, NG), dtype=bool))
    assert g[PATCH].all()
    g[PATCH] = False
    assert g.mean() < 0.02


def test_a_sweep_without_width_uses_the_velocity_alone():
    sw = _volume().sweeps[1]
    v = np.where(np.abs(sw.moments["VEL"].data) < 0.75, 0.0, sw.moments["VEL"].data)
    v[PATCH] = 0.0
    g = B._ground_gates(v, None, np.ones((NRAD, NG), dtype=bool))
    assert g[PATCH].all()
