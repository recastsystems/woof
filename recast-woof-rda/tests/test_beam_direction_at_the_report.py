"""The wind a report asks for lies along the beam where the report is, not along the beam as it left the radar.

21 and 19 Dec 2026, southeast: the two differ by up to 1.4 degrees, the model's radial wind by 0.10 and 0.33 m/s rms and up to 0.9;
report minus background 3.28 to 3.26 and 8.47 to 8.32 m/s rms."""
import numpy as np

from woof_rda.obs.level2_decoder import DecodedRadarData, MomentGrid, SweepData
from woof_rda.obs.radar_3d_obs_builder import GridSpec3D, beam_geometry_43earth, build_multi_radar_3d_obs

LAT, LON = 35.0, -98.0


def _along(lat, lon):
    """Direction of the great circle from the radar where it reaches a point (the way back, turned round)."""
    a, b, d = np.radians(lat), np.radians(LAT), np.radians(LON - np.asarray(lon, dtype=float))
    return np.arctan2(np.sin(d) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(d)) + np.pi


def test_a_uniform_south_wind_is_read_back_everywhere():
    az, r = (np.arange(720) * 0.5).astype("f4"), 2125.0 + 250.0 * np.arange(900)
    lat, lon, _, _, el = beam_geometry_43earth(LAT, LON, 300.0, az, np.full(720, 0.5, "f4"), r)
    seen = (30.0 * np.cos(_along(lat, lon)) * np.cos(el)).astype("f4")                    # 30 m/s from the south
    vel = MomentGrid(data=seen, first_gate_m=2125.0, gate_step_m=250.0, range_folded=np.zeros(seen.shape, bool))
    sweep = SweepData(elev_num=1, elev_deg_mean=0.5, az_deg=az, el_deg=np.full(720, 0.5, "f4"), timestamps_utc=np.full(720, 60.0),
                      nyquist_ms=np.full(720, 64.0, "f4"), site_lat=LAT, site_lon=LON, site_alt_m=300.0, moments={"VEL": vel})
    volume = DecodedRadarData("KTST", LAT, LON, 300.0, 215, [sweep], 720, 60.0, 60.0)
    grid = GridSpec3D(south=32.5, north=37.5, west=-100.8, east=-95.2)
    vr = build_multi_radar_3d_obs([volume], grid, 0.0, 120.0, build_clear_air=False)["vr"]
    assert len(vr["latitude"]) > 5000
    error = vr["radialVelocity"] - 30.0 * vr["cosAzimuthCosTilt"]
    # was 0.7 m/s 200 km to the east; _along is a round earth's direction, 0.1 degree or 0.05 m/s from the flattened one's
    assert np.abs(error).max() < 0.1, np.abs(error).max()
