"""A reflectivity superob is the mean over the box the beam looked at, so scattered weak echo is not read as a full box."""
import numpy as np

from woof_rda.obs.level2_decoder import DecodedRadarData, MomentGrid, SweepData
from woof_rda.obs.radar_3d_obs_builder import GridSpec3D, build_multi_radar_3d_obs


def _volume(data):
    nrad, ngates = data.shape
    ref = MomentGrid(data=data, first_gate_m=2125.0, gate_step_m=250.0, range_folded=np.zeros(data.shape, bool))
    az = (np.arange(nrad) * 0.5).astype("f4")
    sweep = SweepData(elev_num=1, elev_deg_mean=0.5, az_deg=az, el_deg=np.full(nrad, 0.5, "f4"),
                      timestamps_utc=np.full(nrad, 60.0), nyquist_ms=np.full(nrad, 28.0, "f4"), site_lat=35.0, site_lon=-98.0,
                      site_alt_m=300.0, moments={"REF": ref})
    return DecodedRadarData("KTST", 35.0, -98.0, 300.0, 215, [sweep], nrad, 60.0, 60.0)


def _superobs(data):
    grid = GridSpec3D(south=33.5, north=36.5, west=-99.8, east=-96.2)
    z = build_multi_radar_3d_obs([_volume(data)], grid, 0.0, 120.0, build_clear_air=False)["z"]
    return np.asarray(z["reflectivity"])


def test_echo_in_a_quarter_of_the_gates_is_6_db_below_a_full_box():
    full = np.full((720, 480), 12.0, "f4")
    part = np.full((720, 480), np.nan, "f4")
    quarter = (np.arange(720)[:, None] // 3 % 2 == 0) & (np.arange(480)[None, :] // 3 % 2 == 0)
    part[quarter] = 12.0
    np.testing.assert_allclose(_superobs(full), 12.0, atol=0.01)
    got = 10 * np.log10(np.mean(10 ** (0.1 * _superobs(part))))
    # the echo gates alone gave 12.0
    assert abs(got - (12.0 - 10 * np.log10(4.0))) < 0.5, got
