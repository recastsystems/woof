"""--dense-no-echo (experimental, off): weak echo takes no report away, a report every 3 km, a list for each five minutes."""
from __future__ import annotations

import numpy as np
import pytest

from radar_volumes import volume
from woof_rda.obs import build_cycle_obs as C
from woof_rda.obs import radar_3d_obs_builder as B

T0 = 1787245200.0
BOX = dict(south=33.5, north=36.5, west=-99.0, east=-95.0)


def lists(dbz, dense):
    def fields(el, r):
        z = np.full((360, r.size), np.nan)
        z[180:200, 160:200] = dbz                                      # 80 to 100 km to the south, in every scan and tilt
        z[180:200, 160:200:4] = np.nan
        return {"REF": z, "RHO": np.full(z.shape, 0.99)}
    vols = [C._decoded_to_vol_result(volume("KXXX", 35.0, -97.0, 300.0, T0 + t, fields), *BOX.values(), 3.0, 500.0, T0, T0 + 900.0, None,
                                     *((3.0,) if dense else ())) for t in (-100.0, 200.0, 500.0, 800.0)]
    return vols, C.assemble_window_from_volume_results(vols, B.GridSpec3D(**BOX), T0, T0 + 900.0, dense_no_echo=dense)


def near(d, lat):
    s = np.hypot((np.asarray(d["longitude"], float) + 97.0 + 0.17) * 91.0, (np.asarray(d["latitude"], float) - lat) * 111.2)
    return int((s < 6.0).sum())


def test_four_lists_three_kilometres_apart():
    _v, wide = lists(30.0, False)
    vols, dense = lists(30.0, True)
    a, b = wide["clear_air"], dense["clear_air"]
    assert set((a["dateTime"] - T0).tolist()) == {840.0} and set((b["dateTime"] - T0).tolist()) == {60.0, 300.0, 600.0, 840.0}
    assert len(b["latitude"]) > 10 * len(a["latitude"])
    for k in ("latitude", "reflectivity", "dateTime"):
        np.testing.assert_array_equal(wide["z"][k], dense["z"][k])        # the echo reports are the same
    assert near(a, 34.19) == 0 and near(b, 34.19) == 0                   # nothing on a storm
    with pytest.raises(ValueError, match="another size"):
        C.assemble_window_from_volume_results(vols, B.GridSpec3D(**BOX), T0, T0 + 900.0)


def test_echo_under_5_dbz_takes_no_report_away():
    assert near(lists(5.5, False)[1]["clear_air"], 34.19) == 0 < near(lists(5.5, True)[1]["clear_air"], 34.19)
