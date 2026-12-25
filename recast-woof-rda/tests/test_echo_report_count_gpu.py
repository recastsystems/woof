"""The number of echo reports behind the echo weight is the number the 4D-Var cost reads."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
nc = pytest.importorskip("netCDF4")


def test_reports_under_5_dbz_are_not_counted(tmp_path, monkeypatch):
    try:
        cp.cuda.runtime.getDeviceProperties(0)
    except Exception:
        pytest.skip("needs CUDA")
    from woof_rda.engines.fast import multi_radar_obs_gpu as M

    z, clear = np.array([1.0, 4.9, 5.0, 30.0, 0.0]), np.array([0, 0, 0, 0, 1])
    with nc.Dataset(tmp_path / "radar_z.nc4", "w") as ds:
        ds.createDimension("n", len(z))
        for group, name, value in (("MetaData", "latitude", 35.0), ("MetaData", "longitude", -80.0), ("MetaData", "height", 2000.0),
                                   ("MetaData", "dateTime", 1000.0), ("MetaData", "isClearAir", clear), ("ObsValue", "reflectivity", z)):
            g = ds.groups.get(group) or ds.createGroup(group)
            g.createVariable(name, "f8", ("n",))[:] = value
    monkeypatch.setattr(M, "build_obs_interp3d", lambda geom, tree, la, lo, h: (NS(nObs=len(la)), np.ones(len(la), dtype=bool)))
    slots, _ = M.load_nexrad_window_slots(tmp_path, None, None, [1000.0], echo_weight_from_reports_read=True)
    assert (slots[0].n_echo, slots[0].n_clear) == (2, 1)
    slots, _ = M.load_nexrad_window_slots(tmp_path, None, None, [1000.0], echo_weight_from_reports_read=False)
    assert (slots[0].n_echo, slots[0].n_clear) == (4, 1)
