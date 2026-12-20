"""WRF 4.6.1 radiation call at 06 UTC with a one-minute RADT."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.core.dudhia import DudhiaShortwaveRadiation
from woof.wrf_exact import ENABLED


@pytest.mark.gpu
@pytest.mark.skipif(not ENABLED, reason="requires GPUWM_WRF_EXACT=1")
@pytest.mark.parametrize("cumulus", [0, 1], ids=["levels", "columns"])
def test_dudhia_coszen_matches_wrf461(cumulus):
    import cupy as cp

    # XLAT, XLONG and COSZEN from the first call on a 3 km WRF 4.6.1 grid.
    lat = np.array([[1103799326, 1103797928, 1103796525, 1103795118],
                    [1103813051, 1103811652, 1103810249, 1103808841]], "u4").view("f4")
    lon = np.array([[3266336313, 3266332517, 3266328721, 3266324926],
                    [3266335926, 3266332129, 3266328332, 3266324536]], "u4").view("f4")
    expected = np.array([[3212688482, 3212687846, 3212687208, 3212686564],
                         [3212687679, 3212687043, 3212686404, 3212685762]], "u4")
    cfg = RunConfig(nx=4, ny=2, nz=4, dx=3000., dy=3000., dt=15., ztop=8000.,
                    run_seconds=15., ra_lw_physics=1, ra_sw_physics=1,
                    cu_physics=cumulus, radt=1., solar_generation="wrf_461")
    level = cp.ones((4, 2, 4), dtype=cp.float32)
    zero = cp.zeros_like(level)
    atmosphere = dict(temperature=level*280, pressure=level*80000,
                      qv=level*0.005, qc=zero, qi=zero, dz=level*500,
                      exner=level*0.94)
    fields = dict(glw=level[0]*300, albedo=level[0]*0.2)
    adapter = DudhiaShortwaveRadiation(datetime(2026, 11, 18, 6), lat, lon)
    result = adapter(atmosphere=atmosphere, fields=fields,
                     state=SimpleNamespace(elapsed_seconds=0.), cfg=cfg)
    np.testing.assert_array_equal(result.coszen.get().view("u4"), expected)
