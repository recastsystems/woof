"""The HRRR low-order flux replaces WRF's only for the matching source."""
from dataclasses import replace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.core.state import DomainState
from woof.wrf_exact import ENABLED


def _config(fork):
    cfg = RunConfig(nx=8, ny=8, nz=8, dx=3000., dy=3000., ztop=10000.,
                    dt=15., run_seconds=15., moist=True, v_sca_adv_order=5)
    if fork:
        cfg = replace(cfg, diff_6th_form="noaa_wrf39",
                      upper_wind_limiter_form="noaa_wrf39", diff_6th_factor2=0.)
    return cfg


@pytest.mark.parametrize("fork", [False, True])
def test_pd_source_selection(fork):
    state = DomainState(_config(fork), array_module=np)
    from woof.io.restart import STATE_INFRA_ATTRS
    assert "stock_pd_vertical" in STATE_INFRA_ATTRS
    assert state.stock_pd_vertical is (ENABLED and not fork)


@pytest.mark.gpu
@pytest.mark.skipif(not ENABLED, reason="requires GPUWM_WRF_EXACT=1")
@pytest.mark.parametrize("fork", [False, True], ids=["stock", "hrrr"])
def test_pd_vertical_donor(fork):
    import cupy as cp
    from woof.core.moist import launch_pd_fluxes

    state = DomainState(_config(fork))
    for name, value in (("rdnw", -8.), ("c1h", 1.), ("c2h", 0.),
                        ("fnm", 0.5), ("fnp", 0.5)):
        setattr(state, name, cp.full(9, value, cp.float32))
    q = cp.zeros((8, 8, 8), dtype=cp.float32)
    q[2] = 2
    q[3] = 7
    u, v, w = (cp.zeros(shape, cp.float32)
               for shape in [(8, 8, 9), (8, 9, 8), (9, 8, 8)])
    w[3, 3:5, 3] = cp.asarray([1., -1.], cp.float32)
    fluxes = tuple(cp.empty_like(a) for a in (u, u, v, v, w, w))
    launch_pd_fluxes(q, q, u, v, w, 128., state, 3000., 3000., 1.,
                     *fluxes, vorder=5)
    # WRF 4.6.1 module_advect_em.F:7475-7479. Negative eta spacing
    # reverses the Courant sign, so positive Omega drains layer 3.
    expected = [2., -7.] if fork else [7., -2.]
    np.testing.assert_array_equal(fluxes[4][3, 3:5, 3].get(), expected)
