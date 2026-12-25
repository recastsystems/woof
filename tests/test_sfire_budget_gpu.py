"""The heat and water a fire gives off are the heat and water the air takes up."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.mark.parametrize("scheme", [0, 1])
@pytest.mark.parametrize("ground_hpa", [1000.0, 850.0, 700.0])
def test_the_air_takes_up_the_fires_heat_and_water(monkeypatch, scheme, ground_hpa):
    import cupy as cp
    from woof.core import regional_speed
    from woof.core.sfire_coupler import FireCoupler
    monkeypatch.setattr(regional_speed, "strict_requested", lambda environ=None: False)
    nz, ny, nx, r = 40, 5, 5, 4
    zw = np.concatenate([[0.0], np.cumsum(np.linspace(15.0, 300.0, nz))])
    dz = np.diff(zw); z = .5*(zw[1:]+zw[:-1])
    t = 303.0-9.0e-3*z; p = ground_hpa*100.0*(1-9.0e-3*z/303.0)**(9.81/(287.0*9.0e-3))
    qv = 0.008*np.exp(-z/3000.0)
    exner = (p/1.0e5)**(287.0/1004.5)
    dry = p/(287.0*t*(1+qv*461.6/287.0))
    three = lambda a: cp.asarray(np.repeat(a.astype(np.float32), ny*nx).reshape(len(a), ny, nx))
    heat, water = 5.0e4, 1.2e4                                   # W m-2 over the fire cells
    grid = SimpleNamespace(interior=(slice(None), slice(None)), data={
        "fgrnhfx": cp.full((ny*r, nx*r), heat, cp.float32), "fgrnqfx": cp.full((ny*r, nx*r), water, cp.float32),
        "fuel_frac": cp.ones((ny*r, nx*r), cp.float32)})
    plane = lambda: cp.zeros((ny, nx), cp.float32)
    data = {n: plane() for n in ("grnhfx", "grnqfx", "grnhfx_fu", "grnqfx_fu", "avg_fuel_frac", "canhfx", "canqfx")}
    fire = SimpleNamespace(data=data, grid=grid, sr_x=r, sr_y=r, coarse_shape=(ny, nx))
    cfg = SimpleNamespace(fire_atm_feedback=1.0, fire_ext_grnd=50.0, fire_ext_crwn=50.0, fire_crwn_hgt=15.0,
                          fire_sfc_flx=scheme, fire_heat_peak=0.0, fire_tg_ub=250.0)
    # mu is one everywhere, so a rate is dtheta/dt and dqv/dt.
    state = SimpleNamespace(ht=plane(), total_mu=lambda: cp.ones((ny, nx), cp.float32),
                            c1h=cp.ones(nz, cp.float32), c2h=cp.zeros(nz, cp.float32))
    air = dict(z_interface=three(zw), dz=three(dz), rho=three(dry*(1+qv)), exner=three(exner), qv=three(qv))
    th, vapour = FireCoupler._feedback(fire, state, cfg, air)
    column = lambda a: cp.asnumpy(a)[:, 2, 2].astype(np.float64)
    assert np.isclose((1004.5*dry*(1+qv)*dz*exner*column(th)).sum(), heat, rtol=2e-3)
    assert np.isclose((2.5e6*dry*dz*column(vapour)).sum(), water, rtol=2e-3)
