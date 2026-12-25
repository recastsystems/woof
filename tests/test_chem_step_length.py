"""What a chemistry process does in an hour does not depend on how the hour is cut into steps."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.fixture(autouse=True)
def default_numerics(monkeypatch):
    from woof.core import regional_speed
    monkeypatch.setattr(regional_speed, "strict_requested", lambda environ=None: False)


NZ, NX = 40, 4


def column():
    """A raining stratiform cloud: dry-air density (kg m-3), depth (m), cloud water (kg/kg), ascent (m/s)."""
    dz = np.linspace(80.0, 500.0, NZ)
    z = np.cumsum(dz) - .5*dz
    rho = 1.15*np.exp(-z/8500.0)
    qc = np.where((z > 800) & (z < 4500), 4.0e-4, 0.0)
    w = np.full(NZ, 0.25)
    three = lambda a: np.repeat(a.astype(np.float32)[:, None], NX, 1)[:, None, :]
    return {n: three(a) for n, a in dict(dz=dz, rho=rho, qc=qc, w=w).items()}


def washed(dt, seconds, alpha=.5, rate=2.0/3600.0):
    """Mixing ratio after ``seconds`` of rain at ``rate`` (mm/s) through the process, from 10 ug/kg."""
    import cupy as cp
    from woof.core import chem_wetdep
    c = {n: cp.asarray(a) for n, a in column().items()}
    q = cp.full((NZ, 1, NX), 10.0, cp.float32)
    met = {"rainncv": cp.full((1, NX), rate*dt, cp.float32), "qc": c["qc"], "rho": c["rho"],
           "dryrho": c["rho"], "dz8w": c["dz"], "w": c["w"]}
    row = SimpleNamespace(wetdep_ls_alpha=alpha)
    diag = {"wetdep_alpha": cp.zeros((1, 1, NX), cp.float32), "wetdep_removed": cp.zeros((1, 1, NX), cp.float32)}
    ctx = SimpleNamespace(table=SimpleNamespace(rows_for=lambda key: (row,)), cfg=SimpleNamespace(wetscav_onoff=-1),
                          met=met.__getitem__, field=lambda r: q, diag=diag)
    for n in range(int(round(seconds/dt))):
        chem_wetdep.step(ctx, dt, n+3)
    mass = (column()["rho"]*column()["dz"]).astype(np.float64)
    lost = ((10.0-cp.asnumpy(q).astype(np.float64))*mass).sum(0)[0, 0]
    assert np.isclose(lost, float(diag["wetdep_removed"][0, 0, 0]), rtol=2e-3)
    return cp.asnumpy(q)[:, 0, 0]


def test_an_hour_of_rain_washes_out_the_same_smoke_on_any_step():
    cloud = column()["qc"][:, 0, 0] > 0
    left = {dt: washed(dt, 3600.0)[cloud].mean()/10.0 for dt in (20.0, 10.0, 5.0)}
    # 2 mm/h out of 1.3 kg m-2 of cloud water: with half the smoke of the
    # converted water taken, about half of it is left after the hour.
    assert max(left.values())-min(left.values()) < 0.005
    assert 0.4 < left[20.0] < 0.6


def test_the_share_of_smoke_washed_out_is_the_share_of_cloud_water_rained_out():
    c = {n: a[:, 0, 0].astype(np.float64) for n, a in column().items()}
    dt, rate = 10.0, 2.0/3600.0
    q = washed(dt, dt, alpha=1.0, rate=rate)
    water = c["rho"]*c["dz"]*c["qc"]
    rained = ((10.0-q.astype(np.float64))/10.0*water).sum()
    assert np.isclose(rained, rate*dt, rtol=0.01)


def settled(dt, seconds):
    import cupy as cp
    from woof.core.chem_settling import launch_settling, pack_settling_rows
    c = {n: cp.asarray(a) for n, a in column().items()}
    q = cp.full((NZ, 1, NX), 100.0, cp.float32)
    t = cp.full((NZ, 1, NX), 285.0, cp.float32)
    p = cp.full((NZ, 1, NX), 9.0e4, cp.float32)
    params = pack_settling_rows([{"radius_m": 8.0e-6, "density_kg_m3": 2650.0, "growth_arm": "none"}])
    ground = cp.zeros((1, NX), cp.float32)
    for _ in range(int(round(seconds/dt))):
        launch_settling([q], params, temp=t, pressure=p, dz=c["dz"], rho=c["rho"], qv=cp.zeros_like(q), dt=dt,
                        accumulators=[ground])
    mass = (column()["rho"]*column()["dz"]).astype(np.float64)[:, 0, 0]
    lost = ((100.0-cp.asnumpy(q)[:, 0, 0].astype(np.float64))*mass).sum()*1.0e-9
    return lost, float(ground[0, 0])


@pytest.mark.parametrize("dt", [2.5, 20.0/9.0, 6.0+2.0/3.0, 12.5, 17.3])
def test_dust_settles_for_the_whole_step(dt):
    lost, booked = settled(dt, 1800.0)
    assert np.isclose(lost, booked, rtol=2e-3)              # what leaves the air is what lands
    assert np.isclose(lost, settled(5.0, 1800.0)[0], rtol=0.01)


def test_the_sulfur_sun_shines_one_day_whatever_the_step():
    import cupy as cp
    from woof.core.chem_sulfur import launch_solar_init
    lat, lon = (cp.full((1, 2), v, cp.float32) for v in (38.0, -100.0))
    day = {dt: float(launch_solar_init(lat, lon, dt, 12.0, 200)[0][0, 0])*dt for dt in (20.0, 12.5, 7.5, 2.5)}
    for dt, total in day.items():
        assert np.isclose(total, day[20.0], rtol=2e-3), (dt, day)


def test_carbon_ages_for_the_whole_step():
    import cupy as cp
    from woof.core.chem_ageing import launch_ageing, pack_parameters, upload_parameters
    params = upload_parameters(pack_parameters([{"aging": {"to": 1, "rate_s": 4.63e-6}}, {}]))
    bc1, bc2 = cp.full((3, 1, 2), 1.0, cp.float32), cp.zeros((3, 1, 2), cp.float32)
    work = None
    for _ in range(1440):
        work = launch_ageing([bc1, bc2], params, 2.5, workspace=work)
    aged = float(bc2[0, 0, 0])
    assert np.isclose(aged, 1.0-np.exp(-4.63e-6*3600.0), rtol=0.02)
