"""Rain on the sea skin: fast numerics gives the scheme the rate it asks for, whatever the time step."""
import numpy as np
import pytest
from conftest import requires_gpu

ZERO_C, SEA = 273.15, 302.


def night_shower(cp, dt, precision, hours=2., mm_h=10.):
    """Two hours of rain on a 302 K sea at night, 5 m/s of wind: the skin departure and the rain heat at its end."""
    from woof.ocean import nsst
    full = lambda v: cp.full(4, v, cp.float64)
    air = dict(ps=101000., u1=5., v1=0., t1=299.8, q1=.0175, cm=1.3e-3, ch=1.2e-3, fm=12., fm10=11., prsl1=100800.,
               prslki=(101000./100800.)**.2857, prsik1=1., prslk1=1., stress=1.3e-3*25., sfcemis=.97, dlwflx=425.,
               sfcnsw=0., rain=mm_h/3600.*dt/1000., wind=5., tsfco=SEA, xlon=0., sinlat=.15, oceanfrac=1.)
    inputs = {name: full(air[name]) for name in nsst.INPUTS}
    state = nsst.cold_start(full(SEA))
    # a warm layer is there when the rain comes, as after a sunny day
    state["xt"][...], state["xz"][...], state["ifd"][...] = .5, 5., 1.
    flag = nsst.flags(np.ones(4), np.ones(4), np.zeros(4), xp=cp)
    steps = int(round(hours*3600/dt))
    for k in range(steps):
        inputs["tsfco"][...] = state["tsfc_wat"]
        nsst.run_pass(inputs, state, flag, timestep=dt, kdt=k+1, solhr=20.+k*dt/3600., precision=precision)
    return float(state["tsfc_wat"][0])-SEA, float(state["qrain"][0])


def rain_heat(sea, mm_h=10., air=299.8, q=.0175, ps=101000., p1=100800.):
    """Gosnell et al. (1995): rain falls at the wet-bulb temperature; W m-2 taken from a sea at ``sea`` K."""
    latent, cp, gas = (2.501-.00237*(sea-ZERO_C))*1e6, 1004.6, 287.05
    def saturation(t, p):
        e = 611.2*np.exp(17.67*(t-ZERO_C)/(t-29.65))
        return .622*e/(p-.378*e)
    celsius = air-ZERO_C
    vapour = 2.11e-5*(air/ZERO_C)**1.94
    heat = (1+3.309e-3*celsius-1.44e-6*celsius**2)*.02411/(p1/(gas*air*(1+.61*q))*cp)
    slope = .622*latent*saturation(air, ps)/(gas*air**2)
    wet_bulb = 1/(1+slope*latent*vapour/(cp*heat))
    return mm_h/3600*4000.*wet_bulb*(sea-air+(saturation(sea, ps)-q)*latent/cp)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_the_skin_under_rain_does_not_depend_on_the_time_step(monkeypatch, precision):
    import cupy as cp
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    skin, heat = zip(*(night_shower(cp, dt, precision) for dt in (90., 150., 300.)))
    # a metre of rain a step in place of a rate gives 5, 8 and 17 W m-2 here
    np.testing.assert_allclose(heat, [rain_heat(SEA+departure) for departure in skin], rtol=.1)
    np.testing.assert_allclose(heat, heat[0], rtol=.005)
    assert np.ptp(skin) < .02


@requires_gpu
@pytest.mark.gpu
def test_strict_keeps_the_rain_as_gfs_hands_it_over(monkeypatch):
    import cupy as cp
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", "strict")
    heat = [night_shower(cp, dt, "f64")[1] for dt in (90., 300.)]
    np.testing.assert_allclose(heat[1]/heat[0], 300./90., rtol=.02)
