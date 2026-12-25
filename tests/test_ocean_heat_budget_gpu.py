"""The prognostic oceans store the heat and salt their surface gives them, at a convective-scale time step."""
import numpy as np
import pytest
from conftest import requires_gpu
from test_oml_contract import run_config
from test_oml_gpu import make_state

@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """The default numerics; the battery is strict, and strict keeps WRF's REAL*4 ocean."""
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")


DT, HOURS, SHAPE = 18., 12, (6, 8)
STBOLT = 5.67051e-8


def surface(cp, sst, net, solar, ust):
    fields = {name: cp.zeros(SHAPE, cp.float32) for name in ("hfx", "lh", "qfx", "vair")}
    fields.update({name: cp.full(SHAPE, value, cp.float32) for name, value in
                   (("tsk", sst), ("xland", 2.), ("ust", ust), ("uair", 10.), ("f", 5.e-5), ("gsw", solar),
                    ("emiss", 1.), ("rhoair", 1.2), ("glw", net+STBOLT*sst**4))})
    return fields


def hold_the_net_flux(cp, fields, net):
    """The sky gives back what the surface emits, so the sea receives ``net`` whatever its temperature."""
    fields["glw"][...] = cp.float32(net)+cp.float32(STBOLT)*fields["tsk"]**4


def column(cp, fields, name, carry):
    whole = fields[name].astype(cp.float64)
    return whole+fields[carry] if carry in fields else whole


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("net,solar", ((-150., 0.), (0., 300.)))
def test_the_3d_ocean_keeps_the_heat_and_salt_it_is_given(net, solar):
    import cupy as cp
    from woof.ocean.mixed_layer import check, initialize, step
    fields = surface(cp, 301., net, solar, .3)
    with pytest.warns(RuntimeWarning, match="configured_uniform_mld"):
        initialize(fields, run_config(sf_ocean_physics=2, ocean_levels=30, oml_hml0=50.,
                                      ocean_mld_climatology="configured_uniform_mld"))
    evaporation = 5.e-5
    fields["qfx"][...] = evaporation
    books = lambda: (float(column(cp, fields, "om_tmp", "_pwp_tlo")[:, 3, 3].sum())*5.*1024.*4183.3,
                     float(column(cp, fields, "om_s", "_pwp_slo")[:, 3, 3].sum())*5.)
    heat, salt = books()
    steps = int(HOURS*3600/DT)
    for _ in range(steps):
        hold_the_net_flux(cp, fields, net)
        step(fields, dt=DT, dx=3000., dy=3000.)
    check(fields)
    after = books()
    given = (net+solar)*steps*DT
    assert after[0]-heat == pytest.approx(given, rel=.01)                       # WRF's one word kept 0 of -150 W m-2
    assert after[1]-salt == pytest.approx(35.*evaporation*steps*DT/1024., rel=.01)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("net", (-150., 150.))
def test_the_slab_keeps_the_heat_it_is_given(net):
    import cupy as cp
    from woof.core.surface_ocean import initialize_ocean, launch_ocean_step
    gamma, depth = .14, 50.
    fields = surface(cp, 301., net, 0., .3)
    initialize_ocean(fields, run_config(sf_ocean_physics=1, oml_hml0=depth, oml_gamma=gamma,
                                        ocean_mld_climatology="configured_uniform_mld"))
    def heat():
        t = float(column(cp, fields, "tml", "_oml_tlo")[3, 3]); h = float(column(cp, fields, "hml", "_oml_hlo")[3, 3])
        below = 400.-h                     # the water under the layer, down to a fixed depth
        return 4.2e6*(t*h+(301.-gamma*(h-depth))*below-.5*gamma*below**2)
    start = heat()
    steps = int(HOURS*3600/DT)
    for _ in range(steps):
        hold_the_net_flux(cp, fields, net)
        launch_ocean_step(fields, dt=DT, gamma=gamma, relaxation_time=0.)
    assert heat()-start == pytest.approx(net*steps*DT, rel=.01)                 # one word: 18 % of -150, 233 % of 150


@requires_gpu
@pytest.mark.gpu
def test_a_checkpoint_without_the_carries_resumes(tmp_path):
    import cupy as cp
    from woof.core.dycore import run_steps
    from woof.io import restart
    from woof.ocean.mixed_layer import SLAB_CARRY
    state, cfg, driver = make_state(cp)
    run_steps(state, cfg, 4)
    kept = {name: driver.fields.pop(name) for name in SLAB_CARRY}
    older = restart.write_restart(tmp_path/"older.npz", state, cfg)
    driver.fields.update(kept)
    state, cfg, driver = make_state(cp)
    for name in SLAB_CARRY:
        driver.fields[name].fill(1.e-5)
    restart.restore_restart(older, state, cfg)
    assert all(not bool(driver.fields[name].any()) for name in SLAB_CARRY)
    run_steps(state, cfg, 1)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("ocean", (1, 2))
def test_a_restarted_ocean_continues_word_for_word(tmp_path, ocean):
    import test_oml_gpu
    import test_pwp_gpu
    if ocean == 1:
        test_oml_gpu.test_actual_restart_roundtrip_and_continuation(tmp_path, 50.)
    else:
        test_pwp_gpu.test_actual_pwp_restart_roundtrip_and_continuation(tmp_path)
