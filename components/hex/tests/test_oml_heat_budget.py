"""The slab ocean of a default run stores the heat its surface gives it; strict numerics keeps MPAS's words."""
import numpy as np
import pytest

from woof.hex import numerics
from woof.hex.mpasphys import oml_v842 as oml

STBOLT, GAMMA, DEPTH = 5.67051e-8, .14, 50.


@pytest.fixture
def default_run(monkeypatch):
    for name in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT", numerics.ENV, "WOOF_HEX_FAST_DEFAULT", "WOOF_HEX_FAST_PHYSICS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    numerics._reset_for_tests()
    oml._kernels_on.cache_clear()
    yield
    numerics._reset_for_tests()
    oml._kernels_on.cache_clear()


def test_strict_compiles_the_reference_text(monkeypatch):
    monkeypatch.setattr("woof.hex.mpasphys.binary32_source.form", lambda numerics=None: "strict")
    assert oml._source("// header") == "// header\n" + oml.CUDA_SOURCE


def test_the_default_text_replaces_the_column_alone(default_run):
    text = oml._source("")
    assert text.startswith(oml.FAST_COLUMN) and text.count("void oml_column(") == 1
    from woof import fp32
    assert fp32.source_for(text) == text                 # the engine's binary32 pass leaves its widths alone
    assert "void oml_run(" in text and "void oml_init(" in text


@pytest.mark.gpu
@pytest.mark.parametrize("dt,net", ((18., -150.), (18., 150.), (90., 50.)))
def test_a_layer_keeps_the_heat_it_is_given(default_run, dt, net):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as absent:
        pytest.skip(str(absent))
    n, steps = 512, int(86400/dt)
    sst = (cp.linspace(295., 303., n)).astype(cp.float32)
    zero, one = cp.zeros(n, cp.float32), cp.ones(n, cp.float32)
    fields = {name: zero.copy() for name in oml.STATE_FIELDS}
    fields.update(t_oml=sst.copy(), t_oml_initial=sst.copy(), skintemp=sst.copy(), h_oml=DEPTH*one,
                  h_oml_initial=DEPTH*one, t_oml_200m_initial=sst-5, ust=.3*one, sfc_emiss=one.copy())
    heat = lambda: (fields["t_oml"].astype("f8")*fields["h_oml"] + (sst.astype("f8")-GAMMA*(fields["h_oml"].astype("f8")
                    - DEPTH))*(400.-fields["h_oml"]) - .5*GAMMA*(400.-fields["h_oml"].astype("f8"))**2)*4.2e6
    start = heat()
    for step in range(steps):
        fields["glw"][...] = STBOLT*fields["t_oml"]**4
        fields["hfx"][...] = -net+5*np.sin(.37*step)
        oml.oml1d(fields, u=10*one, v=zero, coriolis=5.e-5*one, n_cells_solve=n, stbolt=STBOLT, gravity=9.81,
                  dt_pbl=dt, gamma=GAMMA, relaxation=0.)
    kept = float((heat()-start).mean())/(net*steps*dt)
    assert kept == pytest.approx(1., abs=.02)          # MPAS's words keep 0.17, 2.33 and 1.42 of these


@pytest.mark.gpu
def test_snow_cools_the_layer_of_a_default_run_alone(default_run, monkeypatch):
    """MPAS's slab has no snow: 5 mm a day are 19.3 W/m2 it never lost. Strict numerics keeps MPAS's forcing."""
    cp = pytest.importorskip("cupy")
    pools = {"hfx": cp.full(4, 10., cp.float32), "rainncv": cp.asarray([5*18/86400]*4, cp.float32),
             "sr": cp.asarray([1., 0., .5, 1.], cp.float32)}
    taken = cp.asnumpy(oml._with_melting_snow(pools, 18.)) - 10.
    np.testing.assert_allclose(taken, 19.304*np.array([1., 0., .5, 1.]), rtol=1e-3)
    assert float(pools["hfx"][0]) == 10.                 # the model's own flux is not touched
    monkeypatch.setattr("woof.hex.mpasphys.binary32_source.form", lambda numerics=None: "strict")
    assert oml._with_melting_snow(pools, 18.) is pools["hfx"]


def test_the_slab_is_told_the_dynamics_step():
    """With config_pbl_interval the slot's dt is the interval, and the snow of one step was spread over all of it: 3.9 W/m2
    for 19.3 at a 18 s step and a 90 s interval."""
    from types import SimpleNamespace
    from woof.hex.mpasphys.driver_v842 import PhysicsDriver
    seen = []
    config = SimpleNamespace(execution_options={}, service_backends={}, selectors={"oml": "oml1d"}, backends={"oml": "hex-cuda"},
                             corrections=frozenset(), active=lambda name: False)
    driver = object.__new__(PhysicsDriver)
    driver.config, driver.hooks, driver.calls = config, SimpleNamespace(), []
    driver.manager = SimpleNamespace(scheme_dt={"oml": 90.0}, dt=18.0)
    driver.registry = SimpleNamespace(run=seen.append)
    from woof.hex.mpasphys.driver_v842 import StepFlags
    import dataclasses
    flags = StepFlags(**{f.name: False for f in dataclasses.fields(StepFlags)})
    driver._call("oml", 1, 0.0, flags, {}, slot="oml")
    assert seen[0].dt == 90.0 and seen[0].options["dynamics_dt"] == 18.0


@pytest.mark.gpu
def test_the_slabs_snow_uses_the_dynamics_step(default_run, monkeypatch):
    cp = pytest.importorskip("cupy")
    taken = []
    monkeypatch.setattr(oml, "_launch", lambda fields, *a, **k: taken.append(fields["hfx"]))
    zero = lambda: cp.zeros(4, cp.float32)
    pools = {name: zero() for name in oml.STATE_FIELDS}
    pools.update(rainncv=cp.full(4, 5*18/86400, cp.float32), sr=cp.ones(4, cp.float32))
    wind = cp.zeros((1, 4), cp.float32)
    oml.driver_oml1d({"config_oml1d": True, "config_oml_gamma": .14, "config_oml_relaxation_time": 0., "dynamics_dt": 18.},
                     {"latCell": zero(), "nCellsSolve": 4}, {"uReconstructZonal": wind, "uReconstructMeridional": wind}, pools,
                     {name: zero() for name in ("skintemp", "sst", "xland")}, dt_pbl=90., stbolt=5.67e-8, gravity=9.8,
                     omega=7.292e-5)
    np.testing.assert_allclose(cp.asnumpy(taken[0]), 19.304, rtol=1e-3)
