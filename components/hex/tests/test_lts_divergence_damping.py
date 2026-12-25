"""A rate class damps the divergence as fast as the fixed step does on the same cells.

THE BREAKAGE THIS PREVENTS (0.7.15 and earlier): MPAS's divergence damping takes the same share of the divergence out in
every acoustic sub-step, whatever its length (mpas_atm_time_integration.F:4154-4183). A class of rate r takes r times
fewer sub-steps and kept the fixed step's coefficient, so its cells were damped r times less: from noise in the winds of
24 km cells (rate 8, 144 s steps) four times the fixed step's divergence was left after 12 minutes. Every moving run and
every run with local time steps had it in all but its finest cells."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")


def _bound(module, name, config, base_dt, seconds):
    """The configuration the coordinator gives a class driver for a step of ``seconds``."""
    import importlib

    coordinator = getattr(importlib.import_module(module), name)
    unit = SimpleNamespace(configs={}, driver=SimpleNamespace(config=config))
    for step in seconds:
        coordinator._bind_dt(SimpleNamespace(base_dt=base_dt), unit, step)
        yield unit.driver.config


def _config(**values):
    from woof.hex.config_v841 import V841DryDycoreConfig

    names = V841DryDycoreConfig.__dataclass_fields__
    return V841DryDycoreConfig(**{k: v for k, v in dict(config_dt=18.0, config_smdiv=0.1, config_divergence_damping=True,
                                                    config_time_integration_order=2, config_number_of_sub_steps=4,
                                                    **values).items() if k in names})


@pytest.mark.parametrize("module, name", [("woof.hex.cuda_fullstep_lts_active", "FullStepLtsActive"),
                                          ("woof.hex.cuda_fullstep_lts_multi", "FullStepLtsMulti")])
def test_a_class_damps_the_same_share_a_second(module, name):
    pytest.importorskip("cupy")
    config = _config()
    # a class of rate 8, then an event tail in which it steps with a class of rate 2, then its own step again
    for got, seconds in zip(_bound(module, name, config, 18.0, (144.0, 36.0, 18.0, 144.0)), (144.0, 36.0, 18.0, 144.0)):
        assert got.config_dt == seconds
        assert got.config_smdiv / got.config_dt == pytest.approx(config.config_smdiv / 18.0, rel=1e-12)
        assert replace(got, config_dt=18.0, config_smdiv=0.1) == config     # nothing else moves


def test_noise_leaves_a_class_step_as_it_leaves_the_fixed_steps(tmp_path):
    """hex's own CPU dry step: noise in the winds of 24 km cells, one class step of 144 s against eight of 18 s."""
    from woof.hex import driver as dry
    from woof.hex import moving_jolt_check as check
    from woof.hex.fullstep_lts_classes import class_step_config
    from woof.hex.moving_state import mass_flux_divergence
    from woof.hex import engines
    from site_support import engine_bridge_or_skip

    engine_bridge_or_skip(engines.MESH, "the noise check's refined mesh")
    check.build_family(tmp_path, members=1, log=lambda *a: None)
    radius = check.EARTH_RADIUS_M
    try:
        mesh = check.setup(tmp_path / "refined-0.nc", 55)[0]
        check.EARTH_RADIUS_M = radius * 24000.0 / float(np.median(mesh.arrays["dcEdge"]))
        mesh, config, coefficients, winds = check.setup(tmp_path / "refined-0.nc", 55)
        a = mesh.arrays
        state, saved, p = check.fixture(mesh, np.zeros(len(a["areaCell"])), case="steep")
    finally:
        check.EARTH_RADIUS_M = radius
    # the finest cells of the mesh are 3 km: the length MPAS's damping takes
    finest = 0.1 * 3000.0 / float(np.asarray(a["nominalMinDc"]))
    config = replace(config, config_dt=18.0, config_smdiv=finest, config_divergence_damping=True)
    noise = np.random.default_rng(1).normal(0.0, 1.0, len(a["dcEdge"]))[None, :]
    ends = a["cellsOnEdge"]
    rho_edge = 0.5 * (state.rho[:, ends[:, 0]] + state.rho[:, ends[:, 1]])
    state = replace(state, rho_u=(state.rho_u + rho_edge * noise).astype(np.float32))
    saved = replace(saved, normal_velocity=(saved.normal_velocity + noise).astype(np.float32))

    def left(step_config, steps):
        d = dry.DryDycoreDriver(p.mesh, p.vertical, p.reference, step_config, advection_coefficients=coefficients,
                                terrain_metrics=p.terrain_metrics, reference_wind_profiles=winds)
        s, v = state, saved
        for _ in range(steps):
            result = d.step(s, saved_diagnostics=v)
            s, v = result.state, result.saved_diagnostics
        return float(np.sqrt((mass_flux_divergence(np.asarray(s.rho_u), a) ** 2).mean()))

    fixed = left(config, 8)
    klass = left(class_step_config(SimpleNamespace(config=config), 144.0, 18.0), 1)
    as_before = left(replace(config, config_dt=144.0), 1)
    assert klass == pytest.approx(fixed, rel=0.15)
    assert as_before > 3.0 * fixed


@pytest.mark.parametrize("native_stored_inverse", [True, False])
def test_the_dynamics_only_local_step_damps_every_class_as_the_fixed_step_does(monkeypatch, native_stored_inverse):
    """--local-timestep: a class of rate r takes one sub-step r times as long, so the pressure change it damps with is
    r times larger, and the coefficient has to be the fixed step's.

    THE BREAKAGE THIS PREVENTS (every --local-timestep run up to 0.7.15's candidate): it was divided by the class's own
    sub-step, and a class damped r times less a second than the fixed step on the same cells."""
    from woof.hex import cuda_driver_lts as local
    from woof.hex.cuda_horizontal import CudaHorizontal

    classes, fixed = [], []
    monkeypatch.setattr(local.ltsk, "launch", lambda name, size, arguments, **_: classes.append(arguments))
    mesh = SimpleNamespace(nominal_min_dc=3000.0, cells_on_edge=None, spec_zone_mask_edge=None)
    shape = dict(mesh=mesh, ncells=4, nedges=9, nlev=5)
    attachment = local.LocalTimestepAttachment.__new__(local.LocalTimestepAttachment)
    attachment.driver = SimpleNamespace(horizontal=SimpleNamespace(**shape), cache=None)
    attachment._active_edge_lists = [(np.arange(3), 3, 1), (np.arange(2), 2, 2), (np.arange(4), 4, 3)]
    words = (np.zeros((5, 9), np.float32), None, None, None)
    options = dict(dts=2.5, config_smdiv=0.1, in_place=True, native_stored_inverse=native_stored_inverse)
    attachment.divergence_damping_3d(*words, **options)
    same = lambda name, value: value
    CudaHorizontal.divergence_damping_3d(
        SimpleNamespace(**shape, _edge_field=same, _cell_field=same,
                        _launch=lambda name, size, arguments: fixed.append(arguments)), *words, **options)
    assert len(classes) == 3 and len(fixed) == 1
    assert [arguments[5] for arguments in classes] == [fixed[0][5]] * 3
