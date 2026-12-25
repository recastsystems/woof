"""With no convection scheme the held cumulus stack is one shared zero backing.

THE BREAKAGE (3.0.19): a domain with ``cu_physics = 0`` (the 3 km default) held five full 3-D zero fields as its
cumulus tendencies, priced and allocated on the card (0.41 GiB at 752 x 600 x 49), and added them in at every
composition. The five now share one zero backing, priced once; the composition still reads it, so the composed
tendencies keep their bytes (a -0.0 sum still becomes +0.0, as before).
"""
from types import SimpleNamespace

import numpy as np
import pytest

FIVE = ("ru", "rv", "rtheta", "rqv", "rqc")


def _cfg(**overrides):
    from woof.config import RunConfig
    base = dict(nx=5, ny=4, nz=3, dx=3000., dy=3000., dt=15., ztop=15000., run_seconds=60.,
                moist=True, bl_pbl_physics=1, ra_lw_physics=4, ra_sw_physics=4, cu_physics=0)
    base.update(overrides)
    return RunConfig(**base)


def test_which_cumulus_components_share_the_zero_backing():
    from woof.core.physics_inventory import held_zero_cumulus_components, inactive_les_tendency_components
    assert held_zero_cumulus_components(_cfg()) == FIVE
    assert held_zero_cumulus_components(_cfg(cu_physics=1)) == ("ru", "rv")
    assert held_zero_cumulus_components(_cfg(cu_physics=3)) == ()
    les = _cfg(km_opt=2, bl_pbl_physics=0)
    assert held_zero_cumulus_components(les) == inactive_les_tendency_components(les) == FIVE


def test_the_estimate_prices_one_cumulus_backing_without_convection():
    from woof.core.preflight import physics_array_shapes
    shapes = physics_array_shapes(_cfg())
    assert sum(f"cumulus_tendencies/{name}" in shapes for name in FIVE) == 1
    with_kf = physics_array_shapes(_cfg(cu_physics=1))
    assert sum(f"cumulus_tendencies/{name}" in with_kf for name in FIVE) == 4


def test_the_shared_stack_composes_to_the_same_bytes(monkeypatch):
    from woof.core import physics as ph
    from woof.core.physics_inventory import held_zero_cumulus_components
    monkeypatch.setattr(ph, "cp", np)
    cfg = _cfg()
    shape = (cfg.nz, cfg.ny, cfg.nx)
    state = SimpleNamespace(p=np.zeros(shape, np.float32))
    shared = ph.PhysicsTendencies.zeros(state, shared_zero_components=held_zero_cumulus_components(cfg))
    for name in FIVE:
        assert np.shares_memory(shared.ru, getattr(shared, name)), name
        assert not np.any(getattr(shared, name))
    rates = (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) - 30) * np.float32(.001)
    rates.reshape(-1)[:3] = np.float32(-0.0)
    targets = []
    for cumulus in (ph.PhysicsTendencies.zeros(state), shared):
        pbl = ph.PhysicsTendencies.zeros(state)
        radiation = ph.PhysicsTendencies.zeros(state)
        for name in ("rtheta", "rqv", "rqc"):
            getattr(pbl, name)[...] = rates
            getattr(radiation, name)[...] = np.float32(-0.0)
        pbl.ru[...] = np.float32(-0.0)
        driver = SimpleNamespace(radiation_active=True, cu_physics=0, fire_tendencies=None,
                                 pbl_tendencies=pbl, radiation_tendencies=radiation,
                                 cumulus_tendencies=cumulus, tendencies=ph.PhysicsTendencies.zeros(state))
        ph.PhysicsDriver._compose_tendencies(driver, cfg)
        targets.append(driver.tendencies)
    for name in FIVE:
        np.testing.assert_array_equal(getattr(targets[0], name).view(np.uint32),
                                      getattr(targets[1], name).view(np.uint32))


@pytest.mark.parametrize("pbl", [1, 0])
def test_a_built_driver_without_convection_holds_one_cumulus_backing(monkeypatch, pbl):
    """The driver a run builds, on NumPy: the five cumulus components are one zero backing."""
    from test_restart import _cfg as _restart_cfg, _shim_driver_state
    cfg = _restart_cfg(moist=True, mp_physics=8, bl_pbl_physics=pbl, km_opt=4 if pbl else 2,
                       sf_sfclay_physics=1 if pbl else 0, ra_lw_physics=4, ra_sw_physics=4,
                       cu_physics=0)
    _state, driver = _shim_driver_state(cfg, monkeypatch)
    cumulus = driver.cumulus_tendencies
    for name in FIVE:
        assert np.shares_memory(cumulus.ru, getattr(cumulus, name)), name
        assert not np.any(getattr(cumulus, name))
    assert not np.shares_memory(cumulus.rtheta, driver.tendencies.rtheta)
