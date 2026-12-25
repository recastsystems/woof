"""Radiation sees all the ice a scheme carries, the boundary layer and cumulus the first class only (WRF)."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import physics


class _Seen(Exception):
    pass


def _state(**more):
    ice = lambda x: np.full((3, 2, 2), x, np.float32)
    return SimpleNamespace(qc=ice(1e-4), qi=ice(2e-5), elapsed_seconds=0.0,
                           scratch=lambda shape, name: np.zeros(shape, np.float32), **more)


def _radiation_input(state):
    """What the driver hands the radiation scheme, taken at the call itself."""
    def scheme(*, atmosphere, fields, state, cfg):
        raise _Seen(atmosphere, state)
    driver = SimpleNamespace(fields={}, cumulus_callable=None, radiation_callable=scheme)
    atmosphere = {"qc": state.qc, "qi": state.qi}
    driver._with_cumulus_clouds = physics.PhysicsDriver._with_cumulus_clouds.__get__(driver)
    with pytest.raises(_Seen) as seen:
        physics.PhysicsDriver._run_radiation(driver, atmosphere, state, SimpleNamespace(
            mp_physics=52, icloud=1, cu_rad_feedback=False, alb_sol=0))
    return seen.value.args


@pytest.mark.parametrize("more,total", [
    ({}, 2e-5),
    ({"qi2": np.full((3, 2, 2), 3e-5, np.float32)}, 5e-5),                                    # P3 with two ice classes
    ({"qi2": np.full((3, 2, 2), 3e-5, np.float32), "qi3": np.full((3, 2, 2), 1e-4, np.float32),
      "_registered_mass_slots": ("qi", "qi2", "qi3")}, 1.5e-4),                               # Jensen ISHMAEL
])
def test_every_radiation_scheme_is_handed_the_total_ice(more, total):
    """WRF module_radiation_driver.F:1284-1304 adds the classes before any scheme is chosen. Dudhia, RRTM, CAM, FLG and
    the Goddard schemes read ``state.qi``, so the second and third class were clear sky to them."""
    from woof.core.physics_inventory import registered_ice_mass_for_radiation
    state = _state(**more)
    first = state.qi.copy()
    atmosphere, seen = _radiation_input(state)
    np.testing.assert_allclose(seen.qi, total, rtol=1e-6)
    np.testing.assert_allclose(atmosphere["qi"], total, rtol=1e-6)
    # a scheme that adds the classes itself (RRTMG, RRTMGP) must not count them twice
    np.testing.assert_allclose(registered_ice_mass_for_radiation(seen), total, rtol=1e-6)
    np.testing.assert_array_equal(state.qi, first)
    np.testing.assert_array_equal(seen.qc, state.qc)


def test_the_boundary_layer_is_handed_the_first_class_in_both_forms(monkeypatch):
    """WRF's PBL and cumulus drivers take moist(P_QI) alone (first_rk_step_part1.F:1073, 1257). The strict form handed them
    qi + qi2, so the mixing of the second class was added to the first."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("needs a card")
    nz, ny, nx = 4, 3, 3
    full = lambda value, *shape: cp.full(shape or (nz, ny, nx), value, cp.float32)
    phb = cp.asarray(np.arange(nz + 1) * 4905.0, cp.float32)
    state = SimpleNamespace(
        p=full(8e4), u=full(5.0, nz, ny, nx + 1), v=full(1.0, nz, ny + 1, nx), phb=phb, php=full(0.0, nz + 1, ny, nx),
        qv=full(1e-3), qc=full(0.0), qr=full(0.0), qi=full(2e-5), qs=None, qi2=full(3e-5), alt=full(1.0),
        c1h=full(1.0, nz), c2h=full(0.0, nz), dnw=full(-0.25, nz), p_top=np.float32(5000.0),
        total_theta=lambda: full(300.0), total_mu=lambda: full(9e4, ny, nx),
        scratch=lambda shape, name: cp.zeros(shape, cp.float32))
    fused = physics._prepare_atmosphere_fused(state)
    monkeypatch.setattr(physics, "_prepare_atmosphere_fused", lambda state: None)
    for atmosphere in (fused, physics._prepare_atmosphere(state)):
        np.testing.assert_array_equal(cp.asnumpy(atmosphere["qi"]), cp.asnumpy(state.qi))
