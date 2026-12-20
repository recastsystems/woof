"""A dilute graupel population must not produce spurious radar echoes."""

import numpy as np
import pytest

from conftest import requires_gpu


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("grid_id, arm", [
    (1, None), (2, None), (1, "nssl2m-ysu"), (1, "nssl2m-mynn"),
])
@pytest.mark.parametrize("ccn", [0.5e9, 0.4e9])
def test_graupel_number_after_condensation(grid_id, arm, ccn):
    import cupy as cp

    from woof.config import RunConfig
    from woof.core.nssl2_runtime import NSSL2RuntimeFields
    from woof.core.physics import initialize_physics
    from woof.core.state import DomainState
    from woof.ensemble.wofs_recipe import PHYSICS_ARMS

    options = dict(PHYSICS_ARMS)[arm] if arm else {"mp_physics": 18}
    cfg = RunConfig(nx=4, ny=1, nz=3, dx=320., dy=320., dt=1.,
                    ztop=1500., run_seconds=2., moist=True,
                    grid_id=grid_id, nssl_cccn=ccn, **options)
    state = DomainState(cfg)
    driver = initialize_physics(state, cfg)
    state.p.fill(38000.)
    state.w.fill(0.)
    rho = np.float32(0.48580024)
    fields = NSSL2RuntimeFields(
        theta=cp.full_like(state.p, 318.49), rho=cp.full_like(state.p, rho),
        pressure=state.p, pii=cp.full_like(state.p, 0.76),
        dz=cp.full_like(state.p, 500.), w=state.w)
    # Post-growth mass, volume fraction and concentration from a 320 m
    # column. WRF 4.6.1 returned 3.8494192e-5 /kg after the complete step.
    # Vary only volume, concentration and the activity threshold next to it.
    mass = np.float32(7.117811e-10)
    volume = rho * mass / np.float32(900.)
    sparse = np.float32(9.783665e-7)
    expected = np.float32(3.8494192e-5) * rho
    for dt in (1., 4. / 3.):
        binding = driver.nssl2_binding.with_step(dt)
        ws = binding.workspace
        ws.state.fill(0.)
        ws.field("qv").fill(1.16e-4)
        # Exercise the dry-cell early exit at background CCN as well as
        # the ordinary warm adjustment on the same launch.
        ws.field("qnn")[0].fill(rho * (np.float32(ccn) / np.float32(1.225)))
        ws.field("qg")[:] = cp.asarray([mass, mass, mass, 1.e-12], dtype="f")
        ws.field("qvolg")[:] = cp.asarray(
            [volume, 2 * volume, volume, rho * 1.e-12 / 500.], dtype="f")
        ws.field("qng")[:] = cp.asarray([sparse, sparse, 1.e-3, sparse], dtype="f")
        before = {k: ws.field(k).copy() for k in ("qg", "qvolg", "qng")}
        binding.hooks.nucond_qvexcess(ws, fields)
        cp.testing.assert_array_equal(ws.field("qg"), before["qg"])
        cp.testing.assert_array_equal(ws.field("qvolg"), before["qvolg"])
        want = [expected, expected * 2.**0.25, 1.e-3, sparse]
        np.testing.assert_allclose(
            ws.field("qng").get(), np.broadcast_to(want, state.p.shape),
            rtol=2.e-6, atol=0.)
