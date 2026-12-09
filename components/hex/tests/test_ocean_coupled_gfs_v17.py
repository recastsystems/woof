"""The coupled ocean is stepped by a gfs_v17 step (0.7.6).

THE BREAKAGE THIS PREVENTS (published 0.7.5): `woof hex global ... --forecast-arg=--ocean-mode=coupled` on the
gfs_v17 suite (the default of a plain global run) built the ocean and its weights and never stepped it: the window
sums were taken only in the Noah-MP sea-ice hook, which the GFS suite does not run. A 1 h 120 km run from GFS 4 Dec
2026 00Z at 300 s ended with 0 couplings on 0.7.5 and 4 (heat and water books closed to under 1e-15) here.

CPU: the hook's routing. GPU (marked): the step's precipitation is the grid-scale plus the convective amount, and the
ocean's top level reaches the GFS pool's NSST reference with the water skin keeping its offset.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_arwen_physics_v841 as arwen
from woof.hex import ocean_coupled


class _Ocean:
    def __init__(self):
        self.calls = []

    def step_gfs_v17(self, seam, dt, rain):
        self.calls.append((seam, dt, rain))


def _backend(ocean, *, gfs_group, convective=None):
    host = SimpleNamespace(f={} if convective is None else {
        "lwe_thickness_of_convective_precipitation_amount_on_dynamics_timestep": convective})
    seam = SimpleNamespace(gfs_physics_group=gfs_group, _gfs_host=host)
    return SimpleNamespace(_surface_updates=SimpleNamespace(ocean=ocean), _seam=seam,
                           _constructor=SimpleNamespace(n_columns=4))


def test_only_a_gfs_v17_step_with_a_coupled_ocean_takes_the_hook():
    step = arwen.CudaArwenPhysicsBackendV841._step_coupled_ocean_gfs_v17 \
        if hasattr(arwen, "CudaArwenPhysicsBackendV841") else None
    if step is None:
        step = next(getattr(c, "_step_coupled_ocean_gfs_v17") for c in vars(arwen).values()
                    if isinstance(c, type) and hasattr(c, "_step_coupled_ocean_gfs_v17"))
    ocean = _Ocean()
    step(_backend(ocean, gfs_group=False), {}, 300.0)                       # the Noah-MP hook's suites
    step(_backend(None, gfs_group=True), {}, 300.0)                        # no coupled ocean
    assert ocean.calls == []
    assert hasattr(ocean_coupled.CoupledOcean, "step_gfs_v17")


@pytest.mark.gpu
def test_the_step_rain_is_grid_scale_plus_convective_and_the_sst_reaches_the_nsst_reference():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    step = next(getattr(c, "_step_coupled_ocean_gfs_v17") for c in vars(arwen).values()
                if isinstance(c, type) and hasattr(c, "_step_coupled_ocean_gfs_v17"))
    ocean = _Ocean()
    backend = _backend(ocean, gfs_group=True, convective=cp.asarray([0.001, 0.0, 0.002, -1e-9], np.float32))
    step(backend, {"rainncv": cp.asarray([1.0, 2.0, 0.0, 0.0], np.float32)}, 300.0)
    (_, dt, rain), = ocean.calls
    assert dt == 300.0
    np.testing.assert_allclose(cp.asnumpy(rain), [2.0, 2.0, 2.0, 0.0], rtol=1e-6, atol=1e-6)

    o = object.__new__(ocean_coupled.CoupledOcean)
    o.owned = cp.asarray([True, True, False, True])
    gf = {"reference_sea_surface_temperature": cp.full(4, 290.0, cp.float32),
          "sea_surface_temperature": cp.asarray([291.0, 300.0, 290.0, 289.0], cp.float32),
          "surface_skin_temperature_over_water": cp.zeros(4, cp.float32)}
    o._publish_gfs_v17(gf, cp.asarray([295.0, 295.0, 295.0, 250.0]))
    np.testing.assert_allclose(cp.asnumpy(gf["reference_sea_surface_temperature"]), [295.0, 295.0, 290.0, 271.2],
                               rtol=1e-6)
    # the skin keeps its offset from the reference, clipped to -3..5 K; a cell the ocean does not own is untouched
    np.testing.assert_allclose(cp.asnumpy(gf["sea_surface_temperature"]), [296.0, 300.0, 290.0, 271.2], rtol=1e-6)
    np.testing.assert_allclose(cp.asnumpy(gf["surface_skin_temperature_over_water"]), [296.0, 300.0, 0.0, 271.2],
                               rtol=1e-6)
