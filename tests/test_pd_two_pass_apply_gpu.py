"""The two-pass positive-definite apply (GPUWM_DYCORE_FAST_ADVECTION=1) writes pd_renorm_apply's words.

The breakage this prevents: pd_scale_field stores each cell's renormalisation
factor once and pd_renorm_apply_scaled reads the donors' factors from it instead
of recomputing them.  A donor read from the wrong cell, or a reordered tendency
sum, would change every hydrometeor at the end of each step.  Both paths add into
the same random tendency from the same mixed-sign fluxes; every word is compared.
"""
import numpy as np
import pytest

from conftest import requires_gpu


class _Coord:
    def __init__(self, f, nz, rng):
        self.c1h = f(np.linspace(1.0, 0.1, nz))
        self.c2h = f(np.linspace(0.0, 5e3, nz))
        self.rdnw = f(-nz * (1 + 0.1 * rng.random(nz)))
        self._scratch = {}

    def scratch(self, shape, name):
        import cupy as cp
        if name not in self._scratch:
            self._scratch[name] = cp.full(shape, np.nan, cp.float32)
        return self._scratch[name]


def _inputs(nz, ny, nx, seed):
    import cupy as cp
    rng = np.random.default_rng(seed)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    q0 = f(1e-4 * rng.random((nz, ny, nx)) * (rng.random((nz, ny, nx)) > 0.3))
    fl = lambda s: f(2e-3 * rng.standard_normal(s))
    fluxes = [fl((nz, ny, nx + 1)), fl((nz, ny, nx + 1)), fl((nz, ny + 1, nx)),
              fl((nz, ny + 1, nx)), fl((nz + 1, ny, nx)), fl((nz + 1, ny, nx))]
    for z in fluxes[4:]:
        z[0] = 0
        z[nz] = 0
    return (q0, f(8.5e4 + 3e3 * rng.random((ny, nx))), fluxes, _Coord(f, nz, rng),
            f(1.0 + 0.05 * rng.random((ny, nx))), f(1e-6 * rng.standard_normal((nz, ny, nx))))


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("open_x,open_y", [(True, True), (False, False), (True, False)])
@pytest.mark.parametrize("has_msf", [True, False])
def test_two_pass_apply_writes_the_one_pass_words(open_x, open_y, has_msf, monkeypatch):
    import cupy as cp
    from woof.core import launch_observer, moist
    from woof.wrf_exact import ADVECTION_ENABLED
    if ADVECTION_ENABLED:
        pytest.skip("the strict advection build keeps pd_renorm_apply")
    nz, ny, nx = 11, 29, 37
    q0, mu, fluxes, coord, msft, tend0 = _inputs(nz, ny, nx, 5 + open_x + 2 * open_y)
    from woof.core import dycore_fast
    out = []
    for observer, fast in (((lambda *a, **k: None), False), (None, True)):
        # the one-pass kernel (an attached observer keeps it), then the opt-in two-pass pair
        monkeypatch.setattr(launch_observer, "OBSERVER", observer)
        monkeypatch.setattr(dycore_fast, "advection_enabled", lambda fast=fast: fast)
        tend = tend0.copy()
        moist.launch_pd_renorm_apply(q0, mu, *fluxes, tend=tend, coord=coord, dx=3000.0,
                                     dy=3000.0, dt=15.0, msft=msft if has_msf else None,
                                     has_msf=has_msf, open_x=open_x, open_y=open_y)
        out.append(cp.asnumpy(tend).view(np.uint32))
    assert (out[0] != cp.asnumpy(tend0).view(np.uint32)).any()
    np.testing.assert_array_equal(out[1], out[0])
