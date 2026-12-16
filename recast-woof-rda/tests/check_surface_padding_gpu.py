"""Check the surface block using the 15 km cut.nc and two separate padded seeds."""

from types import SimpleNamespace

import cupy as cp
from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
from woof_rda.engines.fourdvar.inner_physics_control_and_obs import (
    InnerPhysicsControlTransform,
    Surface2DCoarseB,
)


class NoAtmosphere:
    """Restrict the test to the surface control block."""

    def forward(self, v):
        assert v.size == 0
        return {}, None

    def adjoint(self, g, cache):
        return cp.empty(0, dtype="f")


def check_surface():
    geom = MpasGpuGeometry.from_mpas_nc("cut.nc")
    n = geom.nCells
    assert (n, geom.nVert) == (94592, 59)
    print(cp.cuda.runtime.getDeviceProperties(0)["name"], cp.__version__, n, geom.nVert)
    tr = InnerPhysicsControlTransform.__new__(InnerPhysicsControlTransform)
    tr.model = SimpleNamespace(
        n_cells=n,
        n_cells_pad=n + 1,
        tskin0_d=cp.full(n + 1, 294.0, "f"),
        tsoil0_d=cp.full(n + 1, 291.0, "f"),
    )
    tr.n_atm = 0
    tr.atm_xform = NoAtmosphere()
    tr.sfc_B = Surface2DCoarseB(geom)
    tr.total_size = tr.sfc_B.coarse_size
    tr.sigma_tskin, tr.soil_couple = 2.0, 0.45
    tr.land_keep_nC = cp.ones(n, "f")
    direction = cp.linspace(0.3, 1.4, tr.total_size, dtype="f")
    plus, cache = tr.forward(direction)
    minus, _ = tr.forward(-direction)
    ok = True
    for key in ("tskin", "tsoil"):
        fd = float(plus[key][-1] - minus[key][-1]) * 0.5
        assert plus[key][0] == plus[key][-1]
        for idx in (0, -1):
            seed = cp.zeros(n + 1, "f")
            seed[idx] = 1
            g = tr.adjoint({key: seed}, cache)
            assert float(seed.sum()) == 1.0 and float(seed[idx]) == 1.0
            ad = float(cp.sum(g * direction, dtype="d"))
            err = abs(fd - ad) / max(abs(fd), abs(ad))
            print(key, idx, fd, ad, err, flush=True)
            ok &= fd != 0 and err < 1.0e-4
    assert ok


if __name__ == "__main__":
    check_surface()
