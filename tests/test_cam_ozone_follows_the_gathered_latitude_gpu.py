"""CAM radiation on tiles and several cards uses the ozone of its own columns.

A rank and a tile buffer are built on neutral geography, 35 N everywhere, and the real latitudes are gathered into the
scheme afterwards.  CAM made its ozone columns in its constructor, so a cut run took the ozone of 35 N at every column:
200 of 623 arrays of thompson-mp8-ysu-mm5-noah-cam3-v1 differed after five minutes at 36 N (22 Dec 2026).
"""
import datetime
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _call(built_at, latitude, nz=40):
    """One CAM call at ``latitude`` by a scheme built at ``built_at``."""
    from woof.config import RunConfig
    from woof.core.cam3 import Cam3Radiation
    from woof.core.cam3_memory import CAM_FIELDS_2D, CAM_FIELDS_3D
    ny, nx = latitude.shape
    on = lambda a: cp.asarray(np.ascontiguousarray(np.broadcast_to(a, (np.shape(a)[0], ny, nx)), np.float32))
    p8 = np.linspace(97000.0, 5000.0, nz + 1)[:, None, None]
    z8 = -7500.0 * np.log(p8 / 1e5)
    p, z = 0.5 * (p8[1:] + p8[:-1]), 0.5 * (z8[1:] + z8[:-1])
    t = np.maximum(300.0 - 6.5e-3 * z, 210.0)
    atmosphere = dict(temperature=on(t), pressure=on(p), p_interface=on(p8), exner=on((p / 1e5) ** (287 / 1004.5)),
                      rho=on(p / 287 / t), dz=on(np.diff(z8, axis=0)), z_interface=on(z8), qv=on(0.016 * (p / 1e5) ** 3))
    flat = lambda value: cp.full((ny, nx), value, cp.float32)
    fields = dict(tsk=flat(303), emiss=flat(0.96), albedo=flat(0.2), xland=flat(1), xice=flat(0), snow=flat(0))
    fields.update({name: flat(0) for name in CAM_FIELDS_2D})
    fields.update({name: cp.zeros((nz, ny, nx), cp.float32) for name in CAM_FIELDS_3D})
    state = SimpleNamespace(elapsed_seconds=0.0, znu=cp.linspace(0.99, 0.01, nz, dtype=cp.float32), p_top=5000.0,
                            qc=cp.zeros((nz, ny, nx), cp.float32), qi=cp.zeros((nz, ny, nx), cp.float32))
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0, run_seconds=600.0,
                    mp_physics=8, ra_lw_physics=3, ra_sw_physics=3, radt_minutes=3.0)
    scheme = Cam3Radiation(datetime.datetime(2024, 5, 25, 18), built_at, np.full((ny, nx), -97.0))
    scheme.latitude_deg[...] = cp.asarray(latitude, cp.float32)          # what the geography gather does
    out = scheme(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    return {name: cp.asnumpy(value) for name, value in dict(out.boundary_fluxes, heating=out.rthratensw).items()}


@pytest.mark.gpu
def test_a_window_built_on_neutral_latitude_answers_as_the_domain_does():
    latitude = np.linspace(25.0, 65.0, 32).reshape(4, 8)
    domain = _call(latitude, latitude)
    window = _call(np.full((4, 8), 35.0), latitude)
    assert [name for name in domain if domain[name].tobytes() != window[name].tobytes()] == []
    # the ozone matters here: at 65 N the ozone of 35 N is another answer
    wrong = _call(np.full((4, 8), 35.0), np.full((4, 8), 35.0))
    assert domain["lwdnt"][-1, -1] != wrong["lwdnt"][-1, -1]
