"""One spacing per column in the GSL and WRF orographic drag, the MYNN surface layer and the revised MM5 one: each column
is the word the scheme gives on a grid of that column's spacing, WRF's own Fortran at each spacing for the drag."""
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu
ORACLE = Path(__file__).resolve().parents[1] / "woof" / "data" / "terrain_drag" / "oracle"


def _same(a, b):
    assert (cp.asnumpy(a).view(np.uint32) == cp.asnumpy(b).view(np.uint32)).all()


def test_the_surface_layers_read_each_columns_spacing():
    from woof.core.mynn_sfclay import mynn_surface_layer
    from woof.core.sfclay import sfclay
    n = 48
    f = lambda a: cp.asarray(np.broadcast_to(a, (1, n)), cp.float32).copy()
    wind = np.linspace(0.2, 9.0, n)
    where = np.arange(n) % 3
    spacing = cp.asarray(np.array([3000.0, 15000.0, 96000.0])[where][None], cp.float32)
    base = dict(u1=f(wind), v1=f(0.5), t1=f(299.0), qv1=f(0.015), p1=f(1.0e5), rho1=f(1.15), dz1=f(40.0), u2=f(wind + 1),
                v2=f(0.5), dz2=f(60.0), psfc=f(1.005e5), tsk=f(302.0), pblh=f(800.0), mavail=f(1.0), hfx=f(20.0),
                qfx=f(3e-5), znt=f(2e-4), qsfc=f(0.02), ust=f(0.2), xland=f(2.0), snowh=f(0.0))
    mixed = mynn_surface_layer(base, dx=spacing, itimestep=2)
    for i, dx in enumerate((3000.0, 15000.0, 96000.0)):
        alone = mynn_surface_layer(base, dx=dx, itimestep=2)
        for name in ("hfx", "lh", "ust", "wspd", "br"):
            _same(getattr(mixed, name)[:, where == i], getattr(alone, name)[:, where == i])
    assert float(mixed.wspd[0, 2]) > 0.8  # a calm 96 km cell has its subgrid gust
    arguments = [base[k] for k in ("u1", "v1", "t1", "qv1", "p1", "dz1", "psfc", "tsk", "znt", "pblh", "mavail", "xland")]
    mixed = sfclay(*arguments, option=1, dx=3000.0, dx_field=spacing)
    for i, dx in enumerate((3000.0, 15000.0, 96000.0)):
        _same(mixed.hfx[:, where == i], sfclay(*arguments, option=1, dx=dx).hfx[:, where == i])


def _mixed(want, spacing, name):
    """WRF's own words of each column's spacing, from the runs of its Fortran at each."""
    return np.stack([np.asarray(want[dx][name])[i] for i, dx in enumerate(spacing)])


@pytest.mark.parametrize("scheme,spacings", (("gwdo_gsl", (1000, 3000, 5000, 9000, 15000)), ("gwdo", (3000, 12000, 30000))))
def test_the_drag_reads_each_columns_spacing(scheme, spacings):
    from woof.core.terrain_drag import gsl_kpblmax, launch_gwdo, launch_gwdo_gsl
    from woof.verify.urban_oracle import load_case
    inputs = load_case(ORACLE / "gwdo" / "inputs")
    want = {dx: load_case(ORACLE / scheme / f"dx{dx}") for dx in spacings}
    n = np.asarray(inputs["rublten0"]).shape[0]
    spacing = np.array([spacings[i % len(spacings)] for i in range(n)])
    row = lambda a: cp.asarray(np.ascontiguousarray(np.asarray(a).reshape(1, n)))
    from tests.test_terrain_drag_wrf471_parity import _gwd_atmosphere, _kij, _planes
    atmosphere = {k: cp.asarray(v) for k, v in _gwd_atmosphere(inputs).items()}
    du, dv = cp.asarray(_kij(inputs["rublten0"])), cp.asarray(_kij(inputs["rvblten0"]))
    common = dict(sina=row(inputs["sina"]), cosa=row(inputs["cosa"]), dx=row(spacing.astype(np.float32)),
                  dt=float(want[spacings[0]]["dt"]))
    large = {"var": row(inputs["var2d"]), "con": row(inputs["oc12d"]), "oa": _planes(inputs["oa"]),
             "ol": _planes(inputs["ol"])}
    if scheme == "gwdo":
        launch_gwdo(atmosphere, du, dv, **large, **common)
    else:
        launch_gwdo_gsl(atmosphere, du, dv, ls=large,
                        ss={"var": row(inputs["var2dss"]), "con": row(inputs["oc12dss"]), "oa": _planes(inputs["oass"]),
                            "ol": _planes(inputs["olss"])},
                        xland=row(inputs["xland"]), br=row(inputs["br"]), pblh=row(inputs["pblh"]), kpbl=row(inputs["kpbl"]),
                        kpblmax=gsl_kpblmax(inputs["znu"]), **common)
    # One word of slack in the last place: the scalar unit's own distance from WRF (GSL_MAX_ULP), not the plane's.
    for got, name in ((du, "rublten"), (dv, "rvblten")):
        np.testing.assert_allclose(cp.asnumpy(got), _kij(_mixed(want, spacing, name)), rtol=3e-6, atol=1e-12)


def test_the_driver_hands_the_hosts_plane_to_the_drag():
    from types import SimpleNamespace
    from woof.core.physics import PhysicsDriver
    plane = cp.asarray([[3000.0, 96000.0]], cp.float32)
    f = {k: cp.zeros((1, 2), cp.float32) for k in ("pblh", "kpbl", "xland", "br")}
    seen = {}
    drag = SimpleNamespace(gwd_opt=3, apply_gwd=lambda *a, **k: seen.update(k))
    driver = SimpleNamespace(fields=f, sase_active=False, state=SimpleNamespace(sina=None, cosa=None), bldt_seconds=18.0,
                             gf_dx_column=plane)
    driver.cell_spacing = lambda cfg: PhysicsDriver.cell_spacing(driver, cfg)
    cfg = SimpleNamespace(dx=3000.0, spp_pbl=0)
    rates = {k: cp.zeros((4, 1, 2), cp.float32) for k in ("du", "dv")}
    PhysicsDriver._apply_gwd(driver, drag, cfg, rates, {})
    assert seen["dx"] is plane
    del driver.gf_dx_column
    PhysicsDriver._apply_gwd(driver, drag, cfg, rates, {})
    assert seen["dx"] == 3000.0


def test_the_plane_unit_stays_within_the_priced_frame():
    from woof.core import terrain_drag
    from woof.core.preflight import CHAINED_TRANSLATION_UNIT_FRAMES
    get = lambda f: cp.cuda.driver.funcGetAttribute(cp.cuda.driver.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f.ptr)
    frames = [get(terrain_drag._kernel(name, True)) for name in ("gwdo_column", "gwdo_gsl_column")]
    assert max(frames) <= CHAINED_TRANSLATION_UNIT_FRAMES["terrain_drag_composed"].max_local_size_bytes
    assert get(terrain_drag._gwdo480_kernel(True)) <= (
        CHAINED_TRANSLATION_UNIT_FRAMES["terrain_drag_gwdo480_composed"].max_local_size_bytes)
