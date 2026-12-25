"""The ground part of the analysis: one temperature at the surface, and a correction that reaches as far as its name says."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fourdvar import global_vr_support as G  # noqa: E402
from woof_rda.engines.fourdvar import inner_physics_control_and_obs as C  # noqa: E402
from woof_rda.engines.fourdvar import inner_physics_model as M  # noqa: E402


class _Plan:
    def __init__(self, *a): pass
    def weight(self, *a): return None


@pytest.fixture()
def host(monkeypatch):
    cp = NS(**{k: getattr(np, k) for k in ("asarray", "stack", "repeat", "arange", "float32", "int64", "int32")}, asnumpy=np.asarray)
    monkeypatch.setattr(C, "cp", cp)
    monkeypatch.setattr(M, "cp", cp)
    monkeypatch.setattr(C, "GatherPlan", _Plan)


def test_the_correction_reaches_the_named_distance(host):
    """45 km named on an 18 km grid: 64 km came out, now 46 (the width of the grid's cells included)."""
    lat, lon = (a.ravel() for a in np.meshgrid(np.linspace(26.0, 30.0, 90), np.linspace(-83.0, -79.0, 90), indexing="ij"))
    b = C.Surface2DCoarseB(NS(nCells=lat.size, lat_deg=lat, lon_deg=lon), dx_km=18.0, corr_km=45.0, mesh_topology="regional")
    at = 45 * 90 + 45
    unit = np.zeros(b.coarse_size, "f8")
    for w, i in ((b.w00, b.idx00), (b.w01, b.idx01), (b.w10, b.idx10), (b.w11, b.idx11)):
        unit[i[at]] += w[at]
    back = b.Gy.T @ unit.reshape(b.ny, b.nx) @ b.Gx
    moved = b.fwd(back.ravel())[45 * 90 : 46 * 90]                                   # along the parallel
    km = np.abs(lon[45 * 90 : 46 * 90] - lon[at]) * 111.32 * math.cos(math.radians(lat[at]))
    reach = np.sqrt(np.sum(moved * km ** 2) / np.sum(moved))
    print("reach", reach)
    assert reach == pytest.approx(46.0, abs=2.0)


def test_the_file_has_one_temperature_at_the_surface(host, tmp_path):
    import netCDF4 as nc
    n = 6
    path = tmp_path / "analysis.nc"
    with nc.Dataset(str(path), "w") as ds:
        for k, m in (("Time", None), ("nCells", n), ("nSoilLevels", 9)):
            ds.createDimension(k, m)
        ds.createVariable("skintemp", "f4", ("Time", "nCells"))[0] = np.full(n, 300.0)
        ds.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.full((n, 9), 300.0)
    skin = np.array([2.0, -1.5, 0.5, 9.0, 1.0, 1.0], "f4")
    model = NS(n_cells=n, landmask_d=np.array([1, 1, 1, 1, 0, 1.0]), cell_keep_d=np.array([1, 1, 1, 1, 1, 0.0]))
    first, last = {"tskin": np.full(n, 300.0, "f4"), "tsoil": np.full(n, 300.0, "f4")}, {"tskin": 300.0 + skin, "tsoil": np.full(n, 299.0, "f4")}
    M.InnerPhysicsCompiledHrrrv5Model.write_surface_soil_to_nc(model, path, last, bg_state_pad=first, update_diagnostics=False)
    with nc.Dataset(str(path)) as ds:
        got, soil = np.asarray(ds["skintemp"][0]), np.asarray(ds["tslb"][0])
    np.testing.assert_allclose(got - 300.0, [2.0, -1.5, 0.5, 5.0, 0.0, 0.0], atol=1e-4)
    np.testing.assert_array_equal(soil[:, 0], got)
    np.testing.assert_allclose(soil[0, :5] - 300.0, [2.0, 1.68, 0.96, 0.30, 0.0], atol=1e-4)


def test_the_spread_is_the_named_one_everywhere_on_the_sphere():
    lat, lon = np.meshgrid(np.linspace(62.0, 72.0, 40), np.linspace(170.0, 190.0, 40), indexing="ij")
    lon = (lon + 180.0) % 360.0 - 180.0
    b = G.SphericalSurface2DCoarseB(NS(lat_deg=lat.ravel(), lon_deg=lon.ravel()), dx_km=18.0, corr_km=45.0, cell_dx_km=np.full(lat.size, 15.0), use_cupy=False)
    W = np.zeros((lat.size, b.n_nodes))
    np.add.at(W, (np.arange(lat.size)[:, None], b._idx_np), b._w_np)
    spread = np.linalg.norm(W @ b._S_np, axis=1)
    print("spread", spread.min(), spread.max())
    np.testing.assert_allclose(spread, 1.0, atol=1e-3)
