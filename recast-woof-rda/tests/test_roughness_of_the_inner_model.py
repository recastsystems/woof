"""From the second window of a chain on the start file is an analysis without znt: the roughness length then comes from the window's end frame."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("cupy")
import netCDF4 as nc  # noqa: E402

from woof_rda.engines.fourdvar import inner_physics_model as M  # noqa: E402

N, NZ = 5, 3
ZNT = np.array([0.26, 0.35, 0.68, 0.0001, 1.1], "f4")


def _file(path, znt=None):
    with nc.Dataset(str(path), "w") as ds:
        for k, m in (("Time", None), ("nCells", N), ("nVertLevelsP1", NZ + 1), ("nSoilLevels", 4)):
            ds.createDimension(k, m)
        for k in ("latCell", "lonCell"):
            ds.createVariable(k, "f4", ("nCells",))[:] = 0.5
        ds.createVariable("landmask", "i4", ("nCells",))[:] = [1, 1, 1, 0, 1]
        ds.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = np.arange(NZ + 1) * 50.0
        ds.createVariable("skintemp", "f4", ("Time", "nCells"))[0] = np.full(N, 300.0)
        ds.createVariable("vegfra", "f4", ("Time", "nCells"))[0] = np.full(N, 60.0)
        if znt is not None:
            ds.createVariable("znt", "f4", ("Time", "nCells"))[0] = znt
    return path


@pytest.mark.parametrize("start, end, want", ((None, ZNT, ZNT), (ZNT, 2 * ZNT, ZNT), (None, None, None)))
def test_the_roughness_is_the_forecasts(tmp_path, monkeypatch, capsys, start, end, want):
    monkeypatch.setattr(M, "cp", NS(zeros=np.zeros, ones=np.ones, asarray=np.asarray, float32=np.float32))
    beg, last = _file(tmp_path / "start.nc", start), _file(tmp_path / "end.nc", end)
    cls = M.InnerPhysicsCompiledHrrrv5Model
    m = NS(n_cells=N, n_cells_pad=N + 1, nz=NZ, n_edges=4, n_edges_pad=5, t0_utc_epoch=0.0, zz_d=np.ones((NZ, N), "f4"), rho_edge0_d=np.ones((NZ, 4), "f4"))
    m._pad1d = lambda a: cls._pad1d(m, a)
    cls._load_surface_and_soil_fields(m, beg, beg, last)
    if want is None:
        np.testing.assert_allclose(m.z0_d[:N], [0.29, 0.29, 0.29, 0.0002, 0.29], rtol=1e-5)
        assert "guessed" in m.roughness_from and "guessed" in capsys.readouterr().out
    else:
        np.testing.assert_allclose(m.z0_d[:N], want, rtol=1e-6)
        assert m.roughness_from == str(beg if start is not None else last)
