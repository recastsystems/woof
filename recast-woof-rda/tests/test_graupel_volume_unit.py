"""Graupel volume in a model file is m^3 per kg; the fast engine reads and writes it so, and so does the 4D-Var writer
(test_written_vertical_wind.py). No card needed."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")
nc = pytest.importorskip("netCDF4")
from woof_rda.engines.fast import nl4dvar_solver_gpu as S, tempo_refl_gpu as T  # noqa: E402

N, NZ = 6, 12
HOST = SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray, sqrt=np.sqrt, maximum=np.maximum)
card = lambda a: SimpleNamespace(get=lambda: np.asarray(a))


@pytest.fixture()
def case(tmp_path, monkeypatch):
    """Graupel of 200 kg/m^3 in cells 0 to 2, none in 3 to 5."""
    zg = np.tile(np.linspace(0.0, 12000.0, NZ + 1), (N, 1))
    zm = 0.5 * (zg[:, 1:] + zg[:, :-1])
    th, rho = 290.0 + 4.0e-3 * zm, 1.15 * np.exp(-zm / 9000.0)
    qg = np.where(np.arange(N)[:, None] < 3, 1.0e-3, 0.0) * np.ones((N, NZ))
    lev = dict(theta=th, rho=rho, qv=0.004 * np.exp(-zm / 2500.0), qc=0 * th, qr=0 * th, qi=0 * th, qs=0 * th, qg=qg,
               nr=0 * th, ng=qg * 2.0e5, volg=qg / 200.0)
    f = tmp_path / "bg.nc"
    with nc.Dataset(str(f), "w") as ds:
        for d, m in (("Time", 1), ("nCells", N), ("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1), ("nEdges", N), ("TWO", 2)):
            ds.createDimension(d, m)
        ds.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = zg
        for name, a in lev.items():
            ds.createVariable(name, "f8", ("Time", "nCells", "nVertLevels"))[0] = a
        ds.createVariable("u", "f8", ("Time", "nEdges", "nVertLevels"))[0] = 5.0
        ds.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = np.stack([np.arange(N), (np.arange(N) + 1) % N], 1) + 1
        ds.createVariable("angleEdge", "f8", ("nEdges",))[:] = 0.0
        for name, a in (("t2m", th[:, 0]), ("q2", lev["qv"][:, 0]), ("u10", np.full(N, 5.0)), ("v10", np.zeros(N))):
            ds.createVariable(name, "f8", ("Time", "nCells"))[0] = a
    monkeypatch.setattr(S, "cp", HOST)
    monkeypatch.setattr(T, "cp", HOST)
    geom = SimpleNamespace(nCells=N, nVert=NZ, bdyWeight=card(np.ones(N)), z_mid_np=zm, z_agl_np=zm, dz=card(np.diff(zg, axis=1)),
                           lat_deg=np.linspace(37.0, 39.0, N), lon_deg=np.full(N, -87.0))
    return SimpleNamespace(file=f, out=tmp_path / "an.nc", geom=geom, lev=lev, qg=qg)


def test_the_reader_sees_the_graupels_own_density(case, monkeypatch):
    got = {}

    def seen(*args):
        got["rhog"] = T.extract_bg_n0_rhog(*args)[2]
        raise StopIteration

    monkeypatch.setattr(S, "extract_bg_n0_rhog", seen)
    monkeypatch.setattr(S, "reconstruct_cell_uv_np", lambda ds: (np.zeros((N, NZ)), np.zeros((N, NZ))), raising=False)
    with pytest.raises(StopIteration):
        S.load_bg_state_gpu(case.file, case.geom)
    np.testing.assert_allclose(got["rhog"][:3], 200.0)


def test_the_writer_gives_added_graupel_its_density(case, monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "tempo_refl_exact_2m", lambda qr, nr, qs, qg, ng, qb, *rest, **kw: seen.update(litres=qb) or np.zeros_like(qr))
    n0r, n0g, rhog = T.extract_bg_n0_rhog(0 * case.qg, None, 0 * case.qg, None, None, case.lev["rho"])
    p0 = (1.0e5 * (287.0 * case.lev["rho"] * case.lev["theta"] / 1.0e5) ** (1004.5 / 717.5))[:, 0]
    bg = SimpleNamespace(exner_sfc=card((p0 / 1.0e5) ** (287.0 / 1004.5)), z_bg_3d=card(np.zeros((N, NZ))), n0r_np=n0r, n0g_np=n0g, rhog_np=rhog,
                         hail_np=np.full((N, NZ), T.HAIL_SHARE_DEFAULT))
    an = {k: np.zeros((N, NZ)) for k in ("du", "dv", "dw", "dtheta", "dqv")}
    an.update(qr=0 * case.qg, qs=0 * case.qg, qg=np.full((N, NZ), 1.0e-3))
    S.write_nl4dvar_analysis_to_init(case.file, case.out, an, bg, case.geom)
    with nc.Dataset(str(case.out)) as ds:
        density = np.asarray(ds["qg"][0]) / np.asarray(ds["volg"][0])
    np.testing.assert_allclose(density[:3], 200.0, rtol=1e-4)                            # untouched graupel keeps its own
    np.testing.assert_allclose(density[3:], T.RHO_G_DEFAULT, rtol=1e-4)                  # added graupel: the operator's
    np.testing.assert_allclose(seen["litres"][3:], 1.0e-3 * 1000.0 / T.RHO_G_DEFAULT, rtol=1e-4)
