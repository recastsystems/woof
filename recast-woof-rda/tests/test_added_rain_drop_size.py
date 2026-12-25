"""Rain the 4D-Var adds goes into the analysis file with the drops the reflectivity operator gave it, and the forecast's
own rain keeps its drops. Runs without a card, through the writer itself."""
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
import pytest

pytest.importorskip("cupy")

from woof_rda.engines.fast.tempo_refl_gpu import N0R_DEFAULT  # noqa: E402
from woof_rda.engines.fourdvar import obs_and_b_gpu as O  # noqa: E402
from woof_rda.engines.fourdvar.storm_rules import StormRules  # noqa: E402

NZ, NC, NE = 6, 40, 60


def drop_mm(q, n, rho):
    return 3672.0 / np.clip(np.cbrt(np.pi * 1000.0 * n * rho / np.maximum(q * rho, 1e-15)), 1468.8, 97920.0)


def rain_dbz(q, n, rho):
    lam = 3672.0 / drop_mm(q, n, rho)
    return 10.0 * np.log10(720.0e18 * q * rho / (np.pi * 1000.0 * lam ** 3) + 1.0)


def number(q, d_mm, rho):
    return q * (3672.0 / d_mm) ** 3 / (np.pi * 1000.0)


@pytest.fixture()
def written(tmp_path, monkeypatch):
    return write(tmp_path, monkeypatch, StormRules(added_rain_has_forecast_drops=True))


def write(tmp_path, monkeypatch, rules):
    """The file the writer makes of a state whose inner model has lost most drops of the rain it carries."""
    monkeypatch.setattr(O, "cp", SimpleNamespace(asnumpy=np.asarray, asarray=np.asarray, zeros=np.zeros, float32=np.float32))
    monkeypatch.setattr(O, "file_vertical_wind", lambda model, rho, ru, rw: rw * 0.0)
    rho = np.full((NZ, NC), 1.1)
    qr_old = np.zeros((NZ, NC)); qr_old[:, :20] = 5.0e-5                 # the forecast's own rain, drops of 0.9 mm
    nr_old = np.where(qr_old > 0, number(qr_old, 0.9, rho), 0.0)
    qr = qr_old.copy(); qr[:, 10:20] *= 0.5; qr[:, 20:30] = 5.0e-5       # 0-9 as it was, 10-19 halved, 20-29 added, 30-39 dry
    nr = np.where(qr != qr_old, number(qr, 2.4, rho), nr_old)            # the inner model's number for the changed rain
    sc = np.zeros((8, NZ, NC)); sc[0], sc[2], sc[7] = 0.008, qr, nr
    start, out = tmp_path / "start.nc", tmp_path / "an.nc"
    with nc.Dataset(str(start), "w") as ds:
        ds.createDimension("Time", 1); ds.createDimension("nCells", NC); ds.createDimension("nVertLevels", NZ)
        for name, a in dict(qr=qr_old, nr=nr_old, qg=qr * 0, ng=qr * 0, volg=qr * 0, rho=rho).items():
            ds.createVariable(name, "f8", ("Time", "nCells", "nVertLevels"))[0] = a.T
    model = SimpleNamespace(storm_rules=rules,
        n_cells=NC, n_edges=NE, n_edges_pad=NE, nz=NZ, vertical=SimpleNamespace(zz=np.ones((NZ, NC))),
        coe_c0_d=np.zeros(NE, int), coe_c1_d=np.ones(NE, int), w0_e_d=np.full(NE, 0.5), w1_e_d=np.full(NE, 0.5),
        edge_to_cell_uv=lambda u: (np.zeros((NZ, NC)), np.zeros((NZ, NC))))
    end = dict(rho=rho, rho_theta=rho * 290.0 * (1 + 461.6 / 287.0 * 0.008), rho_u=np.zeros((NZ, NE)), rho_w=np.zeros((NZ + 1, NC)), scalars=sc)
    O.write_trajectory_endpoint_to_init_nc(model, end, start, out, "2026-12-21_04:00:00")
    with nc.Dataset(str(out)) as ds:
        got = {k: np.asarray(ds[k][0], "f8").T for k in ("qr", "nr")}
    return SimpleNamespace(rho=rho, qr=qr, nr_old=nr_old, qr_old=qr_old, got=got)


def test_added_rain_echoes_as_the_solver_read_it(written):
    w = written; new = slice(20, 30)
    lam = (np.pi * 1000.0 * N0R_DEFAULT / (w.rho * w.qr)[:, new]) ** 0.25
    solver = 10.0 * np.log10(720.0e18 * (w.rho * w.qr)[:, new] / (np.pi * 1000.0 * lam ** 3) + 1.0)
    file = rain_dbz(w.got["qr"][:, new], w.got["nr"][:, new], w.rho[:, new])
    assert np.abs(file - solver).max() < 0.1, f"the solver read {solver.mean():.1f} dBZ, the forecast starts with {file.mean():.1f}"


def test_the_forecasts_rain_keeps_its_drops(written):
    w = written
    np.testing.assert_allclose(w.got["nr"][:, :10], w.nr_old[:, :10], rtol=1e-6)                       # untouched rain: untouched number
    np.testing.assert_allclose(drop_mm(w.got["qr"], w.got["nr"], w.rho)[:, 10:20], 0.9, rtol=1e-3)     # less rain: fewer drops, not larger ones


def test_dry_air_gets_no_drops(written):
    assert np.all(written.got["nr"][:, 30:] == 0.0) and np.all(written.got["qr"][:, 30:] == 0.0)


def test_a_recipe_can_keep_the_inner_models_drops(tmp_path, monkeypatch):
    w = write(tmp_path, monkeypatch, StormRules(added_rain_has_forecast_drops=False))
    np.testing.assert_allclose(drop_mm(w.got["qr"], w.got["nr"], w.rho)[:, 10:30], 2.4, rtol=1e-3)     # changed rain: as the window left it
    np.testing.assert_allclose(w.got["nr"][:, :10], w.nr_old[:, :10], rtol=1e-6)
