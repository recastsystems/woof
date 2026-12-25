"""Graupel the 4D-Var adds goes into the analysis file with the particles the solver assumed when it fitted the echo.

Breakage prevented: the solver took its law from the start of the window, the writer made a second one from the end of it.
On 20 Aug 2026, 17:15Z, that was 1e5 m^-4, 800 kg/m3 and 50 % hail against 3.7e6, 600 and 20 %: 14 times the particles, and
the forecast drew the same graupel 7 dB weaker than it had been fitted. The first map showed 35 dBZ or more on 0.40 %
of the area, the radar 0.62 %. Runs without a card, through the writer itself, on 240 columns of that case."""
from pathlib import Path
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
import pytest

pytest.importorskip("cupy")

from woof_rda.engines.fast import tempo_refl_gpu as T  # noqa: E402
from woof_rda.engines.fourdvar import obs_and_b_gpu as O  # noqa: E402

CUT = Path(__file__).with_name("data") / "added_graupel_20aug2026.npz"


def echo(qg, ng, litres, rho, share):
    """dBZ of graupel with the hail split off, as the forecast's microphysics computes it from mass, number and volume."""
    def of(rg, n, density):
        lam = np.clip(np.cbrt(np.pi * density * np.maximum(n, 1e-6) / np.maximum(rg, 1e-15)), 3.672 / 25.4e-3, 3.672 / 5.0e-5)
        return 0.176 / 0.93 * (density / 900.0) ** 2 * 720.0e18 * rg / (np.pi * density) / lam ** 3
    hail = qg * share
    rest, n, volume = T.graupel_beside_hail(qg, ng, litres, rho, share)
    density = T._graupel_class(np.maximum(rest * rho, 1e-15), np.maximum(volume * rho, 1e-15))
    return 10.0 * np.log10(of(rest * rho, n * rho, density) + of(hail * rho, T.hail_number(hail * rho), T.RHO_HAIL) + 1.0)


@pytest.fixture()
def write(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "cp", SimpleNamespace(asnumpy=np.asarray, asarray=np.asarray, zeros=np.zeros, float32=np.float32))
    monkeypatch.setattr(O, "file_vertical_wind", lambda model, rho, ru, rw: rw * 0.0)
    s = {k: np.asarray(v, "f8") for k, v in np.load(CUT).items()}
    n_cells, nz = s["an_qg"].shape
    start = tmp_path / "end-of-window.nc"
    with nc.Dataset(str(start), "w") as ds:
        ds.createDimension("Time", 1); ds.createDimension("nCells", n_cells); ds.createDimension("nVertLevels", nz)
        for k in ("qr", "nr", "qg", "ng", "volg", "qv", "qc", "theta", "rho"):
            ds.createVariable(k, "f8", ("Time", "nCells", "nVertLevels"))[0] = s["end_" + k]
    sc = np.zeros((8, nz, n_cells))
    for i, k in ((0, "qv"), (1, "qc"), (2, "qr"), (4, "qs"), (5, "qg"), (7, "nr")):
        sc[i] = s["an_" + k].T
    rho = s["an_rho"].T
    end = dict(rho=rho, rho_theta=rho * s["an_theta"].T * (1 + 461.6 / 287.0 * sc[0]), rho_u=np.zeros((nz, 60)), rho_w=np.zeros((nz + 1, n_cells)), scalars=sc)

    def run(**law):
        model = SimpleNamespace(
            n_cells=n_cells, n_edges=60, n_edges_pad=60, nz=nz, vertical=SimpleNamespace(zz=np.ones((nz, n_cells))),
            coe_c0_d=np.zeros(60, int), coe_c1_d=np.ones(60, int), w0_e_d=np.full(60, 0.5), w1_e_d=np.full(60, 0.5),
            edge_to_cell_uv=lambda u: (np.zeros((nz, n_cells)), np.zeros((nz, n_cells))), **law)
        out = tmp_path / "analysis.nc"
        O.write_trajectory_endpoint_to_init_nc(model, end, start, out, "2026-08-20_17:15:00")
        with nc.Dataset(str(out)) as ds:
            return {k: np.asarray(ds[k][0], "f8") for k in ("qg", "ng", "volg")}
    return SimpleNamespace(run=run, s=s, solver=T.GraupelClosure(*s["solver_law"]), rho=s["an_rho"])


def test_the_file_holds_the_particles_the_solver_assumed(write):
    s, law = write.s, write.solver
    got = write.run(graupel_closure=law)
    ones = np.ones_like(s["an_qg"])
    _, number, litres = T.consistent_tempo_moments_from_q(s["an_qr"], s["an_qg"], write.rho, ones * T.N0R_DEFAULT, ones * law.n0, ones * law.density, law.hail)
    added = (s["an_qg"] > T.HAIL_FROM) & (s["end_qg"] == 0.0)
    assert added.sum() > 200
    np.testing.assert_allclose(got["ng"][added], number[added], rtol=1e-4)
    np.testing.assert_allclose(got["volg"][added] * T.file_volume_litres(), litres[added], rtol=1e-4)


def test_the_forecast_draws_the_echo_the_solver_fitted(write):
    s, law = write.s, write.solver
    got = write.run(graupel_closure=law)
    added = (s["an_qg"] > T.HAIL_FROM) & (s["end_qg"] == 0.0)
    q, rho = s["an_qg"], write.rho
    p = 1.0e5 * (287.0 * rho * s["an_theta"] * (1.0 + 461.6 / 287.0 * s["an_qv"]) / 1.0e5) ** (1004.5 / 717.5)
    t = s["an_theta"] * (p / 1.0e5) ** (287.0 / 1004.5)
    litres = got["volg"] * T.file_volume_litres()
    share = T.forecast_hail_share(q, got["ng"], litres, rho, s["an_qr"], s["an_qc"], s["an_qv"], t, p)
    drawn = echo(q, got["ng"], litres, rho, share)
    x = np.maximum(rho * q * (1.0 - law.hail), 1e-15); lam = (np.pi * law.density * law.n0 / x) ** 0.25
    h = np.maximum(rho * q * law.hail, 1e-15); n0h = np.clip(10.0 ** (3.0 + 2.0 / 7.0 * (np.log10(np.maximum(1e-9, h)) + 8.0)), 1e2, 1e6)
    lh = (np.pi * T.RHO_HAIL * n0h / h) ** 0.25
    fitted = 10.0 * np.log10(0.176 / 0.93 * 720.0e18 * ((law.density / 900.0) ** 2 * law.n0 / lam ** 7 + (T.RHO_HAIL / 900.0) ** 2 * n0h / lh ** 7) + 1.0)
    gap = (drawn - fitted)[added]
    assert abs(np.median(gap)) < 1.0, f"the solver fitted {fitted[added].mean():.1f} dBZ, the forecast draws {drawn[added].mean():.1f}"


def test_the_forecasts_own_graupel_keeps_its_particles(write):
    s = write.s
    got = write.run(graupel_closure=write.solver)
    kept = (s["end_qg"] > 1.0e-5) & (s["an_qg"] <= s["end_qg"]) & (s["an_qg"] > 1.0e-6)
    assert kept.sum() > 20
    np.testing.assert_allclose((got["ng"] / got["qg"])[kept], (s["end_ng"] / s["end_qg"])[kept], rtol=1e-4)


def test_the_several_card_run_hands_the_law_to_the_writer(tmp_path, monkeypatch):
    D = pytest.importorskip("woof_rda.engines.fourdvar.distributed_4dvar")
    seen = {}
    monkeypatch.setattr(D, "WholeMeshWriter", lambda *a, **k: SimpleNamespace(state=lambda ep, diag: ep))

    def caught(writer, *a, out_nc, **k):
        seen["law"] = writer.graupel_closure
        with nc.Dataset(str(out_nc), "w") as ds:
            ds.createDimension("Time", 1); ds.createDimension("nCells", 2)
            for name in ("theta", "u", "qv"):
                ds.createVariable(name, "f4", ("Time", "nCells"))[:] = 1.0
        return {}
    monkeypatch.setattr(D, "write_analysis", caught)
    for name in ("init.nc", "end.nc"):
        nc.Dataset(str(tmp_path / name), "w").close()
    law = T.GraupelClosure(1.0e5, 800.0, 0.495)
    D.write_global_incremental_analysis_nc({}, {}, tmp_path / "init.nc", tmp_path / "end.nc", tmp_path / "an.nc", "2026-08-20_17:15:00", graupel_closure=law)
    assert seen["law"] == law
