"""The analysis file's w is the wind along the true vertical, so an analysis with no change keeps the background's w.

MPAS holds the mass flux through its sloping levels, rho_w = zz (rho_zz w - sum(rho_u zb)), and every reader of a start file
applies that to the file's w.  Up to 1.2.11 the writer put rho_w / rho in the file: the wind blowing up the slope was
missing.  21 Dec 2026, 08Z, over the southern Appalachians: w off by up to 1.96 m/s, correlation -0.995 with the wind up
the slope, in an analysis whose observations changed almost nothing there; the forecast then started with that error."""
from types import SimpleNamespace as NS

import netCDF4 as nc
import numpy as np

NC, NZ = 6, 5


def _model(rng):
    cells = np.arange(NC)
    # a ring: edge i lies between cell i and cell i + 1
    mesh = NS(arrays=dict(nEdgesOnCell=np.full(NC, 2), edgesOnCell=np.c_[cells, (cells - 1) % NC],
                          cellsOnEdge=np.c_[cells, (cells + 1) % NC]))
    fzm = np.r_[0.0, np.full(NZ - 1, 0.45)].astype("f4")
    vertical = NS(zz=rng.uniform(0.8, 1.0, (NZ, NC)).astype("f4"), fzm=fzm, fzp=(1 - fzm).astype("f4"),
                  cf1=2.0, cf2=-1.5, cf3=0.5)
    fade = np.linspace(1.0, 0.0, NZ + 1)[:, None, None]
    slope = rng.uniform(-40.0, 40.0, (1, NC, 2)) * fade * 1e-3           # metres of rise per metre of cell
    terrain = NS(zb_cell=slope.astype("f4"), zb3_cell=(0.1 * abs(slope)).astype("f4"))
    half = np.full(NC, 0.5, "f4")
    return NS(n_cells=NC, n_edges=NC, nz=NZ, n_edges_pad=NC + 1, mesh=mesh, vertical=vertical, terrain=terrain,
              coe_c0_d=cells, coe_c1_d=(cells + 1) % NC, w0_e_d=half, w1_e_d=half,
              edge_to_cell_uv=lambda u: (u[:, :NC], u[:, :NC]))


def _flux(model, rho, ru, w):
    """rho_w from the file's w, as atm_init_coupled_diagnostics has it."""
    v, t, m = model.vertical, model.terrain, model.mesh.arrays
    rw = np.zeros((NZ + 1, NC))
    for k in range(1, NZ):
        rho_f = v.fzm[k] * rho[k] + v.fzp[k] * rho[k - 1]
        zz_f = v.fzm[k] * v.zz[k] + v.fzp[k] * v.zz[k - 1]
        rw[k] = w[k] * rho_f * zz_f
        for c in range(NC):
            for s, e in enumerate(m["edgesOnCell"][c]):
                sign = 1.0 if m["cellsOnEdge"][e, 0] == c else -1.0
                f = v.fzm[k] * ru[k, e] + v.fzp[k] * ru[k - 1, e]
                rw[k, c] -= sign * (t.zb_cell[k, c, s] + np.copysign(1.0, f) * t.zb3_cell[k, c, s]) * f * zz_f[c]
    return rw


def test_an_analysis_with_no_change_keeps_the_files_vertical_wind(tmp_path, monkeypatch):
    from woof_rda.engines.fourdvar import obs_and_b_gpu as unit

    monkeypatch.setattr(unit, "cp", NS(asnumpy=np.asarray, asarray=np.asarray, zeros=np.zeros, float32=np.float32))
    rng = np.random.default_rng(3)
    model = _model(rng)
    rho = np.linspace(1.1, 0.6, NZ)[:, None] * rng.uniform(0.98, 1.02, (NZ, NC))
    ru = rho.mean(1)[:, None] * rng.uniform(-30.0, 30.0, (NZ, NC))
    w = np.zeros((NZ + 1, NC))
    w[1:NZ] = rng.normal(0.0, 1.0, (NZ - 1, NC))
    scalars = np.full((8, NZ, NC), 1e-4)
    state = dict(rho=rho, rho_theta=300.0 * rho, rho_u=ru, rho_w=_flux(model, rho, ru, w), scalars=scalars)
    with nc.Dataset(tmp_path / "start.nc", "w") as ds:
        for name, n in (("Time", 1), ("nCells", NC), ("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1)):
            ds.createDimension(name, n)
        ds.createVariable("w", "f4", ("Time", "nCells", "nVertLevelsP1"))[0] = w.T
    unit.write_trajectory_endpoint_to_init_nc(model, state, tmp_path / "start.nc", tmp_path / "an.nc", "x")
    with nc.Dataset(tmp_path / "an.nc") as ds:
        np.testing.assert_allclose(np.asarray(ds["w"][0]).T[1:NZ], w[1:NZ], atol=2e-5)


def test_graupel_the_analysis_leaves_alone_keeps_its_number_and_volume(tmp_path, monkeypatch):
    """19 Dec 2026 19Z: at 8,759 points whose graupel mass changed by under 1% the written number was 0.18 to 33 times the
    forecast's, and the echo of unchanged graupel moved by -3.7 to +6.0 dBZ."""
    from woof_rda.engines.fourdvar import obs_and_b_gpu as unit

    monkeypatch.setattr(unit, "cp", NS(asnumpy=np.asarray, asarray=np.asarray, zeros=np.zeros, float32=np.float32))
    rng = np.random.default_rng(4)
    model = _model(rng)
    rho = np.linspace(1.1, 0.6, NZ)[:, None] * np.ones((NZ, NC))
    zero = np.zeros((NZ + 1, NC))
    qg = rng.uniform(2e-4, 3e-3, (NZ, NC)).astype("f4")
    ng, volg = (qg * rng.uniform(5e4, 5e6, (NZ, NC))).astype("f4"), (qg / rng.uniform(200.0, 800.0, (NZ, NC))).astype("f4")   # m^3 per kg
    qg[:, 4], ng[:, 4], volg[:, 4] = 0.0, 0.0, 0.0
    scalars = np.full((8, NZ, NC), 1e-4)
    scalars[5] = qg
    scalars[5, :, 2] *= 0.5                                              # half of it taken away
    scalars[5, :, 3] *= 3.0                                              # two parts added
    scalars[5, :, 4] = 1e-3                                              # new graupel
    with nc.Dataset(tmp_path / "start.nc", "w") as ds:
        for name, n in (("Time", 1), ("nCells", NC), ("nVertLevels", NZ)):
            ds.createDimension(name, n)
        for name, v in (("qg", qg), ("ng", ng), ("volg", volg)):
            ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[0] = v.T
    state = dict(rho=rho, rho_theta=300.0 * rho, rho_u=0 * rho, rho_w=zero, scalars=scalars)
    unit.write_trajectory_endpoint_to_init_nc(model, state, tmp_path / "start.nc", tmp_path / "an.nc", "x")
    with nc.Dataset(tmp_path / "an.nc") as ds:
        for name, was in (("ng", ng), ("volg", volg)):
            now = np.asarray(ds[name][0]).T
            np.testing.assert_array_equal(now[:, [0, 1, 5]], was[:, [0, 1, 5]])
            np.testing.assert_allclose(now[:, 2], 0.5 * was[:, 2], rtol=1e-5)
            assert (now[:, 3] > was[:, 3]).all() and (now[:, 4] > 0.0).all()
        np.testing.assert_allclose(np.asarray(ds["volg"][0]).T[:, 4], 1e-3 / 800.0, rtol=1e-4)          # m^3 per kg
