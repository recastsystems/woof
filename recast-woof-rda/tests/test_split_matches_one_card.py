"""A 4dvar analysis split over two ranks takes the same steps and writes the same file as on one card.

The CUDA array library is replaced by NumPy and the two ranks are threads, so this needs no card.
"""
from __future__ import annotations

import importlib
import math
import threading
import types
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest

pytest.importorskip("cupy")
from test_fourdvar import _make_numpy_cupy_shim

PKG = "woof_rda.engines.fourdvar."


class Comm:
    """The collectives of ShmComm between threads."""

    def __init__(self, rank, shared):
        self.rank, self.n_ranks, self.shared, self.comm_wall_s = rank, 2, shared, 0.0

    def _all(self, value):
        self.shared["barrier"].wait(60)
        self.shared[self.rank] = value
        self.shared["barrier"].wait(60)
        out = [self.shared[r] for r in range(self.n_ranks)]
        self.shared["barrier"].wait(60)
        return out

    def allreduce_sum_f64(self, value):
        out = sum(np.asarray(v, dtype=np.float64) for v in self._all(value))
        return float(out) if np.ndim(value) == 0 else out

    def allgather_1d_f32(self, value):
        return np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in self._all(value)])


class Problem:
    """A quadratic cost seen by few entries of each block, the way radar sees a domain.

    Two split blocks (each rank owns half) and one block held by both ranks.
    """

    n, coarse = 40_000, 60
    inner_window_differentiated_physics = ["test"]
    inner_window_omitted_physics: list = []
    metrics = {"wengert_hits": 0, "host_snap_spills": 0, "peak_vram_gib": 0.0}
    prof: dict = {}
    halo_exchanger = types.SimpleNamespace(fwd_rounds=0, ad_rounds=0, fwd_halo_s=0.0, ad_halo_s=0.0)

    def __init__(self, wrap, rank=None, comm=None):
        rng = np.random.default_rng(7)
        seen = rng.random((2, self.n)) < np.array([[0.004], [0.05]])
        curv = np.where(seen, rng.uniform(2.0, 40.0, (2, self.n)), 0.0)
        want = np.where(seen, rng.normal(0.0, 1.5, (2, self.n)), 0.0)
        half = self.n // 2
        part = slice(None) if rank is None else slice(rank * half, (rank + 1) * half)
        self.curv, self.want = curv[:, part], want[:, part]
        self.ccurv = rng.uniform(1.0, 4.0, self.coarse)
        self.cwant = rng.normal(0.0, 0.5, self.coarse)
        self.wrap, self.rank, self.comm = wrap, rank, comm
        m = self.curv.shape[1]
        self.block_slices = [(0, m), (m, 2 * m), (2 * m, 2 * m + self.coarse)]
        self.total_size = 2 * m + self.coarse
        self.n_base = 2 * m
        self.block_is_replicated = (False, False, True)
        self.global_block_sizes = (self.n, self.n, self.coarse)
        self.global_total_size = 2 * self.n + self.coarse
        self.block_scale_rel = (1.0, 0.55, 0.45)
        self.cfg = types.SimpleNamespace(jb_weight=1.0)
        self.echo_kinds = types.SimpleNamespace(at=lambda step, n_steps: {})
        self.base = self

    def forward(self, v):
        return {"v": v.copy()}, {}

    def adjoint(self, xbar, cache):
        return xbar["v"]

    def forward_trajectory(self, x0, n_steps, on_step=None, store_for_adjoint=True):
        on_step(1, x0)
        return {"endpoint": {"v": x0["v"].copy()}, "pre_snaps": [1] if store_for_adjoint else []}

    def adjoint_trajectory(self, traj, cot):
        return {"v": cot[1]["v"]}

    def cost(self, model, state, **kw):
        v = np.asarray(state["v"], dtype=np.float64)
        split = v[: self.n_base].reshape(2, -1)
        g = self.curv * (split - self.want)
        gc = self.ccurv * (v[self.n_base :] - self.cwant)
        j = 0.5 * float(np.sum(g * (split - self.want)))
        if self.rank in (None, 0):
            j += 0.5 * float(np.sum(gc * (v[self.n_base :] - self.cwant)))
        grad = np.concatenate([g.ravel(), gc]).astype(np.float32)
        return {"Jo_nexrad_z": j}, {"v": self.wrap(grad)}


@pytest.fixture
def solvers(monkeypatch):
    fake, wrap = _make_numpy_cupy_shim()
    one = importlib.import_module(PKG + "lbfgs_solver")
    split = importlib.import_module(PKG + "distributed_4dvar")
    for module in (one, split):
        monkeypatch.setattr(module, "cp", fake)
        monkeypatch.setattr(module, "eval_prog_state_obs_and_cotangent", lambda model, st, **kw: model.cost(model, st))
        monkeypatch.setattr(module, "eval_all7_inner_physics_extra_obs", lambda *a, **kw: {})
        if hasattr(module, "clip_gradient"):
            monkeypatch.setitem(module.clip_gradient.__globals__, "cp", fake)
    return one.run_preconditioned_lbfgs_window, split.run_distributed_r2_lbfgs_window, wrap


def test_split_minimiser_takes_the_one_card_steps(solvers):
    """1.2.4 scaled each split block by the mean over all its entries, zeros included, and overshot what it saw."""
    run_one, run_split, wrap = solvers
    kw = dict(max_iters=6, w_z=1.0, max_step_rms=0.45, init_step_scale=0.07)
    whole = Problem(wrap)
    _, v_one, sum_one, _ = run_one(whole, whole, {1: {"z": "radar"}}, 1, **kw)

    shared, out, errors = {"barrier": threading.Barrier(2)}, {}, []

    def work(rank):
        try:
            comm = Comm(rank, shared)
            p = Problem(wrap, rank, comm)
            out[rank] = run_split(p, p, {1: {"z": "radar"}}, 1, comm=comm, **kw)
        except Exception as exc:  # a dead rank must not leave the other waiting
            errors.append(exc)
            shared["barrier"].abort()

    threads = [threading.Thread(target=work, args=(r,)) for r in (0, 1)]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    assert not errors, errors

    half = Problem.n // 2
    v0, v1 = (np.asarray(out[r][1]) for r in (0, 1))
    joined = np.concatenate([v0[:half], v1[:half], v0[half : 2 * half], v1[half : 2 * half], v0[2 * half :]])
    np.testing.assert_array_equal(v0[2 * half :], v1[2 * half :])
    v_one = np.asarray(v_one)
    first = [s[2]["history"][1]["J"] for s in (out[0],)] + [sum_one["history"][1]["J"]]
    assert first[0] == pytest.approx(first[1], rel=1e-4), "first step differs"
    assert [h["alpha"] for h in out[0][2]["history"]] == [h["alpha"] for h in sum_one["history"]]
    for a, b in zip(out[0][2]["history"], sum_one["history"]):
        assert a["J"] == pytest.approx(b["J"], rel=2e-3)
    assert math.sqrt(np.mean((joined - v_one) ** 2)) < 5e-3 * math.sqrt(np.mean(v_one**2))


NC, NE, NZ = 48, 70, 6
NAMES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")


def _whole_state():
    rng = np.random.default_rng(3)
    zz = np.full((NZ, NC), 1.1, np.float32)
    rho_zz = (1.1 * np.exp(-np.arange(NZ) / 8.0))[:, None] * np.ones((1, NC))
    qv = np.full((NZ, NC), 0.008)
    theta = 300.0 + 3.0 * np.arange(NZ)[:, None] * np.ones((1, NC))
    sc = np.zeros((8, NZ, NC))
    sc[0] = qv
    sc[2, :3, :20] = rng.uniform(1e-4, 2e-3, (3, 20))
    sc[7, :3, :20] = 4000.0
    back = {
        "rho": rho_zz,
        "rho_theta": rho_zz * theta * (1.0 + 461.6 / 287.0 * qv),
        "rho_u": 8.0 * np.ones((NZ, NE)),
        "rho_w": np.zeros((NZ + 1, NC)),
        "scalars": sc,
        "tskin": np.full(NC, 291.0),
        "tsoil": np.full(NC, 290.0),
    }
    best = {k: v.copy() for k, v in back.items()}
    best["scalars"][5, 2:5, 5:15] = 4.0e-3  # graupel where the background has none
    best["scalars"][2, 0, 5] = 1.45e-2  # the largest rain the two-card runs of 10 Dec 2026 wrote
    cast = lambda s: {k: np.asarray(v, dtype=np.float32) for k, v in s.items()}
    return cast(back), cast(best), zz


def _background_file(path: Path, back, zz):
    with nc.Dataset(str(path), "w") as ds:
        for name, n in (("Time", 1), ("nCells", NC), ("nEdges", NE), ("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1), ("TWO", 2), ("StrLen", 64), ("nSoilLevels", 4)):
            ds.createDimension(name, n)
        cell = ("Time", "nCells", "nVertLevels")
        rho_zz = back["rho"].T
        theta = (back["rho_theta"] / back["rho"] / (1.0 + 461.6 / 287.0 * back["scalars"][0])).T
        put = lambda n, d, v: ds.createVariable(n, "f4", d).__setitem__(slice(None), v)
        put("zz", ("nCells", "nVertLevels"), zz.T)
        put("fzm", ("nVertLevels",), np.full(NZ, 0.5))
        put("fzp", ("nVertLevels",), np.full(NZ, 0.5))
        put("theta", cell, theta[None])
        put("rho", cell, (rho_zz * zz.T)[None])
        put("rho_zz", cell, rho_zz[None])
        put("u", ("Time", "nEdges", "nVertLevels"), (back["rho_u"].T / rho_zz[:1])[None])
        put("w", ("Time", "nCells", "nVertLevelsP1"), np.zeros((1, NC, NZ + 1)))
        for i, name in enumerate(NAMES):
            put(name, cell, back["scalars"][i].T[None])
        put("ng", cell, 0.0)
        put("volg", cell, 0.0)
        put("pressure", cell, 9.0e4)
        put("exner", cell, 0.97)
        put("skintemp", ("Time", "nCells"), 291.0)
        put("tslb", ("Time", "nCells", "nSoilLevels"), 290.0)
        put("landmask", ("nCells",), 1.0)
        ds.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = np.stack([np.arange(NE) % NC, (np.arange(NE) + 1) % NC], 1) + 1
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))


@pytest.mark.parametrize("mode", ["direct", "incremental"])
def test_split_analysis_file_carries_matching_graupel_and_the_one_card_limits(tmp_path, monkeypatch, mode):
    """1.2.4 left graupel number and volume at the background (zero here) and wrote rain without the one-card cap.

    The forecast then starts with grams of graupel in almost no particles, which is 50 to 65 dBZ for half an hour.
    """
    from woof_rda.engines.fast.tempo_refl_gpu import HAIL_SHARE_DEFAULT, consistent_tempo_moments_from_q, extract_bg_n0_rhog, file_volume_litres

    split = importlib.import_module(PKG + "distributed_4dvar")
    back, best, zz = _whole_state()
    init = tmp_path / "init.nc"
    _background_file(init, back, zz)
    try:
        writer_module = importlib.import_module(PKG + "analysis_writer")
    except ModuleNotFoundError:
        writer_module = None
    if writer_module is not None:
        fake, wrap = _make_numpy_cupy_shim()
        fake.where = lambda *a: wrap(np.where(*a))
        fake.maximum = lambda *a: wrap(np.maximum(*a))
        fake.empty = fake.zeros
        whole = writer_module.WholeMeshWriter
        for fn in (whole.state, whole.write_incremental_analysis_to_nc, whole._pad_state_dict, writer_module.write_trajectory_endpoint_to_init_nc):
            monkeypatch.setitem(fn.__globals__, "cp", fake)

        class Writer(whole):
            def __init__(self, grid_nc, init_nc, *, apply_lbcs):
                self.init_template_nc = Path(init_nc)
                self.mesh = self.terrain = None
                self.vertical = types.SimpleNamespace(zz=zz, fzm=np.full(NZ, 0.5), fzp=np.full(NZ, 0.5), dzw=np.full(NZ, 500.0))
                self.scalar_names, self.n_scalars = NAMES, 8
                self.n_cells, self.n_edges, self.nz = NC, NE, NZ
                self.n_cells_pad, self.n_edges_pad = NC + 1, NE + 1
                self.coe_c0_d, self.coe_c1_d = wrap(np.arange(NE) % NC), wrap((np.arange(NE) + 1) % NC)
                self.w0_e_d = self.w1_e_d = wrap(np.full(NE, 0.5, np.float32))
                self.cell_keep_d, self.edge_keep_d = wrap(np.ones(NC + 1, np.float32)), wrap(np.ones(NE + 1, np.float32))
                self.landmask_d = wrap(np.ones(NC, np.float32))
                self._eoc = np.zeros((NC, 3), int)
                self._we = self._wn = np.zeros((NC, 3), np.float32)

        # this mesh has no edges to sum over: the file's vertical wind has its own test (test_written_vertical_wind.py)
        monkeypatch.setitem(writer_module.write_trajectory_endpoint_to_init_nc.__globals__, "file_vertical_wind", lambda model, rho, ru, rw: np.asarray(rw, dtype=np.float64))
        monkeypatch.setattr(split, "WholeMeshWriter", Writer)
        import woof.hex.driver as driver

        monkeypatch.setattr(driver, "load_mpas_initial_state", lambda *a, **kw: (types.SimpleNamespace(**{k: back[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}), None))

    out = tmp_path / "an.nc"
    split.write_global_incremental_analysis_nc(best, back, init, init, out, "2025-03-15_18:00:00", write_mode=mode, update_diagnostics=False)
    with nc.Dataset(str(out)) as ds:
        q = {n: np.asarray(ds[n][0], np.float64) for n in ("qr", "qg", "nr", "ng", "volg", "rho")}
    iced = q["qg"] > 1e-4
    assert iced.sum() == 30
    n0r, n0g, rhog = extract_bg_n0_rhog(q["qr"], q["nr"], q["qg"], None, None, q["rho"])
    _, ng, volg = consistent_tempo_moments_from_q(q["qr"], q["qg"], q["rho"], n0r, n0g, rhog, HAIL_SHARE_DEFAULT)
    np.testing.assert_allclose(q["ng"][iced], ng[iced], rtol=2e-2)
    np.testing.assert_allclose(q["volg"][iced] * file_volume_litres(), volg[iced], rtol=1e-4)
    if mode == "incremental":
        assert q["qr"].max() <= 8.0e-3 + 1e-9
