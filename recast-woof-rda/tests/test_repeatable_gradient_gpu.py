"""Repeatable reverse sweeps: the 4D-Var adjoint's scatter-adds sum in one fixed order (woof_rda.engines.det_scatter).

Two identical full storm stages (Cape, 129,042 cells, 17 Dec 2026) ended 14.6 % apart in final J. Their first
gradients already differed: the radar observation adjoint, the surface and boundary-layer reverse, the wind
transposes and the coarse B transposes added many sources into one target with float atomics, so the sum's order
(and its last bits) changed from run to run. Each check here calls one of those transposes twice on the same input and
asks for the same bits, on inputs where many sources share a target; and asks that it is still the exact transpose
of its forward (a dot test in float64).
"""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.fixture(scope="module", autouse=True)
def _gpu_or_skip():
    try:
        ready = cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 (no driver)
        ready = False
    if not ready:
        pytest.skip("needs CUDA")


def _same_bits(a, b):
    a, b = cp.asnumpy(a), cp.asnumpy(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    n = int(np.count_nonzero(a.view(np.uint8).reshape(a.size, -1) != b.view(np.uint8).reshape(b.size, -1)))
    assert n == 0, f"{n} bytes differ between two calls on the same input"


def _dot(a, b):
    return float(cp.sum(cp.asarray(a, dtype=cp.float64) * cp.asarray(b, dtype=cp.float64)))


def _close(lhs, rhs, rtol=2e-5):
    assert abs(lhs - rhs) <= rtol * max(abs(lhs), abs(rhs), 1e-30), (lhs, rhs)


def test_radar_interpolation_adjoint_repeats_bit_for_bit():
    from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D

    rng = np.random.default_rng(7)
    n_obs, n_cells, nv = 1_500_000, 12, 6          # about 20,000 observations on every model point
    ci = lambda: cp.asarray(rng.integers(0, n_cells, n_obs), dtype=cp.int32)  # noqa: E731
    w = rng.random((3, n_obs)).astype(np.float32)
    w /= w.sum(axis=0)
    k0 = rng.integers(0, nv - 1, n_obs)
    wz = rng.random(n_obs).astype(np.float32)
    interp = GpuObsInterp3D(
        n_obs, nv, ci(), ci(), ci(), cp.asarray(w[0]), cp.asarray(w[1]), cp.asarray(w[2]),
        cp.asarray(k0, dtype=cp.int32), cp.asarray(k0 + 1, dtype=cp.int32),
        cp.asarray(1.0 - wz), cp.asarray(wz),
    )
    y = cp.asarray(rng.standard_normal(n_obs).astype(np.float32))
    runs = []
    for _ in range(3):
        g = cp.zeros((n_cells, nv), dtype=cp.float32)
        interp.adj(y, g)
        runs.append(g)
    _same_bits(runs[0], runs[1])
    _same_bits(runs[0], runs[2])
    x = cp.asarray(rng.standard_normal((n_cells, nv)).astype(np.float32))
    _close(_dot(interp.fwd(x), y), _dot(x, runs[0]), rtol=1e-4)


def _mesh(rng, n_cells=4000, n_edges=12000, max_edges=7):
    # As wind_projection_tables builds them: a cell's spare slots read edge 0 with weight 0, and an edge end outside
    # the mesh is cell 0 with weight 0 (the other end then has weight 1, else 0.5 each).
    eoc = rng.integers(0, n_edges + 1, (n_cells, max_edges)).astype(np.int32)   # edge n_edges is the pad edge
    spare = rng.random((n_cells, max_edges)) < 0.3
    eoc[spare] = 0
    we = np.where(spare, 0, rng.standard_normal((n_cells, max_edges))).astype(np.float32)
    wn = np.where(spare, 0, rng.standard_normal((n_cells, max_edges))).astype(np.float32)
    c0 = rng.integers(0, 40, n_edges)                                              # 300 edges on every cell
    c1 = rng.integers(0, 40, n_edges)
    out = rng.random(n_edges) < 0.1
    c1[out] = 0
    w0 = np.where(out, 1.0, 0.5).astype(np.float32)
    w1 = np.where(out, 0.0, 0.5).astype(np.float32)
    f = lambda w: cp.asarray(w * rng.standard_normal(n_edges).astype(np.float32))  # noqa: E731
    return SimpleNamespace(
        nz=9, n_cells=n_cells, n_edges=n_edges, n_edges_pad=n_edges + 1, max_edges=max_edges,
        eoc_d=cp.asarray(eoc), we_d=cp.asarray(we), wn_d=cp.asarray(wn),
        coe_c0_d=cp.asarray(c0.astype(np.int32)), coe_c1_d=cp.asarray(c1.astype(np.int32)),
        w0_e_d=cp.asarray(w0), w1_e_d=cp.asarray(w1),
        proj_ex0_d=f(w0), proj_ny0_d=f(w0), proj_ex1_d=f(w1), proj_ny1_d=f(w1),
    )


def test_wind_transposes_repeat_and_stay_exact():
    from woof_rda.engines.fourdvar.compiled_hrrrv5_model import RegionalCompiledHrrrv5Model as M

    rng = np.random.default_rng(11)
    m = _mesh(rng)
    nz, nc, ne = m.nz, m.n_cells, m.n_edges
    gu = cp.asarray(rng.standard_normal((nz, nc)).astype(np.float32))
    gv = cp.asarray(rng.standard_normal((nz, nc)).astype(np.float32))
    a = M.edge_to_cell_uv_adj(m, gu, gv)
    _same_bits(a, M.edge_to_cell_uv_adj(m, gu, gv))
    ue = cp.asarray(rng.standard_normal((nz, m.n_edges_pad)).astype(np.float32))
    u_c = cp.einsum("cj,kcj->kc", m.we_d, ue[:, m.eoc_d])
    v_c = cp.einsum("cj,kcj->kc", m.wn_d, ue[:, m.eoc_d])
    _close(_dot(u_c, gu) + _dot(v_c, gv), _dot(ue, a))

    ge = cp.asarray(rng.standard_normal((nz, m.n_edges_pad)).astype(np.float32))
    au, av = M.cell_uv_to_edge_adj(m, ge)
    au2, av2 = M.cell_uv_to_edge_adj(m, ge)
    _same_bits(au, au2)
    _same_bits(av, av2)
    u = cp.asarray(rng.standard_normal((nz, nc)).astype(np.float32))
    v = cp.asarray(rng.standard_normal((nz, nc)).astype(np.float32))
    c0, c1 = m.coe_c0_d, m.coe_c1_d
    fwd = m.proj_ex0_d * u[:, c0] + m.proj_ny0_d * v[:, c0] + m.proj_ex1_d * u[:, c1] + m.proj_ny1_d * v[:, c1]
    _close(_dot(fwd, ge[:, :ne]), _dot(u, au) + _dot(v, av))


def test_coarse_b_transpose_repeats_and_matches_its_forward():
    from woof_rda.engines.det_scatter import BilinearCoarseTranspose
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import _get_syn_mod

    rng = np.random.default_rng(3)
    ny, nx, nz, nc = 5, 6, 11, 200_000                       # thousands of cells on each coarse point
    iy0 = rng.integers(0, ny, nc).astype(np.int32)           # the top row and column too (clamped corners)
    ix0 = rng.integers(0, nx, nc).astype(np.int32)
    wy1 = rng.random(nc).astype(np.float32)
    wx1 = rng.random(nc).astype(np.float32)
    t = BilinearCoarseTranspose(cp.asarray(iy0), cp.asarray(ix0), cp.asarray(wy1), cp.asarray(wx1), ny, nx)
    y = cp.asarray(rng.standard_normal((nc, nz)).astype(np.float32))
    outs = []
    for _ in range(2):
        o = cp.zeros((ny, nx, nz), dtype=cp.float32)
        t.apply(y, o)
        outs.append(o)
    _same_bits(outs[0], outs[1])
    coarse = cp.asarray(rng.standard_normal((ny, nx, nz)).astype(np.float32))
    fx = cp.empty((nc, nz), dtype=cp.float32)
    tot = nc * nz
    _get_syn_mod().get_function("syn_c2m_fwd_f32")(
        ((tot + 255) // 256,), (256,),
        (nc, nz, ny, nx, cp.asarray(iy0), cp.asarray(ix0), cp.asarray(wy1), cp.asarray(wx1), coarse, fx),
    )
    _close(_dot(fx, y), _dot(coarse, outs[0]))


def test_add_at_is_cupy_add_at_in_a_fixed_order():
    from woof_rda.engines.det_scatter import add_at, add_at_each

    rng = np.random.default_rng(5)
    base = rng.standard_normal((30, 8)).astype(np.float32)
    idx = rng.integers(0, 30, 400_000)
    vals = rng.standard_normal(400_000).astype(np.float32)

    def ref(dst, ix, v):
        d = dst.astype(np.float64)
        np.add.at(d, ix, v.astype(np.float64))
        return d

    # a column view (strided), as the surface operators use
    for _ in range(2):
        d = cp.asarray(base)
        add_at(d[:, 3], cp.asarray(idx), cp.asarray(vals))
        if _ == 0:
            first = d.copy()
    _same_bits(first, d)
    want = base.astype(np.float64)
    np.add.at(want[:, 3], idx, vals.astype(np.float64))
    np.testing.assert_allclose(cp.asnumpy(d), want, rtol=0, atol=2e-3)
    # a (level, cell) pair of index arrays
    k = rng.integers(0, 8, 400_000)
    d = cp.asarray(base.T.copy())
    add_at(d, (cp.asarray(k), cp.asarray(idx)), cp.asarray(vals))
    np.testing.assert_allclose(cp.asnumpy(d), ref(base.T.copy(), (k, idx), vals), rtol=0, atol=2e-3)
    # one index a row: whole last-axis rows, weights broadcast along it
    rows = rng.standard_normal((400_000, 8)).astype(np.float32)
    d = cp.asarray(base)
    add_at(d, cp.asarray(idx), cp.asarray(rows))
    np.testing.assert_allclose(cp.asnumpy(d), ref(base, idx, rows), rtol=0, atol=2e-2)
    # several fields at one index, two layouts (a level slab of a padded array and a plain one), as the ABI and GLM
    # operators use: the same sums as one add_at each
    k2 = cp.asarray(rng.integers(0, 5, 400_000))[None, :] * 0 + cp.arange(5)[:, None]
    ci = cp.asarray(idx)[None, :]
    v2 = cp.asarray(rng.standard_normal((5, 400_000)).astype(np.float32))
    pad = cp.asarray(rng.standard_normal((9, 40)).astype(np.float32))
    plain = cp.asarray(rng.standard_normal((9, 30)).astype(np.float32))
    a, b = pad.copy(), plain.copy()
    add_at_each((k2, ci), (a[2:7, :30], v2), (b[2:7], v2 * 2), (b[3:8], v2))
    a2, b2 = pad.copy(), plain.copy()
    add_at(a2[2:7, :30], (k2, ci), v2)
    add_at(b2[2:7], (k2, ci), v2 * 2)
    add_at(b2[3:8], (k2, ci), v2)
    _same_bits(a, a2)
    _same_bits(b, b2)
