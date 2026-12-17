"""The global driver's reverse on the card: each transpose twice on the same input gives the same bits, and stays the
transpose of its forward (WOOF-RDA 1.2.7).

Two runs of the 60 km globe from one build and one set of inputs (the 1.2.7 release card) took different gradients:
the observation operators' interpolation transposes, the state map's wind and density transposes and the control
transform's edge and node transposes added with float atomics. The inputs here put many sources on each target, where
an atomic sum's order (and its last bits) changes from call to call.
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


def _close(lhs, rhs, rtol):
    assert abs(lhs - rhs) <= rtol * max(abs(lhs), abs(rhs), 1e-30), (lhs, rhs)


def test_observation_interpolation_adjoints_repeat_and_stay_exact():
    from woof_rda.engines.global_4dvar.global_obs_ops import interp_2d_adj, interp_2d_fwd, interp_3d_adj, interp_3d_fwd

    rng = np.random.default_rng(7)
    n_obs, n_cells, nz, k = 1_000_000, 24, 6, 3          # about 125,000 entries on every model point
    hi = cp.asarray(rng.integers(0, n_cells, (n_obs, k)))
    hw = cp.asarray(rng.random((n_obs, k)).astype(np.float32))
    kl = rng.integers(0, nz - 1, n_obs)
    kl_d, kh_d = cp.asarray(kl), cp.asarray(kl + 1)
    wl = rng.random(n_obs).astype(np.float32)
    wl_d, wh_d = cp.asarray(wl), cp.asarray(1 - wl)
    y = cp.asarray(rng.standard_normal(n_obs).astype(np.float32))

    a2 = [interp_2d_adj(y, n_cells, hi, hw) for _ in range(3)]
    _same_bits(a2[0], a2[1])
    _same_bits(a2[0], a2[2])
    a3 = [interp_3d_adj(y, (nz, n_cells), hi, hw, kl_d, kh_d, wl_d, wh_d) for _ in range(3)]
    _same_bits(a3[0], a3[1])
    _same_bits(a3[0], a3[2])
    # an operator keeps the order for its stencil: the kept plan gives the same bits as a fresh one
    plans = {}
    for _ in range(2):
        _same_bits(a3[0], interp_3d_adj(y, (nz, n_cells), hi, hw, kl_d, kh_d, wl_d, wh_d, plans=plans, key="T"))
        _same_bits(a2[0], interp_2d_adj(y, n_cells, hi, hw, plans=plans, key="ps"))
    assert len(plans) == 2

    x2 = cp.asarray(rng.standard_normal(n_cells).astype(np.float32))
    _close(_dot(interp_2d_fwd(x2, hi, hw), y), _dot(x2, a2[0]), 1e-4)
    x3 = cp.asarray(rng.standard_normal((nz, n_cells)).astype(np.float32))
    _close(_dot(interp_3d_fwd(x3, hi, hw, kl_d, kh_d, wl_d, wh_d), y), _dot(x3, a3[0]), 1e-4)


def _fibonacci(n):
    i = np.arange(n) + 0.5
    lat = np.arcsin(1 - 2 * i / n)
    lon = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


class _OneRank:
    n_ranks = 1

    def allreduce_sum_f64(self, val):
        return np.asarray(val, dtype=np.float64).copy() if not np.isscalar(val) else float(val)


def test_control_node_transposes_repeat_and_stay_exact():
    from woof_rda.engines.global_4dvar.balanced_hybrid_b import StaticBConfig
    from woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar import GpuDistributedBalancedScale

    rng = np.random.default_rng(5)
    nz, n_own = 5, 400_000                                  # about 600 cells on each of 642 nodes, four nodes each
    xyz = rng.standard_normal((n_own, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    s = GpuDistributedBalancedScale(xyz, nz, StaticBConfig(n_nodes=642, length_km=900.0, L_v=2.0), _OneRank())
    bar = {
        k: cp.asarray(rng.standard_normal((nz, n_own)).astype(np.float32)) for k in ("u", "v", "T", "qv")
    }
    bar["p_sfc"] = cp.asarray(rng.standard_normal(n_own).astype(np.float32))
    g = [s.adjoint(bar) for _ in range(3)]
    _same_bits(g[0], g[1])
    _same_bits(g[0], g[2])
    v = cp.asarray(rng.standard_normal(s.control_size).astype(np.float32))
    f = [s.forward(v) for _ in range(2)]
    for key in f[0]:
        _same_bits(f[0][key], f[1][key])
    _close(sum(_dot(f[0][key], bar[key]) for key in bar), _dot(v, g[0]), 2e-4)


def _contended_geom(rng, n_cells=40, n_edges=200_000, max_e=7, nz=6, dtype=np.float64):
    from woof_rda.engines.global_4dvar.gfs17_window_adapter import MpasThermodynamicsGeometry

    eoc = rng.integers(0, 60, (n_cells, max_e))                      # 60 edges read by about 5 slots each
    spare = rng.random((n_cells, max_e)) < 0.2                       # a cell's spare slots: edge 0, weight 0
    eoc[spare] = 0
    ru = np.where(spare, 0.0, rng.standard_normal((n_cells, max_e)) / 3)
    rv = np.where(spare, 0.0, rng.standard_normal((n_cells, max_e)) / 3)
    c0 = rng.integers(0, n_cells, n_edges)                           # 5,000 edges on every cell
    c1 = rng.integers(0, n_cells, n_edges)
    out = rng.random(n_edges) < 0.1
    c1[out] = 0
    w0 = np.where(out, 1.0, 0.5)
    w1 = np.where(out, 0.0, 0.5)
    z_mid = np.linspace(50.0, 15000.0, nz)[:, None] * np.ones((1, n_cells))
    g = MpasThermodynamicsGeometry(
        n_cells=n_cells, n_edges=n_edges, n_levels=nz,
        lat_deg=np.zeros(n_cells), lon_deg=np.zeros(n_cells), xyz_cell=_fibonacci(n_cells),
        z_mid=z_mid.astype(dtype), z_sfc=np.zeros(n_cells, dtype), dz0=np.full(n_cells, 40.0, dtype),
        c0_edge=c0, c1_edge=c1, w0_edge=w0.astype(dtype), w1_edge=w1.astype(dtype), edges_on_cell=eoc,
        recon_u=ru.astype(dtype), recon_v=rv.astype(dtype), angle_edge=rng.uniform(-np.pi, np.pi, n_edges),
    )
    return g.to_backend(cp)


def _prog(rng, g, nz, dtype):
    nc, ne = g.n_cells, g.n_edges
    qv = 0.008 + 0.002 * rng.random((nz, nc))
    sc = np.zeros((3, nz, nc))
    sc[0] = qv
    return {
        "rho": cp.asarray((1.0 + 0.1 * rng.random((nz, nc))).astype(dtype)),
        "rho_theta": cp.asarray((300.0 + 5 * rng.random((nz, nc))).astype(dtype)),
        "rho_u": cp.asarray((5.0 * rng.standard_normal((nz, ne))).astype(dtype)),
        "rho_w": cp.asarray(np.zeros((nz + 1, nc), dtype=dtype)),
        "scalars": cp.asarray(sc.astype(dtype)),
    }


def test_state_map_wind_and_density_transposes_repeat_and_stay_exact():
    from woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar import phys_cotangent_to_prog_zz, prog_to_phys_state_zz

    rng = np.random.default_rng(11)
    nz = 6
    for dtype in (np.float32, np.float64):
        g = _contended_geom(rng, nz=nz, dtype=dtype)
        prog = _prog(rng, g, nz, dtype)
        zz = cp.asarray((1.0 + 0.01 * rng.random((nz, g.n_cells))).astype(dtype))
        bar = {k: cp.asarray(rng.standard_normal((nz, g.n_cells)).astype(dtype)) for k in ("u", "v", "T", "qv", "p")}
        bar["p_sfc"] = cp.asarray(rng.standard_normal(g.n_cells).astype(dtype))
        a = [phys_cotangent_to_prog_zz(bar, prog, g, zz) for _ in range(3)]
        for key in a[0]:
            _same_bits(a[0][key], a[1][key])
            _same_bits(a[0][key], a[2][key])
        if dtype is np.float64:      # the transpose of the state map's linearisation, against centred differences
            d = {k: cp.asarray(rng.standard_normal(v.shape)) * 1e-3 * cp.abs(v) for k, v in prog.items()}
            eps = 1e-4
            fp = prog_to_phys_state_zz({k: prog[k] + eps * d[k] for k in prog}, g, zz)
            fm = prog_to_phys_state_zz({k: prog[k] - eps * d[k] for k in prog}, g, zz)
            lhs = sum(_dot((fp[k] - fm[k]) / (2 * eps), bar[k]) for k in bar)
            rhs = sum(_dot(d[k], a[0][k]) for k in d)
            _close(lhs, rhs, 1e-6)


def test_control_transform_edge_transposes_repeat_and_stay_exact():
    from woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar import DistributedMultiScaleGlobalControlTransform

    rng = np.random.default_rng(13)
    nz = 6
    g = _contended_geom(rng, nz=nz, dtype=np.float32)
    nc, ne = g.n_cells, g.n_edges
    prog = _prog(rng, g, nz, np.float32)
    zz = cp.asarray((1.0 + 0.01 * rng.random((nz, nc))).astype(np.float32))
    halo = SimpleNamespace(exchange_cell_1ring_nzc_fwd=lambda a: None, exchange_cell_1ring_nzc_ad=lambda a: None)
    xf = DistributedMultiScaleGlobalControlTransform(
        g, prog, zz, halo, _OneRank(), cp.asnumpy(g.xyz_cell), nc, ne, syn_nodes=162, meso_nodes=642,
    )
    xf.bg_pad = {k: cp.zeros_like(v) for k, v in prog.items()}   # forward(v) is then the increment alone
    xb = {k: cp.zeros_like(v) for k, v in prog.items()}
    for k in ("rho", "rho_theta", "rho_u"):
        xb[k][...] = cp.asarray(rng.standard_normal(xb[k].shape).astype(np.float32))
    xb["scalars"][0] = cp.asarray(rng.standard_normal((nz, nc)).astype(np.float32))
    gr = [xf.adjoint(xb) for _ in range(3)]
    _same_bits(gr[0], gr[1])
    _same_bits(gr[0], gr[2])
    v = rng.standard_normal(xf.total_size) * 0.01
    x0, _ = xf.forward(v)
    x1, _ = xf.forward(v)
    for k in x0:
        _same_bits(x0[k], x1[k])
    lhs = sum(_dot(x0[k], xb[k]) for k in ("rho", "rho_theta", "rho_u")) + _dot(x0["scalars"][0], xb["scalars"][0])
    _close(lhs, float(np.dot(v, gr[0])), 1e-3)
