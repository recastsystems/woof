# SPDX-License-Identifier: Apache-2.0
"""The compiled engine's tangent of the v8.4.1 theta flux split over two launches (the edge flux with rk_step 1, then
the corrected cell finish that subtracts (ru_saved - ru) x saved edge theta) is the transpose of the two launches'
reverses to binary32 rounding, on a mesh whose current and saved theta are close (every RK stage after the first).

THE BREAKAGE THIS PREVENTS (gfs_v17 window, 240 km, GFS 2024-05-21 00Z, default path, 4 Dec 2026): the edge-flux
tangent ru' x (edge theta), about 300 K x edge length, was rounded to binary32 between the two launches; the finish
launch then cancels it against (saved edge theta) x ru', leaving the step's theta change, so the rounding of the
stored term was amplified by hundreds to thousands while each launch alone was the transpose of its reverse. The door's
end-of-window snow, graupel and rain pairs failed the bar of 4. The engine now forms, stores and reads that tangent in
binary64 (TANGENT_BINARY64_OUTPUT_KERNELS, TANGENT_BINARY64_KERNELS)."""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card: these checks need one
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

from woof.hex.ad.compiled import engine as E   # noqa: E402
from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg   # noqa: E402

EDGE, FINISH = "theta_edge_flux_hoist_f32", "theta_finish_corrected_chunk_v841_f32"
EPS32 = 2.0 ** -23
LPT = 4


def _mesh(nx: int = 48, ny: int = 32, nlev: int = 30, seed: int = 5):
    """A doubly periodic quadrilateral mesh (each cell owns its east and north edge), with v8.4.1-shaped arguments."""
    rng = np.random.default_rng(seed)
    ncells = nx * ny
    cid = lambda i, j: (j % ny) * nx + (i % nx)
    coe = []
    for j in range(ny):
        for i in range(nx):
            coe.append((cid(i, j), cid(i + 1, j)))
            coe.append((cid(i, j), cid(i, j + 1)))
    coe = np.asarray(coe, np.int32)
    nedges = coe.shape[0]
    max_edges = 6
    eoc = np.zeros((ncells, max_edges), np.int32)
    sign = np.zeros((ncells, max_edges), np.float32)
    neoc = np.zeros(ncells, np.int32)
    for e, (a, b) in enumerate(coe):
        for c, s in ((a, 1.0), (b, -1.0)):
            eoc[c, neoc[c]] = e
            sign[c, neoc[c]] = s
            neoc[c] += 1
    width = 10
    dv = rng.uniform(0.9e5, 1.1e5, nedges).astype(np.float32)
    nadv = np.zeros(nedges, np.int32)
    advc = np.zeros((nedges, width), np.int32)
    adv = np.zeros((nedges, width), np.float32)
    adv3 = np.zeros((nedges, width), np.float32)
    for e, (a, b) in enumerate(coe):
        cells = [int(a), int(b)] + [int(c) for c in rng.choice(ncells, 6, replace=False) if c not in (a, b)][:6]
        nadv[e] = len(cells)
        advc[e, :len(cells)] = cells
        # second-order weights 0.5 dv on the edge's two cells, third-order terms summing to zero
        w = np.zeros(len(cells))
        w[0] = w[1] = 0.5 * dv[e]
        tail = rng.standard_normal(len(cells) - 2) * 0.02 * dv[e]
        w[2:] = tail - tail.mean()
        adv[e, :len(cells)] = w
        t3 = rng.standard_normal(len(cells)) * 0.01 * dv[e]
        adv3[e, :len(cells)] = t3 - t3.mean()
    z = np.linspace(0.0, 1.0, nlev)[:, None]
    theta = (295.0 + 40.0 * z + 0.5 * rng.standard_normal((nlev, ncells))).astype(np.float32)
    # the saved theta of the RK stage: the current one less a step's change of 0.01 to 1 K
    theta_saved = (theta - rng.uniform(0.01, 1.0, (nlev, ncells))).astype(np.float32)
    ru = rng.standard_normal((nlev, nedges)).astype(np.float32)
    ru_saved = (ru + 0.1 * rng.standard_normal((nlev, nedges))).astype(np.float32)
    inv_area = np.full(ncells, 1.0 / 1e10, np.float32)
    rdzw = rng.uniform(1e-3, 2e-3, nlev).astype(np.float32)
    D = cp.asarray
    m = dict(nlev=nlev, ncells=ncells, nedges=nedges, width=width, max_edges=max_edges,
             theta=D(theta), theta_saved=D(theta_saved), ru=D(ru), ru_saved=D(ru_saved), dv=D(dv), coe=D(coe.ravel()),
             adv=D(adv), adv3=D(adv3), nadv=D(nadv), advc=D(advc), neoc=D(neoc), eoc=D(eoc), sign=D(sign),
             inv_area=D(inv_area), rdzw=D(rdzw))
    m["flux"] = cp.zeros((nlev, nedges), cp.float32)
    m["vflux"] = cp.zeros((nlev + 1, ncells), cp.float32)
    m["result"] = cp.zeros((nlev, ncells), cp.float32)
    return m


def _edge_args(m):
    return [np.int32(m["nlev"]), np.int32(m["ncells"]), np.int32(m["nedges"]), np.int32(m["width"]), np.int32(1),
            np.float32(0.25), m["theta"], m["theta_saved"], m["ru"], m["ru_saved"], m["dv"], m["coe"], m["adv"],
            m["adv3"], m["nadv"], m["advc"], m["flux"], np.int32(LPT)]


def _finish_args(m):
    return [np.int32(m["nlev"]), np.int32(m["ncells"]), np.int32(m["nedges"]), np.int32(m["max_edges"]), m["neoc"],
            m["eoc"], m["sign"], m["inv_area"], m["rdzw"], m["flux"], m["vflux"], m["ru"], m["ru_saved"],
            m["theta_saved"], m["dv"], m["coe"], m["result"], np.int32(LPT)]


def _grid(n):
    return ((n + 255) // 256,), (256,)


def _noop(grid, block, kargs, **kw):   # the forward values are not read by these two tangent rules
    return None


def _pair(m, tangent_precision=None) -> float:
    """<cot, (finish o edge)' x> through the engine's tangent store against <x, edge^T finish^T cot> through the two
    reverses (binary64 gradients), x on ru alone, in binary32 roundings of the pair."""
    nlev, ncells, nedges = m["nlev"], m["ncells"], m["nedges"]
    chunks = (nlev + LPT - 1) // LPT
    rng = cp.random.default_rng(11)
    x_ru = (1e-3 * rng.standard_normal(m["ru"].shape)).astype(cp.float32)
    cot = rng.standard_normal((nlev, ncells)) * (1.0 + 100.0 * (rng.random((nlev, ncells)) < 0.01))
    with E.NativeCompiledAdjointEngine(tangent_precision=tangent_precision) as eng:
        eng.tl_active = True
        eng.set_tl(m["ru"], x_ru)
        ea, fa = _edge_args(m), _finish_args(m)
        g, b = _grid(nedges * chunks)
        eng.run_cuda_tl_launch(_noop, EDGE, g, b, ea, {})
        g, b = _grid(ncells * chunks)
        eng.run_cuda_tl_launch(_noop, FINISH, g, b, fa, {})
        y = eng.tl_view(m["result"], create=False)
        assert y is not None
        lhs = float(cp.sum(cot * y.astype(cp.float64)))
        eng.tl_active = False
    grads = {}

    def gv(arr, create=True):
        key = int(arr.data.ptr)
        if key not in grads:
            if not create:
                return None
            grads[key] = cp.zeros(arr.shape, dtype=cp.float64)
        return grads[key]

    def ag(arr, delta):
        gv(arr)[...] += cp.asarray(delta, dtype=cp.float64).reshape(arr.shape)
    cache = fg.MeshTransposeCache()
    words = dict(mesh_cache=cache, grad_dtype=cp.float64, primal_precision="f32", assume_geometry_static=True)
    assert fg.dispatch_fast_gather_bwd(FINISH, _finish_args(m), {16: cot.copy()}, ag, gv, **words)
    g_flux = grads.pop(int(m["flux"].data.ptr))
    assert fg.dispatch_fast_gather_bwd(EDGE, _edge_args(m), {16: g_flux}, ag, gv, **words)
    rhs = float(cp.sum(grads[int(m["ru"].data.ptr)] * x_ru.astype(cp.float64)))
    return (rhs - lhs) / (EPS32 * max(abs(lhs), abs(rhs)))


def test_split_theta_flux_tangent_is_the_transpose_of_its_reverses(monkeypatch):
    assert EDGE in E.TANGENT_BINARY64_OUTPUT_KERNELS and EDGE in E.TANGENT_BINARY64_KERNELS
    assert FINISH in E.TANGENT_BINARY64_KERNELS
    m = _mesh()
    # the engine's choice: the edge-flux tangent formed, stored and read in binary64: inside the door's bar of 4
    assert abs(_pair(m)) <= 4.0
    # the edge-flux tangent stored in binary32 between the launches (both rules still binary64): the breakage itself
    monkeypatch.setattr(E, "TANGENT_BINARY64_OUTPUT_KERNELS", frozenset())
    assert abs(_pair(m)) > 4.0


def test_binary64_output_buffer_keeps_its_words_and_binary32_rules_read_it():
    """A root first given a binary32 tangent and then written by a binary64-output launch is widened in place (its
    other words kept), and tl_view hands out views of the right item size for both kinds of root."""
    m = _mesh(nx=8, ny=8, nlev=6)
    with E.NativeCompiledAdjointEngine() as eng:
        eng.tl_active = True
        eng.set_tl(m["flux"], cp.full(m["flux"].shape, 2.0, cp.float32))
        assert eng.tl_view(m["flux"]).dtype == cp.float32
        eng.set_tl(m["ru"], cp.ones(m["ru"].shape, cp.float32))
        chunks = (m["nlev"] + LPT - 1) // LPT
        g, b = _grid(m["nedges"] * chunks)
        eng.run_cuda_tl_launch(_noop, EDGE, g, b, _edge_args(m), {})
        tv = eng.tl_view(m["flux"])
        assert tv.dtype == cp.float64 and tv.shape == m["flux"].shape
        row = eng.tl_view(m["flux"][1])
        assert row.dtype == cp.float64 and bool(cp.all(row == tv[1]))
        assert eng.tl_view(m["ru"]).dtype == cp.float32
        eng.tl_active = False


def test_binary64_tangent_engine_is_the_transpose_without_any_table(monkeypatch):
    """tangent_precision f64 (the gfs_v17 window's tangent): every rule with a binary64 form runs it and keeps its
    buffers in binary64, so the split pair is inside the bar with no per-kernel row; the binary32 tangent with no row
    is the breakage."""
    monkeypatch.setattr(E, "TANGENT_BINARY64_KERNELS", frozenset())
    monkeypatch.setattr(E, "TANGENT_BINARY64_OUTPUT_KERNELS", frozenset())
    m = _mesh()
    assert abs(_pair(m, "f64")) <= 4.0
    assert abs(_pair(m, "f32")) > 4.0


def test_binary64_tangent_engine_rounds_inputs_of_rules_without_a_binary64_form():
    """A rule whose jvp takes no precision word reads binary32 tangents (never a binary64 buffer it cannot read);
    a rule with one runs in binary64."""
    class _Gen:
        def jvp(self, inputs, tangents, meta, precision="f32", fwd_outputs=None):
            return {}

    class _Hand:
        def jvp(self, inputs, tangents, meta):
            return {}
    with E.NativeCompiledAdjointEngine(tangent_precision="f64") as eng:
        assert eng._tl_rule_wide("some_generated_rule", _Gen())
        assert not eng._tl_rule_wide("some_hand_rule", _Hand())
    with E.NativeCompiledAdjointEngine() as eng:
        assert eng.tangent_precision == "f32"
        assert not eng._tl_rule_wide("some_generated_rule", _Gen())
        assert eng._tl_rule_wide("theta_vertical_flux_f32", _Gen())
    with pytest.raises(ValueError):
        E.NativeCompiledAdjointEngine(tangent_precision="f16")


def test_gfs_v17_window_tangent_engine_is_binary64(monkeypatch):
    from types import SimpleNamespace
    from woof.hex.ad import gfs_v17_coupled as C
    made = {}

    def fake(**words):
        made.update(words)
        return words
    monkeypatch.setattr(E, "NativeCompiledAdjointEngine", fake)
    C.CoupledGfsV17Adjoint._new_tl_engine(SimpleNamespace(prec="f32"))
    assert made.get("tangent_precision") == "f64" and made.get("precision") == "f32"
