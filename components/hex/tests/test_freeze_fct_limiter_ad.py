# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ``freeze_fct_limiter_ad`` in ``woof.hex.ad.compiled``.

Runs completely on CPU (no CUDA context or GPU memory required) by stubbing
the CuPy array shim and gather-kernel launchers in ``mpas_v841_fast_gather``.

Verifies:
  1. Default ``freeze_fct_limiter_ad=False`` is present across the compiled
     adjoint APIs and preserves word-identical kernel dispatch and outputs
     compared to explicit ``freeze_fct_limiter_ad=False``.
  2. ``freeze_fct_limiter_ad=True`` skips backprop through the non-smooth FCT
     limiter bounds and ratios (``scale_in``, ``scale_out``, ``minimum``,
     ``maximum``) across all five FCT gather kernels while preserving the exact
     frozen-weight linear transport reverse path.
  3. ``NativeCompiledAdjointEngine`` rejects ``freeze_fct_limiter_ad=True``
     when ``use_fast_gather=False``.
"""
from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("cpu_adjoint_imports")


class _CpuDataPtr:
    __slots__ = ("ptr",)

    def __init__(self, arr: np.ndarray) -> None:
        self.ptr = int(arr.__array_interface__["data"][0])


class _CpuDevice:
    __slots__ = ("id",)

    def __init__(self, dev_id: int = 0) -> None:
        self.id = dev_id


class _CpuArray(np.ndarray):
    """NumPy ndarray subclass exposing ``.data.ptr`` and ``.device.id`` like a CuPy ndarray."""

    @property
    def data(self) -> _CpuDataPtr:
        return _CpuDataPtr(self)

    @property
    def device(self) -> _CpuDevice:
        return _CpuDevice(0)


def _arr(x: np.ndarray) -> _CpuArray:
    return np.ascontiguousarray(x).view(_CpuArray)


class _CpuCupyShim:
    ndarray = _CpuArray
    float32 = np.float32
    float64 = np.float64
    int32 = np.int32
    dtype = staticmethod(np.dtype)

    @staticmethod
    def zeros(shape, dtype=np.float64) -> _CpuArray:
        return _arr(np.zeros(shape, dtype=dtype))

    @staticmethod
    def empty(shape, dtype=np.float64) -> _CpuArray:
        return _arr(np.empty(shape, dtype=dtype))

    @staticmethod
    def ascontiguousarray(a, dtype=None) -> _CpuArray:
        return _arr(np.ascontiguousarray(a, dtype=dtype))


class _FakeMeshCache:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def get_transpose_csr(self, *args, **kwargs):
        self.calls.append((args[1:], kwargs))
        return _arr(np.zeros(2, dtype=np.int32)), _arr(np.zeros(2, dtype=np.int32)), _arr(np.zeros(2, dtype=np.int32))


class _GradStore:
    def __init__(self) -> None:
        self.grads: dict[int, np.ndarray] = {}
        self.add_calls: list[tuple[int, np.ndarray]] = []

    def add_grad(self, target: _CpuArray, delta: np.ndarray) -> None:
        key = int(target.data.ptr)
        arr = np.asarray(delta).copy()
        self.add_calls.append((key, arr))
        if key in self.grads:
            self.grads[key] = self.grads[key] + arr
        else:
            self.grads[key] = arr

    def grad_view(self, target: _CpuArray, create: bool = True) -> _CpuArray | None:
        key = int(target.data.ptr)
        if key not in self.grads:
            if not create:
                return None
            self.grads[key] = np.zeros(target.shape, dtype=np.float32)
        return _arr(self.grads[key])


def _install_cpu_harness(monkeypatch, fg):
    launches: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[Any, ...]]] = []

    def _make_launcher(name: str):
        def _launch(grid, block, args):
            snapshot = tuple(
                np.asarray(a).copy() if isinstance(a, np.ndarray) else a
                for a in args
            )
            launches.append((name, tuple(grid), tuple(block), snapshot))
        return _launch

    monkeypatch.setattr(fg, "cp", _CpuCupyShim)
    monkeypatch.setattr(fg, "_get_mod", lambda gdtype, max_nlev: object())
    monkeypatch.setattr(fg, "_get_mod2", lambda gdtype, max_nlev: object())
    monkeypatch.setattr(fg, "_fn1_for", lambda name, gdtype, max_nlev=128: _make_launcher(name))
    monkeypatch.setattr(fg, "_fn2_for", lambda name, gdtype, max_nlev=64: _make_launcher(name))
    monkeypatch.setattr(fg, "_active_dev_id", lambda: 0)
    return launches


def _make_fct_fixtures(seed: int = 20261208):
    rng = np.random.default_rng(seed)
    ntr, nlev, ncells, nedges, max_edges = 2, 4, 6, 9, 3

    coe = _arr(rng.integers(0, ncells, size=(nedges, 2), dtype=np.int32))
    n_eoc = _arr(np.full((ncells,), max_edges, dtype=np.int32))
    eoc_t = _arr(rng.integers(0, nedges, size=(max_edges, ncells), dtype=np.int32))
    coc_t = _arr(rng.integers(0, ncells, size=(max_edges, ncells), dtype=np.int32))
    ac_sign_t = _arr(rng.choice([-1.0, 1.0], size=(max_edges, ncells)).astype(np.float32))
    inv_area = _arr(rng.uniform(1e-8, 2e-8, size=(ncells,)).astype(np.float32))
    rdzw = _arr(rng.uniform(1e-3, 2e-3, size=(nlev,)).astype(np.float32))

    scale_in = _arr(rng.uniform(0.1, 0.9, size=(ntr, nlev, ncells)).astype(np.float32))
    scale_out = _arr(rng.uniform(0.1, 0.9, size=(ntr, nlev, ncells)).astype(np.float32))
    h_res = _arr(rng.normal(size=(ntr, nlev, nedges)).astype(np.float32))
    v_res = _arr(rng.normal(size=(ntr, nlev + 1, ncells)).astype(np.float32))
    upwind = _arr(rng.normal(size=(ntr, nlev, nedges)).astype(np.float32))
    mass = _arr(rng.uniform(0.5, 2.0, size=(ntr, nlev, ncells)).astype(np.float32))
    q_min = _arr(rng.uniform(0.0, 0.2, size=(ntr, nlev, ncells)).astype(np.float32))
    q_max = _arr(rng.uniform(0.5, 1.0, size=(ntr, nlev, ncells)).astype(np.float32))
    target_dens = _arr(rng.uniform(0.8, 1.2, size=(nlev, ncells)).astype(np.float32))

    old = _arr(rng.uniform(0.1, 0.5, size=(ntr, nlev, ncells)).astype(np.float32))
    source = _arr(rng.normal(scale=0.05, size=(ntr, nlev, ncells)).astype(np.float32))
    rho_old = _arr(rng.uniform(0.8, 1.3, size=(nlev, ncells)).astype(np.float32))
    src_old = _arr(old + np.float32(90.0) * source / rho_old[None, :, :])
    vvel = _arr(rng.normal(scale=0.2, size=(nlev + 1, ncells)).astype(np.float32))
    high_vert = _arr(rng.normal(scale=0.1, size=(ntr, nlev + 1, ncells)).astype(np.float32))

    return {
        "dims": (ntr, nlev, ncells, nedges, max_edges),
        "dt": np.float32(90.0),
        "fct_limit_horizontal_elem_v841": (
            [ntr, nlev, ncells, nedges, coe, scale_in, scale_out, h_res],
            {7: _arr(rng.normal(size=(ntr, nlev, nedges)).astype(np.float32))},
        ),
        "fct_limit_vertical_elem_v841": (
            [ntr, nlev, ncells, scale_in, scale_out, v_res],
            {5: _arr(rng.normal(size=(ntr, nlev + 1, ncells)).astype(np.float32))},
        ),
        "fct_horizontal_low_order_scale_elem_v841": (
            [
                ntr, nlev, ncells, nedges, max_edges, n_eoc, eoc_t, ac_sign_t, inv_area,
                upwind, h_res, mass, scale_in, scale_out, q_min, q_max, target_dens,
            ],
            {
                11: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
                12: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
                13: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
            },
        ),
        "fct_minmax_source_elem_v841": (
            [ntr, nlev, ncells, max_edges, np.float32(90.0), n_eoc, coc_t, old, source, rho_old, src_old, q_min, q_max],
            {
                10: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
                11: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
                12: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
            },
        ),
        "fct_vertical_low_order_v841": (
            [ntr, nlev, ncells, np.float32(90.0), src_old, rho_old, vvel, rdzw, high_vert, mass, v_res, scale_in, scale_out],
            {
                9: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
                10: _arr(rng.normal(size=(ntr, nlev + 1, ncells)).astype(np.float32)),
                11: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
                12: _arr(rng.normal(size=(ntr, nlev, ncells)).astype(np.float32)),
            },
        ),
    }


def _assert_launches_word_identical(a, b) -> None:
    assert len(a) == len(b)
    for (na, ga, ba, args_a), (nb, gb, bb, args_b) in zip(a, b):
        assert na == nb
        assert ga == gb
        assert ba == bb
        assert len(args_a) == len(args_b)
        for xa, xb in zip(args_a, args_b):
            if isinstance(xa, np.ndarray):
                assert isinstance(xb, np.ndarray)
                assert xa.dtype == xb.dtype and xa.shape == xb.shape
                assert np.array_equal(xa.view(np.uint8), xb.view(np.uint8))
            else:
                assert xa == xb


def test_public_api_defaults_and_gather_kernel_catalog():
    from woof.hex.ad.compiled import engine, halo_ad
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg

    for fn in (
        fg.dispatch_fast_gather_bwd,
        engine.NativeCompiledAdjointEngine.__init__,
        engine.run_dycore_uncheckpointed_adjoint,
        engine.run_dycore_revolve_adjoint,
        halo_ad.run_multi_rank_dycore_adjoint,
    ):
        sig = inspect.signature(fn)
        assert "freeze_fct_limiter_ad" in sig.parameters
        assert sig.parameters["freeze_fct_limiter_ad"].default is False

    supported = fg.gather_kernels()
    for kname in (
        "fct_limit_horizontal_elem_v841",
        "fct_limit_vertical_elem_v841",
        "fct_horizontal_low_order_scale_elem_v841",
        "fct_minmax_source_elem_v841",
        "fct_vertical_low_order_v841",
    ):
        assert kname in supported


def test_default_false_is_word_identical_across_all_five_fct_kernels(monkeypatch):
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg

    fx = _make_fct_fixtures()
    expected_kernels = {
        "fct_limit_horizontal_elem_v841": ["fast_fct_limit_horiz_edge_ad", "fast_fct_limit_horiz_cell_ad"],
        "fct_limit_vertical_elem_v841": ["fast_fct_limit_vert_iface_ad", "fast_fct_limit_vert_cell_ad"],
        "fct_horizontal_low_order_scale_elem_v841": ["fast_fct_horiz_scale_cell_ad", "fast_fct_horiz_scale_edge_ad"],
        "fct_minmax_source_elem_v841": ["fast_fct_minmax_arg_pass", "fast_fct_minmax_gather_ad"],
        "fct_vertical_low_order_v841": ["fast_fct_vertical_low_order_ad"],
    }

    for kname, exp_names in expected_kernels.items():
        kargs, cots = fx[kname]

        launches_default = _install_cpu_harness(monkeypatch, fg)
        mc_default = _FakeMeshCache()
        gs_default = _GradStore()
        ok_default = fg.dispatch_fast_gather_bwd(
            kname, kargs, cots, gs_default.add_grad, gs_default.grad_view,
            mesh_cache=mc_default, grad_dtype=np.float32,
        )

        launches_false = _install_cpu_harness(monkeypatch, fg)
        mc_false = _FakeMeshCache()
        gs_false = _GradStore()
        ok_false = fg.dispatch_fast_gather_bwd(
            kname, kargs, cots, gs_false.add_grad, gs_false.grad_view,
            mesh_cache=mc_false, grad_dtype=np.float32, freeze_fct_limiter_ad=False,
        )

        assert ok_default is True and ok_false is True
        assert [x[0] for x in launches_default] == exp_names
        _assert_launches_word_identical(launches_default, launches_false)
        assert len(mc_default.calls) == len(mc_false.calls)


def test_freeze_fct_limit_horizontal_runs_only_edge_ad(monkeypatch):
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg

    fx = _make_fct_fixtures()
    kargs, cots = fx["fct_limit_horizontal_elem_v841"]

    launches_false = _install_cpu_harness(monkeypatch, fg)
    mc_false = _FakeMeshCache()
    gs_false = _GradStore()
    fg.dispatch_fast_gather_bwd(
        "fct_limit_horizontal_elem_v841", kargs, cots,
        gs_false.add_grad, gs_false.grad_view,
        mesh_cache=mc_false, grad_dtype=np.float32, freeze_fct_limiter_ad=False,
    )

    launches_true = _install_cpu_harness(monkeypatch, fg)
    mc_true = _FakeMeshCache()
    gs_true = _GradStore()
    ok = fg.dispatch_fast_gather_bwd(
        "fct_limit_horizontal_elem_v841", kargs, cots,
        gs_true.add_grad, gs_true.grad_view,
        mesh_cache=mc_true, grad_dtype=np.float32, freeze_fct_limiter_ad=True,
    )

    assert ok is True
    assert [x[0] for x in launches_true] == ["fast_fct_limit_horiz_edge_ad"]
    # Frozen-weight edge kernel launch is word-identical to the unfrozen edge launch.
    _assert_launches_word_identical(launches_true, launches_false[:1])
    # No transpose CSR lookup and no gradient buffer allocation for scale_in (5) / scale_out (6).
    assert mc_true.calls == []
    assert int(kargs[5].data.ptr) not in gs_true.grads
    assert int(kargs[6].data.ptr) not in gs_true.grads
    assert int(kargs[7].data.ptr) in gs_true.grads


def test_freeze_fct_limit_vertical_runs_only_iface_ad(monkeypatch):
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg

    fx = _make_fct_fixtures()
    kargs, cots = fx["fct_limit_vertical_elem_v841"]

    launches_false = _install_cpu_harness(monkeypatch, fg)
    gs_false = _GradStore()
    fg.dispatch_fast_gather_bwd(
        "fct_limit_vertical_elem_v841", kargs, cots,
        gs_false.add_grad, gs_false.grad_view,
        mesh_cache=_FakeMeshCache(), grad_dtype=np.float32, freeze_fct_limiter_ad=False,
    )

    launches_true = _install_cpu_harness(monkeypatch, fg)
    gs_true = _GradStore()
    ok = fg.dispatch_fast_gather_bwd(
        "fct_limit_vertical_elem_v841", kargs, cots,
        gs_true.add_grad, gs_true.grad_view,
        mesh_cache=_FakeMeshCache(), grad_dtype=np.float32, freeze_fct_limiter_ad=True,
    )

    assert ok is True
    assert [x[0] for x in launches_true] == ["fast_fct_limit_vert_iface_ad"]
    _assert_launches_word_identical(launches_true, launches_false[:1])
    assert int(kargs[3].data.ptr) not in gs_true.grads
    assert int(kargs[4].data.ptr) not in gs_true.grads
    assert int(kargs[5].data.ptr) in gs_true.grads


def test_freeze_fct_horizontal_low_order_zeros_scale_cots_and_keeps_linear_mass(monkeypatch):
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg

    fx = _make_fct_fixtures()
    kargs, cots = fx["fct_horizontal_low_order_scale_elem_v841"]

    # Case 1: mass (11), scale_in (12), scale_out (13) all live -> gy_m kept, gy_si & gy_so zeroed.
    launches = _install_cpu_harness(monkeypatch, fg)
    gs = _GradStore()
    ok = fg.dispatch_fast_gather_bwd(
        "fct_horizontal_low_order_scale_elem_v841", kargs, cots,
        gs.add_grad, gs.grad_view,
        mesh_cache=_FakeMeshCache(), grad_dtype=np.float32, freeze_fct_limiter_ad=True,
    )
    assert ok is True
    assert [x[0] for x in launches] == ["fast_fct_horiz_scale_cell_ad", "fast_fct_horiz_scale_edge_ad"]
    cell_args = launches[0][3]
    # Arguments 18, 19, 20 are gy_m, gy_si, gy_so
    gy_m_arg, gy_si_arg, gy_so_arg = cell_args[18], cell_args[19], cell_args[20]
    assert np.array_equal(gy_m_arg, np.asarray(cots[11], dtype=np.float32))
    assert gy_si_arg.dtype == np.float32 and np.all(gy_si_arg == 0.0)
    assert gy_so_arg.dtype == np.float32 and np.all(gy_so_arg == 0.0)

    # Case 2: only scale_in / scale_out cotangents present -> short-circuits with 0 launches.
    launches_skip = _install_cpu_harness(monkeypatch, fg)
    ok_skip = fg.dispatch_fast_gather_bwd(
        "fct_horizontal_low_order_scale_elem_v841", kargs, {12: cots[12], 13: cots[13]},
        _GradStore().add_grad, _GradStore().grad_view,
        mesh_cache=_FakeMeshCache(), grad_dtype=np.float32, freeze_fct_limiter_ad=True,
    )
    assert ok_skip is True
    assert launches_skip == []


def test_freeze_fct_vertical_low_order_nulls_scale_cots_and_keeps_mass_vres(monkeypatch):
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg

    fx = _make_fct_fixtures()
    kargs, cots = fx["fct_vertical_low_order_v841"]

    # Case 1: all four cotangents live -> gy_m (9) and gy_vr (10) passed, gy_si (11) & gy_so (12) null.
    launches = _install_cpu_harness(monkeypatch, fg)
    gs = _GradStore()
    ok = fg.dispatch_fast_gather_bwd(
        "fct_vertical_low_order_v841", kargs, cots,
        gs.add_grad, gs.grad_view,
        mesh_cache=_FakeMeshCache(), grad_dtype=np.float32, freeze_fct_limiter_ad=True,
    )
    assert ok is True
    assert [x[0] for x in launches] == ["fast_fct_vertical_low_order_ad"]
    v_args = launches[0][3]
    # Arguments 10, 11, 12, 13 are gy_mass, gy_vres, gy_si, gy_so
    assert np.array_equal(v_args[10], np.asarray(cots[9], dtype=np.float32))
    assert np.array_equal(v_args[11], np.asarray(cots[10], dtype=np.float32))
    assert isinstance(v_args[12], np.uint64) and int(v_args[12]) == 0
    assert isinstance(v_args[13], np.uint64) and int(v_args[13]) == 0

    # Case 2: only scale_in / scale_out cotangents present -> short-circuits with 0 launches.
    launches_skip = _install_cpu_harness(monkeypatch, fg)
    ok_skip = fg.dispatch_fast_gather_bwd(
        "fct_vertical_low_order_v841", kargs, {11: cots[11], 12: cots[12]},
        _GradStore().add_grad, _GradStore().grad_view,
        mesh_cache=_FakeMeshCache(), grad_dtype=np.float32, freeze_fct_limiter_ad=True,
    )
    assert ok_skip is True
    assert launches_skip == []


@pytest.mark.parametrize("gdtype", [np.float32, np.float64])
def test_freeze_fct_minmax_skips_minmax_kernels_and_matches_source_old_tangent(monkeypatch, gdtype):
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg

    fx = _make_fct_fixtures()
    kargs, cots = fx["fct_minmax_source_elem_v841"]
    dt = float(kargs[4])
    old, source, rho_old = kargs[7], kargs[8], kargs[9]

    # Case 1: only minimum/maximum cotangents -> immediate return, 0 kernels, 0 add_grad calls.
    launches_only_mm = _install_cpu_harness(monkeypatch, fg)
    mc_only_mm = _FakeMeshCache()
    gs_only_mm = _GradStore()
    ok_mm = fg.dispatch_fast_gather_bwd(
        "fct_minmax_source_elem_v841", kargs, {11: cots[11], 12: cots[12]},
        gs_only_mm.add_grad, gs_only_mm.grad_view,
        mesh_cache=mc_only_mm, grad_dtype=gdtype, freeze_fct_limiter_ad=True,
    )
    assert ok_mm is True
    assert launches_only_mm == []
    assert mc_only_mm.calls == []
    assert gs_only_mm.add_calls == []

    # Case 2: source_old (10) + minimum (11) + maximum (12) live -> skips both minmax kernels,
    # ignores 11/12, and satisfies exact dot-product identity for source_old = old + dt*source/rho_old.
    launches = _install_cpu_harness(monkeypatch, fg)
    mc = _FakeMeshCache()
    gs = _GradStore()
    ok = fg.dispatch_fast_gather_bwd(
        "fct_minmax_source_elem_v841", kargs, cots,
        gs.add_grad, gs.grad_view,
        mesh_cache=mc, grad_dtype=gdtype, freeze_fct_limiter_ad=True,
    )
    assert ok is True
    assert launches == []
    assert mc.calls == []

    g_old = gs.grads[int(old.data.ptr)]
    g_src = gs.grads[int(source.data.ptr)]
    g_rho = gs.grads[int(rho_old.data.ptr)]
    assert g_old.dtype == np.dtype(gdtype)
    assert g_src.dtype == np.dtype(gdtype)
    assert g_rho.dtype == np.dtype(gdtype)

    rng = np.random.default_rng(77)
    d_old = rng.normal(size=old.shape)
    d_src = rng.normal(size=source.shape)
    d_rho = rng.normal(size=rho_old.shape)
    ro64 = np.asarray(rho_old, dtype=np.float64)
    src64 = np.asarray(source, dtype=np.float64)
    # Exact tangent of source_old = old + dt * source / rho_old
    d_so = d_old + dt * (d_src / ro64[None, :, :] - src64 * d_rho[None, :, :] / (ro64[None, :, :] ** 2))
    gy_so64 = np.asarray(cots[10], dtype=np.float64)

    lhs = float(np.sum(d_so * gy_so64))
    rhs = float(
        np.sum(d_old * g_old.astype(np.float64))
        + np.sum(d_src * g_src.astype(np.float64))
        + np.sum(d_rho * g_rho.astype(np.float64))
    )
    rtol = 1e-5 if gdtype == np.float32 else 1e-12
    assert np.isclose(lhs, rhs, rtol=rtol, atol=1e-12), f"dot mismatch: lhs={lhs} rhs={rhs}"


def test_engine_rejects_freeze_without_fast_gather():
    from woof.hex.ad.compiled.engine import NativeCompiledAdjointEngine

    with pytest.raises(ValueError, match="freeze_fct_limiter_ad=True requires use_fast_gather=True"):
        NativeCompiledAdjointEngine(
            registry={},
            use_fast_gather=False,
            freeze_fct_limiter_ad=True,
            allow_multi_rank=True,
        )
