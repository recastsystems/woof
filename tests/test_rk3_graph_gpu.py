"""GPU tests for the opt-in adaptive-dt RK3 CUDA graph (``WOOF_RK3_GRAPH=1``).

Covers:
- default-off behavior and strict / GPUWM_WRF_EXACT / regional adjoint refusals;
- restart manifest classification of ``rk3g_*`` scratch slots;
- pointer invalidation & re-capture after buffer reallocation + pool free;
- capture & replay with ``use_theta_m = 1``;
- nested rolling-LBC boundary accuracy (zero nest-boundary PSFC/mu jump);
- adaptive-dt specified-domain agreement with eager ``dycore.step()``;
- joined ``acoustic_uv_substep_dtptr`` and composition with ``GPUWM_DYCORE_FAST_*``.
"""
from __future__ import annotations

import copy
import dataclasses
import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.fixture(autouse=True)
def _rk3_graph_fast_numerics(monkeypatch):
    """Run both eager and graph arms under default (fast) numerics inside the strict battery process.

    ``tests/conftest.py`` sets ``GPUWM_NUMERICS=strict`` for the whole battery.
    This fixture resets ``numerics._mode = None``, sets ``GPUWM_NUMERICS=fast``
    and ``woof.wrf_exact.ENABLED = False``, clears graph/stats caches, and
    restores strict numerics + CuPy memo on teardown.  Kernels an earlier
    strict test left loaded are dropped here, so both arms really run fast;
    conftest's ``_kernels_of_another_numerics_mode_dropped`` drops the fast
    ones afterwards.
    """
    from conftest import drop_kernel_handles
    from woof import numerics
    import woof.wrf_exact as exact
    from woof.core import rk3_graph

    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(exact, "ENABLED", False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    drop_kernel_handles()
    yield
    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    numerics._mode = None
    cp.clear_memo()


def _assert_bit_identical(a: np.ndarray, b: np.ndarray, label: str) -> None:
    assert np.isfinite(a).all() and np.isfinite(b).all(), f"non-finite {label}"
    diff = float(np.max(np.abs(b - a)))
    nbits = int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
    assert diff == 0.0 and nbits == 0, f"{label}: max_abs={diff:.3e}, diff_words={nbits}"


class _RollingNestClock:
    """Minimal child DomainClock stub exposing the exact FP32 launch clock attributes."""

    def __init__(self, dt: float):
        self.dt_fp32 = np.float32(dt)
        self.dtbc_launch_fp32 = np.float32(0.0)
        self.elapsed_seconds = 0.0

    def step(self, dt: float) -> None:
        self.dt_fp32 = np.float32(dt)
        self.elapsed_seconds += float(dt)
        self.dtbc_launch_fp32 = np.float32(self.elapsed_seconds)


def _make_domain(*, specified: bool = False, nested: bool = False,
                 use_theta_m: int = 0, seed: int = 17):
    from woof.verify.npref import random_acoustic_state
    from woof.ingest import lateral_bc as lbc_mod
    from woof.core import dycore, constants as c

    state, cfg = random_acoustic_state(
        seed=seed, nz=12, ny=24, nx=28,
        hybrid_opt=2, hill_height=200.0, msf_amp=0.05, f_amp=1e-4,
        moist=True, mp_physics=0,
    )
    rng = np.random.default_rng(seed + 1)
    for name, scale in (("qv", 1.0e-2), ("qc", 3e-4), ("qr", 2e-4)):
        target = getattr(state, name, None)
        if target is not None:
            target[...] = cp.asarray(scale * rng.random(target.shape), dtype=target.dtype)

    base_dt = min(float(cfg.dt), 1.0)
    cfg = dataclasses.replace(
        cfg,
        dt=base_dt,
        time_step_sound=4,
        rk_ord=3,
        h_sca_adv_order=5,
        h_mom_adv_order=5,
        diff_opt=1,
        km_opt=4,
        diff_6th_opt=2,
        diff_6th_factor=0.12,
        damp_opt=3,
        dampcoef=0.2,
        zdamp=5000.0,
        emdiv=0.1,
        epssm=0.1,
        smdiv=0.1,
        w_damping=1,
        moist_adv_opt=1,
        specified=specified,
        nested=nested,
        spec_zone=1,
        relax_zone=4,
        spec_bdy_width=5,
        use_theta_m=use_theta_m,
    )
    if use_theta_m:
        state.use_theta_m = 1
        base_theta = state.thb[:, None, None] if state.thb.ndim == 1 else state.thb
        state.thp[...] = (
            (base_theta + state.thp) * (np.float32(1.0) + np.float32(c.RVOVRD) * state.qv)
            - base_theta
        )
        state.thp0[...] = state.thp

    dycore.update_diagnostics(state, cfg.hypsometric_opt)

    if specified or nested:
        snap0 = {}
        snap1 = {}
        for name, arr in lbc_mod._coupled_device_field_items(state):
            a0 = cp.asnumpy(arr)
            snap0[name] = a0
            snap1[name] = a0 * np.float32(1.0005)
        if nested:
            w_cpl = cp.empty_like(state.w)
            lbc_mod.couple_nest_field(state, "w", out=w_cpl)
            w0 = cp.asnumpy(w_cpl)
            snap0["w"] = w0
            snap1["w"] = w0 * np.float32(1.0005)
        bdy = lbc_mod.build_lateral_boundaries(
            [snap0, snap1], [0.0, 3600.0],
            spec_bdy_width=5, spec_zone=1, relax_zone=4,
        )
        lbc_mod.attach_lateral_boundaries(state, bdy)
        if nested:
            res = state._lateral_boundary_device
            res.rolling = True
            res.valid = True
            res.clock = _RollingNestClock(base_dt)

    return state, cfg


def _clone_state(state, cfg):
    from woof.ingest import lateral_bc as lbc_mod

    s2 = copy.copy(state)
    s2._scratch = {}
    for k, v in state.__dict__.items():
        if k in ("_scratch", "_lateral_boundary_device", "lateral_boundaries"):
            continue
        if isinstance(v, cp.ndarray):
            setattr(s2, k, v.copy())
        else:
            setattr(s2, k, copy.deepcopy(v))
    if getattr(state, "lateral_boundaries", None) is not None:
        s2._lateral_boundary_device = None
        lbc_mod.attach_lateral_boundaries(s2, state.lateral_boundaries)
        if cfg.nested:
            res = s2._lateral_boundary_device
            res.rolling = True
            res.valid = True
            res.clock = copy.deepcopy(state._lateral_boundary_device.clock)
    return s2


def test_rk3_graph_off_by_default_and_refused(monkeypatch):
    from woof.core import rk3_graph, ad_seams

    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    assert rk3_graph.enabled() is False

    from woof import numerics
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    with pytest.raises(ValueError, match="WOOF_RK3_GRAPH=1 is refused under strict numerics"):
        rk3_graph.enabled(numerics_mode="strict")
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    with pytest.raises(ValueError, match="WOOF_RK3_GRAPH=1 is refused under strict numerics"):
        rk3_graph.enabled()
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")

    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    with pytest.raises(ValueError, match="WOOF_RK3_GRAPH=1 is refused under strict numerics"):
        rk3_graph.enabled(numerics_mode="fast")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)

    monkeypatch.setattr(ad_seams, "HANDLER", object())
    with pytest.raises(ValueError, match="WOOF_RK3_GRAPH=1 is refused by the regional adjoint"):
        rk3_graph.enabled(numerics_mode="fast")


def test_rk3_graph_restart_scratch_classified():
    from woof.io.restart import classify_scratch_slot

    assert classify_scratch_slot("rk3g_phy_ru") == "rebuild"
    assert classify_scratch_slot("rk3g_phy_ex_rqg") == "rebuild"
    assert classify_scratch_slot("rk3g_phy_ex_rqnwfa") == "rebuild"


@pytest.mark.parametrize("qv_mass", ["standard", "step_start"])
def test_rk3_graph_adaptive_dt_specified_matches_eager(monkeypatch, qv_mass):
    from woof.core import dycore, rk3_graph

    s_ref, cfg_ref = _make_domain(specified=True, use_theta_m=0)
    cfg_ref = dataclasses.replace(cfg_ref, qv_relaxation_mass=qv_mass)
    alternate = "standard" if qv_mass == "step_start" else "step_start"
    other = dataclasses.replace(cfg_ref, qv_relaxation_mass=alternate)
    # A graph captures the pointers for the vapor and mass pair.
    assert (rk3_graph._lbc_step_info(s_ref, cfg_ref)[1]
            != rk3_graph._lbc_step_info(s_ref, other)[1])
    s_gr, cfg_gr = _clone_state(s_ref, cfg_ref), dataclasses.replace(cfg_ref)

    bdt = float(cfg_ref.dt)
    dts = [bdt * f for f in (1.0, 1.05, 1.12, 0.92, 1.08, 0.96)]
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    for dt in dts:
        cfg_ref = dataclasses.replace(cfg_ref, dt=dt)
        dycore.step(s_ref, cfg_ref)

    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    for dt in dts:
        cfg_gr = dataclasses.replace(cfg_gr, dt=dt)
        dycore.step(s_gr, cfg_gr)

    stats = rk3_graph.get_stats()
    assert stats["captures"] == 1, f"expected 1 capture across adaptive dt, got {stats}"
    assert stats["replays"] == len(dts) - 2, f"expected replays after warmups, got {stats}"
    assert stats["fallbacks"] == 0, f"unexpected fallback: {stats}"

    for fld in ("u", "v", "w", "thp", "php", "mup", "qv", "qc", "qr"):
        _assert_bit_identical(
            cp.asnumpy(getattr(s_ref, fld)),
            cp.asnumpy(getattr(s_gr, fld)),
            f"{fld}",
        )


@pytest.mark.parametrize("options, captures", [
    (dict(moist_adv_opt=4, scalar_adv_opt=4, momentum_adv_opt=3), 0), (dict(moist_adv_opt=3), 0), (dict(scalar_adv_opt=4), 0),
    (dict(moist_adv_opt=2), 0), (dict(momentum_adv_opt=3), 1)])
def test_a_recorded_step_moves_with_the_transport_asked_for(monkeypatch, options, captures):
    """The recorded step has pointer kernels for the last stages 0 and 1 only.  With 2, 3 or 4 it stopped on an argument
    those do not take, or moved with other fluxes; such a run takes the ordinary step.  WENO momentum has no step length in
    its kernels and is recorded."""
    from woof.core import dycore, rk3_graph

    one, cfg = _make_domain(specified=True)
    cfg = dataclasses.replace(cfg, v_mom_adv_order=5, v_sca_adv_order=5, **options)
    two = _clone_state(one, cfg)
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    for _ in range(5):
        dycore.step(one, cfg)
    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    for _ in range(5):
        dycore.step(two, cfg)
    assert rk3_graph.get_stats()["captures"] == captures
    for field in ("u", "v", "w", "thp", "php", "mup", "qv", "qc", "qr"):
        _assert_bit_identical(cp.asnumpy(getattr(one, field)), cp.asnumpy(getattr(two, field)), field)


def test_rk3_graph_pointer_invalidation_after_reallocation(monkeypatch):
    from woof.core import dycore, rk3_graph

    s_ref, cfg_ref = _make_domain(specified=True, use_theta_m=0)
    s_gr, cfg_gr = _clone_state(s_ref, cfg_ref), dataclasses.replace(cfg_ref)

    bdt = float(cfg_ref.dt)
    dts = [bdt * f for f in (1.0, 1.05, 1.1, 0.95, 1.0, 1.08, 0.96, 1.04)]
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    for dt in dts:
        cfg_ref = dataclasses.replace(cfg_ref, dt=dt)
        dycore.step(s_ref, cfg_ref)

    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    for idx, dt in enumerate(dts):
        if idx == 4:
            # Force device pointer relocation + default pool eviction (simulating checkpoint/reallocation)
            s_gr.u = s_gr.u.copy()
            if "acoustic_c2a" in s_gr._scratch:
                s_gr._scratch["acoustic_c2a"] = s_gr._scratch["acoustic_c2a"].copy()
            cp.get_default_memory_pool().free_all_blocks()
        cfg_gr = dataclasses.replace(cfg_gr, dt=dt)
        dycore.step(s_gr, cfg_gr)
    cp.cuda.Stream.null.synchronize()

    stats = rk3_graph.get_stats()
    assert stats["pointer_invalidations"] >= 1, f"expected pointer invalidation, got {stats}"
    assert stats["captures"] >= 2, f"expected re-capture after pointer move, got {stats}"
    for fld in ("u", "v", "w", "thp", "php", "mup", "qv"):
        _assert_bit_identical(
            cp.asnumpy(getattr(s_ref, fld)),
            cp.asnumpy(getattr(s_gr, fld)),
            f"{fld}",
        )


def test_rk3_graph_use_theta_m_captures_and_matches_eager(monkeypatch):
    from woof.core import dycore, rk3_graph

    s_ref, cfg_ref = _make_domain(specified=True, use_theta_m=1)
    s_gr, cfg_gr = _clone_state(s_ref, cfg_ref), dataclasses.replace(cfg_ref)

    bdt = float(cfg_ref.dt)
    dts = [bdt * f for f in (1.0, 1.05, 1.1, 0.95, 1.08, 0.96)]
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    for dt in dts:
        cfg_ref = dataclasses.replace(cfg_ref, dt=dt)
        dycore.step(s_ref, cfg_ref)

    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    for dt in dts:
        cfg_gr = dataclasses.replace(cfg_gr, dt=dt)
        dycore.step(s_gr, cfg_gr)

    stats = rk3_graph.get_stats()
    assert stats["captures"] == 1, f"use_theta_m=1 failed to capture: {stats}"
    assert stats["replays"] == len(dts) - 2, f"use_theta_m=1 failed to replay: {stats}"
    assert stats["fallbacks"] == 0, f"unexpected fallback with use_theta_m=1: {stats}"

    for fld in ("u", "v", "w", "thp", "php", "mup", "qv"):
        _assert_bit_identical(
            cp.asnumpy(getattr(s_ref, fld)),
            cp.asnumpy(getattr(s_gr, fld)),
            f"use_theta_m=1 {fld}",
        )


def test_rk3_graph_nested_boundary_matches_eager(monkeypatch):
    from woof.core import dycore, rk3_graph

    s_ref, cfg_ref = _make_domain(specified=False, nested=True, use_theta_m=0)
    s_gr, cfg_gr = _clone_state(s_ref, cfg_ref), dataclasses.replace(cfg_ref)

    bdt = float(cfg_ref.dt)
    dts = [bdt * f for f in (1.0, 1.0, 1.08, 1.08, 0.94, 0.94)]
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    for dt in dts:
        cfg_ref = dataclasses.replace(cfg_ref, dt=dt)
        s_ref._lateral_boundary_device.clock.step(dt)
        dycore.step(s_ref, cfg_ref)

    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    for dt in dts:
        cfg_gr = dataclasses.replace(cfg_gr, dt=dt)
        s_gr._lateral_boundary_device.clock.step(dt)
        dycore.step(s_gr, cfg_gr)

    stats = rk3_graph.get_stats()
    assert stats["captures"] == 1, f"nested failed to capture: {stats}"
    assert stats["replays"] == len(dts) - 2, f"nested failed to replay: {stats}"
    assert stats["fallbacks"] == 0, f"nested unexpected fallback: {stats}"

    for fld in ("u", "v", "w", "thp", "php", "mup", "qv"):
        _assert_bit_identical(
            cp.asnumpy(getattr(s_ref, fld)),
            cp.asnumpy(getattr(s_gr, fld)),
            f"nested {fld}",
        )


def test_rk3_graph_joined_uv_and_dycore_fast_composition(monkeypatch):
    from woof.core import dycore, rk3_graph

    s_ref, cfg_ref = _make_domain(specified=True, use_theta_m=1, seed=29)
    s_gr, cfg_gr = _clone_state(s_ref, cfg_ref), dataclasses.replace(cfg_ref)

    for env in (
        "GPUWM_DYCORE_FAST_ACOUSTIC",
        "GPUWM_DYCORE_FAST_ADVECTION",
        "GPUWM_DYCORE_FAST_DEFORMATION",
        "GPUWM_DYCORE_FAST_SLOW",
    ):
        monkeypatch.setenv(env, "1")

    bdt = float(cfg_ref.dt)
    dts = [bdt * f for f in (1.0, 1.05, 0.96, 1.08, 0.94)]
    monkeypatch.delenv("WOOF_RK3_GRAPH", raising=False)
    for dt in dts:
        cfg_ref = dataclasses.replace(cfg_ref, dt=dt)
        dycore.step(s_ref, cfg_ref)

    rk3_graph.reset_stats()
    rk3_graph.clear_graphs()
    monkeypatch.setenv("WOOF_RK3_GRAPH", "1")
    for dt in dts:
        cfg_gr = dataclasses.replace(cfg_gr, dt=dt)
        dycore.step(s_gr, cfg_gr)

    stats = rk3_graph.get_stats()
    assert stats["captures"] == 1, f"expected 1 capture under DYCORE_FAST_*, got {stats}"
    assert stats["replays"] == len(dts) - 2, f"expected replays under DYCORE_FAST_*, got {stats}"
    assert stats["fallbacks"] == 0, f"unexpected fallback under DYCORE_FAST_*: {stats}"
    assert any(k[0] == "joined_uv_dtptr" for k in rk3_graph._KERNEL_CACHE), (
        "expected joined acoustic_uv_substep_dtptr kernel to be used during capture"
    )
    for fld in ("u", "v", "w", "thp", "php", "mup", "qv", "qc", "qr"):
        _assert_bit_identical(
            cp.asnumpy(getattr(s_ref, fld)),
            cp.asnumpy(getattr(s_gr, fld)),
            f"DYCORE_FAST_* {fld}",
        )
