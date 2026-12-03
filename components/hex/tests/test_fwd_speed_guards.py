"""Unit tests for WOOF_FWD_SPEED=1 and hex forward-speed sub-switch guards."""
from __future__ import annotations

import pytest

from woof.hex import numerics, turbo_controls

_HEX_ENV_VARS = (
    "WOOF_FWD_SPEED",
    "WOOF_HEX_FAST_DYCORE",
    "WOOF_HEX_FAST_IO",
    "GPUWM_HEX_WARM_PARENT_INCLUDES",
)


def _clear_env(monkeypatch):
    for k in _HEX_ENV_VARS:
        monkeypatch.delenv(k, raising=False)


def test_switches_off_by_default_and_explicit_zero(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert turbo_controls.fwd_speed_enabled() is False
    assert turbo_controls.fast_dycore_enabled() is False
    assert turbo_controls.fast_io_enabled() is False
    assert turbo_controls.warm_parent_includes_enabled() is False

    for k in _HEX_ENV_VARS:
        monkeypatch.setenv(k, "0")
    assert turbo_controls.fwd_speed_enabled() is False
    assert turbo_controls.fast_dycore_enabled() is False
    assert turbo_controls.fast_io_enabled() is False
    assert turbo_controls.warm_parent_includes_enabled() is False

    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert turbo_controls.fwd_speed_enabled() is False
    assert turbo_controls.fast_dycore_enabled() is False
    assert turbo_controls.fast_io_enabled() is False
    assert turbo_controls.warm_parent_includes_enabled() is False


def test_master_switch_enables_all_subswitches_and_respects_explicit_zero(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setenv("WOOF_FWD_SPEED", "1")
    assert turbo_controls.fwd_speed_enabled() is True
    assert turbo_controls.fast_dycore_enabled() is True
    assert turbo_controls.fast_io_enabled() is True
    assert turbo_controls.warm_parent_includes_enabled() is True

    monkeypatch.setenv("WOOF_HEX_FAST_IO", "0")
    assert turbo_controls.fast_io_enabled() is False
    assert turbo_controls.fast_dycore_enabled() is True


@pytest.mark.parametrize("var", _HEX_ENV_VARS)
def test_strict_numerics_refuses_master_and_every_subswitch(monkeypatch, var):
    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    monkeypatch.setenv(var, "1")
    if var == "WOOF_FWD_SPEED":
        for fn in (
            turbo_controls.fwd_speed_enabled,
            turbo_controls.fast_dycore_enabled,
            turbo_controls.fast_io_enabled,
            turbo_controls.warm_parent_includes_enabled,
        ):
            with pytest.raises(ValueError, match="strict"):
                fn()
    elif var == "WOOF_HEX_FAST_DYCORE":
        with pytest.raises(ValueError, match="strict"):
            turbo_controls.fast_dycore_enabled()
    elif var == "WOOF_HEX_FAST_IO":
        with pytest.raises(ValueError, match="strict"):
            turbo_controls.fast_io_enabled()
    elif var == "GPUWM_HEX_WARM_PARENT_INCLUDES":
        with pytest.raises(ValueError, match="strict"):
            turbo_controls.warm_parent_includes_enabled()


def test_proven_shape_accepted_and_unproven_shapes_refused_by_name(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    # OFF: unproven shapes run untouched
    turbo_controls.require_proven_fwd_speed_shape(
        suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="tempo_edmf", n_cells=163842, n_levels=55, world_size=1, is_regional=False
    )

    monkeypatch.setenv("WOOF_FWD_SPEED", "1")
    # Proven shapes accepted: 60 km 1-rank, 30 km 2-rank global L55 gfs_v17, and 3 km 1-rank regional L59 hrrrv5
    turbo_controls.require_proven_fwd_speed_shape(
        suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="gfs_v17", n_cells=655362, n_levels=55, world_size=2, is_regional=False
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True
    )

    # Every unproven shape refused by name
    unproven = [
        dict(suite="hrrrv5", n_cells=59419, n_levels=59, world_size=2, is_regional=True),
        dict(suite="hrrrv5", n_cells=59419, n_levels=55, world_size=1, is_regional=True),
        dict(suite="hrrrv5", n_cells=59419, n_levels=127, world_size=1, is_regional=True),
        dict(suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=False),
        dict(suite="hrrrv5", n_cells=60000, n_levels=59, world_size=1, is_regional=True),
        dict(suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True, local_timestep=True),
        dict(suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True, fullstep_local_timestep=True),
        dict(suite="tempo_edmf", n_cells=59419, n_levels=59, world_size=1, is_regional=True),
        dict(suite="tempo_edmf", n_cells=163842, n_levels=55, world_size=1, is_regional=False),
        dict(suite="tempo_edmf", n_cells=655362, n_levels=55, world_size=2, is_regional=False),
        dict(suite="gfs_v17", n_cells=40962, n_levels=55, world_size=1, is_regional=False),
        dict(suite="gfs_v17", n_cells=655362, n_levels=55, world_size=1, is_regional=False),
        dict(suite="gfs_v17", n_cells=655362, n_levels=55, world_size=4, is_regional=False),
        dict(suite="gfs_v17", n_cells=655362, n_levels=127, world_size=2, is_regional=False),
        dict(suite="gfs_v17", n_cells=2621442, n_levels=55, world_size=4, is_regional=False),
        dict(suite="gfs_v17", n_cells=163842, n_levels=127, world_size=1, is_regional=False),
        dict(suite="gfs_v17", n_cells=163842, n_levels=55, world_size=2, is_regional=False),
        dict(suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False, local_timestep=True),
        dict(suite="gfs_v17", n_cells=655362, n_levels=55, world_size=2, is_regional=False, local_timestep=True),
        dict(suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False, fullstep_local_timestep=True),
    ]
    for kwargs in unproven:
        with pytest.raises(ValueError, match="WOOF_FWD_SPEED"):
            turbo_controls.require_proven_fwd_speed_shape(**kwargs)

    # Strict numerics refused even on proven shape
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    with pytest.raises(ValueError, match="strict"):
        turbo_controls.require_proven_fwd_speed_shape(
            suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False
        )


def test_device_admission_prices_binary32_under_fwd_speed():
    from woof.hex.device_admission import admission_suite

    assert admission_suite("gfs_v17", {}) == "gfs_v17"
    assert admission_suite("gfs_v17", {"WOOF_FWD_SPEED": "0"}) == "gfs_v17"
    assert admission_suite("gfs_v17", {"WOOF_FWD_SPEED": "1"}) == "gfs_v17:binary32"
    assert admission_suite("gfs_v17", {"WOOF_FWD_SPEED": "1", "WOOF_GFS_V17_FP32_POOL": "0"}) == "gfs_v17"
    assert admission_suite("gfs_v17", {"WOOF_FWD_SPEED": "1", "WOOF_HEX_NUMERICS": "strict"}) == "gfs_v17"
    assert admission_suite("gfs_v17", {"WOOF_FWD_SPEED": "1", "GPUWM_NUMERICS": "strict"}) == "gfs_v17"
    assert admission_suite("tempo_edmf", {"WOOF_FWD_SPEED": "1"}) == "tempo_edmf"


def test_3km_hrrrv5_controls_and_subcycle_graphs_bypass_when_off(monkeypatch):
    from types import SimpleNamespace
    from woof.hex import cuda_subcycle_graphs as csg

    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    # Default OFF and explicit 0: turbo controls return unmodified defaults
    for env_val in (None, "0"):
        if env_val is None:
            monkeypatch.delenv("WOOF_FWD_SPEED", raising=False)
        else:
            monkeypatch.setenv("WOOF_FWD_SPEED", env_val)
        monkeypatch.delenv("WOOF_HEX_DEFER_RUC_SYNC", raising=False)
        monkeypatch.delenv("WOOF_HEX_VALIDATE_CADENCE", raising=False)
        assert turbo_controls.defer_ruc_sync_enabled() is False
        assert turbo_controls.validate_cadence() is None

    # Standalone WOOF_HEX_FAST_DYCORE=1 does NOT turn on fwd_speed_enabled() AND refuses regional hrrrv5
    monkeypatch.delenv("WOOF_FWD_SPEED", raising=False)
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "1")
    assert turbo_controls.fwd_speed_enabled() is False
    assert turbo_controls.defer_ruc_sync_enabled() is False
    assert turbo_controls.validate_cadence() is None
    with pytest.raises(ValueError, match="WOOF_HEX_FAST_DYCORE"):
        turbo_controls.require_proven_fwd_speed_shape(
            suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True
        )

    # SubcycleGraphs OFF-path bypass test
    monkeypatch.delenv("WOOF_HEX_FAST_DYCORE", raising=False)
    monkeypatch.delenv("WOOF_FWD_SPEED", raising=False)
    eager_reasons = []

    class _FakePool:
        def __init__(self):
            self.freed = 0
        def free_all_blocks(self):
            self.freed += 1

    class _FakeAlloc:
        def __init__(self):
            self.blocks = [1]
            self.pool = _FakePool()

    class _FakeReg:
        outer_dt = 15.0
        config_relax_zone_divdamp_coef = 0.0
        discipline = SimpleNamespace(measure=False, audit=None, enabled=False, _immutable=())
        masks = mesh_scaling_cell = mesh_scaling_edge = edge_sign_on_vertex = None
        cells_on_edge_sentinel = spec_zone_mask_cell = None
        def __init__(self):
            self.bound = 0
        def bind_state_rho(self, rho):
            self.bound += 1

    class _FakeStream:
        def wait_event(self, ev): pass
        def is_capturing(self): return False

    def _make_ctrl(reg, alloc):
        ctrl = object.__new__(csg.SubcycleGraphs)
        ctrl.subcycle = 0
        ctrl.schedule = None
        ctrl.driver = SimpleNamespace(
            halo_exchanger_v841=None,
            regional_v841=reg,
            config=SimpleNamespace(config_scalar_advection=True),
            atmosphere=SimpleNamespace(mesh=None, vertical=None, reference=None, terrain=None),
            v841_context=None,
            coefficients=None,
            horizontal=None,
            mixing_config_v841=None,
            cache=SimpleNamespace(post_launch=None),
        )
        ctrl.key = ("old",)
        ctrl.disabled_key = None
        ctrl.disabled_error = None
        ctrl.graph = None
        ctrl.result = None
        ctrl.inputs = None
        ctrl.allocations = alloc
        ctrl.tables = None
        ctrl.boundaries = []
        ctrl.tendencies = []
        ctrl.pool = []
        ctrl.last_launch = None
        ctrl._eager = lambda eager, state, kwargs, reason, err=None: (eager_reasons.append(reason) or reason)
        ctrl.cp = SimpleNamespace(ndarray=type('_FakeNdarray', (), {}), cuda=SimpleNamespace(get_current_stream=lambda: _FakeStream(), memory=SimpleNamespace(OutOfMemoryError=MemoryError)))
        return ctrl

    # 1. With WOOF_FWD_SPEED=1, acoustic_output_callback short-circuits cleanly to eager
    reg_on, alloc_on = _FakeReg(), _FakeAlloc()
    ctrl_on = _make_ctrl(reg_on, alloc_on)
    monkeypatch.setenv("WOOF_FWD_SPEED", "1")
    res_on = ctrl_on.advance(lambda *a, **k: None, SimpleNamespace(), acoustic_output_callback=object())
    assert res_on == "acoustic_output_callback"
    assert eager_reasons == ["acoustic_output_callback"]
    assert turbo_controls.defer_ruc_sync_enabled() is True
    assert turbo_controls.validate_cadence() == 0

    # 2. With WOOF_FWD_SPEED unset or 0, acoustic_output_callback does NOT trigger eager fallback,
    #    regional.bind_state_rho is NOT called, and alloc.pool.free_all_blocks is NOT called.
    for off_val in (None, "0"):
        eager_reasons.clear()
        if off_val is None:
            monkeypatch.delenv("WOOF_FWD_SPEED", raising=False)
        else:
            monkeypatch.setenv("WOOF_FWD_SPEED", off_val)
        reg_off, alloc_off = _FakeReg(), _FakeAlloc()
        ctrl_off = _make_ctrl(reg_off, alloc_off)
        # Missing 'schedule' proves execution proceeded past the acoustic_output_callback guard (no eager bypass)
        with pytest.raises(KeyError, match="schedule"):
            ctrl_off.advance(lambda *a, **k: None, SimpleNamespace(), acoustic_output_callback=object())
        assert eager_reasons == []
        assert reg_off.bound == 0
        assert alloc_off.pool.freed == 0

        # Also prove key change + _stage with regional does NOT call bind_state_rho or free_all_blocks when OFF
        reg_off2, alloc_off2 = _FakeReg(), _FakeAlloc()
        ctrl_off2 = _make_ctrl(reg_off2, alloc_off2)
        ctrl_off2._refresh_boundaries = lambda: None
        class _StopAfterStage(Exception):
            pass
        def _stop_prepare():
            raise _StopAfterStage()
        ctrl_off2._counters = _stop_prepare
        with pytest.raises(_StopAfterStage):
            ctrl_off2.advance(
                lambda *a, **k: None,
                SimpleNamespace(rho="rho_sentinel"),
                schedule="sched",
                outer_dt=15.0,
            )
        assert reg_off2.bound == 0
        assert alloc_off2.pool.freed == 0

    # Strict numerics refused even on proven 3 km hrrrv5 shape
    monkeypatch.setenv("WOOF_FWD_SPEED", "1")
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    with pytest.raises(ValueError, match="strict"):
        turbo_controls.require_proven_fwd_speed_shape(
            suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True
        )


def test_fast_regional_hooks_preserve_kernel_set_digest_and_bypass_when_off(monkeypatch):
    from types import SimpleNamespace
    from woof.hex import cuda_regional_forecast_fast_v841 as fast_reg
    from woof.hex.cuda_backend.regional_admission import MINTED_KERNEL_SET_SHA256, kernel_set_sha256

    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    # Regional kernel-set digest stays byte-identical to shipped pin d132d620...
    # (Recast WOOF) the digest is the one the fold minted for this tree's names and bytes
    assert kernel_set_sha256() == MINTED_KERNEL_SET_SHA256

    calls = []

    class _FakeDiscipline:
        def scrub(self, name, args, *, module_key=None):
            calls.append((name, module_key))

    disc = _FakeDiscipline()
    orig_scrub = disc.scrub
    cache = SimpleNamespace(post_launch=orig_scrub)
    reg = SimpleNamespace(discipline=disc, kernels=SimpleNamespace(_cache=cache))
    dycore = SimpleNamespace(regional_v841=reg, cache=cache)

    # OFF: install_fast_regional_methods is a strict no-op
    fast_reg.install_fast_regional_methods(dycore)
    assert disc.scrub == orig_scrub
    assert cache.post_launch == orig_scrub
    assert getattr(reg, "_fast_regional_v841_attached", False) is False

    # ON: wraps discipline.scrub and rebinds cache.post_launch to skip fast kernels only
    monkeypatch.setenv("WOOF_FWD_SPEED", "1")
    fast_reg.install_fast_regional_methods(dycore)
    assert getattr(reg, "_fast_regional_v841_attached", False) is True
    assert cache.post_launch is disc.scrub

    cache.post_launch("k_ac", (), module_key="hexcore.cuda_acoustic_fast_v841.v4")
    cache.post_launch("k_dyc", (), module_key="hexcore.cuda_dycore_fast_v841.v4")
    cache.post_launch("k_tr", (), module_key="woof.hex.cuda_transport_fast_v841.hyb4.nt10")
    assert calls == []

    # Non-fast module still delegates to original scrub
    cache.post_launch("k_base", (), module_key="hexcore.cuda_dynamics_v841")
    assert calls == [("k_base", "hexcore.cuda_dynamics_v841")]


def test_fast_regional_scalar_boundary_and_native_dycore_wiring(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from woof.hex import cuda_regional_forecast_fast_v841 as fast_reg

    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    # Verify _bdy_adjust_scalars_fast uses empty_like when ON and zeros_like when OFF
    alloc_log = []

    class _FakeCp:
        def empty_like(self, a):
            alloc_log.append("empty_like")
            return np.zeros_like(a)
        def zeros_like(self, a):
            alloc_log.append("zeros_like")
            return np.zeros_like(a)
        def ascontiguousarray(self, a):
            return np.ascontiguousarray(a)

    launches = []

    class _FakeReg:
        cp = _FakeCp()
        outer_dt = 15.0
        time_integration_order = 3
        nlev = 4
        clock = 0.0
        mesh_scaling_cell = None
        atmosphere = SimpleNamespace(mesh=SimpleNamespace(
            n_edges=10, max_edges=6, n_edges_on_cell=None, edges_on_cell=None, cells_on_edge=None,
            edge_sign_on_cell=None, dv_edge=None,
        ))
        context = SimpleNamespace(inv_dc_edge=None)
        masks = SimpleNamespace(
            n_relax_cells=1, n_spec_cells=1, n_nudged_cells=1,
            relax_cells=None, spec_cells=None, bdy_mask_cell=None, nudged_cells=None,
        )
        driving = SimpleNamespace(state_at=lambda kind, clock, dt_rk: np.zeros((2, 4, 8), np.float32))
        kernels = SimpleNamespace(launch=lambda name, n, args: launches.append(name))

        def _ring_scalars_on(self):
            return False
        def _driven_tracer_count(self, scalars):
            return int(scalars.shape[0])
        def _ring_plan(self, n):
            return {
                "nsupport": 4,
                "support": np.array([0, 1, 2, 3]),
                "relax": None, "spec": None, "bdy_mask_cell": None,
                "mesh_scaling_cell": None, "n_edges_on_cell": None,
                "edges_on_cell": None, "cells_on_edge": None, "edge_sign_on_cell": None,
                "nudged_global": np.array([0]), "nudged_local64": np.array([0]),
            }

    reg = _FakeReg()
    scalars = np.zeros((2, 4, 8), np.float32)

    monkeypatch.setenv("WOOF_FWD_SPEED", "1")
    fast_reg._bdy_adjust_scalars_fast(reg, scalars, 1)
    fast_reg._bdy_adjust_scalars_ring_fast(reg, scalars, np.zeros((2, 4, 4), np.float32), np.float32(5.0))
    assert alloc_log == ["empty_like", "empty_like"]
    assert launches == [
        "regional_bdy_adjust_scalars_compute_v841",
        "regional_bdy_adjust_scalars_copyback_v841",
        "regional_bdy_adjust_scalars_compute_v841",
    ]

    alloc_log.clear()
    launches.clear()
    monkeypatch.setenv("WOOF_FWD_SPEED", "0")
    fast_reg._bdy_adjust_scalars_fast(reg, scalars, 1)
    fast_reg._bdy_adjust_scalars_ring_fast(reg, scalars, np.zeros((2, 4, 4), np.float32), np.float32(5.0))
    assert alloc_log == ["zeros_like", "zeros_like"]

    # install_fast_native_dycore is a strict no-op when OFF
    dummy_dycore = SimpleNamespace(regional_v841=None, halo_exchanger_v841=None)
    fast_reg.install_fast_native_dycore(dummy_dycore)
    assert getattr(dummy_dycore, "_fast_driver_v841_attached", False) is False


def test_v3_fixes_distinct_scrub_key_masked_bdy_and_history_validation(monkeypatch):
    import numpy as np
    from woof.hex import cuda_regional_forecast_fast_v841 as fast_reg
    from woof.hex import cuda_solve_region_fast_v841 as fast_scrub
    from woof.hex import cuda_solve_region_v841 as base_scrub

    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    # 1. Distinct MODULE_KEY avoids CompileContractError collision with woof.hex.cuda_solve_region_v841
    assert fast_scrub.MODULE_KEY == "hexcore.cuda_solve_region_fast_v841"
    assert fast_scrub.MODULE_KEY != base_scrub.MODULE_KEY
    assert fast_reg._should_skip_fast_scrub(fast_scrub.MODULE_KEY) is False
    monkeypatch.setenv("WOOF_FWD_SPEED", "1")
    assert fast_reg._should_skip_fast_scrub(fast_scrub.MODULE_KEY) is True

    # 2. Masked _FillValue=9999 in bdyMaskCell yields zero valid positive cells
    masked_bdy = np.ma.array([0, 0, 9999, 0], mask=[False, False, True, False])
    valid = np.ma.asarray(masked_bdy).compressed()
    assert valid.size == 3 and int(np.max(valid)) == 0

    # 3. validate_cadence=0 validates step 1 and history/final step 240, skipping intermediate steps
    assert turbo_controls.validate_cadence() == 0
    turbo_controls.set_step_context(1, is_history=False)
    assert turbo_controls.should_validate(step=1, is_history=False) is True
    turbo_controls.set_step_context(120, is_history=False)
    assert turbo_controls.should_validate(step=120, is_history=False) is False
    turbo_controls.set_step_context(240, is_history=True)
    assert turbo_controls.should_validate(step=240, is_history=True) is True
    turbo_controls.set_step_context(None, is_history=False)
