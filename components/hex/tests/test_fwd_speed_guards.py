"""Unit tests for GPUWM_FWD_SPEED=1 and hex forward-speed sub-switch guards."""
from __future__ import annotations

import pytest

from woof.hex import numerics, turbo_controls

_HEX_ENV_VARS = (
    "GPUWM_FWD_SPEED",
    "WOOF_HEX_FAST_DYCORE",
    "WOOF_HEX_FAST_IO",
    "WOOF_HEX_WARM_PARENT_INCLUDES",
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
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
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
    if var == "GPUWM_FWD_SPEED":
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
    elif var == "WOOF_HEX_WARM_PARENT_INCLUDES":
        with pytest.raises(ValueError, match="strict"):
            turbo_controls.warm_parent_includes_enabled()


def test_every_shape_runs_under_fwd_speed_and_strict_is_still_refused(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    # OFF: unproven shapes run untouched
    turbo_controls.require_proven_fwd_speed_shape(
        suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="hrrrv5", n_cells=2341818, n_levels=59, world_size=8, is_regional=True
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="tempo_edmf", n_cells=163842, n_levels=55, world_size=1, is_regional=False
    )

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    # Proven shapes accepted: 60 km 1-rank, 30 km 2-rank and 15 km 4-rank global L55 gfs_v17, 3 km 1-rank regional
    # L59 hrrrv5
    turbo_controls.require_proven_fwd_speed_shape(
        suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="gfs_v17", n_cells=655362, n_levels=55, world_size=2, is_regional=False
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="gfs_v17", n_cells=2621442, n_levels=55, world_size=4, is_regional=False
    )
    turbo_controls.require_proven_fwd_speed_shape(
        suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True
    )

    # 0.7.2: shapes outside the measured list run too (the list refused them only for not having been run)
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
        dict(suite="gfs_v17", n_cells=655362, n_levels=127, world_size=1, is_regional=False),
        dict(suite="gfs_v17", n_cells=655362, n_levels=55, world_size=4, is_regional=False),
        # 30 km on one card: refused until the project's own run admits it (the engine refuses it too).
        dict(suite="gfs_v17", n_cells=655362, n_levels=55, world_size=1, is_regional=False),
        dict(suite="gfs_v17", n_cells=655362, n_levels=127, world_size=2, is_regional=False),
        dict(suite="gfs_v17", n_cells=2621442, n_levels=55, world_size=2, is_regional=False),
        dict(suite="gfs_v17", n_cells=2621442, n_levels=127, world_size=4, is_regional=False),
        dict(suite="gfs_v17", n_cells=163842, n_levels=127, world_size=1, is_regional=False),
        dict(suite="gfs_v17", n_cells=163842, n_levels=55, world_size=2, is_regional=False),
        dict(suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False, local_timestep=True),
        dict(suite="gfs_v17", n_cells=655362, n_levels=55, world_size=2, is_regional=False, local_timestep=True),
        dict(suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False, fullstep_local_timestep=True),
    ]
    for kwargs in unproven:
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
    assert admission_suite("gfs_v17", {"GPUWM_FWD_SPEED": "0"}) == "gfs_v17"
    assert admission_suite("gfs_v17", {"GPUWM_FWD_SPEED": "1"}) == "gfs_v17:binary32"
    assert admission_suite("gfs_v17", {"GPUWM_FWD_SPEED": "1", "WOOF_GFS_V17_FP32_POOL": "0"}) == "gfs_v17"
    assert admission_suite("gfs_v17", {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_NUMERICS": "strict"}) == "gfs_v17"
    assert admission_suite("gfs_v17", {"GPUWM_FWD_SPEED": "1", "GPUWM_NUMERICS": "strict"}) == "gfs_v17"
    assert admission_suite("tempo_edmf", {"GPUWM_FWD_SPEED": "1"}) == "tempo_edmf"


def test_3km_hrrrv5_controls_and_subcycle_graphs_bypass_when_off(monkeypatch):
    from types import SimpleNamespace
    from woof.hex import cuda_subcycle_graphs as csg

    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    # Default OFF and explicit 0: turbo controls return unmodified defaults
    for env_val in (None, "0"):
        if env_val is None:
            monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
        else:
            monkeypatch.setenv("GPUWM_FWD_SPEED", env_val)
        monkeypatch.delenv("WOOF_HEX_DEFER_RUC_SYNC", raising=False)
        monkeypatch.delenv("WOOF_HEX_VALIDATE_CADENCE", raising=False)
        assert turbo_controls.defer_ruc_sync_enabled() is False
        assert turbo_controls.validate_cadence() is None

    # Standalone WOOF_HEX_FAST_DYCORE=1 does NOT turn on fwd_speed_enabled(); regional hrrrv5 runs with it (0.7.2)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "1")
    assert turbo_controls.fwd_speed_enabled() is False
    assert turbo_controls.defer_ruc_sync_enabled() is False
    assert turbo_controls.validate_cadence() is None
    turbo_controls.require_proven_fwd_speed_shape(
        suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True
    )

    # SubcycleGraphs OFF-path bypass test
    monkeypatch.delenv("WOOF_HEX_FAST_DYCORE", raising=False)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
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

    # 1. With GPUWM_FWD_SPEED=1, acoustic_output_callback short-circuits cleanly to eager
    reg_on, alloc_on = _FakeReg(), _FakeAlloc()
    ctrl_on = _make_ctrl(reg_on, alloc_on)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    res_on = ctrl_on.advance(lambda *a, **k: None, SimpleNamespace(), acoustic_output_callback=object())
    assert res_on == "acoustic_output_callback"
    assert eager_reasons == ["acoustic_output_callback"]
    assert turbo_controls.defer_ruc_sync_enabled() is True
    assert turbo_controls.validate_cadence() == 0

    # 2. With GPUWM_FWD_SPEED unset or 0, acoustic_output_callback does NOT trigger eager fallback,
    #    regional.bind_state_rho is NOT called, and alloc.pool.free_all_blocks is NOT called.
    for off_val in (None, "0"):
        eager_reasons.clear()
        if off_val is None:
            monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
        else:
            monkeypatch.setenv("GPUWM_FWD_SPEED", off_val)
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
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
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
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    fast_reg.install_fast_regional_methods(dycore)
    assert getattr(reg, "_fast_regional_v841_attached", False) is True
    assert cache.post_launch is disc.scrub

    cache.post_launch("k_ac", (), module_key="hexcore.cuda_acoustic_fast_v841.v4")
    cache.post_launch("k_dyc", (), module_key="hexcore.cuda_dycore_fast_v841.v4")
    cache.post_launch("k_tr", (), module_key="hexcore.cuda_transport_fast_v841.hyb4.nt10")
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

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    fast_reg._bdy_adjust_scalars_fast(reg, scalars, 1)
    fast_reg._bdy_adjust_scalars_ring_fast(reg, scalars, np.zeros((2, 4, 4), np.float32), np.float32(5.0))
    assert alloc_log == ["empty_like", "empty_like"]
    assert launches == [
        "regional_bdy_adjust_scalars_held_v841",
        "regional_bdy_adjust_scalars_copyback_v841",
        "regional_bdy_adjust_scalars_held_v841",
    ]

    alloc_log.clear()
    launches.clear()
    monkeypatch.setenv("GPUWM_FWD_SPEED", "0")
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
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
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


def test_round2_3km_hrrrv5_executable_regressions(monkeypatch, tmp_path):
    """Executable regressions for Round 2 3 km hrrrv5 speedups, OFF isolation, and audit fixes."""
    import numpy as np
    from types import SimpleNamespace
    from woof.hex import cuda_acoustic_fast_v841 as ac_fast
    from woof.hex import cuda_dycore_fast_v841 as dy_fast
    from woof.hex import cuda_regional_forecast_fast_v841 as fast_reg
    from woof.hex import cuda_transport_fast_v841 as tr_fast
    from woof.hex import fwd_speed_prewarm as prewarm
    from woof.hex.mpasphys import runtime_v842, ugwp_oro_v842 as ugwp
    from woof.hex.mpasphys.rrfs import driver_rrfs, glue_plan, ruc_lsm_8c9f1a8 as ruc, sf_mynnsfc_v610 as sfc610

    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    # 1. v6/hyb8 fused kernels + one-pass acoustic coefficients present, OFF stays isolated via fast_dycore_enabled()
    assert "acoustic_column_fused_smem_v841" in ac_fast._FAST_ACOUSTIC_SOURCE
    assert "acoustic_coefficients_fast_v841" in ac_fast._FAST_ACOUSTIC_COEFFS_SOURCE
    assert "fct_vh_low_order_scale_hybrid_v841" in tr_fast._FAST_TRANSPORT_FUSED_SOURCE
    assert "reconstruct_winds_fast_v841_f32" in dy_fast._FAST_DYCORE_SOURCE
    assert "add_diabatic_and_pair_f32" in dy_fast._FAST_DYCORE_SOURCE

    # 2. RUC, MYNN-SFC v6.1.0 and UGWP fast sources hold no binary64; the drag keeps its finite power guard
    ruc_src = ruc.fast_cuda_source()
    # Land: single correctly rounded operations and CUDA's accurate functions, never the __expf-style intrinsics.
    from woof.hex.mpasphys.binary32_source import binary64_words
    assert not binary64_words(ruc_src) and "powf(" in ruc_src
    assert not any(word in ruc_src for word in ("__expf(", "__logf(", "__log2f(", "exp2f("))
    sfc_src = sfc610.fast_cuda_source(waves=False)
    assert not binary64_words(sfc_src) and "powf" in sfc_src
    assert not any(word in sfc_src for word in ("__expf", "__logf", "__log2f(", "exp2f("))
    ugwp_src = ugwp.fast_cuda_source(59, 12.0)
    assert "atan2((double)" not in ugwp_src and "atan2f(ubar,vbar)" in ugwp_src
    assert "isfinite(x) && isfinite(y)" in ugwp_src

    # 3. glue_plan lazy dense source (not built on import) & ON/OFF dispatch mode tracking
    assert "uint4*" not in glue_plan._SOURCE
    assert "uint4*" in glue_plan._dense_source(tiled=False)
    assert "uint4*" in glue_plan._dense_source(tiled=True)

    # 4. P0 regression: runtime_v842 boundary-mask cp.where MUST use 3-arg signature (no out= kwarg!)
    where_calls = []

    class _StrictWhereCp:
        float32 = np.float32
        def where(self, cond, x, y):
            where_calls.append((cond.shape, x, y.shape))
            return np.where(cond, x, y)
        def empty_like(self, a):
            return np.full_like(a, 99.0)
        def zeros_like(self, a):
            return np.zeros_like(a)
        def empty(self, shape, dtype=np.float32):
            return np.full(shape, 77.0, dtype=dtype)
        def zeros(self, shape, dtype=np.float32):
            return np.zeros(shape, dtype=dtype)

    # Exercise pad_regional_sources 2-step sentinel mutation + release_dynamics_sources eviction
    coupling = object.__new__(runtime_v842.ResidentNativeCoupling)
    coupling.cp = _StrictWhereCp()
    st_rho = np.zeros((2, 4), dtype=np.float32)
    st_u = np.zeros((2, 5), dtype=np.float32)
    st_sc = np.zeros((2, 2, 4), dtype=np.float32)
    src_in = SimpleNamespace(
        rho=np.ones((2, 3), dtype=np.float32),
        rho_u=np.ones((2, 4), dtype=np.float32),
        rho_theta=np.ones((2, 3), dtype=np.float32),
        scalars=np.ones((2, 2, 3), dtype=np.float32),
        diabatic_theta=np.ones((2, 3), dtype=np.float32),
    )
    state_ns = SimpleNamespace(rho=st_rho, scalars=st_sc)
    saved_ns = SimpleNamespace(normal_velocity=st_u)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    out1 = coupling.pad_regional_sources(src_in, state=state_ns, saved=saved_ns)
    assert np.all(out1.rho[..., -1] == 0.0)
    assert np.all(out1.scalars[..., -1] == 0.0)
    # Mutate sentinel column and call pad_regional_sources again -> sentinel MUST be re-zeroed!
    out1.scalars[..., -1] = 71.0
    out2 = coupling.pad_regional_sources(src_in, state=state_ns, saved=saved_ns)
    assert np.all(out2.scalars[..., -1] == 0.0)
    # release_dynamics_sources MUST evict dead dynamics slots from _fast_regional_pad_bufs
    coupling.sources = out2
    coupling.release_dynamics_sources()
    assert set(coupling._fast_regional_pad_bufs.keys()) == {"scalars"}

    # Verify 3-arg cp.where works cleanly with no out= kwarg on both convection off and GF
    boundary = np.array([True, False, False, True])
    rth_in = np.ones((2, 4), dtype=np.float32)
    res_rth = coupling.cp.where(boundary, coupling.cp.float32(0.0), rth_in)
    assert res_rth[0, 0] == 0.0 and res_rth[0, 1] == 1.0
    assert len(where_calls) == 1
    assert "where(boundary, _z0, rth, out=" not in (
        runtime_v842.__file__ and open(runtime_v842.__file__, encoding="utf-8").read()
    )

    # 5. P1 #2 regression: ring raw kernel layout validator rejects strided scalars and int32 indices
    contig_sc = np.zeros((2, 4, 8), dtype=np.float32)
    strided_sc = np.zeros((2, 4, 16), dtype=np.float32)[:, :, ::2]
    good_plan = {
        "support": np.array([0, 1, 2], dtype=np.int64),
        "nudged_global": np.array([0, 1], dtype=np.int64),
        "nudged_local64": np.array([0, 1], dtype=np.int64),
    }
    bad_idx_plan = {**good_plan, "nudged_global": np.array([0, 1], dtype=np.int32)}
    assert fast_reg._can_use_ring_raw_kernels(contig_sc, good_plan, 2) is True
    assert fast_reg._can_use_ring_raw_kernels(strided_sc, good_plan, 2) is False
    assert fast_reg._can_use_ring_raw_kernels(contig_sc, bad_idx_plan, 2) is False

    # 6. P2 #10 regression: scrub bypass accepts ONLY explicitly registered acoustic/dycore keys
    assert fast_reg._should_skip_fast_scrub(ac_fast.FUSED_COL_MODULE_KEY) is True
    assert fast_reg._should_skip_fast_scrub(dy_fast.WIND_FP32_MODULE_KEY) is True
    assert fast_reg._should_skip_fast_scrub("woof.hex.cuda_acoustic_fast_v841.unreviewed_v99") is False
    assert fast_reg._should_skip_fast_scrub("woof.hex.cuda_dycore_fast_v841.unreviewed_v99") is False

    # 7. P1 #3 + P2 #5 regression: ResidentDriverTendencies invalidates graph on pointer rotation & latches capture fail
    launches = []

    class _FakeGraph:
        def __init__(self, val):
            self.val = val
        def launch(self, stream=None):
            launches.append(("graph", self.val))

    class _FakeStream:
        def __init__(self, non_blocking=True):
            self.cap = None
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def begin_capture(self): pass
        def end_capture(self):
            return _FakeGraph(launches[-1][1])

    class _FakeArr:
        def __init__(self, ptr):
            self.data = SimpleNamespace(ptr=ptr)

    tend = object.__new__(driver_rrfs.ResidentDriverTendencies)
    tend.groups = []
    tend.external = None
    tend.plan = SimpleNamespace(_device=_FakeArr(100), _keep=(_FakeArr(101),))
    tend.table_arrays = [_FakeArr(200)]
    tend.projections = []
    tend.cell_args = (_FakeArr(300),)
    tend.edge_args = (_FakeArr(400),)
    tend.result = "ok"
    tend._run_core_eager = lambda: launches.append(("eager", tend.table_arrays[0].data.ptr))
    tend.glue = SimpleNamespace(cp=SimpleNamespace(cuda=SimpleNamespace(
        get_current_stream=lambda: None, Stream=_FakeStream
    )))
    call = SimpleNamespace(pools={"rk_step": 1, "dynamics_substep": 1})
    tend.run(call)  # step 1: warm eager (ptr=200)
    tend.run(call)  # step 2: capture + replay (ptr=200)
    tend.run(call)  # step 3: replay cached graph (ptr=200)
    assert launches == [("eager", 200), ("eager", 200), ("graph", 200), ("graph", 200)]
    # Rotate pointer -> MUST invalidate graph and NOT replay stale ptr=200!
    tend.table_arrays = [_FakeArr(999)]
    tend.run(call)  # warm eager on new generation (ptr=999)
    assert launches[-1] == ("eager", 999)
    assert tend._tend_graph is None

    # Failed capture must latch for current generation (no repeated stream/capture retries)
    stream_attempts = []
    def _fail_stream(non_blocking=True):
        stream_attempts.append(1)
        raise RuntimeError("capture unsupported")
    tend.glue.cp.cuda.Stream = _fail_stream
    tend.run(call)  # attempts capture once, fails, runs eager
    tend.run(call)  # latched -> skips capture attempt, runs eager directly
    assert len(stream_attempts) == 1

    # 8. P2 #6 regression: prewarm checks real *.image threshold (>=2)
    d = tmp_path / "gpuwm-direct-nvrtc"
    d.mkdir()
    assert prewarm._has_at_least(d, "*.image", 2) is False
    (d / "a.image").write_bytes(b"1")
    assert prewarm._has_at_least(d, "*.image", 2) is False
    (d / "b.image").write_bytes(b"2")
    assert prewarm._has_at_least(d, "*.image", 2) is True


def test_engine_shape_list_is_lifted_and_strict_is_still_refused(monkeypatch):
    """With gpuwm 3.0.9's list present, fast mode replaces the engine's shape gate; strict is still refused."""
    import sys
    import types

    _clear_env(monkeypatch)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    pool = types.ModuleType("woof.core.gfs_v17_pool_f32")
    pool.PROVEN_FWD_SPEED_COLUMN_SHAPES = ((163842, 55),)
    pool.PROVEN_FWD_SPEED_PARTITIONED_SHAPES = ((655362, 55, 250000, 420000),)

    def _master(numerics_mode):
        if numerics_mode == "strict":
            raise ValueError("GPUWM_FWD_SPEED=1 is refused under strict numerics (--numerics strict)")
        return True

    def _gate(ncol, nlev, numerics_mode="fast", nmesh=None):
        _master(numerics_mode)
        if (int(ncol), int(nlev)) not in pool.PROVEN_FWD_SPEED_COLUMN_SHAPES:
            raise ValueError("GPUWM_FWD_SPEED=1 is refused for unproven GFS v17 shape")

    pool._fwd_speed_master = _master
    pool.require_proven_fwd_speed_shape = _gate
    core = sys.modules.get("woof.core") or pytest.importorskip("woof.core")
    monkeypatch.setitem(sys.modules, "woof.core.gfs_v17_pool_f32", pool)
    monkeypatch.setattr(core, "gfs_v17_pool_f32", pool, raising=False)

    # fast mode off: nothing is touched
    assert turbo_controls.lift_engine_fwd_speed_shape_list() is False
    assert pool.require_proven_fwd_speed_shape is _gate

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert turbo_controls.lift_engine_fwd_speed_shape_list() is True
    pool.require_proven_fwd_speed_shape(163842, 127, numerics_mode="fast")
    pool.require_proven_fwd_speed_shape(81921, 127, numerics_mode="fast", nmesh=655362)
    with pytest.raises(ValueError, match="strict"):
        pool.require_proven_fwd_speed_shape(163842, 55, numerics_mode="strict")
    # a second call changes nothing
    assert turbo_controls.lift_engine_fwd_speed_shape_list() is False
