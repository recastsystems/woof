# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the gfs_v17 adjoint long-window stabilisation hooks, guards and telemetry."""
from __future__ import annotations

import numpy as np
import pytest

from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
from woof.hex.ad.gfs_v17_coupled import StepPhysicsOperator
from woof.hex.ad.gfs_v17_twins import Satmedmfvdifq
from woof.hex.ad.livetape import kernels as LTK


def test_livetape_f32_refuses_unsupported_held_options():
    """F32 S2S API must refuse unsupported held options rather than silently
    executing the unregularized F32 kernel."""
    dummy = np.zeros((2, 4), dtype=np.float64)
    with pytest.raises(LTK.LivetapeRefusal, match="refusing to silently fall back"):
        LTK.column_tangent_f32(dummy, dummy, 5, 10, 360.0, dummy, options="gfs_v17_tempo_held_massflux")
    with pytest.raises(LTK.LivetapeRefusal, match="refusing to silently fall back"):
        LTK.column_adjoint_s2s_f32(dummy, dummy, 5, 10, 360.0, dummy, options="gfs_v17_tempo_heldk")


def test_satmedmf_twin_policy_binding_and_pbl_weight():
    p_off = AdStabilizationPolicy.disabled()
    p_on = AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1"})

    tw_off = Satmedmfvdifq(stabilize_policy=p_off)
    tw_on = Satmedmfvdifq(stabilize_policy=p_on)
    f_snap = {
        "kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation": np.array([0.0, 0.5]),
        "surface_upward_specific_humidity_flux": np.array([0.0, 5.0e-4]),
        "bulk_richardson_number_at_lowest_model_level": np.array([1.0, -4.0]),
    }
    assert tw_off._pbl_column_weight(f_snap) is None
    w = tw_on._pbl_column_weight(f_snap)
    assert w is not None
    assert float(w[0]) == 1.0
    assert 0.0 <= float(w[1]) < 0.1


def test_step_physics_operator_binds_policy_immutably(monkeypatch):
    monkeypatch.setenv("WOOF_AD_STABILIZE", "1")
    op = StepPhysicsOperator()
    assert op.stabilize_policy.enabled is True
    assert op.stabilize_policy.samf_held_massflux is True

    # Mutating env later must not change the operator's bound policy
    monkeypatch.setenv("WOOF_AD_STABILIZE", "0")
    assert op.stabilize_policy.enabled is True

    op2 = StepPhysicsOperator()
    assert op2.stabilize_policy.enabled is False


def test_coupled_grad_precision_default_under_stabilize(monkeypatch):
    """Under WOOF_AD_STABILIZE=1, CoupledGfsV17Adjoint defaults grad_precision to 'f64'
    unless caller explicitly overrides it."""
    import woof.hex.ad.gfs_v17_coupled as C

    class _FakeCache:
        pass

    class _FakeEng:
        ObservingKernelCache = _FakeCache

    monkeypatch.setattr(C, "_engine", lambda: _FakeEng)
    monkeypatch.setattr(C, "refuse_precision", lambda prec: None)

    dycore = type("D", (), {"cache": _FakeCache(), "atmosphere": type("A", (), {"state": type("S", (), {"rho": np.zeros((5, 4))})()})()})()

    op_on = StepPhysicsOperator(
        include_radiation=False, include_microphysics=False, allow_partial_slots_for_gate=True,
        stabilize_policy=AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1"}),
    )
    adj_default = C.CoupledGfsV17Adjoint(dycore, None, None, ("qv",), op_on, dt=360.0)
    assert adj_default.grad_precision == "f64"

    adj_explicit = C.CoupledGfsV17Adjoint(dycore, None, None, ("qv",), op_on, dt=360.0, grad_precision="f32")
    assert adj_explicit.grad_precision == "f32"

    op_off = StepPhysicsOperator(
        include_radiation=False, include_microphysics=False, allow_partial_slots_for_gate=True,
        stabilize_policy=AdStabilizationPolicy.disabled(),
    )
    adj_off = C.CoupledGfsV17Adjoint(dycore, None, None, ("qv",), op_off, dt=360.0)
    assert adj_off.grad_precision is None


def test_r2_pool_host_roundtrip_preserves_dtype_and_f64_fields(monkeypatch):
    """_pool_to_host -> _pool_to_card must preserve DerivPool dtype and
    f64_fields (including convective_transportable_tracers & ice_water_mixing_ratio_save) for
    lazy allocations after host staging."""
    import woof.hex.ad.gfs_v17_window as W
    from woof.ad.gfs_v17.pool import DerivPool
    from woof.ad.gfs_v17.stabilize import HIGH_CANCELLATION_F64_FIELDS

    # Patch _cp, _to_host, _to_card to run purely on NumPy on CPU
    monkeypatch.setattr(W, "_cp", lambda: np)
    monkeypatch.setattr(W, "_to_host", lambda d: {k: np.array(v, copy=True) for k, v in d.items()})
    monkeypatch.setattr(W, "_to_card", lambda d: {k: np.array(v, copy=True) for k, v in d.items()})
    import woof.ad.gfs_v17.pool as _P
    monkeypatch.setattr(_P, "default_ad_dtype", lambda: np.float32)

    shapes = {
        "tracer_concentration": (2, 4),
        "convective_transportable_tracers": (1, 4),
        "ice_water_mixing_ratio_save": (4,),
        "air_temperature": (2, 4),
        "__own__": frozenset(),
    }
    pool = DerivPool(shapes, dtype=np.float32, f64_fields=HIGH_CANCELLATION_F64_FIELDS)
    pool["air_temperature"] = np.ones((2, 4), dtype=np.float32)

    saved = W._pool_to_host(pool, keep_on_gpu=False)
    assert len(saved) == 4
    restored = W._pool_to_card(saved)
    assert restored.dtype == np.float32
    assert "convective_transportable_tracers" in restored.f64_fields
    assert "ice_water_mixing_ratio_save" in restored.f64_fields

    # Legacy 2-tuple checkpoints remain supported
    legacy = W._pool_to_card((saved[0], saved[1]))
    assert isinstance(legacy, DerivPool)


def test_window_run_ad_telemetry_passes_carried_pool():
    import inspect
    from woof.hex.ad import gfs_v17_window as W

    src = inspect.getsource(W.Window.run_ad)
    assert "state_telemetry_record(" in src
    assert "pool=a_pool" in src
