"""Verification tests for storm-scale long-step switches (3 separable switches + profile).

Covers:
  1. Default-OFF invariants (every switch OFF, numerics mode unfrozen, zero checkpoint delta).
  2. Strict separability of WOOF_IEVA_LONG_STEP, WOOF_MULTIRATE_PHYSICS (N_pbl=2, N_mp=1
     zero-ripple default, optional N_mp=2 + MP_SMOOTH=1), WOOF_SPARSE_RADIATION, and
     composition under WOOF_STORM_SCALE_FAST (+ explicit =0 overrides & invalid-word refusal).
  3. Refusal by name under --numerics strict, GPUWM_WRF_EXACT=1, ad_seams.HANDLER, and
     launch_observer.OBSERVER.
  4. Refusal by name on nested trees, cfg.nested=True, [devices] split (DevicesRefused),
     [tiles] streamed (DevicesRefused), and active radiation_columns.rank_halo.
  5. Conservative multi-rate PBL dtbl accumulation, AB2 extrapolation, and checkpoint roundtrip.
  6. Conservative multi-rate MP dt_mp accumulation, 50/50 mp_smooth conservation, and pending
     checkpoint roundtrip.
  7. Sparse radiation (Delta-Rad) checkpoint roundtrip.
  8. Live GPU default-OFF checkpoint cleanliness (default and strict numerics).
  9. Live GPU mid-cadence fresh-process restart exactness (0 differing words across all
     fields when checkpointed strictly between PBL and MP evaluations with pending half-step).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import woof.wrf_exact as exact
from conftest import requires_gpu
from woof import numerics
from woof.core import (
    ad_seams,
    devices,
    ieva,
    launch_observer,
    longstep_checkpoint,
    multirate,
    radiation_columns,
    sparse_radiation,
    storm_scale_fast as ssf,
)
from woof.core.physics_inventory import physics_reuses_pbl_composition


def _clear_env(monkeypatch, mode: str | None = "fast"):
    monkeypatch.setattr(numerics, "_mode", None)
    for k in list(os.environ.keys()):
        if k.startswith((
            "WOOF_STORM_SCALE_FAST",
            "WOOF_IEVA_LONG_STEP",
            "GPUWM_MULTIRATE",
            "WOOF_SPARSE_RADIATION",
            "GPUWM_WRF_EXACT",
            "GPUWM_NUMERICS",
        )):
            monkeypatch.delenv(k, raising=False)
    if mode is not None:
        monkeypatch.setenv("GPUWM_NUMERICS", mode)
    monkeypatch.setattr(exact, "ENABLED", False)
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)


class _DummyState:
    def __init__(self, shape=(4, 6, 8)):
        import cupy as cp
        rng = np.random.default_rng(7)
        self.thp = cp.asarray(rng.normal(0.0, 2.0, shape).astype(np.float32))
        self.qv = cp.asarray(rng.uniform(0.001, 0.015, shape).astype(np.float32))
        self.qc = cp.asarray(rng.uniform(0.0, 0.002, shape).astype(np.float32))
        self.qr = cp.asarray(rng.uniform(0.0, 0.001, shape).astype(np.float32))
        self.qi = cp.asarray(rng.uniform(0.0, 0.0005, shape).astype(np.float32))
        self.qs = cp.asarray(rng.uniform(0.0, 0.001, shape).astype(np.float32))
        self.qg = cp.asarray(rng.uniform(0.0, 0.001, shape).astype(np.float32))
        self.ni = cp.asarray(rng.uniform(0.0, 1e4, shape).astype(np.float32))
        self.nr = cp.asarray(rng.uniform(0.0, 1e3, shape).astype(np.float32))


class _DummyDriver:
    def __init__(self, shape=(4, 6, 8)):
        import cupy as cp
        self.bldt_seconds = 20.0
        self.pbl_tendencies = types.SimpleNamespace(
            rtheta=cp.ones(shape, dtype=cp.float32),
            rqv=cp.full(shape, 1e-6, dtype=cp.float32),
            ru=cp.full(shape, 2e-4, dtype=cp.float32),
            rv=cp.full(shape, -1e-4, dtype=cp.float32),
        )


def test_default_off_invariants_and_unfrozen_numerics(monkeypatch):
    _clear_env(monkeypatch, mode=None)
    assert ssf.profile_requested() is False
    assert ssf.ieva_long_step_enabled() is False
    assert ssf.multirate_physics_enabled() is False
    assert ssf.sparse_radiation_enabled() is False
    assert ssf.any_requested() == ()
    assert multirate.pbl_steps() == 1
    assert multirate.pbl_extrap_mode() == "hold"
    assert multirate.mp_steps() == 1
    assert multirate.mp_smooth_enabled() is False
    assert sparse_radiation.sparse_radiation_enabled() is False
    assert ssf.w_crit_cfl_override(1.2) == 1.2
    assert ssf.target_cfl_override(1.2) == 1.2
    assert ssf.target_hcfl_override(0.84) == 0.84
    assert ssf.max_dt_override(Fraction(24, 1)) == Fraction(24, 1)
    assert ssf.max_inc_pct_override(5.0) == 5.0
    assert ssf.sound_speed_override() == 300.0

    # Default-OFF checks must NEVER freeze process numerics mode.
    assert numerics._mode is None

    cfg = types.SimpleNamespace(
        zadvect_implicit=0, nested=False, bl_pbl_physics=5, bldt=0.0,
        ra_lw_physics=4, ra_sw_physics=4, cu_physics=0, shcu_physics=0,
    )
    assert ieva.enabled(cfg) is False
    assert physics_reuses_pbl_composition(cfg) is True

    meta, arrs = longstep_checkpoint.checkpoint_payload(object(), object())
    assert meta is None and arrs == {}


def test_three_separable_switches_and_profile(monkeypatch):
    # Switch 1 alone: IEVA + 36 s ceiling, Switches 2 & 3 stay OFF.
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_IEVA_LONG_STEP", "1")
    assert ssf.ieva_long_step_enabled() is True
    assert ssf.multirate_physics_enabled() is False
    assert ssf.sparse_radiation_enabled() is False
    assert ieva.enabled(types.SimpleNamespace(zadvect_implicit=0, nested=False)) is True
    assert ssf.max_dt_override(Fraction(24, 1)) == Fraction(36, 1)
    assert ssf.w_crit_cfl_override(1.2) == pytest.approx(2.2)
    assert ssf.target_cfl_override(1.2) == pytest.approx(2.5)
    assert ssf.target_hcfl_override(0.84) == pytest.approx(1.10)
    assert ssf.max_inc_pct_override(5.0) == pytest.approx(10.0)
    assert multirate.pbl_steps() == 1 and multirate.mp_steps() == 1

    # Switch 2 alone: N_pbl=2, N_mp=1 clean zero-ripple default; Switches 1 & 3 stay OFF.
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_MULTIRATE_PHYSICS", "1")
    assert ssf.ieva_long_step_enabled() is False
    assert ssf.multirate_physics_enabled() is True
    assert ssf.sparse_radiation_enabled() is False
    assert multirate.pbl_steps() == 2
    assert multirate.mp_steps() == 1
    assert multirate.mp_smooth_enabled() is False
    monkeypatch.setenv("WOOF_MULTIRATE_MP_STEPS", "2")
    monkeypatch.setenv("WOOF_MULTIRATE_MP_SMOOTH", "1")
    assert multirate.mp_steps() == 2
    assert multirate.mp_smooth_enabled() is True

    # Switch 3 alone: Sparse radiation only; Switches 1 & 2 stay OFF.
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_SPARSE_RADIATION", "1")
    assert ssf.ieva_long_step_enabled() is False
    assert ssf.multirate_physics_enabled() is False
    assert ssf.sparse_radiation_enabled() is True

    # Named fast profile composes the long step and multi-rate physics; explicit =0 keeps a member OFF.
    # Sparse radiation is not in it (timed on two 3 km cases it saved nothing); its own switch adds it.
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_STORM_SCALE_FAST", "1")
    assert ssf.ieva_long_step_enabled() is True
    assert ssf.multirate_physics_enabled() is True
    assert ssf.sparse_radiation_enabled() is False
    assert multirate.pbl_steps() == 2
    assert multirate.mp_steps() == 1
    monkeypatch.setenv("WOOF_MULTIRATE_PHYSICS", "0")
    assert ssf.multirate_physics_enabled() is False
    assert ssf.ieva_long_step_enabled() is True
    monkeypatch.setenv("WOOF_SPARSE_RADIATION", "1")
    assert ssf.sparse_radiation_enabled() is True

    # Invalid boolean token is refused.
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_IEVA_LONG_STEP", "turbo")
    with pytest.raises(ValueError, match="use 1/0"):
        ssf.ieva_long_step_enabled()


@pytest.mark.parametrize("env_var,checker", [
    ("WOOF_IEVA_LONG_STEP", ssf.ieva_long_step_enabled),
    ("WOOF_MULTIRATE_PHYSICS", ssf.multirate_physics_enabled),
    ("WOOF_SPARSE_RADIATION", ssf.sparse_radiation_enabled),
    ("WOOF_STORM_SCALE_FAST", ssf.ieva_long_step_enabled),
    ("WOOF_STORM_SCALE_FAST", ssf.multirate_physics_enabled),
])
def test_refused_under_strict_wrf_exact_and_adjoint(monkeypatch, env_var, checker):
    # --numerics strict
    _clear_env(monkeypatch, mode="strict")
    monkeypatch.setenv(env_var, "1")
    with pytest.raises(ValueError, match=f"{env_var}=1 is refused under strict"):
        checker()

    # GPUWM_WRF_EXACT=1
    _clear_env(monkeypatch, mode="fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv(env_var, "1")
    with pytest.raises(ValueError, match=f"{env_var}=1 is refused under strict"):
        checker()

    # Regional adjoint (ad_seams.HANDLER)
    _clear_env(monkeypatch, mode="fast")
    monkeypatch.setattr(ad_seams, "HANDLER", lambda name, fn, a, kw: fn(*a, **kw))
    monkeypatch.setenv(env_var, "1")
    with pytest.raises(ValueError, match=f"{env_var}=1 has no regional adjoint"):
        checker()

    # Launch observer (launch_observer.OBSERVER)
    _clear_env(monkeypatch, mode="fast")
    monkeypatch.setattr(launch_observer, "OBSERVER", object())
    monkeypatch.setenv(env_var, "1")
    with pytest.raises(ValueError, match=f"{env_var}=1 has no regional adjoint"):
        checker()


@pytest.mark.parametrize("env_var", [
    "WOOF_IEVA_LONG_STEP",
    "WOOF_MULTIRATE_PHYSICS",
    "WOOF_SPARSE_RADIATION",
    "WOOF_STORM_SCALE_FAST",
])
def test_refused_on_nests_devices_and_tiles(monkeypatch, env_var):
    _clear_env(monkeypatch, mode="fast")
    monkeypatch.setenv(env_var, "1")

    dom1 = types.SimpleNamespace(grid_id=1, run=types.SimpleNamespace(nested=False), tiles=None)
    dom2 = types.SimpleNamespace(grid_id=2, run=types.SimpleNamespace(nested=True), tiles=None)

    # Nested tree door refusal
    nested_exp = types.SimpleNamespace(
        domains=(dom1, dom2),
        devices=types.SimpleNamespace(enabled=False),
        tiles=types.SimpleNamespace(enabled=False),
    )
    with pytest.raises(ValueError, match=f"{env_var}=1.*refused on nested"):
        ssf.validate_experiment_door(nested_exp)

    # [devices] door refusal (both validate_experiment_door and devices.validate_device_road)
    dev_opts = devices.DeviceOptions(count=2)
    dev_exp = types.SimpleNamespace(
        domains=(dom1,),
        devices=dev_opts,
        tiles=types.SimpleNamespace(enabled=False),
    )
    with pytest.raises(devices.DevicesRefused, match=f"{env_var}=1.*refused on \\[devices\\]"):
        ssf.validate_experiment_door(dev_exp)
    with pytest.raises(devices.DevicesRefused, match=f"{env_var}=1.*refused on \\[devices\\]"):
        devices.validate_device_road(dev_opts)
    with pytest.raises(devices.DevicesRefused, match=f"{env_var}=1.*refused on \\[devices\\]"):
        devices.validate_tree_devices(dev_exp)

    # [tiles] streamed door refusal
    tiles_exp = types.SimpleNamespace(
        domains=(dom1,),
        devices=types.SimpleNamespace(enabled=False),
        tiles=types.SimpleNamespace(enabled=True),
    )
    with pytest.raises(devices.DevicesRefused, match=f"{env_var}=1.*refused on \\[tiles\\]"):
        ssf.validate_experiment_door(tiles_exp)


def test_direct_nested_and_rank_halo_guards(monkeypatch):
    nested_cfg = types.SimpleNamespace(zadvect_implicit=0, nested=True)

    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_IEVA_LONG_STEP", "1")
    with pytest.raises(ValueError, match="WOOF_IEVA_LONG_STEP=1 is refused on nested"):
        ieva.enabled(nested_cfg)

    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_MULTIRATE_PHYSICS", "1")
    monkeypatch.setenv("WOOF_MULTIRATE_MP_STEPS", "2")
    with pytest.raises(ValueError, match="WOOF_MULTIRATE_PHYSICS=1 is refused on nested"):
        multirate.pbl_step_decision(object(), 30.0, 0.0, cfg=nested_cfg)
    with pytest.raises(ValueError, match="WOOF_MULTIRATE_PHYSICS=1 is refused on nested"):
        multirate.mp_step_decision(object(), 30.0, cfg=nested_cfg)

    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_SPARSE_RADIATION", "1")
    ctl = sparse_radiation.SparseRadiationController()
    with pytest.raises(ValueError, match="WOOF_SPARSE_RADIATION=1 is refused on nested"):
        ctl.invoke(object(), atmosphere={}, fields={}, state=object(), cfg=nested_cfg)
    with radiation_columns.rank_halo(object()):
        with pytest.raises(devices.DevicesRefused, match="WOOF_SPARSE_RADIATION=1 is refused on \\[devices\\]"):
            ctl.invoke(object(), atmosphere={}, fields={}, state=object(),
                       cfg=types.SimpleNamespace(nested=False))


@pytest.mark.gpu
@requires_gpu
def test_multirate_pbl_conservation_and_restart_roundtrip(monkeypatch):
    import cupy as cp
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_MULTIRATE_PHYSICS", "1")
    monkeypatch.setenv("WOOF_MULTIRATE_PBL_STEPS", "3")
    monkeypatch.setenv("WOOF_MULTIRATE_PBL_EXTRAP", "ab2")

    cfg = types.SimpleNamespace(
        bl_pbl_physics=5, bldt=0.0,
        ra_lw_physics=4, ra_sw_physics=4, cu_physics=0, shcu_physics=0,
    )
    assert physics_reuses_pbl_composition(cfg) is False

    drv = _DummyDriver()
    dts = [20.0, 22.5, 25.0, 30.0, 35.5, 36.0, 36.0, 33.0, 36.0, 36.0]
    now = 0.0
    calls = 0
    for k, dt in enumerate(dts):
        due, dtbl = multirate.pbl_step_decision(drv, dt, now)
        if due:
            drv.bldt_seconds = dtbl
            calls += 1
            drv.pbl_tendencies.rtheta = cp.full((4, 6, 8), float(calls), dtype=cp.float32)
            multirate.pbl_after_eval(drv, now)
        else:
            multirate.pbl_apply_extrap(drv, now)
        now += dt
        if k == 4:
            meta, arrays = multirate.pbl_checkpoint_payload(drv)
            assert meta is not None and meta["step_idx"] % 3 != 0 and meta["dt_accum"] > 0.0
            stored = {kk[len("longstep/"):]: cp.asnumpy(vv) for kk, vv in arrays.items()}
            drv2 = _DummyDriver()
            multirate.pbl_restore_payload(drv2, meta, stored, lambda a: cp.asarray(a))
            due1, dt1 = multirate.pbl_step_decision(drv, 36.0, now)
            due2, dt2 = multirate.pbl_step_decision(drv2, 36.0, now)
            assert due1 == due2 and dt1 == pytest.approx(dt2)
            break

    drv_c = _DummyDriver()
    cycle_dts = [18.2, 24.4, 31.1, 35.9, 36.0, 34.7, 36.0]
    total_dtbl = 0.0
    t = 0.0
    for dt in cycle_dts:
        due, dtbl = multirate.pbl_step_decision(drv_c, dt, t)
        if due:
            total_dtbl += dtbl
        t += dt
    assert total_dtbl == pytest.approx(sum(cycle_dts), rel=0.0, abs=1e-12)


@pytest.mark.gpu
@requires_gpu
def test_mp2_smooth_exact_conservation_and_restart(monkeypatch):
    import cupy as cp
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_MULTIRATE_PHYSICS", "1")
    monkeypatch.setenv("WOOF_MULTIRATE_MP_STEPS", "2")
    monkeypatch.setenv("WOOF_MULTIRATE_MP_SMOOTH", "1")

    st = _DummyState()
    due1, dt1 = multirate.mp_step_decision(st, 20.0, force_due=False)
    assert due1 is True and dt1 == pytest.approx(20.0)
    assert multirate.mp_should_split_next(st, force_due=False) is False

    due2, dt2 = multirate.mp_step_decision(st, 36.0, force_due=False)
    assert due2 is True and dt2 == pytest.approx(36.0)
    assert multirate.mp_should_split_next(st, force_due=False) is True

    pre = multirate.mp_capture_pre(st)
    thp_before = st.thp.copy()
    d_thp = cp.full_like(st.thp, 1.75)
    d_qv = cp.full_like(st.qv, -0.0004)
    d_qr = cp.full_like(st.qr, 0.0004)
    st.thp += d_thp
    st.qv += d_qv
    st.qr += d_qr
    thp_target = st.thp.copy()
    qv_target = st.qv.copy()
    qr_target = st.qr.copy()

    multirate.mp_split_and_store_half(st, pre)
    assert float(cp.max(cp.abs((st.thp - thp_before) - 0.5 * d_thp))) < 1e-6

    meta, arrays = multirate.mp_checkpoint_payload(st)
    assert meta is not None and meta["has_pending"] is True
    stored = {k[len("longstep/"):]: cp.asnumpy(v) for k, v in arrays.items()}
    st_res = _DummyState()
    for name in ("thp", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"):
        setattr(st_res, name, getattr(st, name).copy())
    multirate.mp_restore_payload(st_res, meta, stored, lambda a: cp.asarray(a))

    due3a, dt3a = multirate.mp_step_decision(st, 36.0, force_due=False)
    due3b, dt3b = multirate.mp_step_decision(st_res, 36.0, force_due=False)
    assert due3a is False and due3b is False and dt3a == 0.0 and dt3b == 0.0
    assert multirate.mp_apply_pending(st) is True
    assert multirate.mp_apply_pending(st_res) is True

    assert float(cp.max(cp.abs(st.thp - thp_target))) < 1e-6
    assert float(cp.max(cp.abs(st.qv - qv_target))) < 1e-7
    assert float(cp.max(cp.abs(st.qr - qr_target))) < 1e-7
    assert float(cp.max(cp.abs(st.thp - st_res.thp))) == 0.0
    assert float(cp.max(cp.abs(st.qv - st_res.qv))) == 0.0
    assert float(cp.max(cp.abs(st.qr - st_res.qr))) == 0.0


@pytest.mark.gpu
@requires_gpu
def test_sparse_radiation_checkpoint_roundtrip(monkeypatch):
    import cupy as cp
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_SPARSE_RADIATION", "1")

    drv = _DummyDriver()
    ctl = sparse_radiation.get_controller(drv)
    ctl.initialized = True
    ctl.call_idx = 7
    ctl.ref_cwp = cp.full((6, 8), 0.12, dtype=cp.float32)
    ctl.ref_iwp = cp.full((6, 8), 0.05, dtype=cp.float32)
    ctl.ref_tsk = cp.full((6, 8), 295.0, dtype=cp.float32)
    ctl.ref_albedo = cp.full((6, 8), 0.18, dtype=cp.float32)
    ctl.ref_coszen = cp.full((6, 8), 0.65, dtype=cp.float32)
    ctl.age_calls = cp.arange(48, dtype=cp.int32).reshape(6, 8) % 5
    ctl.ref_rthratenlw = cp.full((4, 6, 8), -1e-5, dtype=cp.float32)
    ctl.ref_rthratensw = cp.full((4, 6, 8), 2e-5, dtype=cp.float32)
    ctl.ref_swdown = cp.full((6, 8), 500.0, dtype=cp.float32)
    ctl.ref_glw = cp.full((6, 8), 350.0, dtype=cp.float32)
    ctl.ref_gsw = cp.full((6, 8), 410.0, dtype=cp.float32)
    ctl.ref_olr = cp.full((6, 8), 240.0, dtype=cp.float32)
    ctl.ref_boundary_fluxes = {"lwupb": cp.full((6, 8), 420.0, dtype=cp.float32)}
    ctl.ref_spectral = None

    meta, arrays = sparse_radiation.checkpoint_payload(drv)
    assert meta is not None and meta["call_idx"] == 7
    stored = {k[len("longstep/"):]: cp.asnumpy(v) for k, v in arrays.items()}

    drv2 = _DummyDriver()
    sparse_radiation.restore_payload(drv2, meta, stored, lambda a: cp.asarray(a))
    ctl2 = sparse_radiation.get_controller(drv2)
    assert ctl2.initialized is True and ctl2.call_idx == 7
    assert float(cp.max(cp.abs(ctl2.ref_cwp - ctl.ref_cwp))) == 0.0
    assert float(cp.max(cp.abs(ctl2.ref_rthratenlw - ctl.ref_rthratenlw))) == 0.0
    assert int(cp.max(cp.abs(ctl2.age_calls - ctl.age_calls))) == 0
    assert float(cp.max(cp.abs(ctl2.ref_boundary_fluxes["lwupb"] - ctl.ref_boundary_fluxes["lwupb"]))) == 0.0


_FRESH_RESTART_RUNNER = r"""
import json, os, sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
import cupy as cp
import numpy as np
from woof.core.grid import make_base_state, make_vertical_coord
from woof.core.model import execute_experiment
from woof.experiment import DomainConfig, ExperimentConfig, ProjectionConfig, VerticalConfig
from woof.io.restart import restore_tree_restart, write_tree_restart
from woof.verify.cases import wk82
from woof.verify.cases.nest_ideal_common import assemble_idealized_tree

mode = sys.argv[1]
work = Path(sys.argv[2])
ckpt_dir = work / "ckpt"
ckpt_dir.mkdir(parents=True, exist_ok=True)
out_path = work / f"final_{mode}.npz"
start_dt = datetime(2024, 5, 21, 18, 0, 0)

def build_exp_and_model():
    cfg = replace(
        wk82.default_config(),
        nx=24, ny=24, nz=24, dx=3000.0, dy=3000.0,
        dt=15.0, run_seconds=240.0, output_interval_s=240.0,
        mp_physics=8, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2,
        ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rrtmg_legacy",
        radt=1.0, radt_minutes=1.0, bldt=0.0,
        use_adaptive_time_step=True, starting_time_step=20,
        min_time_step=5, max_time_step=24, max_step_increase_pct=10,
        step_to_output_time=True,
    )
    domain = DomainConfig(
        grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1,
        parent_grid_ratio=1, parent_time_step_ratio=1,
        history_interval_s=240.0, run=cfg, time_step=int(cfg.dt),
    )
    # restart_interval_s = 75.0 (5 * configured dt=15 s) lands at step 4 (20 + 22 + 24.2 + 8.8 = 75 s):
    # - PBL (N_pbl=3): step_idx=4 => 4 % 3 == 1 != 0 and dt_accum > 0 (strictly mid-PBL cadence!)
    # - MP  (N_mp=2, mp_smooth=1): step_idx=4 (even due step, not history/refl due) => has_pending=True!
    # - Sparse rad (radt=1 min, rrtmg_legacy): initialized at t=0 and refreshed at t=60 s!
    exp = ExperimentConfig(
        name="longstep_mid_cadence", start_time=start_dt,
        run_seconds=240.0, vertical=VerticalConfig((), 0.0, 1, 0.2),
        projection=ProjectionConfig("lambert", 41.3, -94.5, 35.0, 45.0, -94.5),
        restart_interval_s=75.0, domains=(domain,),
    )
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: wk82.wk82_sounding(z)[0], p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = wk82.build(cfg, coord, base)
    model = assemble_idealized_tree(exp, state)
    return exp, model

exp, model = build_exp_and_model()
ckpt_written = {"path": None}

def on_restart(m, ticks):
    if ckpt_written["path"] is None and m.root.clock.elapsed_seconds > 0.0:
        vt = start_dt + timedelta(seconds=float(m.root.clock.elapsed_seconds))
        paths = write_tree_restart(ckpt_dir, m, vt)
        if isinstance(paths, dict):
            ckpt_written["path"] = str(paths[1])
        elif isinstance(paths, (list, tuple)):
            ckpt_written["path"] = str(paths[0])
        else:
            ckpt_written["path"] = str(paths)

if mode in ("continuous", "default_off"):
    execute_experiment(model, experiment=exp, restart_handler=on_restart, validate_state=True)
    assert ckpt_written["path"] is not None, "restart_handler never wrote a checkpoint"
elif mode == "resumed":
    ckpts = sorted(ckpt_dir.glob("*.npz"))
    assert ckpts, "no checkpoint found"
    restore_tree_restart(ckpts[0], model)
    execute_experiment(model, experiment=exp, validate_state=True)
else:
    raise ValueError(mode)

cp.cuda.Stream.null.synchronize()
st = model.root.state
save = {}
for name in ("u", "v", "w", "ph", "thp", "mup", "p", "qv", "qc", "qr", "qi", "qs", "qg"):
    arr = getattr(st, name, None)
    if arr is not None:
        save[name] = cp.asnumpy(arr)
np.savez(out_path, **save)
print(json.dumps({
    "mode": mode,
    "elapsed": float(st.elapsed_seconds),
    "steps": int(model.root.clock.step_count),
    "ckpt": ckpt_written["path"],
}), flush=True)
del st, model, exp
cp.get_default_memory_pool().free_all_blocks()
cp.get_default_pinned_memory_pool().free_all_blocks()
"""


@pytest.mark.gpu
@requires_gpu
def test_live_gpu_mid_cadence_fresh_process_restart_bitexact(tmp_path):
    """Checkpoint strictly mid-cadence (PBL step_idx%3!=0 AND MP mp_smooth has_pending=True)
    and resume in a fresh Python process: prove 0 differing words vs uninterrupted run."""
    script = tmp_path / "run_mid.py"
    script.write_text(_FRESH_RESTART_RUNNER, encoding="utf-8")
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith(("WOOF_STORM_SCALE_FAST", "WOOF_IEVA_LONG_STEP", "GPUWM_MULTIRATE", "WOOF_SPARSE_RADIATION", "GPUWM_WRF_EXACT", "GPUWM_NUMERICS")):
            env.pop(k, None)
    env.update({
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "OMP_NUM_THREADS": "2",
        "GPUWM_NUMERICS": "fast",
        "WOOF_STORM_SCALE_FAST": "1",
        "WOOF_SPARSE_RADIATION": "1",
        "WOOF_MULTIRATE_PBL_STEPS": "5",
        "WOOF_MULTIRATE_PBL_EXTRAP": "ab2",
        "WOOF_MULTIRATE_MP_STEPS": "2",
        "WOOF_MULTIRATE_MP_SMOOTH": "1",
    })
    r1 = subprocess.run([sys.executable, str(script), "continuous", str(tmp_path)],
                        env=env, capture_output=True, text=True)
    assert r1.returncode == 0, f"continuous failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"
    info1 = json.loads(r1.stdout.strip().splitlines()[-1])
    assert info1["elapsed"] == pytest.approx(240.0)

    # Verify the checkpoint really captured mid-cadence PBL + pending MP + sparse rad!
    from woof.io.restart import read_restart_header
    hdr = read_restart_header(Path(info1["ckpt"]))
    ls = (hdr.get("driver") or {}).get("longstep")
    assert ls is not None, "expected driver.longstep metadata in active checkpoint"
    assert ls["mr_pbl"]["step_idx"] % 5 != 0 and ls["mr_pbl"]["dt_accum"] > 0.0
    assert ls["mr_mp"]["has_pending"] is True
    assert ls["sparse_radiation"]["initialized"] is True

    r2 = subprocess.run([sys.executable, str(script), "resumed", str(tmp_path)],
                        env=env, capture_output=True, text=True)
    assert r2.returncode == 0, f"resumed failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"
    info2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert info2["elapsed"] == pytest.approx(240.0)

    a = np.load(tmp_path / "final_continuous.npz")
    b = np.load(tmp_path / "final_resumed.npz")
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        va = a[k].view(np.uint32)
        vb = b[k].view(np.uint32)
        diff_words = int(np.count_nonzero(va != vb))
        assert diff_words == 0, f"{k}: {diff_words} differing words after mid-cadence restart"


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("num_mode", ["fast", "strict"])
def test_live_gpu_default_off_checkpoint_clean(tmp_path, num_mode):
    """With all switches OFF, default AND strict live GPU checkpoints contain ZERO longstep metadata/arrays."""
    script = tmp_path / "run_off.py"
    script.write_text(_FRESH_RESTART_RUNNER, encoding="utf-8")
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith(("WOOF_STORM_SCALE_FAST", "WOOF_IEVA_LONG_STEP", "GPUWM_MULTIRATE", "WOOF_SPARSE_RADIATION", "GPUWM_WRF_EXACT", "GPUWM_NUMERICS")):
            env.pop(k, None)
    env.update({
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "GPUWM_NUMERICS": num_mode,
    })
    r = subprocess.run([sys.executable, str(script), "default_off", str(tmp_path)],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"default_off ({num_mode}) failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    info = json.loads(r.stdout.strip().splitlines()[-1])
    from woof.io.restart import read_restart_header
    ckpt = Path(info["ckpt"])
    hdr = read_restart_header(ckpt)
    assert "longstep" not in (hdr.get("driver") or {})
    with np.load(ckpt) as z:
        assert not any(k.startswith("longstep/") for k in z.files)
