"""Regression and contract tests of the 4dvar engine.

Covers:
  1. Recipe validation and SHA-256 lock check (RRFS and HRRR recipes)
  2. obs_norm scale_* key lookup (guards against the old silent fallback to 1.0)
  3. P_diag preconditioning persists past iteration 1 in the L-BFGS solver (block scaling kept)
  4. +0m u10/v10/t2m/q2 diagnostic writer (interior updated, boundary untouched, no shock at v==0)
  5. RRFS and HRRR routing, xtime mismatch refused (rc=3), missing file refused (rc=4)
  6. Warm-chain --restart-from + --da-analysis + --checkpoint-hours command hook and the FP32 environment
  7. Subprocess isolation (the analysis subprocess finishes before the standalone WOOF-HEX-A forecast)
  8. Scale-selective >200 km synoptic anchor (domain-mean latitude, MPAS gas constants 461.6/287.0)
"""
from __future__ import annotations

import datetime as dt
import importlib
import os
import json
import sys
import types
from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from woof_rda.config import load_and_validate_config, resolve_config_path, verify_config_sha256
from woof_rda.configs import CONFIGS_DIR
from woof_rda.engines.fourdvar import obs_norm as ON
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import InsufficientVramError, MissingDataError, RefusedInputError


def _make_numpy_cupy_shim():
    """Minimal NumPy-backed CuPy shim so real lbfgs_solver and diagnostic writer execute on CPU in pytest."""

    class _FakeArray(np.ndarray):
        def get(self, out=None):
            if out is not None:
                out[...] = np.asarray(self)
                return out
            return np.asarray(self)

        def copy(self, order="C"):
            return np.ndarray.copy(self, order=order).view(_FakeArray)

    def _wrap(arr):
        return np.asarray(arr).view(_FakeArray)

    fake_cp = types.ModuleType("cupy")
    fake_cp.ndarray = _FakeArray
    fake_cp.float32 = np.float32
    fake_cp.float64 = np.float64
    fake_cp.int32 = np.int32
    fake_cp.zeros = lambda shape, dtype=np.float32: _wrap(np.zeros(shape, dtype=dtype))
    fake_cp.ones = lambda shape, dtype=np.float32: _wrap(np.ones(shape, dtype=dtype))
    fake_cp.full = lambda shape, val, dtype=np.float32: _wrap(np.full(shape, val, dtype=dtype))
    fake_cp.asarray = lambda a, dtype=None: _wrap(np.asarray(a, dtype=dtype))
    fake_cp.asnumpy = lambda a: np.asarray(a)
    fake_cp.concatenate = lambda seq, axis=0: _wrap(np.concatenate([np.asarray(x) for x in seq], axis=axis))
    fake_cp.clip = lambda a, lo, hi: _wrap(np.clip(np.asarray(a), lo, hi))
    fake_cp.abs = lambda a: _wrap(np.abs(np.asarray(a)))
    fake_cp.sqrt = lambda a: _wrap(np.sqrt(np.asarray(a)))
    fake_cp.mean = lambda a, *args, **kw: _wrap(np.mean(np.asarray(a), *args, **kw))
    fake_cp.sum = lambda a, *args, **kw: _wrap(np.sum(np.asarray(a), *args, **kw))
    fake_cp.dot = lambda a, b: _wrap(np.dot(np.asarray(a), np.asarray(b)))
    fake_cp.percentile = lambda a, q: _wrap(np.percentile(np.asarray(a), q))
    fake_cp.partition = lambda a, k: _wrap(np.partition(np.asarray(a), k))
    fake_cp.linalg = types.SimpleNamespace(norm=lambda a: _wrap(np.linalg.norm(np.asarray(a))))
    fake_cp.cuda = types.SimpleNamespace(
        Stream=types.SimpleNamespace(null=types.SimpleNamespace(synchronize=lambda: None)),
        alloc_pinned_memory=lambda nbytes: bytearray(nbytes),
    )
    fake_cp.ascontiguousarray = lambda a: _wrap(np.ascontiguousarray(a))
    fake_cp.get_default_memory_pool = lambda: types.SimpleNamespace(free_all_blocks=lambda: None)
    return fake_cp, _wrap


# 1. Config validation & SHA-256 lock tests
@pytest.mark.parametrize("init_src", ["rrfs", "hrrr"])
def test_fourdvar_builtin_configs_locked_and_valid(init_src):
    cfg, path, digest = load_and_validate_config("4dvar", background=init_src, verify_lock=True)
    assert path.name == f"4dvar_{init_src}_2026-12-07.yaml"
    assert len(digest) == 64
    assert cfg["background"] == init_src
    assert cfg["inner_window_omitted_physics"] == []
    assert cfg["observations"]["include_mrms"] is False
    assert cfg["model"]["update_surface_diagnostics"] is True
    assert cfg["model"]["precision"] == "f32"
    assert cfg["model"]["grad_precision"] == "f32"


def test_fourdvar_config_sha256_mismatch_refused_rc3():
    p = CONFIGS_DIR / "4dvar_rrfs_2026-12-07.yaml"
    with pytest.raises(RefusedInputError) as exc:
        verify_config_sha256(p, expected_sha256="0" * 64)
    assert exc.value.exit_code == 3
    assert "SHA-256 MISMATCH" in str(exc.value)


def test_fourdvar_config_rejects_mrms_or_fp64_rc3(tmp_path):
    base = yaml.safe_load((CONFIGS_DIR / "4dvar_rrfs_2026-12-07.yaml").read_text(encoding="utf-8"))
    bad_mrms = json.loads(json.dumps(base))
    bad_mrms["observations"]["include_mrms"] = True
    p1 = tmp_path / "bad_mrms.yaml"
    p1.write_text(yaml.safe_dump(bad_mrms), encoding="utf-8")
    with pytest.raises(RefusedInputError) as e1:
        load_and_validate_config("4dvar", background="rrfs", config_arg=p1, verify_lock=False)
    assert e1.value.exit_code == 3

    bad_f64 = json.loads(json.dumps(base))
    bad_f64["model"]["precision"] = "f64"
    p2 = tmp_path / "bad_f64.yaml"
    p2.write_text(yaml.safe_dump(bad_f64), encoding="utf-8")
    with pytest.raises(RefusedInputError) as e2:
        load_and_validate_config("4dvar", background="rrfs", config_arg=p2, verify_lock=False)
    assert e2.value.exit_code == 3


# 2. obs_norm scale_* key lookup (guards against the old lookup defect)
def test_obs_norm_scale_keys_and_legacy_fallback():
    z_slot = types.SimpleNamespace(n_echo=700_000, n_clear=160_000)
    vr_slot = types.SimpleNamespace(interp=types.SimpleNamespace(nObs=700_000))
    nf = ON.compute_obs_count_norm_factors([z_slot], [vr_slot], clamp_min=0.05, clamp_max=4.0)
    assert nf["scale_z"] == pytest.approx(2.0, abs=1e-4)
    assert nf["scale_clear"] == pytest.approx(0.25, abs=1e-4)
    assert nf["scale_vr"] == pytest.approx(2.0, abs=1e-4)

    # The scale_* lookup wins over the default 1.0 (the old defect)
    sc = ON.resolve_obs_norm_scales(nf)
    assert sc == {"scale_z": 2.0, "scale_clear": 0.25, "scale_vr": 2.0}

    # Legacy norm_* fallback still works when scale_* absent
    sc_leg = ON.resolve_obs_norm_scales({"norm_z": 0.75, "norm_clear": 0.5, "norm_vr": 1.25})
    assert sc_leg == {"scale_z": 0.75, "scale_clear": 0.5, "scale_vr": 1.25}


def test_lbfgs_solver_obs_norm_scale_lookup_and_pdiag_persistence():
    """Executes the real lbfgs_solver.run_preconditioned_lbfgs_window on CPU via numpy CuPy shim:
    1) Verifies obs_norm={'scale_z': 0.5, 'scale_clear': 0.25, 'scale_vr': 2.0} scales eff_weights.
    2) Verifies P_diag preconditioning persists across iter >= 2 on a badly-conditioned 2-block problem.
    """
    fake_cp, wrap = _make_numpy_cupy_shim()

    # 2 blocks with very different curvatures: block 0 as under many reports, block 1 with the background term alone (1; no
    # block of the real cost has less)
    n0, n1 = 16, 16
    target = np.concatenate([np.full(n0, 0.4, dtype=np.float32), np.full(n1, -0.5, dtype=np.float32)])
    curv = np.concatenate([np.full(n0, 1.0e4, dtype=np.float32), np.full(n1, 1.0, dtype=np.float32)])

    class _DummyXform:
        total_size = n0 + n1
        block_slices = [(0, n0), (n0, n0 + n1)]
        block_scale_rel = (1.0, 1.0)
        cfg = types.SimpleNamespace(jb_weight=0.0)
        base = types.SimpleNamespace(echo_kinds=types.SimpleNamespace(at=lambda step, n_steps: {}))

        def forward(self, v_vec):
            return {"v": v_vec.copy()}, {}

        def adjoint(self, xbar0, cache):
            return xbar0["v"]

    class _DummyModel:
        inner_window_differentiated_physics = ["test_physics"]
        inner_window_omitted_physics = []
        metrics = {"wengert_hits": 0, "host_snap_spills": 0, "peak_vram_gib": 0.0}
        prof = {}

        def forward_trajectory(self, x0_pad, n_steps, on_step=None, store_for_adjoint=True):
            if on_step is not None:
                on_step(1, x0_pad)
            return {"endpoint": {"v": x0_pad["v"].copy()}, "pre_snaps": [1] if store_for_adjoint else []}

        def adjoint_trajectory(self, traj, cot_by_step):
            return {"v": cot_by_step[1]["v"]}

    def _fake_eval_rad(model, st_pad, **kw):
        v = np.asarray(st_pad["v"], dtype=np.float64)
        diff = v - target.astype(np.float64)
        jo = 0.5 * float(np.sum(curv * diff * diff))
        grad = (curv * diff).astype(np.float32)
        return {"Jo_nexrad_z": jo, "Jo_nexrad_clear": 0.0, "Jo_nexrad_vr": 0.0, "Jo_nexrad_rh": 0.0}, {"v": wrap(grad)}

    def _fake_eval_ext(*a, **kw):
        return {"Jo_upper_uv": 0.0, "Jo_upper_tq": 0.0, "Jo_dense_sfc": 0.0, "Jo_abi_wv": 0.0, "Jo_glm": 0.0}

    fake_obs_b = types.ModuleType("woof_rda.engines.fourdvar.obs_and_b_gpu")
    fake_obs_b.eval_prog_state_obs_and_cotangent = _fake_eval_rad
    fake_all7 = types.ModuleType("woof_rda.engines.fourdvar.all7_obs_operators_gpu")
    fake_all7.eval_all7_extra_obs_and_cotangent = _fake_eval_ext
    fake_inner_obs = types.ModuleType("woof_rda.engines.fourdvar.inner_physics_control_and_obs")
    fake_inner_obs.eval_all7_inner_physics_extra_obs = _fake_eval_ext

    # Ensure clean import of lbfgs_solver and its step limits with shim
    real_limits = sys.modules.pop("woof_rda.engines.fourdvar.step_limits", None)
    sys.modules.pop("woof_rda.engines.fourdvar.lbfgs_solver", None)
    with mock.patch.dict(
        sys.modules,
        {
            "cupy": fake_cp,
            "woof_rda.engines.fourdvar.obs_and_b_gpu": fake_obs_b,
            "woof_rda.engines.fourdvar.all7_obs_operators_gpu": fake_all7,
            "woof_rda.engines.fourdvar.inner_physics_control_and_obs": fake_inner_obs,
        },
    ):
        lbfgs_solver = importlib.import_module("woof_rda.engines.fourdvar.lbfgs_solver")
        obs_norm_in = {"scale_z": 0.5, "scale_clear": 0.25, "scale_vr": 2.0}
        ep, v_opt, summary, ep_bg = lbfgs_solver.run_preconditioned_lbfgs_window(
            _DummyModel(),
            _DummyXform(),
            {1: {"z": "dummy"}},
            n_steps=1,
            max_iters=6,
            w_z=0.70,
            w_clear=32.0,
            w_vr=1.60,
            obs_norm=obs_norm_in,
            init_step_scale=0.15,
            max_step_rms=1.0,
            tag="unit_test_fourdvar",
        )
    sys.modules.pop("woof_rda.engines.fourdvar.lbfgs_solver", None)
    sys.modules.pop("woof_rda.engines.fourdvar.step_limits", None)
    if real_limits is not None:
        sys.modules["woof_rda.engines.fourdvar.step_limits"] = real_limits

    # scale_* keys multiplied eff_weights.
    assert summary["eff_weights"]["w_z"] == pytest.approx(0.35, abs=1e-4)
    assert summary["eff_weights"]["w_clear"] == pytest.approx(8.0, abs=1e-4)
    assert summary["eff_weights"]["w_vr"] == pytest.approx(3.2, abs=1e-4)

    # P_diag persisted across multiple iters so both ill-conditioned blocks converged.
    v_np = np.asarray(v_opt)
    assert summary["iters_completed"] >= 3
    assert summary["J_reduction_pct"] > 80.0
    assert np.mean(np.abs(v_np[:n0] - 0.4)) < 0.15
    assert np.mean(np.abs(v_np[n0:] - (-0.5))) < 0.15


# 3. +0m u10/v10/t2m/q2 diagnostic writer fix test
def test_fourdvar_plus0m_u10_v10_diagnostic_writer_and_zero_shock(tmp_path):
    """Tests the real InnerPhysicsCompiledHrrrv5Model.write_surface_soil_to_nc with +0m u10/v10 fix."""
    fake_cp, wrap = _make_numpy_cupy_shim()
    fake_cupyx = types.ModuleType("cupyx")
    fake_comp = types.ModuleType("woof_rda.engines.fourdvar.compiled_hrrrv5_model")
    for k, v in [("CP", 1004.5), ("CV", 717.5), ("GAMMA", 1.4), ("P0", 1e5), ("PROG_KEYS", ()), ("RCP", 287.0 / 1004.5), ("RD", 287.0), ("RVORD", 461.6 / 287.0), ("RV_OVER_RD_F32", np.float32(461.6 / 287.0))]:
        setattr(fake_comp, k, v)
    fake_fast = types.ModuleType("woof_rda.engines.fourdvar.fast_compiled_hrrrv5_model")
    fake_fast.FastCompiledHrrrv5Model = object
    fake_pbl = types.ModuleType("woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad")
    for name in ("PblSfclayF32Adjoint", "RadiationF32Adjoint", "RucLsmF32Adjoint", "SmoothTempo325F32Twin", "compute_solar_cosz_gpu", "get_ptx_verification_receipts"):
        setattr(fake_pbl, name, object)

    sys.modules.pop("woof_rda.engines.fourdvar.inner_physics_model", None)
    with mock.patch.dict(
        sys.modules,
        {
            "cupy": fake_cp,
            "cupyx": fake_cupyx,
            "woof_rda.engines.fourdvar.compiled_hrrrv5_model": fake_comp,
            "woof_rda.engines.fourdvar.fast_compiled_hrrrv5_model": fake_fast,
            "woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad": fake_pbl,
        },
    ):
        inner_mod = importlib.import_module("woof_rda.engines.fourdvar.inner_physics_model")
        write_fn = inner_mod.InnerPhysicsCompiledHrrrv5Model.write_surface_soil_to_nc

        nC = 10
        keep_mask = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=np.float32)  # last 3 cells are boundary.
        land_mask = np.ones((nC,), dtype=np.float32)

        def _make_nc(path: Path):
            with nc.Dataset(str(path), "w") as ds:
                ds.createDimension("Time", 1)
                ds.createDimension("nCells", nC)
                ds.createDimension("nSoilLevels", 4)
                for vn, val in (("skintemp", 290.0), ("t2m", 288.0), ("q2", 0.010), ("u10", 3.0), ("v10", -2.0)):
                    v = ds.createVariable(vn, "f4", ("Time", "nCells"))
                    v[0, :] = val
                tslb = ds.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))
                tslb[0, :, :] = 289.0

        class _DummyFPModel:
            n_cells = nC
            landmask_d = wrap(land_mask)
            cell_keep_d = wrap(keep_mask)

            def diagnose_surface_2m10m(self, st_pad):
                return st_pad["t2m_d"], st_pad["q2_d"], st_pad["u10_d"], st_pad["v10_d"], {}

        mdl = _DummyFPModel()
        bg_pad = {
            "tskin": wrap(np.full(nC, 290.0, dtype=np.float32)),
            "tsoil": wrap(np.full(nC, 289.0, dtype=np.float32)),
            "t2m_d": wrap(np.full(nC, 288.0, dtype=np.float32)),
            "q2_d": wrap(np.full(nC, 0.010, dtype=np.float32)),
            "u10_d": wrap(np.full(nC, 3.0, dtype=np.float32)),
            "v10_d": wrap(np.full(nC, -2.0, dtype=np.float32)),
        }
        opt_pad = {
            "tskin": wrap(np.full(nC, 291.5, dtype=np.float32)),
            "tsoil": wrap(np.full(nC, 289.8, dtype=np.float32)),
            "t2m_d": wrap(np.full(nC, 289.2, dtype=np.float32)),
            "q2_d": wrap(np.full(nC, 0.011, dtype=np.float32)),
            "u10_d": wrap(np.full(nC, 5.5, dtype=np.float32)),
            "v10_d": wrap(np.full(nC, 0.5, dtype=np.float32)),
        }

        # Case A: Nonzero increment updates interior +0m u10/v10/t2m/q2 and leaves boundary untouched.
        p_inc = tmp_path / "an_inc.nc"
        _make_nc(p_inc)
        stats_inc = write_fn(mdl, p_inc, opt_pad, bg_state_pad=bg_pad, update_diagnostics=True)
        with nc.Dataset(str(p_inc), "r") as ds:
            assert np.allclose(ds["u10"][0, :7], 5.5, atol=1e-5)
            assert np.allclose(ds["v10"][0, :7], 0.5, atol=1e-5)
            assert np.allclose(ds["t2m"][0, :7], 289.2, atol=1e-5)
            assert np.allclose(ds["q2"][0, :7], 0.011, atol=1e-6)
            # Boundary cells (7..9) must remain strictly untouched.
            assert np.allclose(ds["u10"][0, 7:], 3.0, atol=1e-6)
            assert np.allclose(ds["v10"][0, 7:], -2.0, atol=1e-6)
        assert stats_inc["u10_rmse_inc_ms"] == pytest.approx(2.5, abs=1e-4)
        assert stats_inc["v10_rmse_inc_ms"] == pytest.approx(2.5, abs=1e-4)
        assert stats_inc["t2m_rmse_inc_K"] == pytest.approx(1.2, abs=1e-4)

        # Case B: Exact zero-shock when state_pad == bg_state_pad.
        p_zero = tmp_path / "an_zero.nc"
        _make_nc(p_zero)
        stats_zero = write_fn(mdl, p_zero, bg_pad, bg_state_pad=bg_pad, update_diagnostics=True)
        assert stats_zero["u10_rmse_inc_ms"] == 0.0
        assert stats_zero["v10_rmse_inc_ms"] == 0.0
        assert stats_zero["t2m_rmse_inc_K"] == 0.0
        assert stats_zero["skintemp_max_abs_inc_K"] == 0.0

        # Case C: ground colder than -33 C stays as cold as the forecast has it, snow is not lifted over 0 C and shields
        # the soil below it (up to 1.2.11 every cell under 240 K was written as 240 K, untouched ones too).
        def _winter(path, snowc):
            _make_nc(path)
            with nc.Dataset(str(path), "r+") as ds:
                ds["skintemp"][0, :] = [225.0, 225.0, 239.0, 272.65, 272.65, 230.0, 290.0, 226.0, 239.5, 250.0]
                ds["tslb"][0, :, :] = np.linspace(228.0, 262.0, nC)[:, None]
                ds["t2m"][0, :] = 215.0
                if snowc is not None:
                    ds.createVariable("snowc", "f4", ("Time", "nCells"))[0, :] = snowc
            with nc.Dataset(str(path)) as ds:
                return np.asarray(ds["skintemp"][0]), np.asarray(ds["tslb"][0])

        snowc = np.array([1, 0, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
        p_cold = tmp_path / "an_cold_zero.nc"
        skin, soil = _winter(p_cold, snowc)
        write_fn(mdl, p_cold, bg_pad, bg_state_pad=bg_pad, update_diagnostics=True)
        with nc.Dataset(str(p_cold)) as ds:
            np.testing.assert_array_equal(ds["skintemp"][0], skin)
            np.testing.assert_array_equal(ds["tslb"][0], soil)
            np.testing.assert_array_equal(ds["t2m"][0], np.float32(215.0))

        for name, cover in (("an_cold_inc.nc", snowc), ("an_cold_nosnow.nc", None)):
            skin, soil = _winter(tmp_path / name, cover)
            write_fn(mdl, tmp_path / name, opt_pad, bg_state_pad=bg_pad, update_diagnostics=True)
            want = np.where(keep_mask > 0.5, 1.5, 0.0)
            if cover is not None:
                want[3] = 0.5                       # -0.5 C under snow: up to 0 C and no further
            with nc.Dataset(str(tmp_path / name)) as ds:
                np.testing.assert_allclose(ds["skintemp"][0] - skin, want, atol=1e-4)
                bare = 1.0 if cover is None else 1.0 - cover
                top = want * bare                   # the top soil level takes the skin's own change
                for level, share in enumerate((1.0, 0.84, 0.48, 0.15)):
                    np.testing.assert_allclose(ds["tslb"][0, :, level] - soil[:, level], share * top, atol=1e-4)
    sys.modules.pop("woof_rda.engines.fourdvar.inner_physics_model", None)


# 4. RRFS vs HRRR init routing + xtime refusal + missing data refusal
def _make_dummy_mesh_receipt(tmp_path: Path, xtime_str: str = "2026-12-06_18:45:00", smallest_edge_m: float = 3160.0):
    grid = tmp_path / "g.nc"; grid.write_bytes(b"g")
    stat = tmp_path / "s.nc"; stat.write_bytes(b"s")
    lbc = tmp_path / "lbc"; lbc.mkdir(); (lbc / "lbc.2026-12-06_18.00.00.nc").write_bytes(b"l")
    init_nc = tmp_path / "init.nc"
    bg_beg = tmp_path / "history.2026-12-06_18.45.00.nc"
    bg_end = tmp_path / "history.2026-12-06_19.00.00.nc"
    for p, xt in ((init_nc, "2026-12-06_18:00:00"), (bg_beg, xtime_str), (bg_end, "2026-12-06_19:00:00")):
        with nc.Dataset(str(p), "w") as ds:
            ds.createDimension("Time", 1)
            ds.createDimension("StrLen", 64)
            v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            v[0, :] = np.array(list(xt.ljust(64)), dtype="S1")
            ds.createDimension("nEdges", 2)
            ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = [smallest_edge_m, 12000.0]
    rec = tmp_path / "mesh_receipt.json"
    rec.write_text(json.dumps({
        "mesh_row": "q3.test", "nCells": 1000, "grid_nc": str(grid), "static_nc": str(stat),
        "init_nc": str(init_nc), "lbc_dir": str(lbc),
    }), encoding="utf-8")
    return rec, bg_beg, bg_end


@pytest.mark.parametrize("init_src", ["rrfs", "hrrr"])
def test_rrfs_vs_hrrr_init_routing_and_config_selection(tmp_path, init_src):
    rec, bg_beg, bg_end = _make_dummy_mesh_receipt(tmp_path)
    t0 = dt.datetime(2026, 12, 6, 19, 0, tzinfo=dt.timezone.utc)
    cfg_p = resolve_config_path("4dvar", background=init_src)
    assert cfg_p.name == f"4dvar_{init_src}_2026-12-07.yaml"
    rt = R.resolve_init_routing(
        background=init_src, mesh_receipt_path=rec, t0_dt=t0, window_minutes=15, bg_beg_nc=bg_beg, bg_end_nc=bg_end
    )
    assert rt["background"] == init_src
    assert rt["lbc_source"] == init_src
    assert rt["label_prefix"] == f"woof_rda_4dvar_{init_src}"


def test_init_routing_xtime_mismatch_rc3_and_missing_rc4(tmp_path):
    rec, bg_beg, bg_end = _make_dummy_mesh_receipt(tmp_path, xtime_str="2026-12-06_17:00:00")
    t0 = dt.datetime(2026, 12, 6, 19, 0, tzinfo=dt.timezone.utc)
    with pytest.raises(RefusedInputError) as e_xt:
        R.resolve_init_routing(
            background="rrfs", mesh_receipt_path=rec, t0_dt=t0, window_minutes=15, bg_beg_nc=bg_beg, bg_end_nc=bg_end
        )
    assert e_xt.value.exit_code == 3
    assert "XTIME MISMATCH" in str(e_xt.value)

    with pytest.raises(MissingDataError) as e_miss:
        R.resolve_init_routing(background="rrfs", mesh_receipt_path=tmp_path / "no_such.json", t0_dt=t0)
    assert e_miss.value.exit_code == 4


# 5. Warm-chain --restart-from + --da-analysis hook & Blackwell FP32 env
def test_warm_chain_forecast_cmd_and_blackwell_fp32_env(tmp_path):
    cmd = R.build_gpuwm_hex_forecast_cmd(
        mesh_row="q3.test",
        grid_nc=tmp_path / "g.nc",
        static_nc=tmp_path / "s.nc",
        init_nc=tmp_path / "init.nc",
        lbc_dir=tmp_path / "lbc",
        start_time_mpas="2026-12-06_19:00:00",
        hours=3.0,
        out_dir=tmp_path / "fc",
        scratch_dir=tmp_path / "sc",
        restart_from=tmp_path / "prev_ckpt.pkl",
        da_analysis=tmp_path / "an_1900.nc",
        checkpoint_hours=0.25,
    )
    assert "--restart-from" in cmd and str(tmp_path / "prev_ckpt.pkl") in cmd
    assert "--da-analysis" in cmd and str(tmp_path / "an_1900.nc") in cmd
    assert "--checkpoint-hours" in cmd
    assert "--radiation-seconds" in cmd and "180" in cmd

    env = R.fp32_forecast_env(0)
    assert env["WOOF_SATMEDMF_FAST_FLOAT"] == "1"
    assert env["WOOF_SATMEDMF_SCALAR_PROMOTE"] == "1"
    assert env["WOOF_SAS_FAST_FLOAT"] == "1"
    assert env["WOOF_HEX_NUMERICS"] == "fast"


# 6. Subprocess isolation contract (DA subprocess completes before forecast starts)
def test_fourdvar_subprocess_isolation_and_warm_chain_dispatch(tmp_path):
    rec, bg_beg, bg_end = _make_dummy_mesh_receipt(tmp_path)
    obs_dir = tmp_path / "obs"; obs_dir.mkdir()
    ckpt = tmp_path / "prev_restart.pkl"; ckpt.write_bytes(b"ckpt")
    out_dir = tmp_path / "run_out"
    t0 = dt.datetime(2026, 12, 6, 19, 0, tzinfo=dt.timezone.utc)

    call_order = []

    def fake_subproc_run(cmd, **kw):
        call_order.append(("da_subprocess", cmd))
        assert "--phase" in cmd and "da" in cmd
        an_p = out_dir / "an_1900.nc"
        an_p.write_bytes(b"analysis")
        da_rec = {
            "background": "rrfs", "lbc_source": "rrfs", "gpu_id": 0, "warm_start": True,
            "dt_s": 25.0, "n_steps": 36, "n_acoustic_sub_steps": 4, "smooth_switches": True,
            "write_mode": "direct", "update_surface_diagnostics": True,
            "inner_window_differentiated_physics": ["MPAS-A", "Smooth TEMPO", "PBL", "LSM", "Rad"],
            "inner_window_omitted_physics": [],
            "inner_vs_forecast_physics_note": "Smooth TEMPO inner; unmodified hrrrv5 outer",
            "ptx_verification": {"fp64_ops": 0}, "wengert_hits": 0, "host_snap_spills": 0,
            "stage_times_s": {"obs_load_s": 3.0, "stage1_synoptic_s": 0.0, "stage2_storm_s": 370.0},
            "da_total_wall_s": 373.0,
            "stage1_summary": None,
            "stage2_summary": {"degraded": False, "J_reduction_pct": 63.0},
            "incremental_writeback_stats": {"u10_rmse_inc_ms": 1.2, "v10_rmse_inc_ms": 1.1},
            "out_an_nc": str(an_p),
            "lbc_dir": str(tmp_path / "lbc"),
        }
        (out_dir / "da_receipt.json").write_text(json.dumps(da_rec), encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    def fake_fc(**kw):
        call_order.append(("forecast", kw))
        assert kw["restart_from"] == ckpt
        assert kw["da_analysis"] == out_dir / "an_1900.nc"
        return 255.0

    class _NoopMon:
        def __init__(self, *a, **kw): pass
        def start(self, *a, **kw): pass
        def stop(self): return {"overall_peak_gib": 64.5}

    with mock.patch.object(R, "check_fourdvar_vram_upfront", return_value=95.0), \
         mock.patch.object(R, "NvidiaSmiPeakMonitor", _NoopMon), \
         mock.patch.object(R.subprocess, "run", side_effect=fake_subproc_run), \
         mock.patch.object(R, "run_gpuwm_hex_forecast", side_effect=fake_fc):
        receipt = R.run_full_cycle(
            background="rrfs",
            config_path=None,
            mesh_receipt_path=rec,
            obs_win_dir=obs_dir,
            t0_dt=t0,
            gpu_id=0,
            out_dir=out_dir,
            bg_beg_nc=bg_beg,
            bg_end_nc=bg_end,
            restart_from=ckpt,
            warm_start=True,
        )

    assert [c[0] for c in call_order] == ["da_subprocess", "forecast"]
    assert receipt["da_process_exited_before_forecast"] is True
    assert receipt["mrms_files_opened"] == []
    assert receipt["Jo_mrms_z"] == 0.0
    assert receipt["update_surface_diagnostics"] is True
    assert receipt["warm_chain_restart_from"] == str(ckpt)


def _cycle_at_steps(tmp_path, smallest_edge_m, unstable_at):
    """One cycle with a stand-in analysis that is unstable at the steps in unstable_at. Returns the receipt, the steps
    the analysis was run at and the step of the forecast."""
    import yaml
    rec, bg_beg, bg_end = _make_dummy_mesh_receipt(tmp_path, smallest_edge_m=smallest_edge_m)
    obs_dir = tmp_path / "obs"; obs_dir.mkdir()
    out_dir = tmp_path / "run_out"
    ran, forecast = [], []

    def analysis(cmd, **kw):
        step = yaml.safe_load(Path(cmd[cmd.index("--config") + 1]).read_text(encoding="utf-8"))["model"]["dt_s"]
        ran.append(step)
        if step in unstable_at:
            return types.SimpleNamespace(returncode=6)
        (out_dir / "da_receipt.json").write_text(json.dumps({
            "dt_s": step, "n_steps": round(900 / step), "n_acoustic_sub_steps": 4, "smooth_switches": True,
            "write_mode": "direct", "update_surface_diagnostics": True, "inner_window_differentiated_physics": [],
            "inner_window_omitted_physics": [], "inner_vs_forecast_physics_note": "", "ptx_verification": {},
            "wengert_hits": 0, "host_snap_spills": 0,
            "stage_times_s": {"obs_load_s": 1.0, "stage1_synoptic_s": 1.0, "stage2_storm_s": 1.0},
            "stage1_summary": None, "stage2_summary": {"degraded": False}, "incremental_writeback_stats": {},
            "out_an_nc": str(out_dir / "an_1900.nc"), "lbc_dir": str(tmp_path / "lbc"),
        }), encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    class _NoopMon:
        def __init__(self, *a, **kw): pass
        def start(self, *a, **kw): pass
        def stop(self): return {"overall_peak_gib": 1.0}

    with mock.patch.object(R, "check_fourdvar_vram_upfront", return_value=29.0), \
         mock.patch.object(R, "NvidiaSmiPeakMonitor", _NoopMon), \
         mock.patch.object(R.subprocess, "run", side_effect=analysis), \
         mock.patch.object(R, "run_gpuwm_hex_forecast", side_effect=lambda **kw: forecast.append(kw["dt_s"]) or 1.0):
        receipt = R.run_full_cycle(
            background="hrrr", config_path=None, mesh_receipt_path=rec, obs_win_dir=obs_dir,
            t0_dt=dt.datetime(2026, 12, 6, 19, 0, tzinfo=dt.timezone.utc), gpu_id=0, out_dir=out_dir,
            bg_beg_nc=bg_beg, bg_end_nc=bg_end,
        )
    return receipt, ran, forecast


# 21 Dec 2026: a mesh with a 22.0 s limit ran its window at the recipe's 25 s, blew up and lost the analysis
def test_the_cycle_runs_at_a_step_the_mesh_admits(tmp_path):
    receipt, ran, forecast = _cycle_at_steps(tmp_path, 2370.89, unstable_at=())
    assert ran == [20.0] and forecast == [20]
    assert receipt["dt_s"] == 20.0 and receipt["recipe_dt_s"] == 25.0
    assert receipt["mesh_dt_limit_s"] == pytest.approx(22.0, abs=0.01) and receipt["unstable_steps_s"] == []


def test_an_unstable_window_costs_a_rerun_not_the_analysis(tmp_path, capsys):
    receipt, ran, _ = _cycle_at_steps(tmp_path, 3160.0, unstable_at=(25.0,))
    assert ran == [25.0, 20.0] and receipt["dt_s"] == 20.0 and receipt["unstable_steps_s"] == [25.0]
    assert "unstable at a 25 s step; running it again at 20 s" in capsys.readouterr().out


def _sized_receipt(tmp_path, n_cells, n_levels=59):
    p = tmp_path / f"mesh_receipt_{n_cells}.json"
    p.write_text(json.dumps({"schema": "woof-rda-mesh-receipt/1", "nCells": n_cells, "nVertLevels": n_levels}),
                 encoding="utf-8")
    return p


def _card(free_gib, total_gib=31.84):
    return [{"index": 0, "name": "TestGPU", "total_gib": total_gib, "free_gib": free_gib, "compute_cap": "12.0"}]


# 1.2.5: the 4dvar gate sizes the card's need from the mesh, not a fixed 80 GiB (the tape spills to host memory)
@mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "WOOF_RDA_CARDS": "0"})   # the card list below is made up
def test_fourdvar_vram_gate_admits_a_32gb_card_for_a_mesh_it_holds(tmp_path):
    # the builtin recipe still says min_vram_gib: 80; it is no longer a floor
    cfg, _, _ = load_and_validate_config("4dvar", background="rrfs", verify_lock=True)
    assert cfg["hardware_gates"]["min_vram_gib"] == 80.0
    with mock.patch.object(R, "query_nvidia_gpus", return_value=_card(31.36)):
        budget = R.check_fourdvar_vram_upfront(
            0, cfg, mesh_receipt_path=_sized_receipt(tmp_path, 125_667), max_vram_gib=29.0
        )
    assert budget == 29.0


@mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "WOOF_RDA_CARDS": "0"})   # the card list below is made up
def test_fourdvar_vram_gate_budget_without_max_vram_gib(tmp_path):
    cfg, _, _ = load_and_validate_config("4dvar", background="rrfs", verify_lock=True)
    rec = _sized_receipt(tmp_path, 125_667)
    with mock.patch.object(R, "query_nvidia_gpus", return_value=_card(31.36)):
        assert R.check_fourdvar_vram_upfront(0, cfg, mesh_receipt_path=rec) == pytest.approx(30.36)
    # a 96 GB card keeps the analysis's long-standing 88 GiB default
    with mock.patch.object(R, "query_nvidia_gpus", return_value=_card(94.5, 95.6)):
        assert R.check_fourdvar_vram_upfront(0, cfg, mesh_receipt_path=rec) == 88.0


@mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "WOOF_RDA_CARDS": "0"})   # the card list below is made up
def test_fourdvar_vram_gate_refuses_a_mesh_the_card_cannot_hold_rc5(tmp_path):
    cfg, _, _ = load_and_validate_config("4dvar", background="rrfs", verify_lock=True)
    with mock.patch.object(R, "query_nvidia_gpus", return_value=_card(31.36)):
        with pytest.raises(InsufficientVramError) as exc:
            R.check_fourdvar_vram_upfront(0, cfg, mesh_receipt_path=_sized_receipt(tmp_path, 2_000_000))
    assert exc.value.exit_code == 5
    assert "2,000,000 cells x 59 levels" in str(exc.value) and "at most" in str(exc.value)
    with mock.patch.object(R, "query_nvidia_gpus", return_value=_card(31.36)):
        with pytest.raises(InsufficientVramError) as exc_cap:
            R.check_fourdvar_vram_upfront(
                0, cfg, mesh_receipt_path=_sized_receipt(tmp_path, 125_667), max_vram_gib=4.0
            )
    assert exc_cap.value.exit_code == 5 and "below" in str(exc_cap.value)


@mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "WOOF_RDA_CARDS": "0"})   # the card list below is made up
def test_fourdvar_vram_gate_refuses_a_budget_larger_than_the_card_rc5(tmp_path):
    # --max-vram-gib 92 on a 32 GB card: the tape would never spill and the card would run out
    cfg, _, _ = load_and_validate_config("4dvar", background="rrfs", verify_lock=True)
    with mock.patch.object(R, "query_nvidia_gpus", return_value=_card(31.36)):
        with pytest.raises(InsufficientVramError) as exc:
            R.check_fourdvar_vram_upfront(
                0, cfg, mesh_receipt_path=_sized_receipt(tmp_path, 125_667), max_vram_gib=92.0
            )
    assert exc.value.exit_code == 5 and "never spill" in str(exc.value)


def test_fourdvar_vram_need_scales_with_cells_and_levels():
    from woof_rda import vram_need as VN
    assert VN.need_gib(200_000) > VN.need_gib(100_000) > VN.need_gib(0) == VN.FIXED_GIB + VN.stack_gib()
    assert VN.need_gib(100_000, 118) - VN.FIXED_GIB == pytest.approx(2.0 * (VN.need_gib(100_000, 59) - VN.FIXED_GIB))
    n = VN.max_cells(31.36)
    assert VN.need_gib(n) <= 31.36 - VN.CARD_MARGIN_GIB + 1e-6 < VN.need_gib(n + 1000)
    hw = {"vram_need_base_gib": 1.0, "vram_need_gib_per_100k_cells": 2.0}
    assert VN.need_gib(100_000, 59, hw) == pytest.approx(3.0)


def test_fourdvar_vram_need_takes_the_kernel_stack_from_the_card():
    import math
    # the driver reserves the reverse's stack for every thread of the card: 4.9 GiB on 170 SMs, 2.0 on 70
    from woof_rda import vram_need as VN
    big, small = VN.threads_of(21760, "12.0"), VN.threads_of(8960, "12.0")
    assert (big, small) == (170 * 1536, 70 * 1536)
    assert VN.threads_of(6912, "8.0") == 108 * 1536 and VN.threads_of(4352, "7.5") == 68 * 1024
    assert VN.threads_of(0, "12.0") is None and VN.threads_of(100, "?") is None and VN.threads_of(2560, "6.1") is None
    assert VN.need_gib(40_000, threads=big) - VN.need_gib(40_000, threads=small) == pytest.approx(
        100 * 1536 * VN.STACK_FRAME_BYTES / 1024 ** 3)
    assert VN.need_gib(40_000) >= VN.need_gib(40_000, threads=big)      # a card that does not say is taken as the largest
    need = VN.need_gib(40_000, threads=small)
    refusal = VN.admit(15.5, 40_000, max_vram_gib=need - 0.2, threads=small)[0]
    assert f"{math.ceil(need * 10) / 10:.1f} GiB" in refusal and VN.admit(15.5, 40_000, max_vram_gib=need + 0.01, threads=small)[0] is None
    assert VN.card_threads(None, "12.0") is None


def test_run_full_cycle_hands_the_gate_budget_to_the_analysis(tmp_path):
    # the budget the gate admitted (29 GiB on a 32 GB card) must reach the analysis subprocess, or it budgets 88
    rec, bg_beg, bg_end = _make_dummy_mesh_receipt(tmp_path)
    obs_dir = tmp_path / "obs"; obs_dir.mkdir()
    ckpt = tmp_path / "prev_restart.pkl"; ckpt.write_bytes(b"ckpt")
    out_dir = tmp_path / "run_out"
    t0 = dt.datetime(2026, 12, 6, 19, 0, tzinfo=dt.timezone.utc)
    seen = {}

    def fake_subproc_run(cmd, **kw):
        seen["cmd"] = list(cmd)
        return types.SimpleNamespace(returncode=7)

    class _NoopMon:
        def __init__(self, *a, **kw): pass
        def start(self, *a, **kw): pass
        def stop(self): return {"overall_peak_gib": 0.0}

    with mock.patch.object(R, "check_fourdvar_vram_upfront", return_value=29.0), \
         mock.patch.object(R, "NvidiaSmiPeakMonitor", _NoopMon), \
         mock.patch.object(R.subprocess, "run", side_effect=fake_subproc_run):
        with pytest.raises(Exception):
            R.run_full_cycle(
                background="rrfs", config_path=None, mesh_receipt_path=rec, obs_win_dir=obs_dir, t0_dt=t0,
                gpu_id=0, out_dir=out_dir, bg_beg_nc=bg_beg, bg_end_nc=bg_end, restart_from=ckpt, warm_start=True,
            )
    cmd = seen["cmd"]
    assert "--max-vram-gib" in cmd and cmd[cmd.index("--max-vram-gib") + 1] == "29.0"


@mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "WOOF_RDA_CARDS": "0"})   # the card list below is made up
def test_doctor_4dvar_strict_sizes_the_card_from_the_mesh(tmp_path):
    from woof_rda import doctor as D
    with mock.patch.object(D, "query_nvidia_gpus", return_value=_card(31.36)), \
         mock.patch.object(D, "_check_module", return_value={"available": True, "version": "t"}):
        rep = D.run_doctor(engine="4dvar", gpu_id=0, strict=True)
        assert rep["sku_assessment"]["fourdvar_max_cells_59_levels"] > 125_667
        rep = D.run_doctor(engine="4dvar", gpu_id=0, strict=True, mesh_receipt=_sized_receipt(tmp_path, 125_667))
        assert rep["sku_assessment"]["fourdvar_mesh"]["fits"] is True
        with pytest.raises(InsufficientVramError) as exc:
            D.run_doctor(engine="4dvar", gpu_id=0, strict=True, mesh_receipt=_sized_receipt(tmp_path, 2_000_000))
    assert exc.value.exit_code == 5


def test_scale_selective_synoptic_anchor_eos_and_boundary(tmp_path):
    """Verifies >200 km synoptic anchor preserves boundary cells and exact MPAS EOS (Rv/Rd=461.6/287.0)."""
    nC, nE, nz = 24, 24, 3
    lats = np.radians(np.linspace(40.0, 44.0, nC))
    lons = np.radians(np.linspace(-96.0, -92.0, nC))
    bdy_c = np.zeros(nC, dtype=np.int32)
    bdy_c[-4:] = 1
    bdy_e = np.zeros(nE, dtype=np.int32)
    bdy_e[-4:] = 1

    def _write_state(p: Path, th_val: float, qv_val: float, u_val: float, tsk_val: float):
        with nc.Dataset(str(p), "w") as ds:
            ds.createDimension("Time", 1)
            ds.createDimension("nCells", nC)
            ds.createDimension("nEdges", nE)
            ds.createDimension("nVertLevels", nz)
            ds.createVariable("latCell", "f8", ("nCells",))[:] = lats
            ds.createVariable("lonCell", "f8", ("nCells",))[:] = lons
            ds.createVariable("latEdge", "f8", ("nEdges",))[:] = lats
            ds.createVariable("lonEdge", "f8", ("nEdges",))[:] = lons
            ds.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = bdy_c
            ds.createVariable("bdyMaskEdge", "i4", ("nEdges",))[:] = bdy_e
            ds.createVariable("theta", "f4", ("Time", "nCells", "nVertLevels"))[0] = th_val
            ds.createVariable("qv", "f4", ("Time", "nCells", "nVertLevels"))[0] = qv_val
            ds.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[0] = u_val
            ds.createVariable("rho", "f4", ("Time", "nCells", "nVertLevels"))[0] = 1.15
            ds.createVariable("skintemp", "f4", ("Time", "nCells"))[0] = tsk_val
            ds.createVariable("pressure_base", "f4", ("Time", "nCells", "nVertLevels"))[0] = 95000.0
            ds.createVariable("pressure_p", "f4", ("Time", "nCells", "nVertLevels"))[0] = 0.0
            ds.createVariable("pressure", "f4", ("Time", "nCells", "nVertLevels"))[0] = 95000.0

    p_ref = tmp_path / "ref.nc"
    p_bg = tmp_path / "bg.nc"
    p_hr = tmp_path / "hourly.nc"
    p_out = tmp_path / "anchored.nc"
    _write_state(p_ref, 300.0, 0.010, 5.0, 295.0)
    _write_state(p_bg, 300.0, 0.010, 5.0, 295.0)
    _write_state(p_hr, 304.0, 0.012, 9.0, 299.0)

    info = R.apply_scale_selective_synoptic_anchor(p_ref, p_bg, p_hr, p_out, scale_km=200.0, weight=0.25)
    assert info["applied"] is True
    with nc.Dataset(str(p_out), "r") as ds:
        # Interior shifted by 0.25 * (+4 K) = +1.0 K, boundary untouched.
        assert np.allclose(ds["theta"][0, :-4, :], 301.0, atol=1e-3)
        assert np.allclose(ds["theta"][0, -4:, :], 300.0, atol=1e-5)
        # Exact MPAS EOS consistency with Rv/Rd = 461.6/287.0
        th = np.asarray(ds["theta"][0], np.float64)
        qv = np.asarray(ds["qv"][0], np.float64)
        rho = np.asarray(ds["rho"][0], np.float64)
        p_exp = 100000.0 * np.power(287.0 * rho * th * (1.0 + (461.6 / 287.0) * qv) / 100000.0, 1.4)
        assert np.allclose(ds["pressure"][0], p_exp, rtol=1e-5)


def test_fourdvar_terrain_jacobian_uses_mul_zz_not_div():
    """rho_phys is rho_s * zz, not rho_s / zz."""
    src = (SRC_ROOT / "woof_rda" / "engines" / "fourdvar" / "inner_physics_model.py").read_text(encoding="utf-8")
    assert ("rho_phys = rho_s * self.zz_pad_d" in src) or ("rho_phys = rho_s * zz_k" in src)
    assert "rho_s / self.zz_pad_d" not in src
    assert "rho_s / zz_k" not in src
    assert "rho_phys0 = rho_s0 * self.zz_d[0]" in src
    assert "rho_s / self.zz_pad_d" not in src
    assert "rho_s0 / self.zz_d[0]" not in src



def test_tuned_dycore_cu_packaged_and_all_kernels_present():
    """uf_zero_atomic_gather_ad.cu must sit beside tuned_dycore_ad.py, define every kernel, and be in package-data."""
    import re as _re
    fourdvar_dir = SRC_ROOT / "woof_rda" / "engines" / "fourdvar"
    cu_path = fourdvar_dir / "uf_zero_atomic_gather_ad.cu"
    assert cu_path.is_file(), f"Missing CUDA kernel source: {cu_path}"
    cu_src = cu_path.read_text(encoding="utf-8")
    td_src = (fourdvar_dir / "tuned_dycore_ad.py").read_text(encoding="utf-8")
    wanted = sorted(set(_re.findall(r'get_function\("([^"]+)"\)', td_src)))
    assert len(wanted) >= 50
    missing = [k for k in wanted if f"void {k}(" not in cu_src]
    assert missing == [], f"Missing CUDA kernel definitions in {cu_path.name}: {missing}"
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"*.cu"' in pyproj, "pyproject.toml must include *.cu in setuptools package-data"


def test_goes_abi_utc_midnight_wraparound_selection(tmp_path):
    """23:55Z and 00:00Z are 5 minutes apart, not 1435."""
    abi_p = tmp_path / "goes19_abi_test.npz"
    ny, nx = 6, 6
    np.savez(
        abi_p,
        slots=np.array(["23:55Z"]),
        lat=np.full((ny, nx), 35.0, dtype=np.float32),
        lon=np.full((ny, nx), -90.0, dtype=np.float32),
        clear_sky_mask=np.ones((1, ny, nx), dtype=np.int8),
        box_mask=np.ones((ny, nx), dtype=np.int8),
        tb_C08=np.full((1, ny, nx), 235.0, dtype=np.float32),
        tb_C09=np.full((1, ny, nx), 245.0, dtype=np.float32),
        tb_C10=np.full((1, ny, nx), 255.0, dtype=np.float32),
    )
    fake_cp, wrap = _make_numpy_cupy_shim()
    fake_cp.log = lambda a: wrap(np.log(np.asarray(a)))
    fake_all7 = types.ModuleType("woof_rda.engines.fourdvar.all7_obs_operators_gpu")
    fake_all7.GoesAbiClearWvObs = lambda **kw: types.SimpleNamespace(**kw)
    fake_all7.goes_longitude = lambda name, lon: -75.2
    fake_all7.wv_path = lambda geom, cells, lon: np.ones((40, len(cells)), dtype=np.float32)
    fake_all7.calibrate_abi = lambda obs, t, q, p: np.zeros(3)
    fake_ob = types.ModuleType("woof_rda.engines.fourdvar.obs_and_b_gpu")
    fake_ob.compute_qvs_gpu = lambda t, p: wrap(np.full_like(np.asarray(t), 0.01))

    class _FakeTree:
        def query(self, pts, k=1):
            n = len(pts)
            return np.zeros(n), np.zeros(n, dtype=np.int32)

    geom = types.SimpleNamespace(bdyWeight=wrap(np.ones(4, dtype=np.float32)), lon_deg=np.full(4, -90.0))
    with mock.patch.dict(
        sys.modules,
        {
            "cupy": fake_cp,
            "woof_rda.engines.fourdvar.all7_obs_operators_gpu": fake_all7,
            "woof_rda.engines.fourdvar.obs_and_b_gpu": fake_ob,
        },
    ):
        obs = R._load_goes_abi_closest(
            tmp_path,
            geom,
            _FakeTree(),
            dt.datetime(2026, 12, 7, 0, 0, tzinfo=dt.timezone.utc),
            35.0,
            wrap(np.full((40, 4), 260.0, dtype=np.float32)),
            wrap(np.full((40, 4), 0.005, dtype=np.float32)),
            wrap(np.full((40, 4), 50000.0, dtype=np.float32)),
            stride=1,
        )
    assert obs is not None and obs.n_obs == ny * nx


# 1.2.5: every file of each observation family in a cycle's aux folder is read (until 1.2.5 only the first was)
_T0 = dt.datetime(2026, 12, 10, 4, 30, tzinfo=dt.timezone.utc)


def _aux_modules():
    fake_cp, wrap = _make_numpy_cupy_shim()
    fake_mr = types.ModuleType("woof_rda.engines.fast.multi_radar_obs_gpu")
    fake_mr.build_obs_interp3d = lambda geom, tree, lat, lon, z: (types.SimpleNamespace(nObs=len(lat)), np.arange(len(lat)))
    fake_mr.station_on_model_ground = lambda elev, geom, cells: np.ones(len(cells), dtype=bool)
    fake_mr.station_cells = lambda geom, tree, lats, lons, cos_ref, networks=None: tree.query(
        np.column_stack([np.asarray(lats), np.asarray(lons) * cos_ref]), k=1)
    fake_mr.mixing_ratio = lambda q: q / (1.0 - q)
    fake_mr.start_air = lambda start_nc: (np.full((200, 3), 253.15), None)
    fake_all7 = types.ModuleType("woof_rda.engines.fourdvar.all7_obs_operators_gpu")
    for name in ("DenseSurfaceObs", "GoesGlmSlotObs", "UpperAir3DObs"):
        setattr(fake_all7, name, lambda **kw: types.SimpleNamespace(**kw))
    fake_all7.mixed_phase_weights = lambda temp: np.full(temp.shape, 1.0 / 3.0, dtype=np.float32)
    mods = {"cupy": fake_cp, "woof_rda.engines.fast.multi_radar_obs_gpu": fake_mr,
            "woof_rda.engines.fourdvar.all7_obs_operators_gpu": fake_all7}
    return mods, wrap


class _LatTree:
    """Each point's mesh cell is its latitude in tenths of a degree above 30N (distinct cells for distinct points)."""

    def query(self, pts, k=1):
        lat = np.asarray(pts)[:, 0]
        return np.zeros(len(lat)), np.round((lat - 30.0) * 10.0).astype(np.int64)


def _load_aux(root):
    mods, wrap = _aux_modules()
    geom = types.SimpleNamespace(lat_deg=np.full(4, 30.5), bdyWeight=wrap(np.ones(200, dtype=np.float32)))
    ep = _T0.timestamp()
    with mock.patch.dict(sys.modules, mods):
        return R._load_optional_aux_obs(root, geom, _LatTree(), ep - 900.0, _T0, [ep],
                                        {"dense_sfc_half_win_sec": 1200.0, "vad_qc_flag_good": 0}, 1.0, 1.0)


def _save_surface(p, stations, lats):
    n = len(stations)
    np.savez(p, station=np.array(stations), lat=np.array(lats), lon=np.full(n, -81.0), epoch=np.full(n, _T0.timestamp()),
             split_withheld=np.zeros(n, dtype=np.int8), T2m_k=np.full(n, 290.0), qv2m=np.full(n, 0.01),
             u10=np.full(n, 2.0), v10=np.full(n, -1.0))


def test_aux_obs_reads_every_surface_dense_file_and_counts_a_repeated_row_once(tmp_path):
    _save_surface(tmp_path / "surface_dense_20261210_04Z.npz", ["KAAA", "KBBB"], [30.1, 30.2])
    _save_surface(tmp_path / "surface_dense_range_towers.npz", ["TWR01"], [30.3])
    _save_surface(tmp_path / "surface_dense_zcopy.npz", ["KAAA", "KBBB"], [30.1, 30.2])   # the public rows again
    slot = _load_aux(tmp_path)["sfc_slots"][0]
    assert slot.n_obs == 3 and slot.n_train_stations == 3


def test_aux_obs_reads_every_vad_file(tmp_path):
    for name, n, lat0 in (("vad_winds_20261210_04Z.npz", 2, 30.1), ("vad_winds_range_profilers.npz", 3, 31.0)):
        np.savez(tmp_path / name, epoch=np.full(n, _T0.timestamp() - 60.0), qc_flag=np.zeros(n, dtype=np.int8),
                 u=np.full(n, 5.0), v=np.full(n, 1.0), lat=lat0 + 0.1 * np.arange(n), lon=np.full(n, -81.0),
                 z_msl=np.full(n, 500.0), se_u=np.full(n, 1.5), se_v=np.full(n, 1.5))
    aux = _load_aux(tmp_path)
    assert aux["upper_s1"][0].counts["vad"] == 5 and aux["upper_s2"][0].counts["vad"] == 5


def test_a_wind_profile_is_compared_at_its_own_time(tmp_path):
    """15 minutes change the wind by 0.8 to 1.8 m/s rms between 0.5 and 12 km (3.7 in rain on 19 Dec 2026)."""
    ep = _T0.timestamp()
    minutes = np.array([-22.0, -15.0, -9.0, -6.0, -2.0, 1.0])
    np.savez(tmp_path / "vad_winds_20261210_04Z.npz", epoch=ep + 60.0 * minutes, qc_flag=np.zeros(6, dtype=np.int8),
             u=minutes, v=np.zeros(6), lat=30.1 + 0.1 * np.arange(6), lon=np.full(6, -81.0),
             z_msl=np.full(6, 500.0), se_u=np.full(6, 1.5), se_v=np.full(6, 1.5))
    mods, wrap = _aux_modules()
    geom = types.SimpleNamespace(lat_deg=np.full(4, 30.5), bdyWeight=wrap(np.ones(200, dtype=np.float32)))
    with mock.patch.dict(sys.modules, mods):
        aux = R._load_optional_aux_obs(tmp_path, geom, _LatTree(), ep - 900.0, _T0, [ep - 900.0, ep - 600.0, ep - 300.0, ep],
                                       {"dense_sfc_half_win_sec": 1200.0, "vad_qc_flag_good": 0}, 1.0, 1.0)
    for stage in ("upper_s1", "upper_s2"):
        assert [np.asarray(s.u_obs).tolist() for s in aux[stage]] == [[-22.0, -15.0], [-9.0], [-6.0], [-2.0, 1.0]]


def test_the_satellite_picture_is_of_the_right_day(tmp_path):
    for day in ("20261209", "20261210"):
        np.savez(tmp_path / f"goes19_abi_{day}.npz", slots=np.array(["04:15Z", "04:30Z"]))
    np.savez(tmp_path / "goes19_abi_case.npz", slots=np.array(["04:10Z"]))          # no date in the name: by the clock
    assert R._goes_abi_closest(tmp_path, _T0) == (tmp_path / "goes19_abi_20261210.npz", 1)
    midnight = dt.datetime(2026, 12, 10, 0, 5, tzinfo=dt.timezone.utc)
    np.savez(tmp_path / "goes19_abi_20261209.npz", slots=np.array(["00:05Z", "23:55Z"]))
    assert R._goes_abi_closest(tmp_path, midnight) == (tmp_path / "goes19_abi_20261209.npz", 1)
    np.savez(tmp_path / "goes19_abi_20261209.npz", slots=np.array(["00:30Z", "23:30Z", "00:30Z"]))     # past midnight
    assert R._goes_abi_closest(tmp_path, midnight + dt.timedelta(minutes=25)) == (tmp_path / "goes19_abi_20261209.npz", 2)


def test_the_day_in_a_picture_file_name():
    assert R._file_day("goes19_abi_20261210.npz") == R._file_day("goes19_abi_202612100430.npz") == dt.date(2026, 12, 10)
    assert R._file_day("goes19_abi_s20263540430.npz") == dt.date(2026, 12, 20)      # NOAA's own names count the day of the year
    assert R._file_day("goes19_abi_s20261010430.npz") == dt.date(2026, 4, 11)       # and not 10 October
    for name in ("20263531800", "s2026353", "2026353", "s2026353_1800", "2026-12-19_1800", "s202612191800", "s20263531800205", "2026353180020"):
        assert R._file_day(f"goes19_abi_{name}.npz") == dt.date(2026, 12, 19), name
    assert R._file_day("goes19_abi_case.npz") is None and R._file_day("goes19_abi_20263540.npz") is None


def _save_glm(p, fed_by_lat):
    np.savez(p, bin_start_epoch=np.array([_T0.timestamp() - 150.0]), lat_centers=np.array([30.0, 30.1, 30.2]),
             lon_centers=np.array([-81.0]), fed_5min_10km=np.array(fed_by_lat, dtype=np.float32).reshape(1, 3, 1))


def test_aux_obs_merges_lightning_sources_one_value_per_cell(tmp_path):
    _save_glm(tmp_path / "goes16_glm_20261210.npz", [1.0, 0.0, 2.0])
    _save_glm(tmp_path / "goes16_glm_range_lightning.npz", [3.0, 0.0, 0.0])   # the same storm, seen by the range
    slot = _load_aux(tmp_path)["glm_slots"][0]
    got = dict(zip(np.asarray(slot.cell_idx).tolist(), np.asarray(slot.fed).tolist()))
    assert got == {0: 3.0, 2: 2.0} and slot.n_obs == 2


def test_aux_obs_reads_the_sparse_lightning_layout(tmp_path):
    # the GLM fetcher's own files: one row per lit 10 km cell and 5-min bin, epoch = the bin's end
    _save_glm(tmp_path / "goes16_glm_20261210.npz", [1.0, 0.0, 2.0])
    end = _T0.timestamp() + 150.0   # the bin centred on the slot
    np.savez(tmp_path / "goes_glm_range_sparse.npz", lat=np.array([30.0, 30.1, 30.2]), lon=np.full(3, -81.0),
             epoch=np.array([end, end, end - 300.0]), fed_5min_10km=np.array([3.0, 4.0, 9.0], dtype=np.float32))
    slot = _load_aux(tmp_path)["glm_slots"][0]
    got = dict(zip(np.asarray(slot.cell_idx).tolist(), np.asarray(slot.fed).tolist()))
    assert got == {0: 3.0, 1: 4.0, 2: 2.0}   # the earlier bin's 9.0 is not the slot's bin


def test_aux_obs_refuses_a_lightning_file_in_neither_layout(tmp_path):
    _save_glm(tmp_path / "goes16_glm_20261210.npz", [1.0, 0.0, 2.0])
    np.savez(tmp_path / "goes16_glm_zbroken.npz", lat=np.array([30.1]), lon=np.array([-81.0]), fed=np.array([4.0]))
    with pytest.raises(MissingDataError) as exc:
        _load_aux(tmp_path)
    assert "neither layout" in str(exc.value) and "goes16_glm_zbroken.npz" in str(exc.value)


def test_goes_abi_closest_slot_over_every_file(tmp_path):
    ny, nx = 4, 4
    for name, slot in (("goes16_abi_a.npz", "23:30Z"), ("goes18_abi_b.npz", "00:00Z")):
        np.savez(tmp_path / name, slots=np.array([slot]), lat=np.full((ny, nx), 35.0, dtype=np.float32),
                 lon=np.full((ny, nx), -90.0, dtype=np.float32), clear_sky_mask=np.ones((1, ny, nx), dtype=np.int8),
                 box_mask=np.ones((ny, nx), dtype=np.int8), tb_C08=np.full((1, ny, nx), 235.0, dtype=np.float32),
                 tb_C09=np.full((1, ny, nx), 245.0, dtype=np.float32), tb_C10=np.full((1, ny, nx), 255.0, dtype=np.float32))
    fake_cp, wrap = _make_numpy_cupy_shim()
    fake_cp.log = lambda a: wrap(np.log(np.asarray(a)))
    fake_all7 = types.ModuleType("woof_rda.engines.fourdvar.all7_obs_operators_gpu")
    fake_all7.GoesAbiClearWvObs = lambda **kw: types.SimpleNamespace(**kw)
    fake_all7.goes_longitude = lambda name, lon: -75.2
    fake_all7.wv_path = lambda geom, cells, lon: np.ones((40, len(cells)), dtype=np.float32)
    fake_all7.calibrate_abi = lambda obs, t, q, p: np.zeros(3)
    fake_ob = types.ModuleType("woof_rda.engines.fourdvar.obs_and_b_gpu")
    fake_ob.compute_qvs_gpu = lambda t, p: wrap(np.full_like(np.asarray(t), 0.01))

    class _FakeTree:
        def query(self, pts, k=1):
            return np.zeros(len(pts)), np.zeros(len(pts), dtype=np.int32)

    geom = types.SimpleNamespace(bdyWeight=wrap(np.ones(4, dtype=np.float32)), lon_deg=np.full(4, -90.0))
    with mock.patch.dict(sys.modules, {"cupy": fake_cp, "woof_rda.engines.fourdvar.all7_obs_operators_gpu": fake_all7,
                                       "woof_rda.engines.fourdvar.obs_and_b_gpu": fake_ob}):
        obs = R._load_goes_abi_closest(
            tmp_path, geom, _FakeTree(), dt.datetime(2026, 12, 7, 0, 0, tzinfo=dt.timezone.utc), 35.0,
            wrap(np.full((40, 4), 260.0, dtype=np.float32)), wrap(np.full((40, 4), 0.005, dtype=np.float32)),
            wrap(np.full((40, 4), 50000.0, dtype=np.float32)), stride=1,
        )
    # the 23:30Z file sorts first and is 30 min off (refused); the 00:00Z slot in the second file is taken
    assert obs is not None and obs.n_obs == ny * nx


def test_pbl_thomas_solvers_noinline_for_nvrtc129_sm120():
    """thomas_fwd_f32 and thomas_adj_f32 must use __noinline__ (NVRTC 12.9 sm_120 miscompiles __forceinline__)."""
    src = (SRC_ROOT / "woof_rda" / "engines" / "fourdvar" / "pbl_sfclay_lsm_rad_ad.py").read_text(encoding="utf-8")
    assert "__device__ __noinline__ void thomas_fwd_f32(" in src
    assert "__device__ __noinline__ void thomas_adj_f32(" in src
    assert "__device__ __forceinline__ void thomas_fwd_f32(" not in src
    assert "__device__ __forceinline__ void thomas_adj_f32(" not in src


def test_pbl_adjoint_freeze_diff_coeff_signature_matches_inner_physics_calls():
    """PblSfclayF32Adjoint.adjoint and pbl_sfclay_ad_f32 must accept freeze_diff_coeff matching inner_physics_model.py."""
    import ast
    import inspect

    pbl_path = SRC_ROOT / "woof_rda" / "engines" / "fourdvar" / "pbl_sfclay_lsm_rad_ad.py"
    pbl_src = pbl_path.read_text(encoding="utf-8")
    assert "const int freeze_diff_coeff" in pbl_src
    assert "if (freeze_diff_coeff == 0)" in pbl_src

    fake_cp, _ = _make_numpy_cupy_shim()
    sys.modules.pop("woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad", None)
    with mock.patch.dict(sys.modules, {"cupy": fake_cp}):
        pbl_mod = importlib.import_module("woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad")
        sig = inspect.signature(pbl_mod.PblSfclayF32Adjoint.adjoint)
    sys.modules.pop("woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad", None)

    assert "freeze_diff_coeff" in sig.parameters
    assert sig.parameters["freeze_diff_coeff"].default is False

    ip_path = SRC_ROOT / "woof_rda" / "engines" / "fourdvar" / "inner_physics_model.py"
    tree = ast.parse(ip_path.read_text(encoding="utf-8"), filename=str(ip_path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "adjoint"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "_pbl_mod_k"
    ]
    assert len(calls) >= 2
    for call in calls:
        pos_args = [None] * (1 + len(call.args))  # self + args
        kw_args = {kw.arg: None for kw in call.keywords if kw.arg is not None}
        assert "freeze_diff_coeff" in kw_args
        sig.bind(*pos_args, **kw_args)


def test_distributed_4dvar_load_optional_aux_obs_call_matches_signature():
    """Every call to _load_optional_aux_obs in distributed_4dvar.py must match runner._load_optional_aux_obs."""
    import ast
    import inspect

    dist_path = SRC_ROOT / "woof_rda" / "engines" / "fourdvar" / "distributed_4dvar.py"
    tree = ast.parse(dist_path.read_text(encoding="utf-8"), filename=str(dist_path))
    sig = inspect.signature(R._load_optional_aux_obs)

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_load_optional_aux_obs"
    ]
    assert len(calls) >= 1, "Expected at least one _load_optional_aux_obs call in distributed_4dvar.py"
    for call in calls:
        pos_args = [None] * len(call.args)
        kw_args = {kw.arg: None for kw in call.keywords if kw.arg is not None}
        bound = sig.bind(*pos_args, **kw_args)
        assert len(bound.arguments) == len(sig.parameters)


def test_resolve_restart_origin_start_and_hours(tmp_path):
    """Warm-chain restart shifts start_time_mpas, hours, and checkpoint_hours to the run's origin."""
    import pickle

    # 1. Checkpoint pickle with origin_time + time_seconds
    ckpt_pkl = tmp_path / "checkpoint.t00004500.pkl"
    with ckpt_pkl.open("wb") as fh:
        pickle.dump({"origin_time": "2025-03-15_17:00:00", "time_seconds": 4500.0}, fh)
    st, hrs, ckpt_h, spin_h = R.resolve_restart_origin_start_and_hours(
        start_time_mpas="2025-03-15_18:15:00",
        hours=3.0,
        restart_from=ckpt_pkl,
        checkpoint_hours=0.25,
    )
    assert st == "2025-03-15_17:00:00"
    assert hrs == pytest.approx(4.25, abs=1e-6)
    assert ckpt_h == pytest.approx(1.50, abs=1e-6)
    assert spin_h == pytest.approx(1.25, abs=1e-6)

    # Idempotent when already resolved to origin
    st2, hrs2, ckpt_h2, spin_h2 = R.resolve_restart_origin_start_and_hours(
        start_time_mpas=st,
        hours=hrs,
        restart_from=ckpt_pkl,
        checkpoint_hours=ckpt_h,
    )
    assert (st2, hrs2, ckpt_h2, spin_h2) == (st, hrs, ckpt_h, 0.0)

    # 2. Sidecar JSON with time_seconds only
    ckpt_sc = tmp_path / "checkpoint.t00003600.pkl"
    ckpt_sc.write_bytes(b"placeholder")
    Path(f"{ckpt_sc}.json").write_text(json.dumps({"time_seconds": 3600.0}), encoding="utf-8")
    st_sc, hrs_sc, ckpt_sc_h, spin_sc = R.resolve_restart_origin_start_and_hours(
        start_time_mpas="2025-03-15_18:00:00",
        hours=3.0,
        restart_from=ckpt_sc,
        checkpoint_hours=0.25,
    )
    assert st_sc == "2025-03-15_17:00:00"
    assert hrs_sc == pytest.approx(4.0, abs=1e-6)
    assert ckpt_sc_h == pytest.approx(1.25, abs=1e-6)
    assert spin_sc == pytest.approx(1.0, abs=1e-6)

    # 3. Fallback to init_nc xtime when checkpoint has no readable metadata
    init_nc = tmp_path / "init_origin.nc"
    with nc.Dataset(str(init_nc), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("StrLen", 64)
        v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[0, :] = np.array(list("2025-03-15_17:00:00".ljust(64)), dtype="S1")
    ckpt_raw = tmp_path / "checkpoint.raw.pkl"
    ckpt_raw.write_bytes(b"raw")
    st_nc, hrs_nc, ckpt_nc_h, spin_nc = R.resolve_restart_origin_start_and_hours(
        start_time_mpas="2025-03-15_18:15:00",
        hours=3.0,
        restart_from=ckpt_raw,
        init_nc=init_nc,
        checkpoint_hours=0.25,
    )
    assert st_nc == "2025-03-15_17:00:00"
    assert hrs_nc == pytest.approx(4.25, abs=1e-6)
    assert ckpt_nc_h == pytest.approx(1.50, abs=1e-6)
    assert spin_nc == pytest.approx(1.25, abs=1e-6)

    # 4. build_gpuwm_hex_forecast_cmd emits the resolved origin arguments
    cmd = R.build_gpuwm_hex_forecast_cmd(
        mesh_row="q3.test",
        grid_nc=tmp_path / "g.nc",
        static_nc=tmp_path / "s.nc",
        init_nc=init_nc,
        lbc_dir=tmp_path / "lbc",
        start_time_mpas="2025-03-15_18:15:00",
        hours=3.0,
        out_dir=tmp_path / "fc",
        scratch_dir=tmp_path / "sc",
        restart_from=ckpt_pkl,
        da_analysis=tmp_path / "an.nc",
        checkpoint_hours=0.25,
    )
    assert cmd[cmd.index("--start-time") + 1] == "2025-03-15_17:00:00"
    assert float(cmd[cmd.index("--hours") + 1]) == pytest.approx(4.25, abs=1e-4)
    assert float(cmd[cmd.index("--checkpoint-hours") + 1]) == pytest.approx(1.50, abs=1e-4)

    # 5. Cold start (restart_from=None) leaves inputs untouched
    st_cold, hrs_cold, ckpt_cold, spin_cold = R.resolve_restart_origin_start_and_hours(
        start_time_mpas="2025-03-15_18:15:00",
        hours=3.0,
        restart_from=None,
        init_nc=init_nc,
        checkpoint_hours=0.25,
    )
    assert (st_cold, hrs_cold, ckpt_cold, spin_cold) == ("2025-03-15_18:15:00", 3.0, 0.25, 0.0)


def test_inner_physics_lockstep_allreduce_guard_in_forward_trajectories():
    """Both forward_trajectory and forward_trajectory_segmented must run lockstep allreduce_sum_f64 after halo exchange."""
    import ast

    ip_path = SRC_ROOT / "woof_rda" / "engines" / "fourdvar" / "inner_physics_model.py"
    src = ip_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ip_path))
    methods = {
        node.name: ast.get_source_segment(src, node) or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name in ("forward_trajectory", "forward_trajectory_segmented")
    }
    assert set(methods.keys()) == {"forward_trajectory", "forward_trajectory_segmented"}
    for name, body in methods.items():
        assert "_hx.exchange_atm_state_fwd(" in body, f"{name} missing exchange_atm_state_fwd"
        assert "_hx.comm.allreduce_sum_f64(" in body, f"{name} missing lockstep allreduce_sum_f64 guard"
        assert "Lockstep non-finite/non-positive state" in body, f"{name} missing lockstep FloatingPointError"




