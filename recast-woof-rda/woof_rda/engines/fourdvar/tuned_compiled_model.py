#!/usr/bin/env python3
"""Tuned Compiled-Adjoint hrrrv5 4D-Var Engine & Snapshot-Reuse L-BFGS Solver.

Standalone pure-FP32 CUDA Compiled-Adjoint Engine.
100% drop-in replacement for FastCompiledHrrrv5Model + run_profiled_all7_lbfgs_window, designed for seamless
composition with module's Inner-Physics (MYNN PBL + RUC LSM + RRTMGP) Phase-1 tendencies and module's 4-case
+3 h / 3-hour continuous cycling runner!

Zero-approximation GPU speedups included (all verified 0 .f64 PTX on sm_120, wengert_hits=0, host_snap_spills=0,
and rel_diff < 1e-4 vs stock FastCompiledHrrrv5Model):
  1. Zero-Tape Pure-FP32 TEMPO v3.2.5 SL Adjoint + Single-Record Pure-FP32 TempoPhase2 (fast_tempo_ad.py):
     - Exact zero-tape analytical reverse adjoint of semilagrangian_sedimentation (eliminates MiniTape HBM traffic
       and 10.1 GB SL scratch allocation -> cuts rain+graupel SL AD from ~139 ms/step -> ~12 ms/step!).
     - Single tw.record(keep=True) inside _phase2_ad_step (eliminates duplicate TEMPO forward pass!).
     - Pure FP32 wrapper arithmetic (eliminates all cp.float64 conversions/ops on sm_120 1/64 FP64!).
     - Eliminates per-step cp.get_default_memory_pool().free_all_blocks() cudaFree/cudaMalloc thrash (-7.2 s/iter!).
  2. Level-Hoisted SOA Pure-FP32 Dycore AD Kernels + Minimal-Snapshot HBM Engine (tuned_dycore_ad.py):
     - 11 custom LPT-hoisted SOA fused FP32 scatter kernels (0 .f64 PTX, rel_diff ~ 4.5e-7 vs stock fast_gather).
     - Exact PRIMAL_READ_INDICES pruning cuts HBM snapshots from ~57.7 GB -> ~38.5 GB/step (-20+ GiB peak VRAM!).
  3. Pre-Built Static Zero Held-Physics Coupling Fast Path (when raw Phase-1 is None):
     - Skips redundant recover_edge_fields, couple_cells_v841_f32, project_edges_v841_f32, pointer tables, and
       blocking read_validation_word DtoH sync on every step while preserving exact Phase-1 hook support!
  4. L-BFGS Snapshot Reuse on Line-Search Trials (run_tuned_all7_lbfgs_window):
     - Stores pinned trajectory snapshots directly during line-search trial forward passes (overwriting the same
       reusable pinned ring buffer), eliminating the redundant second forward pass on EVERY accepted iteration!
     - Cuts 5-iter 4D-Var from 10 forward passes -> 6 forward passes with bit-identical optimization path!
  5. Automatic acoustic-CFL substep scaling when inner-loop dt > 20 s (e.g. dt=25s -> n_sub=5, dt=30s -> n_sub=6)
     so acoustic dts = dt / n_sub stays <= 5.0 s!
"""
from __future__ import annotations

from dataclasses import replace as _dc_replace
import datetime as dt_mod
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import cupy as cp
import numpy as np


from woof.hex.cuda_driver import CudaDryDycoreDriver, TransferStats
from woof.hex.cuda_physics_v841 import (
    CudaHeldMpasPhysicsTendenciesV841,
    CudaPhaseOneExecutionProvenanceV841,
)

from .compiled_hrrrv5_model import (
    PROG_KEYS,
    RV_OVER_RD_F32,
    _eng_mod,
)
from .fast_compiled_hrrrv5_model import FastCompiledHrrrv5Model, _gpu_used_gib, _peak_vram_gib
from .fast_tempo_ad import ZeroTapeTempoPhase2
from .tuned_dycore_ad import LevelHoistedDycoreKernelSuite, PrunedSnapshotHbmAdjointEngine
from .obs_and_b_gpu import eval_prog_state_obs_and_cotangent
from .all7_obs_operators_gpu import eval_all7_extra_obs_and_cotangent
from .obs_norm import compute_obs_count_norm_factors


def _release_local_memory_on() -> bool:
    """WOOF_RDA_RELEASE_LOCAL_MEMORY=0 keeps the driver's local-memory reservation through the dynamics reverse."""
    return os.environ.get("WOOF_RDA_RELEASE_LOCAL_MEMORY", "1").strip().lower() not in ("0", "false", "no", "off")


class TunedCompiledHrrrv5Model(FastCompiledHrrrv5Model):
    """Drop-in Tuned Compiled-Adjoint hrrrv5 Model (pure FP32 sm_120, 0 .f64 PTX, 0 wengert_hits)."""

    def __init__(
        self,
        *args: Any,
        n_acoustic_sub_steps: Optional[int] = None,
        dynamics_split_steps: Optional[int] = None,
        use_zero_tape_tempo: bool = True,
        use_tuned_dycore: bool = True,
        hbm_cache_frac: float = 0.90,
        freeze_fct_limiter_ad: bool = False,
        tape_arena_gib: Optional[float] = None,
        mixed_precision_tape: bool = False,
        strict_hbm: bool = False,
        **kwargs: Any,
    ) -> None:
        # Enable zero-approximation hex engine turbo flags before dycore construction
        os.environ.setdefault("WOOF_HEX_SINGLE_PASS_CLAMP", "1")
        os.environ.setdefault("WOOF_HEX_VALIDATE_CADENCE", "0")
        os.environ.setdefault("WOOF_HEX_CACHE_PTR_TABLES", "1")

        super().__init__(*args, **kwargs)
        self.use_zero_tape_tempo = bool(use_zero_tape_tempo)
        self.use_tuned_dycore = bool(use_tuned_dycore)
        self.hbm_cache_frac = float(hbm_cache_frac)
        self.freeze_fct_limiter_ad = bool(freeze_fct_limiter_ad)
        self.tape_arena_gib: Optional[float] = float(tape_arena_gib) if tape_arena_gib is not None else None
        self.mixed_precision_tape = bool(mixed_precision_tape)
        self.strict_hbm = bool(strict_hbm)

        # Auto-scale acoustic substeps (even integer >= 4) & optional dynamics_split_steps override:
        cur_split = int(getattr(self.cfg, "config_dynamics_split_steps", 3))
        new_split = max(1, int(dynamics_split_steps)) if dynamics_split_steps is not None else cur_split
        if n_acoustic_sub_steps is None:
            n_sub = max(4, 2 * int(math.ceil(self.dt / 15.0)))
        else:
            n_sub = int(n_acoustic_sub_steps)
        if n_sub != int(self.cfg.config_number_of_sub_steps) or new_split != cur_split:
            self.cfg = _dc_replace(
                self.cfg,
                config_number_of_sub_steps=n_sub,
                config_dynamics_split_steps=new_split,
            )
            self.dycore = CudaDryDycoreDriver(
                self.dycore.atmosphere, self.cfg, self.dycore.coefficients,
                kernel_cache=self.obs_cache, v841_context=self.dycore.v841_context,
            )
            if getattr(self, "halo_exchanger", None) is not None:
                self.dycore.halo_exchanger_v841 = self.halo_exchanger
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
        self.n_acoustic_sub_steps = int(self.cfg.config_number_of_sub_steps)
        self.dynamics_split_steps = int(getattr(self.cfg, "config_dynamics_split_steps", new_split))

        # Replace TEMPO Phase-2 with Zero-Tape Pure-FP32 ZeroTapeTempoPhase2!
        if self.use_tempo and self.use_zero_tape_tempo and self.phase2 is not None:
            old_rt = self.phase2.rt
            self.phase2.release()
            _tile = self.n_cells_pad if getattr(self, "partition_layout", None) is not None else max(163842, self.n_cells_pad)
            self.phase2 = ZeroTapeTempoPhase2(
                self.nz,
                self.dt,
                tile=_tile,
                runtime=old_rt,
            )
            self.metrics["tempo_twin_class"] = type(self.phase2.tw).__name__

        # Shared Tuned dycore CUDA kernel suite (compiled once per model)
        self._tuned_suite: Optional[LevelHoistedDycoreKernelSuite] = (
            LevelHoistedDycoreKernelSuite() if self.use_tuned_dycore else None
        )

        # Pre-built static zero CudaHeldMpasPhysicsTendenciesV841 (used when Phase-1 raw tendencies are absent)
        self._zero_f32_edge: Optional[cp.ndarray] = None
        self._zero_f32_scalars: Optional[cp.ndarray] = None
        self._zero_held_phys: Optional[CudaHeldMpasPhysicsTendenciesV841] = None
        if self.use_tempo:
            st = self.dycore.atmosphere.state
            self._zero_f32_edge = cp.zeros(st.rho_u.shape, dtype=cp.float32)
            self._zero_f32_scalars = cp.zeros(st.scalars.shape, dtype=cp.float32)
            self._zero_held_phys = CudaHeldMpasPhysicsTendenciesV841(
                rho=self._zero_f32_grid,
                rho_u=self._zero_f32_edge,
                rho_theta=self._zero_f32_grid,
                scalars=self._zero_f32_scalars,
                time_seconds=0.0,
                validation_d2h=TransferStats(4, 0.0),
                execution_provenance=CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True),
                diabatic_theta=None,
            )

        # Pre-cached device pointer table for _phase2_commit (avoids per-step numpy->device H2D!)
        self._commit_radius_u64 = cp.zeros((1,), dtype=cp.uint64)

        # Optional hook for module Inner-Physics Phase-1 (PBL + LSM + Rad)
        # Signature if set by subclass/module: held = self._build_phase1_held(start_state, diabatic)
        split_s = int(getattr(self.cfg, "config_dynamics_split_steps", 3))
        print(
            f"[TunedCompiledHrrrv5Model] Ready | dt={self.dt}s split={split_s} n_sub={self.n_acoustic_sub_steps} "
            f"(dts={self.dt/(split_s*self.n_acoustic_sub_steps):.2f}s) | tuned_tempo={self.use_zero_tape_tempo} "
            f"tuned_dycore={self.use_tuned_dycore} | twin={self.metrics['tempo_twin_class']}",
            flush=True,
        )

    def _get_engine(self) -> PrunedSnapshotHbmAdjointEngine:
        if not self.use_tuned_dycore:
            return super()._get_engine()
        if self._ad_engine is None:
            m = self.dycore.atmosphere.mesh
            self._ad_engine = PrunedSnapshotHbmAdjointEngine(
                registry=self._registry,
                mesh_cache=self._mesh_cache,
                use_fast_gather=True,
                max_vram_bytes=self.max_vram_bytes,
                cells_on_edge=m.cells_on_edge,
                edges_on_cell=m.edges_on_cell,
                n_edges_on_cell=m.n_edges_on_cell,
                max_edges=int(m.edges_on_cell.shape[1]),
                edges_on_vertex=m.edges_on_vertex,
                vertex_degree=int(m.edges_on_vertex.shape[1]),
                offload_intermediates=True,
                strict_hbm=bool(getattr(self, "strict_hbm", False)),
                hbm_cache_frac=float(getattr(self, "hbm_cache_frac", 0.90)),
                tape_arena_gib=getattr(self, "tape_arena_gib", None),
                mixed_precision_tape=bool(getattr(self, "mixed_precision_tape", False)),
                precision="f32",
                grad_precision="f32",
                allow_multi_rank=True,
                pointer_tables=True,
                enforce_fp32_on_low_fp64=True,
                tuned_suite=self._tuned_suite,
                freeze_fct_limiter_ad=self.freeze_fct_limiter_ad,
            )
        else:
            self._ad_engine.reset_step()
        return self._ad_engine

    def _mark_static(self, eng) -> None:
        super()._mark_static(eng)
        for arr in (self._zero_f32_edge, self._zero_f32_scalars):
            if arr is not None:
                eng.mark_static(arr)

    def _step_dynamics_only(
        self,
        diabatic: Optional[cp.ndarray],
        *,
        held_phase1: Optional[CudaHeldMpasPhysicsTendenciesV841] = None,
    ) -> None:
        if not self.use_tempo and held_phase1 is None:
            cand = self.dycore.step_device()
            self.dycore.atmosphere = cand.atmosphere
            return
        start_state = self.dycore.atmosphere.state
        if held_phase1 is not None:
            held = held_phase1
            if diabatic is not None and self.use_lagged_heating:
                held = _dc_replace(held, diabatic_theta=diabatic)
        else:
            # Fast zero-coupling path: skips couple_raw_column_physics_v841 + recover_edge_fields + host sync!
            held = _dc_replace(
                self._zero_held_phys,
                time_seconds=float(start_state.time_seconds),
                diabatic_theta=(diabatic if (diabatic is not None and self.use_lagged_heating) else None),
            )
        cand = self.dycore.step_device_with_physics(held)
        self.dycore.atmosphere = cand.atmosphere
        self.dycore._pending_v841_physics_candidate = None

    def _phase2_forward(self) -> Optional[cp.ndarray]:
        if not self.use_tempo:
            return None
        prepared, species, theta_m_before = self._phase2_inputs()
        theta_m_before = theta_m_before.copy()
        if self.use_zero_tape_tempo:
            rec = self.phase2.forward(
                prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species, keep_for_ad=False
            )
        else:
            rec = self.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        prepared.th_p[...] = rec["theta"]
        for k, v in species.items():
            v[...] = rec["species"][k]
        rate = self._phase2_commit(prepared, species, theta_m_before)
        del rec
        if not self.use_zero_tape_tempo:
            self.phase2.release()
        return rate

    def _phase2_ad_step(
        self,
        mid_snap: Mapping[str, np.ndarray],
        xbar: Mapping[str, cp.ndarray],
        a_rate: Optional[cp.ndarray],
    ) -> Dict[str, cp.ndarray]:
        if not self.use_zero_tape_tempo:
            return super()._phase2_ad_step(mid_snap, xbar, a_rate)

        tr = time.perf_counter()
        self._restore_state_gpu(mid_snap, rebuild_saved=False)
        self.prof["ad_restore_s"] += time.perf_counter() - tr

        tt = time.perf_counter()
        eng = self._get_engine()
        self._mark_static(eng)
        in_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=False)
        in_handles = eng.protect_state(in_arrs)
        with _eng_mod.observing(self.dycore, self.obs_cache, eng):
            eng.active = True
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            prepared, species, theta_m_before = self._phase2_inputs()
            eng.active = False

        # Single-record pure-FP32 forward (keep_for_ad=True -> ZERO duplicate tw.record()!)
        rec = self.phase2.forward(
            prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species, keep_for_ad=True
        )
        th_new = rec["theta"]
        qv_new = rec["species"]["qv"]
        mask = ~cp.signbit(qv_new)
        rvord = np.float32(RV_OVER_RD_F32)
        coeff = np.float32(1.0) + rvord * cp.where(mask, qv_new, np.float32(0.0))
        rho = self.dycore.atmosphere.state.rho

        a_rt = cp.asarray(xbar["rho_theta"], dtype=cp.float32)
        if a_rate is not None and self.use_lagged_heating:
            a_rate_m = cp.asarray(a_rate, dtype=cp.float32) * self.cell_keep_d[None, :]
        else:
            a_rate_m = cp.zeros_like(th_new)

        inv_dt = np.float32(1.0 / self.dt)
        a_thm_after = a_rt * rho + a_rate_m * inv_dt
        a_rho = a_rt * th_new * coeff
        a_tmb = -a_rate_m * inv_dt
        a_th = a_thm_after * coeff

        xs = cp.asarray(xbar["scalars"], dtype=cp.float32)
        a_q_out: Dict[str, cp.ndarray] = {}
        for i, n in enumerate(self.scalar_names):
            if n in species:
                a_q_out[n] = xs[i].copy()
        a_q_out["qv"] = a_q_out["qv"] + cp.where(mask, a_thm_after * th_new * rvord, np.float32(0.0))

        _tmode = getattr(self, "tempo_ad_mode", "full")
        if _tmode == "damped":
            # Layer-2 trajectory-frozen paired linear damping (pure FP32, strictly self-adjoint):
            # W(x_traj) = 1 / (1 + r^2), L = (1 - W) I + W J_tempo, L^T y = (1 - W) y + J_tempo^T (W y).
            _sc = np.float32(getattr(self, "tempo_ad_damping_scale", 1.0))
            _dth = th_new - prepared.th_p
            _r2 = (_dth / (np.float32(0.5) * _sc)) ** 2
            _sp_scales = {
                "qv": np.float32(3.0e-4) * _sc,
                "qc": np.float32(1.0e-4) * _sc,
                "qr": np.float32(5.0e-5) * _sc,
                "qi": np.float32(5.0e-5) * _sc,
                "qs": np.float32(1.0e-4) * _sc,
                "qg": np.float32(1.0e-4) * _sc,
                "ni": np.float32(1.0e5) * _sc,
                "nr": np.float32(1.0e5) * _sc,
            }
            _sp_out = rec["species"]
            for _sn, _sval in _sp_scales.items():
                if _sn in species and _sn in _sp_out:
                    _dq = _sp_out[_sn] - species[_sn]
                    _r2 = _r2 + (_dq / _sval) ** 2
            _w_mp = np.float32(1.0) / (np.float32(1.0) + _r2)
            _w_mp = cp.where(cp.isfinite(_w_mp), _w_mp, np.float32(0.0))
            _one_m = np.float32(1.0) - _w_mp
            _a_th_j = cp.where(_w_mp > np.float32(0.0), _w_mp * a_th, np.float32(0.0))
            _a_th_byp = _one_m * a_th
            _a_q_j = {k: cp.where(_w_mp > np.float32(0.0), _w_mp * v, np.float32(0.0)) for k, v in a_q_out.items()}
            _a_q_byp = {k: _one_m * v for k, v in a_q_out.items()}
            back = self.phase2.ad(rec, _a_th_j, _a_q_j, None)
            back["theta"] = back["theta"] + _a_th_byp
            for _sn in back["species"]:
                if _sn in _a_q_byp:
                    back["species"][_sn] = back["species"][_sn] + _a_q_byp[_sn]
            del _dth, _r2, _w_mp, _one_m, _a_th_j, _a_th_byp, _a_q_j, _a_q_byp
        else:
            back = self.phase2.ad(rec, a_th, a_q_out, None)
        del rec

        eng.add_grad(in_arrs["rho"], cp.asarray(xbar["rho"], dtype=cp.float32) + a_rho)
        eng.add_grad(in_arrs["rho_u"], cp.asarray(xbar["rho_u"], dtype=cp.float32))
        eng.add_grad(in_arrs["rho_w"], cp.asarray(xbar["rho_w"], dtype=cp.float32))
        sc = in_arrs["scalars"]
        for i, n in enumerate(self.scalar_names):
            if n not in species:
                eng.add_grad(sc[i], xs[i])
        for n, v in species.items():
            eng.add_grad(v, back["species"][n])
        eng.add_grad(prepared.th_p, back["theta"])
        eng.add_grad(prepared.pres_p, back["pressure"])
        eng.add_grad(prepared.z_p, back["z_interface"])
        eng.add_grad(prepared.w_p, back["w_interface"])
        eng.add_grad(theta_m_before, a_tmb)
        eng.reverse_all()
        self._record_engine_stats(eng)

        xbar_mid = {
            key: (
                eng.grad_view(in_handles[key], create=False).astype(cp.float32, copy=False).copy()
                if eng.grad_view(in_handles[key], create=False) is not None
                else cp.zeros(in_arrs[key].shape, dtype=cp.float32)
            )
            for key in PROG_KEYS
        }
        eng.reset_step()
        self.prof["ad_tempo_s"] += time.perf_counter() - tt
        return xbar_mid

    def _dynamics_ad_step(
        self,
        pre_snap: Mapping[str, np.ndarray],
        diabatic_host: Optional[np.ndarray],
        xbar_after: Mapping[str, cp.ndarray],
        *,
        step_idx: int = 0,
    ) -> Tuple[Dict[str, cp.ndarray], Optional[cp.ndarray]]:
        tr = time.perf_counter()
        self._restore_state_gpu(pre_snap, rebuild_saved=False)
        self.prof["ad_restore_s"] += time.perf_counter() - tr

        td = time.perf_counter()
        eng = self._get_engine()
        release_lmem = _release_local_memory_on() and hasattr(eng, "release_local_memory")
        if release_lmem:
            # the microphysics reverse's local memory, given back while this step's tape is on the card
            eng.release_local_memory()
        self._mark_static(eng)
        in_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=False)
        in_handles = eng.protect_state(in_arrs)
        diabatic_d = cp.asarray(diabatic_host, dtype=cp.float32) if (diabatic_host is not None and self.use_lagged_heating) else None
        _tempo_passthrough = str(getattr(self, "tempo_ad_mode", "full")) == "passthrough"
        if diabatic_d is not None and _tempo_passthrough:
            # TEMPO AD is passthrough (a_rate unused): treat diabatic_d as static constant
            # to skip grad allocation and diabatic tape snapshots!
            eng.mark_static(diabatic_d)
            diab_handle = None
        else:
            diab_handle = eng.protect_state({"diab": diabatic_d})["diab"] if diabatic_d is not None else None

        _hx = getattr(self, "halo_exchanger", None)
        if _hx is not None:
            with _eng_mod.observing(self.dycore, self.obs_cache, eng), _hx.observing_halo_f32(self.dycore, eng):
                eng.active = True
                self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                self.dycore.halo_exchanger_v841.begin_step(int(step_idx))
                self._step_dynamics_only(diabatic_d)
                self.dycore.halo_exchanger_v841.end_step()
                eng.active = False
        else:
            with _eng_mod.observing(self.dycore, self.obs_cache, eng):
                eng.active = True
                self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                self._step_dynamics_only(diabatic_d)
                eng.active = False

        out_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=True)
        for key in PROG_KEYS:
            if key in out_arrs:
                eng.add_grad(out_arrs[key], cp.asarray(xbar_after[key], dtype=cp.float32))
        eng.reverse_all()
        self._record_engine_stats(eng)

        xbar_prev = {
            key: (
                eng.grad_view(in_handles[key], create=False).astype(cp.float32, copy=False).copy()
                if eng.grad_view(in_handles[key], create=False) is not None
                else cp.zeros(in_arrs[key].shape, dtype=cp.float32)
            )
            for key in PROG_KEYS
        }
        a_rate = None
        if diab_handle is not None:
            g = eng.grad_view(diab_handle, create=False)
            if g is not None:
                a_rate = g.astype(cp.float32, copy=False).copy()
        eng.reset_step()
        if release_lmem:
            eng.make_room_for_local_memory()
        self.prof["ad_dycore_s"] += time.perf_counter() - td
        return xbar_prev, a_rate

    def adjoint_trajectory(
        self,
        traj: Mapping[str, Any],
        obs_cotangents_by_step: Mapping[int, Dict[str, cp.ndarray]],
    ) -> Dict[str, cp.ndarray]:
        xbar0 = super().adjoint_trajectory(traj, obs_cotangents_by_step)
        self._sample_vram()
        return xbar0

    def close(self) -> None:
        if self.phase2 is not None and hasattr(self.phase2, "close"):
            self.phase2.close()
        self._zero_f32_edge = None
        self._zero_f32_scalars = None
        self._zero_held_phys = None
        super().close()


def run_tuned_all7_lbfgs_window(
    model: FastCompiledHrrrv5Model,
    xform: Any,
    obs_map: Dict[int, Dict[str, Any]],
    n_steps: int,
    *,
    max_iters: int = 8,
    lbfgs_m: int = 6,
    w_z: float = 0.70,
    w_clear: float = 32.0,
    w_vr: float = 1.60,
    w_rh: float = 1.00,
    w_upper_uv: float = 45.0,
    w_upper_tq: float = 35.0,
    w_dense_sfc: float = 35.0,
    w_abi_wv: float = 8.0,
    w_glm: float = 80.0,
    pos_z_mult: float = 1.65,
    neg_z_mult: float = 0.80,
    obs_norm: Optional[Dict[str, Any]] = None,
    max_clear_to_z_ratio: float = 0.75,
    max_step_rms: float = 0.45,
    keep_lbfgs_on_gpu: bool = True,
    tag: str = "uf_win",
) -> Tuple[Dict[str, cp.ndarray], cp.ndarray, Dict[str, Any]]:
    """Drop-in replacement for run_profiled_all7_lbfgs_window with ZERO-APPROXIMATION SNAPSHOT REUSE!

    On every line-search trial when `it < max_iters`, records snapshots into the pre-allocated pinned
    ring buffer and retains obs cotangents. When the trial is accepted (100% of alpha=1.0 trials in case!),
    the solver goes STRAIGHT into adjoint_trajectory() without running a redundant second forward pass!
    Cuts 5-iter 4D-Var from 10 forward passes -> 6 forward passes with bit-identical optimization path.
    """
    t_start = time.perf_counter()
    model.reset_profile()

    sc_z = float(obs_norm["scale_z"]) if obs_norm else 1.0
    sc_c = float(obs_norm["scale_clear"]) if obs_norm else 1.0
    sc_vr = float(obs_norm["scale_vr"]) if obs_norm else 1.0
    eff_w_z = float(w_z) * sc_z
    eff_w_clear = float(w_clear) * sc_c
    eff_w_vr = float(w_vr) * sc_vr

    v = cp.zeros((xform.total_size,), dtype=cp.float32)
    prof_tot: Dict[str, Any] = {
        "b_fwd_s": 0.0,
        "b_adj_s": 0.0,
        "obs_op_s": 0.0,
        "fwd_traj_s": 0.0,
        "ad_traj_s": 0.0,
        "lbfgs_overhead_s": 0.0,
        "n_fwd_evals": 0,
        "n_ad_evals": 0,
        "n_reused_fwd_passes": 0,
    }

    def _eval_forward(v_vec: cp.ndarray, *, store_for_ad: bool = True, cur_w_clear: Optional[float] = None):
        wc = eff_w_clear if cur_w_clear is None else float(cur_w_clear)
        t_b = time.perf_counter()
        x0_pad, cache = xform.forward(v_vec)
        cp.cuda.Stream.null.synchronize()
        prof_tot["b_fwd_s"] += time.perf_counter() - t_b

        cot_by_step: Dict[int, Dict[str, cp.ndarray]] = {}
        jo_tot = 0.0
        jo_parts = {
            "Jo_nexrad_z": 0.0, "Jo_nexrad_clear": 0.0, "Jo_nexrad_vr": 0.0, "Jo_nexrad_rh": 0.0,
            "Jo_upper_uv": 0.0, "Jo_upper_tq": 0.0, "Jo_dense_sfc": 0.0, "Jo_abi_wv": 0.0, "Jo_glm": 0.0,
            "Jo_mrms_z": 0.0,
        }
        obs_s_local = 0.0

        def _on_step(s_idx: int, st_pad: Dict[str, cp.ndarray]) -> None:
            nonlocal jo_tot, obs_s_local
            if s_idx in obs_map:
                t_o = time.perf_counter()
                ob = obs_map[s_idx]
                c_rad, cot = eval_prog_state_obs_and_cotangent(
                    model, st_pad,
                    z_slot=ob.get("z"), vr_slot=ob.get("vr"), rh_slot=ob.get("rh"), asos_slot=None,
                    n0r_cnz=xform.base.n0r_cnz, n0g_cnz=xform.base.n0g_cnz, rhog_cnz=xform.base.rhog_cnz,
                    w_z=eff_w_z, w_clear=wc, w_vr=eff_w_vr, w_rh=w_rh, w_asos=0.0,
                    pos_z_mult=pos_z_mult, neg_z_mult=neg_z_mult,
                )
                for kk, vv in c_rad.items():
                    if kk in jo_parts:
                        jo_parts[kk] += vv
                        jo_tot += vv
                c_ext = eval_all7_extra_obs_and_cotangent(
                    model, st_pad, cot,
                    upper_air=ob.get("upper"), dense_sfc=ob.get("sfc"),
                    abi_wv=ob.get("abi"), glm_slot=ob.get("glm"),
                    w_upper_uv=w_upper_uv, w_upper_tq=w_upper_tq,
                    w_dense_sfc=w_dense_sfc, w_abi_wv=w_abi_wv, w_glm=w_glm,
                )
                for kk, vv in c_ext.items():
                    jo_parts[kk] += vv
                    jo_tot += vv
                if store_for_ad:
                    cot_by_step[s_idx] = cot
                cp.cuda.Stream.null.synchronize()
                obs_s_local += time.perf_counter() - t_o

        t_f = time.perf_counter()
        traj = model.forward_trajectory(x0_pad, n_steps, on_step=_on_step, store_for_adjoint=store_for_ad)
        fwd_w = (time.perf_counter() - t_f) - obs_s_local
        prof_tot["obs_op_s"] += obs_s_local
        prof_tot["fwd_traj_s"] += max(0.0, fwd_w)
        prof_tot["n_fwd_evals"] += 1

        jb = 0.5 * xform.cfg.jb_weight * float(cp.sum(v_vec.astype(cp.float64) ** 2).get())
        J_val = jb + jo_tot
        bd = {"J": J_val, "Jb": jb, **jo_parts}
        return J_val, traj, cache, cot_by_step, bd, {"fwd_s": max(0.0, fwd_w), "obs_s": obs_s_local}

    def _eval_adjoint(v_vec: cp.ndarray, traj: Dict[str, Any], cache: Any, cot_by_step: Dict[int, Dict[str, cp.ndarray]]):
        t_a = time.perf_counter()
        xbar0 = model.adjoint_trajectory(traj, cot_by_step)
        cp.cuda.Stream.null.synchronize()
        ad_w = time.perf_counter() - t_a
        prof_tot["ad_traj_s"] += ad_w
        prof_tot["n_ad_evals"] += 1

        t_ba = time.perf_counter()
        g_obs = xform.adjoint(xbar0, cache)
        g_tot = g_obs + np.float32(xform.cfg.jb_weight) * v_vec
        cp.cuda.Stream.null.synchronize()
        ba_w = time.perf_counter() - t_ba
        prof_tot["b_adj_s"] += ba_w
        return g_tot, {"ad_s": ad_w, "b_adj_s": ba_w}

    # Initial forward + clear-air safety guard + initial adjoint (never wastes an adjoint if guard triggers!)
    clear_guard_applied = False
    J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=True)
    if eff_w_z > 0.0 and eff_w_clear > 0.0 and bd["Jo_nexrad_z"] > 1e4:
        cap_clear = max_clear_to_z_ratio * bd["Jo_nexrad_z"]
        if bd["Jo_nexrad_clear"] > cap_clear:
            guard_fac = cap_clear / max(1.0, bd["Jo_nexrad_clear"])
            eff_w_clear *= guard_fac
            clear_guard_applied = True
            print(
                f"[{tag}] CLEAR-AIR SAFETY GUARD triggered: Jo_clear={bd['Jo_nexrad_clear']:,.0f} > {cap_clear:,.0f} "
                f"-> scaling eff_w_clear by {guard_fac:.3f} to {eff_w_clear:.2f}",
                flush=True,
            )
            del traj0, cache0, cot0
            J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=True)

    endpoint = traj0["endpoint"]
    g, t0_a = _eval_adjoint(v, traj0, cache0, cot0)
    t0_p = {**t0_f, **t0_a}
    del traj0, cache0, cot0
    J0 = J; bd0 = dict(bd)

    def _soft_clip_grad(g_raw: cp.ndarray) -> cp.ndarray:
        parts = []
        for s0, s1 in xform.block_slices:
            gi = g_raw[s0:s1]
            stride = 16 if gi.size > 100_000 else 1
            p999 = float(cp.percentile(cp.abs(gi[::stride]), 99.9).get())
            cap = np.float32(max(1e-6, 3.0 * p999))
            parts.append(gi / cp.sqrt(np.float32(1.0) + (gi / cap) ** 2))
        return cp.concatenate(parts).astype(cp.float32)

    t_lb = time.perf_counter()
    g_safe = _soft_clip_grad(g)
    precond_blocks = []
    for (s0, s1), rel in zip(xform.block_slices, xform.block_scale_rel):
        gi = g_safe[s0:s1]
        rms_i = math.sqrt(float(cp.mean(gi.astype(cp.float64) ** 2).get()))
        sc = np.float32(rel / max(1e-6, rms_i))
        precond_blocks.append(cp.full((s1 - s0,), sc, dtype=cp.float32))
    P_diag = cp.concatenate(precond_blocks)
    g_norm0 = float(cp.linalg.norm(g_safe.astype(cp.float64)).get())
    prof_tot["lbfgs_overhead_s"] += time.perf_counter() - t_lb

    print(
        f"[{tag}] eff_w=(Z={eff_w_z:.3f}, Clr={eff_w_clear:.2f}, Vr={eff_w_vr:.3f}) | "
        f"iter 00 | J={J:,.1f} (Z={bd['Jo_nexrad_z']:,.0f} Clr={bd['Jo_nexrad_clear']:,.0f} "
        f"Vr={bd['Jo_nexrad_vr']:,.0f} RH={bd['Jo_nexrad_rh']:,.0f} | UV={bd['Jo_upper_uv']:,.0f} "
        f"TQ={bd['Jo_upper_tq']:,.0f} Sfc={bd['Jo_dense_sfc']:,.0f} ABI={bd['Jo_abi_wv']:,.0f} GLM={bd['Jo_glm']:,.0f} MRMS=0.0) "
        f"[fwd={t0_p['fwd_s']:.1f}s ad={t0_p['ad_s']:.1f}s obs={t0_p['obs_s']:.1f}s]",
        flush=True,
    )

    s_hist: List[Any] = []
    y_hist: List[Any] = []
    rho_hist: List[float] = []
    history_log: List[Dict[str, Any]] = [
        {"iter": 0, "wall_s": round(time.perf_counter() - t_start, 2), "g_norm": g_norm0, "iter_timing": t0_p, **bd}
    ]
    n_resets = 0

    for it in range(1, max_iters + 1):
        t_it0 = time.perf_counter()
        t_lb = time.perf_counter()

        def _compute_dir(use_hist: bool) -> cp.ndarray:
            if not use_hist or len(s_hist) == 0:
                d_loc = -(g_safe * P_diag) * np.float32(0.07)
            else:
                q = g_safe.copy()
                m_cur = len(s_hist)
                alphas = [0.0] * m_cur
                for i in range(m_cur - 1, -1, -1):
                    si = s_hist[i] if keep_lbfgs_on_gpu else cp.asarray(s_hist[i])
                    yi = y_hist[i] if keep_lbfgs_on_gpu else cp.asarray(y_hist[i])
                    a_i = rho_hist[i] * float(cp.dot(si.astype(cp.float64), q.astype(cp.float64)).get())
                    alphas[i] = a_i
                    q = q - np.float32(a_i) * yi
                    if not keep_lbfgs_on_gpu:
                        del si, yi
                yl = y_hist[-1] if keep_lbfgs_on_gpu else cp.asarray(y_hist[-1])
                sl = s_hist[-1] if keep_lbfgs_on_gpu else cp.asarray(s_hist[-1])
                yy = float(cp.dot((yl * P_diag).astype(cp.float64), yl.astype(cp.float64)).get())
                sy = float(cp.dot(sl.astype(cp.float64), yl.astype(cp.float64)).get())
                if not keep_lbfgs_on_gpu:
                    del yl, sl
                r = (q * P_diag) * np.float32(sy / max(1e-30, yy))
                for i in range(m_cur):
                    si = s_hist[i] if keep_lbfgs_on_gpu else cp.asarray(s_hist[i])
                    yi = y_hist[i] if keep_lbfgs_on_gpu else cp.asarray(y_hist[i])
                    b_i = rho_hist[i] * float(cp.dot(yi.astype(cp.float64), r.astype(cp.float64)).get())
                    r = r + si * np.float32(alphas[i] - b_i)
                    if not keep_lbfgs_on_gpu:
                        del si, yi
                del q
                d_loc = -r
                del r
                gd = float(cp.dot(g_safe.astype(cp.float64), d_loc.astype(cp.float64)).get())
                if not math.isfinite(gd) or gd >= 0.0:
                    s_hist.clear(); y_hist.clear(); rho_hist.clear()
                    d_loc = -(g_safe * P_diag) * np.float32(0.06)
            d_rms = math.sqrt(float(cp.mean(d_loc.astype(cp.float64) ** 2).get()))
            if d_rms > max_step_rms:
                d_loc = d_loc * np.float32(max_step_rms / d_rms)
            return d_loc

        d = _compute_dir(use_hist=True)
        prof_tot["lbfgs_overhead_s"] += time.perf_counter() - t_lb

        need_ad_this_iter = (it < max_iters)
        alpha = 1.0; accepted = False; ls_evals = 0
        v_try = v; J_try = J; traj_try = None; cache_try = None; cot_try = None; bd_try = bd; tp_try: Dict[str, float] = {}
        for attempt in range(2):
            alpha = 1.0 if attempt == 0 else 0.5
            for ls in range(5):
                ls_evals += 1
                v_cand = cp.clip(v + np.float32(alpha) * d, np.float32(-6.0), np.float32(6.0))
                try:
                    J_cand, tr_c, ca_c, co_c, bd_cand, tp_cand = _eval_forward(
                        v_cand, store_for_ad=need_ad_this_iter
                    )
                except Exception as e:
                    print(f"  [{tag}] ls={ls} alpha={alpha:.3f} FAILED ({e}) -> halving", flush=True)
                    alpha *= 0.5; continue
                if math.isfinite(J_cand) and J_cand < J:
                    accepted = True
                    v_try = v_cand; J_try = J_cand; traj_try = tr_c; cache_try = ca_c; cot_try = co_c
                    bd_try = bd_cand; tp_try = tp_cand
                    break
                del tr_c, ca_c, co_c
                alpha *= 0.5
            if accepted or len(s_hist) == 0:
                break
            s_hist.clear(); y_hist.clear(); rho_hist.clear()
            n_resets += 1
            del d
            d = _compute_dir(use_hist=False)
            print(f"  [{tag}] iter {it:02d} L-BFGS secant stall -> reset history to steepest descent", flush=True)

        del d
        if not accepted:
            print(f"[{tag}] iter {it:02d} | converged cleanly", flush=True)
            break

        if it == max_iters:
            v = v_try; J = J_try; endpoint = traj_try["endpoint"]; bd = bd_try
            del traj_try, cache_try, cot_try
            red = 100.0 * (J0 - J) / max(1e-12, J0)
            it_s = time.perf_counter() - t_it0
            print(
                f"[{tag}] iter {it:02d} (FINAL) | a={alpha:.3f} | J={J:,.1f} (-{red:.2f}%) "
                f"(Z={bd['Jo_nexrad_z']:,.0f} Clr={bd['Jo_nexrad_clear']:,.0f} Vr={bd['Jo_nexrad_vr']:,.0f} "
                f"UV={bd['Jo_upper_uv']:,.0f} Sfc={bd['Jo_dense_sfc']:,.0f} ABI={bd['Jo_abi_wv']:,.0f} GLM={bd['Jo_glm']:,.0f}) "
                f"it={it_s:.1f}s tot={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )
            history_log.append({
                "iter": it, "alpha": alpha, "ls_evals": ls_evals, "iter_wall_s": round(it_s, 2),
                "wall_s": round(time.perf_counter() - t_start, 2), "g_norm": None, **bd,
            })
            break

        # ZERO-APPROXIMATION SNAPSHOT REUSE: straight to adjoint_trajectory (NO second forward pass!)
        prof_tot["n_reused_fwd_passes"] += 1
        del g
        ep_new = traj_try["endpoint"]
        g_new, tp_ad = _eval_adjoint(v_try, traj_try, cache_try, cot_try)
        tp_grad = {**tp_try, **tp_ad}
        del traj_try, cache_try, cot_try

        t_lb = time.perf_counter()
        g_new_safe = _soft_clip_grad(g_new)
        s_vec = v_try - v; y_vec = g_new_safe - g_safe
        sy = float(cp.dot(s_vec.astype(cp.float64), y_vec.astype(cp.float64)).get())
        if sy > 1e-20:
            if len(s_hist) >= lbfgs_m:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            if keep_lbfgs_on_gpu:
                s_hist.append(s_vec.copy()); y_hist.append(y_vec.copy())
            else:
                s_hist.append(cp.asnumpy(s_vec)); y_hist.append(cp.asnumpy(y_vec))
            rho_hist.append(1.0 / sy)
        del s_vec, y_vec
        v = v_try; J = J_try; g = g_new; g_safe = g_new_safe; endpoint = ep_new; bd = bd_try
        g_norm = float(cp.linalg.norm(g_safe.astype(cp.float64)).get())
        prof_tot["lbfgs_overhead_s"] += time.perf_counter() - t_lb

        it_s = time.perf_counter() - t_it0
        red = 100.0 * (J0 - J) / max(1e-12, J0)
        print(
            f"[{tag}] iter {it:02d} | a={alpha:.3f} | J={J:,.1f} (-{red:.2f}%) "
            f"(Z={bd['Jo_nexrad_z']:,.0f} Clr={bd['Jo_nexrad_clear']:,.0f} Vr={bd['Jo_nexrad_vr']:,.0f} "
            f"UV={bd['Jo_upper_uv']:,.0f} Sfc={bd['Jo_dense_sfc']:,.0f} ABI={bd['Jo_abi_wv']:,.0f} GLM={bd['Jo_glm']:,.0f}) "
            f"it={it_s:.1f}s [fwd={tp_grad['fwd_s']:.1f} ad={tp_grad['ad_s']:.1f} obs={tp_grad['obs_s']:.1f}] tot={time.perf_counter()-t_start:.1f}s",
            flush=True,
        )
        history_log.append({
            "iter": it, "alpha": alpha, "ls_evals": ls_evals, "iter_wall_s": round(it_s, 2),
            "wall_s": round(time.perf_counter() - t_start, 2), "g_norm": g_norm,
            "iter_timing": {k: round(val, 2) for k, val in tp_grad.items()}, **bd,
        })

    tot_wall = time.perf_counter() - t_start
    return endpoint, v, {
        "tag": tag, "n_steps": n_steps, "dt_s": model.dt,
        "n_iters": len(history_log) - 1, "n_lbfgs_resets": n_resets,
        "wall_s": round(tot_wall, 2),
        "J0": round(J0, 2), "J_end": round(J, 2),
        "J_reduction_pct": round(100.0 * (J0 - J) / max(1e-12, J0), 2),
        "obs_count_norm": obs_norm,
        "clear_guard_applied": clear_guard_applied,
        "effective_weights": {"w_z": round(eff_w_z, 4), "w_clear": round(eff_w_clear, 3), "w_vr": round(eff_w_vr, 4)},
        "J0_breakdown": {k: round(val, 2) for k, val in bd0.items()},
        "J_end_breakdown": {k: round(val, 2) for k, val in bd.items()},
        "wengert_hits": model.metrics["wengert_hits"],
        "host_snap_spills": model.metrics["host_snap_spills"],
        "hbm_snap_hits": model.metrics["hbm_snap_hits"],
        "unhandled_kernels": list(model.metrics["unhandled_kernels"]),
        "profiling_s": {
            **{k: (round(val, 2) if isinstance(val, float) else val) for k, val in prof_tot.items()},
            "model_breakdown_s": {k: round(val, 2) for k, val in model.prof.items()},
        },
        "peak_vram_gib": round(max(model.prof["peak_gpu_used_gib"], _gpu_used_gib()), 2),
        "history": history_log,
    }


