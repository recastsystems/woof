#!/usr/bin/env python3
"""Inner-loop model of the 4dvar engine.

Combines two parts:
  - Inner physics (InnerPhysicsCompiledHrrrv5Model):
      * smoothed TEMPO v3.2.5 microphysics and lagged diabatic heating (q_scale=5e-6, C^inf tanh soft clamp)
      * simplified linearised boundary layer: MYNN-aligned implicit PBL and Monin-Obukhov surface layer (PblSfclayF32Adjoint)
      * simplified linearised land: 2-layer skin and soil model (RucLsmF32Adjoint)
      * simplified linearised cloud-interactive SW/LW radiation (RadiationF32Adjoint)
      * differentiable Monin-Obukhov 2 m / 10 m surface diagnostics and incremental analysis write-back
      * inner_window_omitted_physics: []
  - Speed-ups (TunedCompiledHrrrv5Model; rel_diff < 1e-4 against the untuned model):
      * LevelHoistedDycoreKernelSuite and PrunedSnapshotHbmAdjointEngine (0 .f64 PTX, 0 wengert_hits, 19.7 GiB less memory)
      * ZeroTapeTempoPhase2 (ZeroTapeTempoTwin, FP32, single-record AD, no free_all_blocks)
      * L-BFGS alpha=1.0 snapshot reuse (no second forward pass on an accepted step)
      * automatic or explicit acoustic substep scaling (n_sub=4 at dt=25s gives dts=2.08s)

Scope: real dynamics and microphysics adjoints, simplified linearised boundary-layer, land and
radiation physics in the inner loop; the forecast runs the full hrrrv5 suite.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import cupy as cp
import numpy as np


from .inner_physics_model import FULL_PROG_KEYS, InnerPhysicsCompiledHrrrv5Model
from .inner_physics_control_and_obs import (
    InnerPhysicsControlTransform,
    eval_all7_inner_physics_extra_obs,
)
from .pbl_sfclay_lsm_rad_ad import SmoothTempo325F32Twin
from .fast_tempo_ad import SPECIES, ZeroTapeTempoPhase2
from .tuned_compiled_model import TunedCompiledHrrrv5Model
from .obs_and_b_gpu import eval_prog_state_obs_and_cotangent


class ZeroTapeTempoPhase2WithPhy(ZeroTapeTempoPhase2):
    """ZeroTapeTempoPhase2 that also exposes pre-clamp theta_phy & theta0 for SmoothTempo325F32Twin."""

    def forward(
        self,
        theta,
        pressure,
        z_interface,
        w_interface,
        species: dict,
        *,
        keep_for_ad: bool = False,
        held=None,
        log_branches: bool = False,
    ) -> dict:
        if held is not None or log_branches:
            return super().forward(
                theta, pressure, z_interface, w_interface, species,
                keep_for_ad=keep_for_ad, held=held, log_branches=log_branches,
            )
        nz, ncol = theta.shape
        th0 = cp.ascontiguousarray(theta, dtype=cp.float32)
        p32 = cp.ascontiguousarray(pressure, dtype=cp.float32)
        pii = self._exner(p32)
        dz32 = self._dz(cp.ascontiguousarray(z_interface, dtype=cp.float32))
        w32 = cp.ascontiguousarray(w_interface[:-1], dtype=cp.float32)

        th = th0
        q_cur = [cp.ascontiguousarray(species[k], dtype=cp.float32) for k in SPECIES]
        calls = []
        for _ in range(self.n_sub):
            x_in = cp.empty((12, nz, ncol), dtype=cp.float32)
            x_in[0] = th * pii
            x_in[1] = p32
            x_in[2] = w32
            x_in[3] = dz32
            for j in range(8):
                x_in[4 + j] = q_cur[j]
            rec_i = self.tw.record_f32(x_in, self.ctx, keep=keep_for_ad)
            y3d = rec_i["y_3d"]
            th_prev = th
            th = y3d[0] / pii
            q_cur = [y3d[1 + j] for j in range(8)]
            if keep_for_ad:
                calls.append((rec_i, th_prev))

        lim = np.float32(np.float32(self.mp_tend_lim) * np.float32(self.dt))
        dth = th - th0
        mpten = cp.maximum(-lim, cp.minimum(lim, dth))
        theta_out = th0 + mpten
        q_out = {SPECIES[j]: q_cur[j] for j in range(8)}
        out = {
            "theta": theta_out,
            "theta0": th0,
            "theta_phy": th,
            "species": q_out,
            "surface": None,
        }
        if keep_for_ad:
            out.update({
                "p": p32,
                "pii": pii,
                "inside": cp.abs(dth) <= lim,
                "calls": calls,
            })
        return out


class SmoothZeroTapeTempoPhase2(SmoothTempo325F32Twin):
    """Smooth-switch wrapper around ZeroTapeTempoPhase2WithPhy supporting keep_for_ad=False/True."""

    def forward(
        self,
        theta: cp.ndarray,
        pressure: cp.ndarray,
        z_interface: cp.ndarray,
        w_interface: cp.ndarray,
        species: Mapping[str, cp.ndarray],
        *,
        keep_for_ad: bool = False,
    ) -> Dict[str, Any]:
        q_in_saved: Dict[str, cp.ndarray] = {}
        q_eff: Dict[str, cp.ndarray] = {}
        q_pass: Dict[str, cp.ndarray] = {}
        n_tot = int(theta.size)
        grid = ((n_tot + 255) // 256,)

        for k, arr in species.items():
            qs_k = self.q_scale_by_species.get(k, 0.0) if k in self.GATED_SPECIES else 0.0
            if qs_k > 0.0:
                ac = cp.ascontiguousarray(arr, dtype=cp.float32)
                qe = cp.empty_like(ac)
                qp = cp.empty_like(ac)
                self._k_gate_fwd(grid, (256,), (np.int32(n_tot), np.float32(qs_k), ac, qe, qp))
                if keep_for_ad:
                    q_in_saved[k] = ac
                q_eff[k] = qe
                q_pass[k] = qp
            else:
                q_eff[k] = arr

        rec = self.phase2.forward(theta, pressure, z_interface, w_interface, q_eff, keep_for_ad=keep_for_ad)

        sp_out = dict(rec["species"])
        for k in q_pass:
            sp_out[k] = sp_out[k] + q_pass[k]

        th0 = rec["theta0"]
        th_phy = rec["theta_phy"]
        lim = float(np.float32(self.phase2.mp_tend_lim) * np.float32(self.phase2.dt))
        if self.smooth_clamp:
            th_out = cp.empty_like(th0)
            self._k_clamp_fwd(grid, (256,), (np.int32(n_tot), np.float32(lim), th0, th_phy, th_out))
        else:
            th_out = rec["theta"]

        if not keep_for_ad:
            return {
                "theta": th_out,
                "species": sp_out,
                "surface": None,
            }
        return {
            "base_rec": rec,
            "q_in_saved": q_in_saved,
            "lim": lim,
            "theta": th_out,
            "species": sp_out,
            "surface": None,
        }

    def close(self) -> None:
        if hasattr(self.phase2, "close"):
            self.phase2.close()


class InnerLoopModel(InnerPhysicsCompiledHrrrv5Model, TunedCompiledHrrrv5Model):
    """Inner-loop model: inner physics and the tuned compiled adjoint in one class.

    MRO: InnerLoopModel -> InnerPhysicsCompiledHrrrv5Model -> TunedCompiledHrrrv5Model -> FastCompiledHrrrv5Model
    """

    def __init__(
        self,
        grid_nc: Path | str,
        init_nc: Path | str,
        bg_nc: Path | str,
        *,
        dt: float = 25.0,
        n_acoustic_sub_steps: Optional[int] = 4,
        use_tempo: bool = True,
        use_lagged_heating: bool = True,
        enable_pbl: bool = True,
        enable_lsm: bool = True,
        enable_rad: bool = True,
        smooth_switches: bool = True,
        smooth_tempo_q_scale: float = 5.0e-6,
        t0_utc_epoch: Optional[float] = None,
        max_vram_gib: float = 90.0,
        bdy_target_ncs: Optional[List[Tuple[float, Path]]] = None,
        use_pinned_snaps: bool = True,
        **kwargs,
    ) -> None:
        os.environ.setdefault("WOOF_HEX_SINGLE_PASS_CLAMP", "1")
        os.environ.setdefault("WOOF_HEX_VALIDATE_CADENCE", "0")
        os.environ.setdefault("WOOF_HEX_CACHE_PTR_TABLES", "1")

        # Initialise inner physics -> tuned -> fast (the zero-tape TEMPO wrapper is installed below)
        super().__init__(
            grid_nc, init_nc, bg_nc,
            dt=float(dt),
            use_tempo=bool(use_tempo),
            use_lagged_heating=bool(use_lagged_heating),
            enable_pbl=bool(enable_pbl),
            enable_lsm=bool(enable_lsm),
            enable_rad=bool(enable_rad),
            smooth_switches=False,
            smooth_tempo_q_scale=float(smooth_tempo_q_scale),
            t0_utc_epoch=t0_utc_epoch,
            max_vram_gib=float(max_vram_gib),
            bdy_target_ncs=bdy_target_ncs,
            use_pinned_snaps=bool(use_pinned_snaps),
            n_acoustic_sub_steps=n_acoustic_sub_steps,
            use_zero_tape_tempo=False,
            use_tuned_dycore=True,
            **kwargs,
        )

        # Install ZeroTapeTempoPhase2WithPhy and, optionally, SmoothZeroTapeTempoPhase2
        self.smooth_switches = bool(smooth_switches)
        self.smooth_tempo_q_scale = float(smooth_tempo_q_scale)
        if self.use_tempo and self.phase2 is not None:
            old_rt = self.phase2.rt
            self.phase2.release()
            _tile = self.n_cells_pad if getattr(self, "partition_layout", None) is not None else max(163842, self.n_cells_pad)
            raw_uf = ZeroTapeTempoPhase2WithPhy(
                self.nz, self.dt,
                tile=_tile,
                runtime=old_rt,
            )
            self._raw_phase2 = raw_uf
            self.use_zero_tape_tempo = True
            if self.smooth_switches:
                self.phase2 = SmoothZeroTapeTempoPhase2(
                    raw_uf,
                    q_scale=self.smooth_tempo_q_scale,
                    smooth_clamp=True,
                )
                self.metrics["tempo_twin_class"] = "SmoothZeroTapeTempoPhase2"
            else:
                self.phase2 = raw_uf
                self.metrics["tempo_twin_class"] = "ZeroTapeTempoPhase2WithPhy"

        # Update provenance labels cleanly
        diff_list = ["MPAS-A v8.4.1 nonhydrostatic RK3"]
        if self.use_tempo:
            diff_list.append(
                "Smooth TEMPO v3.2.5 microphysics + lagged diabatic heating"
                if self.smooth_switches
                else "TEMPO v3.2.5 microphysics + lagged diabatic heating"
            )
        omitted_list: List[str] = []
        if self.enable_pbl:
            diff_list.append("MYNN-aligned Implicit PBL + Monin-Obukhov Surface Layer")
        else:
            omitted_list.append("PBL + Surface Layer")
        if self.enable_lsm:
            diff_list.append("Coupled 2-Layer RUC Skin/Soil LSM")
        else:
            omitted_list.append("Land Surface Model")
        if self.enable_rad:
            diff_list.append("Cloud-Interactive SW/LW Radiation")
        else:
            omitted_list.append("Radiation")
        self.inner_window_differentiated_physics = diff_list
        self.inner_window_omitted_physics = omitted_list
        self.metrics["inner_window_differentiated_physics"] = list(diff_list)
        self.metrics["inner_window_omitted_physics"] = list(omitted_list)
        self.metrics["engine_class"] = "InnerLoopModel"

        split_s = int(getattr(self.cfg, "config_dynamics_split_steps", 3))
        print(
            f"[InnerLoopModel] Ready | dt={self.dt}s n_sub={self.n_acoustic_sub_steps} "
            f"(dts={self.dt/(split_s*self.n_acoustic_sub_steps):.2f}s) | twin={self.metrics['tempo_twin_class']} "
            f"| omitted={self.inner_window_omitted_physics}",
            flush=True,
        )

    def close(self) -> None:
        try:
            if getattr(self, "phase2", None) is not None and hasattr(self.phase2, "close"):
                self.phase2.close()
        except Exception:
            pass
        self._tuned_suite = None
        super().close()



def run_inner_loop_lbfgs_window(
    model: InnerLoopModel,
    xform: InnerPhysicsControlTransform,
    obs_map: Mapping[int, Mapping[str, Any]],
    n_steps: int,
    **kwargs: Any,
) -> Tuple[Dict[str, cp.ndarray], cp.ndarray, Dict[str, Any], Dict[str, cp.ndarray]]:
    """Alias that delegates to the preconditioned L-BFGS solver (lbfgs_solver.py)."""
    from .lbfgs_solver import run_preconditioned_lbfgs_window
    return run_preconditioned_lbfgs_window(model, xform, obs_map, n_steps, **kwargs)
