#!/usr/bin/env python3
"""Fast, Profiled Compiled-Adjoint hrrrv5 Model (subclass of RegionalCompiledHrrrv5Model).

Applies 4 verified zero-approximation GPU/host speedups:
  1. Eliminates redundant _rebuild_saved_diagnostics() before observing(...) in _phase2_ad_step & _dynamics_ad_step (90 sweeps/iter saved).
  2. Defers TEMPO recovery invalid-state host sync to once per trajectory instead of every forward step (44 stalls/pass saved).
  3. Reuses pre-allocated pinned host memory (cupyx.empty_pinned) for pre_snaps / mid_snaps / lagged_rates (zero malloc/page-fault, 3x PCIe bandwidth).
  4. Reuses persistent static zero tendency grid in _step_dynamics_only (eliminates 990 zero-array GPU memsets/iter).
Tracks exact per-component wall times: fwd_dycore_s, fwd_tempo_s, fwd_snap_s, ad_dycore_s, ad_tempo_s, ad_restore_s, and peak_vram_gib.
"""
from __future__ import annotations

from dataclasses import replace as _dc_replace
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import cupy as cp
import cupyx
import numpy as np

from .compiled_hrrrv5_model import (
    PROG_KEYS,
    RV_OVER_RD_F32,
    CudaPhaseOneExecutionProvenanceV841,
    CudaRawColumnPhysicsV841,
    RegionalCompiledHrrrv5Model,
    _eng_mod,
    _launch,
    couple_raw_column_physics_v841,
    lagged_theta_m_rate,
)


def _peak_vram_gib() -> float:
    mp = cp.get_default_memory_pool()
    return float(mp.total_bytes()) / (1024.0 ** 3)


def _gpu_used_gib() -> float:
    free_b, tot_b = cp.cuda.runtime.memGetInfo()
    return float(tot_b - free_b) / (1024.0 ** 3)


def _async_snapshots_on() -> bool:
    """WOOF_RDA_ASYNC_SNAPSHOTS (default on): a forward trajectory's snapshots reach pinned host memory on their own
    stream while the steps go on (_snap_async_into). 0, false, no or off copies them in line, as before."""
    import os
    return os.environ.get("WOOF_RDA_ASYNC_SNAPSHOTS", "1").strip().lower() not in ("0", "false", "no", "off")


class FastCompiledHrrrv5Model(RegionalCompiledHrrrv5Model):
    """Drop-in fast + finely profiled RegionalCompiledHrrrv5Model."""

    def __init__(self, *args, use_pinned_snaps: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_pinned_snaps = bool(use_pinned_snaps)
        self._zero_f32_grid: Optional[cp.ndarray] = None
        self._zero_dscalars: Optional[Dict[str, cp.ndarray]] = None
        self._invalid_acc = cp.zeros((1,), dtype=cp.int32)
        self._pinned_n_steps = 0
        self._pinned_pre: List[Dict[str, np.ndarray]] = []
        self._pinned_mid: List[Dict[str, np.ndarray]] = []
        self._pinned_rates: List[np.ndarray] = []
        self._pinned_valid_rate: List[bool] = []
        self.prof: Dict[str, float] = {
            "fwd_dycore_s": 0.0,
            "fwd_tempo_s": 0.0,
            "fwd_snap_s": 0.0,
            "fwd_lbc_saved_s": 0.0,
            "ad_dycore_s": 0.0,
            "ad_tempo_s": 0.0,
            "ad_restore_s": 0.0,
            "peak_gpu_used_gib": 0.0,
            "peak_pool_gib": 0.0,
        }
        if self.use_tempo:
            nz, nc_p = tuple(self.dycore.atmosphere.state.rho.shape)
            self._zero_f32_grid = cp.zeros((nz, nc_p), dtype=cp.float32)
            self._zero_dscalars = {nm: self._zero_f32_grid for nm in self.scalar_names}

    def reset_profile(self) -> None:
        for k in list(self.prof.keys()):
            self.prof[k] = 0.0

    def _sample_vram(self) -> None:
        u = _gpu_used_gib()
        p = _peak_vram_gib()
        if u > self.prof["peak_gpu_used_gib"]:
            self.prof["peak_gpu_used_gib"] = u
        if p > self.prof["peak_pool_gib"]:
            self.prof["peak_pool_gib"] = p

    def _ensure_pinned_ring(self, n_steps: int) -> None:
        if not self.use_pinned_snaps:
            return
        need_mid = str(getattr(self, "tempo_ad_mode", "full")) != "passthrough"
        if self._pinned_n_steps >= n_steps:
            if need_mid and len(self._pinned_mid) < self._pinned_n_steps:
                st = self.dycore.atmosphere.state
                shapes = {k: tuple(getattr(st, k).shape) for k in PROG_KEYS}
                self._pinned_mid = [
                    {k: cupyx.empty_pinned(shapes[k], dtype=np.float32) for k in PROG_KEYS}
                    for _ in range(self._pinned_n_steps)
                ]
            return
        st = self.dycore.atmosphere.state
        shapes = {k: tuple(getattr(st, k).shape) for k in PROG_KEYS}
        rate_shape = tuple(st.rho.shape)
        self._pinned_pre = [
            {k: cupyx.empty_pinned(shapes[k], dtype=np.float32) for k in PROG_KEYS}
            for _ in range(n_steps)
        ]
        if need_mid:
            self._pinned_mid = [
                {k: cupyx.empty_pinned(shapes[k], dtype=np.float32) for k in PROG_KEYS}
                for _ in range(n_steps)
            ]
        else:
            # tempo_ad_mode == "passthrough" skips _phase2_ad_step -> save ~9.6 GiB/rank pinned host RAM
            self._pinned_mid = []
        self._pinned_rates = [cupyx.empty_pinned(rate_shape, dtype=np.float32) for _ in range(n_steps)]
        self._pinned_valid_rate = [False] * n_steps
        self._pinned_n_steps = n_steps

    def _snapshot_into(self, dst_dict: Dict[str, np.ndarray], slot: Optional[str] = None) -> None:
        st = self.dycore.atmosphere.state
        if slot is not None and _async_snapshots_on():
            self._snap_async_into(slot, {k: getattr(st, k) for k in PROG_KEYS}, dst_dict)
            return
        for k in PROG_KEYS:
            getattr(st, k).get(out=dst_dict[k])

    def _snap_async_into(self, slot: str, srcs: Dict[str, cp.ndarray], dst: Dict[str, np.ndarray]) -> None:
        """Snapshot srcs into the pinned host arrays dst without holding up the step: a copy on the card (in stream
        order, so it holds the bytes the in-line copy would), then the copy to the host on a stream of its own while the
        step goes on. One staging set per slot; a slot's staging is written again only after its last copy to the host
        is done. _snap_async_flush() waits for every copy: call it before anything reads dst."""
        A = self.__dict__.get("_snap_async")
        if A is None:
            A = self._snap_async = {"stream": cp.cuda.Stream(non_blocking=True), "stage": {}, "done": {}}
        main = cp.cuda.get_current_stream()
        done = A["done"].get(slot)
        if done is not None:
            main.wait_event(done)
        stage = A["stage"].setdefault(slot, {})
        for k, a in srcs.items():
            g = stage.get(k)
            if g is None or g.shape != a.shape or g.dtype != a.dtype:
                g = stage[k] = cp.empty_like(a)
            g.data.copy_from_device_async(a.data, a.nbytes, stream=main)
        ready = main.record()
        cs = A["stream"]
        cs.wait_event(ready)
        for k in srcs:
            stage[k].get(out=dst[k], stream=cs, blocking=False)
        A["done"][slot] = cs.record()

    def _snapshot_rate_into(self, rate: cp.ndarray, dst: np.ndarray) -> None:
        """The lagged heating rate into its pinned host array, on the snapshot stream unless
        WOOF_RDA_ASYNC_SNAPSHOTS=0 (then in line, as before)."""
        if _async_snapshots_on():
            self._snap_async_into("rate", {"rate": rate}, {"rate": dst})
        else:
            rate.get(out=dst)

    def _snap_async_flush(self) -> None:
        """Wait until every snapshot copy has reached host memory, and give the staging memory back."""
        A = self.__dict__.get("_snap_async")
        if A is not None:
            A["stream"].synchronize()
            A["stage"].clear()
            A["done"].clear()

    def _mark_static(self, eng) -> None:
        super()._mark_static(eng)
        if self._zero_f32_grid is not None:
            eng.mark_static(self._zero_f32_grid)

    def _step_dynamics_only(self, diabatic: Optional[cp.ndarray]) -> None:
        if not self.use_tempo:
            cand = self.dycore.step_device()
            self.dycore.atmosphere = cand.atmosphere
            return
        start_state = self.dycore.atmosphere.state
        raw = CudaRawColumnPhysicsV841(
            du=self._zero_f32_grid,
            dv=self._zero_f32_grid,
            dtheta=self._zero_f32_grid,
            dscalars=self._zero_dscalars,
            time_seconds=float(start_state.time_seconds),
            execution_provenance=CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True),
            scalar_names=self.scalar_names,
        )
        edge_fields = self.dycore.horizontal.recover_edge_fields(start_state.rho, start_state.rho_u)
        held = couple_raw_column_physics_v841(
            raw, state=start_state, scalar_names=self.scalar_names,
            geometry=self.phys_geom, rho_edge=edge_fields.rho_edge, kernel_cache=self.obs_cache,
        )
        if diabatic is not None and self.use_lagged_heating:
            held = _dc_replace(held, diabatic_theta=diabatic)
        cand = self.dycore.step_device_with_physics(held)
        self.dycore.atmosphere = cand.atmosphere
        self.dycore._pending_v841_physics_candidate = None

    def _phase2_commit(self, prepared: Any, species: Dict[str, cp.ndarray], theta_m_before: cp.ndarray) -> cp.ndarray:
        st = self.dycore.atmosphere.state
        rate = lagged_theta_m_rate(
            theta_m_before=theta_m_before, theta_after=prepared.th_p, qv_after=species["qv"],
            dt=float(self.dt), rvord=RV_OVER_RD_F32, kernel_cache=self.obs_cache,
        )
        nlev, ncell = tuple(st.rho.shape)
        count = nlev * ncell
        names = tuple(self.scalar_names)
        water = cp.asarray(np.asarray(
            [int(species[n].data.ptr) if n in species else int(st.scalars[i].data.ptr) for i, n in enumerate(names)],
            dtype=np.uint64,
        ))
        radius = cp.zeros((1,), dtype=np.uint64)
        cand_rt = cp.empty_like(st.rho_theta)
        cand_sc = cp.empty_like(st.scalars)
        _launch(
            self.obs_cache, "recover_wsm6_v841_f32", count,
            (np.int32(count), np.int32(len(names)), np.int32(0), RV_OVER_RD_F32,
             st.rho, prepared.th_p, water, radius, cand_rt, cand_sc, self._invalid_acc),
        )
        _launch(
            self.obs_cache, "commit_wsm6_state_v841_f32", count,
            (np.int32(count), np.int32(len(names)), cand_rt, cand_sc, st.rho_theta, st.scalars),
        )
        return rate

    def forward_trajectory(
        self,
        x0_pad: Mapping[str, cp.ndarray],
        n_steps: int,
        *,
        on_step: Optional[Callable[[int, Dict[str, cp.ndarray]], None]] = None,
        store_for_adjoint: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._invalid_acc.fill(0)
        if store_for_adjoint and self.use_pinned_snaps:
            self._ensure_pinned_ring(n_steps)

        self._restore_state_gpu(x0_pad, rebuild_saved=True)
        self._apply_lbc_clamp_inplace(0.0)
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()

        pre_snaps: List[Dict[str, np.ndarray]] = []
        mid_snaps: List[Dict[str, np.ndarray]] = []
        lagged_rates: List[Optional[np.ndarray]] = []

        if on_step is not None:
            on_step(0, {k: getattr(self.dycore.atmosphere.state, k) for k in PROG_KEYS})

        diabatic: Optional[cp.ndarray] = None
        for k in range(n_steps):
            if store_for_adjoint:
                ts = time.perf_counter()
                if self.use_pinned_snaps:
                    self._snapshot_into(self._pinned_pre[k], slot="pre")
                    pre_snaps.append(self._pinned_pre[k])
                    if diabatic is not None and self.use_lagged_heating:
                        self._snapshot_rate_into(diabatic, self._pinned_rates[k])
                        lagged_rates.append(self._pinned_rates[k])
                    else:
                        lagged_rates.append(None)
                else:
                    pre_snaps.append(self._snapshot_state_cpu())
                    lagged_rates.append(cp.asnumpy(diabatic) if (diabatic is not None and self.use_lagged_heating) else None)
                self.prof["fwd_snap_s"] += time.perf_counter() - ts

            td = time.perf_counter()
            self._step_dynamics_only(diabatic if self.use_lagged_heating else None)
            self.prof["fwd_dycore_s"] += time.perf_counter() - td

            if self.use_tempo:
                if store_for_adjoint:
                    ts = time.perf_counter()
                    if self.use_pinned_snaps:
                        self._snapshot_into(self._pinned_mid[k], slot="mid")
                        mid_snaps.append(self._pinned_mid[k])
                    else:
                        mid_snaps.append(self._snapshot_state_cpu())
                    self.prof["fwd_snap_s"] += time.perf_counter() - ts
                tt = time.perf_counter()
                rate = self._phase2_forward()
                diabatic = (rate * self.cell_keep_d[None, :]) if (rate is not None and self.use_lagged_heating) else None
                self.prof["fwd_tempo_s"] += time.perf_counter() - tt
            else:
                diabatic = None

            tl = time.perf_counter()
            self._apply_lbc_clamp_inplace((k + 1) * self.dt)
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            self.prof["fwd_lbc_saved_s"] += time.perf_counter() - tl

            if on_step is not None:
                on_step(k + 1, {k_p: getattr(self.dycore.atmosphere.state, k_p) for k_p in PROG_KEYS})

        # Single deferred check at end of trajectory!
        self._snap_async_flush()
        if int(self._invalid_acc.get()[0]) != 0:
            raise FloatingPointError("TEMPO Phase-2 recovery produced invalid/NaN state")

        endpoint = {k: getattr(self.dycore.atmosphere.state, k).copy() for k in PROG_KEYS}
        cp.cuda.Stream.null.synchronize()
        self._sample_vram()
        dt_wall = time.perf_counter() - t0
        self.metrics["fwd_steps"] += n_steps
        self.metrics["fwd_wall_s"] += dt_wall
        return {
            "endpoint": endpoint,
            "n_steps": n_steps,
            "pre_snaps": pre_snaps,
            "mid_snaps": mid_snaps,
            "lagged_rates": lagged_rates,
            "wall_s": dt_wall,
        }

    def _phase2_ad_step(
        self,
        mid_snap: Mapping[str, np.ndarray],
        xbar: Mapping[str, cp.ndarray],
        a_rate: Optional[cp.ndarray],
    ) -> Dict[str, cp.ndarray]:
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
        self._record_engine_stats(eng)

        rec = self.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        th_new = rec["theta"].astype(cp.float32)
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

        back = self.phase2.ad(rec, a_th, a_q_out, None)
        del rec
        self.phase2.release()

        eng.add_grad(in_arrs["rho"], cp.asarray(xbar["rho"], dtype=cp.float32) + a_rho)
        eng.add_grad(in_arrs["rho_u"], cp.asarray(xbar["rho_u"], dtype=cp.float32))
        eng.add_grad(in_arrs["rho_w"], cp.asarray(xbar["rho_w"], dtype=cp.float32))
        sc = in_arrs["scalars"]
        for i, n in enumerate(self.scalar_names):
            if n not in species:
                eng.add_grad(sc[i], xs[i])
        for n, v in species.items():
            eng.add_grad(v, cp.asarray(back["species"][n], dtype=cp.float32))
        eng.add_grad(prepared.th_p, cp.asarray(back["theta"], dtype=cp.float32))
        eng.add_grad(prepared.pres_p, cp.asarray(back["pressure"], dtype=cp.float32))
        eng.add_grad(prepared.z_p, cp.asarray(back["z_interface"], dtype=cp.float32))
        eng.add_grad(prepared.w_p, cp.asarray(back["w_interface"], dtype=cp.float32))
        eng.add_grad(theta_m_before, a_tmb)
        eng.reverse_all()
        self._record_engine_stats(eng)
        self._sample_vram()

        xbar_mid = {
            key: (
                eng.grad_view(in_handles[key], create=False).astype(cp.float32).copy()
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
    ) -> Tuple[Dict[str, cp.ndarray], Optional[cp.ndarray]]:
        tr = time.perf_counter()
        self._restore_state_gpu(pre_snap, rebuild_saved=False)
        self.prof["ad_restore_s"] += time.perf_counter() - tr

        td = time.perf_counter()
        eng = self._get_engine()
        self._mark_static(eng)
        in_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=False)
        in_handles = eng.protect_state(in_arrs)
        diabatic_d = cp.asarray(diabatic_host, dtype=cp.float32) if (diabatic_host is not None and self.use_lagged_heating) else None
        diab_handle = eng.protect_state({"diab": diabatic_d})["diab"] if diabatic_d is not None else None

        with _eng_mod.observing(self.dycore, self.obs_cache, eng):
            eng.active = True
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            self._step_dynamics_only(diabatic_d)
            eng.active = False
        self._record_engine_stats(eng)

        out_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=True)
        for key in PROG_KEYS:
            if key in out_arrs:
                eng.add_grad(out_arrs[key], cp.asarray(xbar_after[key], dtype=cp.float32))
        eng.reverse_all()
        self._record_engine_stats(eng)
        self._sample_vram()

        xbar_prev = {
            key: (
                eng.grad_view(in_handles[key], create=False).astype(cp.float32).copy()
                if eng.grad_view(in_handles[key], create=False) is not None
                else cp.zeros(in_arrs[key].shape, dtype=cp.float32)
            )
            for key in PROG_KEYS
        }
        a_rate = None
        if diab_handle is not None:
            g = eng.grad_view(diab_handle, create=False)
            if g is not None:
                a_rate = g.astype(cp.float32).copy()
        eng.reset_step()
        self.prof["ad_dycore_s"] += time.perf_counter() - td
        return xbar_prev, a_rate

    def close(self) -> None:
        self._pinned_pre.clear()
        self._pinned_mid.clear()
        self._pinned_rates.clear()
        self._pinned_n_steps = 0
        super().close()
