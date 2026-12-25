#!/usr/bin/env python3
"""WOOF-RDA 4dvar engine: the preconditioned L-BFGS solver of the inner-physics model.

  1. Observation-count normalisation: the weights read scale_z / scale_clear / scale_vr from the recipe
     (falling back to norm_*), so reflectivity, clear air and radial velocity are weighted by their counts.
  2. Preconditioned L-BFGS with the diagonal preconditioner P_diag kept on every iteration:
     - smooth gradient soft-clipping (gi / sqrt(1 + (gi / (3*p999))^2))
     - a preconditioned two-loop recursion that keeps the 13 control blocks' scales (u..sg + syn + tskin)
     - steepest-descent recovery when the L-BFGS secant step fails
     - a control-vector box clip [-6, 6]
     - the module's alpha=1.0 snapshot is reused, so an accepted step costs no extra forward pass
"""
from __future__ import annotations

import math
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cupy as cp
import numpy as np


from .obs_and_b_gpu import eval_prog_state_obs_and_cotangent
from .all7_obs_operators_gpu import eval_all7_extra_obs_and_cotangent
from ..window_steps import validate_observation_steps
from .inner_physics_control_and_obs import eval_all7_inner_physics_extra_obs
from .obs_norm import resolve_obs_norm_scales
from .column_guard import guard_name, install as install_guards, receipt as guard_receipt
from .step_limits import StepLayout, block_preconditioner, cap_step, clip_gradient, step_lengths
from ..fdcheck import direction as fd_direction


class _Parked:
    """One card array kept in pinned host memory between uses. ``dev()`` gives the same bits back on the card."""

    __slots__ = ("_mem", "_host")

    def __init__(self, arr: cp.ndarray) -> None:
        arr = cp.ascontiguousarray(arr)
        self._mem = cp.cuda.alloc_pinned_memory(int(arr.nbytes))
        self._host = np.frombuffer(self._mem, dtype=arr.dtype, count=int(arr.size)).reshape(arr.shape)
        arr.get(out=self._host)

    def dev(self) -> cp.ndarray:
        return cp.asarray(self._host)


class _ParkedState(Mapping):
    """A model state kept in pinned host memory; indexing brings one field to the card."""

    def __init__(self, state: Mapping[str, cp.ndarray]) -> None:
        self._f = {k: _Parked(a) for k, a in state.items()}

    def __getitem__(self, key: str) -> cp.ndarray:
        return self._f[key].dev()

    def __iter__(self):
        return iter(self._f)

    def __len__(self) -> int:
        return len(self._f)


def first_pass_control(v1: cp.ndarray, xform1: Any, s1_cfg: Mapping[str, Any], s2_cfg: Mapping[str, Any]) -> Optional[List[np.ndarray]]:
    """The first pass's control vector counted in the second pass's spreads, block by block: v2 = v1 * sigma1 / sigma2.

    Both passes smooth alike, so v2 is the same change of the forecast. The breakage this prevents: the second pass took
    the first one's result for a new forecast with nothing changed yet, and heard the same reports again. A lone aircraft
    wind then pulled as three reports, a satellite wind as nineteen, and radial wind was fitted twice as closely as its
    stated error allows. None for the recipes with measured spreads, whose passes split the change in different parts
    (none of them runs both), and where the second pass gives no spread to a field the first one changed: then the second
    pass starts from the changed state, as a new forecast."""
    if s1_cfg.get("true_spread") is not None or s2_cfg.get("true_spread") is not None:
        return None

    def sizes(cfg: Mapping[str, Any]) -> List[float]:
        c = cfg["ctrl_sigma"]
        wind, warmth = float(cfg["w_syn_uv"]) * float(cfg["sigma_syn_u"]), float(cfg["w_syn_tq"])
        return [float(c[k]) for k in ("u", "v", "w", "th", "qv", "sr", "ss", "sg")] + [
            wind, wind, warmth * float(cfg["sigma_syn_th"]), warmth * float(cfg["sigma_syn_qv"])]

    out = []
    for (a, b), s1, s2 in zip(xform1.block_slices, sizes(s1_cfg), sizes(s2_cfg)):
        if s2 <= 0.0 < s1:
            return None
        out.append(cp.asnumpy(v1[a:b]) * np.float32(s1 / s2 if s2 > 0.0 else 0.0))
    return out


def start_vector(kept: Optional[List[np.ndarray]], xform2: Any) -> Optional[np.ndarray]:
    """The control vector the second pass starts from: the kept blocks, no change of the ground, inside the search's box."""
    if kept is None:
        return None
    v = np.zeros((int(xform2.total_size),), dtype=np.float32)
    for (a, b), part in zip(xform2.block_slices, kept):
        if b - a != len(part):
            raise ValueError(f"the two passes have controls of different size ({len(part)} and {b - a})")
        v[a:b] = part
    return np.clip(v, np.float32(-6.0), np.float32(6.0))


def run_preconditioned_lbfgs_window(
    model: Any,
    xform: Any,
    obs_map: Mapping[int, Mapping[str, Any]],
    n_steps: int,
    *,
    max_iters: int = 8,
    lbfgs_m: int = 6,
    w_z: float = 0.70,
    w_clear: float = 32.0,
    w_vr: float = 1.60,
    w_rh: float = 0.65,
    w_asos: float = 0.0,
    w_upper_uv: float = 45.0,
    w_upper_tq: float = 0.0,
    w_dense_sfc: float = 40.0,
    sigma_t2m: float = 1.15,
    sigma_uv10: float = 2.0,
    use_mo_surface: bool = True,
    sfc_bg_inner_out: Optional[Dict[int, Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]]] = None,
    sfc_bg_inner_ref: Optional[Mapping[int, Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]]] = None,
    w_abi_wv: float = 8.0,
    w_glm: float = 70.0,
    pos_z_mult: float = 1.65,
    neg_z_mult: float = 0.80,
    max_step_rms: float = 0.45,
    init_step_scale: float = 0.07,
    obs_norm: Optional[Mapping[str, Any]] = None,
    max_clear_to_z_ratio: float = 0.75,
    min_iters_required: int = 3,
    min_cost_drop_pct: float = 15.0,
    relinearize_at_iter: int = 0,
    tag: str = "4dvar_lbfgs",
    check_direction: Optional[cp.ndarray] = None,
    check_steps: Tuple[float, ...] = (0.1, 0.03, 0.01, 0.001, 0.0001),
    v_start: Optional[np.ndarray] = None,
    gradient_guard: Optional[str] = None,
) -> Tuple[Dict[str, cp.ndarray], cp.ndarray, Dict[str, Any], Dict[str, cp.ndarray]]:
    """Fixed Preconditioned Inner-Physics L-BFGS with alpha=1.0 snapshot reuse + stall recovery.

    Experimental. Supply a nonzero control-space check_direction to measure
    the raw initial gradient against central differences of the same cost.
    Each positive check step adds two forward trajectories. A step whose two
    costs are equal is reported as not judged (relative None). Observation
    biases and the clear-air weight stay fixed at their initial values.

    gradient_guard: "steps", "ends" or "columns" cut single columns that ran away in the backward run (column_guard); "block"
    or None is the clip after the smoothing alone, as before.

    Experimental. A positive w_asos enables direct level-zero station
    observations in obs_map[step]["asos"]. Keep them separate from the
    dense surface observations to avoid counting a report twice.

    ``v_start`` is a control vector to start from (start_vector). The first run is still the forecast's own, at v = 0: its
    end state, the stations' starting values and the clear-air weight belong to it, and the background part of the cost
    counts from it.
    """
    validate_observation_steps(obs_map, n_steps)
    if not math.isfinite(w_asos) or w_asos < 0.0:
        raise ValueError("w_asos must be finite and nonnegative")
    t_wall0 = time.perf_counter()
    v = cp.zeros((xform.total_size,), dtype=cp.float32)

    if check_direction is not None:
        direction = cp.asarray(check_direction, dtype=v.dtype)
        if (direction.shape != v.shape or not bool(cp.all(cp.isfinite(direction)))
                or not bool(cp.any(direction))):
            raise ValueError("check_direction must be a finite nonzero control vector")
        if not check_steps or any(not math.isfinite(h) or h <= 0 for h in check_steps):
            raise ValueError("check_steps must contain finite positive steps")

    # Read scale_z / scale_clear / scale_vr (falling back to norm_* for compatibility)
    _scales = resolve_obs_norm_scales(obs_norm)
    sc_z = _scales["scale_z"]
    sc_clear = _scales["scale_clear"]
    sc_vr = _scales["scale_vr"]
    eff_w_z = float(w_z) * sc_z
    eff_w_clear = float(w_clear) * sc_clear
    eff_w_vr = float(w_vr) * sc_vr

    atm_base = getattr(xform, "base", getattr(xform, "atm_xform", xform).base)
    guard = guard_name(gradient_guard)
    atm_part = getattr(xform, "atm_xform", None)
    if guard in ("ends", "columns") and not hasattr(atm_part, "large_increment_adj"):
        raise ValueError(f"gradient guard {guard!r} needs the plain control (atm_xform); this one is wrapped by another")
    guards = install_guards(guard, model, atm_part if atm_part is not None else xform, atm_base, getattr(model, "n_cells", 0), tag=tag)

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
        "n_lbfgs_resets": 0,
    }

    def _eval_forward(v_vec: cp.ndarray, *, store_for_ad: bool = True, cur_w_clear: Optional[float] = None, is_v0_bg: bool = False):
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
        if w_asos > 0.0:
            jo_parts["Jo_asos"] = 0.0
        obs_s_local = 0.0

        def _on_step(s_idx: int, st_pad: Dict[str, cp.ndarray]) -> None:
            nonlocal jo_tot, obs_s_local
            if s_idx in obs_map:
                t_o = time.perf_counter()
                ob = obs_map[s_idx]
                c_rad, cot = eval_prog_state_obs_and_cotangent(
                    model, st_pad,
                    z_slot=ob.get("z"), vr_slot=ob.get("vr"), rh_slot=ob.get("rh"),
                    asos_slot=ob.get("asos") if w_asos > 0.0 else None,
                    **atm_base.echo_kinds.at(s_idx, n_steps),
                    w_z=eff_w_z, w_clear=wc, w_vr=eff_w_vr, w_rh=w_rh, w_asos=w_asos,
                    pos_z_mult=pos_z_mult, neg_z_mult=neg_z_mult,
                )
                for kk, vv in c_rad.items():
                    if kk in jo_parts:
                        jo_parts[kk] += vv
                        jo_tot += vv
                if use_mo_surface:
                    if is_v0_bg and (sfc_bg_inner_out is not None):
                        _t2b, _q2b, _u10b, _v10b, _ = model.diagnose_surface_2m10m(st_pad)
                        sfc_bg_inner_out[s_idx] = (_t2b.copy(), _q2b.copy(), _u10b.copy(), _v10b.copy())
                    _sfc_ob = ob.get("sfc")
                    if is_v0_bg and (_sfc_ob is not None) and (getattr(_sfc_ob, "bg_t_outer", None) is not None):
                        if sfc_bg_inner_ref is not None and s_idx in sfc_bg_inner_ref:
                            _t2b, _q2b, _u10b, _v10b = sfc_bg_inner_ref[s_idx]
                        else:
                            _t2b, _q2b, _u10b, _v10b, _ = model.diagnose_surface_2m10m(st_pad)
                        from .all7_obs_operators_gpu import anchor_station_values
                        anchor_station_values(_sfc_ob, _t2b, _q2b, _u10b, _v10b)
                    c_ext = eval_all7_inner_physics_extra_obs(
                        model, st_pad, cot,
                        upper_air=ob.get("upper"), dense_sfc=_sfc_ob,
                        abi_wv=ob.get("abi"), glm_slot=ob.get("glm"),
                        w_upper_uv=w_upper_uv, w_upper_tq=w_upper_tq,
                        w_dense_sfc=w_dense_sfc, sigma_t2m=sigma_t2m, sigma_uv10=sigma_uv10,
                        w_abi_wv=w_abi_wv, w_glm=w_glm,
                    )
                else:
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
        if guards["steps"] is not None:
            guards["steps"].begin_round()
        xbar0 = model.adjoint_trajectory(traj, cot_by_step)
        if guards["steps"] is not None:
            guards["steps"].end_round()
        cp.cuda.Stream.null.synchronize()
        ad_w = time.perf_counter() - t_a
        prof_tot["ad_traj_s"] += ad_w
        prof_tot["n_ad_evals"] += 1

        t_ba = time.perf_counter()
        g_obs = xform.adjoint(xbar0, cache)
        del xbar0
        if isinstance(v_vec, _Parked):
            v_vec = v_vec.dev()
        g_tot = g_obs + np.float32(xform.cfg.jb_weight) * v_vec
        cp.cuda.Stream.null.synchronize()
        ba_w = time.perf_counter() - t_ba
        prof_tot["b_adj_s"] += ba_w
        return g_tot, {"ad_s": ad_w, "b_adj_s": ba_w}

    # Initial forward at v == 0 -> captures exact endpoint_bg for incremental write-back!
    clear_guard_applied = False
    J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=v_start is None, is_v0_bg=True)
    endpoint_bg = _ParkedState(traj0["endpoint"])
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
            if v_start is None:
                del traj0, cache0, cot0
                J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=True)

    if v_start is not None:
        del traj0, cache0, cot0
        J_forecast, v = J, cp.asarray(v_start, dtype=cp.float32)
        J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=True)
        print(f"[{tag}] starts from the first pass: J={J:,.1f} there (Jb={bd['Jb']:,.0f}), {J_forecast:,.1f} at the forecast", flush=True)

    endpoint = _ParkedState(traj0["endpoint"])
    traj0["endpoint"] = endpoint
    v_parked = _Parked(v)
    v = None
    g_raw, t0_a = _eval_adjoint(v_parked, traj0, cache0, cot0)
    v = v_parked.dev()
    del v_parked
    t0_p = {**t0_f, **t0_a}
    del traj0, cache0, cot0
    J0 = J
    bd0 = dict(bd)
    if check_direction is not None:
        # Differentiate before clipping or L-BFGS preconditioning.
        dot = float(cp.sum(cp.multiply(g_raw, direction, dtype=cp.float64)))
        checks = []
        for h in check_steps:
            plus = _eval_forward(v + np.float32(h) * direction, store_for_ad=False)[0]
            minus = _eval_forward(v - np.float32(h) * direction, store_for_ad=False)[0]
            # plus == minus judges nothing: "judged" is False and "relative" None for that step
            row = fd_direction(dot, plus, minus, h)
            checks.append({
                "step": float(h), "cost": J0, "plus": plus, "minus": minus,
                "dot": dot, "fd": row["fd"], "judged": row["judged"],
                "relative": row["relative"],
                "residual": abs(plus - J0 - h * dot),
            })

    # Statistics over the active entries only (step_limits), so unobserved cells never dilute them and inflate
    # the step where the observations are.
    layout = StepLayout(
        xform.block_slices, getattr(xform, "block_scale_rel", (1.0,) * len(xform.block_slices))
    )

    t_lb0 = time.perf_counter()
    g_safe = clip_gradient(g_raw, layout)
    del g_raw
    P_diag = block_preconditioner(g_safe, layout)
    g_norm0 = float(cp.linalg.norm(g_safe.astype(cp.float64)).get())
    prof_tot["lbfgs_overhead_s"] += time.perf_counter() - t_lb0

    hist: List[Dict[str, Any]] = [{
        "iter": 0, "J": round(J, 2), "Jb": round(bd["Jb"], 2),
        "Jo_z": round(bd["Jo_nexrad_z"], 1), "Jo_clear": round(bd["Jo_nexrad_clear"], 1),
        "Jo_vr": round(bd["Jo_nexrad_vr"], 1), "Jo_rh": round(bd["Jo_nexrad_rh"], 1),
        "Jo_upper_uv": round(bd["Jo_upper_uv"], 1), "Jo_upper_tq": round(bd["Jo_upper_tq"], 1),
        "Jo_dense_sfc": round(bd["Jo_dense_sfc"], 1), "Jo_abi_wv": round(bd["Jo_abi_wv"], 1),
        "Jo_glm": round(bd["Jo_glm"], 1), "Jo_mrms_z": 0.0,
        **({"Jo_asos": round(bd["Jo_asos"], 1)} if w_asos > 0.0 else {}),
        "g_norm": round(g_norm0, 3), "alpha": 0.0,
        "fwd_s": round(t0_p["fwd_s"], 2), "ad_s": round(t0_p["ad_s"], 2),
    }]
    print(
        f"[{tag}] eff_w=(Z={eff_w_z:.3f} Clr={eff_w_clear:.2f} Vr={eff_w_vr:.3f}) "
        f"it=0 J={J:,.1f} (Z={bd['Jo_nexrad_z']:,.0f} clr={bd['Jo_nexrad_clear']:,.0f} "
        f"Vr={bd['Jo_nexrad_vr']:,.0f} RH={bd['Jo_nexrad_rh']:,.0f} upUV={bd['Jo_upper_uv']:,.0f} "
        f"sfc={bd['Jo_dense_sfc']:,.0f} abi={bd['Jo_abi_wv']:,.0f} glm={bd['Jo_glm']:,.0f}) "
        f"|g|={g_norm0:.1f} [fwd={t0_p['fwd_s']:.1f}s ad={t0_p['ad_s']:.1f}s]",
        flush=True,
    )

    # (s, y) pairs live in pinned host memory; the recursion brings one vector at a time to the card.
    s_hist: List[_Parked] = []
    y_hist: List[_Parked] = []
    rho_hist: List[float] = []
    iters_completed = 0

    for it in range(1, max_iters + 1):
        # Optional mid-window relinearization of P_diag & L-BFGS curvature pairs
        if relinearize_at_iter > 0 and it == relinearize_at_iter + 1:
            P_diag = block_preconditioner(g_safe, layout)
            s_hist.clear(); y_hist.clear(); rho_hist.clear()
            print(f"[{tag}] it={it} relinearized P_diag & reset L-BFGS history", flush=True)

        t_ov0 = time.perf_counter()

        # FIX #2b: Proper Preconditioned L-BFGS two-loop recursion with P_diag!
        def _compute_dir(use_hist: bool) -> cp.ndarray:
            if (not use_hist) or len(s_hist) == 0:
                d_loc = -(g_safe * P_diag) * np.float32(init_step_scale)
            else:
                q = g_safe.copy()
                m_cur = len(s_hist)
                alphas_l = [0.0] * m_cur
                for i in range(m_cur - 1, -1, -1):
                    al = rho_hist[i] * float(cp.dot(s_hist[i].dev().astype(cp.float64), q.astype(cp.float64)).get())
                    alphas_l[i] = al
                    q = q - np.float32(al) * y_hist[i].dev()
                sl, yl = s_hist[-1].dev(), y_hist[-1].dev()
                yy = float(cp.dot((yl * P_diag).astype(cp.float64), yl.astype(cp.float64)).get())
                sy = float(cp.dot(sl.astype(cp.float64), yl.astype(cp.float64)).get())
                gamma = (sy / yy) if (yy > 1e-30 and sy > 0.0 and math.isfinite(sy / yy)) else float(init_step_scale)
                gamma = min(1.0e6, max(1.0e-6, gamma))
                del sl, yl
                r_vec = (q * P_diag) * np.float32(gamma)
                for i in range(m_cur):
                    be = rho_hist[i] * float(cp.dot(y_hist[i].dev().astype(cp.float64), r_vec.astype(cp.float64)).get())
                    r_vec = r_vec + s_hist[i].dev() * np.float32(alphas_l[i] - be)
                d_loc = -r_vec
                gd = float(cp.dot(g_safe.astype(cp.float64), d_loc.astype(cp.float64)).get())
                if (not math.isfinite(gd)) or gd >= 0.0:
                    s_hist.clear(); y_hist.clear(); rho_hist.clear()
                    prof_tot["n_lbfgs_resets"] += 1
                    d_loc = -(g_safe * P_diag) * np.float32(init_step_scale * 0.85)
            d_rms = math.sqrt(float(cp.mean(d_loc.astype(cp.float64) ** 2).get()))
            return cap_step(d_loc, d_rms, max_step_rms, layout)

        d = _compute_dir(use_hist=True)
        prof_tot["lbfgs_overhead_s"] += time.perf_counter() - t_ov0

        alpha_ok = 0.0
        v_best = v
        J_best = J
        bd_best = bd
        traj_best = None
        cache_best = None
        cot_best = None
        t_fwd_best = {"fwd_s": 0.0, "obs_s": 0.0}
        need_ad = (it < max_iters)

        # FIX #2c: Stall recovery (retry preconditioned steepest descent once if secant fails!) + [-6,6] box clip
        for attempt in range(2):
            alphas_try = step_lengths(attempt, bool(s_hist))
            for alpha_try in alphas_try:
                v_try = cp.clip(v + np.float32(alpha_try) * d, np.float32(-6.0), np.float32(6.0))
                store_this = need_ad and (attempt == 0) and (alpha_try == 1.0)
                try:
                    J_try, traj_try, cache_try, cot_try, bd_try, tf_try = _eval_forward(
                        v_try, store_for_ad=store_this
                    )
                except Exception as e:
                    print(f"[{tag}] it={it} alpha={alpha_try:.3f} FAILED ({e}) -> halving", flush=True)
                    continue
                if math.isfinite(J_try) and J_try < J:
                    alpha_ok = alpha_try
                    v_best = v_try
                    J_best = J_try
                    bd_best = bd_try
                    traj_best = traj_try
                    cache_best = cache_try
                    cot_best = cot_try
                    t_fwd_best = tf_try
                    break
                del traj_try, cache_try, cot_try
            if alpha_ok > 0.0 or len(s_hist) == 0:
                break
            s_hist.clear(); y_hist.clear(); rho_hist.clear()
            prof_tot["n_lbfgs_resets"] += 1
            d = _compute_dir(use_hist=False)
            print(f"[{tag}] it={it} L-BFGS secant stall -> reset history to preconditioned SD", flush=True)

        if alpha_ok == 0.0:
            print(f"[{tag}] it={it} line search converged/stalled -> stopping", flush=True)
            break

        iters_completed = it
        endpoint = _ParkedState(traj_best["endpoint"])
        t_ad_it = {"ad_s": 0.0, "b_adj_s": 0.0}
        if need_ad:
            if not traj_best["pre_snaps"]:
                del traj_best, cache_best, cot_best
                J_best, traj_best, cache_best, cot_best, bd_best, tf_re = _eval_forward(v_best, store_for_ad=True)
                t_fwd_best["fwd_s"] += tf_re["fwd_s"]
                endpoint = _ParkedState(traj_best["endpoint"])
            else:
                prof_tot["n_reused_fwd_passes"] += 1
            # Nothing but the sweep's own arrays stays on the card while the adjoint runs.
            traj_best["endpoint"] = endpoint
            parked = [_Parked(a) for a in (v_best, v, g_safe, P_diag)]
            v_best = v_try = v = g_safe = P_diag = d = None
            g_new_raw, t_ad_it = _eval_adjoint(parked[0], traj_best, cache_best, cot_best)
            v_best, v, g_safe, P_diag = (a.dev() for a in parked)
            del parked
            g_new = clip_gradient(g_new_raw, layout)
            del g_new_raw
        else:
            g_new = g_safe

        del traj_best, cache_best, cot_best
        s_k = v_best - v
        y_k = g_new - g_safe
        sy = float(cp.dot(s_k.astype(cp.float64), y_k.astype(cp.float64)).get())
        if sy > 1e-12:
            if len(s_hist) >= lbfgs_m:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(_Parked(s_k)); y_hist.append(_Parked(y_k)); rho_hist.append(1.0 / sy)
        del s_k, y_k

        v, J, g_safe, bd = v_best, J_best, g_new, bd_best
        gn = float(cp.linalg.norm(g_safe.astype(cp.float64)).get())
        red = 100.0 * (1.0 - J / max(1e-12, J0))
        hist.append({
            "iter": it, "J": round(J, 2), "Jb": round(bd["Jb"], 2),
            "Jo_z": round(bd["Jo_nexrad_z"], 1), "Jo_clear": round(bd["Jo_nexrad_clear"], 1),
            "Jo_vr": round(bd["Jo_nexrad_vr"], 1), "Jo_rh": round(bd["Jo_nexrad_rh"], 1),
            "Jo_upper_uv": round(bd["Jo_upper_uv"], 1), "Jo_upper_tq": round(bd["Jo_upper_tq"], 1),
            "Jo_dense_sfc": round(bd["Jo_dense_sfc"], 1), "Jo_abi_wv": round(bd["Jo_abi_wv"], 1),
            "Jo_glm": round(bd["Jo_glm"], 1), "Jo_mrms_z": 0.0,
            **({"Jo_asos": round(bd["Jo_asos"], 1)} if w_asos > 0.0 else {}),
            "g_norm": round(gn, 3), "alpha": alpha_ok, "J_reduction_pct": round(red, 2),
            "fwd_s": round(t_fwd_best["fwd_s"], 2), "ad_s": round(t_ad_it["ad_s"], 2),
        })
        print(
            f"[{tag}] it={it} alpha={alpha_ok:.3f} J={J:,.1f} (-{red:.1f}%) "
            f"(Z={bd['Jo_nexrad_z']:,.0f} clr={bd['Jo_nexrad_clear']:,.0f} Vr={bd['Jo_nexrad_vr']:,.0f} "
            f"RH={bd['Jo_nexrad_rh']:,.0f} upUV={bd['Jo_upper_uv']:,.0f} sfc={bd['Jo_dense_sfc']:,.0f} "
            f"abi={bd['Jo_abi_wv']:,.0f} glm={bd['Jo_glm']:,.0f}) [fwd={t_fwd_best['fwd_s']:.1f}s ad={t_ad_it['ad_s']:.1f}s]",
            flush=True,
        )

    wall = time.perf_counter() - t_wall0
    red_tot = 100.0 * (1.0 - J / max(1e-12, J0))
    degraded = (iters_completed < int(min_iters_required)) or (red_tot < float(min_cost_drop_pct))
    summary = {
        "tag": tag,
        "engine": "InnerLoopModel",
        "solver": "r2_preconditioned_lbfgs",
        "inner_window_differentiated_physics": list(model.inner_window_differentiated_physics),
        "inner_window_omitted_physics": list(model.inner_window_omitted_physics),
        "wall_s": round(wall, 2),
        "iters_completed": iters_completed,
        "J0": round(J0, 2),
        "J_final": round(J, 2),
        "J_reduction_pct": round(red_tot, 2),
        "degraded": bool(degraded),
        "degraded_reason": (
            f"iters={iters_completed}<{min_iters_required} or drop={red_tot:.1f}%<{min_cost_drop_pct}%"
            if degraded else None
        ),
        "clear_guard_applied": bool(clear_guard_applied),
        "obs_norm_factors": dict(obs_norm) if obs_norm else None,
        "eff_weights": {"w_z": round(eff_w_z, 4), "w_clear": round(eff_w_clear, 4), "w_vr": round(eff_w_vr, 4)},
        "Jo_mrms_z": 0.0,
        "breakdown_0": {k: round(val, 2) for k, val in bd0.items()},
        "breakdown_final": {k: round(val, 2) for k, val in bd.items()},
        "v_l2": round(float(cp.linalg.norm(v.astype(cp.float64)).get()), 3),
        "gradient_spikes_limited": list(layout.spikes),
        **guard_receipt(guard, guards),
        "history": hist,
        "wengert_hits": int(model.metrics.get("wengert_hits", 0)),
        "host_snap_spills": int(model.metrics.get("host_snap_spills", 0)),
        "peak_vram_gib_cupy": round(float(model.metrics.get("peak_vram_gib", 0.0)), 3),
        "stage_profile_s": {k: (round(vv, 3) if isinstance(vv, float) else vv) for k, vv in prof_tot.items()},
        "model_profile_s": {k: round(vv, 3) for k, vv in model.prof.items()},
    }
    if check_direction is not None:
        summary["grad_check"] = checks
    return endpoint, v, summary, endpoint_bg
