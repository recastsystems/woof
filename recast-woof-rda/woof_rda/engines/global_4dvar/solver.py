"""WOOF-RDA global_4dvar Preconditioned L-BFGS 4D-Var Solver.

Backend-agnostic (NumPy on CPU, CuPy on GPU) preconditioned L-BFGS solver
for long-window global GFS v17 4D-Var, incorporating proven operational
safeguards:
  - Background + multi-slot Huber VarQC observation cost ``J(v) = 0.5||v||^2 + Jo(v)``
  - Smooth gradient soft-clipping ``g_i / sqrt(1 + (g_i / (c * p999))^2)``
  - Two-loop L-BFGS with curvature protection (``s^T y > 1e-12 ||s|| ||y||``)
  - Active-RMS trust-region step cap (``max_step_rms``, ``init_step_scale``)
  - Control-vector safety box clip ``[-box_clip, +box_clip]``
  - Armijo backtracking line search with ``alpha=1.0`` snapshot reuse and
    steepest-descent stall recovery
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .gfs17_window_adapter import (
    Gfs17WindowAdapter,
    PROG_KEYS,
    phys_cotangent_to_prog,
    prog_to_phys_state,
)
from .global_obs_ops import GlobalObsOperator


def _soft_clip_grad(g: np.ndarray, mult: float = 3.0) -> np.ndarray:
    """Smooth C^1 gradient soft-clipping preserving descent direction."""
    if mult <= 0.0 or g.size == 0:
        return g
    ag = np.abs(g)
    p999 = float(np.percentile(ag, 99.9))
    cap = mult * p999
    if cap <= 1e-12:
        return g
    return g / np.sqrt(1.0 + (g / cap) ** 2)


def _lbfgs_two_loop(
    g: np.ndarray,
    s_hist: Sequence[np.ndarray],
    y_hist: Sequence[np.ndarray],
    rho_hist: Sequence[float],
    p_diag: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute preconditioned L-BFGS descent direction ``d = -H_k g``."""
    q = g.copy()
    m = len(s_hist)
    alphas = [0.0] * m
    for i in range(m - 1, -1, -1):
        a = rho_hist[i] * float(np.dot(s_hist[i], q))
        alphas[i] = a
        q = q - a * y_hist[i]

    if m > 0:
        sy = float(np.dot(s_hist[-1], y_hist[-1]))
        yy = float(np.dot(y_hist[-1], y_hist[-1] if p_diag is None else p_diag * y_hist[-1]))
        gamma_k = sy / max(yy, 1e-30)
    else:
        gamma_k = 1.0

    if p_diag is not None:
        r = (gamma_k * p_diag) * q
    else:
        r = gamma_k * q

    for i in range(m):
        beta = rho_hist[i] * float(np.dot(y_hist[i], r))
        r = r + s_hist[i] * (alphas[i] - beta)
    return -r


def _active_rms(arr: np.ndarray, eps: float = 1e-12) -> float:
    """RMS over active (non-negligible) control entries to avoid sparse-mask dilution."""
    if arr.size == 0:
        return 0.0
    a = np.abs(arr)
    peak = float(np.max(a))
    if peak <= eps:
        return 0.0
    active = arr[a > 1e-6 * peak]
    if active.size == 0:
        return float(np.sqrt(np.mean(arr * arr)))
    return float(np.sqrt(np.mean(active * active)))


def run_global_4dvar_lbfgs(
    adapter: Gfs17WindowAdapter,
    xform: Any,
    obs_ops_by_step: Mapping[int, GlobalObsOperator],
    n_steps: int,
    *,
    max_iters: int = 8,
    lbfgs_m: int = 6,
    max_step_rms: float = 0.45,
    init_step_scale: float = 0.07,
    box_clip: float = 6.0,
    grad_soft_clip_mult: float = 3.0,
    armijo_c1: float = 1e-4,
    max_line_search: int = 4,
    p_diag: Optional[np.ndarray] = None,
    comm: Any = None,
    init_fwd_slots: Optional[Mapping[int, Mapping[str, Any]]] = None,
    tag: str = "woof_gda_4dvar",
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, Any]]:
    """Run preconditioned L-BFGS 4D-Var over a multi-slot global GFS v17 window.

    Args:
      adapter: :class:`Gfs17WindowAdapter` (live GPU or CPU mock window).
      xform: :class:`GlobalHybridControlTransform` mapping ``v -> (x0_prog, dx_phys)``.
      obs_ops_by_step: mapping ``step_idx -> GlobalObsOperator`` for all obs slots.
      n_steps: total forecast steps in the assimilation window.
      comm: optional distributed communicator providing ``allreduce_sum_f64`` for
        multi-GPU ``fullres_mgpu`` cost/gradient aggregation across ranks.

    An adapter whose state is not MPAS's (``woof_rda.torch_model``: any PyTorch forecast model) brings its own
    conversions as ``slot_to_phys(slot)``, ``phys_cot_to_slot(cot_phys, slot)`` and the keys of its gradient as
    ``grad_keys``; an adapter without them is read through the MPAS conversions, as before.

    Returns:
      ``(x0_opt_prog, dx_opt_phys, v_opt, receipt)``
    """
    t0_wall = time.perf_counter()
    obs_steps = sorted(int(s) for s in obs_ops_by_step.keys())
    v = np.zeros((xform.total_size,), dtype=np.float64)
    _to_phys = getattr(adapter, "slot_to_phys", None)
    _cot_to_slot = getattr(adapter, "phys_cot_to_slot", None)
    if (_to_phys is None) != (_cot_to_slot is None):
        raise ValueError("an adapter brings both slot_to_phys and phys_cot_to_slot, or neither")
    grad_keys = tuple(getattr(adapter, "grad_keys", PROG_KEYS))

    prof = {
        "n_fwd_evals": 0,
        "n_ad_evals": 0,
        "n_reused_fwd_passes": 0,
        "n_lbfgs_resets": 0,
        "fwd_s": 0.0,
        "ad_s": 0.0,
        "obs_s": 0.0,
    }

    def _allreduce_scalar(val: float) -> float:
        if comm is not None and hasattr(comm, "allreduce_sum_f64"):
            return float(comm.allreduce_sum_f64(float(val)))
        return float(val)

    def _eval_forward(v_vec: np.ndarray, *, precomputed_slots: Optional[Mapping[int, Mapping[str, Any]]] = None):
        x0_prog, dx_phys = xform.forward_prog_state(v_vec)
        if precomputed_slots is not None:
            slots = precomputed_slots
            prof["n_reused_fwd_passes"] += 1
        else:
            prof["n_fwd_evals"] += 1
            tf = time.perf_counter()
            slots = adapter.forward_slots(x0_prog, n_steps, obs_steps)
            prof["fwd_s"] += time.perf_counter() - tf

        to = time.perf_counter()
        jo_local = 0.0
        cot_prog_by_step: Dict[int, Dict[str, np.ndarray]] = {}
        fam_metrics: Dict[str, Dict[str, float]] = {}
        for s in obs_steps:
            prog_s = slots[s]
            phys_s = _to_phys(prog_s) if _to_phys is not None else prog_to_phys_state(prog_s, adapter.geom)
            jo_s, met_s, cot_phys_s = obs_ops_by_step[s].eval_cost_and_cotangent(phys_s)
            jo_local += jo_s
            if _cot_to_slot is not None:
                cot_prog_by_step[s] = _cot_to_slot(cot_phys_s, prog_s)
            else:
                cot_prog_by_step[s] = phys_cotangent_to_prog(cot_phys_s, prog_s, adapter.geom)
            for fname, md in met_s.items():
                agg = fam_metrics.setdefault(
                    fname, {"jo": 0.0, "n_obs": 0, "n_accepted": 0, "sq_sum": 0.0}
                )
                agg["jo"] += md["jo"]
                agg["n_obs"] += md["n_obs"]
                agg["n_accepted"] += md["n_accepted"]
                agg["sq_sum"] += (md["rmse"] ** 2) * max(md["n_accepted"], 1)
        prof["obs_s"] += time.perf_counter() - to

        jo_total = _allreduce_scalar(jo_local)
        jb = 0.5 * float(np.dot(v_vec, v_vec))
        j_total = jb + jo_total

        fam_summary = {
            fname: {
                "jo": d["jo"],
                "n_obs": d["n_obs"],
                "n_accepted": d["n_accepted"],
                "rmse": math.sqrt(d["sq_sum"] / max(d["n_accepted"], 1)),
            }
            for fname, d in fam_metrics.items()
        }
        return {
            "J": j_total,
            "Jb": jb,
            "Jo": jo_total,
            "x0_prog": x0_prog,
            "dx_phys": dx_phys,
            "cot_prog_by_step": cot_prog_by_step,
            "fam_summary": fam_summary,
        }

    def _eval_gradient(v_vec: np.ndarray, fwd_pack: Mapping[str, Any]) -> np.ndarray:
        prof["n_ad_evals"] += 1
        ta = time.perf_counter()
        grad_x0_prog = adapter.adjoint_slots(fwd_pack["cot_prog_by_step"])
        prof["ad_s"] += time.perf_counter() - ta
        # Convert to host numpy float64 if adapter returned CuPy arrays
        grad_x0_np = {}
        for k in grad_keys:
            arr = grad_x0_prog[k]
            if type(arr).__module__.startswith("cupy"):
                import cupy as cp
                grad_x0_np[k] = cp.asnumpy(arr).astype(np.float64, copy=False)
            else:
                grad_x0_np[k] = np.asarray(arr, dtype=np.float64)
        g_obs = xform.adjoint_from_prog_cot(grad_x0_np)
        if comm is not None and hasattr(comm, "allreduce_sum_f64"):
            g_obs = np.asarray(comm.allreduce_sum_f64(np.asarray(g_obs, dtype=np.float64)), dtype=np.float64)
        return v_vec + g_obs

    cur = _eval_forward(v, precomputed_slots=init_fwd_slots)
    g = _eval_gradient(v, cur)
    j_init = cur["J"]
    fam_init = cur["fam_summary"]

    stop_reason = "all steps done"
    s_hist: List[np.ndarray] = []
    y_hist: List[np.ndarray] = []
    rho_hist: List[float] = []
    print(
        f"[L-BFGS {tag}] iter=0 J={cur['J']:.2f} Jb={cur['Jb']:.2f} Jo={cur['Jo']:.2f} "
        f"|g|={float(np.linalg.norm(g)):.3e} fwd={prof['fwd_s']:.1f}s ad={prof['ad_s']:.1f}s",
        flush=True,
    )
    history: List[Dict[str, Any]] = [
        {
            "iter": 0,
            "J": cur["J"],
            "Jb": cur["Jb"],
            "Jo": cur["Jo"],
            "gnorm": float(np.linalg.norm(g)),
            "alpha": 0.0,
            "step_rms": 0.0,
        }
    ]

    for it in range(1, int(max_iters) + 1):
        gnorm = float(np.linalg.norm(g))
        if gnorm <= 1e-12:
            break

        g_eff = _soft_clip_grad(g, mult=grad_soft_clip_mult)
        d = _lbfgs_two_loop(g_eff, s_hist, y_hist, rho_hist, p_diag=p_diag)
        slope = float(np.dot(g, d))
        if slope >= 0.0:
            # Stall recovery: reset history and take preconditioned steepest descent
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            prof["n_lbfgs_resets"] += 1
            d = -(p_diag * g_eff) if p_diag is not None else -g_eff
            slope = float(np.dot(g, d))
            if slope >= 0.0:
                d = -g
                slope = float(np.dot(g, d))

        # Active-RMS trust-region cap
        rms_d = _active_rms(d)
        cap_rms = init_step_scale if (it == 1 and len(s_hist) == 0) else max_step_rms
        if rms_d > cap_rms and rms_d > 0.0:
            scale = cap_rms / rms_d
            d = d * scale
            slope *= scale

        # Armijo backtracking line search
        alpha = 1.0
        accepted = False
        best_trial = None
        for _ls in range(int(max_line_search)):
            v_try = np.clip(v + alpha * d, -float(box_clip), float(box_clip))
            try:
                trial = _eval_forward(v_try)
            except (FloatingPointError, ValueError) as _exc:
                print(f"[L-BFGS {tag}] iter={it} ls={_ls} alpha={alpha:.3f} trial_rejected ({type(_exc).__name__}), halving alpha", flush=True)
                alpha *= 0.5
                continue
            if abs(alpha * slope) > 1e-30:
                _dj = trial["J"] - cur["J"]
                _fd_ratio = f"{_dj / (alpha * slope):.4f}" if _dj != 0.0 else "not judged"   # an unchanged cost
                print(
                    f"[L-BFGS {tag}] iter={it} ls={_ls} alpha={alpha:.3f} dJ={_dj:.3e} "
                    f"pred_dJ={alpha*slope:.3e} fd_over_ad={_fd_ratio}",
                    flush=True,
                )
            if trial["J"] <= cur["J"] + armijo_c1 * alpha * slope or trial["J"] < cur["J"]:
                best_trial = (v_try, trial, alpha)
                accepted = True
                break
            alpha *= 0.5

        if not accepted and len(s_hist) > 0:
            # One steepest-descent stall recovery attempt before stopping
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            prof["n_lbfgs_resets"] += 1
            d_sd = -g
            rms_sd = _active_rms(d_sd)
            if rms_sd > init_step_scale and rms_sd > 0.0:
                d_sd = d_sd * (init_step_scale / rms_sd)
            for alpha_sd in (1.0, 0.25, 0.0625):
                v_try = np.clip(v + alpha_sd * d_sd, -float(box_clip), float(box_clip))
                try:
                    trial = _eval_forward(v_try)
                except Exception as exc:
                    print(f"[L-BFGS {tag}] iter={it} recovery alpha={alpha_sd} rejected ({type(exc).__name__})", flush=True)
                    continue
                if trial["J"] < cur["J"]:
                    best_trial = (v_try, trial, alpha_sd)
                    accepted = True
                    break

        if not accepted or best_trial is None:
            stop_reason = f"no shorter step lowered the cost at step {it}"
            break

        v_new, next_pack, alpha_used = best_trial
        s_vec = v_new - v
        # Reuse accepted forward snapshot directly for gradient (0 extra forward passes!)
        prof["n_reused_fwd_passes"] += 1
        g_new = _eval_gradient(v_new, next_pack)
        y_vec = g_new - g

        sy = float(np.dot(s_vec, y_vec))
        sn = float(np.linalg.norm(s_vec))
        yn = float(np.linalg.norm(y_vec))
        if sy > 1e-12 * sn * yn:
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / sy)
            if len(s_hist) > int(lbfgs_m):
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)

        v = v_new
        cur = next_pack
        g = g_new
        print(
            f"[L-BFGS {tag}] iter={it} J={cur['J']:.2f} Jb={cur['Jb']:.2f} Jo={cur['Jo']:.2f} "
            f"|g|={float(np.linalg.norm(g)):.3e} alpha={alpha_used:.3f} step_rms={_active_rms(s_vec):.3f} "
            f"fwd_tot={prof['fwd_s']:.1f}s ad_tot={prof['ad_s']:.1f}s",
            flush=True,
        )
        history.append(
            {
                "iter": it,
                "J": cur["J"],
                "Jb": cur["Jb"],
                "Jo": cur["Jo"],
                "gnorm": float(np.linalg.norm(g)),
                "alpha": float(alpha_used),
                "step_rms": _active_rms(s_vec),
            }
        )

    cost_drop_pct = 100.0 * (j_init - cur["J"]) / max(abs(j_init), 1e-30)
    receipt = {
        "tag": tag,
        "n_steps": int(n_steps),
        "obs_steps": obs_steps,
        "iters_completed": len(history) - 1,
        "stop_reason": stop_reason,
        "degraded": len(history) - 1 < min(3, int(max_iters)),
        "J_init": float(j_init),
        "J_final": float(cur["J"]),
        "Jb_final": float(cur["Jb"]),
        "Jo_final": float(cur["Jo"]),
        "cost_drop_pct": float(cost_drop_pct),
        "obs_init": fam_init,
        "obs_final": cur["fam_summary"],
        "history": history,
        "profile": prof,
        "wall_seconds": round(time.perf_counter() - t0_wall, 4),
    }
    return cur["x0_prog"], cur["dx_phys"], v, receipt
