"""4D-Var with a PyTorch forecast model: RDA's observations, operators, error model, balanced B and global L-BFGS
solver around a model differentiated by torch's own autograd.

Control: v (dimensionless), with ``dx = B^{1/2} v`` the increment of the window-start state (``background_error``) and
``J(v) = 0.5 v.v + Jo``, ``Jo`` the Huber-VarQC observation cost of RDA's ``GlobalObsOperator`` summed over hourly
slots. The trajectory is the model's own steps from the window start (its earlier frame bound, not controlled); a slot
between two model states reads their linear interpolation in time. The gradient is ``v + B^{T/2} (dJo/ddx)``:
``dJo/d(fields)`` from the operators' exact adjoints, back through the model by ``torch.autograd.backward``. The
minimiser is ``run_global_4dvar_lbfgs`` (RDA's global solver): every iteration runs the full nonlinear model and its
backward; there is no separate linearised inner model to re-linearise in outer loops.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..engines.fdcheck import direction as fd_direction
from ..engines.global_4dvar.global_obs_ops import UPPER_WIND_GROSS_MS
from ..engines.global_4dvar.solver import run_global_4dvar_lbfgs
from .background_error import B_KEYS, IncrementMap, LatLonBalancedB
from .frames import iso, parse_utc, write_frame
from .grid_obs import (
    GridTables,
    SlotOperator,
    from_operator_array,
    innovations,
    load_slots,
    numpy_fields,
    operator_fields,
    to_operator_arrays,
    verification_table,
)

#: The global driver's solver settings (native_15km_8gpu_4dvar defaults).
SOLVER_DEFAULTS = {"max_iters": 9, "lbfgs_m": 6, "init_step_scale": 0.05, "max_step_rms": 0.25, "box_clip": 4.5}
TAYLOR_STEPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
#: A direction passes the gradient check when its best judged centred ratio is within this of 1.
GRADIENT_CHECK_RTOL = 0.02


def _sha16(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


class CardPeak:
    """Peak card memory of this process: nvidia-smi's per-process figure every 0.5 s, beside torch's pool peak."""

    def __init__(self):
        self.peak_mib = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self.pid = os.getpid()

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=120).stdout
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2 and parts[0] == str(self.pid):
                        self.peak_mib = max(self.peak_mib, int(parts[1]))
            except Exception:  # no nvidia-smi (CPU run): torch's own figure stands alone
                return
            self._stop.wait(0.5)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=15)


class TorchWindow:
    """The model's assimilation window in the interface of RDA's global solver (``run_global_4dvar_lbfgs``)."""

    grad_keys = B_KEYS

    def __init__(self, model: Any, tables: GridTables, xb: Mapping[str, Any], static: Mapping[str, Any],
                 history: Sequence[Mapping[str, Any]], t0_s: int, n_steps: int, slot_s: float):
        self.model = model
        self.tables = tables
        self.schema = model.schema
        self.xb = dict(xb)
        self.static = dict(static)
        self.history = list(history)
        self.t0_s = int(t0_s)
        self.n_steps = int(n_steps)
        self.dt_s = int(model.schema.time_step_s)
        self.slot_s = float(slot_s)
        self.inc = IncrementMap(tables, self.schema, self.xb, self.static)
        self.device = self.xb[self.schema.key("T")].device
        self._leaf = None
        self._slots = None
        self.n_forward = 0
        self.n_backward = 0
        self.t_forward = 0.0
        self.t_backward = 0.0

    # -- the trajectory ------------------------------------------------------------------------------------------
    def start_state(self, dx: Mapping[str, Any]) -> Dict[str, Any]:
        inc = self.inc(dx)
        return {k: (self.xb[k] + inc[k].to(self.xb[k].dtype)) if k in inc else self.xb[k] for k in self.schema.dynamic_keys}

    def trajectory(self, x0: Mapping[str, Any]) -> List[Dict[str, Any]]:
        traj = [dict(x0)]
        hist = list(self.history)
        nh = int(self.model.n_history)
        for k in range(self.n_steps):
            nxt = self.model.step(traj[-1], self.t0_s + (k + 1) * self.dt_s, history=hist)
            hist = (hist + [traj[-1]])[-nh:] if nh > 0 else []
            traj.append(nxt)
        return traj

    def slot_state(self, traj: Sequence[Mapping[str, Any]], s: int) -> Dict[str, Any]:
        h = s * self.slot_s
        k = min(int(h // self.dt_s), self.n_steps - 1)
        a = (h - k * self.dt_s) / self.dt_s
        if a <= 0.0:
            return dict(traj[k])
        if a >= 1.0:
            return dict(traj[k + 1])
        return {key: (1.0 - a) * traj[k][key] + a * traj[k + 1][key] for key in traj[k]}

    def _dx_tensors(self, dx_np: Mapping[str, np.ndarray], grad: bool):
        import torch

        dt = self.xb[self.schema.key("T")].dtype
        return {k: torch.tensor(np.asarray(dx_np[k]), dtype=dt, device=self.device, requires_grad=grad) for k in B_KEYS}

    # -- the solver's adapter interface --------------------------------------------------------------------------
    def forward_slots(self, dx_np: Mapping[str, np.ndarray], n_steps: int, obs_steps: Sequence[int]):
        import torch

        t = time.perf_counter()
        self._slots = None
        leaf = self._dx_tensors(dx_np, True)
        with torch.enable_grad():
            traj = self.trajectory(self.start_state(leaf))
            slots = {s: operator_fields(self.tables, self.slot_state(traj, s), self.static) for s in obs_steps}
        self._leaf, self._slots = leaf, slots
        self.n_forward += 1
        self._sync()
        self.t_forward += time.perf_counter() - t
        return slots

    def slot_to_phys(self, slot: Mapping[str, Mapping[str, Any]]):
        return {part: to_operator_arrays(f) for part, f in slot.items() if f}

    def phys_cot_to_slot(self, cot: Mapping[str, Mapping[str, Any]], slot: Mapping[str, Mapping[str, Any]]):
        out = {}
        for part, c in cot.items():
            f = slot[part]
            out[part] = {k: from_operator_array(c[k], f[k]) for k in c if k in f and getattr(f[k], "requires_grad", False)}
        return out

    def adjoint_slots(self, cot_by_step: Mapping[int, Mapping[str, Mapping[str, Any]]]) -> Dict[str, np.ndarray]:
        import torch

        if self._slots is None:
            raise RuntimeError("adjoint_slots needs the forward it differentiates (forward_slots first)")
        t = time.perf_counter()
        tensors, grads = [], []
        for s, cot in cot_by_step.items():
            for part, d in cot.items():
                for k, g in d.items():
                    tensors.append(self._slots[s][part][k])
                    grads.append(g)
        if tensors:
            torch.autograd.backward(tensors, grads)
        out = {k: (leaf.grad.detach().double().cpu().numpy() if leaf.grad is not None
                   else np.zeros(tuple(leaf.shape))) for k, leaf in self._leaf.items()}
        self._slots = None
        self.n_backward += 1
        self._sync()
        self.t_backward += time.perf_counter() - t
        return out

    def _sync(self):
        import torch

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # -- without the graph ---------------------------------------------------------------------------------------
    def states(self, dx_np: Optional[Mapping[str, np.ndarray]]) -> List[Dict[str, Any]]:
        import torch

        with torch.no_grad():
            dx = self._dx_tensors(dx_np, False) if dx_np is not None else None
            x0 = self.start_state(dx) if dx is not None else dict(self.xb)
            return self.trajectory(x0)

    def slot_phys(self, traj, steps: Sequence[int]):
        import torch

        with torch.no_grad():
            return {s: self.slot_to_phys(operator_fields(self.tables, self.slot_state(traj, s), self.static)) for s in steps}


def cost(window: TorchWindow, B: LatLonBalancedB, ops: Mapping[int, SlotOperator], v: np.ndarray) -> float:
    """J(v) with no graph kept (gradient checks)."""
    dx = B.forward(v)
    traj = window.states(dx)
    phys = window.slot_phys(traj, sorted(ops))
    jo = sum(ops[s].eval_cost_and_cotangent(phys[s])[0] for s in sorted(ops))
    return 0.5 * float(np.dot(v, v)) + float(jo)


def cost_and_gradient(window: TorchWindow, B: LatLonBalancedB, ops: Mapping[int, SlotOperator], v: np.ndarray,
                      *, zero_cotangent: bool = False) -> Tuple[float, np.ndarray]:
    dx, _ = B.forward_prog_state(v)
    steps = sorted(ops)
    slots = window.forward_slots(dx, window.n_steps, steps)
    jo = 0.0
    cots = {}
    for s in steps:
        j, _, c = ops[s].eval_cost_and_cotangent(window.slot_to_phys(slots[s]))
        jo += j
        if zero_cotangent:
            c = {part: {k: a * 0.0 for k, a in d.items()} for part, d in c.items()}
        cots[s] = window.phys_cot_to_slot(c, slots[s])
    g_dx = window.adjoint_slots(cots)
    return 0.5 * float(np.dot(v, v)) + float(jo), np.asarray(v, dtype=np.float64) + B.adjoint_from_prog_cot(g_dx)


def gradient_check(J: Callable[[np.ndarray], float], v0: np.ndarray, j0: float, g0: np.ndarray, *,
                   n_random: int = 2, steps: Sequence[float] = TAYLOR_STEPS, seed: int = 20230331,
                   rtol: float = GRADIENT_CHECK_RTOL, log=print) -> Dict[str, Any]:
    """Gradient against differences of J along unit directions d (the steepest descent and ``n_random`` random
    directions): for each step s (rms in control units, eps = s sqrt(n)) the centred ratio
    ((J(v+eps d) - J(v-eps d)) / 2) / (eps g.d) and the one-sided ratio (J(v+eps d) - J(v)) / (eps g.d). A direction
    passes when its best judged centred ratio is within ``rtol`` of 1; the check passes when every direction does."""
    n = int(v0.size)
    rng = np.random.default_rng(int(seed))
    dirs = []
    gn = float(np.linalg.norm(g0))
    if gn > 0:
        dirs.append(("steepest_descent", -g0 / gn))
    for i in range(int(n_random)):
        d = rng.standard_normal(n)
        dirs.append((f"random_{i}", d / np.linalg.norm(d)))
    out = {"rtol": rtol, "steps_rms": list(steps), "directions": []}
    all_pass = bool(dirs)
    for name, d in dirs:
        gd = float(np.dot(g0, d))
        rows = []
        for s in steps:
            eps = float(s) * math.sqrt(n)
            jp = J(v0 + eps * d)
            jm = J(v0 - eps * d)
            r = fd_direction(gd, jp, jm, eps)
            ratio_c = (r["fd"] / gd) if (r["judged"] and gd != 0.0) else None
            ratio_1 = ((jp - j0) / (eps * gd)) if (jp != j0 and gd != 0.0) else None
            rows.append({"step_rms": s, "eps": eps, "J_plus": jp, "J_minus": jm, "centred_ratio": ratio_c,
                         "one_sided_ratio": ratio_1, "relative": r["relative"]})
            log(f"[gradient check] {name} step {s:g}: centred {ratio_c} one-sided {ratio_1}")
        judged = [x["centred_ratio"] for x in rows if x["centred_ratio"] is not None]
        best = min(judged, key=lambda q: abs(q - 1.0)) if judged else None
        ok = best is not None and abs(best - 1.0) < rtol
        all_pass = all_pass and ok
        out["directions"].append({"direction": name, "g_dot_d": gd, "rows": rows, "best_centred_ratio": best,
                                  "passed": ok})
    out["passed"] = all_pass
    return out


def run_torch_4dvar(model: Any, *, static: Mapping[str, np.ndarray], history: Sequence[Mapping[str, np.ndarray]],
                    start: str, window_hours: float, obs_dir: Path, out_dir: Path,
                    background: Optional[Mapping[str, np.ndarray]] = None,
                    background_from: Optional[Sequence[Mapping[str, np.ndarray]]] = None,
                    slot_minutes: float = 60.0, max_iters: int = SOLVER_DEFAULTS["max_iters"],
                    gradient_check_directions: int = 2, taylor_steps: Sequence[float] = TAYLOR_STEPS,
                    verify_withheld: bool = True, huber_delta: float = 3.0,
                    upper_wind_gross_ms: float = UPPER_WIND_GROSS_MS, repeat_check: bool = True,
                    write_outputs: bool = True, b_options: Optional[Mapping[str, Any]] = None,
                    deterministic: bool = True,
                    log=print) -> Dict[str, Any]:
    """One 4D-Var window: returns the receipt (also written to ``out_dir/receipt.json``).

    ``history``: the frame(s) before the window start the model's first step conditions on (bound, not controlled).
    ``background``: the window-start background; or ``background_from`` = the model's own input frames (oldest
    first) one step before the window start, from which the model makes it.
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from .models import deterministic_torch

    deterministic_on = deterministic_torch(deterministic)
    stages: Dict[str, float] = {}
    t_all = time.perf_counter()
    sch = model.schema
    t0 = parse_utc(start)
    t0_s = int(t0.timestamp())
    n_steps = int(round(float(window_hours) * 3600.0 / sch.time_step_s))
    if n_steps < 1 or abs(n_steps * sch.time_step_s - float(window_hours) * 3600.0) > 1.0:
        raise ValueError(f"the window ({window_hours} h) is a whole number of model steps ({sch.time_step_s} s)")
    slot_s = float(slot_minutes) * 60.0
    n_slots = int(round(n_steps * sch.time_step_s / slot_s)) + 1
    dev = getattr(model, "device", torch.device("cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    card = CardPeak()
    card.__enter__()
    try:
        t = time.perf_counter()
        decode_check = None
        model.bind(static=static, history=history)
        hist = [model.prepare(h) for h in history]
        if background is None:
            if background_from is None:
                raise ValueError("give the background, or the frames the model makes it from")
            frames = [model.prepare(f) for f in background_from]
            with torch.no_grad():
                xb = model.step(frames[-1], t0_s, history=frames[:-1])
            bg_note = f"the model's {sch.time_step_s // 3600} h forecast from the frames before the window"
            if hasattr(model, "decode_check"):
                decode_check = model.decode_check(list(background_from), t0_s)
                log(f"[torch-4dvar] decode against the extractor's own: {decode_check}")
        else:
            xb = model.prepare(background)
            bg_note = "given"
        stages["background_s"] = time.perf_counter() - t

        t = time.perf_counter()
        tables = GridTables(sch)
        window = TorchWindow(model, tables, xb, model.static if hasattr(model, "static") else static, hist, t0_s,
                             n_steps, slot_s)
        traj_b = window.states(None)
        steps = list(range(n_slots))
        bg_phys_np = {}
        with torch.no_grad():
            for s in steps:
                f = operator_fields(tables, window.slot_state(traj_b, s), window.static)
                bg_phys_np[s] = {part: numpy_fields(d) for part, d in f.items() if d}
        stages["background_trajectory_s"] = time.perf_counter() - t

        t = time.perf_counter()
        slots, obs_summary = load_slots(obs_dir, tables, t0_s, slot_s, n_slots)
        ops = {s: SlotOperator(slots[s], bg_phys_np[s], tables, huber_delta=huber_delta,
                               gross_wind_ms=upper_wind_gross_ms) for s in steps}
        ops = {s: op for s, op in ops.items() if op.parts()}
        stages["observations_s"] = time.perf_counter() - t
        counts: Dict[str, Dict[str, int]] = {}
        for s, op in ops.items():
            for fam, c in op.counts().items():
                agg = counts.setdefault(fam, {"n_obs": 0, "n_accepted": 0})
                for k, n in c.items():
                    agg[k] = agg.get(k, 0) + int(n)
        log(f"[torch-4dvar] observations by family: {json.dumps(counts)}")

        t = time.perf_counter()
        T_mean = bg_phys_np[0]["upper"]["T"].mean(axis=1)
        qv_mean = bg_phys_np[0]["upper"]["qv"].mean(axis=1)
        B = LatLonBalancedB(tables, T_mean, qv_mean, **dict(b_options or {}))
        stages["background_error_s"] = time.perf_counter() - t

        receipt: Dict[str, Any] = {
            "schema": "woof-rda.torch-4dvar-receipt/1",
            "model": model.describe(),
            "state_schema": sch.to_json(),
            "grid": tables.describe(),
            "window": {"start": iso(t0), "hours": float(window_hours), "model_steps": n_steps,
                       "slots": n_slots, "slot_minutes": float(slot_minutes),
                       "time_interpolation": "linear between the model states either side of a slot",
                       "history": f"{len(hist)} earlier frame(s) bound, not controlled", "background": bg_note},
            "precision": {"model": str(xb[sch.key('T')].dtype).replace("torch.", ""), "operators": "float64",
                          "control_and_B": "float64"},
            "decode_check": decode_check,
            "deterministic_algorithms": deterministic_on,
            "device": str(dev), "card": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
            "background_error": {"form": "RDA two-scale balanced B (global driver configuration)", **B.config,
                                 "increments": window.inc.describe(), "control_size": int(B.total_size)},
            "observations": {"assimilated": counts, "loader": obs_summary,
                             "error_model": "the global driver's (calibrate_upper_errors on), Huber VarQC delta "
                                            f"{huber_delta}, upper-air wind gross check {upper_wind_gross_ms} m/s"},
        }

        # zero in, zero out; first cost and gradient; repeat
        t = time.perf_counter()
        v0 = np.zeros(B.total_size)
        with torch.no_grad():
            x_zero = window.start_state(window._dx_tensors(B.forward(v0), False))
        zero_state = all(bool(torch.equal(x_zero[k], xb[k])) for k in sch.dynamic_keys)
        _, g_zero = cost_and_gradient(window, B, ops, v0, zero_cotangent=True)
        j0, g0 = cost_and_gradient(window, B, ops, v0)
        stages["first_gradient_s"] = time.perf_counter() - t
        receipt["zero_in_zero_out"] = {"start_equals_background_at_v0": zero_state,
                                       "gradient_max_abs_with_zero_cotangent": float(np.max(np.abs(g_zero))),
                                       "passed": bool(zero_state and float(np.max(np.abs(g_zero))) == 0.0)}
        receipt["first"] = {"J": j0, "gradient_norm": float(np.linalg.norm(g0)), "gradient_sha16": _sha16(g0)}
        if repeat_check:
            j0b, g0b = cost_and_gradient(window, B, ops, v0)
            receipt["repeat"] = {"J_equal": j0b == j0, "gradient_equal": bool(np.array_equal(g0b, g0)),
                                 "gradient_max_rel_diff": float(np.max(np.abs(g0b - g0)) / max(np.max(np.abs(g0)), 1e-300)),
                                 "J_second": j0b, "gradient_sha16_second": _sha16(g0b)}
        log(f"[torch-4dvar] J0 {j0:.6f} |g0| {np.linalg.norm(g0):.6e} zero-in-zero-out {receipt['zero_in_zero_out']}")

        t = time.perf_counter()
        if gradient_check_directions >= 0:
            receipt["gradient_check"] = gradient_check(lambda vv: cost(window, B, ops, vv), v0, j0, g0,
                                                       n_random=gradient_check_directions, steps=taylor_steps, log=log)
        stages["gradient_check_s"] = time.perf_counter() - t

        t = time.perf_counter()
        _, _, v_opt, sol = run_global_4dvar_lbfgs(
            window, B, ops, n_steps, max_iters=int(max_iters), lbfgs_m=SOLVER_DEFAULTS["lbfgs_m"],
            init_step_scale=SOLVER_DEFAULTS["init_step_scale"], max_step_rms=SOLVER_DEFAULTS["max_step_rms"],
            box_clip=SOLVER_DEFAULTS["box_clip"], tag="torch_4dvar")
        stages["minimisation_s"] = time.perf_counter() - t
        receipt["solver"] = {"name": "run_global_4dvar_lbfgs", **SOLVER_DEFAULTS, "max_iters": int(max_iters),
                             "loops": "one loop: every iteration runs the full model and its backward", **sol}
        receipt["solver"]["model_forward_calls"] = window.n_forward
        receipt["solver"]["model_backward_calls"] = window.n_backward

        t = time.perf_counter()
        dx_opt = B.forward(v_opt)
        traj_a = window.states(dx_opt)
        receipt["analysis_v"] = {"rms": float(np.sqrt(np.mean(v_opt ** 2))), "sha16": _sha16(v_opt)}
        if verify_withheld:
            wslots, wsum = load_slots(obs_dir, tables, t0_s, slot_s, n_slots, withheld=True)
            wops = {s: SlotOperator(wslots[s], bg_phys_np[s], tables, huber_delta=huber_delta,
                                    gross_wind_ms=upper_wind_gross_ms) for s in steps}
            wops = {s: op for s, op in wops.items() if op.parts()}
            pb = window.slot_phys(traj_b, sorted(wops))
            pa = window.slot_phys(traj_a, sorted(wops))
            rows_b, rows_a = [], []
            for s in sorted(wops):
                rows_b += innovations(wops[s], pb[s], wslots[s])
                rows_a += innovations(wops[s], pa[s], wslots[s])
            receipt["withheld"] = {"split": "the ingest's own: 25% of station / flight / profile IDs by a fixed hash, "
                                            "never assimilated", "loader": wsum,
                                   "table": verification_table(rows_b, rows_a)}
        stages["verification_s"] = time.perf_counter() - t

        t = time.perf_counter()
        if write_outputs:
            keys = list(sch.dynamic_keys)
            xa = model.restore_missing(traj_a[0])
            xbr = model.restore_missing(traj_b[0])
            files = {}
            files["background.nc"] = write_frame(out_dir / "background.nc", xbr, sch, valid_time=iso(t0), keys=keys)
            files["analysis.nc"] = write_frame(out_dir / "analysis.nc", xa, sch, valid_time=iso(t0), keys=keys,
                                               attrs={"credit": model.describe().get("credit") or ""})
            inc = {k: traj_a[0][k] - traj_b[0][k] for k in keys}
            files["increment.nc"] = write_frame(out_dir / "increment.nc", inc, sch, valid_time=iso(t0), keys=keys)
            t_end = parse_utc(iso(t0))
            from datetime import timedelta

            t_end = t_end + timedelta(seconds=n_steps * sch.time_step_s)
            files["analysis_end.nc"] = write_frame(out_dir / "analysis_end.nc", model.restore_missing(traj_a[-1]), sch,
                                                   valid_time=iso(t_end), keys=keys)
            for i, h in enumerate(history):
                files[f"history_{i}.nc"] = write_frame(out_dir / f"history_{i}.nc", model.restore_missing(model.prepare(h)),
                                                       sch, keys=keys)
            files["static.nc"] = write_frame(out_dir / "static.nc", static, sch, keys=list(sch.static_keys))
            receipt["outputs"] = {"files": files, "start_frames": (
                "history_0.nc then analysis.nc start the model at the window start; analysis.nc then "
                "analysis_end.nc start it at the window end")}
        stages["outputs_s"] = time.perf_counter() - t
    finally:
        card.__exit__(None, None, None)
    stages["total_s"] = time.perf_counter() - t_all
    receipt["stages_s"] = {k: round(v, 3) for k, v in stages.items()}
    receipt["model_seconds"] = {"forward_with_graph": round(window.t_forward, 3), "backward": round(window.t_backward, 3),
                                "forward_calls": window.n_forward, "backward_calls": window.n_backward}
    try:
        import resource

        receipt["host_peak_rss_mib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
    except (ImportError, OSError):
        pass
    if dev.type == "cuda":
        receipt["card_memory"] = {"torch_peak_allocated_mib": int(torch.cuda.max_memory_allocated(dev) // 2 ** 20),
                                  "torch_peak_reserved_mib": int(torch.cuda.max_memory_reserved(dev) // 2 ** 20),
                                  "process_peak_mib_nvidia_smi": int(card.peak_mib)}
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    return receipt
