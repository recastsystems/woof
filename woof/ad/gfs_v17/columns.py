# SPDX-License-Identifier: Apache-2.0
"""Run every gfs_v17 twin's gates on real columns: the reference harness's pool (ref_gfsv17_pool's
``00_pool_before_get_prs_fv3.nc``, CCPP standard names, ``(lev, col)``), the bound forward chained from it as a
forecast step runs, the gates on a copy of the state before each slot that has a twin, then the whole step tried."""
from __future__ import annotations

import json
import os
import time


def load_pool(path: str) -> dict:
    import cupy as cp
    import netCDF4
    import numpy as np
    from woof.io.netcdf_serialization import netcdf4_session
    out = {}
    with netcdf4_session(), netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        for k, v in d.variables.items():
            a = v[...]
            if v.ndim == 0:
                out[k] = np.asarray(a).item()
                continue
            a = np.asarray(a)
            if a.dtype.kind == "f":
                a = a.astype(np.float64)
            elif a.dtype.kind in "iub":
                a = a.astype(np.int32)
            else:
                continue
            out[k] = cp.asarray(np.ascontiguousarray(a))
    for cur, start in (("air_temperature", "physics_timestep_initial_air_temperature"),
                       ("x_wind", "physics_timestep_initial_x_wind"), ("y_wind", "physics_timestep_initial_y_wind"),
                       ("tracer_concentration", "physics_timestep_initial_tracer_concentration")):
        if cur not in out and start in out:
            out[cur] = out[start].copy()
    return out


def run_columns(pool_path: str, *, only=(), sizes=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7), radiation_data=None,
                drag_overrides=None, log=print) -> dict:
    """Gate every slot twin of the step on the pool's columns: phase one in the forward's order (the surface loop
    twice), then phase two's microphysics on the state phase one hands it, as the column route runs them; then the
    composed step (both phases recorded and replayed, its dot test in both forms).  ``only`` gates the named slots
    and skips the composition (a partial run: :func:`verdict` then expects only those)."""
    import cupy as cp
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState
    from . import step as S
    from .check import deep_copy, slot_gates, step_gates
    from .stabilize import AdStabilizationPolicy

    pool = load_pool(pool_path)
    classes = cp.asnumpy(pool["column_class"]) if "column_class" in pool else None
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = int(t.shape[0]), int(t.shape[1])
    binder = B.GfsV17Bindings(ncol, nlev, numerics="strict", radiation_data=radiation_data,
                              drag_overrides=dict(drag_overrides or {}))
    bind = binder.bindings()
    # phase two's slots are bound in bindings_full only; phase one keeps the bindings its twins pin byte for byte
    full = binder.bindings_full()
    bind.update({s: full[s] for s in G.MICROPHYSICS})
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    twins = S.registered_twins(check_pins=True)
    state = GfsState(fields=pool)
    out = {"pool": pool_path, "columns": ncol, "levels": nlev,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slots": [],
           "only": list(only)}
    seed = 0
    for scheme, it in S.step_schedule(microphysics=True):
        if scheme in twins and (not only or scheme in only):
            seed += 1
            t0 = time.time()
            # the slot twin under the process's stabilization policy (WOOF_AD_STABILIZE and its switches), as the
            # step twin builds it: with nothing set, every twin is the exact one
            r = slot_gates(bind[scheme], S._instantiate_twin(twins[scheme], AdStabilizationPolicy.from_env()),
                           deep_copy(pool), ctx, sizes=sizes, seed=seed,
                           classes=classes, iteration=it)
            r["iteration"] = it
            r["wall_s"] = time.time() - t0
            out["slots"].append(r)
            if log:
                dot = r.get("dot", {})
                held = (f"; held pairs {r['held_pairs']} (switch columns {r['held_switch_columns']}, failing "
                        f"{len(r.get('held_pairs_failing', []))})" if "held_pairs" in r else "")
                log(f"{scheme} it{it}: inputs {len(r['inputs'])} outputs {len(r['outputs'])}; TL vs FD worst "
                    f"|ratio-1| {r['tl_vs_fd_worst_dev']:.2e} (switch columns {r['switch_columns']}; pairs below FD "
                    f"rounding {r['rounding_limited_pairs']}{held}); dot rel "
                    f"{dot.get('rel', float('nan')):.2e}, independent pair {dot.get('rel_pair', float('nan')):.2e}")
                if "word_gate" in r:
                    log(f"{scheme} it{it}: word gate {r['word_gate']['classes']}; columns "
                        f"{r['word_gate']['columns']}; failing pairs {len(r.get('word_gate_failures', []))}")
        ctx.iteration = it
        bind[scheme](state, ctx)
        cp.cuda.Device().synchronize()
    ctx.iteration = 0
    if not only:
        try:
            step = S.GfsV17StepTwin(bind, microphysics=True)
        except S.GfsV17TwinMissing as e:
            out["whole_step"] = f"REFUSED: {e}"
        else:
            ins = []
            for s, _ in step.schedule:
                if step.twins.get(s) is not None:
                    ins += list(getattr(step.twins[s], "inputs", ()) or ())
            t0 = time.time()
            w = step_gates(step, deep_copy(pool), ctx, inputs=list(dict.fromkeys(ins)), sizes=(), seed=seed + 1)
            out["whole_step"] = "gated"
            out["whole_step_gates"] = {"slots": w["slots"], "dot": w["dot"], "replay_differs": w["replay_differs"],
                                       "inputs": len(w["inputs"]), "outputs": len(w["outputs"]),
                                       "wall_s": time.time() - t0}
            if log:
                d = w["dot"]
                log(f"composed step ({len(w['slots'])} calls, phases one and two): dot rel "
                    f"{d.get('rel', float('nan')):.2e}, independent pair {d.get('rel_pair', float('nan')):.2e}; "
                    f"replay differs in {len(w['replay_differs'])} outputs")
    out["coverage"] = S.coverage()
    return out


def expected_records(only=()) -> dict:
    """What a column report must hold, read from the INSTALLED step (never from the report): one gate row for every
    (slot, surface-loop iteration) of phases one and two whose twin is registered (a fused run's followers are
    covered by its head's row), the composed step's dot record, and the advertised pieces this door does not gate
    on a column pool (outside the physics group), each with its reason.  ``only`` narrows it to a partial run."""
    from woof.core import gfs_v17_bind as B
    from . import step as S
    twins = S.registered_twins(check_pins=True)
    rows = [(s, it) for s, it in S.step_schedule(microphysics=True) if s in twins and (not only or s in only)]
    gated = {s for s, _ in rows}
    gated |= {f for f, head in B.FUSED.items() if head in gated}
    cov = S.coverage()
    not_gated = {} if only else {s: ("outside the physics group: not gated on a column pool" if s in S.OUTSIDE_GROUP
                                     else "no gate row in this door") for s in cov["have"] if s not in gated}
    return {"rows": rows, "composed": not only, "not_gated": not_gated}


def _dot_fails(where: str, dot: dict, dot_bar: float, inputs=None, outputs=None) -> list:
    import math
    bad = []
    nonfinite = dot.get("nonfinite_words") or {}
    if nonfinite:
        bad.append(f"{where}: non-finite tangent/adjoint words in {len(nonfinite)} fields "
                   f"({sum(int(v) for v in nonfinite.values())} words)")
    if "rel" not in dot and "rel_pair" not in dot:
        # only a slot with no active input or no active output has no dot test, and the row must show that
        if inputs is None or (inputs and outputs):
            bad.append(f"{where}: no dot record")
        return bad
    # both forms, each at the bar: the squares pair alone cannot see an adjoint error E with E M skew
    for key, name in (("rel", "dot (sum of squares)"), ("rel_pair", "dot (independent pair)")):
        rel = dot.get(key)
        # a NaN compares False with the bar: a twin whose tangent or adjoint is non-finite must fail, not pass
        if rel is None:
            bad.append(f"{where}: {name}: no record")
        elif not math.isfinite(rel) or rel > dot_bar:
            bad.append(f"{where}: {name} {rel:.2e}")
    return bad


def verdict(rep: dict, tl_bar: float = 1e-6, dot_bar: float = 1e-12, expected=None) -> list:
    """Failures of a column report: each slot whose gates fail the bars (TL vs FD off the switch columns within
    ``tl_bar`` of 1, no word where the tangent differs from a smooth forward, never dropped as a switch point; the
    dot test in BOTH forms within ``dot_bar``), and each record the installed step expects that the report lacks
    (:func:`expected_records`, read from the installed code unless ``expected`` is given): a report with a slot
    missing, a row without its gates, or no rows at all is a failure, never a pass."""
    import math
    if expected is None:
        expected = expected_records(tuple(rep.get("only") or ()))
    bad = []
    rows = rep.get("slots") or []
    have = {(r.get("slot"), int(r.get("iteration", 0) or 0)) for r in rows}
    for s, it in expected.get("rows", ()):
        if (s, int(it)) not in have:
            bad.append(f"{s} it{it}: no gate record (the installed step gates it; a report without it is no pass)")
    for r in rows:
        where = r.get("slot", "?")
        dev = r.get("tl_vs_fd_worst_dev")
        if dev is None:
            bad.append(f"{where}: no TL vs FD record")
        elif not math.isfinite(dev) or dev > tl_bar:
            bad.append(f"{where}: TL vs FD {dev:.2e}")
        for pair in r.get("unresolved_pairs_off_pointwise", []):
            bad.append(f"{where}: {pair} below FD rounding and not pointwise within it at any size")
        for pair in r.get("held_pairs_failing", []):
            bad.append(f"{where}: held pair fails: {pair}")
        for f in r.get("word_gate_failures", []):
            bad.append(f"{where}: word gate: {f}")
        for pair in r.get("pairs_with_wrong_words", []):
            bad.append(f"{where}: {pair}")
        bad += _dot_fails(where, r.get("dot") or {}, dot_bar, r.get("inputs", ()), r.get("outputs", ()))
    if expected.get("composed"):
        w = rep.get("whole_step_gates")
        if not w:
            bad.append(f"composed step: no gate record ({rep.get('whole_step', 'not run')})")
        else:
            bad += _dot_fails("composed step", w.get("dot") or {}, dot_bar)
            if w.get("replay_differs"):
                bad.append(f"composed step: the replayed forward differs in {', '.join(w['replay_differs'])}")
    return bad


def not_gated(expected=None) -> dict:
    """The advertised pieces this door does not gate on a column pool, {piece: reason}: printed by name, so a
    column PASS is never read as covering them."""
    return dict((expected or expected_records()).get("not_gated", {}))


def dump(rep: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(rep, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
