#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cut the coupled gfs_v17 window's chain for one tendency multiplier: where does the tangent leave the forward?

    python tools/ad/gfs_v17_param_chain.py param-grad --suite gfs_v17 --mesh MESH --init INIT --steps N --out OUT ...

The words are param-grad's own (the same window is built by the same door code).  In place of the door's check the
tool takes ONE multiplier alpha_f of the tendencies the physics hands the dynamics (``CHAIN_FIELD``: theta, u, v, qv,
...; alpha = 1 is the forecast) and compares, stage by stage along the window,

* the tangent of the stage's output for d(alpha_f) = 1 (the window's own tangent-linear run from a zero start, with
  the recorded tendency of f added to the physics' tendency tangent at every step), with
* the centred difference (stage(1 + h) - stage(1 - h)) / 2h of the window's forward run with that tendency scaled,
  at each size of ``CHAIN_H`` (default 0.3,0.1 for a wind tendency, 0.1,0.03 for the others).

Stages of step k, in the order the step runs them: ``prep k`` (the column state handed to the physics), ``phys k``
(the tendencies the physics returns, before the multiplier), ``dyn k`` (the dycore state after the dynamics),
``mp k`` (after the microphysics, the step's end) and ``rate k`` (the microphysics heating the next step carries).
Beside each size's dJ the measure is split by column (its change from the tangent and from the difference of the end
state, column by column): how many columns agree, how much of the gap the worst 1 % and 5 % of them carry, and the
ratio without them.  A line per stage and field: the two norms, the relative difference and the projection <tl, fd> / <fd, fd>; the first
stage whose fields part is where the derivative of the chain is wrong (two sizes tell an error from a switch or
rounding: an error stays, the others move with h).  ``CHAIN_ADJOINT=1`` also runs the adjoint and prints each
step's share of dJ/d(alpha_f) beside the tangent's and the differences' dJ.

``CHAIN_AUDIT=N`` audits every kernel launch of the tangent run's first N derivative engines (the preparation, the
dynamics and the microphysics preparation of step 0 are the first three) against the rule the engine used for it:

* ``primal``: the rule's own forward (the values its tangent is of) against what the forecast's kernel wrote; a
  rule generated from an older text of a kernel shows here;
* ``deriv``: the rule's tangent against a centred difference of the rule's forward along the same input tangents,
  both in binary64 for the generated rules (binary32, coarser, for the few analytical ones).

One line a kernel, worst launch first.  Kernels that take or write a table of device pointers are listed as not
audited.  ``CHAIN_H=`` (empty) skips the scaled forwards (an audit alone).  A kernel whose forward takes the sign of
an input (the upwind corrections of ``transport_edge_values_hoist_v841`` and ``tendency_w_to_omega``) shows a large
``deriv`` whenever that input's tangent is large beside it: the difference divides the jumps of the edges that change
sign by the size, and the rule holds the sign, as a derivative does everywhere but on the jump.

A developer tool for the derivative's gate; it changes nothing of the window.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

STATE = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")


def _host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a, np.float64)


def _flat(tree: dict, prefix: str = "") -> dict:
    return {prefix + k: _host(v) for k, v in tree.items()}


def _state(snap: dict, names) -> dict:
    out = {k: _host(snap[k]) for k in STATE if k != "scalars"}
    sc = _host(snap["scalars"])
    for i, n in enumerate(names):
        out["scalars." + n] = sc[i]
    return out


def compare(tl: dict, fd: dict) -> dict:
    rows = {}
    for name in sorted(set(tl) | set(fd)):
        a = tl.get(name)
        b = fd.get(name)
        if a is None or b is None:
            n = float(np.linalg.norm(a if a is not None else b))
            if n > 0.0:
                rows[name] = {"tl": float(np.linalg.norm(a)) if a is not None else None,
                              "fd": float(np.linalg.norm(b)) if b is not None else None, "only": True}
            continue
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na == 0.0 and nb == 0.0:
            continue
        rows[name] = {"tl": na, "fd": nb,
                      "rel": float(np.linalg.norm(a - b) / nb) if nb > 0.0 else float("inf"),
                      "proj": float(np.sum(a * b) / np.sum(b * b)) if nb > 0.0 else float("nan")}
        rows[name].update(by_column(a, b))
    return rows


def by_column(a: np.ndarray, b: np.ndarray) -> dict:
    """The same comparison column by column (the last axis: cells or edges).  A forward with switches moves a few
    columns by a jump, which a difference divides by the size and a norm over the mesh is then carried by; a wrong
    derivative is wrong in the typical column.  ``median``: the median column's relative difference; ``good``: the
    share of the moving columns within 5 %; ``worst``: the share of the squared difference the worst 1 % of the
    columns carry; ``rel_rest``, ``proj_rest``: the mesh comparison without those columns."""
    if a.ndim < 2:
        return {}
    a2 = a.reshape(-1, a.shape[-1])
    b2 = b.reshape(-1, b.shape[-1])
    e = np.sqrt(np.sum((a2 - b2) ** 2, axis=0))
    f = np.sqrt(np.sum(b2 ** 2, axis=0))
    t = np.sqrt(np.sum(a2 ** 2, axis=0))
    floor = 1.0e-6 * max(float(f.max()), float(t.max()))
    moving = np.maximum(f, t) > floor
    n = int(np.count_nonzero(moving))
    if n < 100:
        return {"columns": n}
    r = e[moving] / np.maximum(f[moving], floor)
    top = max(1, n // 100)
    order = np.argsort(e)
    rest = order[:-top]
    worst = float(np.sum(e[order[-top:]] ** 2) / max(float(np.sum(e ** 2)), 1.0e-300))
    fr = float(np.sqrt(np.sum(f[rest] ** 2)))
    return {"columns": n, "median": float(np.median(r)), "good": float(np.mean(r <= 0.05)), "worst": worst,
            "rel_rest": float(np.sqrt(np.sum(e[rest] ** 2)) / fr) if fr > 0.0 else float("inf"),
            "proj_rest": (float(np.sum(a2[:, rest] * b2[:, rest]) / np.sum(b2[:, rest] ** 2)) if fr > 0.0
                          else float("nan"))}


def measure_by_column(seed: dict, tl_end: dict, fd_end: dict, names) -> dict:
    """The measure's change split by column: each column's share of dJ from the tangent and from the centred
    difference of the end state (both through dJ/dx at the recorded end, so the split is of the same linear measure).

    A gradient that is right against a forward that jumps in a few columns reads as: the sums differ, the typical
    column agrees, the worst 1 % of the measure's columns carry the difference, and without them the ratio is 1.
    A gradient that is wrong reads as a ratio off 1 with or without them."""
    g_rho = np.asarray(seed["rho"], np.float64)
    g_rt = np.asarray(seed["rho_theta"], np.float64)
    g_sc = np.asarray(seed["scalars"], np.float64)

    def split(end):
        c = np.sum(g_rho * end["rho"] + g_rt * end["rho_theta"], axis=0)
        for i, n in enumerate(names):
            key = "scalars." + n
            if key in end:
                c = c + np.sum(g_sc[i] * end[key], axis=0)
        return c

    c_tl, c_fd = split(tl_end), split(fd_end)
    inside = (np.sum(np.abs(g_rho) + np.abs(g_rt), axis=0) + np.sum(np.abs(g_sc), axis=(0, 1))) > 0.0
    n = int(np.count_nonzero(inside))
    if n < 100:
        return {"columns": n}
    c_tl, c_fd = c_tl[inside], c_fd[inside]
    diff = np.abs(c_fd - c_tl)
    order = np.argsort(diff)
    out = {"columns": n, "tangent": float(np.sum(c_tl)), "difference": float(np.sum(c_fd)),
           "ratio": float(np.sum(c_fd) / np.sum(c_tl)) if np.sum(c_tl) else float("nan"),
           "abs_gap": float(np.sum(diff)), "abs_tangent": float(np.sum(np.abs(c_tl)))}
    scale = float(np.median(np.abs(c_tl)))
    out["columns_within_5pct"] = float(np.mean(diff <= 0.05 * np.maximum(np.abs(c_tl), scale)))
    for label, share in (("1pct", 100), ("5pct", 20)):
        top = max(1, n // share)
        rest = order[:-top]
        out[f"worst_{label}_carry"] = float(np.sum(diff[order[-top:]]) / max(float(np.sum(diff)), 1.0e-300))
        out[f"ratio_without_worst_{label}"] = (float(np.sum(c_fd[rest]) / np.sum(c_tl[rest]))
                                              if np.sum(c_tl[rest]) else float("nan"))
    # the mesh columns that carry the gap, largest first (the worst 5 %): for reading beside a list made from the
    # forward's own branch records. This list is ranked BY the gap, so it is a reading, never a judge: a column is
    # set aside in a check only by the forward's own record of a changed branch.
    cols = np.flatnonzero(inside)
    top = max(1, n // 20)
    worst = order[-top:][::-1]
    out["worst_columns"] = [{"column": int(cols[i]), "tangent": float(c_tl[i]), "difference": float(c_fd[i])}
                            for i in worst]
    return out


class Audit:
    """Each launch of a tangent engine against the rule used for it (see the module's words)."""

    def __init__(self):
        self.rows: dict = {}
        self.skipped: dict = {}

    def watch(self, eng):
        import cupy as cp
        from woof.hex.ad.compiled import engine as E
        orig = eng.run_cuda_tl_launch
        audit = self

        def norm(a):
            return float(cp.linalg.norm(a.astype(cp.float64).ravel()))

        def launch(kernel_fn, kname, grid, block, kargs, kwargs):
            if not eng.tl_active or eng._in_hook or kname in E.NOOP_KERNELS:
                return orig(kernel_fn, kname, grid, block, kargs, kwargs)
            name = E.canonical_kernel(kname)
            entry = eng.registry.get(name)
            if entry is None:
                return orig(kernel_fn, kname, grid, block, kargs, kwargs)
            kl = list(kargs)
            arrays = {i: a for i, a in enumerate(kl) if isinstance(a, cp.ndarray)}
            if name in getattr(E, "_POINTER_TABLE_OUT_ROWS", {}) or any(a.dtype == cp.uint64 for a in arrays.values()):
                audit.skipped[name] = audit.skipped.get(name, 0) + 1
                return orig(kernel_fn, kname, grid, block, kargs, kwargs)
            try:
                tang = {}
                for i in entry.active_in_indices:
                    if i in arrays:
                        t = eng.tl_view(kl[i], create=False)
                        if t is not None and float(cp.abs(t).max()) > 0.0:
                            tang[i] = t.astype(cp.float64)
                before = {i: a.copy() for i, a in arrays.items()}
            except Exception as error:   # the audit never stops the run
                audit.rows.setdefault(name, {"n": 0}).setdefault("errors", []).append(repr(error)[:200])
                return orig(kernel_fn, kname, grid, block, kargs, kwargs)
            res = orig(kernel_fn, kname, grid, block, kargs, kwargs)
            row = audit.rows.setdefault(name, {"n": 0, "primal": 0.0, "deriv": 0.0, "with_tangent": 0})
            row["n"] += 1
            try:
                meta = eng._build_meta(grid, block, kl, kwargs)
                branch = getattr(E, "_FWD_BRANCH_OUT_INDICES", {}).get(name)
                fwd_out = ({oi: kl[oi] for oi in branch if oi < len(kl) and isinstance(kl[oi], cp.ndarray)}
                           if branch is not None else None)
                # primal: the rule's forward against the kernel's own outputs
                v = entry.fwd(dict(before), meta)
                for oi in entry.active_out_indices:
                    if oi in v and oi in arrays:
                        nb = norm(kl[oi])
                        if nb > 0.0:
                            rel = norm(v[oi].astype(cp.float64) - kl[oi].astype(cp.float64)) / nb
                            if rel > row["primal"]:
                                row["primal"], row["primal_out"] = rel, oi
                del v
                if not tang:
                    return res
                row["with_tangent"] += 1
                scale = [norm(before[i]) / norm(t) for i, t in tang.items() if norm(before[i]) > 0.0]
                if not scale:
                    return res
                # a generated rule runs in binary64 too; an analytical one (is_special) has a binary32 forward only
                wide = not getattr(entry, "is_special", False)
                if wide:
                    extra = {"precision": "f64"}
                    if fwd_out is not None:
                        extra["fwd_outputs"] = fwd_out
                    try:
                        d = entry.jvp(dict(before), dict(tang), meta, **extra)
                        base = 1.0e-5
                    except TypeError:   # a rule with a binary32 form only
                        wide = False
                if not wide:
                    d = entry.jvp(dict(before), {i: t.astype(cp.float32) for i, t in tang.items()}, meta)
                    base = 1.0e-2
                # one size for the whole launch cannot suit every input (a field near zero with a large tangent
                # asks for a tiny one, under which the others' differences are rounding; a kernel that switches on
                # a sign jumps where a larger one crosses it): three sizes, each output judged at its best
                sizes_h = sorted({base * min(scale), base * float(np.median(scale)), base * max(scale)})

                def moved(sign, h):
                    inp = dict(before)
                    for i, t in tang.items():
                        x = before[i].astype(cp.float64) + sign * h * t
                        inp[i] = x if wide else x.astype(cp.float32)
                    return entry.fwd(inp, meta, precision="f64") if wide else entry.fwd(inp, meta)

                best: dict = {}
                for h in sizes_h:
                    plus, minus = moved(+1.0, h), moved(-1.0, h)
                    for oi in entry.active_out_indices:
                        if oi in plus and oi in d and d[oi] is not None:
                            fd = (plus[oi].astype(cp.float64) - minus[oi].astype(cp.float64)) / (2.0 * h)
                            nb = norm(fd)
                            na = norm(d[oi])
                            if nb > 0.0 or na > 0.0:
                                rel = norm(d[oi].astype(cp.float64) - fd) / nb if nb > 0.0 else float("inf")
                                if not (rel >= best.get(oi, (float("inf"),))[0]):
                                    best[oi] = (rel, na, nb)
                    del plus, minus
                for oi, (rel, na, nb) in best.items():
                    if rel > row["deriv"] or rel != rel:
                        row["deriv"], row["deriv_out"], row["deriv_launch"] = rel, oi, row["n"]
                        row["deriv_norms"] = [na, nb]
                        row["binary64"] = wide
                del d
            except Exception as error:
                row.setdefault("errors", []).append(repr(error)[:300])
            return res

        eng.run_cuda_tl_launch = launch
        return eng

    def report(self) -> dict:
        order = sorted(self.rows, key=lambda n: -max(self.rows[n].get("deriv", 0.0), self.rows[n].get("primal", 0.0)))
        for name in order:
            row = self.rows[name]
            print(f"audit: {name:44s} launches {row['n']:5d} with tangent {row.get('with_tangent', 0):5d} "
                  f"primal {row.get('primal', 0.0):.3e} deriv {row.get('deriv', 0.0):.3e}"
                  + (f" (output {row.get('deriv_out')}, launch {row.get('deriv_launch')}, |tl| "
                     f"{row['deriv_norms'][0]:.3e} |fd| {row['deriv_norms'][1]:.3e}"
                     f"{'' if row.get('binary64', True) else ', binary32'})" if "deriv_norms" in row else "")
                  + (f" ERRORS {len(row['errors'])}: {row['errors'][0]}" if row.get("errors") else ""), flush=True)
        if self.skipped:
            print("audit: not audited (a table of device pointers): "
                  + ", ".join(f"{n} x{c}" for n, c in sorted(self.skipped.items())), flush=True)
        return {"kernels": self.rows, "not_audited": self.skipped}


def chain(r, args) -> int:
    import cupy as cp
    from woof.hex.ad import gfs_v17_door as D
    from woof.hex.ad.compiled import engine as E
    field = os.environ.get("CHAIN_FIELD", "u")
    # the default sizes: a wind tendency's share of a mean temperature is small, so its difference needs the larger
    # sizes to stand clear of the binary32 dynamics' rounding; the others take the door's own 0.03 and one above
    default = "0.3,0.1" if field in ("u", "v") else "0.1,0.03"
    sizes = [float(x) for x in os.environ.get("CHAIN_H", default).split(",") if x]
    if field not in D.PARAMS:
        raise SystemExit(f"CHAIN_FIELD {field!r}: one of {', '.join(D.PARAMS)}")
    win, op, names = r.window, r.physics, list(r.window.scalar_names)
    key = "d" + field
    metric = getattr(args, "metric", None) or "theta_m"
    w, where, levels = D.region_weights(r, args, "param-grad")
    xN = r.forward()
    jf = D._jfun(metric, w, levels, r.column)
    j0 = jf(xN)
    seed = D.metric_seed(xN, metric, w, levels, r.column)
    doc = {"field": field, "sizes": sizes, "metric": metric, "region": where, "J": j0, "steps": r.steps,
           "mesh": r.mesh["mesh"], "dt_s": r.dt}
    print(f"chain: alpha_{field} on {r.mesh['mesh']}, {r.steps} steps of {r.dt:g} s; J = {j0:.9f} ({metric}, {where})",
          flush=True)

    # ---- the adjoint's dJ/d(alpha_f), step by step (optional)
    if os.environ.get("CHAIN_ADJOINT") == "1":
        shares = {}
        orig_ad = op.ad_step

        def ad_step(k, atend, a_pool, dt):
            for f in D.PARAMS:
                if "d" + f in atend and f in win.ext_tables[k]:
                    shares.setdefault(f, {})[k] = D.tendency_dot(atend["d" + f], win.ext_tables[k][f])
            return orig_ad(k, atend, a_pool, dt)

        op.ad_step = ad_step
        try:
            r.adjoint(seed)
        finally:
            op.ad_step = orig_ad
        doc["adjoint"] = {f: {"by_step": {str(k): v for k, v in sorted(s.items())}, "sum": sum(s.values())}
                          for f, s in shares.items()}
        for f, s in shares.items():
            print(f"chain: adjoint dJ/d(alpha_{f}) = {sum(s.values()): .6e}  by step "
                  + " ".join(f"{k}:{v: .4e}" for k, v in sorted(s.items())), flush=True)

    # ---- the tangent for d(alpha_f) = 1, stage by stage
    t0 = time.monotonic()
    tl: dict = {}
    orig_tl, orig_p2tl = op.tl_step, win._phase2_tl

    def tl_step(k, datm, dscal, d_pool, dt):
        tl[f"prep {k}"] = {**_flat(datm, "atm."), **_flat(dscal, "scal.")}
        dtend, pool = orig_tl(k, datm, dscal, d_pool, dt)
        tl[f"phys {k}"] = _flat(dtend)
        mine = cp.asarray(win.ext_tables[k][field], dtype=cp.float64)
        dtend[key] = (cp.asarray(dtend[key], dtype=cp.float64) + mine) if key in dtend else mine
        return dtend, pool

    def phase2_tl(k, dx):
        tl[f"dyn {k}"] = _state(dx, names)
        dx_new, d_rate = orig_p2tl(k, dx)
        tl[f"mp {k}"] = _state(dx_new, names)
        tl[f"rate {k}"] = {"rate": _host(d_rate)}
        return dx_new, d_rate

    op.tl_step, win._phase2_tl = tl_step, phase2_tl
    audit_engines = int(os.environ.get("CHAIN_AUDIT", "0") or 0)
    audit = Audit() if audit_engines > 0 else None
    orig_new = win._new_tl_engine
    made = {"n": 0}

    def new_tl_engine():
        eng = orig_new()
        made["n"] += 1
        return audit.watch(eng) if made["n"] <= audit_engines else eng

    if audit is not None:
        win._new_tl_engine = new_tl_engine
    try:
        zero = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
        dxN = D.to_host(win.run_tl(zero))
    finally:
        op.tl_step, win._phase2_tl = orig_tl, orig_p2tl
        if audit is not None:
            del win._new_tl_engine
    if audit is not None:
        doc["audit"] = audit.report()
    slope = D.vdot(seed, dxN)
    doc["tangent_dJ"] = slope
    print(f"chain: tangent dJ/d(alpha_{field}) = {slope: .6e}  ({time.monotonic() - t0:.0f} s)", flush=True)

    # ---- the forward with the tendency scaled, stage by stage
    def forward(alpha: float):
        cap: dict = {}
        step = {"k": 0}
        orig_fw, orig_p2 = op.forward_step, win._phase2_forward

        def forward_step(k, atm, scal, dt):
            step["k"] = k
            cap[f"prep {k}"] = {**_flat(atm, "atm."), **_flat(scal, "scal.")}
            tend = orig_fw(k, atm, scal, dt)
            cap[f"phys {k}"] = _flat(tend)
            return D.scale_tendencies(tend, alpha, field)

        def phase2_forward(kernel_cache):
            k = step["k"]
            cap[f"dyn {k}"] = _state(E.snapshot_dycore_state(win.dycore), names)
            rate, rec = orig_p2(kernel_cache)
            cap[f"mp {k}"] = _state(E.snapshot_dycore_state(win.dycore), names)
            if rate is not None:
                cap[f"rate {k}"] = {"rate": _host(rate)}
            return rate, rec

        op.forward_step, win._phase2_forward = forward_step, phase2_forward
        try:
            end = win.forward_from(win.x0, r.steps)
        finally:
            op.forward_step, win._phase2_forward = orig_fw, orig_p2
        return cap, jf({k: end[k] for k in STATE})

    doc["sizes_out"] = {}
    previous = None
    for h in sizes:
        t0 = time.monotonic()
        plus, jp = forward(1.0 + h)
        minus, jm = forward(1.0 - h)
        fd = {stage: {n: (plus[stage][n] - minus[stage][n]) / (2.0 * h) for n in plus[stage] if n in minus[stage]}
              for stage in plus if stage in minus}
        del plus, minus
        dj = (jp - jm) / (2.0 * h)
        one = (jp - j0) / h
        out = {"dJ_centred": dj, "dJ_one_sided": one, "ratio_tangent": dj / slope if slope else float("nan"),
               "stages": {}}
        print(f"chain: h={h:g}: centred dJ = {dj: .6e} (one-sided {one: .6e}); centred / tangent = "
              f"{dj / slope if slope else float('nan'):.6f}  ({time.monotonic() - t0:.0f} s)", flush=True)
        if "adjoint" in doc and field in doc["adjoint"] and doc["adjoint"][field]["sum"]:
            out["ratio_adjoint"] = dj / doc["adjoint"][field]["sum"]
            print(f"chain: h={h:g}: centred / adjoint = {out['ratio_adjoint']:.6f}", flush=True)
        last = f"mp {r.steps - 1}" if f"mp {r.steps - 1}" in fd else f"dyn {r.steps - 1}"
        if last in fd and last in tl:
            cols = measure_by_column(seed, tl[last], fd[last], names)
            out["measure_by_column"] = cols
            if "ratio" in cols:
                print(f"chain: h={h:g}: the measure by column ({cols['columns']} columns): difference / tangent "
                      f"{cols['ratio']:.6f}; columns within 5% {cols['columns_within_5pct']:.3f}; the worst 1% carry "
                      f"{cols['worst_1pct_carry']:.3f} of the gap and without them the ratio is "
                      f"{cols['ratio_without_worst_1pct']:.6f}; the worst 5% carry {cols['worst_5pct_carry']:.3f}, "
                      f"without them {cols['ratio_without_worst_5pct']:.6f}", flush=True)
        for stage in sorted(fd, key=lambda s: (int(s.split()[1]), ("prep", "phys", "dyn", "mp", "rate").index(s.split()[0]))):
            rows = compare(tl.get(stage, {}), fd[stage])
            out["stages"][stage] = rows
            for name, row in rows.items():
                if row.get("only"):
                    print(f"chain: h={h:g} {stage:7s} {name:28s} tl {row['tl']} fd {row['fd']}  ONE SIDE ONLY", flush=True)
                else:
                    cols = (f" | columns {row['columns']}: median {row['median']:.2e} within 5% {row['good']:.3f} "
                            f"worst 1% carry {row['worst']:.3f}; without them rel {row['rel_rest']:.3e} proj "
                            f"{row['proj_rest']:.5f}" if "median" in row else "")
                    print(f"chain: h={h:g} {stage:7s} {name:28s} |tl| {row['tl']:.4e} |fd| {row['fd']:.4e} "
                          f"rel {row['rel']:.3e} proj {row['proj']:.5f}{cols}", flush=True)
            if previous is not None and stage in previous:
                for name in fd[stage]:
                    if name in previous[stage]:
                        nb = float(np.linalg.norm(previous[stage][name]))
                        if nb > 0.0:
                            rows.setdefault(name, {})["fd_against_larger_h"] = float(
                                np.linalg.norm(fd[stage][name] - previous[stage][name]) / nb)
        doc["sizes_out"][f"{h:g}"] = out
        previous = fd
    doc["not_carried"] = D.not_carried(win)
    for line in D.not_carried_lines("chain", doc["not_carried"]):
        print(line, flush=True)
    path = os.path.join(str(r.out), f"chain-{field}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    print(f"chain: wrote {path}", flush=True)
    return 0


def main() -> int:
    from woof.hex.ad import gfs_v17_door as D
    D._param_grad = chain
    from woof.hex.cli import entry
    sys.argv = ["woof hex"] + sys.argv[1:]
    return entry()


if __name__ == "__main__":
    sys.exit(main())
