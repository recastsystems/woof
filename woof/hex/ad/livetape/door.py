# SPDX-License-Identifier: Apache-2.0
"""The live-tape back end's door: kernel-level checks on launches captured from a real forecast.

``woof hex adjoint-test --ad-backend livetape --livetape-capture CAPTURE.npz`` (or :func:`run` from Python) checks the
tangent-linear and adjoint of the SA-TKE-EDMF kernels on the arguments the forecast really passed, captured
through the engine's launch observer by :mod:`woof.hex.ad.livetape.capture`:

* G1  the tangent kernel's primal against the engine's own kernel on the captured inputs, word for word;
* G2  <TL(dx), w> against <dx, AD(w)>, per input field, float64: the difference against the magnitude of the summed
      terms (sum |TL_i w_i|) at most 1e-12, both sums exact (math.fsum); the plain relative difference is recorded too;
* G3  Taylor test of the tangent against finite differences of the engine's own kernel (same source,
      float64), per input field, each word stepped in proportion to its own value, relative sizes 1e-2 .. 1e-10:
      a Taylor pass (remainder slope >= 1.8 over two decades above the rounding floor) or a first-order pass
      (the difference within 2 % of the tangent at three consecutive sizes, steady to 2 %), recorded as which, as
      woof.ad.gates defines them (one-sided differences here).  Columns whose boundary-layer top level (kpbl)
      moves at a size are counted and left out of the per-output-field error; a step that would overflow the
      engine's column workspace (which the engine refuses by name) is dropped and counted;
* G4  the adjoint twice gives the same bytes; a zero weight gives exactly zero; a zero tangent gives zero.

What this does NOT do: a whole model step.  The live tape of a whole step needs the dynamics' and the
column glue's derivatives too (see :data:`WHOLE_STEP_REFUSAL`); that is refused by name, not approximated.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from . import kernels as K

#: Why the whole-step live tape is refused (printed by the door; every item is a real missing piece).
WHOLE_STEP_REFUSAL = (
    "a whole-step live tape of the tempo_edmf suite is not offered: the engine's launch observer sees the "
    "physics column kernels but not hex's dynamics kernels (hex's own modules) nor the CuPy array code that binds "
    "the columns and recovers the rates (bind_physics_columns, recover_physics_rates), and this back end ships "
    "derivatives for the SA-TKE-EDMF kernels only (no revised MM5 surface layer, GFS SAS, NSCV, Noah-MP, GSL drag, "
    "RTE+RRTMGP or TEMPO 3.2.5 derivative on this route); a tape missing those would return a gradient that is "
    "silently wrong, so the step adjoint stays on the plan back end's hrrrv5 rows")

#: Why the outside drop's checkpointed window is not carried (its own gate failed).
CHECKPOINT_REFUSAL = (
    "no checkpointed window is offered on this back end: the source this back end comes from checkpointed a "
    "whole-step tape whose checkpointed gradient differed from the stored one by 1.25e-5 against its own 1e-10 "
    "bar; with no whole-step tape here there is nothing to checkpoint, and the kernel adjoints are column-local "
    "and stateless")

#: Taylor step sizes, relative: each input word moves by at most a few times this fraction of its own value.
SIZES = tuple(10.0 ** (-k) for k in range(2, 11))
#: WOOF_HEX_LIVETAPE_PROGRESS=1 names each field and size on stderr as it runs (to place a kernel fault).
_PROGRESS = os.environ.get("WOOF_HEX_LIVETAPE_PROGRESS") == "1"
DOT_BAR = 1e-12
SLOPE_BAR = 1.8


def _rng(seed):
    return np.random.default_rng(seed)


def _dot(a, b):
    """Inner product with each product rounded once and the sum exact (math.fsum), so the dot test's own
    summation error does not read as a transpose error."""
    return math.fsum((a * b).ravel().get().tolist())


def _abs_dot(a, b):
    return math.fsum(abs((a * b)).ravel().get().tolist())


def _norm(a):
    import cupy as cp
    return float(cp.linalg.norm(a.ravel()).get())


def _slope(sizes, rem, floor):
    """Best remainder slope over any window of >= 3 consecutive sizes spanning >= 2 decades above the floor."""
    best = None
    logs = [(math.log10(h), math.log10(r)) for h, r in zip(sizes, rem) if r > floor and r > 0]
    for i in range(len(logs)):
        for j in range(i + 2, len(logs)):
            if logs[i][0] - logs[j][0] < 2.0 - 1e-9:
                continue
            xs = np.array([p[0] for p in logs[i:j + 1]]); ys = np.array([p[1] for p in logs[i:j + 1]])
            if len(xs) != j - i + 1:
                continue
            s = float(np.polyfit(xs, ys, 1)[0])
            best = s if best is None else max(best, s)
    return best


def _scale_of(block):
    """The field's own spread: its standard deviation, or its mean magnitude where the field is (nearly) uniform
    (a spread below 1e-6 of the magnitude would give steps below the field's own rounding); 0.0 for a field that is
    zero everywhere."""
    import cupy as cp
    s = float(cp.std(block).get())
    m = float(cp.mean(cp.abs(block)).get())
    return s if s >= 1e-6 * m and s > 0 else m


# ------------------------------------------------------------------------------------------------ the column
def check_column(packed, km, ntrac, dt, table, *, seed=20261125, fields=None, engine_out=None):
    """The four checks on one captured satmedmf_column launch.  Returns a JSON-able receipt section."""
    import cupy as cp
    t0 = time.time()
    packed = cp.asfortranarray(cp.asarray(packed, dtype=cp.float64))
    table = cp.asarray(table, dtype=cp.float64)
    nc = packed.shape[0]
    in_blocks, out_blocks = K.column_layout(km, ntrac)
    ref, kpbl0 = K.column_forward(packed, km, ntrac, dt, table)
    prim, _, _ = K.column_tangent(packed, None, km, ntrac, dt, table)
    g1_words = int(cp.count_nonzero(prim.view(cp.uint64) != ref.view(cp.uint64)).get())
    g1 = {"words": int(ref.size), "words_differing": g1_words,
          "max_rel": float((cp.abs(prim - ref) / cp.maximum(cp.abs(ref), 1e-300)).max().get()),
          "holds": g1_words == 0}
    if engine_out is not None:
        cap = cp.asarray(engine_out)
        g1["captured_output_words_differing_from_rerun"] = int(cp.count_nonzero(cap.view(cp.uint64) != ref.view(cp.uint64)).get())

    rng = _rng(seed)
    # output weights: each output field scaled to unit spread so no field drowns the others
    w = cp.zeros_like(ref)
    for name, a, n in out_blocks:
        blk = ref[:, a:a + n]
        sc = _scale_of(blk) or 1.0
        w[:, a:a + n] = cp.asarray(rng.standard_normal((nc, n))) / sc
    gx, stats = K.column_adjoint(packed, w, km, ntrac, dt, table)
    gx2, _ = K.column_adjoint(packed, w, km, ntrac, dt, table)
    gz, _ = K.column_adjoint(packed, cp.zeros_like(w), km, ntrac, dt, table)
    _, dz, _ = K.column_tangent(packed, cp.zeros_like(packed), km, ntrac, dt, table)
    g4 = {"repeat_bytes_differing": int(cp.count_nonzero(gx.view(cp.uint64) != gx2.view(cp.uint64)).get()),
          "zero_weight_max_abs": float(cp.abs(gz).max().get()),
          "zero_tangent_max_abs": float(cp.abs(dz).max().get()),
          "tape": stats}
    g4["holds"] = g4["repeat_bytes_differing"] == 0 and g4["zero_weight_max_abs"] == 0.0 and g4["zero_tangent_max_abs"] == 0.0

    rows = []
    for name, a, n in in_blocks:
        if fields and name not in fields:
            continue
        blk = packed[:, a:a + n]
        sc = _scale_of(blk)
        zero_field = sc == 0.0
        dx = cp.zeros_like(packed)
        # Each word moves in proportion to its own value: a zero word (no cloud, no rain) stays zero, so the step
        # crosses no non-negativity clamp, and pressures keep their order at the small sizes.  The dot test is
        # linear and takes the same direction.
        dx[:, a:a + n] = cp.asarray(rng.standard_normal((nc, n))) * (cp.abs(blk) if not zero_field else 1.0)
        _, jdx, _ = K.column_tangent(packed, dx, km, ntrac, dt, table)
        lhs, rhs = _dot(jdx, w), _dot(dx, gx)
        dot_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
        # The same difference against the magnitude of the terms summed (sum |TL_i w_i|): a dot product that cancels
        # leaves the two sides' own rounding large against the cancelled sum, not against the terms.
        dot_rel_terms = abs(lhs - rhs) / max(_abs_dot(jdx, w), _abs_dot(dx, gx), 1e-300)
        tl_norm = _norm(jdx)
        rem, switched, per_out, overflowed = [], [], {}, []
        best = None
        for h in (() if zero_field else SIZES):
            if _PROGRESS:
                print(f"[livetape] {name} size {h:.0e}", file=sys.stderr, flush=True)
            fh, kh, spilled = K.column_forward(packed + h * dx, km, ntrac, dt, table, with_highwater=True)
            overflowed.append(spilled)
            if spilled:
                # the engine refuses this state by name (workspace overflow): no finite difference at this size
                rem.append(float("nan")); switched.append(None)
                continue
            fd = fh - ref
            r = _norm(fd - h * jdx)
            rem.append(r)
            moved = kh != kpbl0
            switched.append(int(cp.count_nonzero(moved).get()))
            keep = (~moved)[:, None]
            num = _norm(cp.where(keep, fd / h - jdx, 0.0)); den = _norm(cp.where(keep, jdx, 0.0))
            rel = num / den if den > 0 else (0.0 if num == 0 else float("inf"))
            if math.isfinite(rel) and (best is None or rel < best[1]):
                best = (h, rel)
                per_out = {}
                for oname, oa, on in out_blocks:
                    t = cp.where(keep, jdx[:, oa:oa + on], 0.0); f = cp.where(keep, fd[:, oa:oa + on] / h, 0.0)
                    tn = _norm(t)
                    per_out[oname] = (_norm(f - t) / tn) if tn > 0 else (0.0 if _norm(f) == 0 else None)
        floor = 8 * 2.2e-16 * max(_norm(ref), 1e-300)
        slope = _slope(SIZES, rem, floor) if rem else None
        zero_response = tl_norm == 0.0
        # The first-order pass of woof.ad.gates' G3 (here with one-sided differences of the engine's own kernel):
        # the finite difference within 2 % of the tangent at three consecutive sizes (two decades), steady to 2 %.
        # It is how a field whose remainder cannot show its slope passes: a response linear inside one regime (the
        # surface fluxes), or a sparse species whose larger steps cross positivity switches in some columns.
        ratios = [r / (h * tl_norm) if tl_norm > 0 and r == r else float("inf") for h, r in zip(SIZES, rem)]
        first_order = any(all(x <= 0.02 for x in ratios[i:i + 3]) and max(ratios[i:i + 3]) - min(ratios[i:i + 3]) <= 0.02
                          for i in range(max(0, len(ratios) - 2)))
        if best is None:
            best = (None, None)
        rows.append({
            "input_field": name, "width": n, "field_spread": sc, "direction": "N(0,1) x |word|",
            "dot": {"tl": lhs, "ad": rhs, "rel": dot_rel, "rel_to_terms": dot_rel_terms,
                    "holds": dot_rel_terms <= DOT_BAR or (lhs == 0 and rhs == 0)},
            "taylor": {"sizes": list(SIZES), "remainder": rem, "kpbl_columns_moved": switched,
                       "workspace_overflow_columns": overflowed,
                       "slope": slope, "best_size": best[0], "best_rel_err_unswitched": best[1],
                       "per_output_rel_err_at_best": per_out,
                       "holds": (None if zero_field else
                                 (zero_response or first_order or (slope is not None and slope >= SLOPE_BAR))),
                       "pass": ("zero response" if zero_response else "Taylor" if slope is not None and slope >= SLOPE_BAR
                                else "first-order" if first_order else None),
                       "rel_err_by_size": ratios},
            "tangent_norm": tl_norm, "zero_response": zero_response,
            "zero_field": zero_field,
        })
    return {"kernel": "satmedmf:satmedmf_column", "columns": nc, "levels": km, "tracers": ntrac, "dt": dt,
            "G1": g1, "G4": g4, "fields": rows, "seconds": round(time.time() - t0, 1)}


def check_exner(p, pi, *, seed=20261125):
    import cupy as cp
    p = cp.asfortranarray(cp.asarray(p, dtype=cp.float64)); pi = cp.asarray(pi, dtype=cp.float64)
    rng = _rng(seed)
    e, s = K.exner_forward(p, pi)
    e2, s2, _, _ = K.exner_tangent(p, pi, cp.zeros_like(p), cp.zeros_like(pi))
    g1 = int(cp.count_nonzero(e.view(cp.uint64) != e2.view(cp.uint64)).get()) + int(cp.count_nonzero(s.view(cp.uint64) != s2.view(cp.uint64)).get())
    dp = cp.asarray(rng.standard_normal(p.shape)) * _scale_of(p); dpi = cp.asarray(rng.standard_normal(pi.shape)) * _scale_of(pi)
    we = cp.asarray(rng.standard_normal(p.shape)) / _scale_of(e); ws = cp.asarray(rng.standard_normal(s.shape)) / _scale_of(s)
    _, _, de, ds = K.exner_tangent(p, pi, dp, dpi)
    gp, gpi = K.exner_adjoint(p, pi, we, ws)
    gp2, gpi2 = K.exner_adjoint(p, pi, we, ws)
    lhs = _dot(de, we) + _dot(ds, ws); rhs = _dot(dp, gp) + _dot(dpi, gpi)
    rem = []
    for h in SIZES:
        eh, sh = K.exner_forward(p + h * dp, pi + h * dpi)
        rem.append(math.hypot(_norm(eh - e - h * de), _norm(sh - s - h * ds)))
    slope = _slope(SIZES, rem, 8 * 2.2e-16 * _norm(e))
    zero_g, _ = K.exner_adjoint(p, pi, cp.zeros_like(we), cp.zeros_like(ws))
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
    return {"kernel": "satmedmf:satmedmf_exner", "G1": {"words_differing": g1, "holds": g1 == 0},
            "G2": {"tl": lhs, "ad": rhs, "rel": rel, "holds": rel <= DOT_BAR},
            "G3": {"remainder": rem, "slope": slope, "holds": slope is not None and slope >= SLOPE_BAR},
            "G4": {"repeat_bytes_differing": int(cp.count_nonzero(gp.view(cp.uint64) != gp2.view(cp.uint64)).get())
                   + int(cp.count_nonzero(gpi.view(cp.uint64) != gpi2.view(cp.uint64)).get()),
                   "zero_weight_max_abs": float(cp.abs(zero_g).max().get())}}


def run(capture_path, *, fields=None, max_columns=None, seed=20261125) -> dict:
    """All checks on a capture file written by :mod:`woof.hex.ad.livetape.capture`."""
    bad = K.engine_mismatch()
    if bad:
        raise K.LivetapeRefusal("engine sources differ from the generated kernels' sources: " + ", ".join(bad))
    cap = np.load(capture_path, allow_pickle=False)
    meta = json.loads(str(cap["meta"]))
    out = {"schema": "gpuwm-hex.livetape-adjoint-test/v1", "capture": meta, "whole_step": WHOLE_STEP_REFUSAL,
           "checkpoint": CHECKPOINT_REFUSAL, "checks": []}
    if "column_packed" in cap:
        packed = cap["column_packed"]
        eng = cap["column_out"] if "column_out" in cap else None
        if max_columns:
            packed = packed[:max_columns]; eng = eng[:max_columns] if eng is not None else None
        out["checks"].append(check_column(packed, int(meta["km"]), int(meta["ntrac"]), float(meta["dt"]),
                                          cap["column_table"], seed=seed, fields=fields, engine_out=eng))
    if "exner_p" in cap:
        p, pi = cap["exner_p"], cap["exner_pi"]
        if max_columns:
            p, pi = p[:max_columns], pi[:max_columns]
        out["checks"].append(check_exner(p, pi, seed=seed))
    return out


def failures(receipt: dict) -> list[str]:
    """Every check that did not hold, by kernel and field (empty: all held or were not judgeable by name)."""
    out = []
    for c in receipt["checks"]:
        k = c["kernel"]
        if not c["G1"]["holds"]:
            out.append(f"{k} G1")
        if "fields" in c:
            if not c["G4"]["holds"]:
                out.append(f"{k} G4")
            for r in c["fields"]:
                if not r["dot"]["holds"]:
                    out.append(f"{k} {r['input_field']} G2")
                if r["taylor"]["holds"] is False:
                    out.append(f"{k} {r['input_field']} G3")
        else:
            for g in ("G2", "G3"):
                if not c[g]["holds"]:
                    out.append(f"{k} {g}")
            if c["G4"]["repeat_bytes_differing"] or c["G4"]["zero_weight_max_abs"]:
                out.append(f"{k} G4")
    return out


def summary_lines(receipt: dict) -> list[str]:
    lines = []
    for c in receipt["checks"]:
        if c["kernel"].endswith("satmedmf_column"):
            lines.append(f"{c['kernel']}: {c['columns']} columns x {c['levels']} levels, {c['tracers']} tracers, dt {c['dt']} s")
            lines.append(f"  G1 primal vs engine: {c['G1']['words_differing']} of {c['G1']['words']} words differ")
            lines.append(f"  G4 repeat: {c['G4']['repeat_bytes_differing']} bytes differ; zero weight -> {c['G4']['zero_weight_max_abs']}; "
                         f"zero tangent -> {c['G4']['zero_tangent_max_abs']}; tape peak {c['G4']['tape']['peak_nodes']} nodes")
            for r in c["fields"]:
                t = r["taylor"]
                if r.get("zero_field"):
                    lines.append(f"  {r['input_field']:>7}: dot rel {r['dot']['rel']:.1e}  Taylor not judged: the field is zero "
                                 f"in every column (a step in proportion to its words moves nothing; any other crosses its "
                                 f"non-negativity clamp)  "
                                 f"{'DOT OK' if r['dot']['holds'] else 'FAIL'}")
                    continue
                slope_ok = t["slope"] is not None and t["slope"] >= SLOPE_BAR
                tag = ("zero response" if r["zero_response"] else
                       "first-order (FD within 2 % at 3 sizes; slope " + (f"{t['slope']:.2f}" if t["slope"] is not None else "not measurable") + ")"
                       if t.get("pass") == "first-order" else
                       f"slope {t['slope'] if t['slope'] is None else round(t['slope'], 2)}")
                best = (f"best rel err {t['best_rel_err_unswitched']:.1e} at {t['best_size']:.0e}, kpbl moved in "
                        f"{t['kpbl_columns_moved'][SIZES.index(t['best_size'])]} columns"
                        if t["best_size"] is not None else "no finite difference was finite")
                lines.append(f"  {r['input_field']:>7}: dot rel {r['dot']['rel']:.1e} (terms {r['dot']['rel_to_terms']:.1e})  Taylor {tag}, {best}  "
                             f"{'OK' if r['dot']['holds'] and t['holds'] else 'FAIL'}")
        else:
            lines.append(f"{c['kernel']}: G1 {c['G1']['words_differing']} words differ; G2 rel {c['G2']['rel']:.1e}; "
                         f"G3 slope {c['G3']['slope']}; G4 repeat {c['G4']['repeat_bytes_differing']} bytes, zero {c['G4']['zero_weight_max_abs']}")
    bad = failures(receipt)
    lines.append("held: every check" if not bad else "did not hold: " + ", ".join(bad))
    lines.append("whole step: refused -- " + receipt["whole_step"])
    return lines


def run_door(args) -> int:
    """``woof hex adjoint-test --ad-backend livetape``: capture (from --livetape-plan) or read a capture, then check."""
    from pathlib import Path
    out = Path(getattr(args, "out", None) or ".")
    out.mkdir(parents=True, exist_ok=True)
    capture_path = getattr(args, "livetape_capture", None)
    plan = getattr(args, "livetape_plan", None)
    if capture_path is None and plan is None:
        raise K.LivetapeRefusal("--ad-backend livetape needs --livetape-capture FILE (from python -m "
                                "woof.hex.ad.livetape.capture) or --livetape-plan RUN/global-plan.json of a tempo_edmf run")
    if capture_path is None:
        from .capture import capture
        capture_path = out / "livetape-capture.npz"
        doc = json.loads(Path(plan).read_text(encoding="utf-8"))
        capture([str(x) for x in doc["commands"]["forecast"]], capture_path,
                mesh_rows=(doc.get("paths") or {}).get("mesh_rows"))
    fields = getattr(args, "livetape_fields", None)
    receipt = run(capture_path, fields=fields.split(",") if fields else None,
                  max_columns=getattr(args, "livetape_max_columns", None))
    lines = summary_lines(receipt)
    print("\n".join(lines), flush=True)
    with open(out / "livetape-adjoint-test.json", "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=1, default=float)
    return 0 if not failures(receipt) else 1


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m woof.hex.ad.livetape.door")
    ap.add_argument("capture")
    ap.add_argument("--json", default=None)
    ap.add_argument("--fields", default=None, help="comma-separated input fields (default: all)")
    ap.add_argument("--max-columns", type=int, default=None)
    a = ap.parse_args(argv)
    receipt = run(a.capture, fields=a.fields.split(",") if a.fields else None, max_columns=a.max_columns)
    print("\n".join(summary_lines(receipt)))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, indent=1, default=float)
    return 0 if not failures(receipt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
