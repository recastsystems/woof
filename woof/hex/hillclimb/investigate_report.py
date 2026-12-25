# SPDX-License-Identifier: Apache-2.0
"""The evidence report: the question, the experiment chosen and why, the result against the test stated before it
ran, a confidence and its caveats, the maps (Rust renderer), the numbers, and the receipts to run it again.

A conclusion never says more than the experiment showed: the verdict is the stated test's, read from the numbers
here; the words around it come from tables in this file, each tied to the facts that make it true.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import investigate_measure as M
from . import investigate_rain as RAIN

REPORT_SCHEMA = "gpuwm-hex.investigate-report/v1"


# ------------------------------------------------------------------------------------------------ locate and measure

def _lead_frame(run: str | Path, plan: Mapping[str, Any]) -> M.Frame:
    return M.read_frame(M.frame_at(Path(run), M.lead_valid(plan["case"]["cycle"], plan["case"]["lead_h"])))


def truth_frame(path: str | Path, like: M.Frame) -> M.Frame:
    """A truth as a frame: an analysis's start file, or the rain that fell averaged over ``like``'s cells."""
    return RAIN.frame(path, like) if Path(path).suffix == ".npz" else M.read_frame(path)


def truth_words(name: str, *, short: bool = False) -> str:
    if name == RAIN.SOURCE:
        return "MRMS" if short else RAIN.WORDS
    return name if short else f"{name} analysis"


def rain_from(run: str | Path, plan: Mapping[str, Any]) -> M.Frame | None:
    """The frame a question's rain is counted from: 24 h before the lead, or (None) the run's start."""
    day = M.lead_valid(plan["case"]["cycle"], plan["case"]["lead_h"]) - timedelta(hours=24)
    if day < datetime.strptime(plan["case"]["cycle"], "%Y-%m-%dT%H"):
        return None
    return M.read_frame(M.frame_at(Path(run), day))


def locate(ctx, step: Mapping[str, Any]) -> dict:
    """Place the question's feature on the case's own run at the lead: the named point or place, else the low whose
    depth differs most from the first truth, or the deepest one where the question says so."""
    plan = ctx.plan
    q = plan["question"]
    frame = _lead_frame(ctx.results["case_run"]["run"], plan)
    kind = q["measure"]["kind"]
    region = q.get("region") or {}
    truths = ctx.results.get("truths", {})
    how = None
    if "auto" in region:
        high = kind == "high_strength"
        it = "high" if high else "low"
        if not truths or region["auto"] == "deepest":
            lows = M.highs(frame, None, n=1) if high else M.lows(frame, None, n=1)
            if not lows:
                raise M.MeasureError(f"no closed {it} at the lead to measure")
            pick = lows[0]
            how = f"the {'strongest high' if high else 'deepest low'} at the lead" + ("" if truths else " (no truth was read)")
        else:
            name, init = next(iter(truths.items()))
            ranked = M.worst_low_errors(frame, M.read_frame(init), high=high)
            if not ranked:
                raise M.MeasureError(f"no forecast {it} matched a {it} in the analysis within 800 km")
            pick = ranked[0]["forecast"]
            how = (f"the {it} whose central pressure differs most from the {name} analysis "
                   f"({ranked[0]['depth_error_hpa']:+.1f} hPa; the next: "
                   + ", ".join(f"{r['forecast']['lat']:.0f},{r['forecast']['lon']:.0f} {r['depth_error_hpa']:+.1f}"
                               for r in ranked[1:4]) + ")")
            ctx.results["ranked_lows"] = ranked
    elif "circle" in region:
        c = region["circle"]
        if kind in ("low_depth", "high_strength"):
            pick = M.centre_near(frame, c["lat"], c["lon"], max(float(c.get("radius_km", 600)), 300.0),
                                 high=kind == "high_strength")
            how = f"the {'highest' if kind == 'high_strength' else 'lowest'} pressure within {c.get('radius_km', 600):g} km of the asked place"
        else:
            pick = {"lat": c["lat"], "lon": c["lon"]}
            how = "the asked place"
    elif "box" in region:
        b = region["box"]
        pick = {"lat": 0.5 * (b["south"] + b["north"]),
                "lon": float(M.wrap180(b["west"] + ((b["east"] - b["west"]) % 360) / 2))}
        how = "the asked box"
    else:
        raise M.MeasureError("the question names no place and its measure is not a low")
    feature = {"lat": float(pick["lat"]), "lon": float(pick["lon"]), "how": how}
    if "mslp_hpa" in pick:
        feature["mslp_hpa"] = pick["mslp_hpa"]
    if kind in ("rain_box", "rain_centroid_lon", "rain_centroid_lat", "t2m_box", "wind10_max", "wind10_mean", "ps_box"):
        feature["region"] = region if ("box" in region or "circle" in region) else M.box_around(pick["lat"], pick["lon"], 5.0)
    ctx.results["feature"] = feature
    return feature


def _measure_spec(plan: Mapping[str, Any], feature: Mapping[str, Any]) -> dict:
    kind = plan["question"]["measure"]["kind"]
    if kind in ("low_depth", "high_strength"):
        return {"kind": kind, "lat": feature["lat"], "lon": feature["lon"], "search_km": 600.0}
    return {"kind": kind, "region": feature.get("region") or M.box_around(feature["lat"], feature["lon"], 5.0)}


def case_grid(ctx) -> Path | None:
    """The case run's mesh grid, for frames written outside a run folder (restarted members carry no plan)."""
    run = (ctx.results.get("case_run") or {}).get("run")
    return M.run_grid(Path(run) / "forecast" / "x") if run else None


#: The area round a low or high over which a report gives the pressure error beside the central pressure.
AREA_KM = 1000.0


def pressure_over_area(runs: Mapping[str, "M.Frame"], truths: Mapping[str, "M.Frame"], lat: float, lon: float,
                       radius_km: float = AREA_KM) -> dict:
    """Mean sea-level pressure within ``radius_km`` of a place, high ground left out: each run against each truth, and
    each pair of runs, as the area-weighted RMS and mean and the largest difference with its place.
    THE BREAKAGE THIS PREVENTS (19 Dec 2026): two starts' lows differed by 1.3 hPa in central pressure, and the report
    gave only that, while the lows lay 210 km apart, one start's RMS error over the area was 28 % smaller and the two
    runs differed by up to 10 hPa."""
    any_frame = next(iter(runs.values()))
    near = M.distance_km(any_frame.lat, any_frame.lon, lat, lon) <= radius_km

    def row(a, b) -> dict:
        d = mask_high_ground(a.mslp_hpa, any_frame) - np.asarray(b.mslp_hpa, float)
        at = np.flatnonzero(near & np.isfinite(d))
        if at.size == 0:
            return {}
        w = np.asarray(any_frame.area, float)[at] / np.asarray(any_frame.area, float)[at].sum()
        top = at[np.argmax(np.abs(d[at]))]
        return {"rms": round(float(np.sqrt((w * d[at] ** 2).sum())), 2), "mean": round(float((w * d[at]).sum()), 2),
                "largest": round(float(d[top]), 2), "lat": round(float(any_frame.lat[top]), 1),
                "lon": round(float(M.wrap180(any_frame.lon[top])), 1)}
    names = list(runs)
    return {"radius_km": radius_km, "lat": lat, "lon": lon,
            "errors": [{"run": r, "truth": t, **row(runs[r], truths[t])} for r in names for t in truths],
            "between_runs": [{"runs": [a, b], **row(runs[a], runs[b])} for i, a in enumerate(names) for b in names[i + 1:]]}


def area_words(area: Mapping[str, Any] | None) -> str:
    """The area numbers as a sentence after a start comparison's verdict ('' when there are none)."""
    errors = [e for e in (area or {}).get("errors", []) if "rms" in e]
    pairs = [b for b in (area or {}).get("between_runs", []) if "rms" in b]
    if not errors or not pairs:
        return ""
    by_truth: dict[str, list] = {}
    for e in errors:
        by_truth.setdefault(e["truth"], []).append(e)
    return (f" Over the area within {area['radius_km']:,.0f} km, which the test does not use, the RMS pressure error is "
            + "; ".join(", ".join(f"{e['rms']:.1f} hPa from the {e['run']} start" for e in rows) + f" (against {t})"
                        for t, rows in by_truth.items())
            + ", and " + "; ".join(f"the {b['runs'][0]} and {b['runs'][1]} starts' forecasts differ by up to {abs(b['largest']):.1f} hPa"
                                   for b in pairs) + ".")


def measure_all(ctx, step: Mapping[str, Any]) -> dict:
    """The measure on every run at the lead and on every truth, each run's error against each truth, and for edited
    members the adjoint's own measure (the box's mean surface pressure) beside the question's."""
    plan = ctx.plan
    feature = ctx.results.get("feature") or locate(ctx, step)
    spec = _measure_spec(plan, feature)
    valid = M.lead_valid(plan["case"]["cycle"], plan["case"]["lead_h"])
    window_start = M.lead_valid(plan["case"]["cycle"], plan["values"].get("window_start_h", 0.0))
    out: dict[str, Any] = {"measure": spec, "valid": valid.strftime("%Y-%m-%dT%H"), "runs": {}, "truths": {}}

    def before(run):
        return rain_from(run, plan) if spec["kind"].startswith("rain") else None
    if spec["kind"].startswith("rain"):
        out["rain_hours"] = min(24.0, float(plan["case"]["lead_h"]))
    run_frames, truth_frames = {}, {}
    case_frame = _lead_frame(ctx.results["case_run"]["run"], plan) if RAIN.SOURCE in ctx.results.get("truths", {}) else None
    for name, init in ctx.results.get("truths", {}).items():
        f = truth_frames[name] = truth_frame(init, case_frame)
        try:
            out["truths"][name] = M.measure(f, spec)
        except M.MeasureError as e:
            out["truths"][name] = {"error": str(e)}
    for label, run in ctx.results.get("runs", {}).items():
        f = run_frames[label] = _lead_frame(run, plan)
        if RAIN.SOURCE in truth_frames:               # over the cells where the rain that fell is known, and no other
            f = replace(f, rain_mm=np.where(np.isfinite(truth_frames[RAIN.SOURCE].rain_mm), f.rain_mm, np.nan))
        value = M.measure(f, spec, earlier=before(run))
        value["errors"] = [{"truth": t, "error": round(value["value"] - v["value"], 3)}
                           for t, v in out["truths"].items() if "value" in v]
        out["runs"][label] = value
    if spec["kind"] in ("low_depth", "high_strength") and run_frames and truth_frames:
        out["pressure_area"] = pressure_over_area(run_frames, truth_frames, feature["lat"], feature["lon"])
    members = ctx.results.get("restart_members", {}).get("members", [])
    if members:
        box = ctx.results["sensitivity"]["region"] if ctx.results.get("sensitivity") else \
            {"circle": {"lat": feature["lat"], "lon": feature["lon"], "radius_km": 600.0}}
        out["adjoint_measure"] = {"kind": "ps_box", "region": box}
        rows, member_frames = {}, {}
        grid = case_grid(ctx)
        # a member carries on the case run's own rain, so it is counted from the same hour as the case run's
        earlier = before(ctx.results["case_run"]["run"]) if ctx.results.get("case_run") else None
        for m in members:
            f = M.read_frame(M.frame_at(Path(m["run"]) / "forecast" if (Path(m["run"]) / "forecast").is_dir()
                                        else Path(m["run"]), valid), grid=grid)
            member_frames[m["name"]] = f
            rows[m["name"]] = {"ps_box": M.measure(f, {"kind": "ps_box", "region": box})["value"],
                               "question_measure": M.measure(f, spec, earlier=earlier)}
        ctrl = rows.get("restart-control")
        aim = ctx.results.get("aim_edits") or {}
        for name, f in member_frames.items():
            place = aim.get("decoy" if name == "decoy" else "target")
            if place and name != "restart-control" and "restart-control" in member_frames:
                rows[name]["out_of_reach"] = change_out_of_reach(
                    f, member_frames["restart-control"], place,
                    float(plan["case"]["lead_h"]) - float(plan["values"].get("window_start_h", 0.0)))
        whole = _lead_frame(ctx.results["case_run"]["run"], plan)
        straight = M.measure(whole, {"kind": "ps_box", "region": box})["value"]
        out["restart_check"] = {"straight_run_ps_box": straight,
                                "restart_control_ps_box": ctrl["ps_box"] if ctrl else None,
                                "difference": round(ctrl["ps_box"] - straight, 4) if ctrl else None}
        if ctrl and spec["kind"] in M.SHORT:
            out["restart_check"]["difference_question_measure"] = round(
                ctrl["question_measure"]["value"] - M.measure(whole, spec, earlier=earlier)["value"], 3)
        if ctrl and spec["kind"] == "rain_box":   # the edits act in the last hours only: what the run itself rained in them
            out["edit_hours"] = float(plan["case"]["lead_h"]) - float(plan["values"].get("window_start_h", 0.0))
            try:
                out["rain_since_the_edit"] = M.measure(whole, spec, earlier=M.read_frame(M.frame_at(Path(ctx.results["case_run"]["run"]), window_start)))["value"]
            except M.MeasureError as e:
                out["rain_since_the_edit_error"] = str(e)
        for name, r in rows.items():
            if ctrl and name != "restart-control":
                r["change_ps_box"] = round(r["ps_box"] - ctrl["ps_box"], 4)
                r["change_question_measure"] = round(r["question_measure"]["value"] - ctrl["question_measure"]["value"], 3)
        out["members"] = rows
    if ctx.results.get("case_run") and spec["kind"] in ("low_depth", "high_strength"):
        try:
            out["track"] = M.track_back(ctx.results["case_run"]["run"], valid, feature["lat"], feature["lon"],
                                        start=datetime.strptime(plan["case"]["cycle"], "%Y-%m-%dT%H"))
        except M.MeasureError as e:
            out["track_error"] = str(e)
    path = ctx.qdir / "numbers.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    ctx.results["numbers"] = out
    return {"numbers": str(path)}


# ------------------------------------------------------------------------------------------------ the verdict

def judge(plan: Mapping[str, Any], numbers: Mapping[str, Any], results: Mapping[str, Any]) -> dict:
    """The stated test, read from the numbers.  Outcomes: confirmed, rejected, not-judged (a step it needs did not
    give a number; named), described (a template that tests nothing)."""
    rule = plan["test"]["rule"]
    if rule == "targeted_vs_decoy":
        return _judge_targeted(plan, numbers, results)
    if rule == "start_comparison":
        return _judge_starts(plan, numbers)
    if rule == "error_reduced":
        runs = numbers.get("runs") or {}
        base, trial = runs.get(plan["case"]["source"]), runs.get("recipe")
        if not base or not trial or not base.get("errors") or not trial.get("errors"):
            return {"outcome": "not-judged", "why": "the control or the trial gave no error against a truth"}
        factor = float(plan["test"].get("factor", 0.7))
        be = {e["truth"]: e["error"] for e in base["errors"]}
        te = {e["truth"]: e["error"] for e in trial["errors"]}
        ok = all(abs(te[t]) <= factor * abs(be[t]) for t in be if t in te)
        info = results.get("trial") or {}
        larger = info.get("larger_withheld") or {}
        untried = (" Not tried: " + ", ".join(f"alpha_{f} (gradient {v:.3g})" for f, v in larger.items())
                   + f", larger than alpha_{info.get('term')}'s {float(info.get('gradient') or 0.0):.3g} and withheld by the "
                   "gradient's own check, so this is not shown to be the term the measure depends on most." if larger else "")
        from ..ad.gfs_v17_verdict import HOLDS
        left = damped_leaves_out(results.get("param_grad") or {})
        if left:
            untried += (f" The gradient that chose alpha_{info.get('term')} is damped, not the model's exact derivative. It leaves "
                        f"out: {left}. The model follows it at changes of 0.1 and 0.3.")
        elif info.get("check") == HOLDS:
            untried += (f" Whether the gradient that chose alpha_{info.get('term')} is the exact derivative could not be judged; the "
                        "model follows it at changes of 0.1 and 0.3.")
        return {"outcome": "confirmed" if ok else "rejected", "trial": {"term": info.get("term"), "value": info.get("value"),
                "recipe_id": info.get("recipe_id"), **({"larger_withheld": larger} if larger else {})},
                "words": (f"Changing alpha_{info.get('term')} to {info.get('value')} moved the error from "
                          + ", ".join(f"{be[t]:+.2f} to {te.get(t, float('nan')):+.2f} against {t}" for t in be)
                          + (": a candidate for the bench." if ok else ": not a candidate.") + untried)}
    if rule == "within_spread":
        vals = [r["value"] for r in numbers.get("runs", {}).values()]
        truths = [t["value"] for t in numbers.get("truths", {}).values() if "value" in t]
        if not vals or not truths:
            return {"outcome": "not-judged", "why": "no run or no truth gave a number"}
        inside = all(min(vals) <= t <= max(vals) for t in truths)
        return {"outcome": "confirmed" if inside else "rejected",
                "words": (f"The truth ({', '.join(f'{t:.1f}' for t in truths)}) lies {'inside' if inside else 'outside'} "
                          f"the set's range {min(vals):.1f} to {max(vals):.1f}.")}
    if rule == "detectable_change":
        return {"outcome": "described", "words": "The change is reported against the stated floor in the numbers."}
    if rule == "ci_excludes_zero":
        res = (results.get("bench_score") or {}).get("result") or {}
        comps = res.get("components") or []
        biases = [c for c in comps if c.get("metric") == "bias"]
        if not biases:
            return {"outcome": "not-judged", "why": "the bench scorer returned no bias component for this selection"}
        if any(c.get("n_cases", 0) < 2 or not c.get("ci90") for c in biases):
            return {"outcome": "not-judged", "components": biases,
                    "why": "need at least two scored cases and an interval for each bias"}
        shown = [c for c in biases if c["ci90"][0] > 0 or c["ci90"][1] < 0]
        return {"outcome": "confirmed" if shown else "rejected", "components": biases,
                "words": f"{len(shown)} of {len(biases)} bias components have a 90 % interval that excludes zero."}
    if rule == "describe" and not any("value" in t for t in numbers.get("truths", {}).values()):
        valid = datetime.strptime(plan["case"]["valid"], "%Y-%m-%dT%H")
        ahead = valid > datetime.now(timezone.utc).replace(tzinfo=None)
        return {"outcome": "described", "words": ("Nothing has been compared: " + (f"{valid:%Y-%m-%d %HZ} has not been analysed yet" if ahead else
                                                  f"no analysis of {valid:%Y-%m-%d %HZ} was read") + ". The forecast and its measure are reported; nothing was tested.")}
    return {"outcome": "described", "words": "This template reports; it tests nothing."}


def _sign(x: float, eps: float) -> int:
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def _what_is_left_open(plan, numbers, delta_k: float, out: dict) -> tuple[str, str]:
    """(the headline, what follows the words) of a confirmed sensitivity: what was confirmed, how much of the run's error the edits moved,
    and that no cause is named: no step asks whether an edit of a size the analysis supports would take away most of the error.
    THE BREAKAGE THIS PREVENTS (20 Dec 2026): asked why a low was 10.9 hPa too deep, the first whole answer said CONFIRMED of edits that
    moved it by 0.9 hPa, and a reader could take that as the cause."""
    run = (numbers.get("runs") or {}).get((plan.get("case") or {}).get("source")) or {}
    error = next((e.get("error") for e in run.get("errors") or []), None)
    moved = [(numbers["members"].get(m) or {}).get("change_question_measure") for m in ("target-plus", "target-minus")]
    what = M.measure_words(numbers)
    head = f"the {what} responds to a temperature change here."
    untested = (" This does not test whether an edit of a size the analysis supports would take away most of the error, so it names no "
                "cause for it.")
    if not error or None in moved:
        return head + " What made the run's error was not tested.", untested
    out["error"], out["share_of_error"] = error, round(max(abs(x) for x in moved) / abs(error), 3)
    units, share = run.get("units", ""), f"{100 * out['share_of_error']:.0f} % of the {abs(error):.1f} {run.get('units', '')} error"
    left = "the cause of the error was not found" if out["share_of_error"] < 0.5 else "whether the error came from here was not tested"
    return (f"{head} A {delta_k:g} K change moves it by at most {share}; {left}.",
            f" The run's error is {error:+.2f} {units}; the two edits moved that number by {moved[0]:+.2f} and {moved[1]:+.2f}.{untested}")


def _asked(plan) -> str:
    """The question's measure kind (a pressure kind where a plan carries none)."""
    return ((plan.get("question") or {}).get("measure") or {}).get("kind") or "low_depth"


def _judge_by_the_question(plan, members, aim) -> dict:
    """The targeted test of a question whose gradient is of another quantity (rain, wind, temperature): its own measure in the
    members decides.  The gradient chose the place and gives no sign for it, so warming and cooling must move it opposite ways.
    THE BREAKAGE THIS PREVENTS (20 Dec 2026): such a question was judged by the edits' change of the surface pressure, and the report
    said of a gradient of water vapour that it was of "the mean surface pressure within 600 km of the low"."""
    kind = _asked(plan)
    what, units, floor = M.SHORT[kind], M.MEASURES[kind]["units"], M.SMALLEST[kind]
    plus, minus = (members[m]["change_question_measure"] for m in ("target-plus", "target-minus"))
    out = {"judged_by": kind, "change_plus": plus, "change_minus": minus, "smallest_change_counted": floor}
    ok = _sign(plus, floor) * _sign(minus, floor) < 0
    tail = ""
    if "decoy" in members:
        decoy = members["decoy"]["change_question_measure"]
        ratio = 0.5 * (abs(plus) + abs(minus)) / max(abs(decoy), floor)
        out.update({"change_decoy": decoy, "targeted_over_decoy": round(ratio, 2)})
        ok = ok and ratio >= float(plan["test"].get("min_ratio", 3.0))
        tail = (f"; the same change at the decoy ({aim['decoy']['lat']:.1f}, {aim['decoy']['lon']:.1f}) by {decoy:+.3f} {units}, so the targeted "
                f"change moved it {ratio:.1f} times as much")
    out["outcome"] = "confirmed" if ok else "rejected"
    t = aim["target"]
    out["words"] = (f"The gradient chose {t['lat']:.1f}, {t['lon']:.1f} ({t['layer']['bottom_hpa']:.0f} to {t['layer']['top_hpa']:.0f} hPa) at the "
                    f"window's start. It is of the {gradient_of(plan)['of']}, not of the {what}, and does not say which way the {what} goes. In the "
                    f"forecasts the +{aim['delta_k']:g} K member changed the {what} by {plus:+.3f} {units} and the -{aim['delta_k']:g} K member by "
                    f"{minus:+.3f} {units}{tail}.")
    return out


def _dx(plan) -> str:
    """The spacing of the case's own forecasts, in words."""
    from .investigate_plan import MESHES
    return f"{MESHES[(plan.get('case') or {}).get('mesh') or 'global-60km']['dx_km']:g} km"


def gradient_of(plan) -> dict:
    """What the plan's gradient is of, and the sentence said beside it (investigate_plan.gradient_is_of)."""
    from .investigate_plan import gradient_is_of
    step = next((s for s in plan["steps"] if s["kind"] in ("sensitivity", "param_grad")), {})
    return step.get("gradient_of") or gradient_is_of(_asked(plan), (plan.get("case") or {}).get("mesh") or "global-60km",
                                                     "which multiplier is changed" if step.get("kind") == "param_grad" else "where the edits go")


def _judge_targeted(plan, numbers, results) -> dict:
    members = numbers.get("members") or {}
    aim = results.get("aim_edits") or {}
    need = [m for m in ("target-plus", "target-minus", "decoy") if m in (plan["values"].get("members") or
                                                                       ["target-plus", "target-minus", "decoy"])]
    own = _asked(plan) in M.SHORT
    missing = [m for m in need if m not in members or ("change_question_measure" if own else "change_ps_box") not in members[m]]
    if aim.get("gradient_failed"):
        return {"outcome": "not-judged", "why": aim["gradient_failed"]}
    if missing or not aim:
        return {"outcome": "not-judged", "why": f"members without a number: {', '.join(missing) or 'the aim'}"}
    if own:
        out = _judge_by_the_question(plan, {m: members[m] for m in need}, aim)
        if out["outcome"] == "confirmed":
            out["headline"], more = _what_is_left_open(plan, numbers, float(aim["delta_k"]), out)
            out["words"] += more
        return out
    s = int(aim["target"]["gradient_sign"])
    plus, minus = members["target-plus"]["change_ps_box"], members["target-minus"]["change_ps_box"]
    # members and their restart control restart the same way, so their differences are the edits' alone (a run is
    # deterministic); how far that restart itself is from the straight run is a caveat, not a noise floor
    floor = 0.005
    signs_ok = _sign(plus, floor) == s and _sign(minus, floor) == -s
    out = {"gradient_sign": s, "change_plus_hpa": plus, "change_minus_hpa": minus, "noise_floor_hpa": floor,
           "predicted_plus": aim["target"].get("predicted_change_plus")}
    if "decoy" in members:
        decoy = members["decoy"]["change_ps_box"]
        targeted = 0.5 * (abs(plus) + abs(minus))
        ratio = targeted / max(abs(decoy), floor)
        out.update({"change_decoy_hpa": decoy, "targeted_over_decoy": round(ratio, 2)})
        ok = signs_ok and ratio >= float(plan["test"].get("min_ratio", 3.0))
    else:
        ok = signs_ok
    way = "raises" if s > 0 else "lowers"
    out["outcome"] = "confirmed" if ok else "rejected"
    out["words"] = (f"The gradient says warming the air at {aim['target']['lat']:.1f}, {aim['target']['lon']:.1f} "
                    f"({aim['target']['layer']['bottom_hpa']:.0f} to {aim['target']['layer']['top_hpa']:.0f} hPa) at the "
                    f"window's start {way} the mean surface pressure within 600 km of the {_place(plan)} at the lead. The +{aim['delta_k']:g} K member "
                    f"changed it by {plus:+.3f} hPa and the -{aim['delta_k']:g} K member by {minus:+.3f} hPa"
                    + (f"; the same change at the decoy ({aim['decoy']['lat']:.1f}, {aim['decoy']['lon']:.1f}) by "
                       f"{out['change_decoy_hpa']:+.3f} hPa, so the targeted change moved it {out['targeted_over_decoy']:.1f} "
                       "times as much" if "change_decoy_hpa" in out else "") + ".")
    if ok:
        out["headline"], more = _what_is_left_open(plan, numbers, float(aim["delta_k"]), out)
        out["words"] += more
    return out


def _judge_starts(plan, numbers) -> dict:
    runs = numbers.get("runs") or {}
    base = plan["case"]["source"]
    if base not in runs or not runs[base].get("errors"):
        return {"outcome": "not-judged", "why": "the base run or its truths gave no number"}
    frac = float(plan["test"].get("caught_fraction", 0.5))
    base_err = {e["truth"]: e["error"] for e in runs[base]["errors"]}
    caught, rows = [], []
    for src, r in runs.items():
        if src == base:
            continue
        errs = {e["truth"]: e["error"] for e in r.get("errors", [])}
        ok = all(abs(errs[t]) <= frac * abs(base_err[t]) for t in base_err if t in errs) and bool(errs)
        rows.append({"start": src, "errors": errs, "caught": ok})
        if ok:
            caught.append(src)
    vals = [r["value"] for r in runs.values()]
    spread = max(vals) - min(vals)
    mean_base = float(np.mean([abs(v) for v in base_err.values()]))
    start_explains = spread >= float(plan["test"].get("start_explains_fraction", 1.0)) * mean_base
    units = runs[base].get("units", "")
    words = (f"This run's error: " + ", ".join(f"{v:+.2f} {units} against the {truth_words(t)}" for t, v in base_err.items())
             + ". " + " ".join(f"From the {r['start']} start: " + ", ".join(f"{v:+.2f} against {truth_words(t, short=True)}" for t, v in r["errors"].items())
                               + (" (caught it)." if r["caught"] else " (did not catch it).") for r in rows)
             + f" The starts differ by {spread:.2f} {units}, "
             + ("as much as this run's error or more: the start explains it." if start_explains else
                "less than this run's error: the start does not explain it alone.")
             + area_words(numbers.get("pressure_area")))
    return {"outcome": "confirmed" if caught else "rejected", "caught_by": caught, "rows": rows,
            "start_spread": round(spread, 3), "base_error_mean_abs": round(mean_base, 3),
            "start_explains": start_explains, "words": words}


def start_levels(sources) -> dict:
    """The pressure levels each start's source carries (data/init-sources.v1.json, first_guess.nfglevels)."""
    try:
        table = json.loads((Path(__file__).resolve().parent.parent / "data" / "init-sources.v1.json").read_text())
    except OSError:
        return {}
    rows = {r["id"]: r for r in table.get("sources", [])}
    out = {}
    for src in sources:
        n = ((rows.get(src) or {}).get("first_guess") or {}).get("nfglevels")
        if n:
            out[src] = n
    return out


def start_words(hour: float, receipt: dict) -> str:
    """What the gradient's window opened on, from the mid-run start's own receipt."""
    from .investigate_steps import MIDRUN_MADE, NOT_IN_A_FRAME
    kept = {k.get("field"): k.get("why", "") for k in receipt.get("fields_from_the_run_start") or []}
    words = {"tke_edmf": "turbulence energy", "o3mr": "ozone"}
    own = ["dycore state, vapour, condensate"] + [w for n, w in words.items() if n not in kept]
    surface = receipt.get("run_surface") or {}
    if surface.get("written"):
        own.append("soil, snow and land and ice skin temperature")
    said = f"The window starts from the run's own {', '.join(own[:-1]) + ' and ' + own[-1] if len(own) > 1 else own[0]} at hour {hour:g}"
    for name, word in words.items():
        if name in kept:
            said += f"; no frame held the {word}, so it opens on {MIDRUN_MADE[name]}"
    if not surface.get("written"):
        said += "; its land is the GFS analysis's the run started from"
    return said + f"; {NOT_IN_A_FRAME}."


def damped_leaves_out(result: Mapping[str, Any]) -> str:
    """What a gradient step's damped reverse left out, as the door's receipt says it; "" for an exact one."""
    from .investigate_steps import gradient_status
    doc = result.get("damped") or (result.get("status") or {}).get("damped")
    if not doc and result.get("out"):
        doc = gradient_status(result["out"]).get("damped")
    return "; ".join((doc or {}).get("leaves_out") or [])


def confidence(plan, verdict, numbers, results) -> tuple[str, list[str]]:
    """A confidence (high, medium, low) and the caveats that set it."""
    caveats = ["One case: what holds here is not shown to hold on other days (the bench decides that)."]
    level = 2
    if plan["test"]["rule"] == "ci_excludes_zero":
        count = len(numbers.get("cases", []))
        caveats = [f"Scored {count} dev controls. Intervals describe this sample, separately for each truth.",
                   "The selected latitude band covers all longitudes. A small sample can give a narrow interval."]
        level = 1
    if plan["test"]["rule"] == "targeted_vs_decoy":
        grad = (results.get("sensitivity") or {})
        g = next((s.get("gradient") for s in plan["steps"] if s["kind"] == "sensitivity"), {}) or {}
        if not g.get("native", True):
            caveats.append(f"The gradient was taken on the {g.get('row')} mesh from the same start (the machine does not "
                           "hold the gfs_v17 adjoint at the case's mesh): it is used for direction only; the edits and "
                           f"their effect are the {_dx(plan)} model's own.")
            level = min(level, 2)
        of = gradient_of(plan)
        if of["words"]:
            caveats.append(of["words"][0].upper() + of["words"][1:] + ".")
        caveats.append(start_words(float(plan["values"]["window_start_h"]),
                                   (results.get("midrun_start") or {}).get("receipt") or {}))
        caveats.append(f"The adjoint covers hours {plan['values']['window_start_h']:g} to {plan['case']['lead_h']:g}: it names "
                       "what in the state "
                       f"{plan['values']['window_h']:g} h before drives the {of['of'] if of['words'] else 'measure'}, not what started the error "
                       "days before.")
        from ..ad.gfs_v17_verdict import HOLDS, RIGHT
        v, far = (grad.get("verdict") or "").upper(), grad.get("reach") or {}
        none_placed = bool((results.get("aim_edits") or {}).get("gradient_failed"))
        left = damped_leaves_out(grad)
        if left:
            caveats.append(f"The gradient is damped, not the model's exact derivative. It leaves out: {left}.")
        if v == RIGHT:
            caveats.append("The gradient is the right derivative of the model, and the model does not follow it all the way "
                           f"to the size of an edit: {far.get('words') or 'how far was not read'}."
                           + (" No member was run." if none_placed else " The members' own change is the answer."))
        elif v == HOLDS:
            caveats.append("The model follows the gradient at the size of an edit: "
                           f"{far.get('words') or 'how far was not read'}."
                           + ("" if left else " Whether it is the exact derivative could not be judged at tiny sizes, where the "
                              "model's own switches move the measure.")
                           + (" No member was run." if none_placed else " The members' own change is the answer."))
        elif v and v not in ("PASS", "AGREES TO FIRST ORDER"):
            caveats.append(f"The gradient's own check read {v}" + (f" ({far['words']})" if far.get("words") else "") + "; "
                           + ("it placed no edit, and no member was run." if none_placed else
                              f"the edits test the direction it gave directly in the {_dx(plan)} model."))
            level = min(level, 1)
        rc = (numbers.get("restart_check") or {}).get("difference")
        if rc is not None and abs(rc) >= 0.05:
            caveats.append(f"The restart itself moves the mean surface pressure {rc:+.2f} hPa from the straight run; every member is "
                           "compared with that same restart unedited, so the changes are the edits' own.")
        aimed = results.get("aim_edits") or {}
        if aimed.get("gradient_offered") is False and not aimed.get("gradient_failed"):
            caveats.append("The temperature gradient that placed the edits was withheld by the door's own check "
                           f"(read from {Path(results['aim_edits']['gradient_file']).name}); it was used for "
                           "direction only, and the members are the test of it.")
            level = min(level, 1)
        if verdict.get("outcome") == "confirmed" and verdict.get("targeted_over_decoy", 0) >= 10:
            level = min(level + 1, 3) if g.get("native", True) else level
    elif gradient_of(plan)["words"] and any(s["kind"] == "param_grad" for s in plan["steps"]):
        of = gradient_of(plan)["words"]
        caveats.append(of[0].upper() + of[1:] + ".")
    if plan["test"]["rule"] == "start_comparison":
        by_rain = RAIN.SOURCE in (results.get("truths") or {})
        caveats.append(f"Truth is {RAIN.WORDS}, averaged over the same mesh cells as the forecasts: an estimate from radars corrected by "
                       "gauges, weakest in the mountains and far from a radar. Cells no radar sees are left out of every mean." if by_rain else
                       "Truth is an analysis, not observations; a GFS analysis is closer to a GFS start than to "
                       "another centre's, which favours the GFS start slightly.")
        levels = start_levels([s["source"] for s in plan["steps"] if s["kind"] == "base"])
        if len(set(levels.values())) > 1:
            caveats.append("The starts carry different vertical detail into the same 55-level model: "
                           + ", ".join(f"{src} {n} pressure levels" for src, n in levels.items())
                           + " (the init-source table's first guess).")
        rows = verdict.get("rows") or []
        if rows and not by_rain and len({t for r in rows for t in r["errors"]}) < 2:
            level = min(level, 1)
            caveats.append("Judged against one analysis only.")
    if verdict.get("outcome") == "not-judged":
        level = 0
    if verdict.get("outcome") == "described":
        return "not graded (nothing was tested)", [] if plan["test"]["rule"] == "describe" else caveats
    return ["not judged", "low", "medium", "high"][level], caveats


# ------------------------------------------------------------------------------------------------ maps

MSLP_COLOURS = [[49, 54, 149], [69, 117, 180], [116, 173, 209], [171, 217, 233], [224, 243, 248], [255, 255, 191],
                [254, 224, 144], [253, 174, 97], [244, 109, 67], [215, 48, 39], [165, 0, 38]]
RAIN_COLOURS = [[250, 250, 250], [222, 240, 216], [180, 222, 176], [120, 198, 121], [49, 163, 84], [0, 104, 55],
                [255, 237, 120], [254, 178, 76], [240, 90, 40], [189, 0, 38], [110, 0, 110]]
#: one scale for every map of rain (mm), so two reports compare
RAIN_LEVELS = [0.2, 1, 2, 5, 10, 15, 20, 30, 40, 60, 80, 120]
DIVERGING = [[5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240], [247, 247, 247],
             [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31]]


#: Mean sea-level pressure over ground higher than this is a reduction, not weather: its cells are left blank on a
#: map (the standard products draw no isobars there either).  THE BREAKAGE THIS PREVENTS: Greenland's ice sheet
#: showed blocks of +-10 hPa "error" on every MSLP difference map of the 18 Dec proof.
MSLP_TERRAIN_M = 1500.0


#: The fastest anything the model carries leaves an edit (m/s): a sound wave of 350 with a 100 m/s wind behind it.
REACH_M_S = 450.0


def change_out_of_reach(member: "M.Frame", control: "M.Frame", edit: Mapping[str, Any], hours: float) -> dict:
    """A member's largest sea-level pressure change against its control farther from its edit than any wave the edit set off can have gone in
    ``hours``.  THE BREAKAGE THIS PREVENTS (20 Dec 2026): all three edited runs, the decoy's too, had spots of up to about 1 hPa in a low on
    the other side of the globe 3 h later, and the report gave a reader nothing to tell them from the edit's effect by.

    MEASURED (20 Dec 2026, 240 km gfs_v17, three restarts from one checkpoint): the steps carry a difference of rounding size (3.8e-6 m/s
    after one step) past every wave, and the model makes it grow.  2 h on, beyond 5,000 km, an edit of 0.001 K had changed the surface
    pressure by up to 2.32 hPa and one of 1 K by up to 2.26; 121 and 123 cells by over 0.1 hPa.  The size of the edit does not matter there."""
    km = REACH_M_S * hours * 3.6
    d = mask_high_ground(np.asarray(member.mslp_hpa, float) - np.asarray(control.mslp_hpa, float), control)
    far = np.flatnonzero((M.distance_km(control.lat, control.lon, float(edit["lat"]), float(edit["lon"])) > km) & np.isfinite(d))
    if far.size == 0:
        return {}
    top = far[np.argmax(np.abs(d[far]))]
    return {"beyond_km": round(km), "largest_hpa": round(float(d[top]), 3), "lat": round(float(control.lat[top]), 1),
            "lon": round(float(M.wrap180(control.lon[top])), 1)}


def mask_high_ground(values, frame: "M.Frame"):
    v = np.asarray(values, float).copy()
    if frame.terrain_m is not None:
        v[frame.terrain_m > MSLP_TERRAIN_M] = np.nan
    return v


def scale_levels(fields: Sequence[Any], lat, lon, bounds: str | None = None, *, diverging: bool, unit: int = 4) -> list[float]:
    """One colour scale for every map a reader compares, from the cells in view.
    THE BREAKAGE THIS PREVENTS (19 Dec 2026): each map took its own scale from the whole globe, so the two starts'
    error maps were drawn to 15 and to 9 hPa and looked equally bad, the first one past the end of its own scale over
    the low; and a decoy member's map would have looked as strong as the target's."""
    west, east, south, north = (float(v) for v in (bounds or "-180,180,-90,90").split(","))
    lat, lon = np.asarray(lat, float), M.wrap180(np.asarray(lon, float))
    seen = (lat >= south) & (lat <= north) & (((lon - west) % 360.0) <= (east - west))
    whole = np.stack([np.asarray(f, float).ravel() for f in fields])
    vals = whole[:, seen]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        vals = whole[np.isfinite(whole)]
    if vals.size == 0:
        raise ValueError("no finite value to draw")
    if diverging:
        shown = whole[:, seen] if np.isfinite(whole[:, seen]).any() else whole
        top = max(float(np.percentile(np.abs(f[np.isfinite(f)]), 99.5)) for f in shown if np.isfinite(f).any()) or 1.0
        mag = 10 ** math.floor(math.log10(top))
        top = math.ceil(top / mag * 2) / 2 * mag
        return [round(top * (i - 5.5) / 5.5, 10) for i in range(12)]
    lo, hi = np.percentile(vals, [0.5, 99.5])
    lo, hi = unit * math.floor(lo / unit), unit * math.ceil(hi / unit)
    stepv = max(unit, unit * math.ceil((hi - lo) / 11 / unit))
    return [lo + stepv * i for i in range(12)]


def credit_of(*origins: Any) -> str:
    """The credit of a map drawn from these runs' folders and analyses' inits, each licence's line once.
    THE BREAKAGE THIS PREVENTS (19 Dec 2026): a comparison of IFS and AIFS starts against the IFS analysis named no
    licence holder; both are CC BY 4.0."""
    from ..start_credit import for_maps, joined
    lines = []
    for origin in origins:
        if origin is None or Path(origin).suffix == ".npz":     # the radar and gauge rain is NOAA's own: its maps name it, no licence asks to
            continue
        where = Path(origin)
        lines.append(for_maps(where) if where.suffix == ".nc" else
                     for_maps(where / "init" / "init.nc", run=where / "forecast"))
    return joined(lines)


def draw(out: Path, frame_lat, frame_lon, values, *, variable: str, title: str, units: str, valid: datetime,
         diverging: bool, bounds: str | None = None, overlays: dict | None = None, step_deg: float = 0.5,
         levels: Sequence[float] | None = None, credit: str = "", colours: Sequence | None = None) -> dict:
    """A cell field drawn by the Rust renderer: GPU nearest-cell remap onto a lat-lon grid, woof's Rust NetCDF
    plane, rw_wrfbatch --cf.  No field is drawn in Python.  ``credit``: the line the licences of what is drawn ask for
    (:func:`credit_of`); the renderer heads the map with it."""
    import cupy as cp
    from woof.rustwx import run_cf_renderer
    from ..ad_doors import write_cf_plane
    from ..ocean_products import physical_renderer
    from ..s2s_products import product_grid
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    renderer = physical_renderer()
    yy, xx, index = product_grid(cp, np.radians(np.asarray(frame_lat, float)), np.radians(np.asarray(frame_lon, float)), step_deg)
    plane = cp.asarray(np.asarray(values, np.float32))[index].reshape(yy.shape)
    if levels is None:
        levels = scale_levels([values], frame_lat, frame_lon, bounds, diverging=diverging)
    colours = colours or (DIVERGING if diverging else MSLP_COLOURS)
    table = out / f"cf-{variable}.json"
    table.write_text(json.dumps([{"names": [variable], "standard_names": [], "product": variable, "title": title,
                                  "default_units": units, "display_units": units, "unit_factors": {units: 1},
                                  "scale": {"levels": list(levels), "colors": colours}}], indent=1))
    data = out / f"{variable}.nc"
    clipped = cp.where(cp.isfinite(plane), cp.clip(plane, levels[0], levels[-1]), cp.float32(cp.nan))
    write_cf_plane(data, cp, yy, xx, valid, variable, units, clipped, "woof hex investigate", credit)
    ov = None
    if overlays:
        ov = out / f"{variable}.overlays.json"
        ov.write_text(json.dumps(overlays) + "\n", encoding="utf-8")
    images = out / f"map-{variable}"
    receipt = out / f"{variable}.render.json"
    rc = run_cf_renderer(renderer, data, variable=variable, out_dir=images, valid=valid.strftime("%Y-%m-%dT%H:%M:%S") + "Z",
                         bounds=bounds or "-180,180,-89,89", table=table, size=(1100, 760), receipt=receipt,
                         overlays=ov)
    pictures = sorted(str(p.resolve()) for p in images.rglob("*.png"))
    if rc != 0 or not pictures:
        raise RuntimeError(f"the Rust renderer failed for {variable}: rc={rc}")
    return {"variable": variable, "title": title, "images": pictures, "plane": str(data), "levels": list(levels),
            "render_receipt": str(receipt), "bounds": bounds or "globe"}


def view_bounds(lat: float, lon: float, half_lat: float = 14.0, aspect: float = 1100.0 / 760.0) -> str:
    """A view about a point with the map frame's own aspect (the renderer widens a view that is not, and a view
    asked 151 by 44 degrees at 62 N was drawn from the equator to the pole)."""
    half_lon = min(170.0, half_lat * aspect / max(math.cos(math.radians(lat)), 0.35))
    w, e = lon - half_lon, lon + half_lon
    return f"{w:.1f},{e:.1f},{max(-89.0, lat - half_lat):.1f},{min(89.0, lat + half_lat):.1f}"


def _marks(points: Sequence[Mapping[str, Any]], box: Mapping[str, Any] | None = None,
           rings: Sequence[Mapping[str, Any]] = (), track: Sequence[Mapping[str, Any]] = ()) -> dict:
    out: dict[str, list] = {"points": [], "labels": [], "lines": [], "rings": []}
    for p in points:
        out["points"].append({"lat": p["lat"], "lon": p["lon"], "color": p.get("color", "#000000"), "radius_px": 7,
                              "width_px": 3, "shape": p.get("shape", "circle")})
        if p.get("text"):
            # beside a mark just north of it the label goes underneath: two lows 1 degree apart wrote over each other
            crowded = any(q.get("text") and 0 < q["lat"] - p["lat"] < 4 and abs((q["lon"] - p["lon"] + 180) % 360 - 180)
                          * math.cos(math.radians(p["lat"])) < 6 for q in points)
            out["labels"].append({"lat": p["lat"] + (-2.0 if crowded else 1.2), "lon": p["lon"], "text": p["text"]})
    if box:
        b = box["box"] if "box" in box else box
        pts = [(b["south"], b["west"]), (b["south"], b["east"]), (b["north"], b["east"]), (b["north"], b["west"]),
               (b["south"], b["west"])]
        out["lines"].append({"points": pts, "color": "#202020", "width": 2})
    for r in rings:
        out["rings"].append({"lat": r["lat"], "lon": r["lon"], "radii_km": [r["radius_km"]], "color": r.get("color", "#000000"),
                             "width": 3})
    if len(track) > 1:
        out["lines"].append({"points": [(t["lat"], t["lon"]) for t in track], "color": "#c01818", "width": 3})
    return {k: v for k, v in out.items() if v}


def _place(plan) -> str:
    return {"low_depth": "low", "high_strength": "high"}.get(_asked(plan), "place measured")


def _own_map(kind: str, plan: Mapping[str, Any]) -> dict:
    """The field the maps of a comparison of starts show: the one the question asks about.
    THE BREAKAGE THIS PREVENTS (by reading, 20 Dec 2026): a comparison about rain, wind or temperature plotted the pressure alone."""
    if kind.startswith("rain"):
        hours = min(24.0, float(plan["case"]["lead_h"]))
        return {"of": lambda f: f.rain_mm, "var": "rain", "long": f"Rain of the {hours:g} h to the hour", "short": "Rain", "units": "mm",
                "levels": RAIN_LEVELS, "colours": RAIN_COLOURS}
    if kind.startswith("wind10"):
        return {"of": lambda f: f.wind10, "var": "wind10", "long": "10 m wind speed", "short": "10 m wind speed", "units": "m/s", "unit": 1}
    if kind == "t2m_box":
        return {"of": lambda f: None if f.t2m_k is None else f.t2m_k - 273.15, "var": "t2m", "long": "2 m temperature", "short": "2 m temperature",
                "units": "degC", "unit": 2}
    return {"of": lambda f: mask_high_ground(f.mslp_hpa, f), "var": "mslp", "long": "Mean sea-level pressure", "short": "MSLP", "units": "hPa"}


def _member_map(kind: str):
    """(member minus control, variable, words, units) of the field an edited member's map shows: the one the question asks about."""
    if kind.startswith("rain"):
        return (lambda f, c: f.rain_mm - c.rain_mm), "rain", "Rain since the edit", "mm"
    if kind.startswith("wind10"):
        return (lambda f, c: f.wind10 - c.wind10), "wind10", "10 m wind speed", "m/s"
    if kind == "t2m_box":
        return (lambda f, c: f.t2m_k - c.t2m_k), "t2m", "2 m temperature", "K"
    return (lambda f, c: mask_high_ground(f.mslp_hpa - c.mslp_hpa, c)), "mslp", "MSLP", "hPa"


def draw_maps(ctx, step: Mapping[str, Any]) -> dict:
    plan = ctx.plan
    numbers = ctx.results.get("numbers") or {}
    feature = ctx.results.get("feature") or {}
    valid = M.lead_valid(plan["case"]["cycle"], plan["case"]["lead_h"])
    mdir = ctx.qdir / "maps"
    drawn: list[dict] = []
    bounds = view_bounds(feature["lat"], feature["lon"]) if feature else None
    track = numbers.get("track") or []
    truth_name, truth_init = next(iter(ctx.results.get("truths", {}).items()), (None, None))
    wanted = set(step.get("maps", []))
    runs = ctx.results.get("runs", {})
    case_run = runs.get(plan["case"]["source"])
    truth = truth_frame(truth_init, _lead_frame(case_run, plan) if Path(truth_init).suffix == ".npz" else None) if truth_init else None
    tmark = []
    if truth is not None and plan["question"]["measure"]["kind"] in ("low_depth", "high_strength"):
        tv = numbers.get("truths", {}).get(truth_name, {}).get("centre")
        if tv:
            tmark = [{"lat": tv["lat"], "lon": tv["lon"], "color": "#000000", "shape": "square",
                      "text": f"{truth_name} analysis {tv['mslp_hpa']:.0f}"}]
    lv = f"+{plan['case']['lead_h']:g} h, valid {valid:%Y-%m-%d %HZ}"

    def fmark(label):
        c = (numbers.get("runs", {}).get(label) or {}).get("centre")
        return [{"lat": c["lat"], "lon": c["lon"], "color": "#c01818", "text": f"{label} start {c['mslp_hpa']:.0f}"}] if c else []

    each = bool(wanted & {"field_each_start", "error_each_start", "start_minus_start"})
    own = _own_map(_asked(plan) if each else "low_depth", plan)
    place = {}                                         # the place a mean is taken over; a low's own centre is marked instead
    if each and own["var"] != "mslp":
        region = feature.get("region") or {}
        place = {"rings": [{**region["circle"], "color": "#202020"}]} if "circle" in region else {"box": region} if "box" in region else {}

    @lru_cache(maxsize=None)
    def shown(label):
        """(the run's frame at the lead, the field its maps show)"""
        f = _lead_frame(runs[label], plan)
        since = rain_from(runs[label], plan) if own["var"] == "rain" else None
        return f, own["of"](f) - (0.0 if since is None else own["of"](since))
    of_truth = None if truth is None else own["of"](truth)

    if wanted & {"field_at_lead", "field_each_start"}:
        labels = list(runs) if "field_each_start" in wanted else [plan["case"]["source"]]
        fields = {label: shown(label) for label in labels}
        first = next(iter(fields.values()))[0]
        levels = own.get("levels") or scale_levels([*(v for _, v in fields.values()), *([of_truth] if of_truth is not None else [])],
                                                   first.lat, first.lon, bounds, diverging=False, unit=own.get("unit", 4))
        for label, (f, value) in fields.items():
            drawn.append(draw(mdir, f.lat, f.lon, value, variable=f"{own['var']}_{label}", credit=credit_of(runs[label], truth_init), levels=levels,
                              title=f"{own['long']}, {_dx(plan)} gfs_v17 from the {label} start, {lv}", units=own["units"],
                              valid=valid, diverging=False, bounds=bounds, colours=own.get("colours"),
                              overlays=_marks(fmark(label) + tmark, track=track if label == plan["case"]["source"] else (), **place)))
        if of_truth is not None:
            drawn.append(draw(mdir, truth.lat, truth.lon, of_truth, credit=credit_of(truth_init),
                              variable=f"{own['var']}_{truth_name}" + ("" if truth_name == RAIN.SOURCE else "_analysis"),
                              title=f"{own['long']}, {truth_words(truth_name)} on the same mesh (truth only), "
                                    f"valid {valid:%Y-%m-%d %HZ}", units=own["units"], valid=valid, diverging=False,
                              bounds=bounds, levels=levels, colours=own.get("colours"), overlays=_marks(tmark, **place)))
    if wanted & {"error_at_lead", "error_each_start"} and of_truth is not None:
        labels = list(runs) if "error_each_start" in wanted else [plan["case"]["source"]]
        # high ground is left blank as the truth has it
        errors = {label: (mask_high_ground(_lead_frame(runs[label], plan).mslp_hpa - truth.mslp_hpa, truth) if own["var"] == "mslp"
                          else shown(label)[1] - of_truth) for label in labels}
        levels = scale_levels(list(errors.values()), truth.lat, truth.lon, bounds, diverging=True)
        for label, error in errors.items():
            drawn.append(draw(mdir, truth.lat, truth.lon, error, variable=f"{own['var']}_error_{label}", credit=credit_of(runs[label], truth_init), levels=levels,
                              title=f"{own['short']} error: the {label} start's forecast minus the {truth_words(truth_name)}, {lv}",
                              units=own["units"], valid=valid, diverging=True, bounds=bounds,
                              overlays=_marks(fmark(label) + tmark, **place)))
    if "start_minus_start" in wanted and len(runs) >= 2:
        a, b = list(runs)[:2]
        (fa, va), (fb, vb) = shown(a), shown(b)
        apart = mask_high_ground(fa.mslp_hpa - fb.mslp_hpa, fa) if own["var"] == "mslp" else va - vb
        drawn.append(draw(mdir, fa.lat, fa.lon, apart, variable=f"{own['var']}_{a}_minus_{b}", credit=credit_of(runs[a], runs[b]),
                          title=f"{own['short']}: the {a} start's forecast minus the {b} start's, {lv}", units=own["units"], valid=valid,
                          diverging=True, bounds=bounds, overlays=_marks(fmark(a) + fmark(b), **place)))
    if "sensitivity" in wanted and ctx.results.get("sensitivity") and (ctx.results.get("aim_edits") or {}).get("target"):
        from .investigate_steps import _gradient_field, find_gradient_file
        aim = ctx.results["aim_edits"]
        name, g = _gradient_field(find_gradient_file(Path(ctx.results["sensitivity"]["out"])))
        g = np.squeeze(g)
        start = M.read_frame(Path(ctx.results["midrun_start"]["start"]) / "init" / "init.nc")
        if g.shape[0] != start.lat.size:
            g = g.T
        k0, k1 = aim["target"]["levels_1based"]
        layer = g[:, k0 - 1:k1].sum(axis=1)
        # a vapour gradient is about 1e-6, and every number beside its colours read 0.00000
        top = float(np.nanmax(np.abs(layer)))
        power = 3 * math.ceil(-math.log10(top) / 3) if 0 < top < 0.01 else 0
        layer = layer * 10.0 ** power
        when = M.lead_valid(plan["case"]["cycle"], plan["values"]["window_start_h"])
        grad = next(s.get("gradient") for s in plan["steps"] if s["kind"] == "sensitivity")
        rings = [{"lat": aim["target"]["lat"], "lon": aim["target"]["lon"], "radius_km": aim["radius_km"], "color": "#c01818"},
                 {"lat": aim["decoy"]["lat"], "lon": aim["decoy"]["lon"], "radius_km": aim["radius_km"], "color": "#606060"}]
        drawn.append(draw(mdir, start.lat, start.lon, layer, variable="sensitivity", credit=credit_of(case_run),
                          title=(f"d({gradient_of(plan)['of']} within 600 km of the {_place(plan)} at +{plan['case']['lead_h']:g} h) / d(theta_m at "
                                 f"+{plan['values']['window_start_h']:g} h), model levels {k0}-{k1} summed{f', colours in units of 1e-{power}' if power else ''} "
                                 f"({grad.get('row')}, {grad.get('label')}"
                                 + ("; withheld by its own check)" if aim.get("gradient_offered") is False else ")")),
                          units=f"{name} summed", valid=when, diverging=True, bounds=bounds,
                          overlays=_marks([{"lat": aim["target"]["lat"], "lon": aim["target"]["lon"], "color": "#c01818", "text": "target"},
                                           {"lat": aim["decoy"]["lat"], "lon": aim["decoy"]["lon"], "color": "#606060", "text": "decoy"}],
                                          rings=rings + [{**ctx.results["sensitivity"]["region"]["circle"], "color": "#202020"}])))
    if "member_minus_control" in wanted and ctx.results.get("restart_members"):
        members = {m["name"]: m for m in ctx.results["restart_members"]["members"]}
        ctrl = members.get("restart-control")
        if ctrl:
            grid = case_grid(ctx)
            fc = M.read_frame(M.frame_at(Path(ctrl["run"]) / "forecast", valid), grid=grid)
            field, var, name_of, units = _member_map(_asked(plan))
            changes = {name: field(M.read_frame(M.frame_at(Path(m["run"]) / "forecast", valid), grid=grid), fc)
                       for name, m in members.items() if name != "restart-control"}
            levels = scale_levels(list(changes.values()), fc.lat, fc.lon, bounds, diverging=True) if changes else None
            for name, change in changes.items():
                m = members[name]
                e = m["edits"][0]["region"]["circle"] if m["edits"] else None
                drawn.append(draw(mdir, fc.lat, fc.lon, change, variable=f"{var}_{name}_minus_control", credit=credit_of(case_run), levels=levels,
                                  title=f"{name_of}: member '{name}' minus the restart control, {lv}", units=units,
                                  valid=valid, diverging=True, bounds=bounds,
                                  overlays=_marks([], rings=([{**e, "color": "#c01818"}] if e else []) + (
                                      [{**ctx.results["sensitivity"]["region"]["circle"], "color": "#202020"}]
                                      if ctx.results.get("sensitivity") else []))))
    path = ctx.qdir / "maps.json"
    path.write_text(json.dumps(drawn, indent=2) + "\n", encoding="utf-8")
    ctx.results["maps"] = drawn
    return {"maps": str(path), "count": len(drawn)}


# ------------------------------------------------------------------------------------------------ the report

def build_report(ctx) -> dict:
    plan = ctx.plan
    numbers = ctx.results.get("numbers") or {}
    if plan["test"]["rule"] == "ci_excludes_zero" and ctx.results.get("bench_score"):
        bench = ctx.results["bench_score"]
        numbers = {"cases": bench["cases"], "select": bench["select"], "score": bench["score"]}
    verdict = judge(plan, numbers, ctx.results) if numbers else {"outcome": "not-judged", "why": "no numbers"}
    level, caveats = confidence(plan, verdict, numbers, ctx.results)
    receipts = []
    from .investigate_steps import global_argv
    for step in plan["steps"]:   # a run this plan reused: the command that makes it
        if step.get("cached") and step["kind"] in ("base", "gradient_run", "truth"):
            where = Path(step.get("reuses") or "")
            if step["kind"] == "truth" and step["source"] == RAIN.SOURCE:
                argv = RAIN.argv(step, where, "python")
            elif step["kind"] == "truth":
                argv = ["woof", "hex", "global", "--row", step["row"], "--source", step["source"], "--cycle", step["cycle"],
                        "--hours", "1", "--work-dir", str(where), "--skip", "forecast", "--skip", "products",
                        "--skip", "export", "--skip", "score"]
            else:
                class _Hex:
                    hex = ["woof", "hex"]
                argv = global_argv(_Hex, step, where, stage=None)[:-8]   # every stage: drop the processor-only skips
            receipts.append({"step": step["id"], "command": argv, "env": {}, "reused": str(where),
                             "note": "made earlier in this session; this command makes it again"})
    for c in ctx.commands:
        receipts.append({"step": c["step"], "command": c["argv"], "env": c.get("env") or {}})
    # an analysis that was not read is no input.  THE BREAKAGE THIS PREVENTS: a report made on 18 Dec listed "gfs analysis valid 2026-12-21T00"
    unread = {s["id"] for s in plan["steps"] if s["kind"] == "truth" and s["source"] not in (ctx.results.get("truths") or {})}
    inputs = {**plan["no_future_data"], "inputs": [i for i in plan["no_future_data"]["inputs"] if i.get("step") not in unread]}
    report = {
        "schema": REPORT_SCHEMA, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": plan["question"]["text"], "parsed": plan["question"].get("parsed", []),
        "assumed": plan["question"].get("assumed", []), "kind": plan["kind"], "template": plan["template"],
        "experiment": plan["title"], "why": plan["why"], "case": plan["case"],
        "feature": ctx.results.get("feature"), "test": plan["test"], "result": verdict,
        "confidence": level, "caveats": caveats, "maps": ctx.results.get("maps", []), "numbers": numbers,
        "steps": ctx.results.get("_steps", []), "receipts": receipts, "no_future_data": inputs,
        "quote": plan["quote"], "spent_s": ctx.results.get("_spent"), "waited_s": ctx.results.get("_waited"), "status": ctx.results.get("_status", "done"),
        "follow_up": ctx.results.get("_follow_up"),
    }
    (ctx.qdir / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    (ctx.qdir / "report.md").write_text(markdown(report, ctx.qdir), encoding="utf-8")
    return report


def _rel(path: str, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def markdown(r: Mapping[str, Any], root: Path) -> str:
    L = [f"# {r['question']}", ""]
    case = r["case"]
    L += [f"Case: {case['mesh']} gfs_v17 from the {case['source']} start of {case['cycle']}Z, lead {case['lead_h']:g} h "
          f"(valid {case['valid']}Z).", ""]
    if r.get("feature"):
        f = r["feature"]
        L += [f"Measured at {f['lat']:.1f}, {f['lon']:.1f}: {f['how']}.", ""]
    if r.get("assumed"):
        L += ["Assumed (not in the question): " + "; ".join(r["assumed"]) + ".", ""]
    L += ["## The experiment and why", "", f"**{r['experiment']}.** {r['why']}", ""]
    L += ["## Result against the test stated before it ran", ""]
    if r["test"].get("idea"):
        L += [f"The idea tested: {r['test']['idea']}.", ""]
    L += [f"Test: {r['test']['confirm']}", "",
          *([f"**{r['result']['outcome'].upper()}: {r['result']['headline']}**", "", r["result"]["words"], ""] if r["result"].get("headline") else
            [f"**{r['result'].get('outcome', '').upper()}.** {r['result'].get('words') or r['result'].get('why', '')}", ""])]
    L += [f"## Confidence: {r['confidence']}", ""] + [f"- {c}" for c in r["caveats"]] + [""]
    if r.get("maps"):
        L += ["## Maps", ""]
        for m in r["maps"]:
            for img in m["images"][:1]:
                L += [f"![{m['title']}]({_rel(img, root)})", "", f"*{m['title']}*", ""]
    n = r.get("numbers") or {}
    if n.get("cases"):
        L += ["## Controls", "", ", ".join(n["cases"]), "",
              "| Field | Band | Hour | Truth | Mean bias | 90% interval | Cases |",
              "|---|---|---|---|---|---|---|"]
        for row in r["result"].get("components", []):
            L.append(f"| {row['var']} | {row['region']} | {row['lead_h']} | {row['truth']} | "
                     f"{row['value']} | {row['ci90']} | {row['n_cases']} |")
        L.append("")
    if n.get("runs"):
        unit = next(iter(n["runs"].values())).get("units", "")
        L += ["## Numbers", "", f"Measure: {M.measure_words(n)}, "
              f"valid {n.get('valid')}Z ({unit}).", ""]
        truths = list(n.get("truths", {}))
        L += ["| run | value |" + "".join(f" error vs {truth_words(t, short=True)} |" for t in truths), "|---|---|" + "---|" * len(truths)]
        for label, v in n["runs"].items():
            errs = {e["truth"]: e["error"] for e in v.get("errors", [])}
            L += [f"| {label} start | {v['value']:.2f} |" + "".join(f" {errs[t]:+.2f} |" if t in errs else " not known |" for t in truths)]
        for t, v in n.get("truths", {}).items():
            if "value" in v:
                L += [f"| {truth_words(t)} (truth) | {v['value']:.2f} | " + " | ".join("" for _ in truths) + " |"]
        L += [""]
        for t, v in n.get("truths", {}).items():
            if "value" not in v:
                why = "carries no rain" if n["measure"]["kind"].startswith("rain") else "gave no value for this measure"
                L += [f"The {t} analysis {why}, so the run's error is not known.", ""]
    area = n.get("pressure_area") or {}
    if any("rms" in e for e in area.get("errors", [])):
        L += [f"Mean sea-level pressure within {area['radius_km']:,.0f} km of the place measured (hPa):", "",
              "| difference | RMS | mean | largest, and where |", "|---|---|---|---|"]
        for e in [*area["errors"], *area.get("between_runs", [])]:
            if "rms" in e:
                what = (f"{e['run']} start minus {e['truth']} analysis" if "run" in e else
                        f"{e['runs'][0]} start minus {e['runs'][1]} start")
                L += [f"| {what} | {e['rms']:.2f} | {e['mean']:+.2f} | {e['largest']:+.2f} at {e['lat']:.1f}, {e['lon']:.1f} |"]
        L += [""]
    if n.get("members"):
        kind = n["measure"]["kind"]
        place = {"low_depth": "low", "high_strength": "high"}.get(kind, "place measured")
        L += [f"| member | mean surface pressure within 600 km of the {place} (hPa) | change vs restart control | question's measure"
              + ("" if kind not in M.SHORT else f": {M.SHORT[kind]} ({M.MEASURES.get(kind, {}).get('units', '')})") + " | change |",
              "|---|---|---|---|---|"]
        for name, v in n["members"].items():
            places = 3 if kind in M.SHORT else 2
            L += [f"| {name} | {v['ps_box']:.3f} | {v.get('change_ps_box', 0):+.3f} | {v['question_measure']['value']:.{places}f} | "
                  f"{v.get('change_question_measure', 0):+.{places}f} |"]
        far = {name: v["out_of_reach"] for name, v in n["members"].items() if v.get("out_of_reach")}
        if far:
            L += ["", f"Farther than {next(iter(far.values()))['beyond_km']:,} km from its edit, farther than any wave the edit set off can have gone, each "
                      "member's largest change in sea-level pressure was: "
                      + "; ".join(f"{name} {f['largest_hpa']:+.2f} hPa at {f['lat']:.1f}, {f['lon']:.1f}" for name, f in far.items())
                      + ". Any change to a run leaves such spots, however small: a difference of rounding size goes round the globe "
                      "within a few steps and grows. So a change of that size on the maps is no sign of the edit by itself."]
        rc = n.get("restart_check") or {}
        if rc.get("difference") is not None:
            own = rc.get("difference_question_measure")
            L += ["", f"Restart check: the restart control differs from the straight run by {rc['difference']:+.4f} hPa "
                      "in the box mean" + ("" if own is None else f" and by {own:+.3f} {M.MEASURES[kind]['units']} in the {M.SHORT[kind]}")
                  + " (the floor a member's change is read against)."]
        if n.get("rain_since_the_edit") is not None:
            L += ["", f"The edits act in the last {n['edit_hours']:g} hours only: in them the run with no edit had "
                      f"{n['rain_since_the_edit']:.3f} mm of this rain."]
        L += [""]
    if r.get("follow_up"):
        L += ["## Follow-up", "", json.dumps(r["follow_up"]), ""]
    L += ["## Inputs and their times", ""] + list(dict.fromkeys(f"- {i['input']}: {i['role']}" for i in r["no_future_data"]["inputs"])) + [""]
    L += ["## Re-run", "", "Each command, in order (the card runner prefix, if any, is part of the command):", ""]
    for c in r["receipts"]:
        if c.get("reused"):
            L += [f"{c['step']} (reused; {c['note']}):"]
        L += ["```", " ".join(str(w) for w in c["command"]), "```"]
    spent = r.get("spent_s")
    split = f" Of that: {r['quote']['split']}." if r["quote"].get("split") else ""
    L += ["", f"Quoted: {r['quote']['words']}.{split}" + (f" Spent: {spent / 60:.1f} min" + (
        f", {r['waited_s'] / 60:.1f} of them waiting for the card" if (r.get("waited_s") or 0) >= 30 else "") + "." if spent else ""), ""]
    return "\n".join(L)


class _Saved:
    """A finished step's view for a step run in its own process: the plan, the question folder and the results."""

    def __init__(self, qdir: Path):
        self.qdir = Path(qdir)
        self.plan = json.loads((self.qdir / "plan.json").read_text(encoding="utf-8"))
        self.results = json.loads((self.qdir / "work" / "results.json").read_text(encoding="utf-8"))


if __name__ == "__main__":   # python -m woof.hex.hillclimb.investigate_report maps QDIR STEP_ID
    import sys
    if len(sys.argv) != 4 or sys.argv[1] != "maps":
        raise SystemExit("usage: python -m woof.hex.hillclimb.investigate_report maps QDIR STEP_ID")
    saved = _Saved(Path(sys.argv[2]))
    step = next(s for s in saved.plan["steps"] if s["id"] == sys.argv[3])
    print(json.dumps(draw_maps(saved, step)))
