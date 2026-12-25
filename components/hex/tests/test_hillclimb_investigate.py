# SPDX-License-Identifier: Apache-2.0
"""woof hex hillclimb investigate and woof hex ask: the playbook, question parsing, plans (stated test, quote, no
future data), the gradient-mesh rule, session reuse, the verdicts, the budget, the tools, and that a plain forecast
does not load any of it.  CPU only; the card runs are in docs/hillclimb-investigate.md (proven on a 60 km case)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from woof.hex.hillclimb import investigate as I
from woof.hex.hillclimb import investigate_measure as M
from woof.hex.hillclimb import investigate_plan as P
from woof.hex.hillclimb import investigate_report as R

Q_CAUSE = "why did the 60 km run deepen this low 8 hPa too much by day 3?"
Q_RAIN = "what made the rain shift east over the Great Plains at 48 h?"
Q_START = "would an IFS start have caught this?"


def test_playbook_rows_are_complete():
    book = P.playbook()
    for kind in book["kinds"]:
        assert kind["template"] in book["templates"], kind
    for name, t in book["templates"].items():
        assert t["test"]["rule"] and t["test"]["confirm"] and t["test"]["reject"], name
        assert t["steps"], name
    assert set(book["front_door_templates"]) == {"forecast", "cause", "starts"} == \
        {next(k["template"] for k in book["kinds"] if k["id"] == kind) for kind in book["offered"]["kinds"]}
    assert all(book["templates"][t].get("front_door") for t in book["front_door_templates"])


def test_parse_the_three_example_questions():
    q = P.parse_question(Q_CAUSE, case={"cycle": "2026-12-15T00"})
    assert (q["kind"], q["template"], q["lead_h"]) == ("cause", "cause", 72.0)
    assert q["measure"]["kind"] == "low_depth" and q["measure"]["direction"] == "too_deep"
    assert q["measure"]["amount"]["value"] == 8.0 and q["measure"]["amount"]["unit"] == "hPa"
    assert q["region"] == {"auto": "worst_low"}
    q = P.parse_question(Q_RAIN, case={"cycle": "2026-12-15T00"})
    assert (q["kind"], q["measure"]["kind"], q["lead_h"]) == ("cause", "rain_centroid_lon", 48.0)
    assert q["measure"]["direction"] == "shift_east" and q["region"]["name"] == "great plains"
    q = P.parse_question(Q_START, case={"cycle": "2026-12-15T00"})
    assert (q["kind"], q["template"], q["other_sources"]) == ("start", "starts", ["ifs"])


def test_the_60_km_in_a_question_is_not_a_lead():
    q = P.parse_question("why is the 60 km low too deep?", case={"cycle": "2026-12-15T00", "hours": 48})
    assert q["lead_h"] == 48.0 and any("no lead" in a for a in q["assumed"])


def test_a_question_outside_the_templates_names_the_nearest():
    q = P.parse_question("why did the radar show hail at Denver?", case={"cycle": "2026-12-15T00"})
    assert q["outside"]["nearest"] == "zoom" and q["template"] == "zoom"


def test_fields_win_over_words():
    q = P.parse_question(Q_CAUSE, {"at": "52.0,-30.0", "lead_h": 48, "measure": "ps_box"},
                         case={"cycle": "2026-12-15T00"})
    assert q["region"]["circle"]["lat"] == 52.0 and q["lead_h"] == 48.0 and q["measure"]["kind"] == "ps_box"


def test_gradient_mesh_rule_reads_the_doors_own_price():
    small = P.gradient_mesh_for(32_607)
    assert small["row"] == "global-120km" and not small["native"]
    assert small["label"] == "coarse-mesh gradient, direction only"
    for total in (46_068, 81_559, 97_887, None):   # every card takes the same mesh: no 60 km window has finished
        big = P.gradient_mesh_for(total, window_h=3.0)
        assert big["row"] == "global-120km" and not big["native"], total
    assert P.gradient_mesh_for(97_887, "global-30km")["row"] == "global-120km"
    assert P.gradient_mesh_for(97_887, "global-120km")["native"]
    with pytest.raises(P.PlanError):
        P.gradient_mesh_for(8_000)


def _window_steps() -> int:
    """The playbook's gradient window in the 120 km mesh's 720 s steps."""
    return round(P.playbook()["templates"]["cause"]["defaults"]["window_h"] * 5)


def test_the_gradient_mesh_also_fits_the_host():
    """A window that does not fit the machine's host memory was refused only after its forecasts had run."""
    q = P.parse_question(Q_CAUSE, {"cycle": "2026-12-15T00"})
    card = P.card_for_class("96gb")
    step = lambda host: next(s for s in P.make_plan(q, card={**card, **host})["steps"] if s["kind"] == "sensitivity")
    unknown, roomy = step({}), step({"host_total_mib": 128_000})
    need = unknown["gradient"]["host_mib"]
    assert unknown["row"] == roomy["row"] == "global-120km" and unknown["steps"] == _window_steps()
    assert 16_000 < need < 64_000 and "of free host memory" in unknown["about"]
    coarser = step({"host_total_mib": need - 4_000})                 # less: the 240 km window that ran on a 16 GB card, and named so
    assert coarser["row"] == "global-240km" and coarser["steps"] == 9 and "coarse-mesh gradient, direction only" in coarser["about"]
    assert coarser["gradient"]["host_mib"] < need - 4_000
    with pytest.raises(P.PlanError, match="of host memory"):
        step({"host_total_mib": coarser["gradient"]["host_mib"] - 1_000})


def test_a_larger_card_takes_the_route_that_was_run():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a 48 GB card and up kept the step's tape on the card, a route whose windows never passed
    their check at 120 km, and the plan asked the host memory of that route."""
    ran = P.gradient_mesh_for(32_607, window_h=3.0)
    for total in (46_068, 97_887):
        large = P.gradient_mesh_for(total, window_h=3.0)
        assert large["offload"] and {k: large[k] for k in ("row", "chunk_cols", "price_mib", "host_mib")} == {
            k: ran[k] for k in ("row", "chunk_cols", "price_mib", "host_mib")}


@pytest.mark.parametrize("planned, here, what", [("32gb", {"host_total_mib": 8_000}, "host memory"),
                                                  ("32gb", {"class": "24gb", "total_mib": 24_564}, "card memory")])
def test_a_plan_for_a_larger_machine_is_refused_before_anything_runs(tmp_path, monkeypatch, planned, here, what):
    """A 32 GB card's plan takes the 120 km mesh, whose 3 h window was not run in a 24 GB card's memory (20 Dec 2026)."""
    s = I.Session(tmp_path / "s")
    plan, qdir = I.plan_question(s, Q_CAUSE, {"cycle": "2026-12-15T00", "lead_h": 72, "at": "62.0,-6.0"},
                                 card=P.card_for_class(planned))
    from woof.hex.hillclimb import investigate_steps as S

    class RanOn(Exception):
        pass

    def context(*a, **k):
        raise RanOn
    monkeypatch.setattr(S, "Context", context)
    monkeypatch.setattr(P, "card_in_hand", lambda index=None: {**P.card_for_class("32gb"), "host_total_mib": 128_000, **here})
    with pytest.raises(P.PlanError, match=what):
        I.run_plan(qdir, session=s, autonomous=True, budget_min=10_000)
    monkeypatch.setattr(P, "card_in_hand", lambda index=None: {**P.card_for_class(planned), "host_total_mib": 128_000})
    with pytest.raises(RanOn):   # the same plan on the card it was laid out for, in an ordinary machine: it goes on
        I.run_plan(qdir, session=s, autonomous=True, budget_min=10_000)


def test_a_dry_run_changes_nothing(tmp_path):
    """--dry-run prints the commands and leaves every file of the session as it was: the plan, the events, the measured
    rates the next quote reads, and no results of steps that never ran."""
    def files():
        return {str(p.relative_to(tmp_path)): p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()}

    s = I.Session(tmp_path / "s")
    plan, qdir = I.plan_question(s, Q_CAUSE, {"cycle": "2026-12-15T00", "lead_h": 72, "at": "62.0,-6.0"},
                                 card=P.card_for_class("32gb"))
    proposed = files()
    I.run_plan(qdir, session=s, dry=True, autonomous=True, budget_min=10_000, card_runner="", echo=lambda line: None)
    assert files() == proposed   # a dry run approves nothing either
    I.approve(qdir, by="a supervisor", budget_min=10_000)
    before, said = files(), []
    report = I.run_plan(qdir, session=s, dry=True, card_runner="", echo=said.append)
    assert report["status"] == "dry" and files() == before
    assert [line.split("]")[0] for line in said if line.startswith("[s9]")], "every step is listed"
    assert not any("FAILED" in line for line in said)


def test_the_host_memory_read_is_this_machines():
    host = P.host_in_hand_mib()
    assert host is None or host > 256


def _plan(question, card="32gb", **fields):
    q = P.parse_question(question, {"cycle": "2026-12-15T00", **fields})
    return P.make_plan(q, card=P.card_for_class(card))


def test_a_plan_states_its_test_quote_and_inputs_before_it_runs():
    plan = _plan(Q_CAUSE)
    assert plan["status"] == "proposed" and plan["test"]["rule"] == "targeted_vs_decoy"
    assert plan["quote"]["total_s"] > 0 and plan["card"]["class"] == "32gb" and "gb" not in plan["quote"]["words"]
    kinds = [s["kind"] for s in plan["steps"]]
    assert kinds[:5] == ["base", "truth", "gradient_run", "midrun_start", "sensitivity"]
    sens = next(s for s in plan["steps"] if s["kind"] == "sensitivity")
    assert sens["row"] == "global-120km" and sens["steps"] == _window_steps() and sens["metric"] == "ps"
    assert plan["no_future_data"]["ok"]
    truth = next(i for i in plan["no_future_data"]["inputs"] if i["step"] == "s2")
    assert truth["role"].startswith("truth only")
    plan96 = _plan(Q_CAUSE, "96gb")
    same = lambda p: [{k: v for k, v in s.items() if k not in ("quote", "gradient", "about")} for s in p["steps"]]
    assert same(plan96) == same(plan)   # a large card runs the same steps (about names the host memory of its route)
    assert "60km" not in str([s for s in plan96["steps"] if s["kind"] == "sensitivity"])
    starts = _plan(Q_START, lead_h=72)
    assert [s["source"] for s in starts["steps"] if s["kind"] == "base"] == ["gfs", "ifs"]
    assert {s["source"] for s in starts["steps"] if s["kind"] == "truth"} == {"gfs", "ifs"}


def test_future_data_is_refused():
    plan = _plan(Q_START, lead_h=72)
    plan["steps"][1]["cycle"] = "2026-12-16T00"   # a start a day after the case's
    check = P.check_no_future_data(plan)
    assert not check["ok"] and check["breaches"][0]["step"] == "s2"


def test_icon_is_refused_for_a_cycle_older_than_its_archive():
    plan = _plan("would an ICON start have caught this?", lead_h=72)
    assert [s["source"] for s in plan["steps"] if s["kind"] == "base"] == ["gfs"]
    assert plan["question"]["refused_sources"][0]["source"] == "icon"


def test_session_remembers_this_for_a_follow_up(tmp_path):
    s = I.Session(tmp_path / "s")
    s.set_case({"mesh": "global-60km", "cycle": "2026-12-15T00", "source": "gfs", "suite": "gfs_v17", "lead_h": 72})
    s.doc["last"] = {"question": "q001", "feature": {"lat": 47.5, "lon": -172.0}, "measure": "low_depth", "lead_h": 72.0}
    s.save()
    plan, qdir = I.plan_question(s, Q_START, card=P.card_for_class("32gb"))
    assert plan["question"]["region"]["circle"] == {"lat": 47.5, "lon": -172.0, "radius_km": 600.0}
    assert plan["question"]["lead_h"] == 72.0 and (qdir / "plan.json").is_file()
    assert "session's last question" in plan["question"]["parsed"][-1]["from"]


def test_unapproved_plans_and_budgets_are_refused_before_any_card(tmp_path):
    s = I.Session(tmp_path / "s")
    plan, qdir = I.plan_question(s, Q_START, {"cycle": "2026-12-15T00", "lead_h": 72}, card=P.card_for_class("32gb"))
    with pytest.raises(P.PlanError, match="not approved"):
        I.run_plan(qdir, session=s)
    with pytest.raises(P.PlanError, match="over the budget"):
        I.run_plan(qdir, session=s, budget_min=1, autonomous=True)
    approved = I.approve(qdir, by="test", choose="one-truth", session=s)
    assert approved["status"] == "approved" and approved["approval"]["choose"] == "one-truth"
    assert [st["source"] for st in approved["steps"] if st["kind"] == "truth"] == ["gfs"]


def test_judge_targeted_against_decoy():
    plan = {"test": {"rule": "targeted_vs_decoy", "min_ratio": 3.0}, "values": {}}
    aim = {"target": {"gradient_sign": 1, "lat": 50.0, "lon": -30.0, "layer": {"bottom_hpa": 900, "top_hpa": 600}},
           "decoy": {"lat": 45.0, "lon": 30.0}, "delta_k": 1.0}
    numbers = {"restart_check": {"difference": 0.0},
               "members": {"target-plus": {"change_ps_box": 0.40}, "target-minus": {"change_ps_box": -0.38},
                           "decoy": {"change_ps_box": 0.02}}}
    v = R.judge(plan, numbers, {"aim_edits": aim})
    assert v["outcome"] == "confirmed" and v["targeted_over_decoy"] > 3
    numbers["members"]["decoy"]["change_ps_box"] = 0.30
    assert R.judge(plan, numbers, {"aim_edits": aim})["outcome"] == "rejected"
    numbers["members"]["decoy"]["change_ps_box"] = 0.0
    numbers["members"]["target-minus"]["change_ps_box"] = 0.2   # the wrong sign
    assert R.judge(plan, numbers, {"aim_edits": aim})["outcome"] == "rejected"


def test_a_confirmed_why_question_says_how_much_of_the_error_it_moved_and_names_no_cause():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): asked why a low was 10.9 hPa too deep, the answer read CONFIRMED of edits that moved it by
    0.9 hPa."""
    plan = {"test": {"rule": "targeted_vs_decoy", "min_ratio": 3.0}, "values": {}, "case": {"source": "gfs"}}
    aim = {"target": {"gradient_sign": -1, "lat": 63.1, "lon": -6.3, "layer": {"bottom_hpa": 957, "top_hpa": 431}},
           "decoy": {"lat": 48.8, "lon": 169.9}, "delta_k": 1.0}
    numbers = {"measure": {"kind": "low_depth"}, "runs": {"gfs": {"value": 963.01, "units": "hPa", "errors": [{"truth": "gfs", "error": -10.88}]}},
               "members": {"target-plus": {"change_ps_box": -0.64, "change_question_measure": -0.86},
                           "target-minus": {"change_ps_box": 0.615, "change_question_measure": 0.90}, "decoy": {"change_ps_box": -0.005}}}
    v = R.judge(plan, numbers, {"aim_edits": aim})
    assert v["outcome"] == "confirmed" and v["share_of_error"] == 0.083
    assert v["headline"] == ("the central mean sea-level pressure of the low responds to a temperature change here. A 1 K change moves it by at "
                             "most 8 % of the 10.9 hPa error; the cause of the error was not found.")
    assert "by -0.86 and +0.90." in v["words"] and "names no cause for it" in v["words"]
    assert I.report_text({"result": v, "confidence": "medium"}).startswith(f"CONFIRMED (confidence medium): {v['headline']} The gradient says")
    numbers["runs"]["gfs"]["errors"][0]["error"] = -1.2                        # most of it moved: still no cause
    large = R.judge(plan, numbers, {"aim_edits": aim})
    assert large["headline"].endswith("75 % of the 1.2 hPa error; whether the error came from here was not tested.")
    numbers["runs"]["gfs"]["errors"] = []                                     # no analysis to set it against
    assert R.judge(plan, numbers, {"aim_edits": aim})["headline"].endswith("What made the run's error was not tested.")
    numbers["members"]["decoy"]["change_ps_box"] = 0.5
    assert "headline" not in R.judge(plan, numbers, {"aim_edits": aim})         # rejected: nothing to limit


def test_judge_start_comparison():
    plan = {"test": {"rule": "start_comparison", "caught_fraction": 0.5, "start_explains_fraction": 1.0},
            "case": {"source": "gfs"}}
    numbers = {"runs": {"gfs": {"value": 960.0, "units": "hPa", "errors": [{"truth": "gfs", "error": -8.0}, {"truth": "ifs", "error": -7.0}]},
                        "ifs": {"value": 966.0, "units": "hPa", "errors": [{"truth": "gfs", "error": -2.0}, {"truth": "ifs", "error": -1.0}]}}}
    v = R.judge(plan, numbers, {})
    assert v["outcome"] == "confirmed" and v["caught_by"] == ["ifs"] and v["start_explains"] is False or v["start_spread"] == 6.0
    numbers["runs"]["ifs"]["errors"][0]["error"] = -5.0
    assert R.judge(plan, numbers, {})["outcome"] == "rejected"


def _frame():
    lat = np.repeat(np.arange(-80.0, 81.0, 4.0), 90)
    lon = np.tile(np.arange(-180.0, 180.0, 4.0), lat.size // 90)
    d = M.distance_km(lat, lon, 52.0, -31.0)
    mslp = 1012.0 - 30.0 * np.exp(-(d / 800.0) ** 2)
    n = lat.size
    idx = np.arange(n).reshape(-1, 90)
    nb = np.stack([np.roll(idx, 1, 1).ravel(), np.roll(idx, -1, 1).ravel(),
                   np.clip(idx.ravel() - 90, 0, n - 1), np.clip(idx.ravel() + 90, 0, n - 1)], axis=1)
    return M.Frame(path=Path("synthetic"), valid=None, lat=lat, lon=lon, area=np.cos(np.radians(lat)) + 0.01,
                   neighbours=nb, psfc_hpa=mslp, mslp_hpa=mslp, t2m_k=None, rain_mm=None, wind10=None)


def test_measures_on_a_synthetic_low():
    f = _frame()
    low = M.lows(f, n=1)[0]
    assert (low["lat"], low["lon"]) == (52.0, -32.0)
    c = M.centre_near(f, 50.0, -25.0, 900.0)
    assert c["mslp_hpa"] < 990
    box = M.box_around(52.0, -30.0, 5.0)
    assert M.measure(f, {"kind": "ps_box", "region": box})["value"] < 1000
    across = {"box": {"south": 40, "north": 60, "west": 170, "east": -170}}   # across the date line
    assert M.in_region(f.lat, f.lon, across).sum() > 0


def test_a_wind_question_is_measured_over_its_circle():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a wind question was judged by the strongest wind in the circle, one point of the map: an edit that
    strengthened the wind everywhere but there would have read as no change."""
    import dataclasses
    f = _frame()
    region = {"circle": {"lat": 52.0, "lon": -32.0, "radius_km": 900.0}}
    inside = M.in_region(f.lat, f.lon, region)
    peak = np.nonzero(inside)[0][0]
    wind = np.where(inside, 10.0, 30.0)
    wind[peak] = 25.0
    more = np.where(inside, wind + 1.0, wind)
    more[peak] = 25.0
    before, after = (dataclasses.replace(f, wind10=w) for w in (wind, more))
    value = lambda frame, kind: M.measure(frame, {"kind": kind, "region": region})["value"]
    assert value(before, "wind10_max") == value(after, "wind10_max") == 25.0
    assert 10.0 < value(before, "wind10_mean") < 25.0 and 0.8 < value(after, "wind10_mean") - value(before, "wind10_mean") < 1.0
    assert R._member_map("wind10_mean")[1] == "wind10" and M.SHORT["wind10_mean"] == "10 m wind"


def test_a_question_about_a_high_that_names_no_place_takes_a_high(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (by reading, 20 Dec 2026): it took the low with the largest error."""
    import dataclasses, types
    f = _frame()
    d = M.distance_km(f.lat, f.lon, 40.0, 60.0)
    both = lambda strength: dataclasses.replace(f, mslp_hpa=f.mslp_hpa + strength * np.exp(-(d / 800.0) ** 2))
    run, truth = both(30.0), dataclasses.replace(both(20.0), path=Path("analysis"))
    assert (M.highs(run, n=1)[0]["lat"], M.highs(run, n=1)[0]["lon"]) == (40.0, 60.0) and M.lows(run, n=1)[0]["lon"] == -32.0
    q = P.parse_question("why was the high too strong at 72 h?", {"cycle": "2026-12-15T00"})
    assert q["measure"]["kind"] == "high_strength" and q["region"] == {"auto": "worst_low"} and "takes the high whose" in " ".join(q["assumed"])
    monkeypatch.setattr(R, "_lead_frame", lambda *a: run)
    monkeypatch.setattr(R.M, "read_frame", lambda path, grid=None: truth)
    for truths, how in (({"gfs": "init.nc"}, "the high whose central pressure differs most from the gfs analysis (+10.0 hPa"),
                        ({}, "the strongest high at the lead")):
        ctx = types.SimpleNamespace(plan={"question": q}, results={"case_run": {"run": "run"}, "truths": truths})
        feature = R.locate(ctx, {})
        assert (feature["lat"], feature["lon"]) == (40.0, 60.0) and feature["how"].startswith(how), feature
    ctx = types.SimpleNamespace(plan={"question": dict(q, measure={"kind": "low_depth"})}, results={"case_run": {"run": "run"}, "truths": {}})
    assert R.locate(ctx, {})["lon"] == -32.0


def test_a_report_gives_each_member_s_change_out_of_its_edit_s_reach():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): an edit's report showed spots of about 1 hPa on the other side of the globe with no word that
    the edit cannot have made them."""
    import dataclasses
    control = _frame()
    near, far = (int(np.argmin(M.distance_km(control.lat, control.lon, *at))) for at in ((52.0, -32.0), (-40.0, 120.0)))
    moved = control.mslp_hpa.copy()
    moved[near] -= 3.0
    moved[far] += 0.8
    out = R.change_out_of_reach(dataclasses.replace(control, mslp_hpa=moved), control, {"lat": 52.0, "lon": -32.0}, 3.0)
    assert out == {"beyond_km": 4860, "largest_hpa": 0.8, "lat": -40.0, "lon": 120.0}
    assert R.change_out_of_reach(control, control, {"lat": 52.0, "lon": -32.0}, 3.0)["largest_hpa"] == 0.0
    assert R.change_out_of_reach(control, control, {"lat": 52.0, "lon": -32.0}, 24.0) == {}        # everywhere is in reach by then


@pytest.mark.parametrize("text, measure", [
    ("what if the sea surface near 45N 30W were 2 K warmer?", "low_depth"), ("what if the low levels near 45N 30W were 30 % drier?", "low_depth"),
    ("what if the sea surface were 2 K warmer: how deep is the low near 45N 30W at 72 h?", "low_depth"),
    ("what if the sea surface at 45.0, -30.0 were 2 K warmer, how much rain falls there?", "rain_box"),
    ("how strong would the wind near 45N 30W be if the sea surface were 2 K cooler?", "wind10_mean"),
    ("warm the sea surface near 45N 30W by 2 K; does the rain change?", "rain_box")])
def test_a_what_if_s_edit_does_not_choose_what_is_measured(text, measure):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): "2 K warmer" made the question one about the 2 m temperature, and "drier" one about rain."""
    q = P.parse_question(text, {"cycle": "2026-12-15T00"})
    assert q["template"] == "whatif" and q["measure"]["kind"] == measure
    assert q["edits"] and q["edits"][0]["kind"] in ("sst", "moisture")


def test_tools_manifest():
    names = [t["name"] for t in I.TOOLS]
    assert names == ["investigate_ask", "investigate_plan", "investigate_approve", "investigate_run",
                     "investigate_report", "investigate_propose", "investigate_session"]
    for t in I.TOOLS:
        assert t["description"] and t["input_schema"]["type"] == "object" and callable(t["handler"])
    assert json.dumps(I.tool_manifest())


def test_the_recipe_bridge_refuses_without_a_model_finding(tmp_path):
    q = tmp_path / "q001"
    q.mkdir()
    (q / "report.json").write_text(json.dumps({"template": "starts", "result": {"outcome": "confirmed"},
                                               "question": Q_START}))
    with pytest.raises(P.PlanError, match="no recipe to propose"):
        I.propose(q)


def test_the_doors_answer_help():
    for words in (["ask", "--help"], ["hillclimb", "investigate", "--help"], ["hillclimb", "investigate", "templates"]):
        r = subprocess.run([sys.executable, "-m", "woof.hex.cli", *words], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr


def test_a_plain_forecast_does_not_load_investigate():
    """THE BREAKAGE THIS PREVENTS: investigate is opt-in; a forecast door that imported it would put it on every
    plain run's path."""
    code = ("import sys, woof.hex.forecast_door, woof.hex.global_door; "
            "print(any(m.startswith('woof.hex.hillclimb.investigate') for m in sys.modules))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr


def test_the_words_a_person_reads_name_no_card():
    """THE BREAKAGE THIS PREVENTS: customers are never told which card runs their job; the plan's prose named the
    card class and the adjoint's memory price (the site stripped it with a fragile filter)."""
    import re
    for question, card in ((Q_CAUSE, "32gb"), (Q_START, "96gb")):
        plan = _plan(question, card, lead_h=72)
        words = [plan["title"], plan["why"], plan["quote"]["words"], plan["test"]["confirm"], plan["test"]["reject"],
                 *[s.get("about", "") for s in plan["steps"]], *[a["about"] for a in plan["alternatives"]],
                 *plan["question"].get("assumed", [])]
        for w in words:
            assert not re.search(r"\d+\s*gb|MiB|RTX|5090|4090|node-\d", w, re.IGNORECASE), w


def test_a_tool_plans_a_question(tmp_path):
    out = I.TOOLS[1]["handler"]({"question": Q_START, "session": str(tmp_path / "s"), "card_class": "32gb",
                                 "fields": {"cycle": "2026-12-15T00", "lead_h": 72}})
    assert out["plan"]["template"] == "starts" and Path(out["folder"], "plan.json").is_file()
    assert "Test (stated before it runs)" in out["text"]


def test_the_default_budget_covers_a_first_run():
    assert I.default_budget_min({"quote": {"total_s": 600}}) == 30.0      # quote + 20 min
    assert I.default_budget_min({"quote": {"total_s": 3600}}) == 120.0    # twice the quote


def test_two_questions_in_one_session_keep_each_other(tmp_path):
    a, b = I.Session(tmp_path / "s"), I.Session(tmp_path / "s")
    a.new_question_dir("first")
    b.new_question_dir("second")
    a.doc["last"] = {"question": "q001", "feature": {"lat": 1, "lon": 2}, "measure": "low_depth", "lead_h": 72}
    a.save()
    doc = json.loads((tmp_path / "s" / "session.json").read_text())
    assert len(doc["questions"]) == 2 and doc["last"]["question"] == "q001"
    assert sorted(p.name[:4] for p in (tmp_path / "s" / "q").iterdir()) == ["q001", "q002"]


def test_resume_skips_finished_steps(tmp_path):
    s = I.Session(tmp_path / "s")
    plan, qdir = I.plan_question(s, Q_START, {"cycle": "2026-12-15T00", "lead_h": 72}, card=P.card_for_class("32gb"))
    plan["status"] = "failed"
    plan["approval"] = {"by": "test"}
    I.write_plan(qdir, plan)
    (qdir / "work").mkdir()
    (qdir / "work" / "results.json").write_text(json.dumps({"_steps": [{"id": st["id"]} for st in plan["steps"]]}))
    report = I.run_plan(qdir, session=s, resume=True, dry=True, card_runner="")
    assert report["status"] == "dry"
    assert {e["step"] for e in report["events"] if e["event"] == "skipped"} == {st["id"] for st in plan["steps"]}


def test_a_midrun_start_converts_the_ice_that_crossed(tmp_path):
    """A frame carries the ice but not the categories: a column that froze and one that melted since the run's start
    are converted by MPAS's sst_update rule, and the forecast driver's own surface admission passes the start."""
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.hillclimb import investigate_steps as S
    from woof.hex.surface_signature import classify_native_surface

    def write(path, xice, xland, ivgtyp):
        with netCDF4.Dataset(path, "w") as d:
            d.createDimension("Time", None)
            d.createDimension("nCells", 4)
            d.createDimension("nSoilLevels", 4)
            for name, value in (("xice", xice), ("xland", xland), ("vegfra", [.5, 0, 0, .3]),
                                ("skintemp", [270.0, 272.0, 285.0, 280.0]), ("sst", [271.0, 272.0, 285.0, 280.0]),
                                ("tmn", [280.0] * 4), ("sfc_albbck", [.2] * 4), ("landmask", [0, 0, 0, 1])):
                var = d.createVariable(name, "i4" if name == "landmask" else "f4", ("Time", "nCells")
                                       if name != "landmask" else ("nCells",))
                var[:] = np.asarray(value)[None] if name != "landmask" else np.asarray(value)
            for name in ("ivgtyp", "isltyp"):
                d.createVariable(name, "i4", ("nCells",))[:] = ivgtyp if name == "ivgtyp" else [14, 16, 14, 5]
            for name in ("tslb", "smois", "sh2o"):
                d.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[:] = np.full((1, 4, 4), 0.3)

    init0 = tmp_path / "init0.nc"
    write(init0, xice=[0.0, 0.5, 0.0, 0.0], xland=[2, 1, 2, 1], ivgtyp=[17, 15, 17, 10])
    start = tmp_path / "start.nc"     # the frame: cell 0 froze, cell 1 melted, cells 2 and 3 unchanged
    write(start, xice=[0.4, 0.01, 0.0, 0.0], xland=[2, 1, 2, 1], ivgtyp=[17, 15, 17, 10])
    with netCDF4.Dataset(start, "a") as d:
        kept = S.ice_crossings(d, init0)
        v = d.variables
        assert [int(i) for i in v["ivgtyp"][:]] == [15, 17, 17, 10]
        assert [float(x) for x in v["xland"][0]] == [1.0, 2.0, 2.0, 1.0]
        assert [int(i) for i in v["isltyp"][:]] == [16, 14, 14, 5]
        assert np.allclose(v["tslb"][0, 0], 270.0) and np.allclose(v["sh2o"][0, 0], 0.0)
        assert np.allclose(v["tslb"][0, 1], 272.0) and np.allclose(v["sh2o"][0, 1], 1.0)
        assert np.allclose(v["tslb"][0, 3], 0.3)
        classify_native_surface(xland=v["xland"][:], xice=v["xice"][:], ivgtyp=v["ivgtyp"][:],
                                landmask=v["landmask"][:], xice_threshold=0.02)
    assert [k["why"].split(" column")[0] for k in kept] == ["1", "1"]


def _run_folder(root, *, drop=()):
    """A small finished run: an init without turbulence energy or ozone, and a frame at hour 69 that holds both."""
    import netCDF4
    n, nlev, nsoil = 6, 5, 4
    (root / "init").mkdir(parents=True)
    (root / "forecast").mkdir()
    profiles = {"tke_edmf": 0.03, "o3mr": 4.0e-6, "qv": 0.011, "theta": 301.0, "rho": 1.1}
    surface = {"tsk": 291.0, "snow": 0.0, "snowh": 0.0, "xice": 0.0, "xland": 1.0}

    def write(path, fields, flat, soil):
        with netCDF4.Dataset(path, "w") as d:
            for name, size in (("Time", None), ("nCells", n), ("nVertLevels", nlev), ("nSoilLevels", nsoil)):
                d.createDimension(name, size)
            for names, dims, shape in ((fields, ("Time", "nCells", "nVertLevels"), (1, n, nlev)),
                                       (flat, ("Time", "nCells"), (1, n)),
                                       (soil, ("Time", "nCells", "nSoilLevels"), (1, n, nsoil))):
                for name, value in names.items():
                    var = d.createVariable(name, "f4", dims)
                    var.units = "m2 s-2" if name == "tke_edmf" else ""
                    var[:] = value + 0.001 * np.arange(np.prod(shape)).reshape(shape) * value
    write(root / "init" / "init.nc", {"qv": 0.009, "theta": 300.0, "rho": 1.0}, {"skintemp": 280.0}, {"tslb": 280.0})
    write(root / "forecast" / "cuda-history.2026-12-17_21.00.00.nc", {k: v for k, v in profiles.items() if k not in drop},
          {k: v for k, v in surface.items() if k not in drop}, {"tslb": 290.0, "smois": 0.2})
    (root / "global-plan.json").write_text(json.dumps(
        {"commands": {"forecast": ["forecast", "--start-time", "2026-12-15_00:00:00"]}}))
    return root


def test_a_midrun_start_carries_the_runs_turbulence_ozone_and_land(tmp_path):
    """THE BREAKAGE THIS PREVENTS (a 120 km window at hour 69, 19 Dec 2026): the frame held the boundary layer's turbulence
    energy, the ozone and the soil, the start took none of them and its receipt said nothing, and the first step opened on
    0.2 m2 s-2 at every level."""
    netCDF4 = pytest.importorskip("netCDF4")
    from datetime import datetime
    from woof.hex.gfs_v17_start import RUN_SURFACE_FILE
    from woof.hex.hillclimb import investigate_report as R
    from woof.hex.hillclimb import investigate_steps as S
    run = _run_folder(tmp_path / "run")
    receipt = S.write_midrun_start(run, datetime(2026, 12, 17, 21), tmp_path / "start")
    with netCDF4.Dataset(receipt["init"]) as d, netCDF4.Dataset(receipt["frame"]) as frame:
        for name in ("tke_edmf", "o3mr", "qv"):
            assert np.array_equal(d[name][:], frame[name][:]), name
        assert d["tke_edmf"].dimensions == d["qv"].dimensions and d["tke_edmf"].units == "m2 s-2"
    with np.load(tmp_path / "start" / "init" / RUN_SURFACE_FILE) as z:
        assert z["soil_temperature"].shape == (6, 4) and z["tsk"].shape == (6,)
        assert np.allclose(z["soil_temperature"][0, 0], 290.0) and np.allclose(z["soil_water"][0, 0], 0.2)
    assert receipt["run_surface"]["written"]
    assert any(str(f).startswith("tke_edmf (") for f in receipt["fields_from_frame"])
    assert any("warm layer" in k["why"] and "convective cloud" in k["why"] for k in receipt["fields_from_the_run_start"])
    said = R.start_words(69.0, receipt)
    assert "turbulence energy, ozone and soil, snow" in said and "at hour 69" in said and "no frame held" not in said


def test_a_frame_without_turbulence_or_soil_says_what_the_window_opens_on(tmp_path):
    """A state that does not hold a field: the start says so by name and says what stands in for it, and a land state with
    a piece missing is not used in part."""
    netCDF4 = pytest.importorskip("netCDF4")
    from datetime import datetime
    from woof.hex.gfs_v17_start import RUN_SURFACE_FILE
    from woof.hex.hillclimb import investigate_report as R
    from woof.hex.hillclimb import investigate_steps as S
    run = _run_folder(tmp_path / "run", drop=("tke_edmf", "snowh"))
    receipt = S.write_midrun_start(run, datetime(2026, 12, 17, 21), tmp_path / "start")
    with netCDF4.Dataset(receipt["init"]) as d:
        assert "tke_edmf" not in d.variables and "o3mr" in d.variables
    why = {k["field"]: k["why"] for k in receipt["fields_from_the_run_start"]}
    assert "0.2 m2 s-2 at every level" in why["tke_edmf"]
    said = R.start_words(69.0, receipt)
    assert "no frame held the turbulence energy, so it opens on the engine's cold-start value, 0.2" in said
    assert "its land is the GFS analysis's" in said
    assert not receipt["run_surface"]["written"] and "snowh" in receipt["run_surface"]["why"]
    assert not (tmp_path / "start" / "init" / RUN_SURFACE_FILE).exists()


@pytest.mark.parametrize("words", [["--background-hours=69", "--checkpoint-hours=69"],
                                   ["--background-hours", "69", "--checkpoint-hours", "69"],
                                   ["--jedi-background-hours=69"], ["--jedi-background"]])
def test_a_window_drops_the_controls_own_words(words):
    """The gradient window and the restarted members start at hour 69: the control's checkpoint and state-file hours
    lie outside a 3 h run, which the driver refuses."""
    from woof.hex.hillclimb import investigate_steps as S
    kept = ["forecast", "--mesh", "hex-x1.163842-native", "--start-time", "2026-12-17_21:00:00"]
    assert S.drop_control_words([*kept[:3], *words, *kept[3:]]) == kept


def test_an_adjoint_lease_asks_for_its_routes_host_memory():
    """The lease covers the door's price for the route the step names, and no more than the fixed margin over it."""
    from woof.hex.ad import gfs_v17_door as G
    from woof.hex.hillclimb import investigate_steps as S
    cells, steps = 40962, 15
    off = S.adjoint_host_mib(cells, steps, offload=True, door="sensitivity", card_mib=26_000)
    assert off - G.host_need_mib(cells, 3 * cells, 55, steps, offload=True, door="sensitivity") == S.ADJOINT_HOST_MARGIN_MIB
    on = S.adjoint_host_mib(cells, steps, offload=False, door="sensitivity", card_mib=31_556)
    assert on - G.host_need_mib(cells, 3 * cells, 55, steps, tape_card_mib=G.tape_card_share_mib(31_556),
                                door="sensitivity") == S.ADJOINT_HOST_MARGIN_MIB
    assert off < on < G.host_need_mib(cells, 3 * cells, 55, steps) + S.ADJOINT_HOST_MARGIN_MIB


def test_an_adjoint_step_leases_and_caps_its_kernel_compiles(monkeypatch, tmp_path):
    """The lease holds the window, the margin and a first run's kernel compiles, and the door is told that last figure,
    so its compile pool keeps to it (19 Dec 2026: a 54,023 MiB lease reached 98,857)."""
    import types
    from woof.hex import compile_memory
    from woof.hex.hillclimb import investigate_steps as S
    asked = {}

    def run(step, argv, **words):
        asked.update(step=step, **words)
        raise KeyboardInterrupt
    ctx = types.SimpleNamespace(results={"midrun_start": {"start": "init.nc"}, "gradient_mesh": "x1.40962"}, qdir=tmp_path,
                                dry=True, hex=["woof hex"], plan={"card": {"total_mib": 32607}}, run=run)
    monkeypatch.setattr(S, "adjoint_region", lambda ctx: {"circle": {"lat": 60.0, "lon": 0.0, "radius_km": 500.0}})
    step = {"id": "s5", "kind": "sensitivity", "row": "global-120km", "steps": 15, "metric": "ps",
            "gradient": {"offload": True, "price_mib": 22796}}
    with pytest.raises(KeyboardInterrupt):
        S.step_sensitivity(ctx, step)
    window = S.adjoint_host_mib(40962, 15, offload=True, door="sensitivity", card_mib=asked["card_mib"])
    assert asked["step"]["host_mib"] == window + S.KERNEL_COMPILE_MIB
    assert asked["env"][compile_memory.MEMORY_ENVIRONMENT] == str(S.KERNEL_COMPILE_MIB)
    assert asked["env"]["WOOF_HEX_GFS_V17_OFFLOAD"] == "1"


@pytest.mark.parametrize("code,verdict,mark,goes_on", [
    (0, "PASS", "", True), (3, "FAIL", ".FAILED-CHECK", True), (4, "NOT JUDGEABLE", ".NOT-JUDGEABLE", True),
    (3, None, ".FAILED-CHECK", False), (2, "FAIL", ".FAILED-CHECK", False), (1, None, "", False)])
def test_a_question_goes_on_after_a_gradient_that_failed_its_check(tmp_path, monkeypatch, code, verdict, mark, goes_on):
    """THE BREAKAGE THIS PREVENTS (19 Dec 2026): the door exits 3 or 4 when its check fails or cannot be judged, and the
    question stopped there. A stop with no verdict, or any other exit, still stops it."""
    import sys
    import types
    from woof.hex.ad import gfs_v17_verdict
    from woof.hex.hillclimb import investigate_steps as S
    assert set(S.CHECKED_CODES) == set(gfs_v17_verdict.EXIT.values())
    out = tmp_path / "work" / "sensitivity-global-120km"
    door = tmp_path / "door.py"
    door.write_text("import json, pathlib, sys\n"
                    f"out = pathlib.Path({str(out)!r}); out.mkdir(parents=True)\n"
                    f"(out / 'dJ_dtheta_m.nc').write_bytes(b'map')\n(out / 'sensitivity{mark}.nc').write_bytes(b'mesh')\n"
                    f"if {verdict!r}: (out / 'receipt.json').write_text(json.dumps({{'check': {{'verdict': {verdict!r}, 'reach': {{'share': 0.9, 'where': {{'columns': [3, 8]}}}}}}}}))\n"
                    f"sys.exit({code})\n", encoding="utf-8")
    ctx = types.SimpleNamespace(results={"midrun_start": {"start": "init.nc"}, "gradient_mesh": "x1.40962"}, qdir=tmp_path,
                                dry=False, hex=[sys.executable, str(door)], plan={"card": {"total_mib": 32607}},
                                card_runner=None, remaining=lambda: None, commands=[], env=dict(os.environ),
                                session=types.SimpleNamespace(record_rate=lambda row: None))
    ctx.run = lambda *a, **k: S.Context.run(ctx, *a, **k)
    monkeypatch.setattr(S, "adjoint_region", lambda ctx: {"circle": {"lat": 60.0, "lon": 0.0, "radius_km": 500.0}})
    step = {"id": "s5", "kind": "sensitivity", "row": "global-120km", "steps": 15, "metric": "ps",
            "gradient": {"offload": True, "price_mib": 22796}}
    if not goes_on:
        with pytest.raises(S.StepError):
            S.step_sensitivity(ctx, step)
        return
    done = S.step_sensitivity(ctx, step)
    assert done["verdict"] == verdict
    assert S.find_gradient_file(out).name == f"sensitivity{mark}.nc"   # never the map's plane beside it
    # what the next step is handed: the columns the door named are left out of the placement.  THE BREAKAGE THIS PREVENTS: the
    # reach stayed inside the step's "status", where neither the placement nor the report read it
    ctx.results.update(sensitivity=done)
    monkeypatch.setattr(S, "failed_gradient", lambda out: None)
    seen = {}
    monkeypatch.setattr(S, "aim_edits", lambda *a, **k: seen.update(k) or {"members": []})
    ctx.plan["values"] = {}
    S.step_aim_edits(ctx, {"id": "s6"})
    assert list(seen["leave_out"]) == [3, 8]


def test_columns_left_out_place_no_edit(tmp_path, monkeypatch):
    """The strongest column is one the model does not follow to the size of an edit: the edit goes to the next place."""
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.hillclimb import investigate_steps as S
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(-60.0, 61.0, 6.0), np.arange(0.0, 360.0, 6.0), indexing="ij"))
    n, nlev = lat.size, 4
    with netCDF4.Dataset(tmp_path / "init.nc", "w") as d:
        for name, size in (("Time", 1), ("nCells", n), ("nVertLevels", nlev)):
            d.createDimension(name, size)
        for name, v in (("latCell", np.radians(lat)), ("lonCell", np.radians(lon)), ("areaCell", np.ones(n))):
            d.createVariable(name, "f8", ("nCells",))[:] = v
        for name, v in (("rho", np.linspace(1.2, 0.3, nlev)), ("theta", np.linspace(290.0, 340.0, nlev)), ("qv", np.full(nlev, 0.005))):
            d.createVariable(name, "f8", ("Time", "nCells", "nVertLevels"))[:] = np.broadcast_to(v, (1, n, nlev))
    at = lambda la, lo: int(np.argmin((lat - la) ** 2 + (lon - lo) ** 2))
    g = np.zeros((n, nlev))
    g[at(42.0, 60.0), :2], g[at(42.0, 120.0), :2] = 5.0, 3.0
    monkeypatch.setattr(S, "_gradient_field", lambda nc, prefer=(): ("dJ_dtheta_m", g.copy()))
    monkeypatch.setattr(S, "gradient_source", lambda nc, prefer=(): "sensitivity.nc")
    box = {"circle": {"lat": 48.0, "lon": 90.0, "radius_km": 600.0}}
    aim = lambda **k: S.aim_edits(tmp_path / "s.nc", tmp_path / "init.nc", box, **k)["target"]["lon"]
    assert aim() == 60.0 and aim(leave_out=[at(42.0, 60.0)]) == 120.0


FAILED = "the gradient failed its own check against the model"


@pytest.mark.parametrize("verdict,mark,share,says", [
    ("FAIL", ".FAILED-CHECK", None, FAILED), ("PASS", "", None, ""), ("RIGHT DERIVATIVE, THE FORWARD BENDS", "", 0.9, ""),
    ("RIGHT DERIVATIVE, THE FORWARD BENDS", "", 0.5, "a 1 K edit gets about 50 %"), ("HOLDS AT THE SIZE OF AN EDIT", "", 0.933, ""), ("NOT JUDGEABLE", ".NOT-JUDGEABLE", 0.9, ""),
    ("NOT JUDGEABLE", ".NOT-JUDGEABLE", None, "was not read")])
def test_the_gradients_two_verdicts_decide_whether_it_places_an_edit(tmp_path, monkeypatch, verdict, mark, share, says):
    """THE BREAKAGES THIS PREVENTS (19 Dec 2026): a gradient that had failed its check placed the edits all the same; and then
    a right one, whose model gave 0.90 of its prediction at 1 K, was refused.  One that may not place an edit takes no card
    for a member, and the report names no cause and says why."""
    import types
    from woof.hex.ad import gfs_v17_verdict as V
    from woof.hex.hillclimb import investigate_report as R, investigate_steps as S
    out = tmp_path / "grad"
    out.mkdir()
    (out / f"sensitivity{mark}.nc").write_bytes(b"mesh")
    reach = {} if share is None else {"reach": V.reach([{"h": 1.0, "ratio": share, "asymmetry": 0.0}])}
    (out / "receipt.json").write_text(json.dumps({"check": {"verdict": verdict, "line": "ratio 0.896 at 0.1 K", **reach}}))
    monkeypatch.setattr(S, "gradient_source", lambda nc, prefer=(): str(nc))
    placed = []
    monkeypatch.setattr(S, "aim_edits", lambda *a, **k: placed.append(a) or {
        "target": {"lat": 1.0}, "members": [], "gradient_offered": mark == "", "gradient_file": str(a[0])})
    ctx = types.SimpleNamespace(results={"sensitivity": {"out": str(out), "region": {}, **S.gradient_status(out)},
                                         "midrun_start": {"start": str(tmp_path)}},
                                plan={"values": {"window_start_h": 69, "window_h": 3}, "test": {"rule": "targeted_vs_decoy"},
                                      "case": {"lead_h": 72}, "steps": [{"kind": "sensitivity", "gradient": {"native": True}}]},
                                qdir=tmp_path, echo=lambda *a: None)
    ctx.results["aim_edits"] = S.step_aim_edits(ctx, {"id": "s6"})
    assert bool(placed) is not bool(says)
    said = R.judge(ctx.plan, {"members": {}}, ctx.results)
    level, caveats = R.confidence(ctx.plan, said, {}, ctx.results)
    if share is not None:
        assert any(f"a 1 K edit gets about {100 * share:.0f} % of what this predicts" in c for c in caveats)
    if not says:
        assert not any("no member was run" in c.lower() for c in caveats)
        return
    ctx.run = lambda *a, **k: pytest.fail("a member took the card")
    assert S.step_restart_members(ctx, {"id": "s7", "at_h": 69})["members"] == []
    assert said["outcome"] == "not-judged" and says in said["why"] and (verdict != "FAIL" or "0.896" in said["why"])
    assert level == "not judged" and any("no member was run" in c.lower() for c in caveats)
    assert not any("direction only" in c for c in caveats)


def test_compared_maps_share_one_scale():
    """A weak field beside a strong one is drawn on the strong one's scale, and only the cells in view set it."""
    from woof.hex.hillclimb import investigate_report as R
    lat, lon = np.repeat(np.arange(-80.0, 81.0, 4.0), 90), np.tile(np.arange(0.0, 360.0, 4.0), 41)
    near = (np.abs(lat - 60.0) < 12.0) & (np.abs(R.M.wrap180(lon)) < 20.0)
    strong, weak = np.where(near, -14.0, 0.0), np.where(near, -0.4, 0.0)
    strong[(lat < -70)] = 500.0                                   # far outside the view
    strong[0] = np.nan
    levels = R.scale_levels([weak, strong], lat, lon, "-30,30,45,75", diverging=True)
    assert len(levels) == 12 and levels[-1] == 15.0 and levels[0] == -15.0
    assert R.scale_levels([weak], lat, lon, "-30,30,45,75", diverging=True)[-1] == 0.4
    across = R.scale_levels([strong], lat, lon, "170,190,-90,-70", diverging=True)   # a view over the date line
    assert across[-1] == 500.0
    with pytest.raises(ValueError):
        R.scale_levels([np.full(lat.size, np.nan)], lat, lon, diverging=True)


def test_the_pressure_error_over_the_area():
    """Two lows of the same depth in different places: the area numbers show what the central pressures do not."""
    from types import SimpleNamespace
    from woof.hex.hillclimb import investigate_report as R
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(40.0, 80.0, 1.0), np.arange(-30.0, 30.0, 1.0), indexing="ij"))
    low = lambda la, lo, deep: 1000.0 - deep * np.exp(-(R.M.distance_km(lat, lon, la, lo) / 300.0) ** 2)
    frame = lambda p: SimpleNamespace(lat=lat, lon=lon, area=np.cos(np.radians(lat)), mslp_hpa=p,
                                      terrain_m=np.where(lon > 25.0, 2000.0, 0.0))
    runs = {"gfs": frame(low(64.0, 4.0, 40.0)), "ifs": frame(low(61.0, -4.0, 40.0))}
    area = R.pressure_over_area(runs, {"gfs": frame(low(60.0, -5.0, 30.0))}, 62.0, 0.0)
    gfs, ifs = area["errors"]
    assert gfs["rms"] > 1.3 * ifs["rms"] > 0 and gfs["largest"] < -20.0
    assert area["between_runs"][0]["runs"] == ["gfs", "ifs"] and abs(area["between_runs"][0]["largest"]) > 15.0
    words = R.area_words(area)
    assert "which the test does not use" in words and f"{ifs['rms']:.1f} hPa from the ifs start" in words
    assert R.area_words(None) == "" and R.area_words({"errors": [], "between_runs": []}) == ""


def test_a_finished_question_runs_a_step_again(tmp_path):
    """--resume --redo KIND on a finished plan runs that kind again and nothing else; without it the refusal says so."""
    s = I.Session(tmp_path / "s")
    plan, qdir = I.plan_question(s, Q_START, {"cycle": "2026-12-15T00", "lead_h": 72}, card=P.card_for_class("32gb"))
    plan.update(status="done", approval={"by": "test"})
    I.write_plan(qdir, plan)
    (qdir / "work").mkdir()
    (qdir / "work" / "results.json").write_text(json.dumps(
        {"_steps": [{"id": st["id"], "kind": st["kind"]} for st in plan["steps"]]}))
    with pytest.raises(P.PlanError, match="--redo KIND"):
        I.run_plan(qdir, session=s, resume=True, dry=True, card_runner="")
    with pytest.raises(P.PlanError, match="no such step"):
        I.run_plan(qdir, session=s, resume=True, redo=["map"], dry=True, card_runner="")
    events = I.run_plan(qdir, session=s, resume=True, redo=["maps"], until="maps", dry=True, card_runner="")["events"]
    maps = next(st["id"] for st in plan["steps"] if st["kind"] == "maps")
    assert {e["step"] for e in events if e["event"] == "paused"} == {maps}
    assert {e["step"] for e in events if e["event"] == "skipped"} == {st["id"] for st in plan["steps"]} - {maps}


def test_a_comparison_credits_every_start_and_analysis_it_draws(tmp_path, monkeypatch):
    from woof.hex import start_credit as sc
    for name in (sc.SOURCE_CREDIT_ENV, sc.CREDIT_ROW_ENV):
        monkeypatch.delenv(name, raising=False)

    def start(folder, source):
        folder.mkdir(parents=True)
        (folder / sc.INIT_RECORD).write_text(json.dumps({"source": source, "cycle": "2026-12-15_00:00:00"}))
        return folder / "init.nc"

    for source in ("gfs", "ifs", "icon"):
        start(tmp_path / source / "init", source)
    truth = start(tmp_path / "truth", "ifs")
    ecmwf, dwd = "\u00a9 2026 ECMWF, CC BY 4.0, modified", "Source: Deutscher Wetterdienst, CC BY 4.0, modified"
    assert R.credit_of(tmp_path / "gfs", None) == ""
    assert R.credit_of(tmp_path / "gfs", truth) == ecmwf == R.credit_of(tmp_path / "ifs", truth)
    assert R.credit_of(tmp_path / "icon", tmp_path / "ifs") == f"{dwd} \u00b7 {ecmwf}"


def test_a_question_s_gradient_is_a_window_that_was_run_on_that_card_for_that_quantity():
    """No question's plan takes a 60 km gradient, on any card, until one has finished a real question, nor any window, mesh, quantity and
    card memory that no run covers (gfs_v17_door.WINDOWS_RUN)."""
    from woof.hex.ad import gfs_v17_door as G
    book = P.playbook()
    for name, t in book["templates"].items():
        kinds = [step["kind"] for step in t["steps"]]
        for taken in {"sensitivity", "param_grad"} & set(kinds):
            # without its own gradient_run a step would take the case's 60 km run as the gradient's
            assert "gradient_run" in kinds[:kinds.index(taken)], name
    warm = "why was the temperature in Germany too warm at 72 h?"
    for question, door, metric in ((Q_CAUSE, "sensitivity", "ps"), ("was it the physics that made this low too deep?", "param-grad", "ps"),
                                   (warm, "sensitivity", "theta")):
        for card in ("16gb", "24gb", "32gb", "48gb", "80gb", "96gb"):
            in_hand = {"class": "16gb", "total_mib": 16_303} if card == "16gb" else P.card_for_class(card)
            hours, free = book["templates"]["cause" if door == "sensitivity" else "physics"]["defaults"]["window_h"], in_hand["total_mib"] - 700
            row, run = next(((r, got) for r in ("global-120km", "global-240km")
                             if (got := G.window_run(door, hours, cells=P.MESHES[r]["cells"], metric=metric, card_mib=free))), (None, None))
            ask = lambda: P.make_plan(P.parse_question(question, {"cycle": "2026-12-15T00"}), card=in_hand)
            if run is None or free < 20_500:               # no run covers it, or the case's own forecast does not fit: refused while planning
                with pytest.raises(P.PlanError, match="forecast asks for|is not run" if free < 28_900 else "is not run"):
                    ask()
                continue
            taken = [st for st in ask()["steps"] if st["kind"] in ("gradient_run", "sensitivity", "param_grad")]
            assert len(taken) == 2 and {st["row"] for st in taken} == {row} and taken[1]["metric"] == metric, (question, card)
            assert taken[1]["gradient"]["run"] == run.words and taken[1]["gradient"]["price_mib"] >= run.card_mib
            assert "coarse-mesh gradient, direction only" in taken[1]["about"]
    assert P.make_plan(P.parse_question(Q_CAUSE, {"cycle": "2026-12-15T00"}), card=P.card_for_class("32gb"))["steps"][4]["row"] == "global-120km"
    page = " ".join((Path(__file__).parents[1] / "docs/hillclimb-investigate.md").read_text(encoding="utf-8").split())
    assert "No card takes the gradient on the 60 km mesh" in page


def _rain_and_wind():
    return (("why did the run miss the rain at 62N 6W at 72 h?", "rain_box", "water vapour", "rain"),
            ("why was the wind at 62N 6W too strong at 72 h?", "wind10_mean", "surface pressure", "10 m wind"))


def test_a_rain_or_wind_question_s_plan_says_what_its_gradient_is_of(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): the plan of a rain question called its gradient of water vapour "the qv measure", and its
    stated test took the gradient's sign for the rain's."""
    from woof.hex.ad import gfs_v17_door as G
    monkeypatch.setattr(P, "gradient_mesh_for", lambda *a, **k: {"row": "global-120km", "mesh": "x1.40962", "price_mib": 30_000, "offload": True,
                        "native": False, "host_mib": 50_000, "label": "coarse-mesh gradient, direction only", "run": "", "tried": []})
    monkeypatch.setattr(P, "refuse_a_window_not_shown", lambda *a, **k: None)
    assert G.METRICS["qv"][0] == "mean water vapour mixing ratio"
    from woof.hex.hillclimb.investigate import plan_text
    for text, kind, of, what in _rain_and_wind():
        plan = P.make_plan(P.parse_question(text, {"cycle": "2026-12-15T00"}), card=P.card_for_class("32gb"))
        assert plan["question"]["measure"]["kind"] == kind
        step = next(st for st in plan["steps"] if st["kind"] == "sensitivity")
        said = f"not of the {what}: it only chooses where the edits go, and the {what} itself is measured in the 60 km forecasts"
        assert f"the gradient is of the mean {of}" in step["about"] and said in step["about"]
        assert step["about"].index("coarse-mesh gradient, direction only") < step["about"].index("the gradient is of the mean")
        assert said in plan_text(plan) and f"does not say which way the {what} goes" in plan_text(plan)
        assert "the way the gradient says" not in plan["test"]["confirm"] and what in plan["test"]["reject"]
        assert "which way;" not in plan["why"] and "gradient's prediction" not in plan["alternatives"][0]["about"]
    low = P.make_plan(P.parse_question(Q_CAUSE, {"cycle": "2026-12-15T00"}), card=P.card_for_class("32gb"))
    assert "the gradient is of" not in plan_text(low) and "the way the gradient says" in low["test"]["confirm"]


def test_a_rain_or_wind_question_is_judged_by_the_rain_or_the_wind():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): the edits of a rain question were judged by their change of the surface pressure, under a
    gradient of water vapour.  The numbers are those of the four 60 km members of the 15 Dec question, read again for rain and for wind."""
    from woof.hex.hillclimb import investigate_report as R
    aim = {"delta_k": 1.0, "target": {"lat": 63.1, "lon": -6.3, "gradient_sign": -1, "layer": {"bottom_hpa": 957, "top_hpa": 431}},
           "decoy": {"lat": 48.8, "lon": 169.9}}
    pressure = {"target-plus": -0.640, "target-minus": 0.615, "decoy": -0.005}
    own = {"rain_box": (-0.137, 0.193, 0.0), "wind10_mean": (0.35, -0.48, -0.02)}
    for text, kind, of, what in _rain_and_wind():
        plan = {"question": {"measure": {"kind": kind}}, "case": {"source": "gfs", "lead_h": 72, "mesh": "global-60km"},
                "values": {"window_start_h": 69, "window_h": 3},
                "steps": [{"kind": "sensitivity", "gradient": {"native": False, "row": "global-120km"}}],
                "test": P.own_test(P.playbook()["templates"]["cause"]["test"], kind)}
        members = {m: {"change_ps_box": pressure[m], "change_question_measure": v} for m, v in zip(pressure, own[kind])}
        judge = lambda: R.judge(plan, {"measure": {"kind": kind}, "members": members}, {"aim_edits": aim})
        said = judge()
        assert said["outcome"] == "confirmed" and said["change_plus"] == own[kind][0] and "surface pressure within" not in said["words"]
        assert f"It is of the mean {of}" in said["words"] and f"not of the {what}" in said["words"] and "was not tested" in said["headline"]
        caveats = R.confidence(plan, said, {}, {"aim_edits": aim})[1]
        assert any(f"not of the {what}: it only chooses where the edits go, and the {what} itself is measured in the 60 km forecasts." in c
                   for c in caveats)
        members["target-minus"]["change_question_measure"] = own[kind][0]         # the same way, whatever the pressure did
        assert judge()["outcome"] == "rejected"
        members["target-minus"]["change_question_measure"] = own[kind][1]
        members["decoy"]["change_question_measure"] = own[kind][0]
        assert judge()["outcome"] == "rejected"
        del members["decoy"]["change_question_measure"]
        assert judge()["outcome"] == "not-judged"
        assert R._member_map(kind)[1] in ("rain", "wind10") and R._place(plan) == "place measured"
    assert R._member_map("low_depth")[1] == "mslp"


def test_a_member_s_rain_is_counted_from_the_same_hour_as_the_run_s(tmp_path, monkeypatch):
    """A member carries on the run's accumulated rain; it was read from the run's start beside a run read over its last 24 h."""
    import types
    from woof.hex.hillclimb import investigate_report as R
    frames = {"run72": 15.0, "run48": 12.0, "restart-control": 15.0, "target-plus": 14.5}
    monkeypatch.setattr(R.M, "frame_at", lambda run, valid: Path(str(run)).name.replace("forecast", "") or Path(str(run)).parent.name
                        if "members" in str(run) else f"run{72 if valid.day == 18 else 48}")
    monkeypatch.setattr(R.M, "read_frame", lambda path, grid=None: types.SimpleNamespace(name=str(path)))
    monkeypatch.setattr(R, "_lead_frame", lambda run, plan: types.SimpleNamespace(name="run72"))
    monkeypatch.setattr(R, "case_grid", lambda ctx: None)
    monkeypatch.setattr(R.M, "measure", lambda f, spec, earlier=None: {"value": 1000.0 if spec["kind"] == "ps_box" else
                        frames[f.name] - (frames[earlier.name] if earlier is not None else 0.0), "units": "mm"})
    spec = {"kind": "rain_box", "region": {"box": {}}}
    ctx = types.SimpleNamespace(qdir=tmp_path, plan={"question": {"measure": {"kind": "rain_box"}}, "values": {"window_start_h": 69},
                                                     "case": {"cycle": "2026-12-15T00", "lead_h": 72}},
                                results={"feature": {"lat": 62.0, "lon": -6.0, "region": {"box": {}}}, "runs": {"gfs": "run"}, "case_run": {"run": "run"},
                                         "restart_members": {"members": [{"name": n, "run": f"members/{n}"} for n in ("restart-control", "target-plus")]}})
    R.measure_all(ctx, {})
    n = ctx.results["numbers"]
    assert n["runs"]["gfs"]["value"] == 3.0 and n["members"]["restart-control"]["question_measure"]["value"] == 3.0
    assert n["members"]["target-plus"]["change_question_measure"] == -0.5
    assert n["rain_hours"] == 24.0 and n["edit_hours"] == 3.0 and n["rain_since_the_edit"] == 3.0
    assert n["restart_check"]["difference_question_measure"] == 0.0


def test_a_rain_report_says_that_an_analysis_gives_no_error():
    """It printed the run's error as "+nan"."""
    from woof.hex.hillclimb import investigate_report as R
    r = {"question": "q", "case": {"mesh": "global-60km", "source": "gfs", "cycle": "2026-12-15T00", "lead_h": 72, "valid": "2026-12-18T00"},
         "experiment": "e", "why": "w", "test": {"confirm": "c"}, "result": {"outcome": "confirmed", "words": "w"}, "confidence": "medium", "caveats": [],
         "numbers": {"measure": {"kind": "rain_box"}, "runs": {"gfs": {"value": 7.61, "units": "mm", "errors": []}},
                     "truths": {"gfs": {"error": "init.nc: no accumulated rain (an analysis carries none)"}}},
         "no_future_data": {"inputs": []}, "receipts": [], "quote": {"words": "q"}}
    page = R.markdown(r, Path("."))
    assert "nan" not in page and "| gfs start | 7.61 | not known |" in page
    assert "The gfs analysis carries no rain, so the run's error is not known." in page


def test_a_plan_names_only_rows_the_forecast_command_has_and_forecasts_the_card_holds():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a gradient planned on global-240km, which `woof hex global` has no row for, and a 60 km
    forecast planned on a 24 GB card."""
    from woof.hex.global_door import load_table
    rows = {r["id"] for r in load_table()["rows"]}
    assert P.forecast_rows() == rows
    for question in (Q_CAUSE, "would another start have caught this low at 62N 6W at 72 h?", "was it the physics that made this low too deep?",
                     "why was the temperature in Germany too warm at 72 h?", "why did the run miss the rain in Germany at 72 h?"):
        for total in (16_303, 24_564, 32_607, 97_887, None):
            try:
                plan = P.make_plan(P.parse_question(question, {"cycle": "2026-12-15T00"}), card={"class": "x", "total_mib": total, "cards": 1})
            except P.PlanError as refusal:
                assert "is not run" in str(refusal) or "forecast asks for" in str(refusal), (question, total, refusal)
                continue
            assert {s["row"] for s in plan["steps"] if s.get("card") and s.get("row")} <= rows, (question, total)
            assert total is None or P.forecast_need(plan["steps"])[0] <= total - 700, (question, total)
    for total, held in ((24_564, False), (32_607, True)):
        steps = [{"kind": "base", "row": "global-60km", "card": True}]
        if held:
            P.refuse_a_forecast_too_large(steps, {"total_mib": total})
        else:
            with pytest.raises(P.PlanError, match="28,900 MiB of card memory and this card has 23,864 MiB"):
                P.refuse_a_forecast_too_large(steps, {"total_mib": total})


def test_a_24_gb_card_takes_the_120_km_forecast_and_the_plan_says_so():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): every question on a 24 GB card was refused, because the plan always took the 60 km forecast."""
    from woof.hex.hillclimb import investigate_report as R
    small, large = P.card_for_class("24gb"), P.card_for_class("32gb")
    for text in ("how deep is the low near 62.2N 5.9W at 72 h?", "would another start have caught this low at 62N 6W at 72 h?"):
        ask = lambda card, **fields: P.make_plan(P.parse_question(text, {"cycle": "2026-12-15T00", **fields}), card=card)
        plan = ask(small)
        said = [a for a in plan["question"]["assumed"] if "120 km" in a]
        assert plan["case"]["mesh"] == "global-120km" and {s["row"] for s in plan["steps"] if s.get("row")} == {"global-120km"}
        assert said == ["the forecast is taken at 120 km: this card has 23,864 MiB for it, and the 60 km one asks for 28,900"]
        assert "120 km gfs_v17 forecast" in plan["steps"][0]["about"] and "60 km" not in plan["why"] and R._dx(plan) == "120 km"
        again = P.make_plan(plan["question"], card=small)                       # `--set` makes the plan again from its own question
        assert again["question"]["assumed"] == plan["question"]["assumed"] and again["case"] == plan["case"]
        assert ask(large)["case"]["mesh"] == "global-60km" and not [a for a in ask(large)["question"]["assumed"] if "taken at" in a]
        with pytest.raises(P.PlanError, match="28,900 MiB of card memory"):
            ask(small, mesh="global-60km")                                      # a mesh that was named is not changed
        with pytest.raises(P.PlanError, match="the global-120km forecast asks for 20,500 MiB"):
            ask({"class": "16gb", "total_mib": 16_303, "cards": 1})
    cause = P.make_plan(P.parse_question(Q_CAUSE, {"cycle": "2026-12-15T00"}), card=small)      # its gradient: the 240 km window that ran
    assert cause["case"]["mesh"] == "global-120km" and {s["row"] for s in cause["steps"] if s["kind"] in ("gradient_run", "sensitivity")} == {"global-240km"}
    assert "120 km model" in cause["why"]
    with pytest.raises(P.PlanError, match="3 h is not run") as refusal:         # rain has no window there, and none its frames can start at is offered
        P.make_plan(P.parse_question("why did the run miss the rain at 62N 6W at 72 h?", {"cycle": "2026-12-15T00"}), card=small)
    assert "--set window_h" not in str(refusal.value)


def test_the_gradient_s_quote_counts_the_check_that_runs_the_window_again():
    """19 Dec: 36 forward runs of the window were left out, so 15 steps were quoted 58 min and ask's default budget, twice
    the quote, would have stopped the question inside the check."""
    step = {"kind": "sensitivity", "row": "global-120km", "steps": 15}
    q = P.quote_step(step, "32gb")
    r = q["rate"]
    assert q["check_s"] == round(15 * r["check_runs"] * r["check_s_per_step"]) > 0
    assert q["card_s"] == round(r["startup_s"] + 15 * r["s_per_step"]) + q["check_s"]
    full = P.quote_step({**step, "check": "full"}, "32gb")      # --full-check counts its own 36 runs, not the short check's
    assert full["check_s"] == round(15 * 36 * r["check_s_per_step"]) > q["check_s"]
    damped = P.quote_step({**step, "damped": True}, "32gb")     # the rain question's 3 h gradient of 20 Dec 2026 took 1,473 s
    assert abs(damped["card_s"] - 1473) < 10 and damped["check_s"] < q["check_s"]
    own = [{"stage": "sensitivity", "mesh": "global-120km", "card_class": "32gb", "startup_s": 0.0, "s_per_step": 400.0}]
    assert P.quote_step(step, "32gb", own)["card_s"] == 6000   # a session's own time already holds its check


def test_a_24_gb_card_is_quoted_its_own_slower_gradient():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a 24 GB card was quoted the 32 GB card's 39 minutes for a 3 h gradient whose reverse
    takes 2.4 times as long there, so ask's default budget, twice the quote, would have ended the question inside it."""
    for kind in ("sensitivity", "param_grad"):
        step = {"kind": kind, "row": "global-120km", "steps": 15}
        small, whole = P.quote_step(step, "24gb"), P.quote_step(step, "32gb")
        assert small["rate"]["card_class"] == "24gb" and small["card_s"] > 2 * (whole["card_s"] - whole["check_s"])
        for card in ("48gb", "80gb", "96gb"):              # a larger card is projected from the 32 GB row, not from this one
            assert P.quote_step(step, card)["card_s"] == whole["card_s"], (kind, card)


def test_a_physics_answer_names_a_larger_multiplier_it_could_not_try(monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS (19 Dec 2026, by the numbers of a 240 km window): the check withheld theta's multiplier, the
    trial changed u, whose gradient was eleven times smaller, and the answer did not say so."""
    from types import SimpleNamespace
    from woof.hex.hillclimb import investigate_report as R
    from woof.hex.hillclimb import investigate_steps as ST

    def ask(params, **checked):
        ctx = SimpleNamespace(results={"param_grad": {"status": {"params": params, "multipliers": checked}}, "numbers": {"runs": {"gfs": {"errors": [
                                  {"truth": "gfs", "error": -10.0}]}}}},
                              plan={"case": {"source": "gfs"}, "test": {"rule": "error_reduced", "factor": 0.7}},
                              session=SimpleNamespace(root=tmp_path), qdir=tmp_path, run=lambda *a, **k: 1.0)
        monkeypatch.setattr(ST, "global_argv", lambda *a, **k: ["woof hex", "global"])
        trial = ST.step_recipe_trial(ctx, {"id": "s6", "kind": "recipe_trial", "row": "global-60km", "step": 0.1})
        numbers = {"runs": {"gfs": {"errors": [{"truth": "gfs", "error": -10.0}]},
                            "recipe": {"errors": [{"truth": "gfs", "error": -6.0}]}}}
        return trial, R.judge(ctx.plan, numbers, ctx.results)

    trial, said = ask({"gradient": {"u": 0.2526, "v": 0.2035}, "not_offered": {"theta": {"value": 2.8627, "why": "not judged"},
                                                                             "qc": {"value": -0.0271, "why": "not checked alone"}}})
    assert trial["term"] == "u" and trial["value"] == 1.1 and trial["larger_withheld"] == {"theta": 2.8627}
    assert said["outcome"] == "confirmed" and said["trial"]["larger_withheld"] == {"theta": 2.8627}
    assert "Not tried: alpha_theta (gradient 2.86), larger than alpha_u's 0.253 and withheld" in said["words"]
    trial, said = ask({"gradient": {"theta": 2.8627, "u": 0.2526}, "not_offered": {"qc": {"value": -0.0271, "why": "x"}}})
    assert trial["term"] == "theta" and trial["larger_withheld"] == {} and "Not tried" not in said["words"]
    for word, unjudged in (("HOLDS AT THE SIZE OF AN EDIT", True), ("RIGHT DERIVATIVE, THE FORWARD BENDS", False)):
        trial, said = ask({"gradient": {"theta": 2.8627}}, theta=word)
        assert trial["check"] == word and ("could not be judged" in said["words"]) is unjudged


def test_the_report_says_a_damped_gradient_is_damped_and_what_it_leaves_out(tmp_path):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a 3 h question's report said of its damped gradient that whether it is the exact
    derivative "could not be judged"; it is known not to be, and the report did not name what it leaves out."""
    from woof.hex.ad import gfs_v17_door as G, gfs_v17_verdict as V
    from woof.hex.hillclimb import investigate_report as R, investigate_steps as S
    plan = {"values": {"window_start_h": 69, "window_h": 3}, "test": {"rule": "targeted_vs_decoy"}, "case": {"lead_h": 72},
            "steps": [{"kind": "sensitivity", "gradient": {"native": True}}]}

    def said(damped, new_result):
        (tmp_path / "receipt.json").write_text(json.dumps({
            "check": {"verdict": V.HOLDS, "reach": V.reach([{"h": 1.0, "ratio": 0.9, "asymmetry": 0.0}])},
            **({"damped": {"chosen_by": "x", "leaves_out": list(G.DAMPED_LEAVES_OUT)}} if damped else {})}))
        status = S.gradient_status(tmp_path)
        result = {"out": str(tmp_path), "verdict": status["verdict"], "reach": status["reach"],
                  "status": status if new_result else {k: v for k, v in status.items() if k != "damped"}}
        return " ".join(R.confidence(plan, {}, {}, {"sensitivity": result})[1])
    for new_result in (True, False):                        # a result written before this one carried the word is read from its receipt
        words = said(True, new_result)
        assert "damped, not the model's exact derivative" in words and "particle size" in words and "could not be judged" not in words
    assert "could not be judged" in said(False, True) and "damped" not in said(False, True)


def test_a_refused_gradient_is_said_once(tmp_path, monkeypatch):
    """The report of a refused 3 h question read "so it places no edit; so it places no edit" and "about 0 %" (19 Dec 2026)."""
    from woof.hex.ad import gfs_v17_verdict as V
    from woof.hex.hillclimb import investigate_steps as S
    edit = V.reach([{"h": 1.0, "ratio": 0.0027, "asymmetry": 0.0}])
    monkeypatch.setattr(S, "find_gradient_file", lambda out: out / "sensitivity.NOT-JUDGEABLE.nc")
    monkeypatch.setattr(S, "gradient_source", str)
    (tmp_path / "receipt.json").write_text(json.dumps({"check": {"verdict": V.NOT_JUDGEABLE, "reach": edit}}), encoding="utf-8")
    why = S.failed_gradient(tmp_path)
    assert why.count("places no edit") == 1 and why.endswith("no cause is named") and "under 1 %" in why


def test_a_window_that_takes_the_damped_reverse_is_priced_for_it():
    """The door chooses the reverse by the window's length; the plan asks the card memory that reverse needs."""
    from woof.hex.ad import gfs_v17_door as G
    card = {"class": "32", "total_mib": 32_607, "host_total_mib": 126_000}
    q = {"template": "cause", "kind": "cause", "cycle": "2026-12-15T00", "lead_h": 72.0, "measure": {"kind": "low_depth"}}

    def grad(hours):
        return next(s for s in P.make_plan(dict(q), card=card, overrides={"window_h": hours})["steps"] if s["kind"] == "sensitivity")
    exact, damped = grad(G.EXACT_WINDOW_H), grad(3.0)
    assert "damped" not in exact and damped["damped"] is True
    assert exact["gradient"]["price_mib"] == damped["gradient"]["price_mib"] == 30_000     # the memory the runs had, over either price
    exact, damped = (P.gradient_price_mib("global-120km", 2048, damped=d) for d in (False, True))
    assert exact < damped <= min(30_000, exact * G.STAB_MEMORY_FACTOR + 1)


@pytest.mark.parametrize("kind", ["cause", "physics"])
def test_a_gradient_window_longer_than_the_longest_shown_is_refused_while_planning(kind, monkeypatch):
    """A 3 h question took half an hour of a card for a gradient its check refused (19 Dec 2026)."""
    from woof.hex.ad import gfs_v17_door as G
    rows = (G.WindowRun("sensitivity", 40_962, ("ps",), 3.0, 2048, 30_000, "15 steps at 120 km"), G.WindowRun("param-grad", 40_962, ("ps",), 1.0, 2048, 30_000, "5 steps at 120 km"))
    monkeypatch.setattr(G, "WINDOWS_RUN", rows)                          # rows of its own: the shipped list may lose one
    monkeypatch.setattr(G, "LONGEST_SHOWN", {r.door: (r.hours, r.words) for r in rows})
    longest = G.LONGEST_SHOWN["sensitivity" if kind == "cause" else "param-grad"][0]
    q = {"template": kind, "kind": kind, "cycle": "2026-12-15T00", "lead_h": 72.0, "measure": {"kind": "low_depth"}}
    card = {"class": "32", "total_mib": 32_607, "host_total_mib": 126_000}
    plan = P.make_plan(dict(q), card=card)
    assert plan["values"]["window_h"] == longest
    assert not [a for a in plan["alternatives"] if a["set"].get("window_h", 0) > longest]
    with pytest.raises(P.PlanError) as stop:
        P.make_plan(dict(q), card=card, overrides={"window_h": longest + 1.0})
    assert f"window_h={longest:g}" in str(stop.value) and "the longest shown" in str(stop.value)
    monkeypatch.setattr(G, "WINDOWS_RUN", ())
    monkeypatch.setattr(G, "LONGEST_SHOWN", {door: (0.0, "none") for door in G.LONGEST_SHOWN})
    with pytest.raises(P.PlanError, match="no window was shown.$"):                       # no row left: no window of 0 h is suggested
        P.make_plan(dict(q), card=card)


def test_every_question_is_offered_or_refused_by_name(tmp_path):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): five kinds of question were offered that had never run from start to finish, and a rain question was
    judged by the surface pressure."""
    from woof.hex.hillclimb import investigate_measure as M
    book = P.playbook()
    for kind in book["kinds"]:
        for measure in [*M.MEASURES, "t850"]:
            q = {"kind": kind["id"], "template": kind["template"], "measure": {"kind": measure}}
            if P.is_offered(kind["id"], measure):
                P.refuse_a_question_not_run(q)
            else:
                with pytest.raises(P.PlanError, match="Not planned: "):
                    P.refuse_a_question_not_run(q)
    s = I.Session(tmp_path / "s")
    for text, says in (("was it the physics that made this low too deep?", "param-grad"), ("how uncertain is this low?", "global --source gefs --members"),
                       ("is the 850 hPa temperature biased cold?", "hillclimb bench"), ("what if the sea surface were 2 K warmer?", "hillclimb edit"),
                       ("zoom in on the low near 62N 6W", "mesh-plan --global-mesh"), ("why was the high near 50N 10E too strong at 72 h?", "any question about a high"),
                       ("why did the rain near 62N 6W fall too far north at 72 h?", "any question about where the rain fell"),
                       ("would an IFS start have caught the rain near 62N 6W at 72 h?", "would another start have caught the rain"),
                       ("why was the temperature near 62N 6W too warm at 72 h?", "0.66 of what it predicts"),
                       ("why did the radar show hail at Denver?", "storm-scale"), ("how much rain near 62N 6W?", "No kind of question was recognised")):
        with pytest.raises(P.PlanError) as stop:
            I.plan_question(s, text, {"cycle": "2026-12-15T00", "lead_h": 72}, card=P.card_for_class("32gb"))
        assert says in str(stop.value) and P.offer_words() in str(stop.value), (text, str(stop.value))
    assert not (tmp_path / "s" / "q").exists()                       # nothing is left of a refused question


def test_the_guide_the_changelog_the_help_and_the_table_offer_the_same():
    root, book, flat = Path(__file__).parents[1], P.playbook(), lambda text: " ".join(text.split())
    offered, rows, offers = book["offered"], book["not_run"]["rows"], P.offer_words()

    def said(*words):
        return flat(subprocess.run([sys.executable, "-m", "woof.hex.cli", *words], capture_output=True, text=True, timeout=120, check=True).stdout)
    for words in (["ask", "--help"], ["hillclimb", "investigate", "--help"], ["hillclimb", "investigate", "plan", "--help"], ["hillclimb", "investigate", "templates"]):
        assert f"Can be asked: {offers}." in said(*words), words
    assert f"Can be asked: {offers}." in I.TOOLS[0]["description"]
    listed = said("hillclimb", "investigate", "templates").split("Refused while planning, by name: ")[1]
    assert listed == flat(" ".join(f"{r['asks']}: {P.not_run_words(r)[0]}." + (f" {r['instead']}." if r.get("instead") else "") for r in rows))
    guide = (root / "docs/hillclimb-investigate.md").read_text(encoding="utf-8")
    table = lambda name: guide.split(f"<!-- {name}: begin -->\n")[1].split(f"<!-- {name}: end -->")[0].splitlines()[2:]
    assert table("offered") == [f"| {offered['asks'][k]} | `{k}` | {', '.join(offered['words'][m] for m in ms)} |" for k, ms in offered["kinds"].items()]
    assert table("not run") == [f"| {r['asks']} | {P.not_run_words(r)[0]} | {r.get('instead') or 'none'} |" for r in rows]
    log = flat((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert f"Can be asked: {offers}. Refused while planning, by name: {'; '.join(r['asks'] for r in rows)}." in log


@pytest.mark.parametrize("text, measure", [
    ("what caused the rain in the North Sea at 72 h?", "rain_box"), ("why did it rain in eastern Iceland at 72 h?", "rain_box"),
    ("why was the rain near 62.2N 5.9W 100 km too far north at 72 h?", "rain_centroid_lat"), ("what moved the rain near 62N 6W at 72 h?", "rain_centroid_lon"),
    ("why did the rain near 62N 6W fall too far east at 72 h?", "rain_centroid_lon"), ("what caused the high wind near 62N 4E at 72 h?", "wind10_mean"),
    ("what caused the strongest wind near 62N 4E at 72 h?", "wind10_max"), ("what caused the gusts near 62N 4E at 72 h?", "wind10_max"),
    ("why was the temperature in Germany too low at 72 h?", "t2m_box"), ("why was the low near 62N 6W too deep?", "low_depth"),
    ("why was the high near 50N 10E too strong?", "high_strength"), ("why was the pressure too low near 62N 6W?", "low_depth")])
def test_the_words_name_the_quantity_asked_about(text, measure):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): the word "north" in "the North Sea" made a rain question one about the rain's longitude, "too far north"
    was judged by longitude too, and "too low" made a temperature question one about a low."""
    assert P.parse_question(text, {"cycle": "2026-12-15T00"})["measure"]["kind"] == measure


def test_a_follow_up_keeps_the_question_s_quantity_and_is_not_asked_where_it_is_refused():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): after a rain question the follow-up asked about the low with the largest error."""
    rule = P.playbook()["templates"]["cause"]["follow_up"]
    for measure in ("low_depth", "wind10_max", "wind10_mean", "rain_box"):
        plan = {"follow_up": rule, "question": {"measure": {"kind": measure}}, "case": {"lead_h": 72.0, "cycle": "2026-12-15T00", "source": "gfs"},
                "values": {"window_h": 3.0}}
        follow = I.next_question(plan, {"result": {"outcome": "confirmed"}, "feature": {"lat": 62.2, "lon": -5.9}})
        if not P.is_offered("start", measure):
            assert follow is None, measure
            continue
        assert P.parse_question(follow["question"], follow["fields"])["measure"]["kind"] == measure
    plan = {"follow_up": P.playbook()["templates"]["starts"]["follow_up"], "question": {"measure": {"kind": "low_depth"}}, "case": plan["case"], "values": {}}
    assert I.next_question(plan, {"result": {"outcome": "rejected"}}) is None            # "was it the physics" is refused


@pytest.mark.parametrize("ahead", [True, False])
def test_a_forecast_whose_hour_has_not_been_analysed_compares_nothing(tmp_path, monkeypatch, ahead):
    """THE BREAKAGE THIS PREVENTS: the quickstart's report of 18 Dec, valid 21 Dec, listed the analysis of 21 Dec among its inputs and said that the
    measure was reported against it."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from woof.hex.hillclimb import investigate_report as R
    now = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    cycle = (now - timedelta(hours=now.hour % 6 + (6 if ahead else 240))).strftime("%Y-%m-%dT%H")
    plan, qdir = I.plan_question(I.Session(tmp_path / "s"), "how deep is the deepest low over the North Atlantic at day 3?", {"cycle": cycle},
                                 card=P.card_for_class("32gb"))
    numbers = {"measure": {"kind": "low_depth"}, "valid": plan["case"]["valid"], "truths": {},
               "runs": {"gfs": {"value": 971.53, "units": "hPa", "errors": []}}}
    ctx = SimpleNamespace(plan=plan, qdir=qdir, results={"numbers": numbers, "truths": {}}, commands=[])
    report = R.build_report(ctx)
    page = (qdir / "report.md").read_text(encoding="utf-8")
    assert [s["kind"] for s in plan["steps"]].count("truth") == (0 if ahead else 1)
    assert not any("analysis" in i["input"] for i in report["no_future_data"]["inputs"])
    assert "Nothing has been compared: " in page and ("has not been analysed yet" in page) is ahead and ("was read" in page) is not ahead
    assert "## Confidence: not graded (nothing was tested)" in page and "| gfs start | 971.53 |\n" in page
    if ahead:
        assert "against the analysis" not in page and "truth only" not in page


@pytest.mark.parametrize("text", [Q_CAUSE, "would another start have caught the low near 62.2N 5.9W being too deep at 72 h?"])
def test_a_question_judged_by_an_analysis_is_refused_while_that_hour_has_none(monkeypatch, text):
    """THE BREAKAGE THIS PREVENTS: with a --cycle whose last hour is still ahead the plan quoted forecasts, ran them, and then failed at the
    analysis step."""
    from datetime import datetime, timedelta
    monkeypatch.setattr(P, "_utc", lambda: datetime(2026, 12, 20, 9, 30))
    ask = lambda cycle: P.make_plan(P.parse_question(text, {"cycle": cycle}), card=P.card_for_class("32gb"))
    for cycle, said in (("2026-12-19T00", "is still ahead"), ("2026-12-17T06", "has not been posted yet")):
        with pytest.raises(P.PlanError) as refusal:
            ask(cycle)
        valid = (datetime.strptime(cycle, "%Y-%m-%dT%H") + timedelta(hours=72)).strftime("%Y-%m-%dT%H")
        assert f"{valid}Z, which {said}" in str(refusal.value) and "--cycle 2026-12-17T00 " in str(refusal.value)
    assert [s["cycle"] for s in ask("2026-12-17T00")["steps"] if s["kind"] == "truth"][0] == "2026-12-20T00"     # the start it names is planned


def test_a_forecast_question_is_still_planned_for_an_hour_ahead(monkeypatch):
    from datetime import datetime
    monkeypatch.setattr(P, "_utc", lambda: datetime(2026, 12, 20, 9, 30))
    plan = P.make_plan(P.parse_question("how deep is the low near 62.2N 5.9W at 72 h?", {"cycle": "2026-12-20T00"}), card=P.card_for_class("32gb"))
    assert not [s for s in plan["steps"] if s["kind"] == "truth"]


def test_a_wind_question_s_refusal_says_that_one_ran():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): the default reason, "no question of this kind has been run from start to finish yet", is false for wind."""
    for text, why in (("what caused the strongest wind near 62N 4E at 72 h?", "judged by the strongest wind in the circle"),
                      ("why was the wind near 62N 4E too strong at 72 h?", "judged by the mean 10 m wind speed in the circle")):
        with pytest.raises(P.PlanError) as refusal:
            P.refuse_a_question_not_run(P.parse_question(text, {"cycle": "2026-12-15T00"}))
        assert why in str(refusal.value) and "no question of this kind" not in str(refusal.value)


def test_a_wait_for_the_card_is_not_a_step_s_own_time(tmp_path):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a 25 minute gradient that had waited in a card queue was quoted to the session's next question as 92."""
    from woof.hex.hillclimb import investigate_steps as S
    runner = tmp_path / "queue.sh"
    runner.write_text("#!/bin/bash\n# queue.sh NAME -- COMMAND: waits, then runs it\nshift 2; sleep 3; exec \"$@\"\n", encoding="utf-8")
    ctx = S.Context(None, tmp_path, {}, budget_s=None, card_runner=f"bash {runner} {{name}} --")
    seconds = ctx.run({"id": "s5", "kind": "sensitivity"}, [sys.executable, "-c", "import sys; print('ran', sys.argv[1:])", "a b", "$c"], card_mib=1000)
    assert seconds < 2.5 and 1.5 <= ctx.results["_waited"] <= 4.0
    log = (tmp_path / "logs" / "s5-sensitivity.log").read_text(encoding="utf-8")
    assert "ran ['a b', '$c']" in log and "date +%s" not in log and not list((tmp_path / "logs").glob("*.began"))
    assert ctx.commands[0]["argv"][:4] == ["bash", str(runner), "hcinv-sensitivity", "--"] and "sh" not in ctx.commands[0]["argv"]
    ctx.run({"id": "s6", "kind": "measure"}, [sys.executable, "-c", "pass"])
    with pytest.raises(S.StepError, match="exited 7"):
        ctx.run({"id": "s7", "kind": "restart_members"}, [sys.executable, "-c", "raise SystemExit(7)"], card_mib=1000)


def test_a_rain_report_says_over_which_hours_its_rain_is_counted():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): the first rain report gave 7.61 mm "in the window"; that was the rain of 24 hours, and 1.17 mm of it fell
    in the 3 hours the report calls the window."""
    from woof.hex.hillclimb import investigate_measure as M
    from woof.hex.hillclimb import investigate_report as R
    numbers = {"measure": {"kind": "rain_box"}, "rain_hours": 24.0}
    assert M.measure_words(numbers) == "mean rain over the box in the 24 hours to the hour asked about"
    assert M.measure_words({"measure": {"kind": "wind10_max"}}) == M.MEASURES["wind10_max"]["words"]
    assert not any("window" in row["words"] for row in M.MEASURES.values())
    head, _ = R._what_is_left_open({}, {**numbers, "members": {}}, 1.0, {})
    assert head.startswith("the mean rain over the box in the 24 hours to the hour asked about responds to a temperature change here.")


def test_the_labels_of_two_close_lows_do_not_cover_each_other():
    from woof.hex.hillclimb.investigate_report import _marks

    near = [{"lat": 64.9, "lon": -7.1, "text": "gfs start 967"}, {"lat": 65.6, "lon": -6.1, "text": "ifs start 968"}]
    for points in (near, near[::-1]):
        labels = {row["text"]: row["lat"] for row in _marks(points)["labels"]}
        assert labels["gfs start 967"] < 64.9 < 65.6 < labels["ifs start 968"]
    apart = [{"lat": 64.9, "lon": -7.1, "text": "a"}, {"lat": 65.6, "lon": 30.0, "text": "b"}]
    assert [row["lat"] for row in _marks(apart)["labels"]] == pytest.approx([66.1, 66.8])


def test_a_question_about_the_deepest_low_takes_the_deepest_low(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): "how deep is the deepest low" measured the low with the largest error, another one."""
    import dataclasses, types
    f = _frame()
    d = M.distance_km(f.lat, f.lon, 40.0, 60.0)
    second = lambda depth: dataclasses.replace(f, mslp_hpa=f.mslp_hpa - depth * np.exp(-(d / 800.0) ** 2))
    run, truth = second(12.0), dataclasses.replace(second(4.0), path=Path("analysis"))
    monkeypatch.setattr(R, "_lead_frame", lambda *a: run)
    monkeypatch.setattr(R.M, "read_frame", lambda path, grid=None: truth)
    where = {}
    for text in ("how deep is the deepest low at 72 h?", "how deep is the low at 72 h?"):
        q = P.parse_question(text, {"cycle": "2026-12-15T00"})
        ctx = types.SimpleNamespace(plan={"question": q}, results={"case_run": {"run": "run"}, "truths": {"gfs": "init.nc"}})
        where[text] = (R.locate(ctx, {})["lon"], R.locate(ctx, {})["how"], " ".join(q["assumed"]))
    asked, plain = where.values()
    assert asked[0] == -32.0 and asked[1] == "the deepest low at the lead" and "takes the deepest low of the forecast" in asked[2]
    assert plain[0] == 60.0 and plain[1].startswith("the low whose central pressure differs most") and "takes the low whose depth" in plain[2]
    strong = P.parse_question("how strong is the strongest high at 72 h?", {"cycle": "2026-12-15T00"})
    assert strong["region"] == {"auto": "deepest"} and "takes the strongest high" in " ".join(strong["assumed"])
