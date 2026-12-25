"""The climb's bookkeeping against a stand-in bench (host-only): propose order, budget, stop rule, test refusal,
gradient step, paired bootstrap.

THE BREAKAGE THESE HOLD SHUT: a climb that scores the test split, runs past its card-hour budget, never stops, or
proposes a recipe it already ran.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from woof.hex.hillclimb import climb as C
from woof.hex.hillclimb import recipe as R


@pytest.fixture()
def bench(monkeypatch, tmp_path):
    fake = types.ModuleType("woof.hex.hillclimb.bench")
    state = {"score": {}}
    fake.case_ids = lambda split: ["c-2025010100", "c-2025010500", "c-2025011000"] if split == "dev" else [
        "c-2025060100"]
    fake.case_cycle = lambda case: f"{case[2:6]}-{case[6:8]}-{case[8:10]}T{case[10:12]}"

    def run_cases(recipe, ids, out, devices=None, keep_output=False):
        for case in ids:
            (tmp_path / "out" / recipe.recipe_id / case).mkdir(parents=True, exist_ok=True)
        return {case: str(tmp_path / "out" / recipe.recipe_id / case) for case in ids}

    def score_runs(run_dirs, root=None, split="dev"):
        key = sorted(run_dirs.values())[0].split("/")[-2] if "/" in sorted(run_dirs.values())[0] else ""
        base = state["score"].get("next", 0.0)
        return {"composite": base, "composite_ci90": [base - 0.1, base + 0.1],
                "components": [{"metric": "bias", "var": "t850", "region": "nh", "lead_h": 72,
                                "value": 0.8, "truth": "gfs-analysis", "key": "f|gfs-analysis|t850|nh|72|bias"}],
                "per_case": {c: {"composite": base + 0.01 * i} for i, c in enumerate(sorted(run_dirs))}}

    def write_receipt(recipe, run_dirs, scores, card_seconds, out_path):
        doc = {"recipe_id": recipe.recipe_id, "scores": scores, "receipt_sha256": "x"}
        with open(out_path, "w", encoding="utf-8") as stream:
            json.dump(doc, stream)
        return doc

    fake.run_cases, fake.score_runs, fake.write_receipt = run_cases, score_runs, write_receipt
    monkeypatch.setitem(sys.modules, "woof.hex.hillclimb.bench", fake)
    import woof.hex.hillclimb as package
    monkeypatch.setattr(package, "bench", fake, raising=False)
    monkeypatch.setenv("WOOF_HEX_HILLCLIMB_NO_LEASE", "1")
    return state


def test_default_first_then_moves_and_no_repeats(bench, tmp_path):
    climb = C.Climb(tmp_path / "climb", budget_card_hours=10)
    first = climb.propose()
    assert first.recipe_id == R.default().recipe_id
    climb.run(first, "dev", lease=False)
    second = climb.propose()
    assert second.recipe_id != first.recipe_id and len(second.options) == 1
    bench["score"]["next"] = 0.5
    climb.run(second, "dev", lease=False)
    assert climb.incumbent()["recipe_id"] == second.recipe_id
    assert climb.scored()[-1]["improves"] is True
    third = climb.propose()
    assert third.recipe_id not in {first.recipe_id, second.recipe_id}


def test_test_cases_are_refused(bench, tmp_path):
    climb = C.Climb(tmp_path / "climb")
    with pytest.raises(C.ClimbError, match="test"):
        climb.run(R.default(), "c-2025060100", lease=False)
    with pytest.raises(C.ClimbError, match="test"):
        climb.run(R.default(), "test", lease=False)


def test_budget_and_stop_rule(bench, tmp_path):
    climb = C.Climb(tmp_path / "climb", budget_card_hours=1.0)
    climb.log("run", recipe_id="r-x", card_seconds=3700.0, seconds_per_case=1200.0)
    assert "budget" in climb.stop_reason()
    with pytest.raises(C.ClimbError, match="stopped"):
        climb.run(R.default(), "dev", lease=False)
    climb2 = C.Climb(tmp_path / "climb2", budget_card_hours=100, patience=2)
    climb2.log("score", recipe_id="a", composite=1.0, receipt="")
    climb2.log("score", recipe_id="b", composite=0.9, receipt="", improves=False)
    assert climb2.stop_reason() is None
    climb2.log("score", recipe_id="c", composite=0.9, receipt="", improves=False)
    assert "stop rule" in climb2.stop_reason()


def test_gradient_step_is_proposed_from_a_grad_event(bench, tmp_path):
    climb = C.Climb(tmp_path / "climb", budget_card_hours=10)
    base = climb.propose()
    climb.run(base, "dev", lease=False)
    climb.log("grad", grad_id="g-1", recipe_id=base.recipe_id, step={"theta": -0.02, "qv": 0.01})
    proposed = climb.propose()
    assert proposed.options == {"mult.theta": 0.98, "mult.qv": 1.01}


def test_paired_bootstrap_range():
    new = {"composite": 1.0, "per_case": {"a": 1.0, "b": 1.1, "c": 0.9}}
    old = {"composite": 0.8, "per_case": {"a": 0.8, "b": 0.85, "c": 0.75}}
    delta = C.paired_delta(new, old, resamples=500, seed=1)
    assert delta["ci90"][0] > 0 and delta["n_cases"] == 3
    assert C.paired_delta(new, {"composite": 0.8, "per_case": {"a": 0.8}})["ci90"] is None


def test_component_pick_and_level_metric():
    scores = {"components": [{"metric": "bias", "var": "t850", "region": "nh", "lead_h": 72, "value": -0.3,
                              "key": "f|gfs|t850|nh|72|bias"},
                             {"metric": "bias", "var": "t2m", "region": "globe", "lead_h": 24, "value": 0.9,
                              "key": "f|gfs|t2m|globe|24|bias"},
                             {"metric": "bias", "var": "t2m", "region": "globe", "lead_h": "all", "value": 5.0,
                              "key": "f|gfs|t2m|globe|all|bias"},
                             {"metric": "bias", "var": "z500", "region": "nh", "lead_h": 120, "value": 40.0,
                              "key": "f|gfs|z500|nh|120|bias"}]}
    assert C.pick_component(scores, None)["key"] == "f|gfs|t2m|globe|24|bias"
    assert C.pick_component(scores, "f|gfs|t850|nh|72|bias")["value"] == -0.3
    assert C.component_target({"var": "t850"}) == ("theta", 850)
    assert C.component_target({"var": "t2m"}) == ("theta", "surface")
    assert C.component_target({"var": "mslp"}) == ("ps", None)
    assert C.component_target({"var": "z500"}) == (None, None)
    with pytest.raises(C.ClimbError):
        C.pick_component(scores, "nope")


def test_grad_from_a_param_grad_folder_made_elsewhere(bench, tmp_path):
    climb = C.Climb(tmp_path / "climb", budget_card_hours=10)
    base = climb.propose()
    climb.run(base, "dev", lease=False)
    out = tmp_path / "pg60"
    out.mkdir()
    (out / "receipt.json").write_text(json.dumps({
        "metric": {"name": "theta", "region": "box 20,90,-180,180", "levels": "6-9", "J": 280.0},
        "params": {"gradient": {"theta": 2.0e-3, "qv": -1.0e-3}, "not_offered": {"u": {"value": 0.0, "why": "x"}}},
        "check": {"verdict": "AGREES TO FIRST ORDER"}, "exit": 0}))
    event = climb.grad(case="c-2025010100", component="f|gfs-analysis|t850|nh|72|bias", from_dir=out,
                       mesh="x1.163842", steps=2, card_seconds=1800.0)
    assert event["imported_from"] == str(out) and not event["coarse"]
    scale = 72 * 3600 / (2 * 360.0)
    assert event["lead_over_window"] == pytest.approx(scale)
    # the bias (+0.8 K) is removed along the gradient: theta's multiplier goes down, qv's up, each capped at 0.05
    assert event["step"]["theta"] < 0 < event["step"]["qv"]
    assert max(abs(v) for v in event["step"].values()) <= 0.05
    assert climb.spent_card_hours() == pytest.approx(0.5, abs=0.01)


def test_score_folders_made_elsewhere_are_kept_and_counted(bench, tmp_path):
    climb = C.Climb(tmp_path / "climb", budget_card_hours=10)
    base = R.default()
    climb.save_recipe(base)
    dirs = {}
    for case in ("c-2025010100", "c-2025010500"):
        (tmp_path / "elsewhere" / case).mkdir(parents=True)
        dirs[case] = str(tmp_path / "elsewhere" / case)
    event = climb.score(base.recipe_id, run_dirs=dirs, card_seconds=1200.0, imported=True)
    assert event["composite"] == 0.0
    assert all((tmp_path / "elsewhere" / c).is_dir() for c in dirs)
    assert climb.spent_card_hours() == pytest.approx(1200.0 / 3600)
    with pytest.raises(C.ClimbError, match="test"):
        climb.score(base.recipe_id, run_dirs={"c-2025060100": str(tmp_path)}, imported=True)


def test_line_search_after_the_gradient_step(bench, tmp_path):
    climb = C.Climb(tmp_path / "climb", budget_card_hours=10)
    base = climb.propose()
    climb.run(base, "dev", lease=False)
    climb.log("grad", grad_id="g-1", recipe_id=base.recipe_id, step={"theta": -0.02})
    step = climb.propose()
    bench["score"]["next"] = 0.3
    climb.run(step, "dev", lease=False)
    assert climb.scored()[-1]["improves"] is True
    assert climb.propose().options == {"mult.theta": 0.96}       # it helped: twice the step
    climb2 = C.Climb(tmp_path / "climb2", budget_card_hours=10)
    bench["score"]["next"] = 0.0
    b2 = climb2.propose()
    climb2.run(b2, "dev", lease=False)
    climb2.log("grad", grad_id="g-2", recipe_id=b2.recipe_id, step={"theta": -0.02})
    bench["score"]["next"] = -0.3
    climb2.run(climb2.propose(), "dev", lease=False)
    assert climb2.propose().options == {"mult.theta": 0.99}      # it did not: half the step


def test_pending_score_until_references_then_rescore(bench, tmp_path, monkeypatch):
    import woof.hex.hillclimb as package

    fake = package.bench
    real = fake.score_runs
    monkeypatch.setattr(fake, "score_runs", lambda run_dirs, root=None, split="dev": {**real(run_dirs),
                                                                                      "composite": None})
    climb = C.Climb(tmp_path / "climb", budget_card_hours=10)
    base = climb.propose()
    dirs = {"c-2025010100": str(tmp_path / "x1"), "c-2025010500": str(tmp_path / "x2")}
    for d in dirs.values():
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    event = climb.score(base.recipe_id, run_dirs=dirs, imported=True)
    assert event["composite"] is None and "pending" in event and climb.scored() == []
    monkeypatch.setattr(fake, "score_runs", real)
    again = climb.rescore(base.recipe_id)
    assert again["composite"] == 0.0 and len(climb.scored()) == 1
    assert len([e for e in climb.events("run")]) == 1      # rescoring logs no second run


def test_native_window_gate_follows_the_doors_price(monkeypatch):
    monkeypatch.setattr(C, "_card_mib", lambda free=False: 97_312)
    monkeypatch.setattr(C, "_host_mib", lambda: 63_000)
    from woof.hex.ad import gfs_v17_door as G
    if hasattr(G, "tape_card_share_mib"):
        from woof.hex import ad_doors as A
        monkeypatch.setattr(A, "host_available_mib", lambda *a, **k: 63_000)
        assert C.native_window_fits(1) is (63_000 >= G.host_need_mib(163_842, 491_520, 55, 1,
                                           tape_card_mib=G.tape_card_share_mib(97_312), door="param-grad"))
    else:   # a build before the door's own price: the recorded prices, 62,042 MiB at 1 step, 71,317 at 2
        assert C.native_window_fits(1) is True
        assert C.native_window_fits(2) is False
    monkeypatch.setattr(C, "_card_mib", lambda free=False: 30_000)
    assert C.native_window_fits(1) is False


@pytest.mark.parametrize("word", ["AGREES TO FIRST ORDER", "RIGHT DERIVATIVE, THE FORWARD BENDS"])
def test_interrupted_import_uses_only_the_checked_direction(bench, tmp_path, word):
    climb = C.Climb(tmp_path / "climb", budget_card_hours=10)
    climb.run(climb.propose(), "dev", lease=False)
    folder = tmp_path / "source"
    folder.mkdir()
    doc = {"exit": 143, "params": {"gradient": {"qv": -0.001, "qc": -.003, "qi": 0.002}},
           "window": {"case": "c-2025010100", "steps": 1, "mesh": "x1.163842"},
           "check": {"alone": {"qv": f"{word}: measured", "qc": "NOT JUDGEABLE: changes"}}}
    (folder / "receipt.json").write_text(json.dumps(doc))
    opts = dict(case="c-2025010100", from_dir=folder, mesh="x1.163842")
    with pytest.raises(C.ClimbError, match="imported steps"):
        climb.grad(**opts, steps=2)
    event = climb.grad(**opts, steps=1)
    assert event["not_offered"] == ["qc", "qi"]
    assert event["dJ_dalpha"] == {"qv": -.001}
    assert set(climb.propose().options) == {"mult.qv"}
    assert not (folder / "grad.json").exists()


def test_a_start_and_a_gradient_run_a_program_this_installation_has(tmp_path, monkeypatch):
    """The commands a climb starts begin with this interpreter; "woof hex" is two words, not a program."""
    started = []
    monkeypatch.setenv("WOOF_HEX_HILLCLIMB_NO_LEASE", "1")
    monkeypatch.setattr(C, "_bench", lambda: type("B", (), {"case_cycle": staticmethod(lambda case: "2025-01-01T00")}))
    monkeypatch.setattr(C.subprocess, "run", lambda command, **_: (
        started.append(command), type("P", (), {"returncode": 1})())[1])
    with pytest.raises(C.ClimbError, match="exited 1"):
        C.Climb(tmp_path / "climb")._grad_start("c-1", "global-120km")
    assert started[0][:4] == [sys.executable, "-m", "woof.hex.cli", "global"]
    source = Path(C.__file__).read_text(encoding="utf-8")
    assert source.count("command = [*HEX_DOOR, ") == 2 and 'command = ["woof' not in source


def test_the_gradient_s_mesh_is_one_whose_window_was_run(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a 96 GB card took 60 km, where no param-grad had finished its check."""
    from woof.hex.ad import gfs_v17_door as G
    monkeypatch.setattr(G, "WINDOWS_RUN", (G.WindowRun("param-grad", 40_962, ("ps",), 1.0, 2048, 30_000, "5 steps at 120 km"),))
    for free, steps, metric, mesh in ((97_000, 2, "theta", "x1.40962"), (97_000, 2, "ps", "x1.40962"), (31_900, 5, "ps", "x1.40962"),
                                      (8_000, 2, "ps", "x1.40962")):
        monkeypatch.setattr(C, "_card_mib", lambda free=True, mib=free: mib)
        assert C.grad_mesh(steps, metric) == mesh, (free, steps, metric)
    from woof.hex.global_door import load_table
    assert {row for row, _dt, _mib in C.GRAD_MESH.values()} <= {r["id"] for r in load_table()["rows"]}       # its start can be made


def _receipt(folder, name, values):
    path = folder / f"{name}.json"
    composite = sum(values.values()) / len(values)
    path.write_text(json.dumps({"scores": {"composite": composite, "per_case": {
        case: {"composite": {"value": value}} for case, value in values.items()}}}), encoding="utf-8")
    return {"recipe_id": name, "composite": composite, "receipt": str(path), "cases": sorted(values)}


def test_recipes_scored_on_different_cases_are_compared_on_the_common_ones(tmp_path):
    # Case scores of the bench default on five dev cases, and a recipe that is 0.02 worse on every case it ran.
    default = {"c-2025090700": -0.060, "c-2025060600": -0.066, "c-2025111500": -0.081, "c-2025010600": -0.290,
               "c-2025022400": -0.330}
    easy = {case: default[case] - 0.02 for case in list(default)[:3]}
    climb = C.Climb(tmp_path / "climb")
    wide, narrow = _receipt(tmp_path, "r-default", default), _receipt(tmp_path, "r-worse", easy)
    read = lambda event: json.loads(open(event["receipt"], encoding="utf-8").read())["scores"]
    delta = C.paired_delta(read(narrow), read(wide), resamples=200)
    assert narrow["composite"] > wide["composite"]        # the easy cases alone look better
    assert delta["mean"] == pytest.approx(-0.02) and delta["mean"] == pytest.approx(delta["paired_mean"])
    assert "3 cases both scored" in delta["scope"]
    climb.log("score", **wide)
    climb.log("score", **narrow)
    assert climb.incumbent()["recipe_id"] == "r-default"
    climb.log("score", **_receipt(tmp_path, "r-better", {case: default[case] + 0.01 for case in list(default)[3:]}))
    assert climb.incumbent()["recipe_id"] == "r-better"   # better on both cases it shares with the default
    other = C.paired_delta({"composite": 0.1, "per_case": {"x": 0.1}}, {"composite": 0.0, "per_case": {"y": 0.0}})
    assert other["mean"] is None and other["ci90"] is None


def test_a_recipe_that_won_on_few_cases_is_not_the_measure_for_the_next(tmp_path):
    """The default ran 5 cases, X only the hard ones and a little better; Y beat X there and was worse everywhere else."""
    default = {"c-1": -0.060, "c-2": -0.066, "c-3": -0.081, "c-4": -0.290, "c-5": -0.330}
    climb = C.Climb(tmp_path / "climb")
    climb.log("score", **_receipt(tmp_path, "r-default", default))
    climb.log("score", **_receipt(tmp_path, "r-x", {c: default[c] + .005 for c in ("c-4", "c-5")}))
    assert climb.incumbent()["recipe_id"] == "r-x"
    climb.log("score", **_receipt(tmp_path, "r-y", {c: v + (.008 if c in ("c-4", "c-5") else -.03) for c, v in default.items()}))
    assert climb.incumbent()["recipe_id"] == "r-x"            # Y is worse than the default on the same five cases
