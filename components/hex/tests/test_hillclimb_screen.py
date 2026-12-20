# SPDX-License-Identifier: Apache-2.0
"""A prefix cannot see pooled or future values. Check ranking and held-out cases independently."""

import pytest

from woof.hex.hillclimb import screen, tools
from woof.hex.hillclimb.bench_common import load_scorer

A, B = "c-2025010600", "c-2025062412"


def partial():
    s = {}
    for lead, n in ((12, 1), (24, 3), (36, 1)):
        for var in ("mslp", "t850"):
            s[f"f|gfs-analysis|{var}|globe|{lead}|mse"] = lead
        for fam in ("raob", "aircraft", "surface"):
            for var in ("t", "wind"):
                prefix = f"o|{fam}|{var}|globe|{lead}"
                s[prefix + "|n"] = n
                s[prefix + "|mse"] = lead
    for v in "abcd":
        for t in (1, 5, 20):
            s[f"r|0_24|{t}|{v}"] = 5
            s[f"r|12_36|{t}|{v}"] = 7
    return s


def test_prefix_weights_and_mixed_cycle_rain():
    rules = screen.prefix_scorer([A, B], 24)
    assert "rain_ets" not in rules["terms"] and "z500_acc_d3" not in rules["terms"]
    assert "rain_ets" in screen.prefix_scorer([A], 24)["terms"]
    s = partial()
    before = screen.proxy({A: s, B: s}, 24)
    s.update({"o|raob|t|globe|all|mse": 1e8, "f|gfs-analysis|mslp|globe|36|mse": 1e8,
              "f|gfs-analysis|z500|nh|120|acc": -10, "r|all|1|a": 10000})
    assert screen.proxy({A: s, B: s}, 24) == before
    kept = screen.prefix_case(s, A, 24, rules)
    assert kept["o|raob|t|globe|all|mse"] == 21
    assert kept["f|gfs-analysis|t850|globe|all|mse"] == 18
    assert screen.prefix_case(s, B, 36, screen.prefix_scorer([B], 36))["r|all|1|a"] == 7
    assert screen.prefix_scorer([A, B], 120)["terms"] == load_scorer()["terms"]
    with pytest.raises(ValueError, match="lead"):
        screen.prefix_scorer([A], 25)


def test_ranking_errors_and_ties():
    r = screen.agreement({"x": -1, "y": 0, "z": 0}, {"x": 3, "y": 2, "z": 1})
    assert (r["concordant"], r["discordant"], r["ties"]) == (0, 2, 1)
    assert r["worst_regret"] == 2
    assert r["screen_leaders"] == ["y", "z"]


def test_other_cases_exclude_the_screen(monkeypatch):
    def row(cid, x):
        return {"stats": x, "truth": cid, "platform": {}, "recipe": {}, "init": "same"}
    trials = {"r-a": {A: row(A, 0), B: row(B, 0)}, "r-b": {A: row(A, 2), B: row(B, -1)}}
    monkeypatch.setattr(screen.trials, "inventory", lambda store: trials)
    monkeypatch.setattr(screen.trials, "composite", lambda s: [sum(s.values()) / len(s)])
    monkeypatch.setattr(screen, "proxy", lambda s, h: (sum(s.values()), []))
    args = {"base": "r-a", "candidates": ["r-b"], "screen_cases": A, "leads": [24]}
    r = tools.call("screen", args)["structuredContent"]
    assert r["other_cases"] == [B]
    assert r["screens"][0]["against_full"]["concordant"] == 1
    assert r["screens"][0]["against_other_cases"]["discordant"] == 1
    assert tools.call("screen", dict(args, candidates=["r-a"]))["isError"]


def test_fast_transfer_requires_exact_matches_and_separates_default_from_model_order():
    from woof.hex.hillclimb import bench, fast_data
    base = bench.load_recipe("default").recipe_id
    rows = {"base": {"recipe_id": base}}
    sources = []
    for i, name in enumerate(("first", "winner"), 1):
        key = str(i)*64
        rows[name] = {"recipe_id": name, "recipe": {"options": {"ml.weights": key}}}
        scores = dict(skill=i, reference="fixed", reference_crps=[[1.]], leads_h=[6], variables=["t"],
                      noise_std=[1.], members=4, noise_seed=42, metric="fair")
        sources.append(dict(recipe_id=name, weights_sha256=key, score=scores,
                            held_out=list(fast_data.VALID), receipt_sha256="0"*64))
    target = dict(base="base", full_delta={"base": 0., "first": -.01, "winner": -.02},
                  other_cases_delta={"base": 0., "first": .01, "winner": .03})
    r = screen.transfer(target, rows, sources)
    assert r["against_full"]["including_default"]["discordant"] == 3
    assert r["against_full"]["between_models"]["discordant"] == 1
    assert r["against_full"]["including_default"]["worst_regret"] == .02
    assert r["against_full"]["sign_reversals"] == ["first", "winner"]
    assert r["against_other_cases"]["including_default"]["concordant"] == 3
    with pytest.raises(ValueError, match="matching fast receipt"):
        screen.transfer(target, rows, [sources[0], {**sources[1], "weights_sha256": "3"*64}])
    sources[1]["score"]["noise_seed"] = 17
    with pytest.raises(ValueError, match="reference CRPS"):
        screen.transfer(target, rows, sources)
