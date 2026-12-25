# SPDX-License-Identifier: Apache-2.0
"""The library must reproduce the pooled scorer and refuse stale, conflicting or unmatched rows."""

import json
import math

import pytest

from woof.hex.case_interval import widen
from woof.hex.hillclimb import bench, tools, trials
from woof.hex.hillclimb.bench_common import load_scorer

A, B = "c-2025010600", "c-2025062412"


def stats(error=1.0):
    data = {f"f|gfs-analysis|z500|{band}|{lead}|acc": 0.9 for band in ("nh", "sh") for lead in (72, 120)}
    data.update({f"f|gfs-analysis|{v}|globe|all|mse": 1.0 for v in ("t850", "mslp")})
    data["f|gfs-analysis|t850|globe|all|mse"] = error**2
    data.update({f"o|{fam}|{v}|globe|all|mse": 4.0 for v in ("t", "wind")
                 for fam in ("aircraft", "raob", "surface")})
    data.update({f"r|all|{threshold}|{key}": value for threshold in (1, 5, 20)
                 for key, value in zip("abcd", (5, 2, 1, 40))})
    return data


def row(case, error=1.0):
    recipe = bench.load_recipe("default")
    return {"schema": trials.SCHEMA, "case": case, "recipe": json.loads(recipe.canonical()),
            "recipe_id": recipe.recipe_id, "source_seal": "source", "benchmark": trials.benchmark_key(),
            "platform": {"card": "one"}, "init": "init", "truth": "truth", "reduced": "pack",
            "forecast_seconds": 60, "stats": stats(error)}


def test_pooled_delta_is_not_the_mean_of_case_deltas():
    a, b = {A: row(A), B: row(B)}, {B: row(B, 3), A: row(A, 1)}
    r = trials.pair(a, b)
    ref = load_scorer()["references"]["values"]["t850_rmse"]
    expected = .1 * (1 - math.sqrt(5)) / ref
    assert r["composite_delta"] == pytest.approx(expected)
    assert r["terms"]["t850_rmse"]["contribution"] == pytest.approx(expected)
    # The draws of two cases run from both bad to both good, about the pooled change, at the width two cases need.
    assert r["pooled_ci90"] == pytest.approx(widen(expected, -.2 / ref, 0, 2, 0.90))
    assert trials.pair(a, b, A)["pooled_ci90"] is None
    assert trials.pair(a, b, A)["composite_delta"] == 0
    with pytest.raises(ValueError, match="different case sets"):
        trials.pair(a, {A: b[A]})
    with pytest.raises(ValueError, match="duplicate"):
        trials.pair(a, b, A + "," + A)


@pytest.mark.parametrize("key", ["platform", "truth", "init"])
def test_mismatch(key):
    with pytest.raises(ValueError, match="differs|different"):
        trials.matched({A: row(A)}, {A: {**row(A), key: "changed"}})


def test_repeat_and_conflict(tmp_path):
    r = row(A)
    folder = tmp_path / trials.trial_id(r["recipe_id"], r["platform"])
    assert trials._publish(folder, r) == "added"
    assert trials._publish(folder, r) == "reused"
    with pytest.raises(ValueError, match="conflicting"):
        trials._publish(folder, {**r, "reduced": "conflict"})
    response = tools.call("trials", {"action": "list", "store": str(tmp_path)})
    assert response["structuredContent"]["trials"][0]["cases"] == [A]
    path = folder / (A + ".json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "init": "tamper"}))
    with pytest.raises(ValueError, match="damaged"):
        trials.inventory(tmp_path)


def test_add_rejects_wrong_pack(tmp_path, monkeypatch):
    from woof.hex.hillclimb import bench_truth
    r = row(A)
    recipe = r["recipe_id"]
    info = {"init_sha256": "init", "case": A, "recipe_id": recipe, "reduced_sha256": "bad"}
    (tmp_path / A).mkdir()
    (tmp_path / A / "case-run.json").write_text(json.dumps(info))
    monkeypatch.setattr(trials.compare, "read_dev", lambda p: {
        "per_case": {A: info}, "recipe_id": recipe, "case_ids": [A], "card": {"class": "one"},
        "packages": {k: {"sha256": "tree"} for k in ("hexcore_engine_tree", "gpuwm_tree")}})
    monkeypatch.setattr(bench_truth, "load_pack", lambda p: {})
    with pytest.raises(ValueError, match="reduced pack"):
        trials.add(tmp_path / "library", tmp_path)
    assert not (tmp_path / "library").exists()
