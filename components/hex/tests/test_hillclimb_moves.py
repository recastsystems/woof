# SPDX-License-Identifier: Apache-2.0
"""A finite option slope and a joint effect must isolate the stated changes."""

import pytest

from woof.hex.hillclimb import bench, moves, tools, trials

BASE = bench.load_recipe("default")
A = BASE.with_options({"mult.qv": 1.05})
B = BASE.with_options({"mult.qc": 1.05})
AB = A.with_options(B.options)


def test_combine_retains_reversions_and_refuses_overlaps():
    assert moves.combine(BASE, [A, B]).recipe_id == AB.recipe_id
    assert moves.combine(AB, [B, A]).recipe_id == BASE.recipe_id
    with pytest.raises(ValueError, match="mult.qv changed in both"):
        moves.combine(BASE, [A, AB])


def test_bracket_checks_range_and_writes_canonical_files(tmp_path):
    args = {"action": "bracket", "inputs": ["default"], "option": "mult.qv", "step": .05, "out": str(tmp_path)}
    result = tools.call("moves", args)["structuredContent"]["recipes"]
    assert [bench.load_recipe(row["path"]).options["mult.qv"] for row in result] == [.95, 1.05]
    assert result[1]["recipe_id"] == A.recipe_id
    assert tools.call("moves", dict(args, step=.501))["isError"]
    with pytest.raises(ValueError, match="settable float"):
        moves.bracket(BASE, "forecast.dt", 1)


def test_interaction_and_slope_are_paired(monkeypatch):
    import numpy as np

    def arm(recipe, score):
        return {c: {"recipe": recipe.canonical_doc(), "platform": {}, "truth": c, "init": c, "stats": score}
                for c in ("c-2025010600", "c-2025062412")}

    def linear(stats, weights):
        return {"one": np.average(list(stats.values()), weights=weights[0]) * np.ones(len(weights))}

    monkeypatch.setattr(trials, "contributions", linear)
    base, a, b, joint = arm(BASE, .1), arm(A, .2), arm(B, .3), arm(AB, .35)
    x = moves.response([base, a, b, joint])
    assert x["composite_delta"] == pytest.approx(-.05)
    assert x["gain_joint"] == pytest.approx(.25)
    assert x["pooled_ci90"] == pytest.approx([-.05, -.05])
    for arms in ([a, base], [base, a]):
        r = moves.response(arms)
        assert r["slope"] == pytest.approx(2.)
        assert r["slope_ci90"] == pytest.approx([2., 2.])
    with pytest.raises(ValueError, match="one changed option"):
        moves.response([base, joint])
    with pytest.raises(ValueError, match="exact combination"):
        moves.response([base, a, b, b])
