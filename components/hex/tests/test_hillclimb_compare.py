# SPDX-License-Identifier: Apache-2.0
"""Known changes and refusal paths for dev comparisons and the bias report."""

import json
from types import SimpleNamespace

import pytest

from woof.hex.hillclimb import bench, bench_receipt, compare, tools
from woof.hex.hillclimb import investigate_plan, investigate_report, investigate_steps
from woof.hex.hillclimb.bench_common import cases_table_sha256, load_scorer

IDS = ("c-2025010600", "c-2025062412")


def receipt(path, gain=0.0, ids=IDS, **override):
    s = load_scorer()
    recipe = bench.load_recipe("default")
    scores = {"cases": list(ids), "scorer": s["version"], "composite": gain,
              "per_case": {c: {"composite": {"value": gain}} for c in ids},
              "terms": {k: {"weight": v["weight"], "skill": gain} for k, v in s["terms"].items()},
              "components": [{"var": "t850", "region": "nh", "lead_h": 72, "truth": "era5",
                              "metric": "bias", "n_cases": len(ids), "value": -gain}]}
    r = bench_receipt.build(recipe=json.loads(recipe.canonical()), recipe_id=recipe.recipe_id,
                            bench=bench.BENCH_ID, cases_sha256=cases_table_sha256(), split="dev",
                            case_ids=list(ids), manifest_sha256=bench.manifest_sha256(),
                            per_case={c: {"truth_content_sha256": c, "init_sha256": c} for c in ids},
                            scores=scores, recipe_rules={"passed": True}, card_info={"class": "same"},
                            packages_used={t: {"sha256": "same"} for t in ("hexcore_engine_tree", "gpuwm_tree")})
    path.write_text(json.dumps(bench_receipt.seal({**r, **override})))
    return path


def test_terms_case_noise_and_matching_filters(tmp_path):
    a = receipt(tmp_path / "base")
    b = receipt(tmp_path / "move", 0.1, tuple(reversed(IDS)))
    result = tools.call("compare", {"base": str(a), "trial": str(b), "select": {"lead_h": 72}})["structuredContent"]
    assert result["terms"]["z500_acc_d5"]["contribution"] == pytest.approx(.015)
    assert result["rounding_residual"] == 0 and result["mean_case_ci90"] == [.1, .1]
    assert result["sign_test"]["two_sided_p"] == .5 and not result["warnings"]
    assert result["components"][0]["delta"] == -.1
    assert compare.sign_test([0, 0])["two_sided_p"] is None
    with pytest.raises(ValueError, match="no matched"):
        compare.compare(a, b, select={"region": "sh"})


def test_one_pair_cannot_estimate_spread(tmp_path):
    a = receipt(tmp_path / "base", ids=IDS[:1])
    b = receipt(tmp_path / "trial", .01, IDS[:1], packages={})
    r = compare.compare(a, b)
    assert r["mean_case_ci90"] is None
    assert any("engine" in w for w in r["warnings"])
    assert any("spread" in w for w in r["warnings"])


def test_bad_pairs_never_get_a_score(tmp_path):
    a, b = receipt(tmp_path / "a"), tmp_path / "b"
    with pytest.raises(ValueError, match="different dev cases"):
        compare.compare(a, receipt(b, ids=IDS[:1]))
    for key, val in (("final", True), ("split", "test"), ("scorer_version", "alien"),
                     ("input_manifest_sha256", None), ("recipe_id", "wrong")):
        with pytest.raises(ValueError):
            compare.compare(a, receipt(b, **{key: val}))
    doc = json.loads(a.read_text())
    doc["scores"]["composite"] = 1
    b.write_text(json.dumps(doc))
    assert tools.call("compare", {"base": str(a), "trial": str(b)})["isError"]
    b.write_text(json.dumps(bench_receipt.seal(doc)))
    with pytest.raises(ValueError, match="weighted terms"):
        compare.compare(a, b)
    for key in ("init_sha256", "truth_content_sha256"):
        doc = json.loads(a.read_text())
        doc["per_case"][IDS[0]][key] = "changed"
        b.write_text(json.dumps(bench_receipt.seal(doc)))
        with pytest.raises(ValueError, match="different"):
            compare.compare(a, b)


def test_bias_query_reaches_measure_and_report(tmp_path, monkeypatch):
    question = "Is 850 hPa temperature biased cold over the northern hemisphere?"
    q = investigate_plan.parse_question(question, {"lead_h": 72})
    assert q["measure"]["kind"] == "t850"
    root = tmp_path / "bench"
    monkeypatch.setenv("WOOF_HEX_HILLCLIMB_ROOT", str(root))
    for c in IDS:
        d = root / "control" / c
        d.mkdir(parents=True)
        (d / "reduced.npz").touch()

    def fake(runs, split, select):
        assert sorted(runs) == list(IDS) and split == "dev"
        assert select == {"var": "t850", "region": "nh", "lead_h": [72]}
        return {"components": [{"metric": "bias", "var": "t850", "truth": "era5",
                                "n_cases": 2, "region": "nh", "lead_h": 72,
                                "value": -.2, "ci90": [-.3, -.1]}]}

    monkeypatch.setattr(bench, "score_runs", fake)
    plan = {"question": q, "case": {"mesh": "global-60km", "cycle": "2025-01-06T00", "source": "gfs",
                                    "lead_h": 72, "valid": "2025-01-09T00"},
            "steps": [], "kind": "bias", "template": "bias", "title": "Bias", "why": "ask",
            "test": {"rule": "ci_excludes_zero", "confirm": "check interval"},
            "no_future_data": {"inputs": []}, "quote": {"words": "cpu"}}
    ctx = SimpleNamespace(plan=plan, qdir=tmp_path, results={"_spent": 1}, commands=[])
    ctx.results["bench_score"] = investigate_steps.step_bench_score(ctx, {})
    report = investigate_report.build_report(ctx)
    assert report["result"]["outcome"] == "confirmed"
    assert "| t850 | nh | 72 | era5 |" in (tmp_path / "report.md").read_text()
    ctx.results["bench_score"]["result"]["components"][0]["n_cases"] = 1
    assert investigate_report.build_report(ctx)["result"]["outcome"] == "not-judged"
    q["measure"]["kind"] = "not-a-field"
    with pytest.raises(investigate_steps.StepError, match="signed bias"):
        investigate_steps.step_bench_score(ctx, {})
