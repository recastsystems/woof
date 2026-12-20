# SPDX-License-Identifier: Apache-2.0
"""The hillclimb benchmark core on the CPU: the case table, the scorer's arithmetic, the bootstrap, the recipe
rules and the receipt seal. No card, no network, no assets.

Each test can fail: the perfect forecast must score perfectly and a shifted one must not; a sealed receipt edited by
one character must fail its seal; a test case asked for outside a submission must be refused.
"""

from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pytest

from woof.hex.hillclimb import bench, bench_common, bench_fields as bf, bench_receipt, bench_rules, bench_score
from woof.hex.hillclimb.bench_truth import rain_days


SCORER = bench_common.load_scorer()
TABLE = bench_common.load_cases()


# ------------------------------------------------------------------------------------------------------- case table

def test_case_table_is_the_frozen_set():
    spread = TABLE["cases"]
    assert len(spread) == 30
    assert sum(c["split"] == "dev" for c in spread) == 20
    assert sum(c["split"] == "test" for c in spread) == 10
    ids = [c["id"] for c in bench_common.all_cases(TABLE)]
    assert len(ids) == len(set(ids))
    months = set()
    for c in spread:
        t = dt.datetime.strptime(c["cycle"], "%Y-%m-%dT%H")
        assert t.hour in (0, 12)
        assert c["id"] == "c-" + t.strftime("%Y%m%d%H")
        months.add(t.month)
    assert months == set(range(1, 13))
    block = TABLE["blocks"][0]
    cyc = [dt.datetime.strptime(x, "%Y-%m-%dT%H") for x in block["cycles"]]
    assert len(cyc) == 20 and all((b - a) == dt.timedelta(hours=12) for a, b in zip(cyc, cyc[1:]))
    assert all(c["split"] == "test" and c["cycle"] in block["cycles"] for c in block["cases"])


def test_test_cases_are_refused_outside_a_submission():
    with pytest.raises(bench_common.BenchError, match="locked test set"):
        bench_common.select_cases("c-2024122712")
    assert [c["id"] for c in bench_common.select_cases("c-2024122712", allow_test=True)] == ["c-2024122712"]
    assert len(bench_common.select_cases("dev")) == 20
    assert set(bench.case_ids("block")) == {c["id"] for c in TABLE["blocks"][0]["cases"]}


def test_rain_days_are_whole_utc_days():
    assert rain_days({"cycle": "2025-01-06T00"}, 120) == [(0, 24), (24, 48), (48, 72), (72, 96), (96, 120)]
    assert rain_days({"cycle": "2025-01-06T12"}, 120) == [(12, 36), (36, 60), (60, 84), (84, 108)]


def test_default_recipe_id_follows_recipe_v1():
    r = bench._DefaultRecipe()
    canon = json.loads(r.canonical())
    assert canon == {"base": "default", "bench": "hex-gfs_v17-60km", "options": {},
                     "schema": "gpuwm-hex-hillclimb-recipe/1", "start": None}
    assert r.recipe_id.startswith("r-") and len(r.recipe_id) == 18


# --------------------------------------------------------------------------------------------------- field arithmetic

def test_log_pressure_interpolation_is_exact_for_a_log_linear_profile():
    p = np.array([100000.0, 85000.0, 70000.0, 50000.0, 30000.0, 10000.0])[:, None] * np.ones((1, 3))
    f = 2.0 * np.log(p) + 1.0
    out, below = bf.interp_log_p(np.log(p), f, np.array([92500.0, 50000.0, 20000.0, 101000.0, 5000.0]))
    assert np.allclose(out[:3], 2.0 * np.log([[92500.0], [50000.0], [20000.0]]) + 1.0)
    assert below[3].all() and np.isnan(out[4]).all()


def test_sea_level_reduction_is_identity_at_sea_level():
    ps = np.full(4, 101000.0)
    assert np.allclose(bf.mslp_reduce(ps, np.zeros(4), np.full(4, 288.0), np.full(4, 10.0)), ps)
    hi = bf.mslp_reduce(np.full(1, 85000.0), np.full(1, 1500.0), np.full(1, 280.0), np.full(1, 1520.0))
    assert 100000.0 < hi[0] < 103000.0


def test_obs_operator_on_a_uniform_stack():
    lev = bf.levels_pa(SCORER)
    n = len(lev)
    stack = {"T": np.full((n, 361, 720), 250.0), "U": np.full((n, 361, 720), 5.0), "V": np.full((n, 361, 720), -2.0),
             "psfc": np.full((361, 720), 95000.0), "zsfc": np.full((361, 720), 100.0),
             "t2m": np.full((361, 720), 280.0), "u10": np.full((361, 720), 1.0), "v10": np.full((361, 720), 2.0)}
    obs = {"raob": {"lat": np.array([10.0, -45.3]), "lon": np.array([359.9, 120.2]),
                    "p_pa": np.array([50000.0, 97000.0])},
           "surface": {"lat": np.array([40.0, 40.0]), "lon": np.array([10.0, 10.0]),
                       "elev_m": np.array([100.0, 900.0])}}
    eq = bf.obs_equivalents(stack, obs, SCORER)
    assert eq["raob"]["t"][0] == pytest.approx(250.0) and eq["raob"]["u"][0] == pytest.approx(5.0)
    assert math.isnan(eq["raob"]["t"][1])            # below the model ground: no equivalent
    assert eq["surface"]["t"][0] == pytest.approx(280.0)
    assert math.isnan(eq["surface"]["t"][1])         # 800 m from the model terrain: left out


def _fake_packs(shift: float = 0.0):
    rng = np.random.Generator(np.random.PCG64(7))
    truth, red = {}, {}
    truth["mask_t850"] = np.ones((121, 240), bool)
    truth["mask_mslp"] = np.ones((121, 240), bool)
    for lead in TABLE["leads_h"]:
        for v in ("z500", "t850", "t500", "mslp", "t2m", "u850", "v850", "u250", "v250"):
            o = rng.normal(size=(121, 240)) * 10 + 500
            truth[f"anl_{lead}_{v}"] = o
            red[f"fc_{lead}_{v}"] = o + shift
            if v in ("z500", "t850", "mslp"):
                truth[f"era5_{lead}_{v}"] = o
                truth[f"clim_{lead}_{v}"] = o + rng.normal(size=(121, 240)) * 5
        for fam in ("raob", "aircraft", "surface"):
            m = 50
            truth[f"obs_{lead}_{fam}_lat"] = rng.uniform(-80, 80, m)
            truth[f"obs_{lead}_{fam}_lon"] = rng.uniform(0, 360, m)
            for k in ("t", "u", "v"):
                o = rng.normal(size=m)
                truth[f"obs_{lead}_{fam}_{k}"] = o
                red[f"eq_{lead}_{fam}_{k}"] = o + shift
    for s, e in rain_days({"cycle": "2025-01-06T00"}, 120):
        g = np.abs(rng.normal(size=(180, 360))) * 10
        truth[f"gpcp_{s}_{e}"] = g
        red[f"rain_{s}_{e}"] = g * (1.0 + shift)
    return red, truth


def test_a_perfect_forecast_scores_perfectly_and_a_shifted_one_does_not():
    case = {"id": "c-2025010600", "cycle": "2025-01-06T00"}
    red, truth = _fake_packs(0.0)
    st = bench_score.case_stats(red, truth, SCORER, TABLE, case)
    assert st["f|gfs-analysis|z500|nh|72|mse"] == 0.0
    assert st["f|gfs-analysis|z500|nh|72|acc"] == pytest.approx(1.0)
    assert st["o|raob|t|globe|all|mse"] == 0.0
    s = bench_score.score({"c-2025010600": st}, SCORER)
    assert s["terms"]["rain_ets"]["value"] == pytest.approx(1.0)
    assert s["terms"]["mslp_rmse"]["value"] == 0.0
    red2, truth2 = _fake_packs(1.5)
    st2 = bench_score.case_stats(red2, truth2, SCORER, TABLE, case)
    assert st2["f|gfs-analysis|t850|globe|all|mse"] == pytest.approx(1.5 ** 2)
    assert st2["o|surface|t|globe|all|bias"] == pytest.approx(1.5)
    assert st2["o|aircraft|wind|globe|all|mse"] == pytest.approx(2 * 1.5 ** 2)


def test_bootstrap_is_repeatable_and_resamples_cases():
    case = {"id": "x", "cycle": "2025-01-06T00"}
    stats = {}
    for i, shift in enumerate((0.5, 1.0, 2.0, 3.0)):
        red, truth = _fake_packs(shift)
        stats[f"c{i}"] = bench_score.case_stats(red, truth, SCORER, TABLE, case)
    a = bench_score.score(stats, SCORER)
    b = bench_score.score(stats, SCORER)
    assert a["terms"] == b["terms"]
    lo, hi = a["terms"]["t850_rmse"]["ci90"]
    assert lo < a["terms"]["t850_rmse"]["value"] < hi
    w = bench_score.bootstrap_weights(4, SCORER)
    assert w.shape == (SCORER["bootstrap"]["draws"], 4) and (w.sum(axis=1) == 4).all()


def test_composite_is_zero_at_the_reference_and_refused_while_pending():
    red, truth = _fake_packs(1.0)
    noise = np.random.Generator(np.random.PCG64(11))
    for k in red:
        if k.startswith("fc_"):
            red[k] = red[k] + noise.normal(size=red[k].shape) * 3.0   # an imperfect pattern: ACC below 1
    st = {"c": bench_score.case_stats(red, truth, SCORER, TABLE, {"id": "c", "cycle": "2025-01-06T00"})}
    unfrozen = json.loads(json.dumps(SCORER))
    unfrozen["references"] = {"status": "pending", "values": {}}
    pending = bench_score.score(st, unfrozen)
    assert pending["composite"] is None and "pending" in pending["composite_note"]
    shipped = bench_score.score(st, SCORER)          # the shipped scorer has its references frozen
    assert SCORER["references"]["status"] == "frozen" and shipped["composite"] is not None
    frozen = json.loads(json.dumps(SCORER))
    refs = {}
    for name, t in pending["terms"].items():
        if "value" in t:
            refs[name] = t["value"]
        else:
            refs[name] = {k[len("value_"):]: v for k, v in t.items() if k.startswith("value_")}
    frozen["references"] = {"status": "frozen", "values": refs}
    s = bench_score.score(st, frozen)
    assert s["composite"] == pytest.approx(0.0, abs=1e-9)
    assert s["per_case"]["c"]["composite"]["value"] == pytest.approx(0.0, abs=1e-9)


# -------------------------------------------------------------------------------------------- recipe rules, receipts

class _R:
    def __init__(self, options=None, track="model", start=None, edits=None):
        self.options = options or {}
        self.track = track
        self.start = start
        self.edits = edits
        self.start_source = (start or {}).get("source", "gfs")
        self.correction = (start or {}).get("correction")


def test_the_recipe_rules_refuse_by_name():
    cat = {"mult.theta": {"class": "physics"}, "forecast.dt": {"class": "numerics"},
           "forecast.iau_file": {"class": "data-in"}, "forecast.lbc_dir": {"class": "io"}}
    assert bench_rules.check(_R(), cat) == []
    assert bench_rules.check(_R({"mult.theta": 1.02, "forecast.dt": 300}), cat) == []
    assert any("not in the engine's option table" in r for r in bench_rules.check(_R({"forecast.bogus": 1}), cat))
    assert any("data-in" in r for r in bench_rules.check(_R({"forecast.iau_file": "x"}), cat))
    assert any("names data" in r for r in bench_rules.check(_R({"forecast.lbc_dir": "d"}), cat))
    cat["forecast.label"] = {"class": "io"}
    assert any("file or URL" in r for r in bench_rules.check(_R({"forecast.label": "https://x/y.nc"}), cat))
    assert any("model track" in r for r in bench_rules.check(_R(edits=[{"kind": "thermal"}]), cat))
    late = _R(track="start", start={"source": "gfs"}, edits=[{"kind": "thermal", "at_h": 6}])
    assert any("after the start" in r for r in bench_rules.check(late, cat))
    assert any("no open archive" in r for r in bench_rules.check(_R(track="start", start={"source": "icon"}), cat))


def test_receipt_seal_shows_any_edit():
    r = bench_receipt.seal({"schema": bench_receipt.SCHEMA, "scores": {"composite": 0.1}, "case_ids": ["a"]})
    assert bench_receipt.check_seal(r)
    r2 = json.loads(json.dumps(r))
    r2["scores"]["composite"] = 0.2
    assert not bench_receipt.check_seal(r2)


def test_tolerance_from_several_receipts_on_two_card_classes(tmp_path):
    def rec(name, cls, per_case):
        r = bench_receipt.seal({"schema": bench_receipt.SCHEMA, "recipe_id": "r-x", "card": {"class": cls},
                                "scores": {"per_case": {c: {"z500_acc_d3": {"value": v}} for c, v in
                                                        per_case.items()}}})
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(r))
        return p

    a1 = rec("a1", "A", {"c1": 0.9, "c2": 0.9})
    a2 = rec("a2", "A", {"c3": 0.9, "c4": 0.9})
    b = rec("b", "B", {"c1": 0.9001, "c2": 0.9001, "c3": 0.9001, "c4": 0.901})
    t = bench.measure_tolerance([a1, a2, b])
    assert t["cases"] == ["c1", "c2", "c3", "c4"]
    assert t["max_abs_diff"]["z500_acc_d3"]["value"] == pytest.approx(0.001)
    assert t["terms"]["z500_acc_d3"]["value"] == pytest.approx(0.003)
    # the outlier case is the one the limit from the other three would not have covered
    assert [c for c, m in t["leave_one_out"].items() if m] == ["c4"]
    assert t["leave_one_out_covered"] == 3
    with pytest.raises(bench_common.BenchError):
        bench.measure_tolerance([a1, a2])
    clash = rec("a3", "A", {"c1": 0.8})
    with pytest.raises(bench_common.BenchError):
        bench.measure_tolerance([a1, clash, b])


def test_cross_card_verdict_is_the_composite_and_terms_only_warn():
    tol = {"composite": {"value": 0.02}, "z500_acc_d3": {"value": 0.0003}}

    def sc(comp, cases):
        return {"composite": comp, "per_case": {c: {"composite": {"value": v}, "z500_acc_d3": {"value": a}}
                                                for c, (v, a) in cases.items()}}

    ref = sc(-0.18, {"c1": (-0.2, 0.97), "c2": (-0.16, 0.95)})
    # one term of c1 beyond its own limit, every composite within: PASS, with the term as a sized warning
    j = bench.judge_scores(ref, sc(-0.181, {"c1": (-0.201, 0.9705), "c2": (-0.161, 0.95)}), ["c1", "c2"], tol, True)
    assert j["verdict"] == "PASS" and j["composite"]["within_tolerance"]
    assert j["cases"]["c1"]["verdict"] == "PASS" and not j["cases"]["c1"]["terms_within_tolerance"]
    assert j["cases"]["c1"]["warnings"] == [{"term": "z500_acc_d3.value", "delta": 0.0005, "limit": 0.0003,
                                             "times_limit": 1.67}]
    assert j["warnings"] == 1
    # a case composite beyond the limit fails the case and the receipt
    j = bench.judge_scores(ref, sc(-0.181, {"c1": (-0.201, 0.97), "c2": (-0.19, 0.95)}), ["c1", "c2"], tol, True)
    assert j["cases"]["c2"]["verdict"] == "FAIL" and j["verdict"] == "FAIL"
    # the receipt composite (the thing ranked) beyond the limit fails even with every case within
    j = bench.judge_scores(ref, sc(-0.21, {"c1": (-0.201, 0.97), "c2": (-0.161, 0.95)}), ["c1", "c2"], tol, True)
    assert all(c["verdict"] == "PASS" for c in j["cases"].values())
    assert not j["composite"]["within_tolerance"] and j["verdict"] == "FAIL"
    # a subset of the receipt's cases compares the mean of their composites
    j = bench.judge_scores(ref, sc(-0.5, {"c1": (-0.201, 0.97)}), ["c1"], tol, False)
    assert j["composite"]["receipt"] == pytest.approx(-0.2) and j["composite"]["delta"] == pytest.approx(-0.001)
    assert j["verdict"] == "PASS"
    # with no measured composite limit there is no verdict to give
    j = bench.judge_scores(ref, ref, ["c1", "c2"], {}, True)
    assert j["cases"]["c1"]["verdict"] == "NO-TOLERANCE" and j["verdict"] == "FAIL"


def test_gross_check_drops_a_mirrored_wind_and_keeps_good_reports():
    from woof.hex.hillclimb.bench_truth import obs_gross_check

    n = len(bf.levels_pa(SCORER))
    stack = {"T": np.full((n, 361, 720), 220.0), "U": np.full((n, 361, 720), 20.0), "V": np.full((n, 361, 720), 40.0),
             "psfc": np.full((361, 720), 100000.0), "zsfc": np.zeros((361, 720)),
             "t2m": np.full((361, 720), 290.0), "u10": np.zeros((361, 720)), "v10": np.zeros((361, 720))}
    obs = {"aircraft": {"lat": np.array([-5.0, -5.0, 10.0]), "lon": np.array([215.0, 215.0, 30.0]),
                        "p_pa": np.array([21000.0, 21000.0, 25000.0]), "t": np.array([221.0, 240.0, 219.0]),
                        "u": np.array([21.0, 20.0, np.nan]), "v": np.array([38.0, -40.0, np.nan])}}
    qc = obs_gross_check(obs, stack, SCORER)["aircraft"]
    assert qc["qct"].tolist() == [True, False, True]
    assert qc["qcw"].tolist() == [True, False, False]


def test_replay_keeps_producer_and_never_extends_across_builds(tmp_path, monkeypatch):
    from woof.hex.hillclimb import bench_run
    first, second = bench.case_ids("dev")[:2]
    old = {"hexcore_engine_tree": {"sha256": "a"*64}}
    new = {"hexcore_engine_tree": {"sha256": "b"*64}}
    bench_common.write_json(tmp_path / "packages.json", old)
    monkeypatch.setattr(bench_receipt, "packages", lambda: new)
    monkeypatch.setattr(bench, "_resumable", lambda d, *_: d.name == first)
    monkeypatch.setattr(bench_run, "run_case", lambda *a, **k: pytest.fail("unexpected GPU request"))
    bench.run_cases("default", first, tmp_path)
    assert bench._producing_packages([tmp_path / first]) == old
    with pytest.raises(bench_common.BenchError, match="different or unknown"):
        bench.run_cases("default", first + "," + second, tmp_path)
    assert json.loads((tmp_path / "run.json").read_text())["cases"] == [first]
    assert bench._producing_packages([tmp_path / first]) == old
    other = tmp_path / "imported"
    assert "unknown" in bench._producing_packages([other / second])["forecast_build"]
    with pytest.raises(bench_common.BenchError, match="partly unknown"):
        bench._producing_packages([tmp_path / first, other / second])
    bench_common.write_json(other / "packages.json", new)
    with pytest.raises(bench_common.BenchError, match="different"):
        bench._producing_packages([tmp_path / first, other / second])


def test_record_build_even_if_first_case_interrupts(tmp_path, monkeypatch):
    from woof.hex.hillclimb import bench_run
    origin = {"hexcore_engine_tree": {"sha256": "a"*64}}
    monkeypatch.setattr(bench_receipt, "packages", lambda: origin)
    def interrupt(*args, **kwargs):
        assert json.loads((tmp_path / "packages.json").read_text()) == origin
        raise RuntimeError("synthetic interruption")
    monkeypatch.setattr(bench_run, "run_case", interrupt)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        bench.run_cases("default", bench.case_ids("dev")[0], tmp_path)
