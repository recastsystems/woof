"""The storm-scale roster as one command: the fixes a 2026-12-10 storm-scale run made by hand, each failing before.

- a +/- GEFS pair whose humidity is bounded keeps the pair's mean at the centre's start;
- a pattern-3 pair asks the donor for three patterns;
- --cards and --members-per-card spread roster members over the cards before any card takes a second;
- rows at two starts, or with and without stochastic physics, run as several runs from one command;
- a member from an earlier start counts its totals from the product's start in the pooled products.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import tomllib

import numpy as np
import pytest

from woof.ensemble import roster as R
from woof.ensemble import roster_door as D
from woof.ensemble.roster_anomaly import MemberAnomaly

from tests.test_roster_anomaly import DELTA, LAT, LON, START, _met, _store
from tests.test_roster_door import CONFIG, _donor, _roster


EXPERIMENT = """[experiment]
name = "areaA54"
start_time = 2026-09-18T12:00:00
run_seconds = 194400.0

"""


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "areaA54.toml"
    path.write_text(EXPERIMENT + CONFIG, encoding="utf-8")
    experiment = SimpleNamespace(start_time=datetime(2026, 9, 18, 12), run_seconds=54 * 3600.0,
                                 projection=SimpleNamespace(ref_lat=30.5, ref_lon=-80.5),
                                 domains=[SimpleNamespace(run=SimpleNamespace(nx=518, ny=380, dx=3000.0, dy=3000.0))])
    import woof.experiment
    monkeypatch.setattr(woof.experiment, "load_experiment", lambda _path: experiment)
    return path


# -- (1) the pair's humidity -------------------------------------------------------------------------------------

def _pair(tmp_path, delta, bound):
    donor = _store(tmp_path / f"donor-{bound}", delta)
    return tuple(MemberAnomaly(R.write_member_anomaly(donor, "p02", sign, 1.0, tmp_path / f"{bound}{sign}" / "a.json",
                                                      moisture_bound=bound)) for sign in (1, -1))


def _near_saturation():
    level = 4                                  # 250 hPa, ice saturation about 2.5e-5 kg/kg at 213 K
    met = _met()
    met.fields["TT"][level] = 213.0
    met.fields["SPFH"][level] = 2.0e-5
    met.fields["SPFH"][level, :3] = 2.4e-5     # three rows just under saturation: the plus member overshoots
    met.fields["SPFH"][level, -2:] = 2.0e-6    # two rows almost dry: the minus member undershoots zero
    return met, level


def _apply_pair(tmp_path, met, delta, bound):
    plus, minus = _pair(tmp_path, delta, bound)
    a, b = (member.apply(met, LAT, LON, start_time=START) for member in (plus, minus))
    mean = (a.fields["SPFH"].astype(np.float64) + b.fields["SPFH"].astype(np.float64)) / 2
    return plus, minus, a, b, mean - met.fields["SPFH"].astype(np.float64)


def test_a_bounded_pair_keeps_its_mean_at_the_centre_where_humidity_clips(tmp_path):
    met, level = _near_saturation()
    still = {**DELTA, "TT": 0.0, "SPFH": 5e-6}     # humidity alone moves: the pair's room is exact
    plus, minus, a, b, off = _apply_pair(tmp_path / "pair", met, still, "pair")
    assert np.max(np.abs(off)) < 1e-11
    for out in (a, b):
        q = out.fields["SPFH"][level].astype(np.float64)
        saturation = R.saturation_q(np.asarray(out.fields["TT"][level], np.float64), 250e2)
        assert q.min() >= 0.0 and bool(np.all(q <= saturation * (1 + 1e-6)))
    row = plus.receipt["times"][-1]
    assert row["moisture_bound"] == "pair" and "averages to the centre" in row["moisture_rule"]
    assert row["moisture_detail"][0]["levels"][level]["bounded"] > 0
    # Each member clipped alone (an older declaration) leaves the pair's mean off the centre at those points.
    *_, off = _apply_pair(tmp_path / "clip", met, still, None)
    assert np.max(np.abs(off)) > 1e-7


def test_where_a_member_cools_below_the_centres_humidity_the_residual_is_stated(tmp_path):
    met, level = _near_saturation()
    plus, minus, a, b, off = _apply_pair(tmp_path, met, {**DELTA, "SPFH": 5e-6}, "pair")
    stated = sum(member.receipt["times"][-1]["moisture_detail"][0]["levels"][level]["pair_mean_residual_max_kg_kg"]
                 for member in (plus, minus))
    held = minus.receipt["times"][-1]["moisture_detail"][0]["levels"][level]["held_at_own_saturation"]
    assert held == pytest.approx(3 / 12, abs=1e-6) and stated > 0
    assert np.max(np.abs(off[level])) <= stated * (1 + 1e-5) + 1e-12
    others = [k for k in range(off.shape[0]) if k != level]
    assert np.max(np.abs(off[others])) < 1e-11


def test_a_broken_member_is_still_refused_under_the_pair_bound(tmp_path):
    # The 2026-12-10 receipts (C 06Z and 18Z, GEFS p11/p19/p04) capped nothing at the start and at most 2.27 % of
    # U10 at an edge time, inside the 0.5 % / 5 % limits (tests/test_roster_anomaly.py); a donor in the wrong
    # units caps nearly every point and is refused.
    broken = _pair(tmp_path, {**DELTA, "TT": 1000.0}, "pair")[0]
    with pytest.raises(ValueError, match="donor or alignment fault"):
        broken.apply(_met(), LAT, LON, start_time=START)


def test_the_door_writes_pair_bounded_declarations(tmp_path, config):
    _, document = D.plan(_roster(), config, donor=_donor(tmp_path / "d"), log=lambda *_: None, visible=None)
    for member in document["members"][1:]:
        assert json.loads(Path(member["anomaly"]).read_text())["moisture_bound"] == "pair"


# -- (1) three GEFS patterns ---------------------------------------------------------------------------------------

def test_a_pattern_three_pair_asks_the_donor_for_three_patterns(tmp_path, config):
    roster = _roster()
    rows = json.loads(json.dumps(roster.rows))
    for row in rows[2:]:
        row["perturbation"]["member"] = "eof3"
    _, document = D.plan(R.validate({**roster.document, "rows": rows}), config, donor=_donor(tmp_path / "d"),
                         log=lambda *_: None, visible=None)
    assert len(document["selection"]["patterns"]) == 3
    third = document["selection"]["patterns"][2]["member"]
    assert {json.loads(Path(m["anomaly"]).read_text())["donor"]["member"] for m in document["members"][1:]} == {third}


# -- (3) members over the cards ------------------------------------------------------------------------------------

@pytest.mark.parametrize("members, cards, per, visible, used, on_card", [
    (2, "all", "2", 2, [0, 1], 1),          # tonight's B200 launch: two rows, two cards -> one each
    (16, "all", "2", 8, list(range(8)), 2),  # the sixteen on eight cards
    (8, "0,1,2,3", "auto", 8, [0, 1, 2, 3], 2),
    (3, "all", "auto", 8, [0, 1, 2], 1),
])
def test_members_spread_over_the_cards_before_any_card_takes_a_second(members, cards, per, visible, used, on_card):
    devices, per_card, receipt = D.card_plan(members, cards, per, visible=tuple(str(n) for n in range(visible)))
    assert list(devices) == used and per_card == on_card and receipt["waves"] == 1


def test_the_plan_places_the_members_and_the_packer_follows_it(tmp_path, config):
    from woof.ensemble.packing import CardBudget, pack_members
    from woof.ensemble.request import EnsembleRequest
    target, _ = D.plan(_roster(), config, donor=_donor(tmp_path / "d"), log=lambda *_: None,
                       cards="all", members_per_card="2", visible=("0", "1", "2"))
    ensemble = tomllib.loads(target.read_text())["ensemble"]
    assert ensemble["member_device_ids"] == [0, 1, 2] and ensemble["max_ordinary_members_per_device"] == 1
    request = EnsembleRequest.from_mapping(ensemble)
    cards = tuple(CardBudget(n, 90 << 30, 96 << 30, "card") for n in request.member_device_ids)
    plan = pack_members(3, cards, _model(), batched=False, concurrent_ordinary=True,
                        max_ordinary_members_per_device=request.max_ordinary_members_per_device)
    assert [batch.device_id for batch in plan.batches] == [0, 1, 2] and plan.waves == 1
    with pytest.raises(D.RosterRefusal, match="cannot see"):
        D.card_plan(2, "0,5", "2", visible=("0", "1"))


def _model():
    from woof.ensemble.admission import EnsembleMemoryModel

    class Model(EnsembleMemoryModel):
        def required_bytes(self, count):
            return (17 << 30) * int(count)

    model = object.__new__(Model)
    object.__setattr__(model, "inventory_id", "area-A member")
    return model


# -- (2) several runs from one command, and the earlier start's totals ------------------------------------------------

def _sixteen_like():
    roster = _roster()
    rows = json.loads(json.dumps(roster.rows))
    plain = {"id": "m5c", "engine": "regional", "start": "centre"}
    lagged = {"id": "lag", "engine": "regional", "start": {"initialSource": "hrrr-gfs", "cycle": "C-6"},
              "boundary": {"source": "gfs-pressure", "cycle": "C-12"}, "hours": 54}
    return R.validate({**roster.document, "hours": 48, "rows": rows + [plain, lagged]})


def test_rows_at_two_starts_or_mixed_stochastic_become_several_runs(tmp_path, config, monkeypatch):
    roster = _sixteen_like()
    groups = D.row_groups(roster, D.selected_rows(roster))
    assert [[row["id"] for row in rows] for _, _, rows in groups] == [["m2", "m5", "m6"], ["m5c"], ["lag"]]
    assert groups[2][0] == datetime(2026, 9, 18, 6, tzinfo=timezone.utc)
    launched = []

    class Done:
        def poll(self):
            return 0

    def launch(argv, env, log_path):
        launched.append((argv, env.get("CUDA_VISIBLE_DEVICES")))
        return Done()

    roster_path = tmp_path / "storm.json"
    roster_path.write_text(json.dumps(roster.document), encoding="utf-8")
    args = SimpleNamespace(config=str(config), roster=str(roster_path), roster_rows=None,
                           roster_donor=_donor(tmp_path / "d"), cards="all", members_per_card="2",
                           prepare_only=True, dry_run=False, readiness=False, outdir=None)
    monkeypatch.setattr("sys.argv", ["woof", "go", str(config), "--roster", str(roster_path), "--prepare-only"])
    code = D.run_groups(args, roster, groups, log=lambda *_: None, launch=launch,
                        visible=tuple("4567"), poll_seconds=0)
    # One run a card's pair: m2+m5 on card 4, m6 on card 5 with m5c beside it, the earlier start on card 6.
    assert code == 0 and len(launched) == 4
    assert [env for _, env in launched] == ["4", "5", "5", "6"]
    lag_argv = launched[3][0]
    assert lag_argv[lag_argv.index("--roster-rows") + 1] == "lag" and "--prepare-only" in lag_argv
    child = Path(lag_argv[lag_argv.index("go") + 1])
    raw = tomllib.loads(child.read_text())
    assert raw["fetch"]["cycle"] == "2026-09-18T06" and raw["fetch"]["hours"] == 54
    assert raw["experiment"]["start_time"] == datetime(2026, 9, 18, 6) and raw["experiment"]["run_seconds"] == 194400.0
    receipt = json.loads((config.parent / "areaA54.roster-storm-scale-8" / "roster-run.json").read_text())
    assert receipt["failed"] == [] and [g["rows"] for g in receipt["groups"]] == [["m2", "m5"], ["m6"], ["m5c"], ["lag"]]


def test_each_run_writes_where_the_pooled_maps_read_it(tmp_path, config, monkeypatch):
    """With no --outdir, every child run is given <child>-go as its --outdir: the run, given --roster, would
    otherwise write under its expanded config's name and the pooled maps found no member (the 3.0.15 roster proof:
    5 runs rc 0, then "filed no member for rows ['m1', 'm2']" and exit 1)."""
    roster = _sixteen_like()
    groups = D.row_groups(roster, D.selected_rows(roster))
    launched = []

    class Done:
        def poll(self):
            return 0

    def launch(argv, env, log_path):
        launched.append(argv)
        return Done()

    roster_path = tmp_path / "storm.json"
    roster_path.write_text(json.dumps(roster.document), encoding="utf-8")
    args = SimpleNamespace(config=str(config), roster=str(roster_path), roster_rows=None,
                           roster_donor=_donor(tmp_path / "d"), cards="all", members_per_card="2",
                           prepare_only=True, dry_run=False, readiness=False, outdir=None)
    monkeypatch.setattr("sys.argv", ["woof", "go", str(config), "--roster", str(roster_path), "--prepare-only"])
    assert D.run_groups(args, roster, groups, log=lambda *_: None, launch=launch,
                        visible=tuple("4567"), poll_seconds=0) == 0
    receipt = json.loads((config.parent / "areaA54.roster-storm-scale-8" / "roster-run.json").read_text())
    assert len(launched) == len(receipt["groups"]) == 4
    by_config = {argv[argv.index("go") + 1]: argv for argv in launched}
    for row in receipt["groups"]:
        child = Path(row["config"])
        expected = child.with_name(child.stem + "-go")
        argv = by_config[row["config"]]
        assert argv[argv.index("--outdir") + 1] == str(expected)
        assert row["outdir"] == str(expected) and D._case_root(row) == expected


def test_pooled_hours_drawn_while_stepping_resume_one_output(tmp_path, monkeypatch):
    """Each hour the roster draws while its runs step goes into the one pooled output as a resumed hour
    (pool.collect only=[hour]), and the final draw resumes it for the hours left (the 3.0.15 roster proof: a fresh
    collection per hour was refused from the second hour on, "ensemble manifest already exists", exit 1)."""
    from woof.ensemble import pool as P
    cycle = datetime(2026, 11, 18, 6, tzinfo=timezone.utc)
    hours = [cycle + timedelta(hours=h) for h in range(4)]
    roster = SimpleNamespace(name="storm-scale-8", cycle=cycle, hours=3)
    calls = []

    def collect(members, out, *, start=None, hours=None, origin=None, only=None, log=print, **_):
        calls.append({"out": Path(out), "start": start, "hours": hours, "only": only})
        (Path(out) / "d01").mkdir(parents=True, exist_ok=True)
        (Path(out) / "d01" / "ensemble-manifest.json").write_text("{}", encoding="utf-8")
        drawn = sorted({f["valid_time"] for c in calls for f in [{"valid_time": v.isoformat()} for v in (c["only"] or [])]})
        return {"frames": [{"valid_time": v} for v in drawn]}

    monkeypatch.setattr(P, "collect", collect)
    member = SimpleNamespace(frames={h: {} for h in hours[:2]})
    hourly = D._HourlyPool(roster, [], tmp_path, log=lambda *_: None)
    monkeypatch.setattr(hourly, "members", lambda filed=False: [member, member])
    hourly.poll()
    member.frames = {h: {} for h in hours}
    hourly.poll()
    assert hourly.failed is None
    assert [c["only"] for c in calls] == [[hours[0]], [hours[1]], [hours[2]], [hours[3]]]
    assert {c["out"] for c in calls} == {tmp_path / "pooled"}
    assert all(c["start"] == cycle and c["hours"] == 3 for c in calls)
    assert len(json.loads((tmp_path / "pooled" / "pooled-products.json").read_text())["frames"]) == 4


def test_an_earlier_start_counts_its_totals_from_the_product_start(tmp_path):
    from woof.ensemble import pool as P
    lat = np.linspace(25.0, 33.0, 4)[:, None] * np.ones((1, 5))
    lon = np.linspace(-85.0, -75.0, 5)[None, :] * np.ones((4, 1))
    requests = (SimpleNamespace(field="rain_total", units="mm"), SimpleNamespace(field="qpf_1h", units="mm"))
    c = datetime(2026, 11, 18, 6, tzinfo=timezone.utc)
    root = tmp_path / "pool"
    for hour in range(0, 4):
        valid = (c - timedelta(hours=6) + timedelta(hours=hour + 5)).strftime("%Y-%m-%d_%H:%M:%S")
        P.write_member_frames(root, {"rain_total": np.full((1, 4, 5), 10.0 + hour, np.float32),
                                     "qpf_1h": np.full((1, 4, 5), 1.0, np.float32)},
                              member_ids=(0,), valid_time=valid, requests=requests, latitude=lat, longitude=lon)
    member = P.MemberPool(root / "000", lag_hours=6)
    assert member.run_start(c) == c - timedelta(hours=6)
    base = member.read(c, ["rain_total"])
    later = P.rebase_totals(member.read(c + timedelta(hours=2), ["rain_total", "qpf_1h"]), base)
    assert float(later["rain_total"].max()) == 2.0 and float(later["qpf_1h"].max()) == 1.0


# -- (2) a REFS member inside, GFS outside; (5) a start read from a hex analysis file ---------------------------------

def _with_row(row):
    roster = _roster()
    return R.validate({**roster.document, "rows": json.loads(json.dumps(roster.rows))[:1] + [row]})


def test_a_refs_member_starts_inside_with_gfs_outside(tmp_path, config):
    from woof.initial_blend import blend_row
    from woof.initial_source import boundary_fetch_request, initial_fetch_request
    row = {"id": "r1", "engine": "regional", "start": {"initialSource": "refs-gfs", "member": "m001",
                                                      "cycle": "2026-09-18T12"},
           "boundary": {"source": "gfs-pressure", "cycle": "2026-09-18T06"}, "hours": 54}
    target, _ = D.plan(_with_row(row), config, log=lambda *_: None, visible=None)
    fetch = tomllib.loads(target.read_text())["ensemble"]["member_fetches"][0]
    assert fetch["initial_source"] == "refs-gfs" and fetch["initial_member"] == "m001"
    assert blend_row("refs-gfs")["inside"] == "rrfs-ens"
    assert initial_fetch_request(fetch) == {"source": "rrfs-ens", "cycle": "2026-09-18T12", "hours": 0,
                                            "as_posted": False, "member": "m001"}
    assert "initial_member" not in boundary_fetch_request(fetch)


def test_an_analysis_start_reads_its_local_files_instead_of_a_fetch(tmp_path, config, monkeypatch):
    import woof.initial_source as I
    monkeypatch.setattr(I, "read_initial_inputs", lambda path: None)
    frame = tmp_path / "wrfout_d01_2026-09-18_12_00_00"
    frame.write_bytes(b"export")
    row = {"id": "x4", "engine": "regional", "start": {"initialSource": "hex-global", "analysis": str(frame),
                                                      "cycle": "2026-09-18T12"},
           "boundary": {"source": "gfs-pressure", "cycle": "2026-09-18T06"}, "hours": 54}
    target, _ = D.plan(_with_row(row), config, log=lambda *_: None, visible=None)
    fetch = tomllib.loads(target.read_text())["ensemble"]["member_fetches"][0]
    inventory = json.loads(Path(fetch["initial_inputs"]).read_text())
    assert inventory["source"] == "hex-global" and inventory["input_files"] == [str(frame.resolve())]
    assert inventory["supplements"] == {"hex_in_band_surface": [str(frame.resolve())]}
    assert I.initial_fetch_request(fetch) is None and "initial_inputs" not in I.boundary_fetch_request(fetch)
    with pytest.raises(R.RosterError, match="analysis"):
        _with_row({**row, "start": {"source": "hrrr", "analysis": str(frame), "cycle": "2026-09-18T12"}})
    row["start"] = dict(row["start"], analysis=str(tmp_path / "absent"))
    with pytest.raises(D.RosterRefusal, match="not there"):
        D.plan(_with_row(row), config, log=lambda *_: None, visible=None)


def test_a_centre_row_and_an_rrfs_start_row_on_one_boundary_run_are_two_members():
    # The same hunk as ens-startup/share-prep 012c37f86f: m5c and m2 (and the two 6 h earlier rows) in one run.
    from woof.ensemble.member_variants import require_distinct_variants
    raw = {"ensemble": {"member_fetches": [{}, {}]}}
    plain = {"name": "m5c", "physics": {}, "surface": {"soil_moisture_scale": 1.0, "sst_offset_k": 0.0}}
    variants = (plain, dict(plain, name="m2"))
    same_run = (SimpleNamespace(identity="gfs-pressure 2026-11-18T00"),) * 2
    fetches = ({"source": "gfs-pressure", "cycle": "2026-11-18T06", "initial_source": "hrrr-gfs"},
               {"source": "gfs-pressure", "cycle": "2026-11-18T06", "initial_source": "rrfs-gfs"})
    require_distinct_variants(raw, variants, experiments=[None, None], trajectories=same_run, fetches=fetches)
    with pytest.raises(ValueError, match="identical"):
        require_distinct_variants(raw, variants, experiments=[None, None], trajectories=same_run,
                                  fetches=(fetches[0], dict(fetches[0])))


def test_the_sixteen_take_eight_cards_two_a_card_and_the_eight_four(tmp_path, config, monkeypatch):
    launched = []

    class Done:
        def poll(self):
            return 0

    for name, cards in (("storm-scale-16", "01234567"), ("storm-scale-8", "0123")):
        launched.clear()
        roster = D.packaged_roster(name, datetime(2026, 9, 18, 12, tzinfo=timezone.utc))
        groups = D.row_groups(roster, D.selected_rows(roster))
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(roster.document), encoding="utf-8")
        args = SimpleNamespace(config=str(config), roster=str(path), roster_rows=None,
                               roster_donor=_donor(tmp_path / f"d{name}"), cards="all", members_per_card="2",
                               prepare_only=True, dry_run=False, readiness=False, outdir=None)
        monkeypatch.setattr("sys.argv", ["woof", "go", str(config), "--roster", str(path)])
        assert D.run_groups(args, roster, groups, log=lambda *_: None, visible=tuple(cards), poll_seconds=0,
                            launch=lambda argv, env, log: launched.append((argv, env["CUDA_VISIBLE_DEVICES"])) or Done()) == 0
        per_card = {}
        for argv, env in launched:
            members = argv[argv.index("--roster-rows") + 1].split(",")
            devices = env.split(",")
            _, _, receipt = D.card_plan(len(members), "all", "2", visible=tuple(devices))
            for ordinal, placed in receipt["placement"].items():
                per_card[devices[int(ordinal)]] = per_card.get(devices[int(ordinal)], 0) + len(placed)
        assert len(launched) == {"storm-scale-16": 8, "storm-scale-8": 5}[name]
        assert sorted(per_card) == sorted(cards) and set(per_card.values()) == {2}


def test_the_pooled_products_are_drawn_hour_by_hour_once_every_run_has_the_hour(tmp_path, monkeypatch):
    from woof.ensemble import pool as P
    roster = D.packaged_roster("storm-scale-8", datetime(2026, 11, 18, 6, tzinfo=timezone.utc))
    lat = np.linspace(25.0, 33.0, 4)[:, None] * np.ones((1, 5))
    lon = np.linspace(-85.0, -75.0, 5)[None, :] * np.ones((4, 1))
    requests = (SimpleNamespace(field="rain_total", units="mm"),)
    plans = []
    for name, start, rows in (("g1", "2026-11-18T06", ["m1", "m2"]), ("g3", "2026-11-18T00", ["m7"])):
        config = tmp_path / f"a-{name}.toml"
        expanded = tmp_path / f"a-{name}.roster-storm-scale-8"
        expanded.mkdir()
        (expanded / "roster-plan.json").write_text(json.dumps({"start": start, "members": [
            {"member_index": i, "row": row} for i, row in enumerate(rows)]}))
        plans.append({"group": name, "config": str(config), "rows": rows, "outdir": None})
    drawn = []
    monkeypatch.setattr(P, "collect", lambda members, out, **kw: drawn.append(
        (kw["start"], kw["origin"], sorted(m.identity for m in members), {m.identity: m.lag_hours for m in members}))
        or {"frames": [{"valid_time": kw["start"].isoformat()}]})
    hourly = D._HourlyPool(roster, plans, tmp_path, log=lambda *_: None)

    def write(name, members, valid):
        P.write_member_frames(tmp_path / f"a-{name}-go" / "run-x" / "run" / "member-pool" / "d01",
                              {"rain_total": np.zeros((len(members), 4, 5), np.float32)}, member_ids=tuple(members),
                              valid_time=valid, requests=requests, latitude=lat, longitude=lon)

    write("g1", (0, 1), "2026-11-18_06:00:00")
    hourly.poll()
    assert drawn == []                                   # the earlier start has not written C yet
    write("g3", (0,), "2026-11-18_05:00:00")
    write("g3", (0,), "2026-11-18_06:00:00")
    hourly.poll()
    c = datetime(2026, 11, 18, 6, tzinfo=timezone.utc)
    assert drawn == [(c, c, ["m1", "m2", "m7"], {"m1": 0, "m2": 0, "m7": 6})]
    hourly.poll()
    assert len(drawn) == 1                               # an hour is drawn once


def test_a_real_members_humid_median_level_passes_and_a_unit_fault_is_refused(tmp_path):
    # On 2026-11-18 06Z the p11 minus member clipped 24.9 % of the points of its median level at an edge time;
    # a third of every level near saturation is a member, not a fault; every point of every level is a fault.
    met = _met()
    for k in range(met.fields["TT"].shape[0]):
        pressure = (met.levels_hpa[k] if met.levels_hpa[k] < 1100 else 1005.0) * 100.0
        saturation = R.saturation_q(np.asarray(met.fields["TT"][k], np.float64), pressure)
        met.fields["SPFH"][k] = (0.5 * saturation).astype(np.float32)
        met.fields["SPFH"][k, :4] = (0.999 * saturation[:4]).astype(np.float32)
    humid = _pair(tmp_path / "humid", {**DELTA, "TT": 0.0, "SPFH": 0.0004}, "pair")[0]
    humid.apply(met, LAT, LON, start_time=START)
    row = humid.receipt["times"][-1]
    assert 0.25 < row["moisture_clipped_share_median_level"] < 0.6 and not row.get("refused")
    with pytest.raises(ValueError, match="unit or donor fault"):
        _pair(tmp_path / "units", {**DELTA, "SPFH": -4.9e-3}, "pair")[0].apply(_met(), LAT, LON, start_time=START)


def test_the_shipped_tables_switch_on_the_lightning_diagnostics_in_every_member(tmp_path, config):
    roster = D.packaged_roster("storm-scale-16", datetime(2026, 9, 18, 12, tzinfo=timezone.utc))
    assert roster.document["regional"]["diagnostics"] == {"nwp_diagnostics": 1, "gsd_diagnostics": 1, "prec_acc_dt": 60}
    document = {**_roster().document, "regional": {**_roster().document["regional"],
                                                   "diagnostics": {"gsd_diagnostics": 1, "prec_acc_dt": 60}}}
    target, _ = D.plan(R.validate(document), config, donor=_donor(tmp_path / "d"), log=lambda *_: None, visible=None)
    shared = tomllib.loads(target.read_text())["shared"]
    assert shared["gsd_diagnostics"] == 1 and shared["prec_acc_dt"] == 60.0
    with pytest.raises(R.RosterError, match="regional.diagnostics"):
        R.validate({**document, "regional": {**document["regional"], "diagnostics": {"bucket_mm": 100}}})


def test_the_runs_that_need_no_donor_start_while_it_builds(tmp_path, config, monkeypatch):
    import threading
    roster = _sixteen_like()
    groups = D.row_groups(roster, D.selected_rows(roster))
    released, order = threading.Event(), []

    def slow_donor(roster, out, **kw):
        assert released.wait(10)
        order.append("donor")

    monkeypatch.setattr(R, "prepare_gefs_donor", slow_donor)

    class Done:
        def poll(self):
            return 0

    def launch(argv, env, log_path):
        rows = argv[argv.index("--roster-rows") + 1]
        order.append(rows)
        if len(order) == 2:
            released.set()       # the two runs with no anomaly row (m5c, the earlier start) went first
        return Done()

    path = tmp_path / "storm.json"
    path.write_text(json.dumps(roster.document), encoding="utf-8")
    args = SimpleNamespace(config=str(config), roster=str(path), roster_rows=None, roster_donor=None, cards="all",
                           members_per_card="2", prepare_only=True, dry_run=False, readiness=False, outdir=None)
    monkeypatch.setattr("sys.argv", ["woof", "go", str(config), "--roster", str(path)])
    assert D.run_groups(args, roster, groups, log=lambda *_: None, launch=launch, visible=tuple("0123"),
                        poll_seconds=0.01) == 0
    assert order == ["m5c", "lag", "donor", "m2,m5", "m6"]


def test_one_row_at_an_earlier_start_runs_on_a_config_written_at_its_start(tmp_path, config, monkeypatch):
    roster = _sixteen_like()
    path = tmp_path / "storm.json"
    path.write_text(json.dumps(roster.document), encoding="utf-8")
    seen = {}
    monkeypatch.setattr(D, "run_groups", lambda args, roster, groups, log=print: seen.update(groups=groups) or 0)
    args = SimpleNamespace(config=str(config), roster=str(path), roster_rows="lag", roster_donor=None, recipe=None,
                           members=None, trajectories=None, cards="all", members_per_card="auto")
    assert D.expand(args, log=lambda *_: None) == {"roster": "storm-scale-8", "groups": 1}
    assert args._roster_groups_code == 0 and [row["id"] for row in seen["groups"][0][2]] == ["lag"]
    assert D._config_clock(config) == (datetime(2026, 9, 18, 12, tzinfo=timezone.utc), 54)


def test_a_shipped_roster_takes_the_configs_area_and_length(tmp_path, monkeypatch):
    """--roster storm-scale-8 on a 3 h config over Oklahoma: the stamped table runs 3 h over that config's area.

    Breakage this holds shut: the shipped tables carried one area and 48 h, so a run elsewhere built its GEFS donor
    patterns over the table's area, and a 3 h config was rewritten to 48 h (m7, started 6 h earlier, to 54 h).
    """
    import woof.experiment
    path = tmp_path / "ok.toml"
    path.write_text(EXPERIMENT.replace("194400.0", "10800.0") + CONFIG, encoding="utf-8")
    run = SimpleNamespace(nx=300, ny=250, dx=3000.0, dy=3000.0)
    experiment = SimpleNamespace(start_time=datetime(2026, 9, 18, 12), run_seconds=3 * 3600.0,
                                 domains=[SimpleNamespace(run=run)],
                                 projection=SimpleNamespace(ref_lat=35.5, ref_lon=-97.5))
    monkeypatch.setattr(woof.experiment, "load_experiment", lambda _path: experiment)
    args = SimpleNamespace(config=str(path), roster="storm-scale-8")
    roster = D._roster_argument(args, log=lambda *_: None)
    assert roster.document["regional"]["domain"] == {"lat": 35.5, "lon": -97.5, "widthKm": 900.0, "heightKm": 750.0}
    assert roster.hours == 3
    assert {row["id"]: roster.row_hours(row) for row in roster.document["rows"]}["m7"] == 9
    assert roster.document["donors"]["gefs"]["select"]["leadsHours"] == [0, 3]
    box = roster.regional_box()
    assert box[0] < 35.5 < box[2] and box[1] < -97.5 < box[3]
    assert Path(args.roster).name == "ok.storm-scale-8-2026091812.json"


def _refs_rows(*rows):
    roster = _roster()
    return R.validate({**roster.document, "rows": json.loads(json.dumps(roster.rows))[:1] + list(rows)})


def test_refs_rows_take_their_own_members_edges(tmp_path, config):
    """Breakage: rrfs-ens was refused as a regional row's boundary source, so a REFS row could not take its own
    edges; named, its edge fetch would have taken the route's default member (m001), and two REFS rows of one cycle
    would have been one trajectory."""
    rows = [{"id": f"r{n}", "engine": "regional",
             "start": {"initialSource": "refs-gfs", "member": f"m00{n}", "cycle": "2026-09-18T12"},
             "boundary": {"source": "rrfs-ens", "cycle": "2026-09-18T12"}, "hours": 54} for n in (1, 2)]
    rows.append({"id": "own3", "engine": "regional",
                 "start": {"source": "rrfs-ens", "member": "m003", "cycle": "2026-09-18T12"}, "hours": 54})
    target, _ = D.plan(_refs_rows(*rows), config, rows="r1,r2,own3", log=lambda *_: None, visible=None)
    ensemble = tomllib.loads(target.read_text())["ensemble"]
    fetches = ensemble["member_fetches"]
    assert [fetch["source"] for fetch in fetches] == ["rrfs-ens"] * 3
    assert [fetch["member"] for fetch in fetches] == ["m001", "m002", "m003"]
    assert [fetch.get("initial_member") for fetch in fetches] == ["m001", "m002", None]
    assert [item.get("member") for item in ensemble["trajectories"]] == ["m001", "m002", "m003"]


def test_a_refs_edge_row_names_its_member(config):
    row = {"id": "r1", "engine": "regional", "start": {"initialSource": "hrrr-gfs", "cycle": "2026-09-18T12"},
           "boundary": {"source": "rrfs-ens", "cycle": "2026-09-18T12"}, "hours": 54}
    with pytest.raises(D.RosterRefusal, match="name it in start.member"):
        D.plan(_refs_rows(row), config, rows="r1", log=lambda *_: None, visible=None)
