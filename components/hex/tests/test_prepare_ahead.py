"""``--prepare-ahead`` (the default): a member's forecast starts once its own start (and a region's
boundaries) is written, while the other members are still being prepared.

CPU only: the door commands are answered by stand-ins.  Each test fails on the published 0.7.6 code, where
``run_forecasts`` took only a list and both ensemble doors prepared every member before the first forecast."""
from __future__ import annotations

import argparse
import json
import queue
import threading
from pathlib import Path

import pytest

from woof.hex import global_door, global_ensemble as ge, regional_ensemble as re_
from woof.hex.card_handoff import TICKET_ENV

WAIT = 20.0     # seconds a stand-in waits for the event the test is about; never reached when the code is right


class _Status:
    def __init__(self):
        self.notes = []

    def stage(self, *a, **k):
        pass

    def step(self, *a, note=None, **k):
        self.notes.append(note)

    def note(self, text):
        self.notes.append(text)


def _global_plan(tmp_path, **extra):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    global_door.add_global_parser(commands)
    argv = ["global", "--row", "global-120km", "--cycle", "2026-10-16T00", "--work-dir", str(tmp_path)]
    for key, value in extra.items():
        argv += [f"--{key.replace('_', '-')}", str(value)] if value is not True else [f"--{key.replace('_', '-')}"]
    args = parser.parse_args(argv)
    return global_door.plan(args), args


def _roster(argv):
    return [m["run_id"] for m in json.loads(Path(argv[argv.index("--members") + 1]).read_text())]


@pytest.fixture(autouse=True)
def _no_card(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test-allocation")
    monkeypatch.setattr(ge, "_probe_cards", lambda devices: [])


# ---------------------------------------------------------------------------
# the words
# ---------------------------------------------------------------------------
def test_both_ensemble_doors_prepare_ahead_by_default(tmp_path):
    """Fails on 0.7.15's tip, where a plain ensemble waited for its last member's start."""
    _, args = _global_plan(tmp_path, source="gefs", members="1-2")
    assert ge.prepares_ahead(args)
    _, args = _global_plan(tmp_path, source="gefs", members="1-2", no_prepare_ahead=True)
    assert not ge.prepares_ahead(args)
    _, args = _global_plan(tmp_path, source="gefs", members="1-2", prepare_ahead=True)
    assert args.prepare_ahead is True
    parser = re_.regional_parser()
    words = ("--point=41.5,-75.0", "--radius-km", "220", "--fine-dx-m", "3000", "--cycle", "2026-12-07T00",
             "--source", "gefs", "--work-dir", str(tmp_path))
    plain = parser.parse_args(list(words))
    assert not re_.ensemble_requested(plain)      # one member's run is no ensemble
    every = ["mesh", "intermediate", "init", "lbc", "forecast"]
    assert re_.prepare_ahead(parser.parse_args([*words, "--members", "1-2"]), every)
    assert not re_.prepare_ahead(parser.parse_args([*words, "--members", "1-2", "--no-prepare-ahead"]), every)
    assert not re_.prepare_ahead(parser.parse_args([*words, "--members", "1-2", "--recenter-on", "a.nc"]), every)
    on = parser.parse_args([*words, "--members", "1-2", "--prepare-ahead"])
    assert re_.ensemble_requested(on)
    # Never handed to a member's own door (it would make each member an ensemble of one).
    assert "--prepare-ahead" not in re_.namespace_argv(on, parser, re_.ENSEMBLE_DESTS | re_.MEMBER_DESTS)


def test_prepare_ahead_without_members_or_with_a_recentre_is_refused(tmp_path):
    parser = re_.regional_parser()
    words = ["--point=41.5,-75.0", "--radius-km", "220", "--fine-dx-m", "3000", "--cycle", "2026-12-07T00",
             "--source", "gefs", "--work-dir", str(tmp_path)]
    with pytest.raises(re_.RegionalEnsembleRefusal, match="--prepare-ahead shape an ensemble"):
        re_.run_regional_ensemble(parser.parse_args([*words, "--prepare-ahead"]))
    both = parser.parse_args([*words, "--members", "1-2", "--prepare-ahead", "--recenter-on", str(tmp_path / "a.nc")])
    with pytest.raises(re_.RegionalEnsembleRefusal, match="--recenter-on recentres every member after"):
        re_.plan_members(both)


def test_prepare_ahead_runs_only_where_preparation_and_forecast_are_both_asked():
    on = argparse.Namespace(prepare_ahead=True)
    assert re_.prepare_ahead(on, ["mesh", "intermediate", "init", "lbc", "forecast", "products"])
    assert not re_.prepare_ahead(on, ["forecast", "products"])
    assert not re_.prepare_ahead(on, ["intermediate", "init", "lbc"])
    assert not re_.prepare_ahead(argparse.Namespace(prepare_ahead=False), ["init", "lbc", "forecast"])
    assert re_.prepare_ahead(argparse.Namespace(), ["init", "lbc", "forecast"])


# ---------------------------------------------------------------------------
# run_forecasts on a member queue
# ---------------------------------------------------------------------------
def test_run_forecasts_starts_the_first_member_before_the_last_arrives(tmp_path, monkeypatch):
    value, args = _global_plan(tmp_path, source="gefs", members="1-3", members_per_card=1, devices="0")
    members = value["members"]
    first_launched = threading.Event()
    launched = []

    def fake(argv, log, env):
        launched.append(_roster(argv))
        first_launched.set()
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", fake)
    feed, closed, out = queue.Queue(), threading.Event(), {}
    thread = threading.Thread(target=lambda: out.update(result=ge.run_forecasts(
        value, feed, args, _Status(), {}, ensemble=members, closed=closed)))
    thread.start()
    feed.put(dict(members[0]))
    assert first_launched.wait(WAIT), "the first member did not start before the others arrived"
    for member in members[1:]:
        feed.put(dict(member))
    closed.set()
    thread.join(WAIT)
    assert not thread.is_alive()
    result = out["result"]
    assert launched == [["mem001"], ["mem002"], ["mem003"]] and result["failed"] == []
    assert all(row["started_utc"] <= row["finished_utc"] for row in result["groups"])


def test_a_busy_card_fills_its_next_group_and_an_idle_card_takes_what_has_arrived(tmp_path, monkeypatch):
    value, args = _global_plan(tmp_path, source="gefs", members="1-4", members_per_card=2, devices="0")
    members = value["members"]
    release = threading.Event()
    running = threading.Event()
    launched = []

    def fake(argv, log, env):
        roster = _roster(argv)
        launched.append(roster)
        Path(env[TICKET_ENV]).write_text("{}")      # this group holds the card: the next one may prepare
        if roster == ["mem001"]:
            running.set()
            assert release.wait(WAIT)
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", fake)
    feed, closed, out = queue.Queue(), threading.Event(), {}
    thread = threading.Thread(target=lambda: out.update(result=ge.run_forecasts(
        value, feed, args, _Status(), {}, ensemble=members, closed=closed)))
    thread.start()
    feed.put(dict(members[0]))                       # an idle card takes one member alone
    assert running.wait(WAIT)
    feed.put(dict(members[1]))                       # the card is busy: mem002 waits for a partner
    feed.put(dict(members[2]))
    feed.put(dict(members[3]))
    closed.set()
    release.set()
    thread.join(WAIT)
    assert not thread.is_alive()
    assert launched == [["mem001"], ["mem002", "mem003"], ["mem004"]]
    assert out["result"]["failed"] == []


def test_every_group_on_a_member_queue_takes_the_shared_card_layout(tmp_path, monkeypatch):
    """A member that starts alone on a member queue shares its card with the groups that follow, so it takes the
    layout full groups take (8 GEFS members at 60 km, 21 Dec 2026: the first member, alone, ran in the compact layout
    whose kernels no first-run pack held, and compiled for 498 s while the next group waited 483 s for the card)."""
    value, args = _global_plan(tmp_path, source="gefs", members="1-4", members_per_card=2, devices="0")
    members = value["members"]
    release, running, layouts = threading.Event(), threading.Event(), {}

    def fake(argv, log, env):
        roster = _roster(argv)
        layouts[tuple(roster)] = env["WOOF_HEX_MEMBER_MEMORY"]
        Path(env[TICKET_ENV]).write_text("{}")
        if roster == ["mem001"]:
            running.set()
            assert release.wait(WAIT)
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", fake)
    feed, closed, out = queue.Queue(), threading.Event(), {}
    thread = threading.Thread(target=lambda: out.update(result=ge.run_forecasts(
        value, feed, args, _Status(), {}, ensemble=members, closed=closed)))
    thread.start()
    feed.put(dict(members[0]))
    assert running.wait(WAIT)
    for member in members[1:]:
        feed.put(dict(member))
    closed.set()
    release.set()
    thread.join(WAIT)
    assert not thread.is_alive()
    assert layouts == {("mem001",): "shared-card", ("mem002", "mem003"): "shared-card", ("mem004",): "shared-card"}


def test_a_member_list_keeps_compact_for_a_member_alone(tmp_path, monkeypatch):
    value, args = _global_plan(tmp_path, source="gefs", members="1-3", members_per_card=2, devices="0")
    layouts = {}

    def fake(argv, log, env):
        layouts[tuple(_roster(argv))] = env["WOOF_HEX_MEMBER_MEMORY"]
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", fake)
    ge.run_forecasts(value, value["members"], args, _Status(), {})
    assert layouts == {("mem001", "mem002"): "shared-card", ("mem003",): "compact"}


def test_a_member_list_keeps_the_published_groups_and_records(tmp_path, monkeypatch):
    value, args = _global_plan(tmp_path, source="gefs", members="1-3", members_per_card=2, devices="0")
    launched = []

    def fake(argv, log, env):
        launched.append(_roster(argv))
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", fake)
    result = ge.run_forecasts(value, value["members"], args, _Status(), {})
    assert launched == [["mem001", "mem002"], ["mem003"]]
    assert all("started_utc" not in row for row in result["groups"])
    assert all("forecast_started_utc" not in m for m in value["members"])


def test_a_queue_needs_its_closed_event_and_the_whole_ensemble(tmp_path):
    value, args = _global_plan(tmp_path, source="gefs", members="1-2", members_per_card=1, devices="0")
    with pytest.raises(ge.EnsembleDoorError, match="closed event"):
        ge.run_forecasts(value, queue.Queue(), args, _Status(), {})


# ---------------------------------------------------------------------------
# the global door
# ---------------------------------------------------------------------------
def test_global_prepare_ahead_runs_a_forecast_while_a_later_init_runs(tmp_path, monkeypatch):
    value, args = _global_plan(tmp_path, source="gefs", members="1-3", members_per_card=1, devices="0",
                               init_jobs=1, prepare_ahead=True)
    forecast_started = threading.Event()
    seen = {}

    def fake(argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        if "--members" in argv:
            forecast_started.set()
        else:
            number = argv[argv.index("--member") + 1]
            if number == "3":       # the last init: has a forecast started meanwhile?
                seen["forecast_during_last_init"] = forecast_started.wait(WAIT)
            out = Path(argv[argv.index("--out-dir") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "init.nc").write_text("init")
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", fake)
    record = ge.run_ensemble(value, args, ["init", "forecast"], _Status(), {})
    assert seen["forecast_during_last_init"] is True
    assert record["missing"] == [] and record["stages"]["forecast"]["prepared_ahead"] is True
    members = {m["run_id"]: m for m in record["members"]}
    assert all(m["forecast_returncode"] == 0 for m in members.values())
    assert members["mem001"]["forecast_started_utc"] <= members["mem003"]["init_finished_utc"]
    saved = json.loads((tmp_path / "ensemble.json").read_text())
    assert {m["run_id"] for m in saved["members"]} == {"mem001", "mem002", "mem003"}


def test_global_without_prepare_ahead_builds_every_init_first(tmp_path, monkeypatch):
    value, args = _global_plan(tmp_path, source="gefs", members="1-2", members_per_card=1, devices="0", init_jobs=1,
                              no_prepare_ahead=True)
    order = []

    def fake(argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        order.append("forecast" if "--members" in argv else "init")
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", fake)
    record = ge.run_ensemble(value, args, ["init", "forecast"], _Status(), {})
    assert order == ["init", "init", "forecast", "forecast"]
    assert "prepared_ahead" not in record["stages"]["forecast"]
    assert all("init_started_utc" not in m for m in record["members"])


# ---------------------------------------------------------------------------
# the regional door
# ---------------------------------------------------------------------------
CASE = ("--point=41.5,-75.0", "--radius-km", "220", "--fine-dx-m", "3000", "--background-km", "96",
        "--cycle", "2026-12-07T00", "--hours", "6", "--forecast-arg=--physics-suite=hrrrv5")


def _regional(tmp_path, monkeypatch, *words):
    from woof.hex import regional_door
    from woof.hex.cli import _fold_stochastic_switches

    def plan(namespace):
        return {"point_deg": [41.5, -75.0], "radius_km": 220.0, "fine_dx_m": 3000.0, "background_km": 96.0,
                "drawn_shape": None, "mesh_row": None, "forecast_args": ["--physics-suite=hrrrv5"], "hours": 6,
                "start_time": "2026-12-07_00:00:00",
                "paths": {"vertical_spec": "v", "init": str(Path(namespace.work_dir) / "init" / "init.nc")}}

    monkeypatch.setattr(regional_door, "plan", plan)
    args = re_.regional_parser().parse_args([*CASE, "--source", "gefs", "--work-dir", str(tmp_path), *words])
    _fold_stochastic_switches(args)
    planned = re_.plan_members(args)
    record = re_.Record(tmp_path, planned, args)
    return args, planned, record


def _stand_ins(monkeypatch, tmp_path, prep):
    """The regional door's member preparation (``prep(key)``) and forecast-door words, answered on the CPU."""
    value = {"paths": {"work": str(tmp_path), "grid": str(tmp_path / "grid.nc")},
             "commands": {"forecast": ["forecast", "--init", "x", "--out", "o", "--scratch", "s",
                                       "--physics-suite", "hrrrv5"]},
             "mesh": {"cells": 30_120, "id": "cull", "runtime_name": "cull", "kind": "point-cull"},
             "vertical": {"n_vert_levels": 60}, "source": "gefs", "cycle": "2026-12-07T00", "row": {"id": "cull"}}
    launched = []

    def command(argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        if argv[0] == "regional":
            key = Path(next(a for a in argv if a.startswith("--work-dir=")).split("=", 1)[1]).name
            prep(key)
            init = Path(next(a for a in argv if a.startswith("--work-dir=")).split("=", 1)[1]) / "init" / "init.nc"
            init.parent.mkdir(parents=True, exist_ok=True)
            init.write_text("init")
        else:
            launched.append(_roster(argv))
        log.write_text("ok")
        return 0

    monkeypatch.setattr(ge, "_cli", command)
    monkeypatch.setattr(re_, "link_member_mesh", lambda shared, member: None)
    monkeypatch.setattr(re_, "_prepared", lambda request: Path(request["plan"]["paths"]["init"]).is_file())
    monkeypatch.setattr(re_, "_fill_paths", lambda member, request: member.update(
        init=request["plan"]["paths"]["init"], lbc_dir=str(Path(request["work_dir"]) / "lbc")))
    monkeypatch.setattr(re_, "_member_forecast_argv", lambda args, record, request, member, wanted, recentred: [
        "forecast", "--init", member["init"], "--init-source", f"GEFS {member['key']}",
        "--start-time", "2026-12-07_00:00:00", "--hours", "6", "--physics-suite", "hrrrv5"])
    monkeypatch.setattr(re_, "_group_value", lambda args, planned, record, first, init, kind="": (
        value, tmp_path / "mesh-rows.json", 60))
    monkeypatch.setattr(re_, "_same_levels", lambda record, member, levels: True)
    return launched


def test_regional_prepare_ahead_starts_the_first_forecast_before_the_last_preparation_ends(tmp_path, monkeypatch):
    args, planned, record = _regional(tmp_path, monkeypatch, "--members", "1-3", "--prepare-ahead",
                                      "--init-jobs", "1", "--members-per-card", "1")
    forecast_started = threading.Event()
    seen = {}

    def prep(key):
        if key == "gep03":
            seen["forecast_during_last_prep"] = forecast_started.wait(WAIT)

    launched = _stand_ins(monkeypatch, tmp_path, prep)
    real = ge._cli
    monkeypatch.setattr(ge, "_cli", lambda argv, log, env: (forecast_started.set() if "--members" in argv else None)
                        or real(argv, log, env))
    prepared, forecast = re_._stage_prep_ahead(args, planned, record, list(re_.PREP_STAGES), _Status(), {})
    assert seen["forecast_during_last_prep"] is True
    assert launched == [["gep01"], ["gep02"], ["gep03"]]
    assert prepared["prepared_ahead"] and forecast["prepared_ahead"]
    clock = {m["key"]: m["clock"] for m in record.data["members"]}
    assert clock["gep01"]["forecast_started_utc"] <= clock["gep03"]["prep_finished_utc"]
    assert all(m["outcome"] == "ran" for m in record.data["members"]) and record.data["missing"] == []
    # Stochastic identities sized by the planned ensemble, as the forecast stage sizes them when all are prepared.
    assert {m["stochastic"]["member"] for m in record.data["members"]} == {1, 2, 3}
    assert all(m["stochastic"]["sppt"] and m["stochastic"]["skeb"] for m in record.data["members"])


def test_regional_prepare_ahead_records_a_member_lost_in_preparation_and_runs_the_rest(tmp_path, monkeypatch):
    args, planned, record = _regional(tmp_path, monkeypatch, "--members", "1-3", "--prepare-ahead",
                                      "--init-jobs", "2", "--members-per-card", "1")
    launched = _stand_ins(monkeypatch, tmp_path, lambda key: None)
    real = ge._cli

    def command(argv, log, env):
        if argv[0] == "regional" and any(a.endswith("/gep02") for a in argv):
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("woof hex: the test refuses gep02\n")
            return 2
        return real(argv, log, env)

    monkeypatch.setattr(ge, "_cli", command)
    re_._stage_prep_ahead(args, planned, record, list(re_.PREP_STAGES), _Status(), {})
    assert sorted(sum(launched, [])) == ["gep01", "gep03"]
    assert [(m["key"], m["stage"]) for m in record.data["missing"]] == [("gep02", "intermediate")]
