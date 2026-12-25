"""An ensemble member goes on from its last checkpoint: after its forecast stopped, and after its machine went away.

CPU only: the forecast door is answered by a stand-in that writes the frames and checkpoints a forecast writes."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from woof.hex import global_ensemble, member_resume

from test_global_ensemble import _Status, _plan

STAMP = "%Y-%m-%d_%H:%M:%S"


@pytest.fixture(autouse=True)
def one_card(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    monkeypatch.setattr(global_ensemble, "_FAULT_PLAN", None)
    monkeypatch.delenv(global_ensemble.FAULT_ENV, raising=False)


class Forecasts:
    """The forecast door: hourly frames and, at the hours asked, a checkpoint. ``stops``: {run_id: [the hour each of its
    first launches stops at]}; without ``resumes`` a launch from a checkpoint is refused."""

    def __init__(self, stops=None, resumes=True):
        self.stops, self.resumes = {k: list(v) for k, v in (stops or {}).items()}, resumes
        self.launches = []

    def __call__(self, argv, log, env):
        if argv[0] != "forecast":
            return 0
        rows = json.loads(Path(argv[argv.index("--members") + 1]).read_text())
        out = Path(argv[argv.index("--out") + 1])
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ok\n")
        code = 0
        for row in rows:
            self.launches.append(row)
            folder = out / row["run_id"]
            folder.mkdir(parents=True)          # a forecast folder is made fresh by each launch
            start = datetime.strptime(row["start_time"], STAMP)
            first, stop = 0, (self.stops.get(row["run_id"]) or [None]).pop(0)
            if row.get("restart_from"):
                if not self.resumes:
                    log.write_text("ValueError: this run keeps no checkpoint state for its ocean\n")
                    return 1
                assert Path(row["restart_from"]).is_file()
                first = int(Path(row["restart_from"]).name.split(".")[1][1:]) + 1
            for hour in range(first, int(row["hours"]) + 1):
                if stop is not None and hour > stop:
                    log.write_text("FloatingPointError: non-finite theta\n")
                    code = 1
                    break
                stamp = (start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H.%M.%S")
                frame = folder / f"history.{stamp}.nc"
                frame.write_text(f"{row['run_id']} launch {len(self.launches)}")
                frame.with_name(frame.name + ".durable.json").write_text("{}")
                if str(hour) in str(row.get("checkpoint_hours") or "").split(","):
                    checkpoint = folder / f"checkpoint.f{hour:03d}.pkl"
                    checkpoint.write_text("state")
                    checkpoint.with_name(checkpoint.name + ".json").write_text("{}")
        return code


def plan(tmp_path, hours=48, members="1-2", **more):
    value, args = _plan(tmp_path, source="era5", members=members, members_per_card=1, devices="0", hours=hours, **more)
    for m in value["members"]:
        m["init_returncode"] = 0
        Path(m["init"]).parent.mkdir(parents=True, exist_ok=True)
        if not Path(m["init"]).exists():
            Path(m["init"]).write_text("start")
    return value, args


def frames(member):
    return sorted(p.name for p in Path(member["forecast"]).glob("history.*.nc"))


def test_a_member_that_stops_goes_on_from_its_last_checkpoint_and_keeps_every_frame(tmp_path, monkeypatch):
    value, args = plan(tmp_path)
    door = Forecasts(stops={"mem002": [44]})
    monkeypatch.setattr(global_ensemble, "_cli", door)
    record = global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    assert [row["run_id"] for row in door.launches] == ["mem001", "mem002", "mem002"]
    assert {row["checkpoint_hours"] for row in door.launches} == {"12,24,36"}
    again = door.launches[-1]
    assert Path(again["restart_from"]).name == "checkpoint.f036.pkl"
    by = {m["run_id"]: m for m in record["members"]}
    assert record["missing"] == [] and by["mem002"]["forecast_returncode"] == 0
    # Its folder holds the whole run: hours 0-36 of the first try and 37-48 of the second.
    assert len(frames(by["mem002"])) == 49
    texts = [(Path(by["mem002"]["forecast"]) / name).read_text() for name in frames(by["mem002"])]
    assert texts == ["mem002 launch 2"] * 37 + ["mem002 launch 3"] * 12
    assert record["recovery"][0]["recovered"]
    # Nobody asked for the checkpoints: none is left once the members have ended well.
    assert not list(tmp_path.rglob("checkpoint.*"))


def test_a_repeated_command_keeps_finished_members_and_resumes_the_one_under_way(tmp_path, monkeypatch):
    value, args = plan(tmp_path)
    monkeypatch.setattr(global_ensemble, "_cli", Forecasts(stops={"mem002": [30]}))
    monkeypatch.setattr(global_ensemble, "MEMBER_RETRIES", -1)      # the computer went away: nothing was tried again
    global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    ended = tmp_path / "ensemble" / "g02.attempt.json"
    ended.write_text(json.dumps({**json.loads(ended.read_text()), "returncode": None}))     # nor was its end recorded
    monkeypatch.setattr(global_ensemble, "MEMBER_RETRIES", 1)

    value, args = plan(tmp_path)
    again = Forecasts()
    monkeypatch.setattr(global_ensemble, "_cli", again)
    record = global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    assert [row["run_id"] for row in again.launches] == ["mem002"]
    assert Path(again.launches[0]["restart_from"]).name == "checkpoint.f024.pkl"
    by = {m["run_id"]: m for m in record["members"]}
    assert by["mem001"]["forecast_kept"] and Path(by["mem001"]["forecast"]).parent.name == "g01"
    assert Path(by["mem002"]["forecast"]).parent.name == "t2-g01"
    assert len(frames(by["mem001"])) == len(frames(by["mem002"])) == 49


def test_other_settings_run_the_members_again(tmp_path, monkeypatch):
    value, args = plan(tmp_path, hours=6)
    door = Forecasts()
    monkeypatch.setattr(global_ensemble, "_cli", door)
    global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    assert not any("checkpoint_hours" in row for row in door.launches)      # 6 h: no checkpoint
    for m in value["members"]:
        m.pop("forecast_returncode")
    global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    assert len(door.launches) == 2                                          # the same command: both kept
    value["commands"]["forecast"] += ["--physics-suite", "mesoscale_reference"]
    for m in value["members"]:
        m.pop("forecast_returncode")
    global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    assert len(door.launches) == 4
    monkeypatch.setenv("WOOF_HEX_GFS_V17_FAST_DEFAULT", "0")
    for m in value["members"]:
        m.pop("forecast_returncode")
    global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    assert len(door.launches) == 6


def test_a_checkpoint_that_cannot_be_used_loses_no_member(tmp_path, monkeypatch):
    value, args = plan(tmp_path, members="1")
    door = Forecasts(stops={"mem001": [44]}, resumes=False)
    monkeypatch.setattr(global_ensemble, "_cli", door)
    record = global_ensemble.run_ensemble(value, args, ["forecast"], _Status(), {})
    assert [bool(row.get("restart_from")) for row in door.launches] == [False, True, False]
    assert record["missing"] == [] and len(frames(record["members"][0])) == 49


def test_checkpoint_hours_are_a_quarter_of_the_run_and_never_its_end():
    assert [member_resume.checkpoint_hours(h) for h in (6, 12, 18, 24, 48, 120, 240)] == [
        None, None, "12", "12", "12,24,36", "36,72,108", "60,120,180"]


def test_the_callers_own_checkpoint_hours_and_a_full_disk(tmp_path, monkeypatch):
    ask = dict(cells=163_842, levels=59, members=2, folder=tmp_path, environment={})
    assert member_resume.own_checkpoints(["forecast"], 48, **ask) == ("12,24,36", None)
    assert member_resume.own_checkpoints(["forecast", "--checkpoint-hours=6"], 48, **ask) == (None, None)
    assert member_resume.own_checkpoints(["forecast"], 48, **{**ask, "environment": {member_resume.SWITCH: "0"}}) == (
        None, None)
    monkeypatch.setattr(member_resume.shutil, "disk_usage", lambda folder: type("Disk", (), {"free": 20e9})())
    due, note = member_resume.own_checkpoints(["forecast"], 48, **ask)
    assert due is None and "24 GB" in note and "20 GB free" in note


def test_the_newest_finished_checkpoint_is_the_one_kept(tmp_path):
    folder = tmp_path / "mem001"
    folder.mkdir()
    for hour, finished in ((12, True), (24, True), (36, False)):
        path = folder / f"checkpoint.f{hour:03d}.pkl"
        path.write_text("state")
        (folder / f"checkpoint.f{hour:03d}.pkl.rank0").write_text("shard")
        if finished:
            path.with_name(path.name + ".json").write_text("{}")
    member_resume.NewestOnly({"mem001": folder}, {"mem001": "2026-12-15_00:00:00"}).sweep()
    assert sorted({p.name.split(".pkl")[0] for p in folder.iterdir()}) == ["checkpoint.f024", "checkpoint.f036"]


def test_a_start_made_again_on_another_machine_keeps_the_members_signature(tmp_path):
    """The machine went away: the next one prepares each start again (another modification time) and names its own
    stores. The member still matches its earlier attempt; another start size or another switch does not."""
    init = tmp_path / "init.nc"
    init.write_text("start")
    record = {"run_id": "mem001", "init": str(init), "start_time": "2026-12-21_00:00:00", "hours": 48}
    argv = ["forecast", "--init", str(init), "--out", str(tmp_path / "g01"), "--physics-suite", "hrrrv5"]
    first = {"WOOF_HEX_PREP_STORE": "/opt/library:/var/tmp/recast-worker/run_a/prep", "WOOF_HEX_STORE": "s3://bucket/x",
             "WOOF_HEX_GFS_V17_FAST_DEFAULT": "1", "PATH": "/usr/bin"}
    before = member_resume.signature(argv, record, first)
    os.utime(init, ns=(1, 1))
    second = {**first, "WOOF_HEX_PREP_STORE": "/var/tmp/recast-worker/run_a/prep", "WOOF_HEX_STORE": "s3://other/y"}
    assert member_resume.signature(argv, record, second) == before
    assert member_resume.signature(argv, record, {**second, "WOOF_HEX_GFS_V17_FAST_DEFAULT": "0"}) != before
    init.write_text("another start")
    assert member_resume.signature(argv, record, second) != before


def test_a_switch_names_places_only_when_every_part_is_one():
    assert member_resume._names_places("/a/b")
    assert member_resume._names_places(os.pathsep.join(["/a", "/b"]))
    assert member_resume._names_places("s3://bucket/prefix")
    assert not member_resume._names_places("1")
    assert not member_resume._names_places("shared-card")
    assert not member_resume._names_places("")


def test_a_checkpoint_whose_resume_lost_its_machine_is_used_again(tmp_path):
    """Lost twice before the member's next checkpoint: the second resume's record never got its end, so the member goes
    on from the same checkpoint; one whose resume ended without carrying it further starts from hour 0."""
    folder = tmp_path / "g01" / "mem001"
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.f012.pkl"
    checkpoint.write_text("state")
    member = {"run_id": "mem001", "signature": "s", "start_time": "2026-12-21_00:00:00", "hours": 48}
    first = {"out": str(tmp_path / "g01"), "members": {"mem001": "s"}, "resumed": {"mem001": None}, "returncode": None}
    lost = {"out": str(tmp_path / "t2-g01"), "members": {"mem001": "s"}, "resumed": {"mem001": str(checkpoint)},
            "returncode": None}
    assert member_resume.resume_point(member, [first, lost]) == checkpoint
    ended = {**lost, "returncode": 1}
    assert member_resume.resume_point(member, [first, ended]) is None
