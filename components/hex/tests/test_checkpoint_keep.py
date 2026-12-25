"""``--checkpoint-hours every:N`` and ``--keep-checkpoints``.

THE BREAKAGE THIS PREVENTS (0.7.13): the hours had to be listed by hand and nothing removed a checkpoint, so a ten-day run on
the 60 km globe with one every six hours held 39 files of several gigabytes when it ended."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import checkpoint_io, forecast_door, member_resume, multi_member


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(checkpoint_io, "_written", {})
    monkeypatch.setenv(checkpoint_io.KEEP_ENV, "")


def _run(**given):
    arguments = SimpleNamespace(members=None, hours=24.0, checkpoint_hours=None, keep_checkpoints=None)
    vars(arguments).update(given)
    forecast_door._set_checkpoints(arguments)
    import os
    return arguments.checkpoint_hours, int(os.environ[checkpoint_io.KEEP_ENV])


def test_every_n_hours_is_a_list_that_leaves_the_end_out_and_keeps_two():
    assert _run(checkpoint_hours="every:6") == ("6,12,18", 2)
    assert _run(checkpoint_hours="every:1.5", hours=6) == ("1.5,3,4.5", 2)
    assert _run(checkpoint_hours="every:24") == (None, 2)                       # nothing before the end
    assert _run(checkpoint_hours="every:6", keep_checkpoints=0) == ("6,12,18", 0)
    # Hours that were each asked for are all kept, unless a count is named; no checkpoints is as it was.
    assert _run(checkpoint_hours="6,12,18") == ("6,12,18", 0)
    assert _run(checkpoint_hours="6,12,18", keep_checkpoints=1) == ("6,12,18", 1)
    assert _run() == (None, 0)


@pytest.mark.parametrize("given", [dict(checkpoint_hours="every:0"), dict(checkpoint_hours="every:six"),
                                   dict(checkpoint_hours="6", keep_checkpoints=-1),
                                   dict(checkpoint_hours="every:3", hours=None)])
def test_a_count_or_interval_that_means_nothing_is_refused(given):
    with pytest.raises(forecast_door.ForecastDoorRefusal, match="--checkpoint-hours|--keep-checkpoints"):
        _run(**given)


def test_a_roster_member_takes_the_interval_over_its_own_length(tmp_path):
    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps([{"run_id": "a", "hours": 12}, {"run_id": "b", "hours": 6, "checkpoint_hours": "3"}]))
    arguments = argparse.Namespace(members=roster, out=tmp_path, scratch=tmp_path, hours=24.0, checkpoint_hours="every:6",
                                   keep_checkpoints=None, stochastic=None)
    forecast_door._set_checkpoints(arguments)
    members = dict(multi_member.roster_members(arguments, forecast_door))
    assert members["a"].checkpoint_hours == "6" and members["b"].checkpoint_hours == "3"


def _write(folder, hour):
    path = folder / f"checkpoint.2026-12-20_{hour:02d}.00.00.pkl"
    checkpoint_io.write_checkpoint(path, {"hour": hour})
    return path


def test_the_older_checkpoint_goes_only_after_the_newer_one_is_whole(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_io.KEEP_ENV, "2")
    resumed_from = _write(tmp_path, 0)                                          # an earlier run's: never touched
    rows = {}
    for hour in (3, 6, 9, 12):
        path = _write(tmp_path, hour)
        assert len(list(tmp_path.glob("checkpoint.*.pkl"))) <= 4                # the resumed one, two kept, one new
        rows[hour] = {"path": str(path)}
        checkpoint_io.keep_newest(path, rows.values())
    assert sorted(p.name[22:24] for p in tmp_path.glob("checkpoint.*.pkl")) == ["00", "09", "12"]
    assert resumed_from.is_file()
    assert [hour for hour, row in rows.items() if "removed" in row] == [3, 6]


def test_a_write_that_fails_leaves_the_checkpoints_there_were(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_io.KEEP_ENV, "1")
    checkpoint_io.keep_newest(_write(tmp_path, 3))
    monkeypatch.setattr(checkpoint_io.pickle, "dump", lambda *a, **k: (_ for _ in ()).throw(OSError("No space left")))
    with pytest.raises(OSError):
        _write(tmp_path, 6)
    assert [p.name for p in tmp_path.glob("checkpoint.*.pkl")] == ["checkpoint.2026-12-20_03.00.00.pkl"]


def test_a_split_runs_shards_go_with_their_checkpoint_and_other_files_stay(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_io.KEEP_ENV, "1")
    for lead in ("f003", "f006"):
        path = tmp_path / f"checkpoint.{lead}.pkl"
        path.write_bytes(b"x")
        path.with_name(path.name + ".json").write_text("{}")
        (tmp_path / (path.name + ".shards")).mkdir()
        (tmp_path / (path.name + ".shards") / "rank0000.pkl").write_bytes(b"x")
        checkpoint_io.keep_newest(path)
    assert not checkpoint_io.keep_newest(tmp_path / "restart.2026-12-20_06.00.00.nc.hex-continuation.pkl")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint.f006.pkl", "checkpoint.f006.pkl.json",
                                                          "checkpoint.f006.pkl.shards"]


def test_a_member_on_the_engine_column_route_keeps_only_its_newest(tmp_path):
    """Its checkpoints have no .json receipt, and the sweep waited for one: every checkpoint stayed until the member ended."""
    for hour in (6, 12, 18):
        _write(tmp_path, hour)
    (tmp_path / "checkpoint.2026-12-20_23.00.00.pkl.part").write_bytes(b"x")    # being written
    member_resume.NewestOnly({"a": tmp_path}, {"a": "2026-12-20_00:00:00"}).sweep()
    assert [p.name for p in tmp_path.glob("checkpoint.*.pkl")] == ["checkpoint.2026-12-20_18.00.00.pkl"]


def test_the_mpas_route_removes_an_older_seal_and_its_receipt(tmp_path, monkeypatch):
    from test_mpasphys_checkpoint_v842 import checkpoint_member

    monkeypatch.setenv(checkpoint_io.KEEP_ENV, "1")
    route, values, _ = checkpoint_member()
    for step in (6, 12):
        route.after_step(step, out=tmp_path, **values)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint.t00000720.pkl", "checkpoint.t00000720.pkl.json"]
    assert ["removed" in row for row in route.receipt()["native_checkpoints"]] == [True, False]


def test_every_place_that_publishes_a_checkpoint_keeps_the_count():
    source = Path(checkpoint_io.__file__).parent
    # The engine-column drivers publish through checkpoint_io.CheckpointWriter, which keeps the count for them.
    for name, words, places in (("checkpoint_io.py", "keep_newest(target", 1),
                                ("drivers/run_cuda_v841_forecast.py", "checkpoint_writer.submit(", 1),
                                ("drivers/fullstep_lts_forecast_v841.py", "checkpoint_writer.submit(", 2),
                                ("drivers/samehost_forecast_v841.py", "checkpoint_writer.submit(", 1),
                                ("mpasphys/checkpoint_v842.py", "keep_newest(", 2),
                                ("mpasphys/moving_mpi_v842.py", "keep_newest(", 1)):
        assert (source / name).read_text(encoding="utf-8").count(words) == places, name


def test_the_writer_keeps_the_newest_of_the_checkpoints_a_run_asked_for(tmp_path, monkeypatch):
    monkeypatch.setenv(checkpoint_io.KEEP_ENV, "2")
    files: dict = {}
    writer = checkpoint_io.CheckpointWriter(tmp_path, files)
    for step in (10, 20, 30):
        assert writer.wanted(step, tmp_path / f"checkpoint.{step}.pkl")
        writer.submit(step, tmp_path / f"checkpoint.{step}.pkl", {"step": step})
    writer.close()
    assert sorted(path.name for path in tmp_path.glob("*.pkl")) == ["checkpoint.20.pkl", "checkpoint.30.pkl"]
    assert "removed" in files["10"] and "removed" not in files["30"]
