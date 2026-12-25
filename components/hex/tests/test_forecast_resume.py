"""A forecast goes on where it stopped, and nothing it made is removed.

THE BREAKAGE THIS PREVENTS: rerunning a country region removed its whole forecast folder, every finished hour and the
checkpoint included; a regional rerun refused its folder and asked for it to be removed; the forecast door refused its
own folder; a run named no checkpoint and so kept none; and a step that lost stability ended the forecast."""
import argparse
import json
import os
import pickle
import threading
from datetime import datetime
from pathlib import Path

import netCDF4
import pytest

from woof.hex import cli, country_door, forecast_resume as resume, regional_door, rolling_checkpoint as rolling

START = "2025-05-16_18:00:00"


def frame(folder, hour, minute=0):
    path = folder / f"history.2025-05-16_{18 + hour:02d}.{minute:02d}.00.nc"
    with netCDF4.Dataset(path, "w") as out:
        out.hour = hour
    return path


def checkpoint(folder, hour):
    path = folder / f"checkpoint.2025-05-16_{18 + hour:02d}.00.00.pkl"
    path.write_bytes(b"c%d" % hour)
    return path


@pytest.fixture
def run(tmp_path):
    """A forecast of 5 h that stopped after hour 3, with its checkpoint of hour 2; and its command."""
    init = tmp_path / "init.nc"
    init.write_bytes(b"start" * 1000)
    out = tmp_path / "forecast"
    command = ["forecast", "--mesh", "region", "--init", str(init), "--start-time", START, "--hours", "5",
               "--out", str(out), "--physics-suite", "hrrrv5", "--no-products"]
    arguments = cli.build_parser("forecast").parse_args(command)
    arguments._argv = command
    out.mkdir()
    (out / resume.REQUEST).write_text(json.dumps(resume.request_of(arguments)))
    for hour in range(4):
        frame(out, hour)
    checkpoint(out, 2)
    return argparse.Namespace(out=out, command=command, arguments=arguments, init=init)


def everything(folder):
    return sorted(path.read_bytes() for path in folder.parent.rglob("*") if path.is_file() and path.suffix in (".nc", ".pkl"))


# ------------------------------------------------------------------------------------------------ rolling files

def test_a_plain_run_takes_a_checkpoint_at_whole_hours_and_never_at_its_end():
    assert [int(at) for at in rolling.instants(0, 6 * 3600, 20)] == [3600 * h for h in range(1, 6)]
    assert [int(at) // 3600 for at in rolling.instants(0, 48 * 3600, 90)] == [6, 12, 18, 24, 30, 36, 42]
    assert [int(at) // 3600 for at in rolling.instants(7 * 3600, 12 * 3600, 20)] == [8, 9, 10, 11]
    assert rolling.instants(0, 3600, 20) == ()
    assert not rolling.enabled({rolling.ENV: "off"}) and rolling.enabled({})


def test_the_newest_whole_checkpoint_is_kept_and_only_files_it_wrote_go(tmp_path):
    mine = tmp_path / "checkpoint.asked.pkl"
    mine.write_bytes(b"asked for")
    held = rolling.Rolling(tmp_path)
    for hour in (1, 2, 3):
        path = tmp_path / f"checkpoint.2025-05-16_{18 + hour}.00.00.pkl"
        held.begin(path)
        path.write_bytes(b"c")
    assert sorted(path.name for path in tmp_path.glob("*.pkl")) == [
        "checkpoint.2025-05-16_20.00.00.pkl", "checkpoint.2025-05-16_21.00.00.pkl", "checkpoint.asked.pkl"]
    assert not held.admit(available=10, held=1 << 30, free=1 << 40)      # no host memory: skipped, the forecast goes on
    assert held.admit(available=1 << 40, held=1 << 30, free=1 << 40)


def test_a_cut_checkpoint_is_not_one_to_go_on_from(tmp_path):
    good, cut = checkpoint(tmp_path, 1), checkpoint(tmp_path, 2)
    cut.with_name(cut.name + ".json").write_text(json.dumps({"bytes": 999}))
    assert rolling.newest(tmp_path) == good


# ------------------------------------------------------------- an hour whose files the stop left unwritten

@pytest.mark.parametrize("cut", ["gone", "empty", "short", "no diag"])
def test_it_goes_on_from_the_checkpoint_before_an_hour_that_was_not_written(run, capsys, cut):
    """THE BREAKAGE THIS PREVENTS (25 Dec 2026, 3 km Iowa): Ctrl-C on the step of hour 2 ended the writer of its files, the
    checkpoint of hour 2 was sealed, and the forecast went on from it: 6 hours of output in place of 7."""
    checkpoint(run.out, 1)
    os.utime(run.out / "checkpoint.2025-05-16_19.00.00.pkl", (1, 1))
    (run.out / "history.2025-05-16_21.00.00.nc").unlink()
    last = run.out / "history.2025-05-16_20.00.00.nc"
    if cut == "gone":
        last.unlink()
    elif cut == "empty":
        last.write_bytes(b"")
    elif cut == "short":
        last.write_bytes(last.read_bytes()[:-20])
    else:
        for hour in (0, 1):
            (run.out / f"diag.2025-05-16_{18 + hour}.00.00.nc").write_bytes(frame(run.out, hour).read_bytes())
    assert resume.standing(run.out, resume.request_of(run.arguments))[1].name == "checkpoint.2025-05-16_19.00.00.pkl"
    assert resume.enter(run.arguments) is None
    assert run.arguments.restart_from.name == "checkpoint.2025-05-16_19.00.00.pkl"
    said = capsys.readouterr().err
    assert "the output of 2025-05-16 20:00Z was not finished" in said and "checkpoint of 2025-05-16 19:00Z" in said
    assert sorted(path.name for path in run.out.glob("history*.nc")) == [
        f"history.2025-05-16_{18 + hour}.00.00.nc" for hour in range(2)]


def test_with_no_checkpoint_before_the_unwritten_hour_it_runs_again_from_its_start(run, capsys):
    run.arguments.history_every_minutes = 60.0
    run.arguments._argv = [*run.command, "--history-every-minutes", "60"]
    (run.out / resume.REQUEST).write_text(json.dumps(resume.request_of(run.arguments)))
    for hour in (1, 2, 3):
        (run.out / f"history.2025-05-16_{18 + hour}.00.00.nc").unlink()     # one time of output is all there is
    before = everything(run.out)
    assert resume.standing(run.out, resume.request_of(run.arguments)) == ("stopped", None)
    assert resume.enter(run.arguments) is None and run.arguments.restart_from is None
    assert "it runs again from its start" in capsys.readouterr().err
    assert not run.out.exists() and everything(run.out) == before


def test_hours_their_owner_moved_away_send_no_forecast_back(run):
    rows = [json.dumps({"step": 180 * hour, "path": str(run.out / f"history.2025-05-16_{18 + hour}.00.00.nc")}) for hour in range(4)]
    (run.out / rolling.READY).write_text("\n".join(rows) + "\n")
    for hour in (1, 2, 3):
        (run.out / f"history.2025-05-16_{18 + hour}.00.00.nc").unlink()
    assert resume.standing(run.out, resume.request_of(run.arguments))[1].name == "checkpoint.2025-05-16_20.00.00.pkl"
    for path in run.out.glob("history*.nc"):
        path.unlink()
    assert rolling.newest_with_output(run.out)[0].name == "checkpoint.2025-05-16_20.00.00.pkl"


def test_a_checkpoint_between_two_outputs_is_gone_on_from(run):
    for hour in (1, 3):
        (run.out / f"history.2025-05-16_{18 + hour}.00.00.nc").unlink()     # output every 2 h, checkpoint at 3 h
    checkpoint(run.out, 3)
    assert resume.standing(run.out, resume.request_of(run.arguments))[1].name == "checkpoint.2025-05-16_21.00.00.pkl"


# --------------------------------------------------------------------------------------------- the same command again

def test_the_same_command_goes_on_from_its_checkpoint_and_keeps_every_hour(run, capsys):
    before = everything(run.out)
    assert resume.enter(run.arguments) is None
    assert run.arguments.restart_from.name == "checkpoint.2025-05-16_20.00.00.pkl"
    assert "continuing this forecast from its checkpoint of 2025-05-16 20:00Z" in capsys.readouterr().err
    assert sorted(path.name for path in run.out.glob("*.nc")) == [
        f"history.2025-05-16_{18 + hour}.00.00.nc" for hour in range(3)]
    assert (run.out / "earlier-attempt-1" / "history.2025-05-16_21.00.00.nc").is_file()
    assert everything(run.out) == before


def test_a_finished_forecast_is_said_to_be_and_a_longer_one_goes_on(run, capsys):
    frame(run.out, 4), frame(run.out, 5)
    resume.finished(run.arguments)
    assert resume.enter(run.arguments) == 0
    assert "this forecast is finished" in capsys.readouterr().err
    longer = cli.build_parser("forecast").parse_args([*run.command, "--hours", "9"])
    assert resume.enter(longer) is None and longer.restart_from is not None


def test_a_forecast_cut_short_is_not_recorded_as_finished(run):
    resume.finished(run.arguments)      # its last hour is 3 of 5
    assert "finished" not in json.loads((run.out / resume.REQUEST).read_text())


def test_another_start_or_other_physics_is_another_forecast(run):
    request = resume.request_of(run.arguments)
    assert resume.standing(run.out, request)[0] == "continue"
    other = cli.build_parser("forecast").parse_args([*run.command, "--physics-suite", "gfs_v17"])
    assert resume.standing(run.out, resume.request_of(other))[0] == "other"
    run.init.write_bytes(b"other" * 1000)
    assert resume.standing(run.out, resume.request_of(run.arguments))[0] == "other"


def test_a_named_step_is_shorter_while_the_forecast_recovers(monkeypatch):
    """Seen on a card: ``--dt 60`` lost stability, and the attempts said to be on 30 and 15 s steps ran 60 s ones."""
    from argparse import Namespace
    from fractions import Fraction
    from woof.hex.mpasphys.forecast_v842 import run_step
    monkeypatch.delenv(resume.LEG, raising=False)
    assert run_step(Namespace(dt="60"), 60.0) == 60 and run_step(Namespace(dt="row"), 18.0) == 18
    monkeypatch.setenv(resume.LEG, json.dumps({"divisor": 4}))
    assert resume.step_of(60.0) == 15.0
    assert run_step(Namespace(dt="60"), 15.0) == 15           # the door bound 15 s to the namelist
    assert run_step(Namespace(dt="0.1"), 0.025) == Fraction(1, 40)
    assert run_step(Namespace(dt=None), 4.5) == Fraction(9, 2)    # a step nobody named is the bound one, halved already


def test_a_door_knows_the_forecast_its_own_process_recorded(run, monkeypatch, capsys):
    """Seen on a card: the same regional command, and ``resume``, ran a stopped and a finished forecast again from the
    start. The forecast's process records its request after the command's defaults were filled in; the door asks before."""
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")
    cli._fold_stochastic_switches(run.arguments)
    cli._select_numerics(run.arguments)
    cli._credit_start_source(run.arguments)
    (run.out / resume.REQUEST).write_text(json.dumps(resume.request_of(run.arguments)))
    said = []
    assert resume.settle(run.command, said.append) is True
    assert said == [f"the forecast in {run.out} goes on from its checkpoint checkpoint.2025-05-16_20.00.00.pkl"]
    frame(run.out, 4), frame(run.out, 5)
    resume.finished(run.arguments)
    assert resume.settle(run.command, said.append) is False
    assert "is finished; it is kept" in said[-1]


def test_a_forecast_begun_by_an_earlier_release_goes_on_after_an_upgrade(run):
    """The record of an earlier release has no word for an option this one added; the same command is the same forecast."""
    record = json.loads((run.out / resume.REQUEST).read_text())
    record["forecast"].popitem()
    request = resume.request_of(run.arguments)
    assert resume._same(record, request)
    assert not resume._same(record, {**request, "forecast": {**request["forecast"], "added": "another"}})


def test_a_secret_never_reaches_the_folder(run, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_SOME_TOKEN", "do-not-write")
    monkeypatch.setenv("WOOF_HEX_ASYNC_HISTORY", "1")
    held = resume.request_of(run.arguments)["environment"]
    assert "WOOF_HEX_SOME_TOKEN" not in held and held["WOOF_HEX_ASYNC_HISTORY"] == "1"


# ------------------------------------------------------------------------------------------------------ the doors

class Status:
    log_path = None

    def __init__(self):
        self.notes = []

    def note(self, text):
        self.notes.append(text)


def country(run, tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(cli, "run_stage", lambda argv, env=None: ran.append(list(argv)) or 0)
    (tmp_path / "mesh-rows.json").write_text("{}")
    value = {"commands": {"forecast": run.command}, "paths": {"init": str(run.init)}}
    status = Status()
    result = country_door._run_stage("forecast", argparse.Namespace(work_dir=tmp_path), value, status)
    return ran, status, result


def test_a_country_rerun_keeps_its_hours_and_its_checkpoint(run, tmp_path, monkeypatch):
    before = everything(run.out)
    ran, status, _ = country(run, tmp_path, monkeypatch)
    assert everything(run.out) == before and ran == [run.command]
    assert "goes on from its checkpoint" in status.notes[0]


def test_a_country_rerun_of_a_finished_forecast_runs_nothing(run, tmp_path, monkeypatch):
    frame(run.out, 4), frame(run.out, 5)
    resume.finished(run.arguments)
    before = everything(run.out)
    ran, _, result = country(run, tmp_path, monkeypatch)
    assert ran == [] and result["returncode"] == 0 and everything(run.out) == before


def test_another_forecast_in_the_folder_moves_beside_it_whole(run, tmp_path, monkeypatch):
    before = everything(run.out)
    run.command[run.command.index("hrrrv5")] = "gfs_v17"
    ran, status, _ = country(run, tmp_path, monkeypatch)
    assert everything(run.out) == before and len(ran) == 1 and not run.out.exists()
    assert "moved to" in status.notes[0]


def test_a_stopped_forecast_with_no_checkpoint_starts_again_and_keeps_its_hours(run, tmp_path, monkeypatch):
    rolling.newest(run.out).unlink()
    before = everything(run.out)
    ran, status, _ = country(run, tmp_path, monkeypatch)
    assert len(ran) == 1 and not run.out.exists() and everything(run.out) == before
    assert "runs again from its start" in status.notes[0]


def test_a_regional_run_whose_boundary_hour_failed_keeps_its_hours(run, monkeypatch):
    monkeypatch.setattr(country_door, "stream_refusal", lambda ended: "init-source for lead 9 h exited 2")
    before = everything(run.out)
    assert regional_door._stream_stopped_forecast({"paths": {"forecast": str(run.out)}}, {})
    assert everything(run.out) == before


# --------------------------------------------------------------------------------------------------- woof hex resume

def test_resume_finds_the_forecast_and_runs_its_own_command(run, monkeypatch):
    ran = []
    monkeypatch.setattr(resume, "_run", lambda command, record: ran.append(list(command)) or 0)
    assert cli.main(["resume", str(run.out.parent), "--hours", "9"]) == 0
    command = ran[0]
    assert command[0] == "forecast" and command[-2:] == ["--hours", "9"] and command.count("--hours") == 1


def test_resume_runs_a_door_again_in_its_folder(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(resume, "_run", lambda command, record: ran.append(list(command)) or 0)
    argv = ["country", "--row", "kansas", "--cycle", "2025-05-16T18", "--work-dir", str(tmp_path / "w")]
    resume.record_door(argv, argparse.Namespace(command="country", work_dir=tmp_path / "w", stage="all"))
    assert not (tmp_path / "w").exists()       # a door that refuses before it starts its folder writes nothing
    from woof.hex.run_status import StatusWriter
    StatusWriter(tmp_path / "w", "country", stages=("prepare",))
    assert resume.run_resume(argparse.Namespace(run=str(tmp_path / "w"), hours=None)) == 0
    assert ran == [argv]


def test_resume_of_a_folder_with_no_forecast_says_so(tmp_path, capsys):
    assert cli.main(["resume", str(tmp_path)]) == 2
    assert "holds no forecast this release can continue" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------------- an unstable step

@pytest.fixture
def unstable(run, monkeypatch):
    monkeypatch.delenv(resume.LEG, raising=False)
    monkeypatch.delenv(resume.RECOVERY, raising=False)
    monkeypatch.setattr("woof.hex.numerics.mode", lambda: "default")
    monkeypatch.setattr(resume, "_step_seconds", 20.0)
    monkeypatch.setattr(resume, "_last_seconds", 3 * 3600.0 + 1200)
    monkeypatch.setattr(resume, "_next", None)
    monkeypatch.setenv(resume.LEG, "{}")
    return run


def refused():
    try:
        try:
            raise FloatingPointError("step 600 produced non-finite ['rho_u']")
        except FloatingPointError as cause:
            raise RuntimeError("the forecast driver stopped") from cause
    except RuntimeError as error:
        return error


def test_an_unstable_step_goes_back_to_the_checkpoint_on_half_the_step(unstable, capsys):
    assert resume.after_failure(unstable.arguments, refused())
    command = resume.next_command()
    assert command[-2:] == ["--restart-from", str(rolling.newest(unstable.out))] and command[:-2] == unstable.command
    assert resume.step_of(20.0) == 10.0
    assert resume.leg()["until"] == 4 * 3600.0
    line = capsys.readouterr().err.strip()
    assert line == ("woof hex: the forecast lost stability at 3 h 20 min; going back to 2 h and on, with steps of 10 s "
                    "instead of 20 s")
    # Past the trouble its checkpoint of hour 4 is there: back to its own step.
    checkpoint(unstable.out, 4)
    assert not resume.reached(3.9 * 3600) and resume.reached(4 * 3600)
    assert resume.after_leg(unstable.arguments)
    assert resume.next_command()[-1].endswith("checkpoint.2025-05-16_22.00.00.pkl") and resume.step_of(20.0) == 20.0


def by_hour(folder, hour, receipt=True):
    """The checkpoint of a route that names it by its forecast hour."""
    path = folder / f"checkpoint.f{hour:03d}.pkl"
    path.write_bytes(b"c%d" % hour)
    if receipt:
        path.with_name(path.name + ".json").write_text(json.dumps(
            {"bytes": path.stat().st_size, "valid_time": f"2025-05-16_{18 + hour:02d}:00:00"}))
    return path


@pytest.mark.parametrize("receipt", [True, False])
def test_a_checkpoint_named_by_its_hour_is_gone_back_to_and_on_from(unstable, capsys, receipt):
    # The regional route names its checkpoints so; their time was not read, and the forecast ended at the first
    # checkpoint after the trouble as if it were finished.
    rolling.newest(unstable.out).unlink()
    by_hour(unstable.out, 2, receipt)
    assert resume.after_failure(unstable.arguments, refused())
    assert resume.next_command()[-1].endswith("checkpoint.f002.pkl")
    assert "going back to 2 h and on" in capsys.readouterr().err
    by_hour(unstable.out, 4, receipt)
    assert resume.reached(4 * 3600) and resume.after_leg(unstable.arguments)
    assert resume.next_command()[-1].endswith("checkpoint.f004.pkl") and resume.step_of(20.0) == 20.0


@pytest.mark.parametrize("left", [True, False])
def test_a_recovery_with_no_checkpoint_at_its_end_still_goes_on(unstable, capsys, left):
    assert resume.after_failure(unstable.arguments, refused())
    resume.next_command()
    if not left:
        rolling.newest(unstable.out).unlink()
    assert resume.reached(4 * 3600) and resume.after_leg(unstable.arguments)
    command = resume.next_command()
    assert (command[-1].endswith("20.00.00.pkl") if left else command == unstable.command)
    assert resume.step_of(20.0) == 10.0 and resume.leg()["until"] is None
    assert "with steps of 10 s to its end" in capsys.readouterr().err
    assert unstable.out.exists() == left


def test_a_resumed_leg_that_loses_stability_again_keeps_the_shorter_step(unstable, capsys, monkeypatch):
    # Seen on a card: back on its own 60 s step from the checkpoint of 2 h, the region lost stability at 2 h 03 min on
    # the resumed (cycling) route, which records no step boundary, and the forecast ended there.
    from woof.hex.forecast_stop import ForecastStopped
    assert resume.after_failure(unstable.arguments, refused())
    resume.next_command()
    checkpoint(unstable.out, 4)
    assert resume.reached(4 * 3600) and resume.after_leg(unstable.arguments)
    resume.next_command()
    monkeypatch.setattr(resume, "_last_seconds", None)      # the resumed process
    monkeypatch.setattr(resume, "_step_seconds", None)
    stopped = ForecastStopped("the forecast went unstable at forecast hour 4.05 (step 729)",
                              {"model_seconds": 4.05 * 3600, "dt_seconds": 20.0})
    assert resume.after_failure(unstable.arguments, stopped)
    assert resume.next_command()[-1].endswith("22.00.00.pkl")
    assert resume.step_of(20.0) == 10.0 and resume.leg()["until"] is None
    assert "with steps of 10 s instead of 20 s to its end" in capsys.readouterr().err


def test_the_same_place_again_halves_again_from_further_back_then_stops(unstable, capsys):
    checkpoint(unstable.out, 3)
    assert resume.after_failure(unstable.arguments, refused())
    assert resume.next_command()[-1].endswith("21.00.00.pkl")
    assert resume.after_failure(unstable.arguments, refused())
    assert resume.next_command()[-1].endswith("20.00.00.pkl") and resume.step_of(20.0) == 5.0
    assert not resume.after_failure(unstable.arguments, refused())
    assert "it stops here" in capsys.readouterr().err


def test_an_unstable_first_hour_starts_again_on_half_the_step(unstable, monkeypatch):
    rolling.newest(unstable.out).unlink()
    monkeypatch.setattr(resume, "_last_seconds", 1500.0)
    before = everything(unstable.out)
    assert resume.after_failure(unstable.arguments, refused())
    assert resume.next_command() == unstable.command and resume.step_of(20.0) == 10.0
    assert not unstable.out.exists() and everything(unstable.out) == before


def test_what_is_not_an_unstable_step_ends_the_run(unstable, monkeypatch):
    assert not resume.after_failure(unstable.arguments, OSError("No space left on device"))
    monkeypatch.setattr("woof.hex.numerics.mode", lambda: "strict")
    assert not resume.after_failure(unstable.arguments, refused())
    monkeypatch.setattr("woof.hex.numerics.mode", lambda: "default")
    monkeypatch.setenv(resume.RECOVERY, "off")
    assert not resume.after_failure(unstable.arguments, refused())


# ---------------------------------------------------------------------------------------------- the writer beside the steps

def test_a_checkpoint_is_written_beside_the_steps_and_hashed_once(tmp_path, monkeypatch):
    from woof.hex import checkpoint_io
    gate, begun, files = threading.Event(), threading.Event(), {}
    real = checkpoint_io.write_checkpoint

    def slow(path, payload):
        begun.set()
        assert gate.wait(20)
        return real(path, payload)

    monkeypatch.setattr(checkpoint_io, "write_checkpoint", slow)
    writer = checkpoint_io.CheckpointWriter(tmp_path, files, rolling_steps=(7,))
    target = tmp_path / "checkpoint.2025-05-16_19.00.00.pkl"
    assert writer.wanted(7, target)
    writer.submit(7, target, {"x": 1}, prepare=lambda held: held.update(y=2))
    assert begun.wait(20) and not target.exists()     # the caller is back while the file is still to be written
    gate.set()
    writer.close()
    assert pickle.loads(target.read_bytes()) == {"x": 1, "y": 2}
    import hashlib
    assert files["7"]["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()


def test_a_rolling_checkpoint_that_cannot_be_written_does_not_end_the_run_and_an_asked_one_does(tmp_path, monkeypatch, capsys):
    from woof.hex import checkpoint_io

    def full(path, payload):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpoint_io, "write_checkpoint", full)
    writer = checkpoint_io.CheckpointWriter(tmp_path, {}, rolling_steps=(7,))
    assert writer.wanted(7, tmp_path / "a.pkl")
    writer.submit(7, tmp_path / "a.pkl", {})
    writer.close()
    assert "could not be written" in capsys.readouterr().err
    writer = checkpoint_io.CheckpointWriter(tmp_path, {})
    writer.submit(8, tmp_path / "b.pkl", {})
    with pytest.raises(OSError):
        writer.close()


# ------------------------------------------------------------------------------------------------- a changed step

def test_a_column_seams_payload_is_counted_in_the_new_step_and_nothing_else_moves():
    from woof.hex.cuda_arwen_physics_v841 import at_this_step
    words = {"dt": 20.0, "stepra": 45, "stepbl": 1, "stepcu": 1, "n_columns": 9}
    payload = {"identity": {"constructor_identity_sha256": "a", "arwen_commit": "x"},
               "seam": {"identity": words, "arrays": {}, "scalars": {"step_index": 360, "elapsed_seconds": 7200.0}}}
    seam = argparse.Namespace(_identity={**words, "dt": 10.0, "stepra": 90})
    moved = at_this_step(payload, seam, {"constructor_identity_sha256": "b"})
    assert moved["seam"]["scalars"]["step_index"] == 720 and moved["seam"]["identity"] == seam._identity
    assert moved["identity"] == {"constructor_identity_sha256": "b", "arwen_commit": "x"}
    assert at_this_step(payload, argparse.Namespace(_identity=dict(words)), {}) is payload
    other = argparse.Namespace(_identity={**words, "dt": 10.0, "n_columns": 8})
    assert at_this_step(payload, other, {}) is payload      # refused by the identity checks, as before


def test_a_checkpoint_stands_at_a_whole_step_of_the_new_clock():
    from woof.hex.drivers.run_cuda_v841_forecast import step_at_this_dt
    assert step_at_this_dt({"step": 180, "dt_seconds": 20.0}, 10.0) == 360
    with pytest.raises(ValueError):
        step_at_this_dt({"step": 1, "dt_seconds": 20.0}, 15.0)


# ---------------------------------------------------------------------- the second attempt's scratch folder

def test_the_next_image_of_a_process_takes_over_its_own_scratch_folder(tmp_path):
    """``go_on`` replaces the process image and keeps its number and start time, by which a scratch folder names its
    owner: seen on a card, the second attempt refused the first one's folder as a live run's and the forecast ended."""
    import os
    import subprocess
    import sys
    work = tmp_path / "scratch"
    script = (
        "import os, sys\n"
        "from woof.hex.run_owner import claim_directory, reclaim_dead_directory\n"
        "folder, leg = sys.argv[1], sys.argv[2]\n"
        "if leg == 'first':\n"
        "    claim_directory(folder)\n"
        "    open(os.path.join(folder, 'old'), 'w').close()\n"
        "    os.execv(sys.executable, [sys.executable, '-c', sys.argv[3], folder, 'second', ''])\n"
        "reclaim_dead_directory(folder)\n"
        "assert not os.path.exists(folder)\n"
        "claim_directory(folder)\n"
        "try:\n"
        "    reclaim_dead_directory(folder)\n"
        "except FileExistsError:\n"
        "    print('kept while in use')\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"),
                                                        os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", script, str(work), "first", script], capture_output=True, text=True,
                          env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "kept while in use"


def test_a_recovery_on_several_cards_says_it_keeps_the_shorter_step_to_the_end(unstable, capsys, monkeypatch):
    """A region on two cards ran all its hours on the halved step while its line read as if it would go back
    (card, 21 Dec 2026): the ranks' step loop has no leg end, so the line says "to its end" and no leg end is set."""
    monkeypatch.setattr(resume, "_on_ranks", False)
    resume.on_ranks()
    assert resume.after_failure(unstable.arguments, refused())
    assert resume.leg()["until"] is None and resume.step_of(20.0) == 10.0
    assert capsys.readouterr().err.strip().endswith("with steps of 10 s instead of 20 s to its end")
    assert not resume.reached(4 * 3600)
