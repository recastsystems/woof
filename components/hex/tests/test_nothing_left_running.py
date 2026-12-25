"""A hex command leaves nothing running that was not asked for, and a scoring that was asked for says its size first,
keeps only what the score still needs and stops when the disk is short.

THE BREAKAGE (public recast-woof 1.2.11, 24 Dec 2026): `woof hex global --row global-120km`, the README's line, ended
with exit 0 and left `woof.hex.observation_scorecard watch` running. It fetched about 2 GB a minute, kept every file until
the last hour was scored and never looked at the free space.
Host-only: stand-in processes and a local web server; no archive is read."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import http.server
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from woof.hex import country_door, global_door, observation_scorecard as oc
from woof.hex.cli import build_parser

START = datetime(2026, 10, 11, 12, tzinfo=timezone.utc)
NOW = datetime(2026, 12, 24, 13, tzinfo=timezone.utc)
GLOBE = {"west": -180.0, "south": -90.0, "east": 180.0, "north": 90.0}
GB = 10 ** 9


def _frames(folder, hours, start=START):
    return [{"valid_time": oc.stamp(start + timedelta(hours=h)), "history": str(folder / f"h{h:03d}.nc")} for h in hours]


def _config(**more):
    return {"start": oc.stamp(START), "init": "init.nc", "grid": "grid.nc", "region": GLOBE, "references": oc.REFERENCES,
            "thresholds_mm": [1.0], "widths_km": [30.0], "qpe_product": oc.QPE, "grib_parameters": {},
            "sonde_sources": list(oc.SONDE_SOURCES), **more}


# ---- nothing is left running -------------------------------------------------------------------------------------
def _finished_forecast(tmp_path, monkeypatch):
    run = tmp_path / "forecast"
    run.mkdir()
    for hour in ("12", "13"):
        (run / f"cuda-history.2026-10-11_{hour}.00.00.nc").write_bytes(b"history inventory fixture")
    (tmp_path / "init.nc").write_bytes(b"start")
    settings = tmp_path / "observation-scorecard.config.json"
    settings.write_text(json.dumps({"region": GLOBE}), encoding="utf-8")
    monkeypatch.setenv("WOOF_HEX_OBSERVATION_CONFIG", str(settings))
    monkeypatch.delenv(oc.SCORING_ENV, raising=False)
    started = []

    class Child:
        pid = 4242

    monkeypatch.setattr(oc.subprocess, "Popen", lambda argv, **kw: started.append(list(map(str, argv))) or Child())
    return run, settings, started


def test_a_finished_forecast_starts_no_process_and_says_how_to_score_it(tmp_path, monkeypatch, capsys):
    run, _, started = _finished_forecast(tmp_path, monkeypatch)
    result = oc.forecast_hook(run, init=tmp_path / "init.nc", grid=tmp_path / "grid.nc", start="2026-10-11_12:00:00")
    assert started == []
    assert result["status"] == "SKIPPED"
    assert not (run / ".keep").exists() and not (run / "observation-scorecard/pending-init.nc").exists()
    said = capsys.readouterr().out
    assert "nothing left running" in said and f"woof hex score {run}" in said and "to download" in said
    # `woof hex score RUN` alone then scores with this run's own settings: the whole globe, not the CONUS default.
    config, _ = oc.discover(run)
    assert config["region"] == GLOBE and config["init"] == str(tmp_path / "init.nc")


def test_the_background_scorer_needs_its_switch_and_says_what_it_does(tmp_path, monkeypatch, capsys):
    run, _, started = _finished_forecast(tmp_path, monkeypatch)
    monkeypatch.setenv(oc.SCORING_ENV, "background")
    result = oc.forecast_hook(run, init=tmp_path / "init.nc", grid=tmp_path / "grid.nc", start="2026-10-11_12:00:00")
    assert result["status"] == "QUEUED" and len(started) == 1 and "watch" in started[0]
    said = capsys.readouterr().err
    assert "pid 4242" in said and "to download" in said and "`kill 4242` stops it" in said


@pytest.mark.parametrize(("extra", "scored"), [([], False), (["--score"], True), (["--stage", "score"], True),
                                               (["--score", "--skip", "score"], False)])
def test_a_global_run_is_scored_only_when_asked(tmp_path, extra, scored):
    args = build_parser().parse_args(["global", "--row", "global-120km", "--cycle", "2026-10-11T12", "--work-dir",
                                      str(tmp_path), *extra])
    assert ("score" in global_door._stage_list(args)) is scored


def test_a_country_run_offers_the_same_switch(tmp_path):
    line = ["country", "--row", "philippines", "--cycle", "2026-10-11T12", "--work-dir", str(tmp_path)]
    assert build_parser().parse_args(line).score is False
    assert build_parser().parse_args([*line, "--score"]).score is True


def test_a_door_scores_inside_the_command_and_a_failed_scoring_does_not_fail_the_run(tmp_path, monkeypatch):
    run, settings, started = _finished_forecast(tmp_path, monkeypatch)
    lines = []

    def score(folder, *, config, say, **kw):
        say("size and time")
        assert folder == run and config["region"] == GLOBE
        return {"status": "PARTIALLY_MEASURED", "measured_metrics": 12}
    monkeypatch.setattr(oc, "score", score)
    result = oc.door_scorecard(run, settings, say=lines.append)
    assert (result["status"], result["measured_metrics"], lines) == ("PARTIALLY_MEASURED", 12, ["size and time"])
    monkeypatch.setattr(oc, "score", lambda *a, **k: (_ for _ in ()).throw(ValueError("no history frames")))
    result = oc.door_scorecard(run, settings)
    assert result["status"] == "NOT_MEASURED" and "no history frames" in result["note"]
    assert "no history frames" in oc.stages_done_text(["forecast", "score"], result)
    assert started == []


def test_a_door_that_was_not_asked_to_score_ends_with_how_to(tmp_path, monkeypatch, capsys):
    run, settings, started = _finished_forecast(tmp_path, monkeypatch)
    (tmp_path / "command.json").write_text(json.dumps({"command": [
        "--init", str(tmp_path / "init.nc"), "--grid", str(tmp_path / "grid.nc"), "--start-time", "2026-10-11_12:00:00"]}))
    line = oc.say_unscored("global", run, settings)      # a route without the hook: the record is written here
    assert line.startswith("woof hex global: done, nothing is left running;") and f"woof hex score {run}" in line
    assert capsys.readouterr().out.strip().splitlines()[-1] == line and started == []


# ---- size and time beforehand -------------------------------------------------------------------------------------
def test_the_size_of_a_24_hour_scoring_is_said_from_the_files_it_fetches(tmp_path):
    cost = oc.score_cost(_config(), _frames(tmp_path, range(25)), now=NOW, workers=4)
    # GFS f000 to f024 and four later analyses, IFS f000 to f024 by three hours and four analyses, one hour of rain each,
    # and one radiosonde archive.
    expected = 29 * 55_000_000 + 13 * 36_000_000 + 24 * oc.RAIN_HOUR_BYTES[0] + oc.SNAPSHOT_BYTES[0]
    assert cost["frames"] == 25 and cost["download_bytes"] == expected and cost["unknown_files"] == 0
    everything = sum(value[1] for index in range(25) for value in
                     oc.frame_objects(index, _frames(tmp_path, range(25)), _config(), START).values())
    assert cost["disk_bytes"] < everything / 3
    text = oc.cost_text(cost)
    assert "25 hours" in text and "GB to download" in text and "on the disk at a time" in text and "minutes" in text


def test_hours_that_have_not_happened_are_not_counted(tmp_path):
    cost = oc.score_cost(_config(), _frames(tmp_path, range(25)), now=START + timedelta(hours=6, minutes=30), workers=4)
    assert cost["frames"] == 7 and cost["future_frames"] == 18
    assert "18 later hours have not happened yet" in oc.cost_text(cost)


def test_a_reference_of_unknown_size_is_said_to_be_unknown(tmp_path):
    row = {"label": "own", "model": "own", "source": "aws", "role": "forecast"}
    cost = oc.score_cost(_config(references=[row]), _frames(tmp_path, range(3)), now=NOW, workers=1)
    assert cost["unknown_files"] == 3 and "3 reference files whose size is not known" in oc.cost_text(cost)


# ---- the pass keeps only what a later hour still reads, and stops on a short disk -----------------------------------
def _pass(tmp_path, monkeypatch, hours, *, size=1_000_000, free=None, workers=1):
    """score() on stand-in frames: every fetch writes ``size`` bytes. Returns the run, the commands, the bytes on the
    disk seen at each native scoring and the lines it said."""
    run = tmp_path / "forecast"
    run.mkdir()
    native = tmp_path / "hex_obs_scorecard"
    native.write_bytes(b"stand-in binary")
    frames = _frames(run, hours)
    for frame in frames:
        Path(frame["history"]).write_bytes(b"forecast")
    monkeypatch.setattr(oc, "discover", lambda folder, given=None: (_config(run=str(run)), frames))
    monkeypatch.setattr(oc, "binary", lambda name: str(native if name == "hex_obs_scorecard" else tmp_path / name))
    monkeypatch.setenv("WOOF_HEX_SCORE_WORKERS", str(workers))
    seen, on_disk, said = [], [], []

    def held():
        total = 0
        for path in (run / "observation-scorecard").rglob("*"):
            try:
                total += path.stat().st_size if path.is_file() and any(p.startswith(".inputs-") for p in path.parts) else 0
            except FileNotFoundError:          # another hour's file, deleted between the listing and the look
                pass
        return total
    monkeypatch.setattr(oc, "free_bytes", (lambda path: free(held(), seen)) if free else (lambda path: 10 ** 13))

    def process(self, argv, **kw):
        argv = list(map(str, argv))
        seen.append(argv)
        out = {}
        if "--abi" in argv:
            return subprocess.CompletedProcess(argv, 0, "gpuwm-hex.native-observation-score/v1\n", "")
        if "--footprint" in argv:
            out = {"limited_area": False}
        elif Path(argv[0]).name == "rw_fetch":
            target = Path(argv[argv.index("--out") + 1]) / "gfs.grib2"
            target.write_bytes(b"g" * size)
            out = {"files": [{"path": str(target)}]}
        elif "fetch-records" in argv or "--fetch-input" in argv:
            Path(argv[argv.index("fetch-records") + 3 if "fetch-records" in argv else 3]).write_bytes(b"i" * size)
        elif len(argv) == 3 and argv[1].endswith(".json") and "request-" in argv[1]:
            on_disk.append(held())
            request = json.loads(Path(argv[1]).read_text())
            for row in request["references"]:
                assert all(Path(row[k]).is_file() for k in ("path", "previous_path", "static_path") if k in row), row
            assert all(Path(row["path"]).is_file() for row in request.get("rain", []))
            Path(argv[2]).write_text(json.dumps({"provenance": {}, "paired": [], "failures": [], "metrics": [
                {"source": "asos", "quantity": "temperature", "label": "hex", "level_hpa": 0, "status": "MEASURED",
                 "rmse": 1.0, "bias": 0.0, "n": 5}]}))
        return subprocess.CompletedProcess(argv, 0, json.dumps(out), "")

    def radar(request, row, box, folder, **kw):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "field.obspack").write_bytes(b"r" * size)
        (folder / "grid.geopack").write_bytes(b"c" * size)
        return {"path": str(folder / "field.obspack"), "grid_path": str(folder / "grid.geopack")}
    from woof import verification_visuals
    monkeypatch.setattr(verification_visuals, "fetch_radar", radar)
    monkeypatch.setattr(oc.Commands, "_process", process)
    monkeypatch.setattr(oc, "acquire_surface", lambda *a, **k: "surface.csv")
    monkeypatch.setattr(oc, "acquire_sondes", lambda *a, **k: "sondes.csv")
    return run, seen, on_disk, said


def test_each_file_goes_after_the_last_hour_that_reads_it_and_is_fetched_once(tmp_path, monkeypatch):
    run, seen, on_disk, said = _pass(tmp_path, monkeypatch, range(25))
    card = oc.score(run, budget=60, say=said.append)
    assert "error" not in card and len(on_disk) == 25
    # One hour reads its own files, the ones three hours before it and the first IFS file: a dozen, not the run's 100.
    assert max(on_disk) < 20 * 1_000_000, max(on_disk)
    assert not list((run / "observation-scorecard").glob(".inputs-*"))
    fetched = [tuple(a[a.index("--date"):a.index("--hours") + 2]) for a in seen if Path(a[0]).name == "rw_fetch"]
    assert len(fetched) == len(set(fetched))                      # deleted files are never fetched again
    assert "25 hours" in said[0] and "to download" in said[0] and said[-1].endswith("(25 of 25)")
    assert len(card["deleted_files"]) >= 75 and all(row["bytes"] for row in card["deleted_files"])


def test_a_disk_without_room_is_said_before_anything_is_fetched(tmp_path, monkeypatch):
    run, seen, on_disk, said = _pass(tmp_path, monkeypatch, range(25), free=lambda held, seen: oc.SCORE_FREE_BYTES + 10 ** 6)
    card = oc.score(run, budget=60, say=said.append)
    assert not [a for a in seen if Path(a[0]).name == "rw_fetch" or "fetch-records" in a]
    assert card["status"] == "NOT_MEASURED" and "nothing was fetched" in card["error"] and "Make room" in card["error"]
    assert said[-1] == card["error"]


def test_a_disk_that_fills_stops_the_scoring_and_keeps_the_hours_already_scored(tmp_path, monkeypatch):
    def free(held, seen):
        scored = sum("request-" in a[1] for a in seen if len(a) == 3)
        return 10 ** 13 if scored < 5 else oc.SCORE_FREE_BYTES - 1
    run, seen, on_disk, said = _pass(tmp_path, monkeypatch, range(25), free=free)
    card = oc.score(run, budget=60, say=said.append)
    measured = {row["valid_time"] for row in card["metrics"] if row["status"] == "MEASURED"}
    assert len(measured) == 5 and card["status"] == "PARTIALLY_MEASURED"
    assert "free" in card["error"] and "its downloaded files are deleted" in card["error"]
    assert {row["valid_time"] for row in card["metrics"]} == {f["valid_time"] for f in _frames(run, range(25))}
    assert not list((run / "observation-scorecard").glob(".inputs-*"))


def test_ctrl_c_keeps_the_hours_already_scored(tmp_path, monkeypatch):
    run, seen, on_disk, said = _pass(tmp_path, monkeypatch, range(25))
    lines = []

    def say(line):
        lines.append(line)
        if "(5 of 25)" in line:
            signal.raise_signal(signal.SIGINT)
    # A test run a shell started with & ignores Ctrl-C from its start.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            oc.score(run, budget=60, say=say)
    finally:
        signal.signal(signal.SIGINT, before)
    card = json.loads((run / "observation-scorecard/scorecard.json").read_text())
    measured = {row["valid_time"] for row in card["metrics"] if row["status"] == "MEASURED"}
    assert 5 <= len(measured) < 25 and card["status"] == "PARTIALLY_MEASURED" and "stopped" in card["error"]
    assert "stopped" in lines[-1] and not list((run / "observation-scorecard").glob(".inputs-*"))


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads the process list of Linux")
def test_a_plain_kill_ends_the_downloads_too_and_deletes_their_files(tmp_path):
    run = tmp_path / "forecast"
    run.mkdir()
    (run / "h000.nc").write_bytes(b"forecast")
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\ncase \"$1\" in\n--abi) echo gpuwm-hex.native-observation-score/v1;;\n"
                    "--footprint) echo '{\"limited_area\": false}';;\n*) exec sleep 97;;\nesac\n")
    tool.chmod(0o755)
    program = tmp_path / "program.py"
    program.write_text(f"""
from pathlib import Path
from {oc.__name__.rpartition('.')[0]} import observation_scorecard as oc
frames = [{{"valid_time": "2026-10-11T12:00:00Z", "history": {str(run / 'h000.nc')!r}}}]
config = {_config(run=str(run))!r}
oc.discover = lambda folder, given=None: (config, frames)
oc.binary = lambda name: {str(tool)!r}
oc.score({str(run)!r}, budget=90)
""")
    source = str(Path(oc.__file__).parents[oc.__name__.count(".")])
    scorer = subprocess.Popen([sys.executable, str(program)], stderr=subprocess.PIPE, text=True,
                              env=dict(os.environ, PYTHONPATH=os.pathsep.join([source, os.environ.get("PYTHONPATH", "")])))

    def children():
        found = []
        for entry in Path("/proc").iterdir():
            try:
                if entry.name.isdigit() and int((entry / "stat").read_text().rpartition(")")[2].split()[1]) == scorer.pid:
                    found.append(int(entry.name))
            except (OSError, ValueError, IndexError):
                continue
        return found
    mine = []
    try:
        until = time.monotonic() + 30
        while time.monotonic() < until and not any("sleep" in _words(p) for p in mine):
            time.sleep(0.1)
            mine = children()
        assert any("sleep" in _words(p) for p in mine), scorer.stderr.read() if scorer.poll() is not None else "no download seen"
        scorer.terminate()
        assert scorer.wait(timeout=20) in (143, -15)
        time.sleep(0.3)
        assert [p for p in mine if "sleep" in _words(p)] == []
        assert not list((run / "observation-scorecard").glob(".inputs-*"))
        assert "stopped" in json.loads((run / "observation-scorecard/scorecard.json").read_text())["error"]
    finally:
        scorer.kill()
        for pid in mine:
            if "sleep 97" in _words(pid):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads the process list of Linux")
def test_the_printed_kill_takes_away_what_the_background_scorer_held(tmp_path, monkeypatch, capsys):
    run = tmp_path / "forecast"
    run.mkdir()
    (run / "cuda-history.2026-10-11_12.00.00.nc").write_bytes(b"history inventory fixture")
    (tmp_path / "init.nc").write_bytes(b"start")
    settings = tmp_path / "observation-scorecard.config.json"
    settings.write_text(json.dumps({"region": GLOBE, "observation_delay_hours": 10 ** 6}))      # it waits, it fetches nothing
    monkeypatch.setenv(oc.SCORING_ENV, "background")
    source = str(Path(oc.__file__).parents[oc.__name__.count(".")])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([source, os.environ.get("PYTHONPATH", "")]))
    pid = oc.forecast_hook(run, init=tmp_path / "init.nc", grid=tmp_path / "grid.nc", start="2026-10-11_12:00:00",
                           config_path=settings)["pid"]
    pin = run / "observation-scorecard/pending-init.nc"
    try:
        assert f"`kill {pid}` stops it" in capsys.readouterr().err and pin.exists() and (run / ".keep").exists()
        until = time.monotonic() + 30
        while time.monotonic() < until:              # until it has taken SIGTERM over
            caught = next(line for line in Path(f"/proc/{pid}/status").read_text().splitlines() if line.startswith("SigCgt"))
            if int(caught.split()[1], 16) >> (signal.SIGTERM - 1) & 1:
                break
            time.sleep(0.05)
        os.kill(pid, signal.SIGTERM)
        assert os.waitpid(pid, 0)[1] >> 8 == 143
        assert not pin.exists() and not (run / ".keep").exists() and (tmp_path / "init.nc").exists()
    except BaseException:
        os.kill(pid, signal.SIGKILL)
        raise


def test_a_kill_that_a_library_swallowed_still_ends_the_scoring(tmp_path, monkeypatch):
    """A `kill` while the scorer loaded its libraries was lost in one of them: it went on, deaf to a second one."""
    run, seen, on_disk, said = _pass(tmp_path, monkeypatch, range(3))
    found = oc.discover

    def swallowed(*a, **k):
        try:
            signal.raise_signal(signal.SIGTERM)
        except BaseException:
            pass
        return found(*a, **k)
    monkeypatch.setattr(oc, "discover", swallowed)
    before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(SystemExit) as ended:
            oc.score(run, budget=60, say=said.append)
    finally:
        signal.signal(signal.SIGTERM, before)
    assert ended.value.code == 143 and not on_disk and not oc._STOP_ASKED


def test_ctrl_c_on_the_command_ends_without_a_traceback(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "score", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    args = build_parser().parse_args(["score", str(tmp_path)])
    assert args.handler(args) == 130


def test_ctrl_c_on_a_door_that_scores_ends_in_one_line(monkeypatch, capsys):
    import woof.hex.cli
    from woof.components import dispatch_component
    monkeypatch.setattr(woof.hex.cli, "main", lambda argv: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert dispatch_component(["hex", "global", "--stage", "score"]) == 130
    said = capsys.readouterr().err
    assert "woof hex global: interrupted (Ctrl-C)" in said and "Traceback" not in said


def _words(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""


def test_the_line_that_scores_a_run_can_be_pasted_when_its_folder_has_a_space(tmp_path):
    import shlex
    cost = oc.score_cost(_config(), _frames(tmp_path, range(3)), now=NOW, workers=1)
    line = oc.how_to_score(tmp_path / "my run/forecast", cost).partition("forecasts: ")[2].partition(" (")[0]
    assert shlex.split(line)[-1] == str(tmp_path / "my run/forecast")


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads the process list of Linux")
def test_a_plain_kill_of_the_command_ends_the_forecast_it_runs(tmp_path):
    """`kill` of `woof hex global` ended the door alone: the forecast it had started went on and held the card."""
    stage = tmp_path / "stage"          # stands for the forecast's own process: it loads the package, then works
    stage.write_text(f"#!{sys.executable}\nimport os, time\nimport woof\n"
                     f"open({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid()))\ntime.sleep(97)\n")
    stage.chmod(0o755)
    source = str(Path(oc.__file__).parents[oc.__name__.count(".")])
    door = subprocess.Popen([sys.executable, "-c", "import sys\nfrom woof.hex import cli\n"
                             f"sys.executable = {str(stage)!r}\ncli.run_stage(['forecast'])"],
                            env=dict(os.environ, PYTHONPATH=os.pathsep.join([source, os.environ.get("PYTHONPATH", "")])))
    pid = 0
    try:
        until = time.monotonic() + 60
        while time.monotonic() < until and not (tmp_path / "pid").is_file():
            time.sleep(0.1)
        time.sleep(0.2)
        pid = int((tmp_path / "pid").read_text())
        door.terminate()
        assert door.wait(timeout=20) != 0
        until = time.monotonic() + 15
        while time.monotonic() < until and "stage" in _words(pid):
            time.sleep(0.1)
        assert "stage" not in _words(pid), "the forecast went on after its command had ended"
    finally:
        door.kill()
        if pid and "stage" in _words(pid):
            os.kill(pid, signal.SIGKILL)


def test_a_later_scoring_keeps_the_settings_of_the_run(tmp_path, monkeypatch):
    run, _, _ = _finished_forecast(tmp_path, monkeypatch)
    oc.forecast_hook(run, init=tmp_path / "init.nc", grid=tmp_path / "grid.nc", start="2026-10-11_12:00:00")
    given = tmp_path / "mine.json"
    given.write_text(json.dumps({"igra2_fetch_timeout_seconds": 900}))
    used = []
    monkeypatch.setattr(oc, "score", lambda folder, *, config, **kw: used.append(config) or {"status": "MEASURED", "measured_metrics": 1})
    args = build_parser().parse_args(["score", str(run), "--config", str(given)])
    assert args.handler(args) == 0
    assert used[0]["region"] == GLOBE and used[0]["igra2_fetch_timeout_seconds"] == 900
    # After a background scorer has finished, its own link to the init is gone; the run's init is read instead.
    saved = run / "observation-scorecard/configuration.json"
    settings = json.loads(saved.read_text())
    settings["init"] = settings["owned_init_pin"] = str(run / "observation-scorecard/pending-init.nc")
    saved.write_text(json.dumps(settings))
    (run / "forecast-receipt.json").write_text(json.dumps({
        "init": {"path": str(tmp_path / "init.nc")}, "mesh": {"grid": "grid.nc", "name": "m"},
        "schedule": {"start_time": "2026-10-11_12:00:00"}}))
    config, _ = oc.discover(run)
    assert config["init"] == str(tmp_path / "init.nc") and config["region"] == GLOBE and "owned_init_pin" not in config


def test_a_run_of_an_earlier_version_is_scored_with_the_selected_messages(tmp_path, monkeypatch):
    run, _, _ = _finished_forecast(tmp_path, monkeypatch)
    oc.forecast_hook(run, init=tmp_path / "init.nc", grid=tmp_path / "grid.nc", start="2026-10-11_12:00:00")
    saved = run / "observation-scorecard/configuration.json"
    settings = json.loads(saved.read_text())
    added = {"file_bytes", "cycle_hours", "lead_step_hours", "index_select"}
    own = {"label": "own", "model": "own", "source": "aws", "role": "forecast"}
    settings["references"] = [{k: v for k, v in row.items() if k not in added} for row in settings["references"]] + [own]
    saved.write_text(json.dumps(settings))
    config, _ = oc.discover(run)
    assert config["references"] == [*oc.REFERENCES, own]


def test_a_short_disk_scores_fewer_hours_at_once_instead_of_refusing(tmp_path, monkeypatch):
    one = oc.score_cost(_config(), _frames(tmp_path, range(25)), workers=1)["disk_bytes"]
    many = oc.score_cost(_config(), _frames(tmp_path, range(25)), workers=8)["disk_bytes"]
    assert one < many
    run, seen, on_disk, said = _pass(tmp_path, monkeypatch, range(25), workers=8,
                                     free=lambda held, seen: oc.SCORE_FREE_BYTES + one + 500_000_000)
    card = oc.score(run, budget=60, say=said.append)
    assert "error" not in card and card["cost"]["workers"] < 8 and len(on_disk) == 25


def test_a_running_download_is_ended_when_the_scoring_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "free_bytes", lambda path: 10 ** 13)
    commands = oc.Commands(tmp_path, 60, 60)
    threading.Timer(0.5, commands.halt, ("the scoring was stopped",)).start()
    began = time.monotonic()
    with pytest.raises(oc.ScoringStopped, match="was stopped"):
        commands.run([sys.executable, "-c", "import time; time.sleep(30)"], json_output=False)
    assert time.monotonic() - began < 10
    with pytest.raises(oc.ScoringStopped):                        # and no other command starts
        commands.run([sys.executable, "-c", "print(1)"], json_output=False)


def test_a_link_to_a_deleted_grid_still_stands_for_the_same_bytes(tmp_path):
    commands = oc.Commands(tmp_path, 60, 60)
    grids = []
    for hour in range(3):
        grid = tmp_path / f"hour{hour}" / "grid.geopack"
        grid.parent.mkdir()
        grid.write_bytes(b"the same grid every hour")
        oc._share_identical(commands, grid)
        grids.append(grid)
        if hour == 1:
            commands.drop(grids[0].parent)
    assert not grids[0].exists() and grids[1].stat().st_ino == grids[2].stat().st_ino


# ---- only the messages the score reads --------------------------------------------------------------------------------
def test_only_the_scored_messages_of_an_ifs_file_are_fetched(tmp_path):
    messages = [("pl", "gh", "500"), ("pl", "q", "500"), ("sfc", "2t", None), ("sfc", "ro", None), ("pl", "t", "600"),
                ("sfc", "tp", None)]
    body, index = b"", []
    for number, (kind, name, level) in enumerate(messages):
        message = b"GRIB" + bytes([number]) * 996
        index.append(json.dumps({"levtype": kind, "param": name, "_offset": len(body), "_length": len(message),
                                 **({"levelist": level} if level else {})}))
        body += message
    (tmp_path / "web").mkdir()
    (tmp_path / "web/20261011120000-24h-oper-fc.grib2").write_bytes(body)
    (tmp_path / "web/20261011120000-24h-oper-fc.index").write_text("\n".join(index) + "\n")
    asked = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            data = (tmp_path / "web" / self.path.lstrip("/")).read_bytes()
            span = self.headers.get("Range")
            asked.append((self.path, span))
            if span:
                first, last = (int(x) for x in span.split("=")[1].split("-"))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
                data = data[first:last + 1]
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/20261011120000-24h-oper-fc"
        out = tmp_path / "reference.grib2"
        record = oc.fetch_records(base + ".grib2", base + ".index", out, oc.IFS_INDEX_SCORED_FIELDS)
    finally:
        server.shutdown()
    assert out.read_bytes() == body[0:1000] + body[2000:3000] + body[5000:6000]
    assert record["records"] == 3 and record["bytes"] == 3000
    assert all(span for path, span in asked if path.endswith(".grib2"))
    ifs = [row for row in oc.REFERENCES if row["model"] == "ifs"]
    assert ifs and all(row["index_select"] is oc.IFS_INDEX_SCORED_FIELDS for row in ifs)
