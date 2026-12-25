"""While the forecast runs, the status line names the hour reached and the time left."""

import sys
import time

from woof import forecast_clock, go_cli


class _Wall:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_the_hour_and_the_time_left_come_from_the_recent_pace():
    wall = _Wall()
    clock = forecast_clock.ForecastClock(12 * 3600, clock=wall)
    assert clock.words() == ""
    # A slow first step (compiling) is before the first reading.
    clock.at(15.0)
    assert clock.words() == ", hour 0.0 of 12"
    for step in range(1, 61):
        wall.now += 1.0
        clock.at(15.0 + 60.0 * step)
    # 60 model seconds a second: 11 h left at that pace is 660 s.
    assert clock.words() == ", hour 1.0 of 12, about 11 min left"
    clock.at(12 * 3600)
    assert clock.words() == ", hour 12.0 of 12, finishing its files"


def test_a_stall_lengthens_the_time_left():
    wall = _Wall()
    clock = forecast_clock.ForecastClock(12 * 3600, clock=wall)
    for step in range(30):
        clock.at(60.0 * step)
        wall.now += 1.0
    before = clock.seconds_left()
    wall.now += 60.0
    assert clock.seconds_left() > 2 * before


def test_a_restart_from_a_checkpoint_starts_the_pace_again():
    wall = _Wall()
    clock = forecast_clock.ForecastClock(7200 * 6, clock=wall)
    clock.at(3600.0)
    wall.now += 60
    clock.at(7200.0)
    clock.at(3600.0)
    assert clock.words() == ", hour 1.0 of 12"


def test_short_runs_and_long_waits_are_worded_for_people():
    assert forecast_clock.reached_words(840, 1800) == "minute 14 of 30"
    assert forecast_clock.left_words(40) == "under a minute left"
    assert forecast_clock.left_words(3 * 3600 + 300) == "about 3 h 05 min left"


def test_the_staged_chain_says_it_too(tmp_path, capsys, monkeypatch):
    """The stage runner's own beat, fed by the forecast's heartbeat file."""

    from types import SimpleNamespace

    from woof import forecast_supervisor

    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\nrun_seconds = 43200.0\n", encoding="utf-8")

    class Watchdog:
        def __init__(self, command):
            self.command, self.env, self.steps = [sys.executable, "-c",
                                                  "import time; time.sleep(3)"], {}, 0
            self.last = None

        def check(self, pid):
            self.steps += 1
            self.last = SimpleNamespace(status="integrating", outer_step=self.steps,
                                        model_elapsed_seconds=14400.0 + self.steps)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(forecast_supervisor, "ForecastWatchdog", Watchdog)
    go_cli._run_stage("forecast", [sys.executable, "-m", "x", "--experiment-config", str(config),
                                   "--outdir", str(tmp_path)],
                      explain=False, heartbeat_seconds=0.5)
    said = capsys.readouterr().out
    assert ".. forecast, 0m 0" in said and ", hour 4.0 of 12" in said, said


def test_the_launch_heartbeat_says_the_hour(tmp_path, monkeypatch, capsys):
    """``woof go CONFIG``: the line that only counted minutes names the hour reached."""

    from woof import runplan
    from woof.cli import main
    from tests.test_go_native_launch import allow_launch_resources, emit

    config = emit(tmp_path)
    allow_launch_resources(monkeypatch)
    monkeypatch.setattr(go_cli, "HEARTBEAT_SECONDS", 0.05)
    total = forecast_clock.config_run_seconds(config)

    def execute(plan, *, events):
        events.emit("stage_started", stage="fetch", phase="fetch")
        time.sleep(0.2)
        events.emit("stage_started", stage="forecast", phase="forecast")
        events.emit("model_progress", domain=1, model_seconds=total / 2, wall_seconds=1.0,
                    speed_x=None, step_ms=None, phase="synchronized-step")
        time.sleep(0.3)
        return 0

    monkeypatch.setattr(runplan, "execute_plan", execute)
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(tmp_path / "run"), "--run-stamp", "off",
                 "--products", "none", "--no-memory-gate"]) == 0
    said = capsys.readouterr().out.splitlines()
    assert any(line.startswith("go: forecast (")
               and line.endswith(", " + forecast_clock.reached_words(total / 2, total))
               for line in said), said
    assert all(" of " not in line for line in said if line.startswith("go: fetch ("))
