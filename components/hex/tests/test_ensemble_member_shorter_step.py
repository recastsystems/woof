"""An ensemble member that lost stability is tried again on a shorter step.

THE BREAKAGE THIS PREVENTS: a member that went unstable was tried again on the same step, lost stability at the same
place and was lost from the ensemble, while a single forecast goes back on a shorter step (woof.hex.forecast_resume)."""
import json

import pytest

from woof.hex import forecast_resume, forecast_stop, global_ensemble as ge


def _stopped(folder, dt=60.0):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / forecast_stop.NAME).write_text(json.dumps({
        "schema": "gpuwm-hex.forecast-stopped/v1", "step": 3, "forecast_hour": 0.05, "dt_seconds": dt,
        "next_dt_seconds": forecast_stop.next_step(dt),
        "sentence": f"the forecast went unstable at forecast hour 0.05 (step 3). The step was {dt:g} s; try --dt 45"}))


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr("woof.hex.numerics.mode", lambda: "default")
    monkeypatch.delenv(forecast_resume.RECOVERY, raising=False)


def test_a_member_that_lost_stability_is_tried_again_on_a_shorter_step(tmp_path, fast):
    group = tmp_path / "g01"
    _stopped(group / "m002")
    lost = {"run_id": "m002", "forecast_returncode": 1,
            "forecast": ["forecast", "--out", str(group), "--dt", "60"]}
    killed = {"run_id": "m001", "forecast_returncode": -9, "forecast": ["forecast", "--out", str(tmp_path / "g02")]}
    well = {"run_id": "m003", "forecast_returncode": 0}
    again = ge.forecasts_to_try_again([killed, lost, well], 2)
    assert again == [killed, lost]
    assert lost["shorter_step"] == 45.0 and "shorter_step" not in killed
    argv = ["forecast", "--dt", "60", "--members", "roster.json"]
    assert ge._shorter_step(argv, [lost]) == 45.0 and argv[argv.index("--dt") + 1] == "45"
    argv = ["forecast", "--members", "roster.json"]
    assert ge._shorter_step(argv, [killed]) is None and "--dt" not in argv


def test_a_strict_or_switched_off_member_keeps_its_step(tmp_path, fast, monkeypatch):
    _stopped(tmp_path / "g01")
    lost = {"run_id": "m002", "forecast_returncode": 1, "forecast": str(tmp_path / "g01")}
    argv = ["forecast", "--numerics=strict"]
    ge.forecasts_to_try_again([lost], 2)
    assert ge._shorter_step(argv, [lost]) is None and "--dt" not in argv
    monkeypatch.setenv(forecast_resume.RECOVERY, "off")
    lost.pop("shorter_step")
    ge.forecasts_to_try_again([lost], 2)
    assert "shorter_step" not in lost
    monkeypatch.delenv(forecast_resume.RECOVERY)
    monkeypatch.setattr("woof.hex.numerics.mode", lambda: "strict")
    ge.forecasts_to_try_again([lost], 2)
    assert "shorter_step" not in lost
