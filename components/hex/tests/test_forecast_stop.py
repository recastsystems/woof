"""An unstable forecast says when, where, how strong and the step to try, on both routes and in every outer status.

THE BREAKAGE THIS PREVENTS (0.7.13): the message was ``v8.4.1 CUDA validation flag refused the outer step before publish:
flag=1, time_seconds=17280.0``, the outer commands said ``the forecast stage exited 1``, and ``--stop-on-refusal`` did
nothing on the MPAS suites. No card: the state is numpy arrays, which the measurement reads the same way.
"""
from __future__ import annotations

import inspect
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import cli, forecast_door, forecast_stop
from woof.hex.errors import MpasPortError


def atmosphere(w=None, u=None, *, cells=6, edges=9, levels=4):
    vertical = np.zeros((levels + 1, cells), dtype="f4") if w is None else w
    normal = np.full((levels, edges), 20.0, dtype="f4") if u is None else u
    return SimpleNamespace(
        saved=SimpleNamespace(vertical_velocity=vertical, normal_velocity=normal),
        mesh=SimpleNamespace(lat_cell=np.radians(np.linspace(30, 40, cells)), lon_cell=np.radians(np.linspace(260, 270, cells))),
        vertical=SimpleNamespace(zgrid=np.linspace(0, 20000, levels + 1)[:, None] * np.ones((1, cells))))


@pytest.mark.parametrize("dt,following", [(20, 15), (720, 450), (25, 18), (6, 4), (3, 2), (180, 120), (1, 0.75)])
def test_the_step_to_try_is_shorter_and_divides_an_hour(dt, following):
    assert forecast_stop.next_step(dt) == following
    assert 3600 / following == pytest.approx(round(3600 / following))


def test_the_place_is_the_strongest_vertical_wind_with_its_sign():
    w = np.zeros((5, 6), dtype="f4")
    w[3, 2] = -212.0
    u = np.full((4, 9), 20.0, dtype="f4")
    u[1, 4] = -187.0
    found = forecast_stop.measure(atmosphere(w, u), np)
    assert (found["lat"], found["lon"], found["height_m"]) == (34.0, 264.0, 15000)
    assert (found["vertical_wind_m_s"], found["wind_m_s"], found["values_not_a_number"]) == (-212.0, 187.0, 0)
    assert forecast_stop.unstable(found)


def test_a_state_that_holds_no_number_names_the_first_bad_column_and_the_unsolved_column_is_left_out():
    w = np.zeros((5, 6), dtype="f4")
    w[2, 4] = np.nan
    w[:, 5] = 999.0          # a region's column past the ones it solves
    found = forecast_stop.measure(atmosphere(w), np, solve_cells=5, solve_edges=9)
    assert (found["cell"], found["level"], found["values_not_a_number"], found["vertical_wind_m_s"]) == (4, 2, 1, 0.0)


def test_the_message_names_the_hour_the_place_the_winds_and_the_step(tmp_path):
    w = np.zeros((5, 6), dtype="f4")
    w[3, 2] = 212.0
    check = FloatingPointError("v8.4.1 CUDA validation flag refused the outer step before publish: flag=1")
    said = forecast_stop.stop(tmp_path, check, step=945, dt=20.0, model_seconds=18900.0, atmosphere=atmosphere(w), cp=np)
    assert isinstance(said, forecast_stop.ForecastStopped) and isinstance(said, FloatingPointError)
    assert str(said) == ("the forecast went unstable at forecast hour 5.25 (step 945) near 34.00N 96.00W, 15.0 km above sea "
                         "level: strongest updraft 212 m/s, strongest wind 20 m/s. The step was 20 s; try --dt 15. The "
                         "frames written before it are complete.")
    assert len(str(said)) < 380     # a status line and an ensemble member's reason keep 400 characters
    record = json.loads((tmp_path / forecast_stop.NAME).read_text())
    assert "validation flag" in record["check"] and record["next_dt_seconds"] == 15
    # The first process to stop names the place: a second card's word does not replace it.
    forecast_stop.stop(tmp_path, check, step=946, dt=20.0, model_seconds=18920.0, atmosphere=atmosphere(), cp=np)
    assert json.loads((tmp_path / forecast_stop.NAME).read_text())["step"] == 945


def test_another_error_on_a_sound_state_stays_itself_and_one_an_unstable_state_caused_does_not(tmp_path):
    error = RuntimeError("the output writer stopped")
    kw = dict(step=3, dt=20.0, model_seconds=60.0, cp=np)
    assert forecast_stop.stop(tmp_path, error, atmosphere=atmosphere(), **kw) is error
    assert forecast_stop.stop(tmp_path, MemoryError("full"), atmosphere=atmosphere(), **kw).__class__ is MemoryError
    assert not (tmp_path / forecast_stop.NAME).exists()
    w = np.zeros((5, 6), dtype="f4")
    w[1, 1] = np.nan
    assert isinstance(forecast_stop.stop(tmp_path, error, atmosphere=atmosphere(w), **kw), forecast_stop.ForecastStopped)


def test_the_loop_hook_runs_before_the_writer_closes_and_records_the_stop(tmp_path):
    order, rows = [], []
    where = lambda error: dict(step=2, dt=20.0, model_seconds=40.0, atmosphere=atmosphere(), cp=np)  # noqa: E731
    with pytest.raises(forecast_stop.ForecastStopped):
        with ExitStack() as stack:
            stack.callback(order.append, "writer closed")
            stack.push(forecast_stop.exit_hook(tmp_path, where, lambda report: (order.append("recorded"), rows.append(report))))
            raise FloatingPointError("flag")
    assert order == ["recorded", "writer closed"] and rows[0]["step"] == 2
    with ExitStack() as stack:
        stack.push(forecast_stop.exit_hook(tmp_path, where))     # a run that ends well is left alone


def test_the_command_exits_1_with_the_sentence_and_no_refusal(tmp_path, monkeypatch, capsys):
    refused = tmp_path / "refusal.txt"
    monkeypatch.setenv(cli.REFUSAL_FILE_ENV, str(refused))
    monkeypatch.setattr(forecast_door, "run_forecast",
                        lambda arguments: (_ for _ in ()).throw(forecast_stop.ForecastStopped("the forecast went unstable")))
    for name in ("_fold_stochastic_switches", "_select_numerics", "_credit_start_source"):
        monkeypatch.setattr(cli, name, lambda arguments: None)
    parsed = SimpleNamespace(command="forecast", handler=forecast_door.run_forecast)
    parser = SimpleNamespace(parse_args=lambda argv: parsed, parse_known_args=lambda argv: (parsed, []))
    monkeypatch.setattr(cli, "build_parser", lambda word: parser)
    monkeypatch.setattr("woof.hex.option_spellings.own_words", lambda parser, argv: argv)
    assert cli._main_once(["forecast"]) == 1
    assert capsys.readouterr().err == "woof hex: the forecast went unstable\n"
    assert not refused.exists()


def test_stop_on_refusal_ends_an_mpas_suite_run_as_a_short_forecast(tmp_path, capsys):
    def run():
        forecast_stop.stop(tmp_path, FloatingPointError("flag"), step=2, dt=20.0, model_seconds=40.0,
                           atmosphere=atmosphere(), cp=np)
        raise RuntimeError("rank processes failed: {1: 1}")      # a second card's stop reaches the command as this
    with pytest.raises(forecast_stop.ForecastStopped, match="step 2"):
        forecast_door._suite_run(SimpleNamespace(out=tmp_path, stop_on_refusal=False), run)
    assert forecast_door._suite_run(SimpleNamespace(out=tmp_path, stop_on_refusal=True), run) == 0
    assert "went unstable at forecast hour 0.01 (step 2)" in capsys.readouterr().err
    assert "rank processes failed" in (tmp_path / "forecast-traceback.log").read_text()
    forecast_stop.forget(tmp_path)
    with pytest.raises(RuntimeError, match="rank processes"):
        forecast_door._suite_run(SimpleNamespace(out=tmp_path, stop_on_refusal=True),
                                 lambda: (_ for _ in ()).throw(RuntimeError("rank processes failed")))


def test_the_mpas_suites_are_not_priced_for_a_rollback_copy_they_never_take():
    from woof.hex.mpasphys import memory_admission
    for body in (inspect.getsource(forecast_door.admit_native_device), inspect.getsource(memory_admission)):
        assert "stop_on_refusal'" not in body


def test_a_wrapped_check_without_a_card_reading_still_names_its_hour(tmp_path):
    error = RuntimeError("composite step aborted without publication")
    error.__cause__ = FloatingPointError("step 90 vertical velocity 230.0 m/s exceeds the 200.0 m/s divergence refusal")
    said = forecast_stop.at_door(tmp_path, error, dt=120.0)
    assert "forecast hour 3.00 (step 90). The step was 120 s; try --dt 90" in str(said)
    assert forecast_stop.at_door(tmp_path / "other", ValueError("no such file"), dt=120.0) is None


def test_outer_commands_repeat_the_sentence_with_their_own_flag(tmp_path):
    forecast_stop.stop(tmp_path, FloatingPointError("flag"), step=2, dt=20.0, model_seconds=40.0,
                       atmosphere=atmosphere(), cp=np)
    said = forecast_stop.words(["forecast", "--out", str(tmp_path), "--hours", "6"])
    assert said == forecast_stop.words(tmp_path) and "try --forecast-arg=--dt=15" in said
    assert forecast_stop.words(tmp_path / "nothing") is None and forecast_stop.words(None) is None
    from woof.hex import country_door, global_door, global_ensemble, regional_door
    for module in (country_door, global_door, regional_door):
        assert "forecast_stop import words as stopped_words" in Path(module.__file__).read_text(encoding="utf-8")
    assert global_ensemble._forecast_reason({"forecast": str(tmp_path), "forecast_log": None}) == said
    assert global_ensemble._forecast_reason({"forecast_error": "exit 3"}) == "exit 3"


def test_a_moving_run_still_calls_it_a_numerical_stop(tmp_path):
    from woof.hex.moving_run import Controller as MovingRun
    seg = tmp_path / "seg"
    forecast_stop.stop(seg / "fc", FloatingPointError("flag"), step=2, dt=20.0, model_seconds=40.0,
                       atmosphere=atmosphere(), cp=np)
    assert MovingRun.failure_kind(SimpleNamespace(), seg) == "numerical"
    assert MovingRun.failure_kind(SimpleNamespace(), tmp_path / "none") == "other"
    assert issubclass(forecast_stop.ForecastStopped, MpasPortError)
