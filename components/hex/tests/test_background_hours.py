# SPDX-License-Identifier: Apache-2.0
"""``forecast --background-hours H[,H...]``: the background file only at the named hours (56372e4f3).

THE BREAKAGE THIS PREVENTS (hillclimb investigate, 32 GB card): a 60 km gfs_v17 72 h forecast that wrote the background
at every frame took 1,488 s of door time against 399 s without; each background is 1.1 GB at 60 km and a restart
needs one.  The option is the ArWen physics route's, on one card: the door forwards it to the driver, the driver
writes the background at those hours' frames only, same-host ranks refuse it as they refuse the background, and the
MPAS suite route (whose background follows the history alarm, every frame) refuses it by name.  hillclimb edit's
restart control asks for its state at restart_at only.

The step loop is the real ``execute_forecast`` on host actors (tests/test_arwen_da_restart_insert.py); the MPAS suite
route is the real ``forecast_v842.run_forecast`` with its file and pool readers replaced up to the line under test.
No card, no network.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from woof.hex import forecast_door as door
from woof.hex.drivers import run_cuda_v841_forecast as forecast
from woof.hex.drivers import samehost_forecast_v841 as samehost
from test_arwen_da_restart_insert import DT, _schedule, _valid, run_loop
from test_forecast_door import (_namespace, _registry, _proven_architecture,  # noqa: F401 (autouse fixtures)
                               _reference_card, _satisfied_seam_pin)


def _hours(*steps):
    return ",".join(repr(step * DT / 3600.0) for step in steps)


def _driver_args(tmp_path, *extra):
    init = tmp_path / "init.nc"
    init.write_bytes(b"init")
    return forecast.parse_args(["--init", str(init), "--init-source", "test", "--hours", repr(4 * DT / 3600.0),
                                "--history-every-minutes", repr(DT / 60.0), "--cache-root", str(tmp_path / "cache"),
                                "--output", str(tmp_path / "out"), *extra])


def test_the_door_takes_the_hours_and_the_driver_resolves_them_to_steps(tmp_path):
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    given = _namespace(tmp_path)
    parsed = parser.parse_args(["--mesh", "x1.40962", "--grid", str(given.grid), "--static", str(given.static),
                                "--init", str(given.init), "--init-source", "GFS 2026-08-24 00Z", "--hours", "1.0",
                                "--history-every-minutes", "30", "--out", str(tmp_path / "out"),
                                "--gpuwm-checkout", str(given.gpuwm_checkout), "--background-hours", "0.5,1"])
    assert parsed.background_hours == "0.5,1" and not parsed.jedi_background
    argv = door.build_driver_argv(door.resolve_request(parsed, registry=_registry()))
    assert argv[argv.index("--background-hours") + 1] == "0.5,1"
    assert "--jedi-background" not in argv
    args = forecast.parse_args([*argv, "--cache-root", str(tmp_path / "cache"), "--output", str(tmp_path / "o")])
    assert args.background_hours == (0.5, 1.0)
    schedule = forecast.build_schedule(hours=1.0, history_every_minutes=30, start_text="2026-08-24_00:00:00")
    cycling = forecast.cycling_options(args, schedule, Path(args.init))
    per_hour = 3600.0 / DT
    # The hours imply the background, at their own steps only (None would mean every history frame).
    assert cycling["jedi_background"] is True
    assert cycling["background_steps"] == {round(0.5 * per_hour), round(per_hour)}
    plain = forecast.cycling_options(_driver_args(tmp_path, "--jedi-background"), _schedule(), tmp_path)
    assert plain["jedi_background"] is True and plain["background_steps"] is None


def test_an_hour_that_is_not_a_step_of_the_run_is_refused_by_name(tmp_path):
    schedule = _schedule()
    for hours in (_hours(5), repr(0.5 * DT / 3600.0)):          # past the run's end; between two steps
        with pytest.raises(ValueError, match="--background-hours .* must name a whole step within the run"):
            forecast.cycling_options(_driver_args(tmp_path, "--background-hours", hours), schedule, tmp_path)
    with pytest.raises(SystemExit):
        _driver_args(tmp_path, "--background-hours", "six")
    framed = _schedule(first=0)                                  # history frames at steps 0, 2 and 4
    assert forecast.cycling_options(_driver_args(tmp_path, "--background-hours", _hours(0, 4)), framed,
                                    tmp_path)["background_steps"] == {0, 4}


def test_an_hour_between_two_history_frames_is_refused_by_name(tmp_path):
    """The background is written with a history frame; a whole step that is not a frame wrote nothing before."""
    framed = _schedule(first=0)                                  # history frames at steps 0, 2 and 4
    for steps in ((1,), (0, 3)):
        with pytest.raises(ValueError, match=r"--background-hours .* is not a history time: the background is "
                                             r"written with a history frame, every .* min from 0 min"):
            forecast.cycling_options(_driver_args(tmp_path, "--background-hours", _hours(*steps)), framed,
                                     tmp_path)
    late = _schedule()                                           # history from step 2: step 0 is not a frame
    with pytest.raises(ValueError, match="is not a history time"):
        forecast.cycling_options(_driver_args(tmp_path, "--background-hours", _hours(0)), late, tmp_path)
    assert forecast.cycling_options(_driver_args(tmp_path, "--background-hours", _hours(2, 4)), late,
                                    tmp_path)["background_steps"] == {2, 4}


def _bytes_writer(written):
    def write(*, output_root, label, **kwargs):
        path = output_root / f"mpasout.{label}.nc"
        path.write_bytes(label.encode())
        written.append(label)
        return {"path": str(path), "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "receipt": None}
    return write


def test_the_background_is_written_at_the_named_hours_only(monkeypatch, tmp_path):
    schedule = _schedule(steps=4, every=1, first=1)              # a history frame at every step
    named = []
    args = _driver_args(tmp_path, "--background-hours", _hours(2))
    run_loop(monkeypatch, tmp_path / "named", forecast.cycling_options(args, schedule, tmp_path), schedule,
             stop_at=4, write_background=_bytes_writer(named))
    assert named == [_valid(2).replace(":", ".")]
    # The every-frame background, as before.
    every = []
    args = _driver_args(tmp_path, "--jedi-background")
    run_loop(monkeypatch, tmp_path / "every", forecast.cycling_options(args, schedule, tmp_path), schedule,
             stop_at=4, write_background=_bytes_writer(every))
    assert every == [_valid(step).replace(":", ".") for step in (1, 2, 3)]


def test_same_host_ranks_refuse_the_hours_as_they_refuse_the_background(tmp_path, monkeypatch):
    from woof.hex import init_physics, kernel_prewarm
    from test_large_global_admission import CARD, FREE, TOTAL
    cp = NS(cuda=NS(
        Device=lambda device: nullcontext(),
        runtime=NS(getDeviceCount=lambda: 2, memGetInfo=lambda: (FREE, TOTAL),
                   cudaDevAttrMaxThreadsPerMultiProcessor=39,
                   deviceGetAttribute=lambda attribute, device: 1536,
                   getDeviceProperties=lambda device: {"major": 12, "minor": 0,
                                                       "name": b"measured 96 GB card", "multiProcessorCount": 188})))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr("woof.hex.samehost_admission.cuda_card_memory",
                        lambda cp, devices: {device: (FREE, TOTAL) for device in devices})
    for variable in ("GPUWM_NO_LOCAL_GPU", "WOOF_HEX_NO_LOCAL_GPU"):
        monkeypatch.delenv(variable, raising=False)
    args = _namespace(tmp_path, samehost_devices="0,1", physics_suite="arwen_mpas_column", background_hours="6")
    request = replace(door.resolve_request(args, registry=_registry()), cells=1_216_922)
    monkeypatch.setattr(door, "resolve_request", lambda arguments: request)
    monkeypatch.setattr(door, "load_registry", lambda repo: _registry())
    monkeypatch.setattr(door, "read_card_profile", lambda: CARD)
    monkeypatch.setattr(door, "measure_device_memory", lambda: (FREE, TOTAL))
    options = {"devices": (0, 1), "layouts": [NS(n_local_cells=608_461)] * 2}
    monkeypatch.setattr(samehost, "request_options", lambda *a: options)
    monkeypatch.setattr(samehost, "automatic_options", lambda *a: options)
    monkeypatch.setattr(init_physics, "prepare_forecast_init", lambda init, *a: (init, None))
    monkeypatch.setattr(kernel_prewarm, "install_recorder", lambda: None)
    monkeypatch.setattr(kernel_prewarm, "start_replay", lambda **kw: None)
    loaded = []
    monkeypatch.setattr(door, "_load_drivers", lambda repo: loaded.append(True) or (_ for _ in ()).throw(
        AssertionError("the driver loaded")))
    with pytest.raises(door.ForecastDoorRefusal) as caught:
        door.run_forecast(args)
    assert loaded == []
    message = str(caught.value)
    assert "--jedi-background" in message and "one rank" in message


class _PastTheLine(Exception):
    """The MPAS suite route went on past its streams with the hours given."""


def test_the_mpas_suite_route_refuses_the_hours_by_name(tmp_path, monkeypatch):
    """The route's background follows the history stream's alarm, every frame: the flag would be taken and every
    frame written anyway.  The real run_forecast, its readers replaced up to the line."""
    from woof.hex import forecast_start
    from woof.hex.mpasphys import checkpoint_v842, forecast_v842 as route, moving_resident_v842
    closures = importlib.import_module("woof.hex.mpasphys.rrfs.closures")
    for name in ("reader", "source", "init.nc", "streams.atmosphere"):
        (tmp_path / name).write_bytes(b"x")
    layout = NS(configs={}, dimensions={})
    monkeypatch.setattr(route, "load_table", lambda: {"mpasphys_v842": {}})
    monkeypatch.setattr(route, "deck_stream_inputs", lambda *a, **k: {})
    monkeypatch.setattr(route, "require_table_stream_inputs", lambda *a: None)
    monkeypatch.setattr(route, "initial_state_input", lambda arguments, *a: ("input", Path(arguments.init)))
    monkeypatch.setattr(checkpoint_v842, "native_restart_continuation", lambda *a: None)
    monkeypatch.setattr(checkpoint_v842, "resolve_route", lambda arguments, text, config=None: (None, text))
    monkeypatch.setattr(route, "apply_start_time", lambda text, start: text)
    monkeypatch.setattr(route, "bind_limited_area", lambda arguments, text: text)
    monkeypatch.setattr(route, "bind_init_start", lambda text, init: text)
    monkeypatch.setattr(closures, "install", lambda config, out=None: None)
    monkeypatch.setattr(route, "pool_transport_threads", lambda: 1)
    monkeypatch.setattr(moving_resident_v842, "decode", lambda call, arguments, run: layout)
    monkeypatch.setattr(route, "read_streams", lambda *a, **k: ())

    def past(*args, **kwargs):
        raise _PastTheLine
    monkeypatch.setattr(forecast_start, "radar_streams", past)
    arguments = NS(native_pool_reader=str(tmp_path / "reader"), mpas_source=str(tmp_path / "source"),
                   init=str(tmp_path / "init.nc"), streams=tmp_path / "streams.atmosphere", out=tmp_path / "out",
                   preflight=True, background_hours="6")
    with pytest.raises(ValueError, match=r"--background-hours is the ArWen physics route's \(one card\); on the "
                                         r"MPAS suite route give --jedi-background"):
        route.run_forecast(arguments, None, "")
    # Without the hours the same run goes on past the line.
    arguments.background_hours = None
    with pytest.raises(_PastTheLine):
        route.run_forecast(arguments, None, "")


def test_hillclimb_restart_control_asks_for_its_state_at_restart_at(tmp_path):
    """The WOOF-ArWen route's control writes one background, at restart_at; on the MPAS suite route, which has no hour
    selection, it keeps the every-frame background."""
    from woof.hex.hillclimb import edit
    from woof.hex.hillclimb.edit_spec import CONTROL
    from woof.hex.physics_suites import mpas_suite_names
    init = tmp_path / "init.nc"
    init.write_bytes(b"init")

    def member_dir(name):
        folder = tmp_path / "members" / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def control_argv(suite):
        run = NS(restart=6.0, rows={CONTROL: {"paths": {"start": str(init)}}}, out=tmp_path,
                 spec={"base": {"suite": suite}, "balance": {"policy": "refuse"}, "members": []},
                 base={"init": str(init), "forecast_argv": ["forecast", "--mesh", "m", "--init", "i", "--out", "o"]},
                 _member_dir=member_dir, _env=lambda device: {})
        run._argv = lambda name, start, extra: edit.EditSetRun._argv(run, name, start, extra)
        argv, _ = edit.EditSetRun._prepare(run, CONTROL, None)
        assert argv[argv.index("--checkpoint-hours") + 1] == "6"
        return argv

    assert "gfs_v17" not in mpas_suite_names() and "hrrrv5" in mpas_suite_names()
    arwen = control_argv("gfs_v17")
    assert arwen[arwen.index("--background-hours") + 1] == "6" and "--jedi-background" not in arwen
    mpas = control_argv("hrrrv5")
    assert "--jedi-background" in mpas and "--background-hours" not in mpas
