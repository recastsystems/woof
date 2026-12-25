"""woof.live_columns: the any-point column store written as frames land.

Breakage it prevents: a run whose soundings have no store for an output hour (a frame off the cadence that ended
the run, a grid whose frames were never queued), a failed store write that stops the model loop, and a run that
ends without saying which hours have no sounding and how to write them.
"""
from __future__ import annotations

from pathlib import Path

from woof.live_columns import LiveColumns, columns_enabled, on_cadence


def frame(domain: int, stamp: str) -> Path:
    return Path(f"/run/wrfout_d{domain:02d}_{stamp}")


def test_whole_hours_of_every_grid_and_each_grids_last_frame():
    written = []

    def writer(path, out, threads=None):
        written.append(Path(path).name)
        return [{"path": str(out / Path(path).name), "bytes": 10, "ms": 1.0}]

    live = LiveColumns(Path("/run/columns"), writer=writer, minutes=60, threads=2)
    for d in (1, 2):
        for stamp in ("2024-04-26_18_00_00", "2024-04-26_18_15_00", "2024-04-26_19_00_00", "2024-04-26_19_45_00"):
            live.frame_committed(domain=d, valid_time=None, path=frame(d, stamp))
    summary = live.stop()
    assert sorted(written) == sorted(f"wrfout_d0{d}_{s}" for d in (1, 2)
                                     for s in ("2024-04-26_18_00_00", "2024-04-26_19_00_00", "2024-04-26_19_45_00"))
    assert summary["files"] == 6 and summary["bytes"] == 60 and not summary["failed"]


def test_a_failed_frame_is_written_again_and_the_rest_are_written():
    """A store write that fails once is written again; the model loop never sees either failure."""
    warned, tries = [], []

    def writer(path, out, threads=None):
        tries.append(Path(path).name)
        if "18_00" in Path(path).name and tries.count(Path(path).name) == 1:
            raise RuntimeError("soundings: thread '<unknown>' has overflowed its stack")
        return [{"path": "x", "bytes": 1}]

    live = LiveColumns(Path("/run/columns"), writer=writer, minutes=0,
                       warn=lambda code, message, **f: warned.append(code))
    live.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_00_00"))
    live.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_10_00"))
    summary = live.stop()
    assert warned == ["columns_retry"]
    assert summary["files"] == 2 and summary["failed"] == [] and summary["missing"] is None
    assert [r["hour"] for r in summary["retried"]] == ["2024-04-26 18:00Z"]


def test_an_hour_that_fails_twice_is_named_with_the_command_that_writes_it():
    """THE BREAKAGE (a live hex cycle, 2026-11-23): 17 of 164 whole-globe column writes aborted on a worker stack
    overflow and each was a warning, so the cycle ended successfully with hours that had no soundings."""
    from woof.products_missing import columns_row

    warned = []

    def writer(path, out, threads=None):
        if "18_00" in Path(path).name:
            raise RuntimeError("column store not written: soundings: stack overflow")
        return [{"path": "x", "bytes": 1}]

    live = LiveColumns(Path("/run/columns"), writer=writer, minutes=0,
                       warn=lambda code, message, **f: warned.append(code))
    live.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_00_00"))
    live.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_10_00"))
    summary = live.stop()
    assert warned == ["columns_retry", "columns_not_written"]
    assert summary["files"] == 1 and len(summary["failed"]) == 1
    assert summary["missing"] == ("soundings missing for 1 hour(s): 2024-04-26 18:00Z: RuntimeError: column store "
                                  "not written: soundings: stack overflow")
    row = columns_row(summary, "/run")
    assert row["products"] == "soundings" and row["hours"] == ["2024-04-26 18:00Z"]
    assert row["why"] == summary["missing"]
    assert row["draw"].startswith("woof soundings ") and "--columns" in row["draw"]
    assert columns_row(None, "/run") is None   # WOOF_COLUMNS=off: no store, nothing missing


def test_an_install_without_the_sounding_renderer_writes_no_store_and_fails_nothing():
    """No renderer at all is not an hour that failed: it is said once, no frame after it is attempted, and the run's
    outcome is its forecast's (3.0.6's behaviour for that case). THE BREAKAGE: rel/3.0.7 stage 1 failed six run-plan
    and restart tests where 3.0.6 passed, each run failing after its forecast for want of a renderer it never had."""
    from woof.soundings import RendererUnavailable
    from woof.live_columns import MemberColumns

    warned, tries = [], []

    def writer(path, out, threads=None, **_):
        tries.append(Path(path).name)
        raise RendererUnavailable("the sounding renderer (rw_soundings) is not built or not found")

    live = LiveColumns(Path("/run/columns"), writer=writer, minutes=0,
                       warn=lambda code, message, **f: warned.append(code))
    for stamp in ("2024-04-26_18_00_00", "2024-04-26_18_10_00", "2024-04-26_18_20_00"):
        live.frame_committed(domain=1, valid_time=None, path=frame(1, stamp))
    summary = live.stop()
    assert warned == ["columns_unavailable"]
    assert tries == ["wrfout_d01_2024-04-26_18_00_00"]
    assert summary["failed"] == [] and summary["missing"] is None and summary["files"] == 0
    assert "rw_soundings" in summary["unavailable"]

    # A write that fails for any other reason is still retried, and still named when it fails twice.
    def flaky(path, out, threads=None):
        raise FileNotFoundError("a frame removed under the writer")

    other = LiveColumns(Path("/run/columns"), writer=flaky, minutes=0, warn=lambda *a, **k: None)
    other.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_00_00"))
    assert other.stop()["missing"]

    said = []
    members = MemberColumns(Path("/run"), writer=writer, minutes=0, say=said.append)
    assert members._unavailable is None
    members._unavailable = "RendererUnavailable: not built"
    assert members.submit(member="m01", domain="d01", valid_time="2024-04-26_18:00:00") is False
    s = members.stop()
    assert s["failed"] == [] and s["missing"] is None and s["unavailable"]


def test_a_go_run_names_an_hour_without_a_sounding_and_succeeds(tmp_path, monkeypatch, capsys):
    """`woof go`'s runner: a store hour that fails twice is named on stderr and in the run's record, with the
    command that writes it; the forecast's exit status stays 0."""
    import woof.live_columns as live_columns
    from woof import prepared_single_domain_forecast as runner

    calls = []

    def flaky(path, out, threads=None):
        calls.append(Path(path).name)
        if len(calls) == 1:
            raise RuntimeError("stack overflow")
        return [{"path": str(out / Path(path).name), "bytes": 10, "ms": 1.0}]

    def broken(path, out, threads=None):
        raise RuntimeError("column store not written: stack overflow")

    monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    from woof import products_missing

    for writer, missing in ((broken, 1), (flaky, 0)):
        monkeypatch.setattr(live_columns, "_default_writer", lambda timeout, writer=writer: writer)
        columns = runner._route_owned_columns(outdir=tmp_path, observer=None)
        runner._columns_sink(columns)(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_00_00"))
        assert runner._columns_exit(runner._finish_owned_columns(columns)) == 0
        assert len(products_missing.read(tmp_path)) == missing
    err = capsys.readouterr().err
    assert ("not drawn: soundings (soundings missing for 1 hour(s): 2024-04-26 18:00Z: RuntimeError: column store "
            "not written: stack overflow)") in err and "woof soundings" in err
    assert runner._columns_exit(None) == 0


def test_on_by_default_and_switched_off_by_name():
    assert columns_enabled({}, environ={})
    assert not columns_enabled({}, environ={"WOOF_COLUMNS": "off"})
    assert not columns_enabled({"columns": False}, environ={})
    assert on_cadence(frame(1, "2024-04-26_19_00_00"), 60)
    assert not on_cadence(frame(1, "2024-04-26_19_30_00"), 60)
    assert on_cadence(frame(1, "2024-04-26_19_30_00"), 30)


def test_a_forced_restart_rewrites_the_rewound_hours_and_waits_for_the_frame_in_hand(tmp_path, monkeypatch):
    """Breakage: after a restart the store kept the failed attempt's columns (the writer skipped frame paths it had
    already written), and its writer could still be reading a frame the runner moves aside."""
    import threading

    from woof import live_columns, runplan

    written, reading = [], threading.Event()
    release = threading.Event()

    def writer(path, out, threads=None):
        if Path(path).name.endswith("19_00_00") and not release.is_set():
            reading.set()
            release.wait(10)          # the failed attempt's frame in hand when the restart comes
        written.append(Path(path).name)
        return [{"path": str(Path(out) / Path(path).name), "bytes": 1}]

    monkeypatch.setattr(live_columns, "_default_writer", lambda timeout: writer)

    class Events:
        def emit(self, event, **fields):
            pass

    observer = runplan.RunObserver(Events())
    observer.arm_columns(tmp_path / "columns")
    first = observer._columns
    h18, h19, h20 = (tmp_path / f"wrfout_d01_2024-04-26_{h}_00_00" for h in (18, 19, 20))
    observer.output_committed(domain=1, valid_time="2024-04-26T18:00:00", path=h18)
    observer.output_committed(domain=1, valid_time="2024-04-26T19:00:00", path=h19)
    observer.output_committed(domain=1, valid_time="2024-04-26T20:00:00", path=h20)   # queued behind 19
    assert reading.wait(10)
    threading.Timer(0.3, release.set).start()
    observer.restarting("forced")
    # The frame in hand finished before the restart returned; the queued one was dropped.
    assert written == [h18.name, h19.name]
    assert observer._columns is not None and observer._columns is not first
    assert observer._columns.out == tmp_path / "columns"
    # The new attempt commits the same paths again: each one is written again.
    observer.output_committed(domain=1, valid_time="2024-04-26T18:00:00", path=h18)
    observer.output_committed(domain=1, valid_time="2024-04-26T19:00:00", path=h19)
    observer.complete(7200)
    assert written == [h18.name, h19.name, h18.name, h19.name]


def test_a_stuck_writer_never_holds_the_stop(tmp_path):
    import threading
    import time

    warned, hold = [], threading.Event()

    def writer(path, out, threads=None):
        hold.wait(30)
        return []

    live = LiveColumns(tmp_path, writer=writer, minutes=0, warn=lambda code, message, **f: warned.append(code))
    live.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_00_00"))
    live.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_19_00_00"))
    started = time.monotonic()
    summary = live.stop(timeout=0.5)
    # The stuck writer holds for 30 s; the stop gives up after its 0.5 s.
    assert time.monotonic() - started < 15 and not summary["stopped"] and warned == ["columns_not_written"]
    hold.set()


def test_a_hung_rw_soundings_is_killed_at_its_timeout(tmp_path, monkeypatch):
    import subprocess
    import sys
    import time

    import pytest

    from woof import soundings

    (tmp_path / "wrfout_d01_2024-04-26_18_00_00").write_bytes(b"")
    real_run = subprocess.run

    def run(argv, **kwargs):
        if "--abi" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=soundings.COLUMNS_ABI, stderr="")
        return real_run([sys.executable, "-c", "import time; time.sleep(120)"], **kwargs)   # rw_soundings hung

    monkeypatch.setattr(soundings, "binary", lambda: Path("rw_soundings"))
    monkeypatch.setattr(soundings.subprocess, "run", run)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="did not finish in 1 s"):
        soundings.write_columns(tmp_path, tmp_path / "columns", timeout=1)
    assert time.monotonic() - started < 30


def test_frames_between_full_history_leads_are_not_attempted_and_said_once():
    """Breakage (updraft factory, 2026-10-27): a `woof go` HRRR-recipe member with full history every 3 h
    (`[output] full_history_interval_s = 10800`, 15-min 2-D frames between) ran `rw_soundings --columns` on every
    hourly between-frame and warned "column store not written: variable not found in WRF file: P" for each. The
    store now takes the frames that carry the 3-D state, from the run's own [output] selection, and says so once."""
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    from woof.io.history_selection import HistorySelection
    from woof.live_columns import StateFrames

    output = HistorySelection.from_mapping({"full_history_interval_s": 10800.0, "between_preset": "minimal",
                                            "between_history_add": ["REFL_10CM", "UP_HELI_MAX"]})
    start = datetime(2022, 6, 15, 12)
    exp = SimpleNamespace(output=output, start_time=start,
                          domains=(SimpleNamespace(grid_id=1, output=None, start_time=None, quicklook_output=None),))
    full = {start + timedelta(hours=h) for h in range(0, 25, 3)}
    written, warned, reported = [], [], []

    def writer(path, out, threads=None):      # rw_soundings --columns on what the frame really holds
        if datetime.strptime(Path(path).name[11:], "%Y-%m-%d_%H_%M_%S") not in full:
            raise RuntimeError("column store not written: variable not found in WRF file: P")
        written.append(Path(path).name)
        return [{"path": "x", "bytes": 1}]

    live = LiveColumns(Path("/run/columns"), writer=writer, minutes=60, frames=StateFrames.for_experiment(exp),
                       report=reported.append, warn=lambda code, message, **f: warned.append(message))
    for quarter in range(24 * 4 + 1):
        valid = start + timedelta(minutes=15 * quarter)
        live.frame_committed(domain=1, valid_time=valid, path=frame(1, valid.strftime("%Y-%m-%d_%H_%M_%S")))
    summary = live.stop()
    assert warned == [] and not summary["failed"]
    assert sorted(written) == sorted(f"wrfout_d01_{t:%Y-%m-%d_%H_%M_%S}" for t in full)
    assert summary["skipped_without_state"] == 24 * 4 + 1 - len(full)
    notes = [r for r in reported if r.get("event") == "state_frames_only"]
    assert len(notes) == 1 and "every 10800 s" in notes[0]["note"]
    # A selection that keeps the state on every frame decides nothing away, and an offline child's standing
    # selection that sheds P is said the same way.
    assert StateFrames.for_experiment(SimpleNamespace(output=HistorySelection(), start_time=start, domains=exp.domains))(
        1, start + timedelta(hours=1), frame(1, "2022-06-15_13_00_00"))
    assert not StateFrames.for_selection(HistorySelection(preset="minimal"))(3, None, frame(3, "2022-06-15_13_00_00"))


def test_a_plain_go_run_owns_its_store_when_nobody_hosts_it(tmp_path, monkeypatch):
    """THE BREAKAGE: `woof go` runs the prepared runner as a subprocess with no observer, and only run-plan's
    RunObserver armed LiveColumns, so a plain go run wrote no .wcol (speed-output lane, 2026-10-28). The runner
    now owns the store unless a host owns it or WOOF_COLUMNS=off."""
    import woof.live_columns as live_columns
    from woof import prepared_single_domain_forecast as runner

    written = []

    def writer(path, out, threads=None):
        written.append(Path(path).name)
        return [{"path": str(out / Path(path).name), "bytes": 10, "ms": 1.0}]

    monkeypatch.setattr(live_columns, "_default_writer", lambda timeout: writer)
    monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    columns = runner._route_owned_columns(outdir=tmp_path, observer=None)
    assert columns is not None and columns.out == tmp_path / "columns"
    runner._columns_sink(columns)(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_00_00"))
    summary = runner._finish_owned_columns(columns)
    assert written == ["wrfout_d01_2024-04-26_18_00_00"] and summary["files"] == 1

    class Host:  # woof run-plan's RunObserver arms and stops its own store
        def arm_columns(self, *args, **kwargs):
            pass

    assert runner._route_owned_columns(outdir=tmp_path, observer=Host()) is None
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    assert runner._route_owned_columns(outdir=tmp_path, observer=None) is None


def test_the_no_renderer_warning_keeps_its_remedy_whole():
    """3.0.11 user runs ahead of the release's assets: the reason ran past 400 characters and the warning stopped at
    "sets G", so the variable that fixes it never reached the user."""
    from woof.soundings import RendererUnavailable

    remedy = "sets WOOF_BRIDGE_ASSET_URL_BASE to a folder holding gpuwm-bridges-v9.8.7-linux-x86_64.zip"
    reason = "staging it from this release's bundle failed (" + "x" * 420 + "); an offline site " + remedy
    messages = []

    def writer(path, out, threads=None, **_):
        raise RendererUnavailable(reason)

    live = LiveColumns(Path("/run/columns"), writer=writer, minutes=0,
                       warn=lambda code, message, **f: messages.append(message))
    live.frame_committed(domain=1, valid_time=None, path=frame(1, "2024-04-26_18_00_00"))
    live.stop()
    assert len(messages) == 1 and messages[0].endswith(remedy), messages
