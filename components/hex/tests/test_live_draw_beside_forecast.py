"""Live maps beside a running forecast: the host budget keeps the forecast's memory (first_look BESIDE_FORECAST_ENV,
forecast_growth, priced_import, IMPORT_THREAD_SHARE, StepDeferred).

THE BREAKAGE THESE HOLD (hex zoom 600 km on 62 GB host, 2026-12-18): a 96 -> 3 km zoom globe, 256,130 cells, 600 km
core, hrrrv5 + Grell-Freitas, dt 20 s, started from WeatherNext 2, on a cloud machine (1 x RTX PRO 6000, 8 vCPU, 62 GB
host, no swap). At forecast hour 4 the kernel killed the live renderer (rw_wrfbatch, 23.5 GB resident) and the forecast
itself (16 GB + 5.7 GB shared memory): the budget admitted the global view's import alone up to its hard line beside the
forecast, planned an unmeasured import at the 12 GiB default (it holds 20-23.5 GB on the 1800 x 901 x 55 grid of that
view), rendered the f000 first look outside the budget, and kept no room for the forecast. Each test fails on woof hex
rc/0.7.12 at 7114bdfa5. Linux (flock).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

fcntl = pytest.importorskip("fcntl")

from woof.hex import first_look  # noqa: E402

GiB = 1024 ** 3
BESIDE = "WOOF_HEX_BESIDE_FORECAST"
#: The box: 62.3 GiB host; the forecast 16 GB resident and 5.7 GB of shared memory; about 2 GiB else in use.
HOST = int(62.3 * GiB)
FORECAST = int(21.7e9)
AVAILABLE = HOST - FORECAST - 2 * GiB
#: The global view's import on the box (rw_wrfbatch resident when killed), at the 8 threads a live draw ran on.
IMPORT = int(23.5e9)


@pytest.fixture(autouse=True)
def _own_holders(monkeypatch, tmp_path):
    # The budget's holders (and the forecasts' measurements) are host-wide by default (/dev/shm); each test has its own.
    monkeypatch.setenv("WOOF_HEX_HOST_BUDGET_DIR", str(tmp_path / "holders"))
    monkeypatch.delenv(BESIDE, raising=False)
    for name, share in (("BUDGET_TARGET", 0.70), ("BUDGET_HARD", 0.90), ("BUDGET_STOP", 0.95)):
        monkeypatch.setattr(first_look, name, share, raising=False)


def _frame(folder: Path, columns: int, rows: int, levels: int, hour: int) -> str:
    """A converted frame's header in a view's folder: what the budget prices an import from."""
    netCDF4 = pytest.importorskip("netCDF4")
    frames = folder / "r" / "render-global" / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    frame = frames / f"wrfout_d01_2026-12-18_{hour:02d}_00_00"
    with netCDF4.Dataset(str(frame), "w") as dataset:
        for name, size in (("west_east", columns), ("south_north", rows), ("bottom_top", levels)):
            dataset.createDimension(name, size)
    return str(frame)


def _never_sleep(_seconds):
    raise AssertionError("the step waited where it should have been admitted or deferred at once")


def _forecast(holders: Path, resident: int, peak: int | None = None) -> None:
    """A running forecast as the first look measures it: forecast-<pid>.json in the holders' folder."""
    holders.mkdir(parents=True, exist_ok=True)
    (holders / f"forecast-{os.getpid()}.json").write_text(json.dumps({
        "pid": os.getpid(), "resident": resident, "peak": peak or resident, "case": "zoom",
        "at": __import__("time").time()}), encoding="utf-8")


def test_the_zoom_globes_live_import_runs_on_fewer_threads_under_the_target_never_alone_past_it(monkeypatch, tmp_path):
    """The box at hour 4: 23.5 GB measured at 8 threads, 40.1 GiB available, the forecast 21.7 GB. rc/0.7.12 admitted
    it alone over the target line at 23.5 GB, 6 GB short of the host; now it runs on 4 threads (the same pictures) at
    what fits under the target with the forecast's growth kept."""
    monkeypatch.setenv(BESIDE, "1")
    gate = first_look.ImportGate(tmp_path / "gate")
    gate.record("global:CATALOG", IMPORT)
    _forecast(gate.holders, FORECAST)
    said: list = []
    slot = gate.admit("global:CATALOG", say=said.append, meminfo=lambda: (HOST, AVAILABLE), sleep=_never_sleep)
    try:
        assert "alone-over-target" not in said[-1] and "fewer-threads=4" in said[-1]
        assert len(slot) == 4 and slot[3] == 4
        need = slot[2]
        assert need == int(IMPORT * 0.78)
        # at its peak the host holds the forecast, its growth and the import under the target line
        growth = max(int(FORECAST * 1.1), FORECAST + GiB) - FORECAST
        assert (HOST - AVAILABLE) + growth + need <= first_look.BUDGET_TARGET * HOST
    finally:
        first_look.ImportGate.release(slot)


def test_a_live_import_that_cannot_fit_beside_the_forecast_is_deferred_by_name_not_run(monkeypatch, tmp_path):
    """A bigger forecast (30 GiB) on the same host: no thread count fits the import beside it under the target. rc/0.7.12
    admitted it alone (24 GiB under its hard line); now it is deferred to the products pass, named, nothing held."""
    monkeypatch.setenv(BESIDE, "1")
    gate = first_look.ImportGate(tmp_path / "gate")
    gate.record("global:CATALOG", IMPORT)
    _forecast(gate.holders, 30 * GiB)
    clock = iter(float(t) for t in range(0, 200, 5))
    said: list = []
    with pytest.raises(Exception) as deferred:
        gate.admit("global:CATALOG", say=said.append, meminfo=lambda: (HOST, HOST - 32 * GiB),
                   sleep=lambda s: None, clock=lambda: next(clock))
    assert type(deferred.value).__name__ == "StepDeferred"
    assert isinstance(deferred.value, first_look.StepRefused)   # the render door names it, never a crash
    words = str(deferred.value)
    assert words.startswith("HOST-BUDGET deferred global:CATALOG") and "at 2 threads" in words
    assert "products pass draws it after the forecast" in words and "hex zoom 600 km on 62 GB host, 2026-12-18" in words
    assert not gate._holders()
    # Once the forecast has ended (its measurement gone) the same step runs, alone up to the hard line as before.
    (gate.holders / f"forecast-{os.getpid()}.json").unlink()
    slot = gate.admit("global:CATALOG", say=said.append, meminfo=lambda: (HOST, HOST - 4 * GiB), sleep=_never_sleep)
    assert slot[2] == IMPORT and slot[3] == first_look.IMPORT_REFERENCE_THREADS
    first_look.ImportGate.release(slot)


def test_an_import_never_measured_is_priced_from_its_frames_shape_and_its_child_runs_on_the_threads_admitted(
        monkeypatch, tmp_path, capsys):
    """rc/0.7.12 planned the box's first global import at the 12 GiB default (it holds 20-23.5 GB) and ran it on 8
    threads. Priced from its converted frames (eight of 900 x 225 x 55, one a thread) it needs 23 GiB at 8 threads, so
    beside the forecast it runs on 4, and the child is told so."""
    frames = [_frame(tmp_path, 900, 225, 55, hour) for hour in range(8)]
    need, why = first_look.priced_import(["rw_wrfbatch", "--list-products", *frames])
    assert need == first_look.IMPORT_BASE_BYTES + 8 * 900 * 225 * 55 * first_look.IMPORT_BYTES_PER_POINT
    assert IMPORT < need < 1.1 * IMPORT and "11,137,500 3-D points" in why
    monkeypatch.setattr(first_look, "_meminfo", lambda: (HOST, AVAILABLE))
    gate_dir = tmp_path / "gate"
    _forecast(first_look.ImportGate(gate_dir).holders, FORECAST)
    told = tmp_path / "threads.txt"
    command = [sys.executable, "-c", "import os, sys; open(sys.argv[1], 'w').write(os.environ['RAYON_NUM_THREADS'])",
               str(told), "--list-products", *frames]
    env = {**os.environ, "RAYON_NUM_THREADS": "8", BESIDE: "1"}
    result = first_look.run_gated(command, gate_dir=gate_dir, log_prefix="CATALOG", env=env)
    assert result.returncode == 0 and told.read_text() == "4"
    admitted = [line for line in capsys.readouterr().out.splitlines() if line.startswith("HOST-BUDGET admit")][0]
    assert "priced from its frame" in admitted and "fewer-threads=4" in admitted
    # its peak is kept as at 8 threads, so the next admission prices it at the threads it will run on
    kept = first_look.ImportGate(gate_dir).points("global:CATALOG")[8]
    assert kept > 0


def test_a_large_frame_is_priced_by_a_band_of_its_rows_and_its_columns(tmp_path):
    """22 Dec 2026: the whole-globe view of a moving 3 km region (1582 x 792 x 59, two hours) was priced at 37.7 GB. The
    renderer takes such a frame in bands of rows, one frame at a time: 6.3 GiB measured for two of 1600 x 801 x 55."""
    frames = [_frame(tmp_path, 1600, 801, 55, hour) for hour in range(2)]
    need, why = first_look.priced_import(["rw_wrfbatch", "--list-products", *frames])
    assert 1.05 * 6.3 * GiB < need < 1.25 * 6.3 * GiB and "in bands of rows" in why
    assert need == first_look.priced_import(["rw_wrfbatch", "--list-products", frames[0]])[0]


def test_an_import_in_bands_needs_the_same_at_every_thread_count(monkeypatch, tmp_path, capsys):
    """22 Dec 2026: a banded import was planned and kept by the thread share of one that holds its frame. After a first
    one on 4 threads that held 5.6 GiB, the next was planned at 7.2 and refused on a host with 6.1 GiB for it."""
    command = [sys.executable, "-c", "import time; time.sleep(1.2)", "--list-products", _frame(tmp_path, 1600, 801, 55, 0)]
    host, held = 32 * GiB, int(5.6 * GiB)
    monkeypatch.setattr(first_look, "_meminfo",
                        lambda: (host, int(6.1 * GiB + (1.0 - first_look.BUDGET_HARD) * host)))
    monkeypatch.setattr(first_look, "_hwm", lambda pid: held)
    monkeypatch.setattr(first_look, "BUDGET_REFUSE_AFTER_S", 0.0)
    monkeypatch.delenv(BESIDE, raising=False)
    gate_dir = tmp_path / "gate"
    for threads in (4, 8):
        env = {**os.environ, "RAYON_NUM_THREADS": str(threads)}
        assert first_look.run_gated(command, gate_dir=gate_dir, log_prefix="CATALOG", env=env).returncode == 0
    admitted = [line for line in capsys.readouterr().out.splitlines() if line.startswith("HOST-BUDGET admit")]
    price = first_look.priced_import(command)[0]
    assert f"need={price / GiB:.1f}G" in admitted[0] and "need=5.6G" in admitted[1]
    assert not any("fewer-threads" in line for line in admitted)
    gate = first_look.ImportGate(gate_dir)
    (kind, row), = gate._steps().items()
    assert row == {"1": held}
    for threads in (1, 2, 4, 8, 16):
        slot = gate.admit(kind, say=lambda text: None, meminfo=lambda: (HOST, HOST), sleep=_never_sleep, threads=threads)
        first_look.ImportGate.release(slot)
        assert slot[2:] == (held, threads)


def test_a_priced_step_waits_for_running_steps_and_memory_and_is_never_refused(tmp_path):
    """22 Dec 2026: a priced step started at once whenever no other step was held, whatever the host had left."""
    gate = first_look.ImportGate(tmp_path / "gate")
    priced = (20 * GiB, "priced from its frame")
    said: list = []
    clock = iter(float(t) for t in range(0, 500, 5))
    slept: list = []

    def admit(available, sleep):
        return gate.admit("global:CATALOG", say=said.append, meminfo=lambda: (HOST, int(available[0])), priced=priced,
                          sleep=sleep, clock=lambda: next(clock))

    # Another step ends while it waits and gives its memory back: it starts on its own threads.
    held = gate.admit("context:RENDER", say=said.append, meminfo=lambda: (HOST, HOST), sleep=_never_sleep)
    host = [16 * GiB]

    def ends(_seconds):
        slept.append(1)
        first_look.ImportGate.release(held)
        host[0] = 50 * GiB

    slot = admit(host, ends)
    assert slept == [1] and slot[3] == first_look.IMPORT_REFERENCE_THREADS and slot[2] == 20 * GiB
    first_look.ImportGate.release(slot)
    # Room for it on fewer threads alone: those, at once.
    slot = admit([22 * GiB], _never_sleep)
    assert slot[3] == 4
    first_look.ImportGate.release(slot)
    # No room at any count and nothing else running: it waits BUDGET_REFUSE_AFTER_S, then runs on the fewest threads.
    slept.clear()
    slot = admit([12 * GiB], lambda _seconds: slept.append(1))
    assert slept and slot[3] == 2 and "alone-over-target" in said[-1]
    first_look.ImportGate.release(slot)


def test_the_first_looks_own_draw_goes_through_the_budget_beside_the_forecast(monkeypatch, tmp_path):
    """rc/0.7.12 rendered f000 outside the budget: its import was never held nor measured."""
    seen = []

    class Proc:
        pid = 0

        def __init__(self, argv, **kwargs):
            seen.append(kwargs["env"])

    monkeypatch.setattr(first_look, "LIVE_IMPORT_GATE", True)
    monkeypatch.setattr(first_look.subprocess, "Popen", Proc)
    look = first_look.FirstLook(tmp_path / "forecast", grid="g.nc", init="i.nc", start_time="2026-12-18_18:00:00",
                                out=tmp_path / "products", case="c", log=tmp_path / "first-look.log")
    frame = tmp_path / "forecast" / "history.2026-12-18_18.00.00.nc"
    assert look._launch([frame], first=True) and look._launch([frame], first=False)
    assert all(env[first_look.LIVE_IMPORT_GATE_ENV] == str(tmp_path / "products.import-gate") for env in seen)
    assert all(env[BESIDE] == "1" for env in seen)


def test_the_forecasts_room_is_kept_while_it_runs_and_given_back_when_it_ends(tmp_path):
    """rc/0.7.12 kept no room for the forecast at all."""
    holders = tmp_path / "holders"
    look = object()
    first_look.forecast_running(look, holders)
    try:
        resident = first_look.measure_forecast(holders, "zoom")
        found = first_look.running_forecasts(holders)
        assert resident and found and found[0]["pid"] == os.getpid() and found[0]["resident"] == resident
        assert first_look.forecast_growth(found[0]) >= GiB   # FORECAST_GROWTH_FLOOR at the least
        # a measurement whose process is gone is dropped
        (holders / "forecast-999999999.json").write_text(json.dumps({"pid": 999999999, "resident": 9 * GiB,
                                                                     "peak": 9 * GiB, "at": 0}))
        assert [f["pid"] for f in first_look.running_forecasts(holders)] == [os.getpid()]
    finally:
        first_look.forecast_ended(look, holders)
    assert not first_look.running_forecasts(holders)
    # the growth kept: the most it held and 10 % more, a gibibyte at the least, less what it holds now
    assert first_look.forecast_growth({"resident": 20 * GiB, "peak": 20 * GiB}) == 2 * GiB
    assert first_look.forecast_growth({"resident": 5 * GiB, "peak": 6 * GiB}) == 2 * GiB


def test_a_live_step_that_runs_the_host_down_beside_the_forecast_is_stopped_and_deferred(monkeypatch, tmp_path):
    """The stop line spared a step within its own need however low the host ran; beside a running forecast the live
    step yields at the stop line, the forecast's growth kept."""
    monkeypatch.setattr(first_look, "_meminfo", lambda: (HOST, 3 * GiB))
    gate_dir = tmp_path / "gate"
    gate = first_look.ImportGate(gate_dir)
    _forecast(gate.holders, FORECAST)
    command = [sys.executable, "-c", "import time; time.sleep(60)", "/r/render-global/raw-000/x"]
    env = {**os.environ, BESIDE: "1"}
    monkeypatch.setattr(first_look.ImportGate, "admit",
                        lambda self, key, **kw: (*self._take(), 4 * GiB, 8))   # admitted when the host had room
    with pytest.raises(Exception) as stopped:
        first_look.run_gated(command, gate_dir=gate_dir, log_prefix="RENDER", env=env)
    assert type(stopped.value).__name__ == "StepDeferred"
    assert "stopped at" in str(stopped.value) and "beside the running forecast" in str(stopped.value)
    assert not gate._holders()


def test_the_first_look_carries_each_views_deferred_frames_to_the_products_pass(tmp_path):
    look = first_look.FirstLook(tmp_path / "forecast", grid="g.nc", init="i.nc", start_time="2026-12-18_18:00:00",
                                out=tmp_path / "products", case="c", log=tmp_path / "first-look.log")
    gate_dir = tmp_path / "products.import-gate"
    first_look.record_deferral(gate_dir, "global", "frames", [Path("/f/cuda-history.2026-12-18_22.00.00.nc")],
                               "HOST-BUDGET deferred global:CATALOG")
    first_look.record_deferral(gate_dir, "global", "frames", [Path("/f/cuda-history.2026-12-18_21.00.00.nc")], "x")
    first_look.record_deferral(gate_dir, "refined-context", "windowed", [Path("/f/a.nc"), Path("/f/b.nc")], "y")
    receipt = tmp_path / "live-frames.json"
    look._record([tmp_path / "forecast" / "cuda-history.2026-12-18_22.00.00.nc"], 0, 1.0, receipt)
    deferred = json.loads(receipt.read_text())["deferred"]
    assert deferred["global"]["frames"] == ["cuda-history.2026-12-18_21.00.00.nc", "cuda-history.2026-12-18_22.00.00.nc"]
    assert deferred["global"]["why"] == "HOST-BUDGET deferred global:CATALOG"
    assert deferred["refined-context"]["windowed"] == ["a.nc", "b.nc"] and not deferred["refined-context"]["frames"]


def test_the_budget_reads_its_memory_cgroups_limit(tmp_path):
    """A container or systemd scope with a memory limit: /proc/meminfo names the whole machine."""
    root = tmp_path / "cgroup"
    scope = root / "user.slice" / "run-1.scope"
    scope.mkdir(parents=True)
    (root / "user.slice" / "memory.max").write_text("max\n")
    (scope / "memory.max").write_text(str(62 * GiB) + "\n")
    (scope / "memory.current").write_text(str(40 * GiB) + "\n")
    (scope / "memory.stat").write_text(f"anon {30 * GiB}\ninactive_file {4 * GiB}\nactive_file {6 * GiB}\n")
    proc = tmp_path / "cgroup.self"
    proc.write_text("0::/user.slice/run-1.scope\n")
    assert first_look.cgroup_memory(proc, root) == (62 * GiB, 26 * GiB)
    # no limit anywhere up the tree: none
    (scope / "memory.max").write_text("max\n")
    assert first_look.cgroup_memory(proc, root) == (None, None)
    # cgroup v1
    v1 = root / "memory" / "job"
    v1.mkdir(parents=True)
    (v1 / "memory.limit_in_bytes").write_text(str(30 * GiB))
    (v1 / "memory.usage_in_bytes").write_text(str(10 * GiB))
    (v1 / "memory.stat").write_text(f"inactive_file {3 * GiB}\ntotal_inactive_file {GiB}\n")
    proc.write_text("4:memory:/job\n")
    assert first_look.cgroup_memory(proc, root) == (30 * GiB, 21 * GiB)
