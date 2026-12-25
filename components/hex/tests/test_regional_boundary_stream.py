"""The regional door's table road streams its boundary times, and a boundary series 3 h apart streams at its own step.

THE BREAKAGE (hex regions from ICON-EU and ICON-D2 through `woof hex regional`, a home node, 12 Dec 2026, beside the
country door's fix for a recorded run): the regional door's intermediate stage waited for every boundary time's
download and decode, and its lbc stage for every boundary file, before the forecast could start; and `lbc --stream`
read every whole hour, so a series 3 h apart (IFS, a 3-hourly ICON lead) could not stream at all.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from argparse import Namespace
from pathlib import Path

import pytest

from woof.hex import lbc_producer, regional_door
from woof.hex.lbc_stream import checked_marker


def _value(tmp_path, source="icon-eu", step=1, hours=6, **extra):
    from woof.hex.regional_door import resolve_regional_source
    row = resolve_regional_source(source)[1]
    return {"source": {"id": row["id"], "intermediate_row": None, "first_guess": row["first_guess"],
                       "display_name": row["display_name"]},
            "cycle": "2026-12-12T06", "lead_hours": 0, "boundary_interval_hours": step, "hours": hours,
            "paths": {"met": str(tmp_path / "met"), "work": str(tmp_path)}, "point_deg": [45.46, 9.19],
            "radius_km": 50.0, "background_km": 96.0, "forecast_args": [], **extra}


def _args(**extra):
    return Namespace(**{"stage": "all", "skip": [], "workers": 4, "boundary_stream": None, **extra})


# ---------------------------------------------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------------------------------------------
def test_an_icon_eu_region_streams_and_cuts_its_boundary_times_to_the_region(tmp_path):
    plan = regional_door._regional_stream_plan(_args(), _value(tmp_path))
    assert plan["boundary_stream"] is True
    south, west, north, east = plan["boundary_window"]
    assert south < 45.46 < north and west < 9.19 < east


def test_an_icon_d2_window_is_in_its_own_longitudes_and_clamps_to_its_domain(tmp_path):
    value = _value(tmp_path, "icon-d2")
    value["point_deg"] = [50.11, 8.68]
    window = regional_door._regional_stream_plan(_args(), value)["boundary_window"]
    assert window is not None and window[1] < 0 < 8.68 < window[3]     # west of D2's 0 E: the domain clamps it
    from woof.hex.init_sources import windowed_target
    row = regional_door.resolve_regional_source("icon-d2")[1]
    cut = windowed_target(row["remap"]["target"], tuple(window))
    assert cut.split()[0] == "0" and int(cut.split()[4]) <= int(row["remap"]["target"].split()[4])


@pytest.mark.parametrize("change", [
    {"forecast_args": ["--forecast-arg=--physics-suite=hrrrv5", "--physics-suite=hrrrv5"]},
    {"split_boundary": True},
    {"parent": {"run": "x"}},
])
def test_a_producer_suite_a_split_start_or_a_parent_keeps_the_old_order(tmp_path, change):
    value = _value(tmp_path, "gfs", **change)
    assert regional_door._regional_stream_plan(_args(), value)["boundary_stream"] is False


def test_a_staged_run_or_streaming_off_keeps_the_old_order(tmp_path):
    for args in (_args(stage="intermediate"), _args(skip=["forecast"]), _args(boundary_stream="off")):
        assert regional_door._regional_stream_plan(args, _value(tmp_path))["boundary_stream"] is False


def test_a_long_gfs_region_streams_and_takes_no_window_and_a_short_one_keeps_the_old_order(tmp_path, monkeypatch):
    from woof.hex import cpu_budget
    monkeypatch.setattr(cpu_budget, "available_cpus", lambda: 24)
    plan = regional_door._regional_stream_plan(_args(), _value(tmp_path, "gfs", hours=48))
    assert plan["boundary_stream"] is True and plan["boundary_window"] is None
    # Seven hourly times on eight decode workers: the old order fetches them all at once, streaming gains nothing.
    assert regional_door._regional_stream_plan(_args(), _value(tmp_path, "gfs", hours=6))["boundary_stream"] is False
    # On four processors the same seven times outnumber the four workers, so they stream.
    monkeypatch.setattr(cpu_budget, "available_cpus", lambda: 4)
    assert regional_door._regional_stream_plan(_args(), _value(tmp_path, "gfs", hours=6))["boundary_stream"] is True


# ---------------------------------------------------------------------------------------------------------------
# the table road's decode, two times at a time
# ---------------------------------------------------------------------------------------------------------------
def _fake_init_source(calls, fail_lead=None, delay=0.02, pair=None):
    def run(argv, stdout=None, stderr=None, **kw):
        out = Path(argv[argv.index("--out-dir") + 1])
        lead = int(argv[argv.index("--lead-hours") + 1])
        calls.append((lead, list(argv)))
        if pair is not None and len(calls) <= 2:
            # The first two calls hold each other: a third can start only once one of them is done, however
            # late a loaded machine schedules the second worker (it failed under load as [0, 2]).
            pair.wait(timeout=30)
        time.sleep(delay)
        if lead == fail_lead:
            return subprocess.CompletedProcess(argv, 3)
        met = out / f"MET:2026-12-12_{6 + lead:02d}"
        met.write_bytes(f"lead {lead}".encode())
        (out / "init-source-receipt.json").write_text(json.dumps({
            "decode": {"met": str(met), "met_sha256": lbc_producer.sha256(met)},
            "effective_first_guess": {"nfglevels": 27}}))
        return subprocess.CompletedProcess(argv, 0)
    return run


def test_streamed_times_go_two_at_a_time_cut_to_the_window_and_publish_ready_markers(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(regional_door.subprocess, "run", _fake_init_source(calls, pair=threading.Barrier(2)))
    value = _value(tmp_path, boundary_stream=True, boundary_window=[40.0, 0.0, 50.0, 20.0], boundary_stream_workers=8,
                   boundary_stream_times=2, boundary_stream_single=True)
    regional_door._stage_intermediate_from_table(Namespace(workers=8), value, Namespace(note=lambda text: None))
    met = Path(value["paths"]["met"])
    assert sorted(lead for lead, _ in calls[:2]) == [0, 1]
    for lead, argv in calls:
        windowed = [word for word in argv if word.startswith("--remap-window=")]
        assert windowed == ([] if lead == 0 else ["--remap-window=40.0000,0.0000,50.0000,20.0000"])
        assert argv[argv.index("--objects-at-once") + 1] == "32"
    for lead in range(7):
        data = checked_marker(met / f"MET:2026-12-12_{6 + lead:02d}.ready.json",
                              schema=lbc_producer.INTERMEDIATE_READY)
        assert data.read_bytes() == f"lead {lead}".encode()
    first = json.loads((met / regional_door._FIRST_TIMES).read_text())
    assert first["levels"] == {"count": 27} and len(first["files"]) == 2
    assert (met / "intermediate-receipt.json").is_file()


def test_the_first_guess_reads_the_first_two_times_before_the_last_one_exists(tmp_path):
    value = _value(tmp_path)
    met = Path(value["paths"]["met"])
    met.mkdir()
    (met / regional_door._FIRST_TIMES).write_text(json.dumps({"levels": {"count": 27}}))
    assert regional_door._first_guess(value)["nfglevels"] == 27


def test_a_failed_time_is_written_at_once_and_the_first_times_wait_refuses_by_name(tmp_path, monkeypatch):
    monkeypatch.setattr(regional_door.subprocess, "run", _fake_init_source([], fail_lead=1))
    value = _value(tmp_path, boundary_stream=True, boundary_stream_workers=8)
    with pytest.raises(regional_door.RegionalRefusal, match="lead 1 h exited 3"):
        regional_door._stage_intermediate_from_table(Namespace(workers=8), value, Namespace(note=lambda text: None))
    met = Path(value["paths"]["met"])
    assert "lead 1 h" in (met / lbc_producer.ENDPOINTS_FAILED).read_text()
    started = time.monotonic()
    with pytest.raises(regional_door.RegionalRefusal, match="could not be fetched or decoded"):
        regional_door._join_first_boundary_times(met, value, Namespace(note=lambda text: None))
    assert time.monotonic() - started < 5


# ---------------------------------------------------------------------------------------------------------------
# a series 3 h apart
# ---------------------------------------------------------------------------------------------------------------
def test_lbc_stream_runs_at_the_series_own_step(tmp_path, monkeypatch):
    from woof.hex.hrrr_intermediate import IntermediateRefusal
    monkeypatch.setattr(lbc_producer, "lbc_physics_mode", lambda engine, mode, hydrometeors=None: ([], None))
    met_dir, out = tmp_path / "met", tmp_path / "lbc"
    met_dir.mkdir()
    (met_dir / lbc_producer.ENDPOINTS_FAILED).write_text("{}")
    arguments = Namespace(start_time="2026-12-12_06:00:00", stop_time="2026-12-12_12:00:00", out_dir=str(out),
                          met_dir=str(met_dir), physics_mode="correct", grid=str(tmp_path / "init.nc"),
                          stream_interval_hours=3)
    with pytest.raises(IntermediateRefusal, match="boundary hour 2026-12-12_06:00:00"):
        lbc_producer.run_stream(arguments, tmp_path / "rw_mpas_lbc")
    series = json.loads((out / "lbc-series.json").read_text())
    assert series["valid_times"] == ["2026-12-12_06:00:00", "2026-12-12_09:00:00", "2026-12-12_12:00:00"]
    assert series["interval_seconds"] == 10800
    from woof.hex.lbc_stream import series_document
    assert series_document(out)["valid_times"][1] == "2026-12-12_09:00:00"


def test_the_lbc_command_takes_the_step():
    import sys
    completed = subprocess.run([sys.executable, "-m", "woof.hex.cli", "lbc", "--help"], capture_output=True, text=True)
    assert "--stream-interval-hours" in completed.stdout


def test_a_country_region_from_ifs_streams_at_3_hours(tmp_path):
    import sys
    argv = [sys.executable, "-m", "woof.hex.cli", "country", "--point", "45.460,9.190", "--radius-km", "50",
            "--fine-dx-m", "3000", "--background-km", "96", "--cycle", "2026-12-12T00", "--hours", "48",
            "--history-every-minutes", "60", "--work-dir", str(tmp_path / "run"), "--skip", "score",
            "--stage", "plan", "--source", "ifs", "--forecast-arg=--physics-suite=convection_permitting"]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr[-2000:]
    plan = json.loads(completed.stdout)
    assert plan["boundary_stream"] is True and plan["boundary_stream_interval_hours"] == 3
    # Twelve hours, five times 3 h apart: one batch of the endpoint workers, so the old order.
    short = [a if a != "48" else "12" for a in argv]
    short[short.index("--work-dir") + 1] = str(tmp_path / "short")
    short += ["--endpoint-workers", "8"]                              # whatever this machine's processors would give
    assert json.loads(subprocess.run(short, capture_output=True, text=True, timeout=300).stdout)["boundary_stream"] is False


def test_a_dwd_row_streams_two_times_at_once_and_a_byte_range_row_all_its_workers(tmp_path):
    eu = regional_door._regional_stream_plan(_args(), _value(tmp_path))
    gfs = regional_door._regional_stream_plan(_args(), _value(tmp_path, "gfs", hours=48))
    assert (eu["boundary_stream_times"], eu["boundary_stream_single"]) == (2, True)
    assert gfs["boundary_stream_times"] == gfs["boundary_stream_workers"] and gfs["boundary_stream_single"] is False


def test_a_forecast_its_boundary_times_stopped_refuses_with_the_times_words_and_keeps_its_hours(tmp_path):
    forecast = tmp_path / "forecast"
    forecast.mkdir()
    (forecast / "history.2026-12-12_06.00.00.nc").write_bytes(b"x")
    value = _value(tmp_path)
    value["paths"]["forecast"] = str(forecast)
    ended = {"forecast_ok": False, "endpoint_failed": "init-source for lead 9 h exited 2 with 0 intermediates; see x"}
    assert regional_door._stream_stopped_forecast(value, ended).startswith("init-source for lead 9 h exited 2")
    # The run again goes on from the forecast's checkpoint (woof.hex.forecast_resume), so nothing it made is removed.
    assert (forecast / "history.2026-12-12_06.00.00.nc").read_bytes() == b"x"
    assert regional_door._stream_stopped_forecast(value, {"forecast_ok": False, "lbc": {"running": True}}) is None


def test_a_streamed_runs_init_finds_its_start_among_the_first_two_times(tmp_path):
    """The init stage read intermediate-receipt.json, which a streamed run writes only after its last time
    (ICON-EU, a home node, 12 Dec 2026: FileNotFoundError at the init stage)."""
    value = _value(tmp_path)
    value["start_time"] = "2026-12-12_06:00:00"
    met = Path(value["paths"]["met"])
    met.mkdir()
    (met / regional_door._FIRST_TIMES).write_text(json.dumps({"files": [
        {"lead_hours": 0, "path": str(met / "MET:2026-12-12_06")}, {"lead_hours": 1, "path": str(met / "MET:2026-12-12_07")}]}))
    assert regional_door._met_file(value) == met / "MET:2026-12-12_06"


# ---------------------------------------------------------------------------------------------------------------
# a retried attempt in the same work dir (fold check of the regional rows, 12 Dec 2026)
# ---------------------------------------------------------------------------------------------------------------
def _decoding_init_source(calls, fail=None, said=None):
    """init-source as the door calls it, leaving the decode receipt lbc_producer.reusable_decode matches."""
    from woof.hex.init_sources import load_table
    table = load_table(None)["_sha256"]

    def run(argv, stdout=None, stderr=None, **kw):
        out = Path(argv[argv.index("--out-dir") + 1])
        lead = int(argv[argv.index("--lead-hours") + 1])
        calls.append(lead)
        if lead == fail:
            if said and stdout is not None:
                stdout.write(f"woof hex: {said}\n")
                stdout.flush()
            return subprocess.CompletedProcess(argv, 2)
        met = out / f"MET:2026-12-12_{6 + lead:02d}"
        met.write_bytes(f"lead {lead}".encode())
        named = next((word.split("=", 1)[1] for word in argv if word.startswith("--remap-window=")), None)
        (out / "init-source-receipt.json").write_text(json.dumps({
            "table": {"sha256": table}, "source": argv[argv.index("--source") + 1],
            "source_cycle": argv[argv.index("--cycle") + 1].replace("T", "_") + ":00:00", "lead_hours": lead,
            "member": None, "remap_window": [float(x) for x in named.split(",")] if named else None,
            "decode": {"met": str(met), "met_sha256": lbc_producer.sha256(met)},
            "effective_first_guess": {"nfglevels": 27}}))
        return subprocess.CompletedProcess(argv, 0)
    return run


class _Stage:
    """card_fit's background stage as the door holds it: started, not ended."""
    _ended = None

    def finish(self):
        return {"returncode": 0, "log": "x", "wall_seconds": 0.0}

    def cancel(self):
        self.cancelled = True


def _streamed(tmp_path, **extra):
    value = _value(tmp_path, boundary_stream=True, boundary_stream_workers=8, boundary_stream_times=2,
                   boundary_stream_single=True, **extra)
    (tmp_path / "regional-plan.json").write_text(json.dumps(value))
    return value


def test_a_retry_after_lead_0_failed_fetches_again_instead_of_reading_the_first_attempts_failure(tmp_path, monkeypatch):
    """The release blocker: attempt 1's source-endpoints-failed.json refused attempt 2 before its decode ran."""
    import threading
    from woof.hex import card_fit
    note = Namespace(note=lambda text: None)
    value = _streamed(tmp_path)
    met = Path(value["paths"]["met"])
    monkeypatch.setattr(regional_door.subprocess, "run", _decoding_init_source([], fail=0))
    with pytest.raises(regional_door.RegionalRefusal):
        regional_door._stage_intermediate_from_table(Namespace(workers=8), value, note)
    assert (met / lbc_producer.ENDPOINTS_FAILED).is_file()
    # Attempt 2: the door starts the decode beside the mesh (its own process gets going later) and then waits.
    monkeypatch.setattr(card_fit, "start_stage", lambda argv, **kw: _Stage())
    regional_door._start_table_decode(Namespace(workers=8), value, note)
    assert not (met / lbc_producer.ENDPOINTS_FAILED).exists()
    calls = []
    monkeypatch.setattr(regional_door.subprocess, "run", _decoding_init_source(calls))
    decode = threading.Timer(0.5, regional_door._stage_intermediate_from_table, (Namespace(workers=8), value, note))
    decode.start()
    try:
        joined = regional_door._join_first_boundary_times(met, value, note)
    finally:
        decode.join()
        regional_door._PREFETCHES.clear()
    assert joined["streamed"] is True and 0 in calls


def test_a_retry_after_a_later_time_failed_reads_no_stale_first_times_and_fetches_only_what_failed(tmp_path, monkeypatch):
    from woof.hex import card_fit
    note = Namespace(note=lambda text: None)
    value = _streamed(tmp_path)
    met = Path(value["paths"]["met"])
    first = []
    monkeypatch.setattr(regional_door.subprocess, "run", _decoding_init_source(first, fail=3))
    with pytest.raises(regional_door.RegionalRefusal):
        regional_door._stage_intermediate_from_table(Namespace(workers=8), value, note)
    assert (met / regional_door._FIRST_TIMES).is_file() and list(met.glob("MET:*.ready.json"))
    monkeypatch.setattr(card_fit, "start_stage", lambda argv, **kw: _Stage())
    regional_door._start_table_decode(Namespace(workers=8), value, note)
    regional_door._PREFETCHES.clear()
    # Nothing of attempt 1 is left for the init or the boundary writer to read before the new decode publishes it.
    assert not (met / regional_door._FIRST_TIMES).exists() and not list(met.glob("MET:*.ready.json"))
    calls = []
    monkeypatch.setattr(regional_door.subprocess, "run", _decoding_init_source(calls))
    regional_door._stage_intermediate_from_table(Namespace(workers=8), value, note)
    # The times attempt 1 finished are reused by their receipt and sha256: attempt 2 fetches the failed time and only
    # the times attempt 1 never started (its workers stop taking times once one fails, so how many it started is
    # the scheduler's; hex 0.7.7 fold: 2 runs in 5 started all seven).
    assert 3 in calls and sorted(calls) == sorted({3} | (set(range(7)) - set(first)))
    for lead in range(7):
        checked_marker(met / f"MET:2026-12-12_{6 + lead:02d}.ready.json", schema=lbc_producer.INTERMEDIATE_READY)


def test_a_failed_time_carries_the_providers_words_to_the_refusal(tmp_path, monkeypatch):
    said = ("https://opendata.dwd.de/x/PT001H00M.grib2 could not be read after 40 attempts (HTTP Error 503: Service "
            "Unavailable); no partial product is kept")
    note = Namespace(note=lambda text: None)
    value = _streamed(tmp_path)
    met = Path(value["paths"]["met"])
    monkeypatch.setattr(regional_door.subprocess, "run", _decoding_init_source([], fail=1, said=said))
    with pytest.raises(regional_door.RegionalRefusal, match=r"lead 1 h exited 2 with 0 intermediates: https://.*"
                                                            r"HTTP Error 503"):
        regional_door._stage_intermediate_from_table(Namespace(workers=8), value, note)
    assert "HTTP Error 503" in json.loads((met / lbc_producer.ENDPOINTS_FAILED).read_text())["message"]
    with pytest.raises(regional_door.RegionalRefusal) as refused:
        regional_door._join_first_boundary_times(met, value, note)
    assert "HTTP Error 503: Service Unavailable" in str(refused.value) and '"valid_time"' not in str(refused.value)


# ---------------------------------------------------------------------------------------------------------------
# the boundary window: the plan's own reach, checked on every path
# ---------------------------------------------------------------------------------------------------------------
def test_the_window_is_sized_from_the_plans_coverage_reach(tmp_path):
    """A drawn 2000 x 600 km north-south ellipse: the window took the equal-area radius (about 1,918 km of reach)
    against a cull reaching about 2,190 km."""
    value = _value(tmp_path, "icon", coverage_reach_km=2190.0)
    value["point_deg"], value["radius_km"] = [10.0, 100.0], (1000.0 * 300.0) ** 0.5
    south, west, north, east = regional_door._regional_stream_plan(_args(), value)["boundary_window"]
    assert (10.0 - south) * 111.195 >= 2190.0 + 111.195 and (north - 10.0) * 111.195 >= 2190.0 + 111.195


def test_a_drawn_tall_ellipse_plans_a_window_past_its_cull(tmp_path):
    import sys
    argv = [sys.executable, "-m", "woof.hex.cli", "regional", "--ellipse=10.0,100.0,1000,300,0", "--fine-dx-m", "3000",
            "--background-km", "96", "--source", "icon", "--cycle", "2026-12-12T06", "--hours", "6",
            "--history-every-minutes", "60", "--work-dir", str(tmp_path / "run"), "--stage", "plan",
            "--forecast-arg=--physics-suite=convection_permitting"]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr[-2000:]
    plan = json.loads(completed.stdout)
    south, west, north, east = plan["boundary_window"]
    reach = plan["coverage_reach_km"]
    assert reach > 1000.0 * 1.35 and (10.0 - south) * 111.195 > reach + 111.195 and (north - 10.0) * 111.195 > reach + 111.195


def _cull(tmp_path, monkeypatch, lats, lons):
    import numpy as np
    from netCDF4 import Dataset
    grid = tmp_path / "cull.nc"
    with Dataset(str(grid), "w") as data:
        data.createDimension("nCells", len(lats))
        data.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lats)
        data.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lons)
    monkeypatch.setattr(regional_door, "_generated", lambda value: {"cull": {"grid": str(grid)}})


def test_a_cull_the_window_cannot_serve_drops_the_window_and_decodes_whole_on_a_streamed_run(tmp_path, monkeypatch):
    from woof.hex import card_fit
    _cull(tmp_path, monkeypatch, [45.0, 49.6], [10.0, 10.0])
    value = _streamed(tmp_path, boundary_window=[40.0, 0.0, 50.0, 20.0])
    value["source"]["id"] = "icon"
    (tmp_path / "regional-plan.json").write_text(json.dumps(value))
    met = Path(value["paths"]["met"])
    met.mkdir()
    first = _Stage()
    regional_door._PREFETCHES[str(met)] = first
    restarted = []
    monkeypatch.setattr(card_fit, "start_stage", lambda argv, **kw: restarted.append(argv) or _Stage())
    try:
        held = regional_door._hold_boundary_window(_args(), value, Namespace(note=lambda text: None))
    finally:
        regional_door._PREFETCHES.clear()
    assert held["dropped"] == [40.0, 0.0, 50.0, 20.0] and held["window"] is None and first.cancelled
    assert value["boundary_window"] is None and restarted
    assert json.loads((tmp_path / "regional-plan.json").read_text())["boundary_window"] is None


def test_the_window_is_checked_on_the_old_order_too_and_its_times_decode_whole(tmp_path, monkeypatch):
    _cull(tmp_path, monkeypatch, [45.0, 49.6], [10.0, 10.0])
    value = _value(tmp_path, "icon", boundary_window=[40.0, 0.0, 50.0, 20.0])
    (tmp_path / "regional-plan.json").write_text(json.dumps(value))
    calls = []

    def run(argv, stdout=None, stderr=None, **kw):
        calls.append(argv)
        return _decoding_init_source([])(argv, stdout=stdout)
    monkeypatch.setattr(regional_door.subprocess, "run", run)
    result = regional_door._stage_one_intermediate(Namespace(workers=8), value, Namespace(note=lambda text: None))
    assert result["returncode"] == 0 and result["boundary_window"]["dropped"]
    assert calls and not [word for argv in calls for word in argv if word.startswith("--remap-window")]


def test_a_window_clamped_to_icon_d2s_domain_needs_no_degree_inside_that_edge(tmp_path, monkeypatch):
    _cull(tmp_path, monkeypatch, [44.2, 50.0], [0.3, 8.0])
    value = _value(tmp_path, "icon-d2", boundary_window=[38.0, -6.0, 56.0, 20.0])
    checked = regional_door._check_regional_window(value)
    assert checked["inside"] is True
