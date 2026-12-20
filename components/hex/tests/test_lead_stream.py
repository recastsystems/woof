"""A packaged regional source (RRFS, a REFS member) downloads beside the mesh and streams its leads.

THE BREAKAGE (WOOF gate row hex-region-refs-m001, a REFS member on a 3 km region, woof hex 0.7.8 on gpuwm 3.0.16,
16 Dec 2026): the member's 28 files were downloaded only after the mesh stage, and every hourly lead was composed
before the init could start, so the first step came 204-226 s after the door's start on a customer box and the first
map 356-386 s after the order, against a 300 s bar. The download now runs beside the mesh, the init starts once the
start's lead is composed, and the boundaries (a producer suite's own case 9 included) are written hour by hour while
the forecast runs.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path

import pytest

from woof.hex import lbc_producer, regional_door
from woof.hex.lbc_stream import READY, SERIES, checked_marker, file_name

CYCLE = "2026-12-16T18"
TIMES = [f"2026-12-16_{hour:02d}:00:00" for hour in range(18, 24)] + ["2026-12-17_00:00:00"]


def _value(tmp_path, *, suite="hrrrv5", hours=6, **extra):
    return {"source": {"id": "rrfs-ens", "intermediate_row": "rrfs-ens",
                       "first_guess": {"nfglevels": 29, "nfgsoillevels": 4, "use_spechumd": "yes"}},
            "cycle": CYCLE, "lead_hours": 0, "boundary_interval_hours": 1, "hours": hours, "member": 1,
            "member_rows": ["rrfs-ens"], "start_time": TIMES[0], "stop_time": TIMES[hours],
            "paths": {"met": str(tmp_path / "met"), "work": str(tmp_path), "grib": str(tmp_path / "grib"),
                      "mesh": str(tmp_path / "mesh")},
            "forecast_args": [f"--physics-suite={suite}"] if suite else [],
            "run_switches": {"extrap_airtemp": "constant", "theta_adv_order": 3, "coef_3rd_order": 0.25,
                             "oned_underflow": "error"}, **extra}


def _args(**extra):
    return Namespace(**{"stage": "all", "skip": [], "workers": 4, "boundary_stream": None, **extra})


class _Notes:
    def __init__(self):
        self.said = []

    def note(self, text):
        self.said.append(text)


def _lead(met: Path, valid_time: str, *, body: bytes | None = None, receipt_sha: str | None = None, levels=29):
    """One lead as the engine writes it: the file, then its export receipt."""
    path = met / f"MET:{valid_time[:13]}"
    path.write_bytes(body if body is not None else f"lead {valid_time}".encode())
    (met / (path.name + ".receipt.json")).write_text(json.dumps({
        "output": {"path": str(path), "bytes": path.stat().st_size,
                   "sha256": receipt_sha or lbc_producer.sha256(path)},
        "valid_time": valid_time.replace("_", "T"), "nfglevels": levels, "nfgsoillevels": 9}))
    return path


class _Stage:
    """card_fit.BackgroundStage's surface: the publisher reads _ended, log and finish()."""

    def __init__(self, log: Path, code=0):
        self.log, self._ended, self.code = log, None, code

    def finish(self):
        return {"returncode": self.code, "log": str(self.log)}


# ---------------------------------------------------------------------------------------------------------------
# the download beside the mesh, and the plan
# ---------------------------------------------------------------------------------------------------------------
def test_a_refs_member_downloads_beside_the_mesh(tmp_path, monkeypatch):
    from woof.hex import card_fit
    started = []
    monkeypatch.setattr(card_fit, "start_stage", lambda argv, **kw: started.append(list(argv)) or Namespace())
    regional_door._PREFETCHES.clear()
    try:
        regional_door._start_one_prefetch(_args(), _value(tmp_path), _Notes())
    finally:
        regional_door._PREFETCHES.clear()
    assert len(started) == 1, "a packaged source's download must start beside the mesh stage"
    argv = started[0]
    assert argv[argv.index("--prefetch-source") + 1] == "rrfs-ens"
    assert argv[argv.index("--prefetch-source") + 4] == str(tmp_path / "met")
    assert "--member=1" in argv and [word for word in argv if word.isdigit()][-7:] == [str(h) for h in range(7)]


def test_a_packaged_row_streams_its_leads_on_a_producer_suite_and_on_mpas_suites(tmp_path):
    for suite in ("hrrrv5", None):
        plan = regional_door._regional_stream_plan(_args(), _value(tmp_path, suite=suite))
        assert plan["boundary_stream"] is True and plan["lead_stream"] is True


@pytest.mark.parametrize("args,change", [
    (_args(boundary_stream="off"), {}),
    (_args(stage="intermediate"), {}),
    (_args(skip=["forecast"]), {}),
    (_args(), {"split_boundary": True}),
    (_args(), {"parent": {"run": "x"}}),
    (_args(), {"hours": 1}),
    (_args(), {"boundary_interval_hours": 3}),
])
def test_streaming_off_a_staged_run_a_split_start_or_a_short_series_keeps_the_old_order(tmp_path, args, change):
    plan = regional_door._regional_stream_plan(args, {**_value(tmp_path), **change})
    assert plan["boundary_stream"] is False and not plan.get("lead_stream")


# ---------------------------------------------------------------------------------------------------------------
# the lead publisher
# ---------------------------------------------------------------------------------------------------------------
def test_each_checked_lead_is_published_in_order_and_the_init_reads_the_start_at_once(tmp_path):
    from woof.hex.lead_stream import FIRST_TIMES, LeadPublisher
    met = tmp_path / "met"
    met.mkdir()
    stage = _Stage(tmp_path / "compose.log")
    publisher = LeadPublisher(stage, met, TIMES, support=None, source="rrfs-ens", cycle=CYCLE,
                              poll_seconds=0.01).start()
    _lead(met, TIMES[1])                          # a later lead first: nothing is published before the start
    time.sleep(0.1)
    assert not list(met.glob("*.ready.json"))
    _lead(met, TIMES[0])
    first = publisher.wait_first()
    assert [item["valid_time"] for item in first] == TIMES[:1]
    assert not (met / f"MET:{TIMES[2][:13]}.ready.json").exists()
    value = _value(tmp_path)
    assert regional_door._FIRST_TIMES == FIRST_TIMES
    assert regional_door._met_file(value) == met / "MET:2026-12-16_18"
    guess = regional_door._first_guess(value)
    assert (guess["nfglevels"], guess["nfgsoillevels"]) == (29, 9)   # the leads' own soil, not the row's four
    for valid_time in TIMES[2:]:
        _lead(met, valid_time)
    assert publisher.join(timeout=10)
    for valid_time in TIMES:
        path = met / f"MET:{valid_time[:13]}"
        assert checked_marker(path.with_name(path.name + ".ready.json"), schema=lbc_producer.INTERMEDIATE_READY,
                              valid_time=valid_time) == path
    assert publisher.record() == {"leads": 7, "published": 7}


def test_a_lead_that_is_not_the_file_its_receipt_names_is_refused_and_every_waiter_hears_it(tmp_path):
    from woof.hex.hrrr_intermediate import IntermediateRefusal
    from woof.hex.lead_stream import LeadPublisher, LeadStreamRefusal
    met = tmp_path / "met"
    met.mkdir()
    publisher = LeadPublisher(_Stage(tmp_path / "compose.log"), met, TIMES, support=None, source="rrfs-ens",
                              cycle=CYCLE, poll_seconds=0.01).start()
    _lead(met, TIMES[0])
    assert publisher.wait_first()[0]["valid_time"] == TIMES[0]
    _lead(met, TIMES[1], receipt_sha="0" * 64)
    assert publisher.join(timeout=10)
    assert isinstance(publisher.error, LeadStreamRefusal)
    with pytest.raises(IntermediateRefusal, match="not the file its export receipt names"):
        lbc_producer.wait_intermediate_hour(met, regional_door.datetime(2026, 12, 16, 19), 1)
    other = tmp_path / "other"
    other.mkdir()
    _lead(other, TIMES[0], receipt_sha="0" * 64)
    late = LeadPublisher(_Stage(tmp_path / "compose.log"), other, TIMES, support=None, source="rrfs-ens",
                         cycle=CYCLE, poll_seconds=0.01)
    with pytest.raises(LeadStreamRefusal, match="not the file its export receipt names"):
        late.start().wait_first()


def test_a_lead_on_another_mesh_support_is_refused(tmp_path):
    from woof.hex.lead_stream import LeadStreamRefusal, checked_lead
    met = tmp_path / "met"
    met.mkdir()
    grid = tmp_path / "cull.grid.nc"
    grid.write_bytes(b"grid")
    support = met / "target-support.json"
    support.write_text(json.dumps({"mesh": {"path": str(grid), "sha256": lbc_producer.sha256(grid)}}))
    path = _lead(met, TIMES[0])
    receipt = met / (path.name + ".receipt.json")
    document = json.loads(receipt.read_text())
    document["target_support"] = {"contract_sha256": lbc_producer.sha256(support),
                                  "mesh_sha256": lbc_producer.sha256(grid)}
    receipt.write_text(json.dumps(document))
    assert checked_lead(met, TIMES[0], support=support)["sha256"] == lbc_producer.sha256(path)
    grid.write_bytes(b"another grid")
    with pytest.raises(LeadStreamRefusal, match="did not authenticate this mesh's support"):
        checked_lead(met, TIMES[0], support=support)


def test_a_compose_that_ends_without_a_lead_refuses_in_its_own_words(tmp_path):
    from woof.hex.lbc_producer import ENDPOINTS_FAILED
    from woof.hex.lead_stream import LeadPublisher, LeadStreamRefusal
    met = tmp_path / "met"
    met.mkdir()
    log = tmp_path / "compose.log"
    log.write_text("argv: [...]\nFETCH ...\nwoof hex: woof fetch --source rrfs-ens failed: HTTP Error 503\n")
    stage = _Stage(log, code=2)
    stage._ended = 1.0
    publisher = LeadPublisher(stage, met, TIMES, support=None, source="rrfs-ens", cycle=CYCLE,
                              poll_seconds=0.01).start()
    with pytest.raises(LeadStreamRefusal) as refused:
        publisher.wait_first()
    assert str(refused.value) == "woof fetch --source rrfs-ens failed: HTTP Error 503"
    assert json.loads((met / ENDPOINTS_FAILED).read_text())["message"] == str(refused.value)


_FAKE_COMPOSE = r"""
import json, sys, time, hashlib
from pathlib import Path
met = Path(sys.argv[1]); met.mkdir(parents=True, exist_ok=True)
times = sys.argv[2:]
for index, valid_time in enumerate(times):
    time.sleep(0.05 if index < 1 else 0.4)
    path = met / f"MET:{valid_time[:13]}"
    path.write_bytes(f"lead {valid_time}".encode())
    (met / (path.name + ".receipt.json")).write_text(json.dumps({
        "output": {"path": str(path), "bytes": path.stat().st_size,
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        "valid_time": valid_time.replace("_", "T"), "nfglevels": 29, "nfgsoillevels": 9}))
(met / "intermediate-receipt.json").write_text("{}")
"""


def test_the_intermediate_stage_returns_after_two_leads_and_the_rest_arrive_beside_the_forecast(tmp_path, monkeypatch):
    from woof.hex import card_fit
    script = tmp_path / "compose.py"
    script.write_text(_FAKE_COMPOSE)
    seen = []
    real = card_fit.start_stage

    def start(argv, **kw):
        seen.append(list(argv))
        return real([sys.executable, str(script), str(tmp_path / "met"), *TIMES], **kw)

    monkeypatch.setattr(card_fit, "start_stage", start)
    monkeypatch.setattr(regional_door, "_generated",
                        lambda value: {"cull": {"grid": str(tmp_path / "cull.grid.nc"), "lbc_dir": str(tmp_path / "lbc")}})
    value = _value(tmp_path, **regional_door._regional_stream_plan(_args(), _value(tmp_path)))
    notes = _Notes()
    try:
        result = regional_door._stage_one_intermediate(_args(), value, notes)
        assert result["returncode"] == 0 and result["lead_stream"] is True
        met = tmp_path / "met"
        assert (met / regional_door._FIRST_TIMES).is_file()
        assert not (met / f"MET:{TIMES[-1][:13]}.ready.json").exists(), "the stage waited for every lead"
        command = seen[0]
        assert command[:3] == [sys.executable, "-m", "woof.hex.cli"] and command[3] == "intermediate"
        assert command[command.index("--hours") + 1] == "0-6" and "--member" in command
        assert any(text.startswith("woof hex intermediate --source rrfs-ens") for text in notes.said)
        ended = regional_door._end_regional_stream(value, True)
    finally:
        regional_door._PREFETCHES.clear()
        regional_door._LEADS.clear()
    assert ended["decode"]["returncode"] == 0 and ended["leads"] == {"leads": 7, "published": 7}
    for valid_time in TIMES:
        assert (tmp_path / "met" / f"MET:{valid_time[:13]}.ready.json").is_file()


def test_the_lbc_stage_of_a_lead_streamed_producer_run_streams(tmp_path, monkeypatch):
    met = tmp_path / "met"
    met.mkdir()
    (met / regional_door._FIRST_TIMES).write_text(json.dumps({"levels": {"count": 29}, "files": []}))
    monkeypatch.setattr(regional_door, "_generated", lambda value: {"cull": {"lbc_dir": str(tmp_path / "lbc")}})
    streamed, foreground = [], []
    monkeypatch.setattr(regional_door, "_start_regional_lbc_stream",
                        lambda argv, value, lbc_dir, status: streamed.append(list(argv)) or {"returncode": 0})
    monkeypatch.setattr(regional_door, "_cli", lambda argv, status: foreground.append(list(argv)) or 0)
    value = _value(tmp_path, boundary_stream=True, lead_stream=True,
                   paths={**_value(tmp_path)["paths"], "init": str(tmp_path / "init.nc")})
    regional_door._LEADS[str(met)] = object()
    try:
        regional_door._stage_lbc(_args(), value, _Notes())
    finally:
        regional_door._LEADS.clear()
    assert not foreground and len(streamed) == 1
    argv = streamed[0]
    assert argv[0] == "lbc" and argv[argv.index("--physics-suite") + 1] == "hrrrv5"
    # A run whose leads are not streamed in this process (its intermediates reused) keeps the foreground series.
    regional_door._stage_lbc(_args(), value, _Notes())
    assert len(foreground) == 1 and len(streamed) == 1


# ---------------------------------------------------------------------------------------------------------------
# the producer's own case 9, hour by hour
# ---------------------------------------------------------------------------------------------------------------
def _producer_lbc_args(tmp_path, **extra):
    return Namespace(**{"out_dir": str(tmp_path / "lbc"), "met_dir": str(tmp_path / "met"), "start_time": TIMES[0],
                        "stop_time": TIMES[-1], "nfglevels": 29, "stream": True, "stream_interval_hours": 1,
                        "physics_suite": "hrrrv5", "boundary_recipe": None, "rrfs_worker": None,
                        "wif_climatology": None, **extra})


def test_the_producer_stream_writes_each_hour_from_the_start_and_that_hour(tmp_path, monkeypatch):
    from woof.hex.lbc_producer import INTERMEDIATE_READY, atomic_json_replace
    from woof.hex.mpasphys.rrfs import cold_start_rrfs
    met = tmp_path / "met"
    met.mkdir()
    worker = tmp_path / "rrfs_worker"
    worker.write_bytes(b"worker")
    jobs_seen = []
    series_at_first_job = []

    def run_jobs(worker_path, jobs, logs, after=None):
        receipts = []
        for job in jobs:
            jobs_seen.append(json.loads(json.dumps(job)))
            config = job["config"]
            if job["stage"] == "artifact":
                Path(config["output"]).write_bytes(b"carrier")
            else:
                if not series_at_first_job:
                    series_at_first_job.append(json.loads((tmp_path / "lbc" / "lbc-series.json").read_text()))
                assert Path(config["grid_path"]).read_bytes() == b"carrier"
                for interval in config["intervals"]:
                    out = Path(config["out_dir"]) / file_name(interval["valid_time"])
                    out.write_bytes(f"{config['start_time']}|{config['stop_time']}|{interval['valid_time']}".encode())
            receipts.append({"stage": job["stage"], "seconds": 0.0, "log": str(logs), "result": None})
        return receipts

    monkeypatch.setattr(cold_start_rrfs, "run_jobs", run_jobs)
    monkeypatch.setattr(cold_start_rrfs, "resolve_worker", lambda row, explicit=None: worker)
    monkeypatch.setattr(cold_start_rrfs, "resolve_aerosol_table", lambda explicit=None: tmp_path / "gocart.nc")
    producer = cold_start_rrfs.producer_for_suite("hrrrv5")
    arguments = _producer_lbc_args(tmp_path)
    (tmp_path / "init.nc").write_bytes(b"init")

    def publish():
        for valid_time in TIMES:
            time.sleep(0.05)
            path = met / f"MET:{valid_time[:13]}"
            path.write_bytes(f"lead {valid_time}".encode())
            atomic_json_replace(path.with_name(path.name + ".ready.json"), {
                "schema": INTERMEDIATE_READY, "valid_time": valid_time, "path": str(path),
                "bytes": path.stat().st_size, "sha256": lbc_producer.sha256(path)})

    thread = threading.Thread(target=publish)
    thread.start()
    from woof.hex import hrrr_intermediate
    assert hrrr_intermediate._run_producer_lbc(arguments, producer, tmp_path / "init.nc") == 0
    thread.join()
    lbc = tmp_path / "lbc"
    assert series_at_first_job[0] == {"schema": SERIES, "valid_times": TIMES}
    assert [job["stage"] for job in jobs_seen] == ["artifact"] + ["case9"] * 6
    for index, job in enumerate(job for job in jobs_seen if job["stage"] == "case9"):
        config = job["config"]
        assert (config["start_time"], config["stop_time"]) == (TIMES[0], TIMES[-1])
        assert [item["valid_time"] for item in config["intervals"]] == [TIMES[0], TIMES[index + 1]]
        assert config["fg_interval_seconds"] == 3600
    for valid_time in TIMES:
        data = checked_marker(lbc / (file_name(valid_time) + ".ready.json"), schema=READY, valid_time=valid_time)
        assert data.read_bytes() == f"{TIMES[0]}|{TIMES[-1]}|{valid_time}".encode()
    receipt = json.loads((lbc / "lbc-door-receipt.json").read_text())
    assert receipt["series"]["complete"] is True and receipt["streamed"] is True
    assert [item["valid_time"] for item in receipt["intermediates"]] == TIMES and len(receipt["files"]) == 7
    assert not (lbc / ".lead-stream" / "carrier.nc").exists()


def test_a_failed_producer_hour_leaves_its_words_for_the_forecast(tmp_path, monkeypatch):
    from woof.hex.hrrr_intermediate import IntermediateRefusal
    from woof.hex.lbc_producer import ENDPOINTS_FAILED, atomic_json_replace
    from woof.hex.mpasphys.rrfs import cold_start_rrfs
    met = tmp_path / "met"
    met.mkdir()
    atomic_json_replace(met / ENDPOINTS_FAILED, {"message": "woof fetch failed: HTTP Error 503"})
    producer = cold_start_rrfs.producer_for_suite("hrrrv5")
    with pytest.raises(IntermediateRefusal, match="HTTP Error 503"):
        lbc_producer.run_producer_stream(_producer_lbc_args(tmp_path), producer, tmp_path / "init.nc")
    assert "HTTP Error 503" in json.loads((tmp_path / "lbc" / "lbc-failed.json").read_text())["error"]
