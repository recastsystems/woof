"""`regional --stage lbc` returns a complete boundary series (WOOF 1.2.3 b1 on hex 0.7.6, 9 Dec 2026).

THE BREAKAGE: for a producer suite the boundary stage returns after the first two hours and a background producer
writes the rest; the stage returned while hours were still being written and its door receipt listed 2 of the 5
files its own lbc-series.json names, and a later --stage lbc reused the folder as complete. These tests build a real
streamed series folder (schedule, files, checked ready receipts) whose last three hours arrive after the stage is
called, and hold the stage to: it returns only when every scheduled hour is complete, and its receipt lists all of
them."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from woof.hex import regional_door
from woof.hex.lbc_stream import READY, SERIES, atomic_json, file_name, sha256

TIMES = [f"2026-12-08_{hour:02d}:00:00" for hour in range(17, 22)]


def _write_hour(folder: Path, when: str) -> str:
    path = folder / file_name(when)
    path.write_bytes(when.encode() * 64)
    atomic_json(path.with_name(path.name + ".ready.json"),
                {"schema": READY, "valid_time": when, "path": str(path), "bytes": path.stat().st_size,
                 "sha256": sha256(path)})
    return str(path)


def _streamed_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "lbc"
    folder.mkdir()
    atomic_json(folder / "lbc-series.json", {"schema": SERIES, "valid_times": TIMES})
    first = [_write_hour(folder, when) for when in TIMES[:2]]
    (folder / "lbc-door-receipt.json").write_text(json.dumps(
        {"schema": "gpuwm-hex.lbc-door/v1", "route": "init-producer case 9", "files": first}))
    return folder


def _late_producer(folder: Path, delay: float) -> threading.Thread:
    def run():
        time.sleep(delay)
        for when in TIMES[2:]:
            _write_hour(folder, when)
            time.sleep(0.05)
    thread = threading.Thread(target=run)
    thread.start()
    return thread


class _Status:
    def __init__(self):
        self.notes = []

    def note(self, text):
        self.notes.append(text)


def test_stage_lbc_returns_only_a_complete_series(tmp_path, monkeypatch):
    folder = _streamed_folder(tmp_path)
    monkeypatch.setattr(regional_door, "_generated", lambda value: {"cull": {"lbc_dir": str(folder)}})
    producer = _late_producer(folder, 0.4)
    result = regional_door._stage_lbc(SimpleNamespace(stage="lbc", skip=(), boundary_recipe=None),
                                      {"parent": None}, _Status())
    producer.join()
    assert result["returncode"] == 0
    for when in TIMES:
        assert (folder / (file_name(when) + ".ready.json")).is_file(), when
    receipt = json.loads((folder / "lbc-door-receipt.json").read_text())
    assert [Path(p).name for p in receipt["files"]] == [file_name(when) for when in TIMES]
    assert receipt["series"]["complete"] is True


def test_a_foreground_series_is_returned_as_it_is(tmp_path, monkeypatch):
    folder = tmp_path / "lbc"
    folder.mkdir()
    (folder / "lbc-door-receipt.json").write_text(json.dumps({"schema": "gpuwm-hex.lbc-door/v1", "files": []}))
    monkeypatch.setattr(regional_door, "_generated", lambda value: {"cull": {"lbc_dir": str(folder)}})
    result = regional_door._stage_lbc(SimpleNamespace(stage="lbc", skip=(), boundary_recipe=None),
                                      {"parent": None}, _Status())
    assert result == {"returncode": 0, "reused": True}


# ------------------------------------------------------------------------------------------ a run made longer

def _longer(tmp_path, monkeypatch, stop):
    value = {"start_time": "2025-05-16_18:00:00", "stop_time": stop, "boundary_stop_time": stop, "lead_hours": 0,
             "hours": 6, "paths": {"init": "init.nc", "met": str(tmp_path / "met")}, "run_switches": {},
             "source": {"intermediate_row": "hrrr"}}
    monkeypatch.setattr(regional_door, "_generated", lambda value: {"cull": {"lbc_dir": str(tmp_path / "lbc")}})
    monkeypatch.setattr(regional_door, "_first_guess", lambda value, boundary: {"nfglevels": 51, "use_spechumd": "on"})
    monkeypatch.setattr(regional_door, "_producer_suite", lambda value: None)
    monkeypatch.setattr(regional_door, "_init_suite_argv", lambda value: [])
    value["run_switches"] = {"extrap_airtemp": "linear", "theta_adv_order": 3, "coef_3rd_order": 0.25,
                             "oned_underflow": "on"}
    ran = []
    monkeypatch.setattr(regional_door, "_cli", lambda argv, status: ran.append(argv) or 0)
    return value, ran


def test_boundaries_that_end_before_a_longer_run_are_written_again(tmp_path, monkeypatch):
    # Seen on a card: `woof hex resume RUN --hours 7` on a finished 6 h region reused its 6 h boundaries and stopped
    # at 6 h ("no lbc file is valid strictly after 2025-05-17_00:00:00").
    folder = tmp_path / "lbc"
    folder.mkdir()
    folder.joinpath("lbc-door-receipt.json").write_text(json.dumps({"files": [
        {"path": str(folder / f"lbc.2025-05-{16 + (h // 24)}_{h % 24:02d}.00.00.nc")} for h in range(18, 25)]}))
    value, ran = _longer(tmp_path, monkeypatch, "2025-05-17_01:00:00")
    status = _Status()
    result = regional_door._stage_lbc(SimpleNamespace(boundary_recipe=None), value, status)
    assert ran and "--stop-time" in ran[0] and ran[0][ran[0].index("--stop-time") + 1] == "2025-05-17_01:00:00"
    assert not result.get("reused") and folder.is_dir() and not any(folder.iterdir())
    assert [(aside / "lbc-door-receipt.json").is_file() for aside in tmp_path.glob("lbc.shorter-*")] == [True]
    assert "written again" in status.notes[0]


def test_boundaries_that_reach_the_end_are_used_as_they_are(tmp_path, monkeypatch):
    folder = tmp_path / "lbc"
    folder.mkdir()
    folder.joinpath("lbc-door-receipt.json").write_text(json.dumps({"files": [
        {"path": str(folder / f"lbc.2025-05-{16 + (h // 24)}_{h % 24:02d}.00.00.nc")} for h in range(18, 25)]}))
    value, ran = _longer(tmp_path, monkeypatch, "2025-05-17_00:00:00")
    monkeypatch.setattr(regional_door, "finish_boundary_series", lambda folder, status: None)
    result = regional_door._stage_lbc(SimpleNamespace(boundary_recipe=None), value, _Status())
    assert result["reused"] and not ran


def test_intermediates_that_end_before_a_longer_run_are_decoded_again(tmp_path):
    met = tmp_path / "met"
    met.mkdir()
    met.joinpath("intermediate-receipt.json").write_text(json.dumps({"hours": [0, 1, 2, 3, 4, 5, 6]}))
    value = {"lead_hours": 0, "hours": 7, "source": {"intermediate_row": "hrrr"}}
    assert not regional_door._intermediate_reaches(met, value)
    assert regional_door._intermediate_reaches(met, {**value, "hours": 6})
    status = _Status()
    regional_door._set_aside_if_short(met / "intermediate-receipt.json", False, status)
    assert met.is_dir() and not any(met.iterdir())
    assert [(aside / "intermediate-receipt.json").is_file() for aside in tmp_path.glob("met.shorter-*")] == [True]
