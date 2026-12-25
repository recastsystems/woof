"""A resumed global run's maps, export and scoring take the whole run (woof.hex.global_door.join_resumed)."""

from __future__ import annotations

import time

from woof.hex import global_door
from woof.hex.products_door import discover_histories

STEMS = ("history", "diag", "gfs-sfcf")


def _hours(folder, hours, word):
    folder.mkdir(exist_ok=True)
    for hour in hours:
        for stem in STEMS:
            (folder / f"{stem}.2026-12-16_{hour:02d}.00.00.nc").write_text(f"{word} {stem} {hour}")
    return folder


def _read(folder):
    return {path.name.split("_")[1][:2]: path.read_text().split()[0] for path in discover_histories(folder)}


class _Status:
    def __init__(self):
        self.notes = []

    def note(self, text):
        self.notes.append(text)


def test_the_hours_before_a_resume_come_back_and_the_newer_stretch_wins(tmp_path):
    first = _hours(tmp_path / "forecast.resumed-from-20261216T120000Z", range(0, 5), "first")
    _hours(tmp_path / "forecast.resumed-from-20261216T180000Z", range(3, 8), "second")
    (first / "restart.2026-12-16_02.00.00.nc").write_text("restart")
    (first / "checkpoint.f002.pkl").write_text("checkpoint")
    forecast = _hours(tmp_path / "forecast", range(6, 9), "third")
    assert len(global_door.join_resumed(forecast)) == 6 * len(STEMS)
    assert _read(forecast) == {"00": "first", "01": "first", "02": "first", "03": "second", "04": "second",
                               "05": "second", "06": "third", "07": "third", "08": "third"}
    assert not list(forecast.glob("restart*")) and not list(forecast.glob("*.pkl"))
    assert _read(first)["04"] == "first", "the folder moved aside keeps its own files"
    assert global_door.join_resumed(forecast) == [], "a second call adds nothing"


def test_a_forecast_with_no_output_yet_is_left_alone(tmp_path):
    _hours(tmp_path / "forecast.resumed-from-20261216T120000Z", range(0, 5), "first")
    assert global_door.join_resumed(tmp_path / "forecast") == []
    (tmp_path / "forecast").mkdir()
    assert global_door.join_resumed(tmp_path / "forecast") == []


def test_it_happens_while_the_resumed_run_is_running(tmp_path):
    _hours(tmp_path / "forecast.resumed-from-20261216T120000Z", range(0, 3), "first")
    status = _Status()
    rejoin = global_door._Rejoin(tmp_path / "forecast", status, poll=0.02)
    rejoin.start()
    time.sleep(0.1)
    assert not (tmp_path / "forecast").exists(), "the driver makes its own folder"
    _hours(tmp_path / "forecast", [3], "second")
    rejoin.join(5)
    assert sorted(_read(tmp_path / "forecast")) == ["00", "01", "02", "03"]
    _hours(tmp_path / "forecast", [4], "second")
    assert rejoin.finish() == 0 and len(status.notes) == 1 and "the whole run" in status.notes[0]
    assert sorted(_read(tmp_path / "forecast")) == ["00", "01", "02", "03", "04"]
