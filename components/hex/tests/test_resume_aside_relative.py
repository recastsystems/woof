"""A resume named with a relative checkpoint path reads the checkpoint the door moved aside.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.0, 1 Dec 2026): ``woof hex global --work-dir RUN
--forecast-arg=--restart-from=RUN/forecast/checkpoint.<valid>.pkl`` moved RUN/forecast aside and left the relative path
as given, then noted 'the checkpoint is read from there': the forecast door read a path that no longer existed.  Only
an absolute path was rewritten."""
from __future__ import annotations

from pathlib import Path

from woof.hex import global_door


class _Status:
    def __init__(self):
        self.notes = []

    def note(self, message):
        self.notes.append(message)


def _run(tmp_path, monkeypatch, flag_form):
    monkeypatch.chdir(tmp_path)
    forecast = Path("RUN/forecast")
    forecast.mkdir(parents=True)
    (forecast / "checkpoint.2024-05-21_02.00.00.pkl").write_bytes(b"ckpt")
    relative = "RUN/forecast/checkpoint.2024-05-21_02.00.00.pkl"
    command = (["forecast", "--out", str(forecast.absolute()), "--restart-from", relative] if flag_form == "split"
               else ["forecast", "--out", str(forecast.absolute()), f"--restart-from={relative}"])
    out = global_door._resume_aside(command, forecast.absolute(), _Status())
    value = out[out.index("--restart-from") + 1] if flag_form == "split" else out[-1].split("=", 1)[1]
    return out, Path(value)


def test_a_relative_checkpoint_path_follows_the_moved_run(tmp_path, monkeypatch):
    for form in ("split", "joined"):
        sub = tmp_path / form
        sub.mkdir()
        out, path = _run(sub, monkeypatch, form)
        assert path.is_file() and path.read_bytes() == b"ckpt", (form, out)
        assert ".resumed-from-" in str(path)
        # --out still names the fresh forecast root, which is now absent
        assert out[out.index("--out") + 1].endswith("RUN/forecast")


def test_a_relative_path_outside_the_forecast_root_is_left_as_given(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    forecast = Path("RUN/forecast")
    forecast.mkdir(parents=True)
    elsewhere = Path("kept/checkpoint.pkl")
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"k")
    out = global_door._resume_aside(["forecast", f"--restart-from={elsewhere}"], forecast.absolute(), _Status())
    assert out[-1] == f"--restart-from={elsewhere}"
