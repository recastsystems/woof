"""A resume named with a relative checkpoint path goes on in the folder that holds it.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.0, 1 Dec 2026): ``woof hex global --work-dir RUN
--forecast-arg=--restart-from=RUN/forecast/checkpoint.<valid>.pkl`` moved RUN/forecast aside and then read a relative
path that no longer existed.  The folder now stays where it is."""
from pathlib import Path

from woof.hex import forecast_resume


def test_a_relative_checkpoint_path_goes_on_in_its_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    forecast = Path("RUN/forecast")
    forecast.mkdir(parents=True)
    relative = forecast / "checkpoint.2024-05-21_02.00.00.pkl"
    relative.write_bytes(b"ckpt")
    for flag in (["--restart-from", str(relative)], [f"--restart-from={relative}"]):
        assert forecast_resume.settle(["forecast", "--out", str(forecast.absolute()), *flag], print)
        assert relative.read_bytes() == b"ckpt"


def test_a_checkpoint_of_another_folder_starts_another_forecast(tmp_path):
    forecast, elsewhere = tmp_path / "forecast", tmp_path / "kept" / "checkpoint.2024-05-21_02.00.00.pkl"
    forecast.mkdir()
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"k")
    (forecast / "history.2024-05-21_00.00.00.nc").write_bytes(b"f")
    assert forecast_resume.settle(["forecast", "--out", str(forecast), f"--restart-from={elsewhere}"], print)
    assert not forecast.exists() and elsewhere.is_file()
    assert [path.read_bytes() for path in tmp_path.glob("forecast.earlier-attempt-*/*.nc")] == [b"f"]


def test_a_checkpoint_an_earlier_release_moved_aside_is_found_there(tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.13): a resume moved the named checkpoint aside with its folder, so the same command
    after a second stop named a file that was gone."""
    import pytest

    from woof.hex import global_door
    status = type("Status", (), {"note": lambda self, text: None})()
    forecast, aside = tmp_path / "forecast", tmp_path / "forecast.resumed-from-20261210T000000Z"
    forecast.mkdir()
    aside.mkdir()
    (aside / "checkpoint.f012.pkl").write_bytes(b"twelve")
    (forecast / "checkpoint.f018.pkl").write_bytes(b"eighteen")
    named = f"--restart-from={forecast / 'checkpoint.f012.pkl'}"
    found = global_door._find_checkpoint(["forecast", named], forecast, status)
    assert Path(found[-1].split("=", 1)[1]).read_bytes() == b"twelve"
    said = capsys.readouterr().err
    assert "an earlier resume moved this checkpoint" in said and "checkpoint.f018.pkl" in said
    with pytest.raises(global_door.GlobalDoorError, match=r"f009.pkl is not there.*newest checkpoint of this run is .*f018"):
        global_door._find_checkpoint(["forecast", f"--restart-from={forecast / 'checkpoint.f009.pkl'}"], forecast, status)
    assert (forecast / "checkpoint.f018.pkl").exists()
