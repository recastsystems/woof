"""A regional rerun in a killed run's folder is refused in words, before the forecast starts.

THE BREAKAGE THIS PREVENTS (gpuwm 3.0.7 user confirmation, 26 Nov 2026): the door said only "the forecast stage exited 2"
and the FileExistsError behind it was in a timings file."""
import pytest

from woof.hex import regional_door


def test_a_folder_with_history_from_an_earlier_run_is_refused_by_name(tmp_path):
    folder = tmp_path / "forecast"
    folder.mkdir()
    for name in ("history.2026-11-25_18.00.00.nc", "history.2026-11-25_19.00.00.nc", "diag.2026-11-25_18.00.00.nc",
                 "history.2026-11-25_20.00.00.nc"):
        (folder / name).write_bytes(b"")
    with pytest.raises(regional_door.RegionalRefusal) as refused:
        regional_door.refuse_forecast_folder_in_use(folder)
    words = str(refused.value)
    assert str(folder) in words and "4 output file(s)" in words and "and 1 more" in words
    assert "Remove that folder" in words and "--work-dir" in words


def test_an_empty_or_absent_folder_is_not_refused(tmp_path):
    regional_door.refuse_forecast_folder_in_use(tmp_path / "absent")
    (tmp_path / "forecast").mkdir()
    (tmp_path / "forecast" / "receipt.json").write_text("{}")
    regional_door.refuse_forecast_folder_in_use(tmp_path / "forecast")


def test_the_forecast_stage_checks_before_anything_else():
    import inspect
    body = inspect.getsource(regional_door._stage_forecast).splitlines()
    assert "refuse_forecast_folder_in_use(value[\"paths\"][\"forecast\"])" in body[1]
