"""--physics-backend mynn_ruc_gsl_column reads the GSL drag statistics (0.7.4 fix: the door refused the file as unread
while the backend refused running without it)."""
from types import SimpleNamespace as NS

import pytest

from woof.hex import forecast_door
from woof.hex.physics_backend_admission import MYNN_RUC_GSL_COLUMN_ROW


def _args(tmp_path, given):
    return NS(orographic_statistics=given, grid=str(tmp_path / "m.grid.nc"), static=str(tmp_path / "m.static.nc"))


def test_the_backend_row_names_its_statistics(tmp_path):
    oro = tmp_path / "m.ugwp_oro_data.nc"
    oro.write_bytes(b"x")
    problems = []
    out = forecast_door.resolve_orographic_statistics(
        _args(tmp_path, str(oro)), NS(column_profile=None), "m", tmp_path / "m.grid.nc", problems,
        backend_row=MYNN_RUC_GSL_COLUMN_ROW)
    assert not any("never read" in p for p in problems), problems
    assert out is not None and out.name == "m.ugwp_oro_data.nc"


def test_the_default_file_beside_the_grid_is_found(tmp_path):
    (tmp_path / "m.ugwp_oro_data.nc").write_bytes(b"x")
    out = forecast_door.resolve_orographic_statistics(
        _args(tmp_path, None), NS(column_profile=None), "m", tmp_path / "m.grid.nc", [],
        backend_row=MYNN_RUC_GSL_COLUMN_ROW)
    assert out == (tmp_path / "m.ugwp_oro_data.nc").absolute()


def test_a_backend_with_no_drag_statistics_still_refuses_an_unread_file(tmp_path):
    problems = []
    out = forecast_door.resolve_orographic_statistics(
        _args(tmp_path, str(tmp_path / "x.nc")), NS(column_profile=None), "m", tmp_path / "m.grid.nc", problems,
        backend_row=NS(name="wsm6_column"))
    assert out is None and any("never read" in p for p in problems)
