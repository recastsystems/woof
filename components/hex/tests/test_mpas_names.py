"""The default route's frames carry MPAS-A's names too, over the same data (woof.hex.mpas_names)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import mpas_names  # noqa: E402
from test_history_time_axis import _frame, driver  # noqa: E402,F401


def test_both_names_open_the_same_data_and_it_is_written_once(tmp_path, driver, monkeypatch):  # noqa: F811
    snapshot, static = _frame()
    cells = snapshot["arrays"]["t2"].size
    snapshot["arrays"].update(tsk=np.full(cells, 291.0, np.float32), pblh=np.full(cells, 800.0, np.float32),
                              u_zonal=snapshot["arrays"]["theta"] * 0.1)
    path, before = tmp_path / "frame.nc", tmp_path / "old.nc"
    driver.write_snapshot_netcdf(path, snapshot, static)
    monkeypatch.setattr(mpas_names, "NAMES", {})
    driver.write_snapshot_netcdf(before, snapshot, static)
    monkeypatch.undo()
    assert abs(path.stat().st_size - before.stat().st_size) < 20_000
    with netCDF4.Dataset(path) as data:
        for old, new in (("t2", "t2m"), ("tsk", "skintemp"), ("pblh", "hpbl"), ("u_zonal", "uReconstructZonal"),
                         ("normal_u", "u")):
            a, b = data.variables[old], data.variables[new]
            assert a.dimensions == b.dimensions and a.units == b.units and a.long_name == b.long_name
            np.testing.assert_array_equal(a[:], b[:])
        assert data.variables["t2m"].units == "K" and data.variables["t2m"].long_name == "2-meter temperature"
        assert data.variables["theta"].long_name == "Potential temperature"


def test_the_engines_own_reader_and_xarray_open_it(tmp_path, driver):  # noqa: F811
    snapshot, static = _frame()
    path = tmp_path / "frame.nc"
    driver.write_snapshot_netcdf(path, snapshot, static)
    bridge = pytest.importorskip("woof.netcdf_bridge")
    try:
        opened = bridge.open_dataset(path)
    except Exception as error:  # no Rust reader in this environment
        pytest.skip(str(error))
    for name in ("t2", "t2m"):
        np.testing.assert_array_equal(np.asarray(opened.variables[name][:]).reshape(-1), snapshot["arrays"]["t2"])


def test_a_name_the_frame_uses_itself_is_left_alone():
    assert mpas_names.missing_names(["t2", "swdown", "swdnb", "glw"]) == {"t2": "t2m", "glw": "lwdnb"}


def test_every_name_is_one_of_mpas_own():
    from woof.hex.streams_v842 import field_definition
    for old, new in mpas_names.NAMES.items():
        assert field_definition(new)["attrs"]["long_name"] and mpas_names.long_name(old) == mpas_names.long_name(new)


def test_a_parents_cut_holds_a_wind_once_and_a_region_takes_the_frames_skin_temperature(tmp_path):
    from woof.hex.nest_boundary import _cut_history
    from woof.hex.parent_state import carry_time_state

    frame, start, cut = tmp_path / "frame.nc", tmp_path / "init.nc", tmp_path / "cut.nc"
    for path, names in ((frame, {"tsk": 2, "u_zonal": 3}), (start, {"skintemp": 2})):
        with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as d:
            for name, size in (("Time", None), ("nCells", 4), ("nVertLevels", 3)):
                d.createDimension(name, size)
            for name, rank in names.items():
                variable = d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels")[:rank])
                variable[0] = 300.0 if path == frame else 280.0
    mpas_names.add_names(frame, ["tsk", "u_zonal"])
    # Fails before: the frame called skin temperature tsk alone, so a region started from it kept its first hour's.
    with netCDF4.Dataset(start, "r+") as target, netCDF4.Dataset(frame) as source:
        assert carry_time_state(target, source, set()) == ["skintemp"]
        assert float(target["skintemp"][0, 0]) == 300.0
    _cut_history((frame, cut, {"nCells": np.array([1, 3])}))
    with netCDF4.Dataset(cut) as d:
        assert set(d.variables) == {"tsk", "skintemp", "u_zonal"}
        assert d["u_zonal"].shape == (1, 2, 3)
