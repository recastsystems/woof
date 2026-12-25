"""The forecast's completed start file is made without first copying the start.

rw_mpas_init --augment-init writes a new file and renames it over the name it is given. The door copied the whole start
to that name first (1.74 GB for a 60 km globe), on every forecast whose physics needs fields the start lacks.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from woof.hex import init_physics

netCDF4 = pytest.importorskip("netCDF4")


@pytest.fixture
def start(tmp_path):
    path = tmp_path / "init.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("nCells", 3)
        ds.createDimension("nVertLevels", 2)
        ds.createDimension("nSoilLevels", 4)
        ds.createVariable("qv", "f4", ("nCells", "nVertLevels"))[:] = 0.01
        ds.setncattr("config_start_time", "2025-05-05_00:00:00")
    return path


def prepare(monkeypatch, start, tool):
    """The door's preparation with the native tool replaced by ``tool(working name)``."""
    from woof.hex import init_door, physics_suites
    monkeypatch.setattr(init_door, "resolve_engine", lambda _: Path("rw_mpas_init"))
    monkeypatch.setattr(init_physics, "aerosol_status",
                        lambda engine, init: {"analysis_pair": False, "soil_category_mismatches": 0})

    def species(engine, output, selection, arguments):
        assert Path(output).read_bytes() == start.read_bytes()
        tool(Path(output))
        return {"source": "analysis"}

    monkeypatch.setattr(init_physics, "initialize_species", species)
    physics = {"selectors": dict(config_microp_scheme="mp_thompson", config_lsm_scheme="sf_noahmp")}
    options = physics_suites.load_table()["options"]
    assert options["config_lsm_scheme"]["sf_noahmp"]["carried"]["n_soil_levels"] == 4
    return init_physics.prepare_forecast_init(start, start.with_name("run.physics-init.nc"), physics, None)


def rewrite(working):
    """What the tool does: a new file, renamed over the name it was given."""
    fresh = working.with_suffix(".aerosol.tmp.nc")
    fresh.write_bytes(working.read_bytes() + b"more")
    fresh.replace(working)


def test_the_start_is_not_copied_and_not_changed(monkeypatch, start):
    before = start.read_bytes()
    monkeypatch.setattr(init_physics.shutil, "copyfile",
                        lambda *_: pytest.fail("the start's bytes were copied before the tool rewrote them"))
    made, _ = prepare(monkeypatch, start, rewrite)
    assert made.read_bytes() == before + b"more"
    assert start.read_bytes() == before and os.stat(start).st_nlink == 1


def test_a_file_the_tool_leaves_alone_is_not_the_start_itself(monkeypatch, start):
    made, _ = prepare(monkeypatch, start, lambda working: None)
    assert made.read_bytes() == start.read_bytes() and not os.path.samefile(made, start)


def test_a_disk_without_hard_links_still_gets_a_copy(monkeypatch, start):
    def refuse(*_):
        raise OSError("no links here")

    monkeypatch.setattr(os, "link", refuse)
    made, _ = prepare(monkeypatch, start, rewrite)
    assert made.read_bytes() == start.read_bytes() + b"more"
