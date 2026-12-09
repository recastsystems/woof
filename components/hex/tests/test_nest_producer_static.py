"""A hrrrv5 nest cut from a hex parent gets the fork static its suite reads (landusef, soilf, lai12m)."""
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import nest_producer_static as nps
from woof.hex.mpasphys.rrfs import cold_start_rrfs as rrfs


def _file(path, cells, fields):
    with Dataset(path, "w") as d:
        d.createDimension("nCells", cells)
        for name in ("latCell", "lonCell"):
            d.createVariable(name, "f8", ("nCells",))[:] = np.linspace(0.1, 0.2, cells)
        for name, (dims, value) in fields.items():
            for dim, size in dims:
                if dim not in d.dimensions:
                    d.createDimension(dim, size)
            d.createVariable(name, "f4", tuple(dim for dim, _ in dims))[:] = value


def test_nest_init_takes_the_missing_fork_static(tmp_path, monkeypatch):
    init = tmp_path / "init.nc"
    _file(init, 5, {"ivgtyp": ([("nCells", 5)], 1.0)})
    row = {"static": {"fields_read_by_the_suite": ["landusef", "soilf", "lai12m", "ivgtyp"]}}
    monkeypatch.setattr(rrfs, "producer_for_suite", lambda suite: ("k", row) if suite == "hrrrv5" else None)
    monkeypatch.setattr(rrfs, "deep_soil_choice", lambda row, choice: (None, {}))
    monkeypatch.setattr(rrfs, "resolve_worker", lambda row, explicit: Path("/bin/true"))
    monkeypatch.setattr("woof.hex.mesh_point.thirty_second_supersample", lambda grid: 1)

    def static_job(row, *, grid, geog, out, valid_time, deep_soil, supersample_30s):
        return {"out": str(out), "valid_time": valid_time}

    def run_jobs(worker, jobs, logs):
        _file(Path(jobs[0]["out"]), 5, {"landusef": ([("nlcat", 20), ("nCells", 5)], 0.05),
                                        "soilf": ([("nscat", 16), ("nCells", 5)], 0.0625),
                                        "lai12m": ([("nMonths", 12), ("nCells", 5)], 2.0),
                                        "ivgtyp": ([("nCells", 5)], 9.0)})
        return []

    monkeypatch.setattr(rrfs, "static_job", static_job)
    monkeypatch.setattr(rrfs, "run_jobs", run_jobs)
    out = nps.complete_nest_init(init, tmp_path / "grid.nc", "hrrrv5", "2012-03-02_13:00:00", geog=tmp_path)
    assert out["added"] == ["landusef", "soilf", "lai12m"]
    with Dataset(init) as d:
        assert len(d.dimensions["nlcat"]) == 20 and len(d.dimensions["nscat"]) == 16
        assert float(d["landusef"][:].sum()) == pytest.approx(5.0)
        assert float(d["ivgtyp"][0]) == 1.0                  # what the start already had is left alone
    assert nps.complete_nest_init(init, tmp_path / "grid.nc", "hrrrv5", "x", geog=tmp_path)["added"] == []


def test_suite_without_producer_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(rrfs, "producer_for_suite", lambda suite: None)
    assert nps.complete_nest_init(tmp_path / "none.nc", tmp_path / "g.nc", "convection_permitting", "x")["added"] == []


def test_the_door_nest_init_calls_it_for_a_producer_suite():
    source = (Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex" / "regional_door.py").read_text()
    body = source.split("def _stage_init_from_parent", 1)[1].split("\ndef ", 1)[0]
    assert "complete_nest_init" in body and "_producer_suite(value)" in body
