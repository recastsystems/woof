"""A region cut from a hrrrv5 parent takes the parent's vertical grid, not the row's capsule.

THE BREAKAGE THIS PREVENTS (3 Dec 2026, 2 March 2012 Kentucky 3 km -> 1 km chain through `woof hex regional
--parent-*`): the 1 km child took the row's tc55 capsule (L55, top 30 km) while its hrrrv5 parent was L59 to
25,878.7 m, and the init stage stopped after the mesh with "absolute-height prototype requires an identical physical
model top".  A user also could not name the grid: --vertical-spec was refused for every producer suite, nests included.
"""
from types import SimpleNamespace
import json
import types
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import regional_door


def _parent_init(path: Path, levels: int, ztop: float) -> Path:
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", 3)
        ds.createDimension("nVertLevels", levels)
        ds.createDimension("nVertLevelsP1", levels + 1)
        z = ds.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))
        z[:] = np.tile(np.linspace(0.0, ztop, levels + 1, dtype=np.float32), (3, 1))
    return path


def test_hrrrv5_parent_selects_the_l59_declaration(tmp_path):
    spec = Path(regional_door.__file__).parent / "data" / "profiles" / "rrfs-l60-v1.json"
    declared = json.loads(spec.read_text())
    init = _parent_init(tmp_path / "init.nc", int(declared["n_vert_levels"]), float(declared["ztop_m"]))
    chosen = regional_door._parent_vertical_spec(init)
    assert chosen is not None and chosen.name == "rrfs-l60-v1.json"


def test_unmatched_parent_keeps_the_row_capsule(tmp_path):
    init = _parent_init(tmp_path / "init.nc", 41, 21234.5)
    assert regional_door._parent_vertical_spec(init) is None
    assert regional_door._parent_vertical_spec(tmp_path / "missing.nc") is None
    assert regional_door._parent_vertical_spec(None) is None


@pytest.mark.parametrize("name", ["l127-v2", "l127-v3", "gfs-v17-l127", "s2s80-v1"])
def test_a_region_cut_from_a_high_top_globe_takes_that_globes_grid(tmp_path, name):
    """0.7.13 searched only data/profiles, so a region cut from a 127-level globe took the row's 55 levels."""
    declared = json.loads((Path(regional_door.__file__).parent / "data" / "countries" / f"{name}.json").read_text())
    init = _parent_init(tmp_path / "init.nc", int(declared["n_vert_levels"]), float(declared["ztop_m"]))
    assert regional_door._parent_vertical_spec(init).name == f"{name}.json"


def _plan(tmp_path, *more, source="gfs"):
    from woof.hex.cli import build_parser
    return regional_door.plan(build_parser().parse_args([
        "regional", "--point", "45.75,-75.75", "--cycle", "2026-10-07T18", "--hours", "6", "--source", source,
        "--work-dir", str(tmp_path / "run"), *more]))


@pytest.mark.parametrize("name, start_m, high", [("l127-v3", "52000.0", True), ("l127-v2", "35000.0", False)])
def test_a_region_runs_a_packaged_127_level_grid_with_its_upper_damping(tmp_path, monkeypatch, name, start_m, high):
    """0.7.13 refused both on a region ("declares forecast controls ... the regional forecast does not carry")."""
    from woof.hex.cli import build_parser

    value = _plan(tmp_path, "--vertical-spec", name)
    assert Path(value["paths"]["vertical_spec"]).name == f"{name}.json"
    argv = regional_door.vertical_forecast_argv(value)
    assert argv[:6] == ["--cam-coefficient", "0.2", "--cam-damping-levels", "8", "--damping-start-m", start_m]
    assert argv[-1] == "--rayleigh-u"
    request = build_parser().parse_args(["forecast", "--mesh", "m", "--init", "i.nc", "--start-time",
                                         "2026-10-07_18:00:00", "--hours", "1", "--out", "o", *argv])
    assert (request.cam_coefficient, request.cam_damping_levels, request.rayleigh_u) == (0.2, 8, True)
    seen = []
    monkeypatch.setattr(regional_door, "_cli", lambda argv, status: seen.append(argv) or 0)
    monkeypatch.setattr(regional_door, "_generated", lambda value: {"cull": {
        "row": "r", "grid": "g", "static": "s", "lbc_dir": "l"}, "parent": {"dt_seconds": 18}})
    monkeypatch.setattr(regional_door, "_orographic_statistics", lambda *a: None)
    monkeypatch.setattr(regional_door, "region_cards", lambda *a: None)
    monkeypatch.setattr("woof.hex.mesh_rows._dimensions", lambda path: {"nCells": 10})
    args = build_parser().parse_args(["regional", "--point", "45.75,-75.75", "--work-dir", str(tmp_path / "run")])
    regional_door._stage_forecast(args, value, status=SimpleNamespace(note=print))
    assert "--rayleigh-u" in seen[0] and seen[0].index("--rayleigh-u") < len(seen[0])


def test_the_rows_own_grid_adds_no_damping(tmp_path):
    assert regional_door.vertical_forecast_argv(_plan(tmp_path)) == []


def test_a_grid_above_the_sources_air_is_refused_before_the_mesh(tmp_path):
    for source in ("hrrr", "era5"):
        with pytest.raises(regional_door.RegionalRefusal, match="no air above 1 hPa"):
            _plan(tmp_path, "--vertical-spec", "l127-v3", source=source)
    with pytest.raises(regional_door.RegionalRefusal, match="no packaged declaration of that name"):
        _plan(tmp_path, "--vertical-spec", "l200")
