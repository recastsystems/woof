"""A region cut from a hrrrv5 parent takes the parent's vertical grid, not the row's capsule.

THE BREAKAGE THIS PREVENTS (3 Dec 2026, 2 March 2012 Kentucky 3 km -> 1 km chain through `woof hex regional
--parent-*`): the 1 km child took the row's tc55 capsule (L55, top 30 km) while its hrrrv5 parent was L59 to
25,878.7 m, and the init stage stopped after the mesh with "absolute-height prototype requires an identical physical
model top".  A user also could not name the grid: --vertical-spec was refused for every producer suite, nests included.
"""
import json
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
