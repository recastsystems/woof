"""A region cut from a nine-soil-layer (RUC) parent takes the parent's soil layers.

THE BREAKAGE THIS PREVENTS (3 Dec 2026, 2 March 2012 Kentucky 3 km -> 1 km chain through `woof hex regional
--parent-*`): the culled vertical artifact carries four soil layers, the hrrrv5 parent nine, and the surface transfer
stopped with "surface shape differs for dzs".
"""
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import regional_door


def _file(path: Path, soil: int, extra: bool = True) -> Path:
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", 4)
        ds.createDimension("nSoilLevels", soil)
        ds.createDimension("nVertLevels", 3)
        for name in ("dzs", "smois", "tslb"):
            ds.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.full((4, soil), 0.5, np.float32)
        if extra:
            ds.createVariable("theta", "f4", ("Time", "nCells", "nVertLevels"))[0] = np.ones((4, 3), np.float32)
            z = ds.createVariable("zz", "f4", ("nCells", "nVertLevels"))
            z.units = "m"
            z[:] = np.arange(12, dtype=np.float32).reshape(4, 3)
        ds.title = "artifact"
    return path


def test_nine_layer_parent_resizes_the_template(tmp_path):
    vertical = _file(tmp_path / "cull.vertical.nc", 4)
    analysis = _file(tmp_path / "analysis.nc", 9, extra=False)
    out = regional_door._template_with_parent_soil(vertical, analysis, tmp_path)
    assert out != vertical
    with netCDF4.Dataset(out) as ds:
        assert len(ds.dimensions["nSoilLevels"]) == 9
        assert ds.variables["dzs"].shape == (1, 4, 9)
        assert np.array_equal(ds.variables["zz"][:], np.arange(12, dtype=np.float32).reshape(4, 3))
        assert ds.variables["zz"].units == "m" and ds.title == "artifact"


def test_same_layer_count_keeps_the_artifact(tmp_path):
    vertical = _file(tmp_path / "cull.vertical.nc", 4)
    analysis = _file(tmp_path / "analysis.nc", 4, extra=False)
    assert regional_door._template_with_parent_soil(vertical, analysis, tmp_path) == vertical
