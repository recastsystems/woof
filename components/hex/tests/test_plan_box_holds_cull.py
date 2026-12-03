"""The intermediate box a generated plan names holds every cell and edge of its cull with the sixteen-point stencil.

THE BREAKAGE THIS PREVENTS (WOOF hex start sweep, 25 Nov 2026, woof hex 0.4.14 + gpuwm 2.9.13): RDPS and HRDPS
regions at the Alaska Range (63.0 N 150.5 W, 3 km core of 250 km on the 96 km ladder, the site's limited-area start)
stopped with "mesh interpolation support leaves the target lattice". The box drawn from the plan's predicted cap (cut
337.5 km + halo 55.0 km + 30 km margin) reached 66.8 N, and an edge of the cull's outer ring sits at 66.7827 N, two rows
short of the stencil the mapped engine's support check demands (wps_support.rs: i, j >= 2 and i + 2, j + 2 <= n, one
based). Since 0.6.2 a plan that names its cull grid draws the box over that grid (_target_from_arguments); this test
holds that with the real cull's extreme cells and edges, read from the sweep's own cull grid
(point-n63.00w150.50-3000m-r250km-cull.grid.nc), and the plan's real cap.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import hrrr_intermediate as h  # noqa: E402

CELLS = [(1.096533521551452, 3.7975478565921588), (1.0367274344538946, 3.6486997000567323),
         (1.103950326924392, 3.5167210624234073), (1.1645309571518148, 3.6499773270616886)]
EDGES = [(1.0965783919265304, 3.7997156363415314), (1.035870473209329, 3.648341504800546),
         (1.103664111617155, 3.5148202587746047), (1.165577287797693, 3.6506339065779763)]


def _plan(tmp_path):
    grid = tmp_path / "alaska-cull.grid.nc"
    with netCDF4.Dataset(grid, "w") as dataset:
        for location, points in (("Cell", CELLS), ("Edge", EDGES)):
            dataset.createDimension("n" + location, len(points))
            for name, index in (("lat", 0), ("lon", 1)):
                dataset.createVariable(name + location, "f8", ("n" + location,))[:] = [p[index] for p in points]
    document = {"plan": {"cull_region": {"center_deg": [63.0, -150.5], "kind": "cap", "radius_km": 337.5},
                         "cull": {"halo_km": 55.02777777777777}}, "cull": {"grid": str(grid)}}
    path = tmp_path / "alaska.point-generate.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _outside(target) -> int:
    points = CELLS + EDGES
    lat = np.degrees([p[0] for p in points])
    lon = np.degrees([p[1] for p in points]) % 360.0
    x = ((lon - target.west) % 360.0) / target.dlon + 1
    y = (lat - target.south) / target.dlat + 1
    i, j = np.floor(x + 1e-5), np.floor(y + 1e-5)
    return int(((i < 2) | (j < 2) | (i + 2 > target.nx) | (j + 2 > target.ny)).sum())


def test_the_predicted_cap_box_leaves_an_edge_of_the_alaska_cull_outside(tmp_path):
    target, _ = h.target_from_plan(_plan(tmp_path), margin_km=30.0, spacing_deg=0.025)
    assert abs(target.north - 66.8) < 1e-9 and _outside(target) == 1


def test_the_box_a_plan_names_holds_every_cell_and_edge_of_its_cull(tmp_path):
    arguments = argparse.Namespace(from_plan=_plan(tmp_path), point=None, grid=None, radius_km=None,
                                   margin_km=h.DEFAULT_MARGIN_KM, spacing_deg=h.DEFAULT_SPACING_DEG)
    target, basis = h._target_from_arguments(arguments)
    assert _outside(target) == 0, target.as_dict()
    assert basis.get("cull_grid", "").endswith("alaska-cull.grid.nc")
