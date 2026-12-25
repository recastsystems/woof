"""The regional door builds a case its suite can run: the soil its init reads and boundaries on every edge.

THE BREAKAGES (21 Nov 2026, `woof hex regional --source hrrr --forecast-arg=--physics-suite=hrrrv5`, a 30 km drawn
region at 2024-04-27T00):

1. The intermediate stage ran without the suite, so HRRR's soil came out as four Noah layers, the hrrrv5 init read
   four (--nfgsoillevels 4) and RUC stopped at step 1. The suite reached the intermediate only for a packaged source
   with more than four first-guess soil levels or a split boundary, which RRFS (four declared) missed as well.
2. The region's outermost edges, the outer face of its specified zone, lie half a ring cell past the outermost cell
   centres. A box that misses them leaves u = 1e30 there (seven east edges, 120,714 nonfinite words when the boundary
   contract was minted). The projected road (HRRR) placed its box over the cells alone.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import hrrr_intermediate as hi
from woof.hex import regional_door as door
from woof.hex.cli import build_parser


def _intermediate_argv(tmp_path, monkeypatch, *words, cycle="2024-05-06T21"):
    args = build_parser().parse_args([
        "regional", "--point", "35.4,-97.5", "--radius-km", "120", "--cycle", cycle, "--hours", "1",
        "--work-dir", str(tmp_path), *words])
    value = door.plan(args)
    cull = tmp_path / "mesh" / "x-cull.grid.nc"
    monkeypatch.setattr(door, "_generated", lambda v: {"_path": "plan.json", "cull": {"grid": str(cull)}})
    calls = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: calls.append(argv) or 0)
    assert door._stage_intermediate(args, value, SimpleNamespace(note=lambda s: None))["returncode"] == 0
    return calls


@pytest.mark.parametrize("source, cycle, words", [
    ("hrrr", "2024-05-06T21", ()),                               # the projected road
    ("rrfs", "2026-11-20T00", ("--boundary-source", "rrfs")),    # the packaged road, boundaries from itself
])
def test_a_producer_suite_reaches_the_intermediate_on_every_road(tmp_path, monkeypatch, source, cycle, words):
    calls = _intermediate_argv(tmp_path, monkeypatch, "--source", source, *words,
                               "--forecast-arg=--physics-suite=hrrrv5", cycle=cycle)
    assert calls, "the intermediate stage ran no intermediate"
    for argv in calls:
        assert argv[argv.index("--physics-suite") + 1] == "hrrrv5", argv


def test_noah_on_hrrrv5_reads_the_sources_four_layers(tmp_path, monkeypatch):
    calls = _intermediate_argv(tmp_path, monkeypatch, "--source", "hrrr", "--forecast-arg=--physics-suite=hrrrv5",
                               "--forecast-arg=--physics=config_lsm_scheme=sf_noah")
    assert calls and all("--physics-suite" not in argv for argv in calls)


def test_an_mpas_suite_writes_the_noah_layers_as_before(tmp_path, monkeypatch):
    calls = _intermediate_argv(tmp_path, monkeypatch, "--source", "hrrr",
                               "--forecast-arg=--physics-suite=convection_permitting")
    assert all("--physics-suite" not in argv for argv in calls)


def test_the_suite_the_door_passes_writes_rucs_nine_nodes():
    """What the intermediate does with the word: HRRR's own nine nodes for hrrrv5, four Noah layers without it."""
    row = hi.source_row("hrrr")
    assert hi.first_guess_levels(row, hi.soil_set_for_suite(row, "hrrrv5"))[1] == 9
    assert hi.first_guess_levels(row, hi.soil_set_for_suite(row, None))[1] == 4


def _mesh(monkeypatch, cell_lat, cell_lon, edge_lat, edge_lon):
    monkeypatch.setattr(hi, "mesh_cell_degrees", lambda grid: (cell_lat, cell_lon % 360.0))
    monkeypatch.setattr(hi, "_mesh_point_degrees", lambda grid, kind: (
        (cell_lat, cell_lon % 360.0) if kind == "Cell" else (edge_lat, edge_lon % 360.0)))


def test_the_hrrr_box_covers_the_outer_edges_of_wide_ring_cells(monkeypatch):
    """Rings of 110 km cells in mid-CONUS: their outer edges sit 55 km past the cells, beyond the 30 km margin."""
    rng = np.random.default_rng(11)
    lon_ring = np.linspace(-101.0, -92.0, 60)
    cell_lat = np.concatenate([rng.uniform(34.0, 40.0, 2000), np.full(60, 40.0), np.full(60, 34.0)])
    cell_lon = np.concatenate([rng.uniform(-101.0, -92.0, 2000), lon_ring, lon_ring])
    half = 55.0 / hi.KM_PER_DEG
    edge_lat = np.concatenate([cell_lat, np.full(60, 40.0 + half), np.full(60, 34.0 - half)])
    edge_lon = np.concatenate([cell_lon, lon_ring, lon_ring])
    _mesh(monkeypatch, cell_lat, cell_lon, edge_lat, edge_lon)
    box, basis = hi.target_from_mesh(Path("cull.grid.nc"), hi.source_row("hrrr"))
    assert hi.cells_outside(box, edge_lat, edge_lon % 360.0) == 0
    assert basis["edges"] == edge_lat.size


def _north_limit(lon: float) -> float:
    """HRRR's last interpolable latitude along a meridian (bisection on the decoder's own native positions)."""
    grid, _, _, _, y1 = hi._source_window_limits(hi.source_row("hrrr"))
    low, high = 30.0, 60.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        _, y = hi._native_positions(grid, np.array([mid]), np.array([lon]))
        low, high = (mid, high) if y[0] <= y1 else (low, mid)
    return low


def test_near_hrrrs_edge_the_box_keeps_the_edges_the_source_has_or_refuses_by_count(monkeypatch):
    lons = np.linspace(-101.0, -92.0, 37)
    limit = np.array([_north_limit(lon) for lon in lons])
    top = float(limit.min())
    rng = np.random.default_rng(3)
    cell_lat = np.concatenate([rng.uniform(top - 6.0, top - 0.45, 2000), np.full(lons.size, top - 0.45)])
    cell_lon = np.concatenate([rng.uniform(-101.0, -92.0, 2000), lons])
    # Inside HRRR, 0.35 deg (39 km) past the outer cells: the source carries them, a cells-only box did not.
    edge_lat = np.concatenate([cell_lat, np.full(lons.size, top - 0.10)])
    edge_lon = np.concatenate([cell_lon, lons])
    _mesh(monkeypatch, cell_lat, cell_lon, edge_lat, edge_lon)
    box, _ = hi.target_from_mesh(Path("cull.grid.nc"), hi.source_row("hrrr"))
    assert hi.cells_outside(box, edge_lat, edge_lon % 360.0) == 0
    # Past HRRR's edge: no box can fill them, and the door says so by count instead of writing u = 1e30 there.
    edge_lat = np.concatenate([cell_lat, limit + 0.05])
    _mesh(monkeypatch, cell_lat, cell_lon, edge_lat, edge_lon)
    with pytest.raises(hi.IntermediateRefusal, match=r"0 of the \d+ cells and 37 of the \d+ edges"):
        hi.target_from_mesh(Path("cull.grid.nc"), hi.source_row("hrrr"))
