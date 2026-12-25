"""A mapped-composition source (GFS) takes its box from the cull grid the regional door passes.

THE BREAKAGE (hex start sweep, 25 Nov 2026, woof hex 0.6.2 on an RTX PRO 6000): the site's RRFS start,
`regional --source rrfs --boundary-source gfs`, stopped at its intermediate stage with "a mapped regional source needs
--from-plan or --point and --radius-km". Since 0.6.2 the door draws every intermediate box over the cull grid
(`intermediate --grid`, test_regional_box_covers_cull.py), and the mapped road read only --from-plan or --point.

The cell extremes are the real cull of a 3 km, 250 km region at 45 N 84.5 W on the 96 km ladder (37,853 cells,
41.4999-48.4748 N, 89.4335-79.5285 W), as the door cut it for that start.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from woof.hex import hrrr_intermediate as hi
from woof.hex import mapped_intermediate
from woof.hex.cli import build_parser

CULL_LAT = np.array([41.4999, 48.4748, 44.9435, 44.87, 45.0])
CULL_LON = np.array([-85.3684, -84.8588, -89.4335, -79.5285, -84.5])


class Fetched(Exception):
    """The road got as far as its first download: the box was drawn."""


def test_the_gfs_edges_of_an_rrfs_start_draw_their_box_over_the_cull(tmp_path, monkeypatch):
    monkeypatch.setattr(hi, "mesh_cell_degrees", lambda grid: (CULL_LAT, CULL_LON % 360.0))
    monkeypatch.setattr(hi, "_mesh_point_degrees", lambda grid, kind: (CULL_LAT, CULL_LON % 360.0))
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        raise Fetched()

    monkeypatch.setattr(mapped_intermediate.subprocess, "run", run)
    args = build_parser().parse_args([
        "intermediate", "--source", "gfs", "--grid", str(tmp_path / "x-cull.grid.nc"),
        "--grib-dir", str(tmp_path / "grib" / "boundaries"), "--cycle", "2026-11-25T18", "--hours", "0-6",
        "--out-dir", str(tmp_path / "lbc-met"), "--workers", "4"])
    from woof.hex.init_sources import load_table, resolve_source
    row = resolve_source(load_table(), "gfs", coverage="limited_area")
    assert row["intermediate"]["backend"] == "mapped-composition"
    with pytest.raises(Fetched):
        mapped_intermediate.run(args, row)
    (fetch,) = calls
    assert fetch[fetch.index("--source") + 1] == "gfs-pressure"
    assert fetch[fetch.index("--forecast-start-hour") + 1] == "0"


def test_a_point_and_reach_still_draw_the_cap_box(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(mapped_intermediate.subprocess, "run", lambda argv, **k: calls.append(argv) or (_ for _ in ()).throw(Fetched()))
    args = build_parser().parse_args([
        "intermediate", "--source", "gfs", "--point", "45.0,-84.5", "--radius-km", "250",
        "--grib-dir", str(tmp_path / "grib"), "--cycle", "2026-11-25T18", "--hours", "0-6",
        "--out-dir", str(tmp_path / "met")])
    from woof.hex.init_sources import load_table, resolve_source
    with pytest.raises(Fetched):
        mapped_intermediate.run(args, resolve_source(load_table(), "gfs", coverage="limited_area"))
    assert len(calls) == 1


@pytest.mark.parametrize("source", ["hafs-a", "hafs-b"])
def test_a_hafs_region_takes_its_rows_own_road_with_the_storm_it_was_asked_for(tmp_path, monkeypatch, source):
    from woof.hex import packaged_intermediate
    assert not packaged_intermediate.handles(source) and packaged_intermediate.handles("rrfs")
    calls = []
    monkeypatch.setattr(mapped_intermediate.subprocess, "run", lambda argv, **k: calls.append(argv) or (_ for _ in ()).throw(Fetched()))
    args = build_parser().parse_args([
        "intermediate", "--source", source, "--point", "31.0,88.0", "--radius-km", "300", "--source-parameters", "STORM=04b",
        "--grib-dir", str(tmp_path / "grib"), "--cycle", "2025-11-27T12", "--hours", "0", "--out-dir", str(tmp_path / "met")])
    with pytest.raises(Fetched):
        hi.run_intermediate(args)
    (fetch,) = calls
    assert fetch[fetch.index("--source-parameters") + 1] == "STORM=04b"
