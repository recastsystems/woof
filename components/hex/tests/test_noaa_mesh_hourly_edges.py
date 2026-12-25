"""Row 540 of the 20 Dec 2026 list: NOAA's own 3 km CONUS mesh was reached only through `python -m
woof.hex.preset_prepare` with six required options, and its edges came every 3 hours from GFS, which posts every hour
through 120 h, where NOAA's own runs take them hourly."""
from __future__ import annotations

import pytest

from woof.hex import preset_prepare as prep
from woof.hex.source_profiles import source_profile


def test_gfs_edges_are_hourly_through_120_hours():
    gfs = source_profile("gfs-public-quarter-degree")
    assert prep.boundary_interval(gfs, 6) == 1
    assert prep.boundary_interval(gfs, 7) == 1
    assert prep.boundary_interval(gfs, 120) == 1
    assert prep.boundary_interval(gfs, 132) == 3
    assert prep.boundary_interval(gfs, 6, 3) == 3
    with pytest.raises(ValueError, match="positive multiple of 3"):
        prep.boundary_interval(gfs, 7, 3)
    with pytest.raises(ValueError, match="needs --hours 120 or less"):
        prep.boundary_interval(gfs, 132, 1)


def test_noaa_mesh_is_a_command_with_noaa_s_mesh_by_default():
    from woof.hex.cli import build_parser

    args = build_parser().parse_args(["noaa-mesh", "--cycle", "2026122100", "--hours", "6", "--out", "PREP"])
    assert (args.source_profile, args.physics_suite, args.mesh) == ("rrfs-v2", "hrrrv5", "conus3km")
    assert args.boundary_hours is None and args.handler is prep.run
    cycle, _profile, mesh, source = prep.request(args)
    assert cycle.hour == 0 and mesh["cells"] == 2_341_818
    assert prep.boundary_interval(source, args.hours, args.boundary_hours) == 1
