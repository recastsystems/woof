"""An RRFS region with GFS edges reaches its GFS boundary download through the front door, on every suite.

THE BREAKAGE THIS PREVENTS (gpuwm 3.0.7 user confirmation, an RTX 4090 host, 26 Nov 2026, public woof hex 0.6.2):
`woof hex regional --point 46.25,-93.65 --source rrfs --cycle 2026-11-25T18 --hours 3` exited 2 at its default GFS
boundary step with "a mapped regional source needs --from-plan or --point and --radius-km"; only
`--boundary-source rrfs` got past it. The door hands every intermediate the cull grid (`intermediate --grid`), and the
mapped road (GFS) now draws its box from that grid (8d953351e). test_mapped_intermediate_grid.py calls that road
directly; this one goes in by the documented command: plan, then the boundary series' own intermediate stage as the
door runs it, through the CLI, to the first download.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from woof.hex import hrrr_intermediate as hi
from woof.hex import mapped_intermediate, regional_door
from woof.hex.cli import build_parser

# The cull the door cut for this command (point-937m at 46.25 N 93.65 W): the GFS box it chose was
# 44.5-47.975 N, 96.124-91.174 W (an RTX 5090 host, 26 Nov, `target_area` in the boundary receipt).
CULL_LAT = np.array([44.5, 47.975, 46.25, 46.2, 46.3])
CULL_LON = np.array([-93.65, -93.6, -96.123955, -91.173955, -93.65])
# From 0.7.15 an RRFS start takes RRFS's own edges where it posts them; GFS edges are named here.
USER = ["regional", "--point", "46.25,-93.65", "--source", "rrfs", "--boundary-source", "gfs", "--cycle", "2026-11-25T18",
        "--hours", "3"]


class Fetched(Exception):
    """The boundary road reached its first download: its box was drawn."""


class Status:
    def note(self, message):
        pass


@pytest.mark.parametrize("suite", [None, "hrrrv5", "tempo_edmf"])
def test_the_documented_rrfs_command_reaches_its_gfs_boundary_download(tmp_path, monkeypatch, suite):
    """The documented command's GFS boundaries are gfs's table leads (test_lbc_moisture_road: on the mapped road
    they were dry); the mapped road, taken when composition is asked for, draws its box from the cull grid."""
    argv = USER + ["--work-dir", str(tmp_path / "RUN")]
    if suite:
        argv.append(f"--forecast-arg=--physics-suite={suite}")
    value = regional_door.plan(build_parser().parse_args(argv))
    assert value["source"]["id"] == "rrfs" and value["boundary_source"]["id"] == "gfs"
    assert regional_door._met_series(value)[1]["source"]["intermediate_row"] is None
    args = build_parser().parse_args(argv + ["--source-parameters", "storm=none"])
    value = regional_door.plan(args)
    start, boundary = regional_door._met_series(value)
    assert boundary["source"]["intermediate_row"] is not None

    mesh = Path(value["paths"]["mesh"])
    mesh.mkdir(parents=True, exist_ok=True)
    grid = mesh / "point.cull.grid.nc"
    (mesh / "point.point-generate.json").write_text(json.dumps({"cull": {"grid": str(grid)}}))
    monkeypatch.setattr(hi, "mesh_cell_degrees", lambda g: (CULL_LAT, CULL_LON % 360.0))
    monkeypatch.setattr(hi, "_mesh_point_degrees", lambda g, kind: (CULL_LAT, CULL_LON % 360.0))
    fetches, stages = [], []

    def fetch(command, **kwargs):
        fetches.append(command)
        raise Fetched()

    monkeypatch.setattr(mapped_intermediate.subprocess, "run", fetch)
    real_cli = regional_door._cli

    def cli(stage_argv, status):
        stages.append([str(item) for item in stage_argv])
        return real_cli(stage_argv, status)

    monkeypatch.setattr(regional_door, "_cli", cli)
    try:
        regional_door._stage_one_intermediate(args, boundary, Status())
    except Fetched:
        pass
    (stage,) = stages
    assert stage[0] == "intermediate" and stage[stage.index("--grid") + 1] == str(grid)
    assert "--from-plan" not in stage and "--point" not in stage
    (download,) = fetches
    assert download[download.index("--source") + 1] == "gfs-pressure"
    assert download[download.index("--cycle") + 1] == "2026-11-25T18"
