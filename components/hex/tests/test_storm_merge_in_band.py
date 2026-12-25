"""A storm merge's donor is composed with its in-band supplement bound to its own files.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 candidate, 29 Nov 2026, `woof hex regional --point 34.0,-118.3
--source gfs --cycle 2026-11-25T18 --hours 6 --storm-merge gfs-pressure --storm-merge-input GFS_F000
--storm-center 34.0,-118.3`): the background lead was composed with `--supplement native_surface=<its own file>`
from its fetch handoff, but the donor with no role, so every such run stopped at the intermediate stage, after the
mesh, with "supplement role inventory differs from the composition contract: missing native_surface".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from woof.hex import mapped_intermediate as mi
from woof.hex import regional_door as door
from woof.hex.cli import build_parser

pytest.importorskip("woof.storm_merge")


@pytest.fixture(autouse=True)
def merge_tool(tmp_path, monkeypatch):
    """The merge program present (a wheel carries none; the refusal test below takes it away)."""
    from woof import bridges
    tool = tmp_path / "rw_storm_merge"
    tool.write_bytes(b"")
    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: tool)
    return tool


def _merge_words(donor: Path, *extra: str) -> list[str]:
    return ["--storm-merge", "gfs-pressure", "--storm-merge-input", str(donor), "--storm-center", "34.0,-118.3",
            *extra]


def _supplements(words: list[str]) -> list[str]:
    return [words[i + 1] for i, word in enumerate(words) if word == "--storm-merge-supplement"]


def test_the_regional_door_hands_the_donor_its_in_band_surface(tmp_path, monkeypatch):
    donor = tmp_path / "gfs.t18z.pgrb2.0p25.f000"
    donor.write_bytes(b"GRIB")
    args = build_parser().parse_args(
        ["regional", "--point", "34.0,-118.3", "--source", "gfs", "--cycle", "2026-11-25T18", "--hours", "6",
         "--work-dir", str(tmp_path / "run"), *_merge_words(donor)])
    value = door.plan(args)
    assert value["source"]["intermediate_row"] == "gfs"  # the composition road, which the merge asks for
    mesh = Path(value["paths"]["mesh"])
    mesh.mkdir(parents=True)
    (mesh / "r.point-generate.json").write_text(json.dumps({"cull": {"grid": str(mesh / "r.grid.nc")}}))
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append([str(w) for w in argv]) or 0)
    door._stage_one_intermediate(args, value, argparse.Namespace(note=lambda text: None))
    (argv,) = seen
    assert _supplements(argv) == [f"native_surface={donor.resolve()}"]


def test_a_bound_role_and_a_donor_without_one_are_left_as_given(tmp_path):
    donor = tmp_path / "donor.grib2"
    donor.write_bytes(b"GRIB")
    parser = argparse.ArgumentParser()
    from woof.storm_merge import add_arguments
    add_arguments(parser)
    own = tmp_path / "own-surface.grib2"
    given = parser.parse_args(_merge_words(donor, "--storm-merge-supplement", f"native_surface={own}"))
    assert _supplements(mi.storm_merge_arguments(given)) == [f"native_surface={own.resolve()}"]
    hafs = parser.parse_args(["--storm-merge", "hafs-a", "--storm-merge-input", str(donor),
                              "--storm-center", "25.0,-80.0"])
    assert mi.with_donor_in_band_supplement(hafs) is hafs
    assert mi.storm_merge_arguments(parser.parse_args([])) == []


def test_the_tc_vortex_merge_binds_the_same_role(tmp_path):
    from woof.hex.tc_vortex import _merge_namespace

    donor = tmp_path / "donor.grib2"
    donor.write_bytes(b"GRIB")
    assert _merge_namespace(_merge_words(donor))["supplements"] == {"native_surface": [str(donor.resolve())]}


def test_a_composition_series_is_planned_at_the_step_its_road_writes(tmp_path):
    """The composition writes one intermediate every cadence_hours; the plan had named the row's table step (1 h)
    for a storm-merge region whose boundaries came every 3 h."""
    donor = tmp_path / "donor.grib2"
    donor.write_bytes(b"GRIB")
    base = ["regional", "--point", "34.0,-118.3", "--source", "gfs", "--cycle", "2026-11-25T18", "--hours", "4",
            "--work-dir", str(tmp_path / "run"), *_merge_words(donor)]
    from woof.hex.init_sources import load_table
    cadence = next(r for r in load_table()["sources"] if r["id"] == "gfs")["intermediate"]["cadence_hours"]
    value = door.plan(build_parser().parse_args(base))
    assert value["boundary_interval_hours"] == cadence and value["boundary_hours"] % cadence == 0
    with pytest.raises(door.RegionalRefusal, match=f"writes a boundary every {cadence} h"):
        door.plan(build_parser().parse_args(base + ["--boundary-interval-hours", "1"]))
    # The table road keeps its own step.
    plain = door.plan(build_parser().parse_args(base[:-len(_merge_words(donor))]))
    assert plain["boundary_interval_hours"] == 1


def test_a_composition_start_builds_its_init_with_the_sources_own_soil(tmp_path, monkeypatch):
    """A start on the composition road has no init-source receipt; the init stage had stopped on the missing file."""
    donor = tmp_path / "donor.grib2"
    donor.write_bytes(b"GRIB")
    args = build_parser().parse_args(
        ["regional", "--point", "34.0,-118.3", "--source", "gfs", "--cycle", "2026-11-25T18", "--hours", "6",
         "--work-dir", str(tmp_path / "run"), *_merge_words(donor)])
    value = door.plan(args)
    monkeypatch.setattr(door, "_generated", lambda value: {
        "vertical": {"cull_artifact": str(tmp_path / "v.nc")},
        "cull": {"static": str(tmp_path / "s.nc"), "grid": str(tmp_path / "g.nc")}})
    monkeypatch.setattr(door, "_met_file", lambda value: tmp_path / "MET:2026-11-25_18")
    seen = []
    monkeypatch.setattr(door, "_cli", lambda argv, status: seen.append([str(w) for w in argv]) or 0)
    assert door._stage_init_state(args, value, argparse.Namespace(note=lambda text: None))["returncode"] == 0
    (argv,) = seen
    assert argv[0] == "init" and "--soil-remap" not in argv and "--soil-donor" not in argv


def test_a_storm_merge_without_its_merge_program_is_refused_at_the_plan_naming_the_fetch(tmp_path, monkeypatch):
    """No wheel carries rw_storm_merge; the region had built its mesh and decoded its leads, then stopped naming a
    source build. The plan now stages it from the release bundle, or refuses before the mesh naming that fetch."""
    from woof import bridges
    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: None)
    monkeypatch.setattr(bridges, "fetch_on_demand", lambda name: False)
    monkeypatch.setattr(bridges, "on_demand_failure", lambda name: "HTTP 404 from the release")
    donor = tmp_path / "donor.grib2"
    donor.write_bytes(b"GRIB")
    argv = ["regional", "--point", "34.0,-118.3", "--source", "gfs", "--cycle", "2026-11-25T18", "--hours", "6",
            "--work-dir", str(tmp_path / "run"), *_merge_words(donor)]
    with pytest.raises(door.RegionalRefusal, match="fetch-bridges --partial --artifact rw_storm_merge") as refused:
        door.plan(build_parser().parse_args(argv))
    assert "HTTP 404 from the release" in str(refused.value) and "GPUWM_STORM_MERGE_BIN" in str(refused.value)
    staged = []
    monkeypatch.setattr(bridges, "fetch_on_demand", lambda name: staged.append(name) or True)
    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: tmp_path / "rw_storm_merge" if staged else None)
    door.plan(build_parser().parse_args(argv))
    assert staged == ["rw_storm_merge"]
