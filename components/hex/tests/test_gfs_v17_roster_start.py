"""Every member of a gfs_v17 roster (``global --members``) starts gfs_v17 from its own start, as one member does."""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from woof.hex import init_physics, multi_member


@dataclass(frozen=True)
class Request:
    init: Path
    out: Path
    physics_resolution: dict | None
    start_time: str = "2026-12-03_00:00:00"
    mesh: str = "hex-x1.163842-native"
    grid: str = "g"
    static: str = "s"
    preflight: bool = False
    extra: dict = field(default_factory=dict)


class Door:
    def __init__(self, suite):
        self.suite = suite

    def resolve_request(self, member):
        return Request(init=Path(member.init), out=Path(member.out),
                       physics_resolution={"suite": self.suite} if self.suite else None)


def roster(tmp_path, n=2):
    records = [{"run_id": f"mem{i:03d}", "init": str(tmp_path / f"mem{i:03d}" / "init.nc")} for i in range(n)]
    (tmp_path / "members.json").write_text(json.dumps(records))
    return argparse.Namespace(members=str(tmp_path / "members.json"), out=tmp_path / "out",
                              scratch=tmp_path / "scratch", stochastic=None)


def test_each_gfs_v17_member_gets_its_own_start(tmp_path, monkeypatch):
    calls = []

    def prepare(init, destination, physics, start_time, mesh=None):
        calls.append((Path(init), Path(destination), physics["suite"], start_time, mesh))
        return Path(destination), {"suite": "gfs_v17"}
    monkeypatch.setattr(init_physics, "prepare_forecast_init", prepare)
    requests = multi_member.roster_requests(roster(tmp_path), Door("gfs_v17"))
    assert [c[0] for c in calls] == [tmp_path / "mem000" / "init.nc", tmp_path / "mem001" / "init.nc"]
    assert [c[1] for c in calls] == [tmp_path / "out" / "mem000.physics-init.nc", tmp_path / "out" / "mem001.physics-init.nc"]
    assert all(c[2:] == ("gfs_v17", "2026-12-03_00:00:00", "hex-x1.163842-native") for c in calls)
    assert [r.init for _, r in requests] == [c[1] for c in calls]          # each member runs from its own start


def test_other_suites_are_left_as_they_were(tmp_path, monkeypatch):
    monkeypatch.setattr(init_physics, "prepare_forecast_init", lambda *a, **k: pytest.fail("prepared"))
    requests = multi_member.roster_requests(roster(tmp_path), Door("convection_permitting"))
    assert [r.init for _, r in requests] == [tmp_path / "mem000" / "init.nc", tmp_path / "mem001" / "init.nc"]


def test_a_member_whose_start_fails_stops_the_roster_by_name(tmp_path, monkeypatch):
    def prepare(init, destination, physics, start_time, mesh=None):
        raise ValueError("the gfs_v17 start: the source provides no ozone")
    monkeypatch.setattr(init_physics, "prepare_forecast_init", prepare)
    with pytest.raises(multi_member.MultiMemberRefusal, match="member mem000: the gfs_v17 start"):
        multi_member.roster_requests(roster(tmp_path), Door("gfs_v17"))
