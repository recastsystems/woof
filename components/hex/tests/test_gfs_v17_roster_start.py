"""Every member of a roster (``global``, ``regional`` and zoom ``--members``) completes its own start as one member does."""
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


def test_a_start_that_needs_nothing_is_used_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(init_physics, "prepare_forecast_init", lambda init, *a, **k: (init, None))
    door, seen = Door("arwen_thompson_column"), []
    resolve = door.resolve_request
    monkeypatch.setattr(door, "resolve_request", lambda member: seen.append(resolve(member)) or seen[-1])
    requests = multi_member.roster_requests(roster(tmp_path), door)
    assert [r for _, r in requests] == seen and all(r is s for (_, r), s in zip(requests, seen))


@pytest.mark.parametrize("suite", ["tempo_edmf", "arwen_thompson_column", "rrfs_v2_dev", "hrrrv5", "a_suite_of_next_year"])
def test_the_roster_has_no_list_of_suites_of_its_own(tmp_path, monkeypatch, suite):
    """Only the one-member door's function decides. tempo_edmf members were refused and arwen_thompson_column members ran
    without aerosols because the roster prepared the suites it knew of (16 Dec 2026)."""
    calls = []
    monkeypatch.setattr(init_physics, "prepare_forecast_init", lambda init, destination, physics, start, mesh=None: (
        calls.append(physics["suite"]) or (Path(destination), {"scalar_names": ["nwfa"]})))
    requests = multi_member.roster_requests(roster(tmp_path), Door(suite))
    assert calls == [suite, suite]
    assert [r.init for _, r in requests] == [tmp_path / "out" / f"mem{i:03d}.physics-init.nc" for i in range(2)]


def test_the_legacy_road_and_the_mpas_suites_keep_their_own_start(tmp_path, monkeypatch):
    """No physics resolution (the bare WOOF-ArWen road): nothing to complete. The MPAS suites' members never come here."""
    import inspect

    monkeypatch.setattr(init_physics, "prepare_forecast_init", lambda *a, **k: pytest.fail("prepared"))
    requests = multi_member.roster_requests(roster(tmp_path), Door(None))
    assert [r.init for _, r in requests] == [tmp_path / "mem000" / "init.nc", tmp_path / "mem001" / "init.nc"]
    assert "roster_requests(" not in inspect.getsource(multi_member.run_suite_members)


def test_a_member_whose_start_fails_stops_the_roster_by_name(tmp_path, monkeypatch):
    def prepare(init, destination, physics, start_time, mesh=None):
        raise ValueError("the gfs_v17 start: the source provides no ozone")
    monkeypatch.setattr(init_physics, "prepare_forecast_init", prepare)
    with pytest.raises(multi_member.MultiMemberRefusal, match="member mem000: the gfs_v17 start"):
        multi_member.roster_requests(roster(tmp_path), Door("gfs_v17"))
