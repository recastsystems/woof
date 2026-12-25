"""Item 104: a deliberate ensemble of more than 512 members is not refused."""

from __future__ import annotations

from test_ensemble_hardening import _write_overlay, clock_accurate_runner

from woof.ensemble import config as config_module
from woof.ensemble.config import load_ensemble_config
from woof.ensemble.engine import run_ensemble


def test_a_thousand_member_overlay_loads(tmp_path):
    cfg = load_ensemble_config(_write_overlay(tmp_path, n_members=1000))
    assert cfg.n_members == 1000
    assert cfg.n_members > config_module.MAX_MEMBERS  # an earlier version's number, kept as a name: it bounds nothing


def test_the_run_says_its_count_and_projects_time_and_disk(tmp_path):
    cfg = load_ensemble_config(_write_overlay(tmp_path / "o", n_members=3))
    events = []
    run_ensemble(cfg, tmp_path / "ens", run_seconds=60.0,
                 runner=clock_accurate_runner, on_event=events.append)
    plan = [e for e in events if e["event"] == "ensemble-plan"]
    assert plan == [{"event": "ensemble-plan", "n_members": 3,
                     "members_to_run": 3,
                     "ens_root": str(tmp_path / "ens")}]
    assert events.index(plan[0]) < next(
        i for i, e in enumerate(events) if e["event"] == "member-started")
    projections = [e for e in events if e["event"] == "ensemble-projection"]
    assert [p["members_remaining"] for p in projections] == [2, 1]
    first = projections[0]
    assert first["projected_seconds"] > 0
    assert first["projected_bytes"] > 0
    assert first["free_bytes"] > 0
    assert first["disk_short"] is False
