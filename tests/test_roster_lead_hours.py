"""A roster member started from a run's forecast hour (``start.leadHours``), and an ensemble with a paired start outside
its edge source's own cycle hours.

The quick storm-scale ensembles start every member at one hour: an older HRRR or RRFS run joins as its 6 h forecast valid
at that hour, so no member steps through hours the product does not show, and the start may be any hour HRRR runs.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
import tomllib

import pytest

from woof.ensemble import roster as R
from woof.ensemble import roster_door as D
from woof.initial_source import boundary_fetch_request, initial_fetch_request

from tests.test_roster_door import CONFIG

START = "2026-12-15T16"
GFS = {"source": "gfs-pressure", "cycle": "2026-12-15T12"}
EXPERIMENT = """[experiment]
name = "quick"
start_time = 2026-12-15T16:00:00
run_seconds = 64800.0

"""


def _document(*rows):
    control = {"id": "m1", "engine": "regional", "start": "centre", "stochastic": None}
    return {"schema": R.SCHEMA, "roster": "quick-regional-8", "cycle": START, "hours": 18,
            "centre": {"regional": {"initialSource": "hrrr-native", "cycle": START, "source": "gfs-pressure",
                                    "boundaryCycle": "2026-12-15T12"}},
            "regional": {"domain": {"lat": 30.5, "lon": -80.5, "widthKm": 1554, "heightKm": 1140}, "dxKm": 3,
                         "physics": "hrrr"},
            "lattice": {"kind": "regional-domain"}, "donors": {}, "rows": [control, *rows]}


def _older(source="hrrr-native", cycle="2026-12-15T10", lead=6, **start):
    return {"id": "m4", "engine": "regional", "stochastic": None,
            "start": {"initialSource": source, "cycle": cycle, "leadHours": lead, **start}, "boundary": GFS}


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "quick.toml"
    path.write_text(EXPERIMENT + CONFIG, encoding="utf-8")
    experiment = SimpleNamespace(start_time=datetime(2026, 12, 15, 16), run_seconds=18 * 3600.0,
                                 projection=SimpleNamespace(ref_lat=30.5, ref_lon=-80.5),
                                 domains=[SimpleNamespace(run=SimpleNamespace(nx=518, ny=380, dx=3000.0, dy=3000.0))])
    import woof.experiment
    monkeypatch.setattr(woof.experiment, "load_experiment", lambda _path: experiment)
    return path


def _fetches(config, *rows):
    target, plan = D.plan(R.validate(_document(*rows)), config, log=lambda *_: None, visible=None)
    return tomllib.loads(target.read_text())["ensemble"]["member_fetches"], plan


def test_an_older_hrrr_run_starts_at_the_rosters_hour_from_its_own_forecast(config):
    (control, older), plan = _fetches(config, _older())
    assert "initial_lead_hours" not in control and older["initial_lead_hours"] == 6
    # The same clock and the same edges as the control ...
    assert (older["cycle"], older["hours"]) == (control["cycle"], control["hours"]) == (START, 18)
    assert boundary_fetch_request(older) == boundary_fetch_request(control)
    # ... and the start is the 10Z run's f006, not the 16Z analysis.
    assert initial_fetch_request(control) == {"source": "hrrr-native", "cycle": START, "hours": 0, "as_posted": False}
    assert initial_fetch_request(older) == {"source": "hrrr-native", "cycle": "2026-12-15T10", "hours": 0,
                                            "as_posted": False, "forecast_start_hour": 6}
    assert plan["start"] == START and plan["members"][1]["start"]["leadHours"] == 6


def test_rrfs_and_refs_members_take_the_named_runs_forecast_hour(config):
    rrfs = _older("rrfs", "2026-12-15T06", 10)
    refs = {**_older("refs-gfs", "2026-12-15T12", 4, member="m001"), "id": "m7"}
    (_, a, b), _ = _fetches(config, rrfs, refs)
    assert {k: initial_fetch_request(a)[k] for k in ("cycle", "forecast_start_hour")} == {
        "cycle": "2026-12-15T06", "forecast_start_hour": 10}
    got = initial_fetch_request(b)
    assert (got["source"], got["cycle"], got["forecast_start_hour"], got["member"]) == ("rrfs-ens", "2026-12-15T12", 4, "m001")


def test_the_rows_are_one_run_whatever_the_age_of_their_source(config):
    roster = R.validate(_document(_older(), {**_older("rrfs", "2026-12-15T12", 4), "id": "m2"}))
    groups = D.row_groups(roster, D.selected_rows(roster))
    assert [(start, [row["id"] for row in rows]) for start, _, rows in groups] == [
        (datetime(2026, 12, 15, 16, tzinfo=timezone.utc), ["m1", "m4", "m2"])]


def test_a_models_own_start_takes_its_forecast_hour_too(config):
    row = {"id": "m9", "engine": "regional", "stochastic": None, "start": {"source": "rrfs", "cycle": "2026-12-15T12", "leadHours": 4}}
    (_, fetch), _ = _fetches(config, row)
    assert (fetch["cycle"], fetch["forecast_start_hour"]) == ("2026-12-15T12", 4)


def test_a_row_without_a_lead_is_written_as_before(config):
    plain = {"id": "m3", "engine": "regional", "stochastic": None, "start": {"initialSource": "hrrr-native", "cycle": START},
             "boundary": {"source": "ifs", "cycle": "2026-12-15T12"}}
    (_, fetch), _ = _fetches(config, plain)
    assert "initial_lead_hours" not in fetch
    assert initial_fetch_request(fetch)["cycle"] == START


@pytest.mark.parametrize("start,field", [
    ({"leadHours": -1}, "leadHours"), ({"leadHours": 1.5}, "leadHours"),
    ({"leadHours": True}, "leadHours"), ({"leadHours": 6, "cycleLagHours": 6}, "leadHours"),
    ({"leadHours": 6, "analysis": "a.nc"}, "leadHours")])
def test_a_lead_the_door_cannot_run_is_refused_by_name(start, field):
    row = _older()
    row["start"] = {"initialSource": "hrrr-native", "cycle": "2026-12-15T10", **start}
    with pytest.raises(R.RosterError, match=field):
        R.validate(_document(row))


def test_a_start_may_read_any_lead_its_run_publishes(config):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): a fixed 12 h limit refused HRRR's f018 and f036, which its main runs
    publish. The source's own ladder answers for a lead it does not."""
    row = _older()
    row["start"] = {"initialSource": "hrrr-native", "cycle": "2026-12-14T00", "leadHours": 40}
    (_, fetch), _ = _fetches(config, row)
    assert fetch["initial_lead_hours"] == 40
    assert R.validate(_document({**row, "start": {"source": "rrfs", "cycle": "2026-12-14T00", "cycleLagHours": 54}}))
    row["start"] = {"initialSource": "hrrr-native", "cycle": "2026-12-13T22", "leadHours": 42}
    (_, fetch), _ = _fetches(config, row)
    with pytest.raises(ValueError, match="publishes no f042"):
        initial_fetch_request(fetch)


def test_the_second_engines_rows_carry_a_lead_through_the_shared_schema():
    row = {"id": "m8", "engine": "hex", "start": {"source": "hrrr-gfs", "cycle": "2026-12-15T10", "leadHours": 6}}
    document = {**_document(row), "hex": {"mesh": "region", "coreRadiusKm": 400}}
    assert R.validate(document).row("m8")["start"]["leadHours"] == 6


def test_a_row_at_another_hour_is_still_refused(config):
    with pytest.raises(D.RosterRefusal, match="starts at 2026-12-15T15Z"):
        _fetches(config, _older(lead=5))


@pytest.mark.parametrize("fetch,words", [
    ({"initial_source": "rrfs", "initial_lead_hours": -1}, "initial_lead_hours"),
    ({"initial_source": "rrfs", "initial_lead_hours": True}, "initial_lead_hours"),
    ({"initial_lead_hours": 6}, "names no initial_source")])
def test_a_start_hour_that_means_nothing_is_refused(fetch, words):
    with pytest.raises(ValueError, match=words):
        boundary_fetch_request({"source": "gfs-pressure", "cycle": START, "hours": 18, **fetch})


def test_a_run_that_does_not_reach_the_lead_is_refused_before_anything_is_fetched():
    base = {"source": "gfs-pressure", "cycle": START, "hours": 18, "initial_source": "refs-gfs"}
    with pytest.raises(ValueError, match="runs no 13Z cycle"):
        initial_fetch_request({**base, "initial_lead_hours": 3})
    assert initial_fetch_request({**base, "initial_lead_hours": 4})["cycle"] == "2026-12-15T12"


# -- an ensemble whose start hour is not one of its edge source's cycles -----------------------------------------------

def _member_plan(start_hour, **fetch):
    from woof.ensemble.recipe_door import _member_plan as plan
    start = datetime(2026, 12, 15, start_hour)
    request = SimpleNamespace(members=2, recipe="member-roster", trajectories=(
        {"source": "gfs-pressure", "cycle": "2026-12-15T12"}, {"source": "ifs", "cycle": "2026-12-15T12"}),
        base_seed=0, perturbation=None, member_variants=({"name": "a", "physics": {}, "surface": {}},
                                                         {"name": "b", "physics": {}, "surface": {}}))
    payload = {"fetch": {"source": "gfs-pressure", "cycle": start.strftime("%Y-%m-%dT%H"), "hours": 18,
                         "initial_source": "hrrr-native", **fetch}}
    return plan(request, payload, SimpleNamespace(start_time=start, run_seconds=18 * 3600.0), None)


def test_a_paired_start_off_the_edge_sources_hours_plans_its_edge_run():
    recipe = _member_plan(16, boundary_cycle_offset_hours=-4, boundary_lead_offset_hours=4, boundary_cycle_fixed=True)
    assert recipe.base.cycle == datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
    assert recipe.start == datetime(2026, 12, 15, 16, tzinfo=timezone.utc)
    assert recipe.end - recipe.start == timedelta(hours=18)


def test_a_paired_start_on_the_edge_sources_hours_keeps_its_base():
    recipe = _member_plan(18, boundary_cycle_offset_hours=-6, boundary_lead_offset_hours=6, boundary_cycle_fixed=True)
    assert recipe.base.cycle == datetime(2026, 12, 15, 18, tzinfo=timezone.utc)


def test_a_roster_off_the_configs_source_hours_runs_its_own_list():
    """No member of a roster takes the config's own run, so its hours refuse nothing; each listed run is checked."""
    recipe = _member_plan(16)
    assert recipe.start == datetime(2026, 12, 15, 16, tzinfo=timezone.utc)
    assert {(m.trajectory.source, m.trajectory.cycle.hour) for m in recipe.members} == {("gfs-pressure", 12), ("ecmwf-open-data", 12)}


def test_the_lead_is_part_of_a_members_own_request():
    """Two members that differ only in the forecast hour they start from are two members."""
    a, b = _document(_older())["rows"]
    assert R.validate(_document(_older())).rows[1]["start"] != json.loads(json.dumps(a["start"]))
    with pytest.raises(R.RosterError, match="same member"):
        R.validate(_document(b, {**b, "id": "m5"}))
