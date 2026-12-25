"""woof go --roster: a roster's regional rows written as the member-roster recipe, and what it refuses by name."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tomllib

import numpy as np
import pytest

from woof.ensemble import roster as R
from woof.ensemble import roster_door as D

CONFIG = """[fetch]
source = "gfs-pressure"
cycle = "2026-09-18T12"
hours = 54
out = "data/areaA54"
cadence = 3
boundary_cycle_offset_hours = -6
boundary_lead_offset_hours = 6
boundary_cycle_fixed = true
initial_source = "hrrr-gfs"
"""


def _roster(**changes):
    pert = {"kind": "anomaly", "donor": "gefs", "member": "eof2", "sign": 1, "scale": 1.0, "at": ["start", "boundaries"]}
    document = {
        "schema": "gpuwm.roster.v1", "roster": "storm-scale-8", "cycle": "2026-09-18T12", "hours": 48,
        "centre": {"hex": {"source": "hrrr-gfs", "cycle": "2026-09-18T12", "boundaryCycle": "2026-09-18T06"},
                   "regional": {"initialSource": "hrrr-gfs", "cycle": "2026-09-18T12", "source": "gfs-pressure",
                                "boundaryCycle": "2026-09-18T06"}},
        "regional": {"domain": {"lat": 30.5, "lon": -80.5, "widthKm": 1500, "heightKm": 1100}, "dxKm": 3,
                     "physics": "hrrr"},
        "donors": {"gefs": {"cycle": "2026-09-18T06", "validAt": "2026-09-18T12",
                            "select": {"fields": ["z500", "mslp"], "leadsHours": [12, 48], "box": "regional.domain"}}},
        "rows": [
            {"id": "m1", "engine": "hex", "start": "centre"},
            {"id": "m2", "engine": "regional", "start": {"initialSource": "rrfs-gfs", "cycle": "2026-09-18T12"},
             "boundary": {"source": "gfs-pressure", "cycle": "2026-09-18T06"}, "hours": 54,
             "stochastic": {"sppt": True, "skeb": True, "seed": 2}},
            {"id": "m5", "engine": "regional", "start": "centre", "perturbation": dict(pert),
             "stochastic": {"sppt": True, "skeb": True, "seed": 5}},
            {"id": "m6", "engine": "regional", "start": "centre", "perturbation": dict(pert, sign=-1),
             "stochastic": {"sppt": True, "skeb": True, "seed": 6}},
        ]}
    for key, value in changes.items():
        document[key] = value
    return R.validate(document)


def _donor(root, leads=(6, 12, 18, 24, 30, 36, 42, 48, 54, 60)):
    lat = np.arange(18.0, 40.01, 0.5)
    lon = np.arange(-94.0, -64.99, 0.5)
    planes = R.plane_index()
    count = max(value.stop for value in planes.values())
    rng = np.random.default_rng(3)
    members = [f"p{n:02d}" for n in range(1, 6)]
    files, total = {}, {}
    y, x = np.meshgrid(lat, lon, indexing="ij")
    for m, member in enumerate(members):
        for lead in leads:
            array = np.zeros((count, lat.size, lon.size), dtype=np.float32)
            array[:] = (rng.normal() * np.sin(np.radians(x) * 6) + rng.normal() * np.cos(np.radians(y) * 9))[None]
            path = root / member / f"f{lead:03d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, array)
            files[f"{member}/f{lead:03d}.npy"] = hashlib.sha256(path.read_bytes()).hexdigest()
            total[lead] = total.get(lead, 0) + array.astype(np.float64)
    for lead in leads:
        path = root / "mean" / f"f{lead:03d}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, (total[lead] / len(members)).astype(np.float32))
        files[f"mean/f{lead:03d}.npy"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "donor.json").write_text(json.dumps({
        "schema": R.DONOR_SCHEMA, "source": "gefs", "cycle": "2026-09-18T06", "members": members,
        "leads": list(leads), "grid": {"latitude": lat.tolist(), "longitude": lon.tolist()},
        "levels_hpa": list(R.GEFS_LEVELS_HPA), "planes": {k: [v.start, v.stop] for k, v in planes.items()},
        "units": R.UNITS, "files": files}))
    return root / "donor.json"


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "areaA54.toml"
    path.write_text(CONFIG, encoding="utf-8")
    # Area A as woof domain wrote it: 518 x 380 at 3 km, centred on the roster's regional domain.
    experiment = SimpleNamespace(start_time=datetime(2026, 9, 18, 12), run_seconds=54 * 3600.0,
                                 projection=SimpleNamespace(ref_lat=30.5, ref_lon=-80.5),
                                 domains=[SimpleNamespace(run=SimpleNamespace(nx=518, ny=380, dx=3000.0, dy=3000.0))])
    import woof.experiment
    monkeypatch.setattr(woof.experiment, "load_experiment", lambda _path: experiment)
    return path


def test_the_regional_rows_become_one_member_roster(tmp_path, config):
    donor = _donor(tmp_path / "donor")
    target, plan = D.plan(_roster(), config, donor=donor, log=lambda *_: None)
    raw = tomllib.loads(target.read_text(encoding="utf-8"))
    ensemble = raw["ensemble"]
    assert ensemble["members"] == 3 and ensemble["recipe"] == "member-roster" and ensemble["member_pool"] is True
    assert ensemble["stochastic"] == {"sppt": True, "skebs": True}
    assert [v["name"] for v in ensemble["member_variants"]] == ["m2", "m5", "m6"]
    m2, m5, m6 = ensemble["member_fetches"]
    assert m2["initial_source"] == "rrfs-gfs" and "anomaly" not in m2
    for fetch in (m2, m5, m6):
        assert fetch["source"] == "gfs-pressure" and fetch["cycle"] == "2026-09-18T12" and fetch["hours"] == 54
        assert fetch["boundary_cycle_offset_hours"] == -6 and fetch["boundary_lead_offset_hours"] == 6
        assert fetch["boundary_cycle_fixed"] is True and fetch["out"] == "data/areaA54"
    assert m5["initial_source"] == "hrrr-gfs" and Path(m5["anomaly"]).is_absolute()
    plus, minus = (json.loads(Path(f["anomaly"]).read_text()) for f in (m5, m6))
    assert (plus["sign"], minus["sign"]) == (1, -1) and plus["donor"]["member"] == minus["donor"]["member"]
    assert plus["donor"]["member"] == plan["selection"]["patterns"][1]["member"]
    assert ensemble["trajectories"][1] == {"source": "gfs-pressure", "cycle": "2026-09-18T06"}
    # The ordinary request reader accepts the pair: their anomaly declarations make them distinct members.
    from woof.ensemble.request import EnsembleRequest
    request = EnsembleRequest.from_mapping(ensemble)
    assert request.member_pool and len(request.member_fetches) == 3
    again = EnsembleRequest.from_mapping(request.receipt())
    assert [v.get("anomaly") for v in again.member_variants] == [v.get("anomaly") for v in request.member_variants]
    assert json.loads((target.parent / "areaA54.roster-storm-scale-8" / "roster-plan.json").read_text())[
        "members"][1]["row"] == "m5"


def test_an_anomaly_declaration_makes_a_member_distinct_and_only_it():
    from woof.ensemble.member_variants import normalize_member_variants
    a, b = "a" * 64, "b" * 64
    rows = normalize_member_variants([{"name": "m5", "anomaly": a}, {"name": "m6", "anomaly": b}], 2)
    assert [row["anomaly"] for row in rows] == [a, b]
    with pytest.raises(ValueError, match="identical"):
        normalize_member_variants([{"name": "m5", "anomaly": a}, {"name": "m6", "anomaly": a}], 2)
    with pytest.raises(ValueError, match="anomaly must be"):
        normalize_member_variants([{"name": "m5", "anomaly": "x"}], 1)
    assert "anomaly" not in normalize_member_variants([{"name": "m5"}], 1)[0]


@pytest.mark.parametrize("edit, words", [
    (lambda rows: rows[3]["stochastic"].update(sppt=False), "share one stochastic setting"),
    (lambda rows: rows[2].update(physics="nonesuch"), "not a regional physics arm"),
    (lambda rows: rows[1]["start"].update(cycleLagHours=6), "lagged analysis start"),
    (lambda rows: rows[1].update(start={"source": "rrfs", "cycle": "2026-09-18T12"},
                                 boundary={"source": "gfs-pressure", "cycle": "2026-09-18T12"}),
     "takes that model's own edges"),
    (lambda rows: rows[1]["start"].update(cycle="2026-09-18T06"), "share one start"),
])
def test_rows_this_door_cannot_run_are_refused_by_name(tmp_path, config, edit, words):
    roster = _roster()
    rows = json.loads(json.dumps(roster.rows))
    edit(rows)
    with pytest.raises(D.RosterRefusal, match=words):
        D.plan(R.validate({**roster.document, "rows": rows}), config, donor=_donor(tmp_path / "d"),
               log=lambda *_: None)


def test_a_config_of_another_length_or_with_an_ensemble_is_refused(tmp_path, config):
    with pytest.raises(D.RosterRefusal, match="the rows run 48 h"):
        D.plan(_roster(), config, rows="m5,m6", donor=_donor(tmp_path / "d"), log=lambda *_: None)
    config.write_text(CONFIG + "\n[ensemble]\nmembers = 2\n", encoding="utf-8")
    with pytest.raises(D.RosterRefusal, match="already has an"):
        D.plan(_roster(), config, donor=_donor(tmp_path / "d"), log=lambda *_: None)


def test_a_dry_run_prints_the_plan_without_the_gefs_donor(tmp_path, config, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): ``woof go domain.toml --roster storm-scale-8 --dry-run`` stopped
    and asked for an internal Python command to build the donor."""
    monkeypatch.setattr(D.R, "prepare_gefs_donor", lambda *a, **k: pytest.fail("a dry run fetched the donor"))
    said = []
    target, plan = D.plan(_roster(), config, dry_run=True, log=said.append)
    from woof.ensemble.door import request_for_config
    request = request_for_config(target)          # the plus and minus rows stay two members
    assert request.members == len(plan["members"]) and plan["donor"] is None and plan["selection"] is None
    assert any("the run fetches GEFS 2026-09-18T06Z" in line for line in said)
    with pytest.raises(D.RosterRefusal, match="names a file that is not there"):
        D.plan(_roster(), config, dry_run=True, donor=tmp_path / "absent.json", log=said.append)


def test_card_flags_place_an_ordinary_ensembles_members():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): ``--cards 0 --members-per-card 4`` was read by checkpoint branches
    and rosters only, and an ordinary ensemble's members landed on every visible card without a word."""
    from types import SimpleNamespace
    from woof.ensemble.request import EnsembleRequest
    request = EnsembleRequest.from_mapping({"members": 8})
    place = lambda visible=("0", "1", "2", "3"), **flags: D.place_ordinary_members(  # noqa: E731
        SimpleNamespace(**flags), request, visible=lambda: visible)
    assert place(cards="all", members_per_card="auto") is request
    assert place(cards="0").member_device_ids == (0,) and place(cards="0").max_ordinary_members_per_device is None
    four = place(cards="0", members_per_card="4")
    assert (four.member_device_ids, four.max_ordinary_members_per_device) == ((0,), 4)
    spread = place(members_per_card="4")
    assert (spread.member_device_ids, spread.max_ordinary_members_per_device) == ((0, 1, 2, 3), 2)
    assert place(visible=None, members_per_card="3").max_ordinary_members_per_device == 3
    with pytest.raises(D.RosterRefusal, match="cannot see"):
        place(cards="7")
    with pytest.raises(D.RosterRefusal, match="--branch-hours and --branch-surface belong to checkpoint branches"):
        place(branch_hours=2., branch_surface=True)
    with pytest.raises(D.RosterRefusal, match="CUDA_VISIBLE_DEVICES"):
        D.place_ordinary_members(SimpleNamespace(cards="0"), None, visible=lambda: ("0",))
    assert D.place_ordinary_members(SimpleNamespace(cards="all"), None) is None


def test_a_donor_short_of_the_run_is_refused(tmp_path, config):
    with pytest.raises(D.RosterRefusal, match="this run needs GEFS"):
        D.plan(_roster(), config, donor=_donor(tmp_path / "d", leads=(6, 12, 18)), log=lambda *_: None)
    with pytest.raises(D.RosterRefusal, match="not regional rows"):
        D.plan(_roster(), config, rows="m1", donor=_donor(tmp_path / "d"), log=lambda *_: None)


def test_named_physics_arms_and_lower_boundaries_become_member_variants(tmp_path, config):
    roster = _roster()
    rows = json.loads(json.dumps(roster.rows))
    rows[2].update(physics="nssl2m-mynn", perturbation={"kind": "lower-boundary", "soilMoistureScale": 1.1,
                                                         "sstOffsetK": 0.5})
    rows[3].pop("perturbation")
    target, _ = D.plan(R.validate({**roster.document, "rows": rows}), config, log=lambda *_: None)
    variants = tomllib.loads(target.read_text())["ensemble"]["member_variants"]
    assert variants[1]["physics"]["mp_physics"] == 18 and variants[1]["surface"] == {
        "soil_moisture_scale": 1.1, "sst_offset_k": 0.5}
    assert variants[2]["physics"] == {} and "anomaly" not in variants[2]


def test_after_the_run_each_row_is_filed_with_its_pool_and_record(tmp_path):
    from woof.ensemble import pool as P
    lat = np.linspace(25.0, 33.0, 4)[:, None] * np.ones((1, 5))
    lon = np.linspace(-85.0, -75.0, 5)[None, :] * np.ones((4, 1))
    requests = (SimpleNamespace(field="temperature2", units="K"),)
    run = tmp_path / "run-x"
    P.write_member_frames(run / "run" / "member-pool" / "d01", {"temperature2": np.full((2, 4, 5), 290.0, np.float32)},
                          member_ids=(0, 1), valid_time="2026-09-18_12:00:00", requests=requests,
                          latitude=lat, longitude=lon)
    document = {"roster": "storm-scale-8", "roster_sha256": "0" * 64, "cycle": "2026-09-18T12", "members": [
        {"member_index": i, "row": row, "label": None, "start": {}, "boundary": {}, "fetch": {}, "perturbation": None,
         "anomaly": None, "stochastic": None, "physics": None, "hours": 48, "keepForLag": False}
        for i, row in enumerate(("m5", "m6"))]}
    out = D.file_members(run, document, log=lambda *_: None)
    for row in ("m5", "m6"):
        record = json.loads((out / row / "roster-member.json").read_text())
        assert record["outcome"] == "succeeded" and (out / row / "pool" / "pool.json").is_file()
    assert P.MemberPool(out / "m6").index["member_index"] == 1


@pytest.mark.parametrize("domain", [
    {"lat": 32.5, "lon": -78.5, "widthKm": 1500, "heightKm": 1100},   # 2 degrees off: 290 km
    {"lat": 30.5, "lon": -80.5, "widthKm": 3000, "heightKm": 1100},   # twice as wide
])
def test_a_config_that_is_not_the_rosters_regional_domain_is_refused(tmp_path, config, domain):
    roster = _roster()
    moved = R.validate({**roster.document, "regional": {**roster.document["regional"], "domain": domain}})
    with pytest.raises(D.RosterRefusal, match="regional domain is"):
        D.plan(moved, config, donor=_donor(tmp_path / "d"), log=lambda *_: None)


def test_the_rosters_grid_spacing_does_not_refuse_a_finer_config(tmp_path, config, monkeypatch):
    # A shipped table says 3 km and is stamped with the config's own area; the donor and its patterns depend on the
    # area alone, so a 1 km config on that area runs.
    import woof.experiment
    coarse = woof.experiment.load_experiment(config)
    fine = SimpleNamespace(**{**vars(coarse), "domains": [SimpleNamespace(
        run=SimpleNamespace(nx=1554, ny=1140, dx=1000.0, dy=1000.0))]})
    D._same_domain(_roster(), fine, config)


def test_a_failed_member_is_filed_as_failed_and_its_fields_stay_for_a_resume(tmp_path):
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): a run that goes on without a member ends as finished, and the failed member's
    half forecast was filed as a whole one."""
    from woof.ensemble import pool as P
    lat = np.linspace(25.0, 33.0, 4)[:, None] * np.ones((1, 5))
    lon = np.linspace(-85.0, -75.0, 5)[None, :] * np.ones((4, 1))
    requests = (SimpleNamespace(field="temperature2", units="K"),)
    run = tmp_path / "run-x"

    def write(members, hour):
        P.write_member_frames(run / "run" / "member-pool" / "d01",
                              {"temperature2": np.full((len(members), 4, 5), 290.0, np.float32)}, member_ids=members,
                              valid_time=f"2026-09-18_{hour}:00:00", requests=requests, latitude=lat, longitude=lon)

    write((0, 1, 2), 12)
    write((0, 2), 13)
    record = run / "run" / "ensemble-run.json"
    record.write_text(json.dumps({"status": "PASS", "members_completed": [0, 2], "members_not_completed": [1],
                                  "failed_members": [{"member_ids": [1], "error": "member 1: not finite"}]}))
    document = {"roster": "storm-scale-3", "roster_sha256": "0" * 64, "cycle": "2026-09-18T12", "members": [
        {"member_index": i, "row": row, "label": None, "start": {}, "boundary": {}, "fetch": {}, "hours": 48,
         "keepForLag": False} for i, row in enumerate(("m5", "m6", "m7"))]}
    out = D.file_members(run, document, log=lambda *_: None)
    filed = json.loads((out / "m6" / "roster-member.json").read_text())
    assert (filed["outcome"], filed["error"], filed["pool"]) == ("failed", "member 1: not finite", None)
    assert not (out / "m6" / "pool").exists()
    member = P.load_members(_listing(tmp_path, [str(out / "m5"), str(out / "m6")]))[1]
    assert member.finished is False and member.words == "m6" and len(member.frames) == 1
    # `woof resume` runs the member to its end in the same folder; it is filed as the others are, whole.
    write((1,), 13)
    record.write_text(json.dumps({"status": "PASS", "members_completed": [0, 1, 2]}))
    D.file_members(run, document, log=lambda *_: None)
    member = P.MemberPool(out / "m6")
    assert member.finished and member.record["outcome"] == "succeeded" and "held" not in member.record
    assert len(member.frames) == 2 and len(P.MemberPool(out / "m5").frames) == 2


def _listing(tmp_path, members):
    path = tmp_path / "list.json"
    path.write_text(json.dumps(members), encoding="utf-8")
    return path
