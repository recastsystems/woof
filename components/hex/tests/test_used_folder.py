"""A work folder used for a second order: the same order goes on, another one is refused, a longer one is made longer.

THE BREAKAGE THESE PREVENT (woof hex 0.7.15, 23 Dec 2026): every stage asked only whether its file was there.  GEFS member
3 ordered into member 2's folder was "done in 0 s" on member 2's start and edges while the plan said member 3; an order for
New Orleans kept the North Dakota mesh; an ensemble ordered again for nine hours was forecast for six.  The doors plan,
prepare and hand over for real here; the programs that download, build a mesh or use a card are stood in for, and each
file says what it was made from.
"""
from __future__ import annotations

import json
import queue
from pathlib import Path

import pytest

from woof.hex import global_ensemble as ge
from woof.hex import mesh_rows
from woof.hex import regional_door as door
from woof.hex import regional_ensemble as re_
from woof.hex.cli import _fold_stochastic_switches, build_parser

GEO = ("--point=41.5,-75.0", "--radius-km", "220", "--fine-dx-m", "3000", "--background-km", "96")
BASE = ("--source", "gefs", "--members", "1-2", "--cycle", "2026-12-22T12", "--hours", "6")


def _write(path: Path, words) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(words), encoding="utf-8")


def _fake_mesh(namespace, value, status):
    mesh = Path(value["paths"]["mesh"])
    if list(mesh.glob("*.point-generate.json")) if mesh.is_dir() else ():
        return {"returncode": 0, "reused": True}
    _write(mesh / "mesh-rows.json", {})
    _write(mesh / "g.nc", value["point_deg"])
    _write(mesh / "q.point-generate.json", {"cull": {"row": "q", "grid": str(mesh / "g.nc"), "static": "s",
                                                     "lbc_dir": str(mesh / "q.lbc")}, "parent": {"dt_seconds": 15.0}})
    return {"returncode": 0}


def _edge_hours(value) -> list[str]:
    from datetime import datetime, timedelta
    first, last = (datetime.strptime(value[name], "%Y-%m-%d_%H:%M:%S") for name in ("start_time", "boundary_stop_time"))
    step = timedelta(hours=float(value["boundary_interval_hours"]))
    return [(first + step * i).strftime("%Y-%m-%d_%H.%M.%S") for i in range(int((last - first) / step) + 1)]


class Orders:
    """The ensemble door with its child programs stood in for."""

    def __init__(self, monkeypatch, tmp_path):
        self.prepared, self.forecast, self.lost, self.run = [], {}, set(), tmp_path / "run"
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
        monkeypatch.setattr(ge, "_cli", self.prepare)
        monkeypatch.setattr(door, "_stage_mesh", _fake_mesh)
        monkeypatch.setattr(door, "_orographic_statistics", lambda *a, **k: None)
        monkeypatch.setattr(door, "region_cards", lambda *a, **k: None)
        monkeypatch.setattr(mesh_rows, "_dimensions", lambda path: {"nCells": 30120})
        monkeypatch.setattr(re_, "_group_value", lambda args, planned, record, first, first_init, physics="": (
            {"paths": {"work": planned["run"], "grid": "g"}, "commands": {"forecast": list(first)}, "mesh": {"cells": 30120}},
            Path(planned["run"]) / "mesh" / "mesh-rows.json", 59))
        monkeypatch.setattr(re_, "_same_levels", lambda *a: True)
        monkeypatch.setattr(ge, "run_forecasts", self.group)

    def prepare(self, argv, log, env):
        value = door.plan(re_._parse_member(re_.regional_parser(), list(argv)))
        root = Path(value["paths"]["work"])
        self.prepared.append(root.name)
        if root.name in self.lost:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            Path(log).write_text("the server is down\n", encoding="utf-8")
            return 2
        _write(root / "regional-plan.json", door.as_it_runs(value))
        _write(Path(value["paths"]["init"]), [value["source"]["id"], value["member"], value["cycle"], value["lead_hours"]])
        edges, lbc = door._met_series(value)[-1], Path(door._generated(value)["cull"]["lbc_dir"])
        for hour in _edge_hours(value):
            _write(lbc / f"lbc.{hour}.nc", hour)
        _write(lbc / "lbc-door-receipt.json", {
            "edges": [edges["source"]["id"], edges.get("member"), edges["cycle"], edges["lead_hours"]],
            "files": [{"path": f"lbc.{hour}.nc", "valid_time": hour.replace(".", ":")} for hour in _edge_hours(value)]})
        return 0

    def group(self, value, members, args, status, env, live=False, ensemble=None, prefix="", mesh_kind="", **k):
        if isinstance(members, queue.Queue):
            k["closed"].wait()
            members = [members.get() for _ in range(members.qsize())]
        for m in members:
            # The real queue sets every member's random physics itself, sized by the ensemble it is given.
            ge._bind_stochastic(m, args, ensemble or members)
            receipt = json.loads((Path(m["lbc_dir"]) / "lbc-door-receipt.json").read_text())
            self.forecast[m["run_id"]] = {"start": json.loads(Path(m["init"]).read_text()), "edges": receipt["edges"],
                                          "hours": m["hours"], "random": dict(m["stochastic"])}
            m.update(forecast=str(Path(value["paths"]["work"]) / "ensemble" / m["run_id"]), forecast_returncode=0,
                     group="g01", card="0")
        return {"members_per_group": 1, "cards": ["0"], "cards_per_member": 1, "groups": []}

    def give(self, *words):
        self.prepared.clear(), self.forecast.clear()
        args = re_.regional_parser().parse_args([*GEO, "--work-dir", str(self.run),
                                                 "--forecast-arg=--physics-suite=hrrrv5", "--no-products", *words])
        _fold_stochastic_switches(args)
        re_.run_regional_ensemble(args)
        return json.loads((self.run / "ensemble.json").read_text())


@pytest.fixture
def orders(monkeypatch, tmp_path):
    return Orders(monkeypatch, tmp_path)


@pytest.mark.parametrize("ahead", ["--prepare-ahead", "--no-prepare-ahead"])
@pytest.mark.parametrize("words,named", [
    (("--source", "gefs", "--members", "1-2", "--cycle", "2026-12-22T18", "--hours", "6"), "start cycle"),
    ((*BASE, "--boundary-source", "gefs", "--boundary-member", "11,12"), "edges member"),
    ((*BASE, "--boundary-source", "gfs"), "edges source"),
    (("--point=30.0,-90.0", *BASE), "mesh point_deg"),
    ((*BASE, "--lead-hours", "6"), "start lead_hours"),
])
def test_another_order_in_a_used_ensemble_folder_is_refused_and_changes_nothing(orders, ahead, words, named):
    orders.give(ahead, *BASE)
    before = {path: path.read_bytes() for path in sorted(orders.run.rglob("*")) if path.is_file()}
    with pytest.raises(re_.RegionalEnsembleRefusal, match="made for something else") as refused:
        orders.give(ahead, *words)
    assert named in str(refused.value) and "--work-dir" in str(refused.value)
    assert orders.prepared == [] and orders.forecast == {}
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("ahead", ["--prepare-ahead", "--no-prepare-ahead"])
def test_the_same_order_goes_on_and_one_member_more_makes_only_that_member(orders, ahead):
    orders.give(ahead, *BASE)
    assert sorted(orders.prepared) == ["gep01", "gep02"]
    orders.give(ahead, *BASE)
    assert orders.prepared == []
    record = orders.give(ahead, "--source", "gefs", "--members", "1-3", *BASE[4:])
    assert orders.prepared == ["gep03"]
    assert {key: row["start"][1] for key, row in orders.forecast.items()} == {"gep01": 1, "gep02": 2, "gep03": 3}
    assert {row["key"]: row["edges"]["member"] for row in record["members"]} == {"gep01": 1, "gep02": 2, "gep03": 3}


@pytest.mark.parametrize("ahead", ["--prepare-ahead", "--no-prepare-ahead"])
def test_a_longer_order_gets_longer_edges_and_a_longer_forecast(orders, ahead):
    orders.give(ahead, *BASE)
    assert {row["hours"] for row in orders.forecast.values()} == {6.0}
    orders.give(ahead, *BASE[:-1], "9")
    assert sorted(orders.prepared) == ["gep01", "gep02"]
    assert {row["hours"] for row in orders.forecast.values()} == {9.0}


def test_after_an_outage_that_lost_every_member_the_same_order_prepares_them_again(orders):
    orders.lost = {"gep01", "gep02"}
    with pytest.raises(re_.RegionalEnsembleRefusal):
        orders.give("--no-prepare-ahead", *BASE)
    orders.lost = set()
    record = orders.give("--no-prepare-ahead", *BASE)
    assert sorted(orders.forecast) == ["gep01", "gep02"] and not record["missing"]


@pytest.mark.parametrize("ahead", ["--prepare-ahead", "--no-prepare-ahead"])
def test_members_that_differ_only_in_their_edges_are_no_repeats(orders, ahead):
    """THE BREAKAGE THIS PREVENTS (0.7.15): three members on one HRRR start with GEFS edges 1, 2 and 3 and the random physics
    off were refused with "members would repeat one forecast". On one and the same edges they do repeat it."""
    order = (ahead, "--source", "hrrr", "--members", "1-3", "--cycle", "2026-12-22T12", "--hours", "6", "--boundary-source",
             "gefs", "--no-sppt", "--no-skeb", "--boundary-member")
    orders.give(*order, "1-3")
    assert sorted(row["edges"][1] for row in orders.forecast.values()) == [1, 2, 3]
    assert not any(row["random"]["sppt"] or row["random"]["skeb"] for row in orders.forecast.values())
    with pytest.raises(re_.RegionalEnsembleRefusal, match="repeated source input"):
        orders.give(*order, "4", "--work-dir", str(orders.run) + "-2")


def test_the_member_left_of_two_keeps_its_random_physics(orders):
    orders.give("--no-prepare-ahead", *BASE)
    whole = orders.forecast["gep02"]["random"]
    for path in sorted(orders.run.rglob("*"), reverse=True):
        path.unlink() if path.is_file() or path.is_symlink() else path.rmdir()
    orders.lost = {"gep01"}
    record = orders.give("--no-prepare-ahead", *BASE)
    assert [entry["key"] for entry in record["missing"]] == ["gep01"]
    assert whole["sppt"] and whole["skeb"] and orders.forecast["gep02"]["random"] == whole


@pytest.mark.parametrize("ahead", ["--prepare-ahead", "--no-prepare-ahead"])
def test_a_member_whose_partner_was_refused_at_the_plan_keeps_its_random_physics(orders, ahead):
    """HRRR ends at 48 h, so an order for 60 h leaves it out when it is planned, before anything is made."""
    record = orders.give(ahead, "--source", "gefs", "--members", "1,hrrr", "--cycle", "2026-12-22T12", "--hours", "60")
    assert [entry["stage"] for entry in record["missing"]] == ["plan"] and list(orders.forecast) == ["gep01"]
    assert orders.forecast["gep01"]["random"]["sppt"] and orders.forecast["gep01"]["random"]["skeb"]


def test_a_member_ordered_alone_still_runs_without_random_physics(orders):
    orders.give("--source", "gefs", "--members", "1", *BASE[4:])
    assert not orders.forecast["gep01"]["random"]["sppt"] and not orders.forecast["gep01"]["random"]["skeb"]


def _region(tmp_path, *words, point="36.5,-97.5", cycle="2024-05-06T18", hours="3"):
    return build_parser().parse_args(["regional", "--point", point, "--cycle", cycle, "--hours", hours,
                                      "--work-dir", str(tmp_path / "run"), *words])


@pytest.fixture
def region(monkeypatch):
    """The door for one region; the stages write the files whose presence the real stages ask for."""
    def init(args, value, status):
        _write(Path(value["paths"]["init"]), "start")
        return {"returncode": 0}

    def lbc(args, value, status):
        _write(Path(value["paths"]["mesh"]) / "q.lbc" / "lbc-door-receipt.json", {})
        return {"returncode": 0}
    runners = {name: (lambda args, value, status: {"returncode": 0}) for name in (*door.STAGES, *door.PARENT_STAGES)}
    monkeypatch.setattr(door, "_RUNNERS", {**runners, "mesh": _fake_mesh, "init": init, "lbc": lbc})
    return door.run_regional


@pytest.mark.parametrize("words,named", [
    ({"cycle": "2024-05-07T00"}, "start cycle"), ({"point": "36.5,-98.5"}, "mesh point_deg"),
    ({"words": ("--source", "gefs", "--member", "3")}, "start source"), ({"words": ("--lead-hours", "3")}, "start lead_hours"),
    ({"words": ("--forecast-arg=--physics-suite=hrrrv5",)}, "start made for")])
def test_another_order_in_a_used_region_folder_is_refused_before_its_plan_is_replaced(tmp_path, region, words, named):
    assert region(_region(tmp_path)) == 0
    held = (tmp_path / "run" / "regional-plan.json").read_bytes()
    words = dict(words)
    with pytest.raises(door.RegionalRefusal, match="made for something else") as refused:
        region(_region(tmp_path, *words.pop("words", ()), **words))
    assert named in str(refused.value)
    assert (tmp_path / "run" / "regional-plan.json").read_bytes() == held


def test_the_same_region_again_its_later_stages_and_a_longer_one_go_on(tmp_path, region):
    assert region(_region(tmp_path, "--stage", "mesh")) == 0
    # Only the mesh is there: the start may still be another one.
    assert region(_region(tmp_path, cycle="2024-05-07T00")) == 0
    assert region(_region(tmp_path, "--stage", "products", cycle="2024-05-07T00")) == 0
    assert region(_region(tmp_path, cycle="2024-05-07T0")) == 0                # the same cycle in another spelling
    assert region(_region(tmp_path, cycle="2024-05-07T00", hours="6")) == 0


@pytest.fixture
def decoded(monkeypatch, region):
    """``region`` with the real intermediate stage; the decode of a table source writes the receipts the real one does."""
    calls = []

    def decode(args, value, status):
        met, first, step = Path(value["paths"]["met"]), int(value["lead_hours"]), int(value["boundary_interval_hours"])
        leads = list(range(first, first + door.boundary_span(float(value["hours"]), step) + 1, step))
        for lead in leads:
            when = door.datetime.strptime(value["cycle"], "%Y-%m-%dT%H")
            _write(met / "leads" / f"f{lead:03d}" / "init-source-receipt.json", {
                "source": value["source"]["id"], "member": value["member"], "lead_hours": lead,
                "source_cycle": f"{when:%Y-%m-%d_%H:%M:%S}",
                "valid_time": f"{when + door.timedelta(hours=lead):%Y-%m-%d_%H:%M:%S}"})
        _write(met / "intermediate-receipt.json", {"source": value["source"]["id"], "cycle": value["cycle"],
                                                   "files": [{"lead_hours": lead} for lead in leads]})
        calls.append((value["member"], leads))
        return {"returncode": 0}
    monkeypatch.setattr(door, "_stage_intermediate_from_table", decode)
    monkeypatch.setitem(door._RUNNERS, "intermediate", door._stage_intermediate)
    return region, calls


GEFS = ("--source", "gefs", "--boundary-stream", "off", "--member")


def test_a_gefs_region_ordered_again_for_longer_decodes_the_new_hours(tmp_path, decoded):
    run, calls = decoded
    assert run(_region(tmp_path, *GEFS, "4")) == 0 and run(_region(tmp_path, *GEFS, "4")) == 0
    assert calls == [("4", [0, 3])] or calls == [(4, [0, 3])]
    assert run(_region(tmp_path, *GEFS, "4", hours="6")) == 0
    assert [leads for _, leads in calls] == [[0, 3], [0, 3, 6]]


@pytest.mark.parametrize("first,second,named", [
    (("4", {}), ("5", {}), "start member"), (("4", {}), ("4", {"cycle": "2024-05-07T00"}), "start cycle"),
    (("4", {}), ("4", {"point": "36.5,-98.5"}), "mesh point_deg")])
def test_a_folder_mixed_up_by_an_earlier_release_is_known_by_its_files(tmp_path, decoded, first, second, named):
    """0.7.15 wrote the second order's plan over the first's and kept the first's files."""
    run, _calls = decoded
    order = lambda what: _region(tmp_path, *GEFS, what[0], **what[1])
    assert run(order(first)) == 0
    root, mixed = tmp_path / "run", door.as_it_runs(door.plan(order(second)))
    receipt = next((root / "mesh").glob("*.point-generate.json"))
    _write(receipt, {**json.loads(receipt.read_text()),
                     "plan": {"point_deg": json.loads((root / "regional-plan.json").read_text())["point_deg"]}})
    _write(root / "regional-plan.json", mixed)
    with pytest.raises(door.RegionalRefusal, match="made for something else") as refused:
        run(order(second))
    assert named in str(refused.value)


def test_a_region_cut_from_one_kept_run_does_not_take_the_start_cut_from_another(tmp_path, region):
    from test_regional_from_parent import arguments, parent
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    one, two = parent(tmp_path / "a"), parent(tmp_path / "b")
    assert region(arguments(tmp_path, one)) == 0
    assert region(arguments(tmp_path, one)) == 0
    assert region(arguments(tmp_path, one, hours="5")) == 0
    for folder, words, named in ((two, {}, "kept run"), (one, {"start": "2025-05-19T20"}, "start time")):
        with pytest.raises(door.RegionalRefusal, match=named):
            region(arguments(tmp_path, folder, **words))
    with pytest.raises(door.RegionalRefusal, match="start from the kept run"):
        region(_region(tmp_path, "--radius-km", "150", "--fine-dx-m", "3000", point="35.47,-97.52"))


def test_a_country_row_on_its_own_mesh_does_not_forecast_an_earlier_order_s_start(tmp_path, monkeypatch):
    from woof.hex import country_door
    from woof.hex.errors import MpasPortError

    def order(cycle="2025-11-03T00", *words):
        return build_parser().parse_args(["country", "--row", "philippines", "--cycle", cycle, "--work-dir",
                                          str(tmp_path / "run"), "--gpuwm-checkout", str(tmp_path / "engine"), *words])
    value = country_door.plan(order())
    root = tmp_path / "run"
    _write(root / "country-plan.json", value)
    country_door.refuse_another_order(root, country_door.plan(order("2025-11-03T12")))       # nothing made yet
    _write(Path(value["paths"]["grid"]), "grid"), _write(Path(value["paths"]["init"]), "start")
    country_door.refuse_another_order(root, country_door.plan(order()))
    country_door.refuse_another_order(root, country_door.plan(order("2025-11-03T00", "--hours", "12")))
    with pytest.raises(MpasPortError, match="cycle '2025-11-03T00', asked for '2025-11-03T12'"):
        country_door.run_country(order("2025-11-03T12"))
    assert json.loads((root / "country-plan.json").read_text())["cycle"] == "2025-11-03T00"
