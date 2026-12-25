"""``woof hex regional --roster ROSTER.json`` (woof.hex.regional_roster), CPU only: the door commands are stand-ins."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex import global_ensemble as ge
from woof.hex import regional_door, regional_ensemble as re_, regional_roster, zoom_roster
from woof.hex.init_sources import load_table

CYCLE = "2026-12-10T21"
GFS = "2026-12-10T12"


def roster(**changes):
    """Eight quick members on both engines: four hex rows of every start kind, and one kind more."""
    doc = {
        "schema": "gpuwm.roster.v1", "roster": "quick-hex-8", "cycle": CYCLE, "hours": 18,
        "place": {"lat": 36.0, "lon": -97.0},
        "centre": {"hex": {"source": "hrrr-gfs", "cycle": CYCLE, "boundaryCycle": GFS},
                   "regional": {"initialSource": "hrrr-gfs", "cycle": CYCLE, "source": "gfs-pressure",
                                "boundaryCycle": GFS}},
        "hex": {"mesh": "region", "coreRadiusKm": 400, "fineDxM": 3000, "backgroundKm": 96, "physics": "hrrrv5"},
        "regional": {"domain": {"lat": 36.0, "lon": -97.0, "widthKm": 1000, "heightKm": 1000}, "dxKm": 3,
                     "physics": "hrrr"},
        "lattice": {"kind": "regional-domain", "mask": "hex-core"}, "donors": {},
        "rows": [
            {"id": "m1", "label": "HRRR start", "engine": "regional", "start": "centre"},
            {"id": "m2", "label": "RRFS start", "engine": "regional",
             "start": {"initialSource": "rrfs-gfs", "cycle": CYCLE}},
            {"id": "m5", "label": "HRRR start", "engine": "hex", "start": "centre", "stochastic": None},
            {"id": "m6", "label": "RRFS start", "engine": "hex", "stochastic": None,
             "start": {"source": "rrfs-gfs", "cycle": CYCLE, "boundaryCycle": GFS}},
            {"id": "m7", "label": "HRRR start, IFS at the edges", "engine": "hex", "stochastic": None,
             "start": {"source": "hrrr-ifs", "cycle": CYCLE, "outsideCycle": GFS}},
            {"id": "m8", "label": "HRRR 6 h older", "engine": "hex", "stochastic": None,
             "start": {"source": "hrrr-gfs", "cycle": "2026-12-10T15", "leadHours": 6, "boundaryCycle": GFS}},
            {"id": "m9", "label": "REFS member 1", "engine": "hex", "stochastic": None,
             "start": {"source": "refs-gfs", "cycle": "2026-12-10T18", "leadHours": 3, "member": "r1",
                       "boundaryCycle": GFS}},
        ]}
    doc.update(changes)
    return doc


def parse(tmp_path, doc=None, *words):
    path = tmp_path / "roster.json"
    path.write_text(json.dumps(doc or roster()))
    return re_.regional_parser().parse_args(["--roster", str(path), "--geog", "/geog", "--work-dir",
                                             str(tmp_path / "run"), *words])


def plan(tmp_path, doc=None, *words):
    args = parse(tmp_path, doc, *words)
    regional_roster.apply_to_arguments(regional_roster.read(args), args)
    return args, {m["key"]: m for m in re_.plan_members(args)["members"]}


def word(argv, name):
    found = [item.split("=", 1)[1] for item in argv if item.startswith(name + "=")]
    assert len(found) <= 1, (name, argv)
    return found[0] if found else None


@pytest.fixture(autouse=True)
def _no_card(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(ge, "_probe_cards", lambda devices: [])


# ------------------------------------------------------------------------------------------------------------ the door
def test_the_regional_door_takes_a_roster_and_says_so_in_its_help(tmp_path):
    # Fails before: `regional` had no --roster (argparse exits 2), and a worker reads this help for the feature.
    parser = re_.regional_parser()
    assert "--roster ROSTER.json" in parser.format_help()
    assert "--shared-edges" not in parser.format_help()         # a member's own word, not a user's
    args = parse(tmp_path, None, "--cards", "8")
    assert re_.ensemble_requested(args)
    regional_roster.apply_to_arguments(regional_roster.read(args), args)
    assert (args.point, args.radius_km, args.fine_dx_m, args.background_km, args.hours, args.history_every_minutes) == (
        "36.0,-97.0", 400.0, 3000.0, 96.0, 18.0, 60)
    assert args.forecast_arg == ["--physics-suite=hrrrv5"] and args.prepare_ahead is True
    assert args.samehost_devices == "0,1,2,3,4,5,6,7"
    # Five members, eight cards: one a card. With fewer cards than members the priced memory decides.
    assert args.members_per_card == "1"
    args = parse(tmp_path, None, "--cards", "2")
    regional_roster.apply_to_arguments(regional_roster.read(args), args)
    assert args.members_per_card == "auto"


def test_one_roster_table_serves_both_meshes_and_each_door_names_the_other(tmp_path):
    from woof.hex.cli import build_parser
    from woof.hex.global_ensemble import ZoomEnsembleRefusal, zoom_ensemble_door

    doc = roster()
    doc["hex"] = {**doc["hex"], "mesh": "zoom"}
    with pytest.raises(zoom_roster.RosterRefusal, match="mesh-plan --global-mesh --generate --run --roster"):
        regional_roster.read(parse(tmp_path, doc))
    path = tmp_path / "region.json"
    path.write_text(json.dumps(roster()))
    words = ["mesh-plan", "--global-mesh", "--card", "rtx-pro-6000", "--generate", "--run", "--out-dir",
             str(tmp_path / "zoom"), "--roster", str(path)]
    with pytest.raises(ZoomEnsembleRefusal, match="woof hex regional --roster"):
        zoom_ensemble_door(build_parser("mesh-plan").parse_args(words))
    path.write_text(json.dumps(doc))
    assert zoom_ensemble_door(build_parser("mesh-plan").parse_args(words)).roster["roster"] == "quick-hex-8"
    with pytest.raises(zoom_roster.RosterRefusal, match="hex.mesh is 'cube'"):
        zoom_roster.check(roster(hex={**doc["hex"], "mesh": "cube"}))


@pytest.mark.parametrize("words, said", [
    (("--point=36,-97",), "--point"), (("--source", "hrrr"), "--source"), (("--members", "1-3"), "--members"),
    (("--hours", "6"), "--hours"), (("--boundary-source", "gfs"), "--boundary-source"), (("--sppt",), "--sppt"),
])
def test_words_the_roster_names_are_refused_beside_it(tmp_path, words, said):
    args = parse(tmp_path, None, *words)
    with pytest.raises(zoom_roster.RosterRefusal, match=said):
        regional_roster.apply_to_arguments(regional_roster.read(args), args)


def test_the_rosters_words_without_a_roster_are_refused_not_ignored(tmp_path):
    words = ["--point=36,-97", "--cycle", CYCLE, "--source", "hrrr", "--work-dir", str(tmp_path)]
    with pytest.raises(regional_door.RegionalRefusal, match="--cards, --lattice belongs to a member roster"):
        regional_door.run_regional(re_.regional_parser().parse_args([*words, "--cards", "2", "--lattice", "e.toml"]))


# ------------------------------------------------------------------------------------------------------------ the rows
def test_every_start_kind_is_a_row_over_one_path(tmp_path):
    _, members = plan(tmp_path, None, "--cards", "8")
    assert list(members) == ["m5", "m6", "m7", "m8", "m9"]          # the regional rows are woof's
    assert not any(m.get("refused") for m in members.values())
    words = {key: {name: word(m["argv"], "--" + name) for name in ("source", "cycle", "lead-hours", "member",
                                                                   "boundary-source", "boundary-cycle", "hours")}
             for key, m in members.items()}
    base = {"lead-hours": None, "member": None, "boundary-source": "gfs", "boundary-cycle": GFS, "hours": "18"}
    assert words["m5"] == {**base, "source": "hrrr", "cycle": CYCLE}
    assert words["m6"] == {**base, "source": "rrfs", "cycle": CYCLE}
    assert words["m7"] == {**base, "source": "hrrr", "cycle": CYCLE, "boundary-source": "ifs"}
    assert words["m8"] == {**base, "source": "hrrr", "cycle": "2026-12-10T15", "lead-hours": "6"}
    assert words["m9"] == {**base, "source": "rrfs-ens", "cycle": "2026-12-10T18", "lead-hours": "3", "member": "1"}
    assert all(m["valid_time"] == "2026-12-10_21:00:00" for m in members.values())
    assert all("--samehost-devices" not in " ".join(m["argv"]) for m in members.values())   # the queue places them
    assert [m["member_index"] for m in members.values()] == [2, 3, 4, 5, 6]
    assert all(m["roster_stochastic"]["sppt"] is False and m["roster_stochastic"]["skeb"] is False
               for m in members.values())


def test_companion_condensate_goes_to_the_refs_rows_alone(tmp_path):
    _, members = plan(tmp_path, None, "--start-condensate", "companion")
    assert not any(m.get("refused") for m in members.values())
    assert [key for key, m in members.items() if word(m["argv"], "--start-condensate") == "companion"] == ["m9"]


def test_a_global_ensembles_members_give_the_region_their_boundaries(tmp_path):
    doc = roster()
    doc["rows"] = [{"id": f"g{n}", "engine": "hex", "stochastic": None,
                    "start": {"source": "hrrr-gefs", "cycle": CYCLE, "member": n, "boundaryCycle": GFS}} for n in (3, 7)]
    _, members = plan(tmp_path, doc)
    for key, number in (("g3", "3"), ("g7", "7")):
        argv = members[key]["argv"]
        assert (word(argv, "--source"), word(argv, "--boundary-source"), word(argv, "--boundary-member"),
                word(argv, "--member")) == ("hrrr", "gefs", number, None)
        assert "--shared-edges" not in argv         # two members of GEFS are two boundary runs
    ge.validate_member_bindings([{"provenance": m["provenance"], "stochastic": m["roster_stochastic"]}
                                 for m in members.values()])


def test_an_older_start_runs_longer_and_keeps_history_from_the_rosters_cycle(tmp_path):
    doc = roster()
    doc["rows"] = [doc["rows"][2], {"id": "m8", "engine": "hex", "stochastic": None, "hours": 24,
                                    "start": {"source": "hrrr-gfs", "cycle": "2026-12-10T15", "boundaryCycle": GFS}}]
    _, members = plan(tmp_path, doc)
    m8 = members["m8"]
    assert not m8.get("refused")                    # another length than the first member's is no other mesh
    assert (word(m8["argv"], "--cycle"), word(m8["argv"], "--hours"), m8["history_from_minutes"]) == (
        "2026-12-10T15", "24", 360)
    assert "--shared-edges" not in m8["argv"]       # its boundaries begin six hours earlier


@pytest.mark.parametrize("row, said", [
    ({"start": "centre", "perturbation": {"kind": "lower-boundary", "sstOffsetK": 1.0}}, "hrrr-gefs with member N"),
    ({"start": {"source": "refs-gfs", "cycle": "2026-12-10T18", "leadHours": 3, "member": "r9",
                "boundaryCycle": GFS}}, "r9"),
    ({"start": {"source": "rrfs-gfs", "cycle": "2026-12-10T20", "leadHours": 1, "boundaryCycle": GFS}}, "20"),
])
def test_a_row_a_region_cannot_run_is_refused_by_name_and_the_rest_are_planned(tmp_path, row, said):
    doc = roster()
    doc["rows"] = [doc["rows"][2], {"id": "x", "engine": "hex", "stochastic": None, **row}]
    _, members = plan(tmp_path, doc)
    assert not members["m5"].get("refused") and said in members["x"]["refused"]


def test_a_members_start_reads_the_sites_refs_words_and_its_own(tmp_path):
    table = {row["id"]: row for row in load_table()["sources"]}
    # The breakage: the site writes a REFS member as "r1", the door read it with int(), and the whole roster stopped on
    # a ValueError.
    assert [zoom_roster.member_number(text, table["rrfs-ens"], "x") for text in ("r1", "m001", "1", 1)] == [1] * 4
    assert zoom_roster.member_number("gep07", table["gefs"], "x") == 7
    doc = roster()
    doc["hex"] = {**doc["hex"], "mesh": "zoom"}
    planned = {m["key"]: m for m in zoom_roster.plan_rows(zoom_roster.check(doc), load_table())}
    assert planned["m9"]["member"] == 1 and planned["m9"]["word"] == "--member"


def test_a_start_at_an_earlier_runs_lead_passes_a_gpuwm_that_does_not_know_the_word(tmp_path, monkeypatch):
    # gpuwm 3.0.16's validator: "rows[5].start.leadHours: is not a ... key"; the whole roster was refused.
    class Shared:
        @staticmethod
        def validate(doc):
            for number, row in enumerate(doc["rows"]):
                if isinstance(row["start"], dict) and "leadHours" in row["start"]:
                    raise ValueError(f"roster rows[{number}].start.leadHours: is not a rows key")
            assert "mask" not in doc["lattice"]
    monkeypatch.setattr(zoom_roster, "_shared", lambda: Shared)
    path = tmp_path / "r.json"
    path.write_text(json.dumps(roster(lattice={"kind": "regional-domain", "mask": "none"})))
    doc = zoom_roster.load(path)
    assert doc["rows"][5]["start"]["leadHours"] == 6        # checked as a copy, read whole
    doc["rows"][1]["start"] = {"initialSource": "rrfs-gfs", "cycle": "2026-12-10T18", "leadHours": 3}
    path.write_text(json.dumps(doc))
    assert len(zoom_roster.hex_rows(zoom_roster.load(path))) == 5       # the regional engine checks its own rows


# ------------------------------------------------------------------------------------------------ one start, two series
def test_a_split_hrrr_start_reads_the_two_hours_its_decoder_takes():
    # The breakage: `regional --source hrrr --boundary-source gfs` asked for the start hour alone and stopped after its
    # mesh: "the decoder series requires at least two contiguous hours".
    def hours(row, lead=0, **extra):
        value = {"split_boundary": True, "source": {"id": row, "intermediate_row": row}, "lead_hours": lead,
                 "hours": 18, "boundary_interval_hours": 1, "boundary_source": {"id": "gfs", "intermediate_row": None},
                 "boundary_cycle": GFS, "boundary_lead_hours": 9, "paths": {"met": "met", "lbc_met": "lbc", "grib": "g"},
                 **extra}
        return [regional_door._series_hours(series) for series in regional_door._met_series(value)]
    assert hours("hrrr") == [(0, 1), (9, 27)]
    assert hours("hrrr", 6) == [(6, 7), (9, 27)]
    assert hours("rrfs") == [(0, 0), (9, 27)]               # a packaged row's door writes one hour
    assert hours("rrfs", shared_edges=True) == [(0, 0)]     # another member makes the boundaries


def test_a_member_that_shares_boundaries_reads_its_start_hour_alone(tmp_path, monkeypatch):
    # The breakage (first real preparation of this roster): the stage ran the whole run's series in place of the start's,
    # so an RRFS member downloaded and decoded nineteen hours for the one it starts from.
    _, members = plan(tmp_path)
    asked = {}
    monkeypatch.setattr(regional_door, "_generated", lambda value: {"cull": {"grid": "g.nc"}, "_path": "p"})
    for key in ("m6", "m8", "m9"):
        args = re_._parse_member(re_.regional_parser(), members[key]["argv"])
        value = regional_door.plan(args)
        monkeypatch.setattr(regional_door, "_cli", lambda argv, status, key=key: asked.update({key: argv}) or 0)
        regional_door._stage_intermediate(args, value, _Status())
    assert {key: argv[argv.index("--hours") + 1] for key, argv in asked.items()} == {"m6": "0-0", "m8": "6-7", "m9": "3-3"}


def test_a_row_may_name_a_limited_area_source_alone(tmp_path):
    doc = roster()
    doc["rows"] = [{"id": "h1", "engine": "hex", "stochastic": None, "start": {"source": "hrrr", "cycle": CYCLE}},
                   {"id": "h2", "engine": "hex", "start": {"source": "hrrr", "cycle": CYCLE},
                    "stochastic": {"sppt": True, "seed": 2}}]
    _, members = plan(tmp_path, doc)
    assert not any(m.get("refused") for m in members.values())
    assert {key: (m["row"], m["boundary_source"], word(m["argv"], "--source")) for key, m in members.items()} == {
        "h1": ("hrrr", None, "hrrr"), "h2": ("hrrr", None, "hrrr")}
    doc["hex"]["mesh"] = "zoom"
    assert all("limited area" in m["refused"] for m in zoom_roster.plan_rows(doc, load_table()))


# ------------------------------------------------------------------------------------------------ boundaries made once
def test_the_members_on_one_boundary_run_read_one_series(tmp_path):
    _, members = plan(tmp_path)
    assert {key: m.get("edges_from") for key, m in members.items()} == {
        "m5": None, "m6": "m5", "m7": None, "m8": "m5", "m9": "m5"}
    assert [key for key, m in members.items() if "--shared-edges" in m["argv"]] == ["m6", "m8", "m9"]


class _Status:
    def __getattr__(self, name):
        return lambda *a, **k: None


def shared_mesh(run):
    shared = run / "mesh"
    shared.mkdir(parents=True)
    (shared / "mesh-rows.json").write_text("{}")
    (shared / "r.grid.nc").write_text("")
    (shared / "r.lbc").mkdir()
    (shared / "r.point-generate.json").write_text(json.dumps({"cull": {
        "lbc_dir": str(shared / "r.lbc"), "row": "r", "grid": str(shared / "r.grid.nc"),
        "static": str(shared / "r.static.nc")}}))


def prepare(tmp_path, monkeypatch, lose=()):
    """The preparation of the five members with a stand-in regional door: what each ran, and the order they were
    handed to the forecasts."""
    args, _ = plan(tmp_path)
    planned = re_.plan_members(args)
    run = Path(planned["run"])
    shared_mesh(run)
    ran, handed = [], []

    def door(argv, log, env):
        work = Path(word(argv, "--work-dir"))
        skipped = [argv[i + 1] for i, item in enumerate(argv) if item == "--skip"]
        ran.append((work.name, "lbc" not in skipped, "--shared-edges" in argv))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("")
        if work.name in lose and sum(1 for name, *_ in ran if name == work.name) == 1:
            log.write_text("woof hex: the source posted nothing\n")
            return 2
        (work / "init").mkdir(parents=True, exist_ok=True)
        (work / "init" / "init.nc").write_text("start")
        if "lbc" not in skipped:
            folder = Path(json.loads((work / "mesh" / "r.point-generate.json").read_text())["cull"]["lbc_dir"])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "lbc-door-receipt.json").write_text("{}")
        return 0
    monkeypatch.setattr(ge, "_cli", door)
    monkeypatch.setattr(re_, "prep_jobs", lambda *a, **k: 1)
    record = re_.Record(run, planned, args)
    # The breakage: a member still to run was called "missing" in the record a reader watches.
    assert {m["outcome"] for m in record.data["members"]} == {"preparing"}
    re_._stage_prep(args, planned, record, list(re_.PREP_STAGES), _Status(), {}, ready=lambda r: handed.append(r["key"]))
    return ran, handed, record, run


def test_a_member_that_shares_boundaries_starts_when_its_maker_has_them(tmp_path, monkeypatch):
    ran, handed, record, run = prepare(tmp_path, monkeypatch)
    assert ran[0] == ("m5", True, False)                                    # the maker first
    assert sorted(ran[1:]) == [("m6", False, True), ("m7", True, False), ("m8", False, True), ("m9", False, True)]
    assert sorted(handed) == ["m5", "m6", "m7", "m8", "m9"] and not record.data["missing"]
    assert {m["outcome"] for m in record.data["members"]} == {"prepared"}
    made = str(run / "members" / "m5" / "mesh" / "r.lbc")
    assert {m["key"]: m["lbc_dir"] for m in record.data["members"]} == {
        "m5": made, "m6": made, "m7": str(run / "members" / "m7" / "mesh" / "r.lbc"), "m8": made, "m9": made}


def test_every_members_downloads_start_beside_the_shared_mesh(tmp_path, monkeypatch):
    # The wait this removes: the first member's download started only when the shared mesh was finished.
    from woof.hex import card_fit

    args, _ = plan(tmp_path)
    planned = re_.plan_members(args)
    started, ended = [], []

    class Stage:
        def __init__(self, argv, name):
            self.words = argv[argv.index("woof.hex.regional_door") + 1:]
            started.append((name, self.words))

        def finish(self):
            ended.append(self.words)
            return {"returncode": 0, "wall_seconds": 1, "cpu_seconds": 1, "average_cpu_cores": 1, "log": "l"}

        cancel = finish
    monkeypatch.setattr(card_fit, "start_stage", lambda argv, *, name, directory, env=None: Stage(list(argv), name))
    monkeypatch.setattr(regional_door, "_PREFETCHES", {})
    assert re_._start_downloads(planned, _Status()) == ["m5", "m6", "m7", "m8", "m9"]
    asked = [(words[0], words[1] if words[0] == "--prefetch-source" else Path(words[1]).parent.name)
             for _, words in started]
    assert asked == [("--prefetch-source", "hrrr"), ("--decode-table-source", "m5"), ("--prefetch-source", "rrfs"),
                     ("--prefetch-source", "hrrr"), ("--decode-table-source", "m7"), ("--prefetch-source", "hrrr"),
                     ("--prefetch-source", "rrfs-ens")]         # GFS once for four members, IFS once
    hrrr = started[5][1]        # m8: the start hour and the one its decoder needs after it
    assert hrrr[3] == "2026-12-10T15" and hrrr[6:8] == ["6", "7"]
    assert {"--member=1", "--lead-hours=3"} <= set(started[6][1])
    members = {m["key"]: m for m in planned["members"]}
    re_._join_downloads(members["m5"], _Status())
    assert len(ended) == 2 and len(regional_door._PREFETCHES) == 5
    re_._stop_downloads(planned)                                # a run that leaves early ends what it started
    assert len(ended) == 7 and not regional_door._PREFETCHES


def test_when_the_maker_is_lost_the_next_member_makes_the_boundaries(tmp_path, monkeypatch):
    ran, handed, record, _ = prepare(tmp_path, monkeypatch, lose=("m5",))
    assert [m["key"] for m in record.data["missing"]] == ["m5"]
    assert ("m6", True, False) in ran                                       # run again, whole, in the maker's place
    assert sorted(handed) == ["m6", "m7", "m8", "m9"]


# ---------------------------------------------------------------------------------- a region at the edge of HRRR's map
def test_the_box_round_a_region_decides_not_the_circle():
    from woof.hex.hrrr_intermediate import SOURCE_ROWS, cap_coverage_refusal

    rows = {row["id"]: row for row in load_table()["sources"]}
    # The breakage: at this centre the circle fits HRRR's map and the box its files are drawn on does not, so every HRRR
    # member was refused after the mesh and the download.
    edge = (46.79, -92.10)                      # Duluth
    assert cap_coverage_refusal(SOURCE_ROWS["hrrr"], edge, 615.0) is None
    for name in ("hrrr", "rrfs", "rrfs-ens"):
        assert not regional_roster.inside_covers(rows[name], edge, 615.0)
        assert regional_roster.inside_covers(rows[name], (36.0, -97.0), 615.0)
    assert regional_roster.inside_covers(rows["gfs"], edge, 615.0)


def test_one_region_whose_box_leaves_the_map_is_refused_at_its_plan(tmp_path):
    words = ["--point=46.79,-92.10", "--radius-km", "400", "--fine-dx-m", "3000", "--background-km", "96", "--cycle", CYCLE,
             "--hours", "6", "--source", "hrrr", "--work-dir", str(tmp_path), "--forecast-arg=--physics-suite=hrrrv5"]
    with pytest.raises(regional_door.RegionalRefusal, match="--source hrrr-gfs"):
        regional_door.plan(re_.regional_parser().parse_args(words))
    words[0] = "--point=33.75,-84.39"           # Atlanta: it fits
    assert regional_door.plan(re_.regional_parser().parse_args(words))["source"]["id"] == "hrrr"


def edge_roster():
    """The same rows over Houston: a 400 km region there reaches past HRRR's, RRFS's and REFS's maps."""
    doc = roster(place={"lat": 29.76, "lon": -95.37})
    doc["rows"][6]["start"].update(cycle="2026-12-10T18", leadHours=3)
    return doc


def test_a_region_past_the_inside_map_starts_from_the_outside_run_with_the_inside_blended_over_it(tmp_path):
    args = parse(tmp_path, edge_roster())
    regional_roster.apply_to_arguments(regional_roster.read(args), args)
    planned = re_.plan_members(args)
    members = {m["key"]: m for m in planned["members"]}
    assert not any(m.get("refused") for m in members.values())          # before: every one of them
    for key, row in (("m5", "gfs"), ("m6", "gfs"), ("m7", "ifs"), ("m8", "gfs"), ("m9", "gfs")):
        argv = members[key]["argv"]
        assert (word(argv, "--source"), word(argv, "--cycle"), word(argv, "--lead-hours")) == (row, GFS, "9")
        assert word(argv, "--member") is None and word(argv, "--boundary-source") is None
        assert members[key]["valid_time"] == "2026-12-10_21:00:00" == members[key]["plan"]["start_time"]
    assert {key: (m["blended"]["source"], m["blended"]["cycle"], m["blended"]["lead_hours"], m["blended"]["member"])
            for key, m in members.items()} == {
        "m5": ("hrrr-gfs", CYCLE, 0, None), "m6": ("rrfs-gfs", CYCLE, 0, None), "m7": ("hrrr-ifs", CYCLE, 0, None),
        "m8": ("hrrr-gfs", "2026-12-10T15", 6, None), "m9": ("refs-gfs", "2026-12-10T18", 3, 1)}
    # One preparation per outside run, read by every member on it.
    assert [(Path(m["work_dir"]).name, m["door"]["row"]) for m in planned["outsides"]] == [
        ("outside-1", "gfs"), ("outside-2", "ifs")]
    assert {key: Path(m["edges_from"]).name for key, m in members.items()} == {
        "m5": "outside-1", "m6": "outside-1", "m7": "outside-2", "m8": "outside-1", "m9": "outside-1"}
    # The inside files come down beside the mesh, into the folder the blend looks in.
    series = re_._series(members["m8"])
    assert len(series) == 1 and regional_door._series_hours(series[0]) == (6, 7)
    assert series[0]["paths"]["met"].replace("\\", "/").endswith("members/m8/init/blend/inside")


@pytest.mark.parametrize("lost", [(), ("outside-2",)])
def test_the_blended_members_wait_for_their_outside_run_and_are_lost_with_it(tmp_path, monkeypatch, lost):
    args = parse(tmp_path, edge_roster())
    regional_roster.apply_to_arguments(regional_roster.read(args), args)
    planned = re_.plan_members(args)
    run = Path(planned["run"])
    shared_mesh(run)
    ran, handed = [], []

    def door(argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("")
        if argv[0] == "init-source":
            outside = Path(argv[argv.index("--outside-init") + 1])
            assert outside.is_file()                        # never before the outside start exists
            out = Path(argv[argv.index("--out-dir") + 1])
            ran.append((out.parents[1].name, argv[argv.index("--source") + 1], outside.parents[1].name,
                        argv[argv.index("--member") + 1] if "--member" in argv else None))
            out.mkdir(parents=True, exist_ok=True)
            (out / "init.nc").write_text("blended")
            (out / "init.nc.provenance.json").write_text("{}")
            return 0
        work = Path(word(argv, "--work-dir"))
        if work.name in lost:
            log.write_text("woof hex: IFS posted nothing\n")
            return 2
        (work / "init").mkdir(parents=True)
        (work / "init" / "init.nc").write_text("outside")
        folder = Path(json.loads((work / "mesh" / "r.point-generate.json").read_text())["cull"]["lbc_dir"])
        folder.mkdir(parents=True)
        (folder / "lbc-door-receipt.json").write_text("{}")
        return 0
    monkeypatch.setattr(ge, "_cli", door)
    monkeypatch.setattr(regional_door, "_sync_mesh_rows_to_init", lambda *a, **k: {})
    monkeypatch.setattr(re_, "prep_jobs", lambda *a, **k: 1)     # one at a time: the outside runs are first in line
    record = re_.Record(run, planned, args)
    re_._stage_prep(args, planned, record, list(re_.PREP_STAGES), _Status(), {}, ready=lambda r: handed.append(r["key"]))
    whole = [("m5", "hrrr-gfs", "outside-1", None), ("m6", "rrfs-gfs", "outside-1", None),
             ("m7", "hrrr-ifs", "outside-2", None), ("m8", "hrrr-gfs", "outside-1", None),
             ("m9", "refs-gfs", "outside-1", "1")]
    assert sorted(ran) == [row for row in whole if row[2] not in lost]
    assert sorted(handed) == [row[0] for row in whole if row[2] not in lost]
    assert {m["key"]: "IFS posted nothing" in m["reason"] for m in record.data["missing"]} == (
        {"m7": True} if lost else {})
    assert {m["key"] for m in record.data["members"] if m["outcome"] == "missing"} == ({"m7"} if lost else set())
    for row in whole:
        if row[2] not in lost:
            folder = run / "members" / row[0] / "init"
            assert (folder / "init.nc").read_text() == "blended" and (folder / "init.nc.provenance.json").is_file()
            assert record.member(row[0])["lbc_dir"] == str(run / "outsides" / row[2] / "mesh" / "r.lbc")


# --------------------------------------------------------------------------------------------------------- the whole run
def test_a_region_roster_runs_whole_and_files_its_members_as_the_regional_engine_does(tmp_path, monkeypatch):
    doc = roster()
    doc["rows"][6]["start"]["member"] = "r9"        # one row this engine refuses: the others run
    args = parse(tmp_path, doc, "--cards", "2", "--no-products")
    with pytest.raises(ge.EnsembleDoorError, match="outside CUDA_VISIBLE_DEVICES='0'"):
        re_.run_regional_ensemble(parse(tmp_path, doc, "--cards", "2"))     # before any mesh or download
    assert not (tmp_path / "run").exists()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    from woof.hex import member_pool

    class Beside:
        made = None

        def __init__(self, run, roster_doc, members, *, grid, lattice, env, card):
            self.run, self.members, self.process, self.log = run, members, None, "log"
            self.words = (str(grid), lattice, card)
            Beside.made = self

        def start(self):
            self.process = object()
            assert [m["member_index"] for m in self.members] == [2, 3, 4, 5]
            assert all(m["start_time"] == "2026-12-10_21:00:00" and m["init"].endswith("init.nc") for m in self.members)

        def finish(self, lost):
            self.lost = list(lost)
            for member in self.members:
                (Path(self.run) / "members" / member["key"] / "pool").mkdir(parents=True)
                (Path(self.run) / "members" / member["key"] / "pool" / "pool.json").write_text("{}")
            return {m["key"]: {"frames": 19, **({"error": "no hour"} if m["key"] == "m7" else {})} for m in self.members}

        def stop(self):
            self.stopped = True
    monkeypatch.setattr(member_pool, "PoolBeside", Beside)
    monkeypatch.setattr(member_pool, "lattice_for", lambda doc_, path, needed: "the grid" if needed else None)
    monkeypatch.setattr(re_, "_stage_mesh", lambda *a: {"returncode": 0})

    def ahead(args_, planned, record, prep, status, env, live=None):
        value = {"paths": {"grid": "grid.nc"}}
        with re_._pool_beside(args_, record, value, re_._ensemble_args(args_), env) as pool:
            for member in record.alive():
                member.update(outcome="ran", forecast=str(tmp_path / member["key"]))
            forecast = {"seconds": 1.0, **pool.close()}
        return {"seconds": 1.0, "prepared_ahead": True}, forecast
    monkeypatch.setattr(re_, "_stage_prep_ahead", ahead)
    assert re_.run_regional_ensemble(args) == 0
    run = tmp_path / "run"
    ensemble = json.loads((run / "ensemble.json").read_text())
    assert ensemble["roster"]["hex_rows"] == ["m5", "m6", "m7", "m8", "m9"]
    assert ensemble["roster"]["other_engines"] == ["m1", "m2"] and ensemble["hours"] == 18
    assert {m["key"]: m["stage"] for m in ensemble["missing"]} == {"m9": "plan", "m7": "pool"}
    outcomes = {p.parent.name: json.loads(p.read_text()) for p in run.glob("members/*/roster-member.json")}
    assert {key: row["outcome"] for key, row in outcomes.items()} == {
        "m5": "succeeded", "m6": "succeeded", "m7": "no pool", "m8": "succeeded", "m9": "refused"}
    assert outcomes["m8"]["row"] == "m8" and outcomes["m8"]["label"] == "HRRR 6 h older"
    assert Beside.made.words == ("grid.nc", "the grid", "0") and Beside.made.lost == ["m9"] and Beside.made.stopped
    # The run's own record holds the command as it was given, so it can be given again.
    argv = json.loads((run / "regional-ensemble-receipt.json").read_text())["invocations"][0]["argv"]
    assert any(item.startswith("--roster=") for item in argv) and not any(item.startswith("--point") for item in argv)
