"""``--boundary-member``: a region's edges from another member than its start (experimental, off by default).

THE BREAKAGE THESE GUARD (7 Dec 2026): one ``--member`` fed both the start row and the boundary row
(``regional_door.member_rows``), so a REFS member start could not take its edges from a member of a global ensemble
(GEFS, IFS ENS, AIFS ENS) or from another REFS member, and a GEFS start could not take another GEFS member's edges:
``--source gefs --member 0 --boundary-source gefs`` read gec00 for both. With the option off every plan is the one the
integration tip writes, key for key.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex import regional_door as door
from woof.hex.cli import build_parser


def _regional(tmp_path, source, cycle, *extra, point="50.0,10.0"):
    return door.plan(build_parser().parse_args([
        "regional", "--point", point, "--cycle", cycle, "--source", source, "--lead-hours", "0",
        "--hours", "6", "--fine-dx-m", "30000", "--radius-km", "600", "--background-km", "120",
        "--work-dir", str(tmp_path / "run"), *extra]))


def _table_argvs(value, monkeypatch):
    """The init-source argv of every table hour of each series the region reads (start, then boundaries)."""
    seen: list[list[str]] = []

    class Done:
        returncode = 0

    def run(argv, **_kw):
        seen.append(list(argv))
        out = Path(argv[argv.index("--out-dir") + 1])
        (out / f"MET:{len(seen)}").write_bytes(b"")
        return Done()

    monkeypatch.setattr(door.subprocess, "run", run)
    series = []
    for view in door._met_series(value):
        seen.clear()
        door._stage_intermediate_from_table(type("A", (), {"workers": 1})(), view, type("S", (), {"note": print}))
        series.append([argv[argv.index("--member") + 1] if "--member" in argv else None for argv in seen])
    return series


def test_a_gefs_start_takes_another_gefs_members_edges(tmp_path, monkeypatch):
    value = _regional(tmp_path, "gefs", "2026-11-11T12", "--member", "0", "--boundary-source", "gefs",
                      "--boundary-member", "3")
    assert value["member"] == 0 and value["boundary_member"] == 3 and value["split_boundary"]
    assert value["paths"]["lbc_met"].endswith("lbc-met")
    start, edges = _table_argvs(value, monkeypatch)
    assert start == ["0"] and edges and set(edges) == {"3"}


@pytest.mark.parametrize("row,token,number", [("gefs", "3", 3), ("ifs-ens", "3", 3), ("aifs-ens", "m3", 3),
                                              ("gefs", "0", 0)])
def test_a_deterministic_start_takes_an_ensemble_members_edges(tmp_path, monkeypatch, row, token, number):
    value = _regional(tmp_path / row, "gfs", "2026-12-07T00", "--boundary-source", row, "--boundary-member", token)
    assert value["member"] is None and value["member_rows"] == [row] and value["boundary_member"] == number
    start, edges = _table_argvs(value, monkeypatch)
    assert start == [None] and edges and set(edges) == {str(number)}


def test_one_member_still_feeds_both_rows_when_no_boundary_member_is_given(tmp_path, monkeypatch):
    """The default is the start's member: what one --member did before the option existed."""
    value = _regional(tmp_path, "gfs", "2026-12-07T00", "--boundary-source", "gefs", "--member", "4")
    assert value["member"] == 4 and "boundary_member" not in value
    assert _table_argvs(value, monkeypatch)[1] and set(_table_argvs(value, monkeypatch)[1]) == {"4"}


def test_a_receipt_beside_the_intermediate_is_not_a_second_one(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (a 3 km region from a generated forecast, 19 Dec 2026): a generated row's export writes
    MET:<time>.receipt.json beside its file, both were counted, and the region stopped at its first hour."""
    value = _regional(tmp_path, "gfs", "2026-12-07T00")

    class Done:
        returncode = 0

    def run(argv, **_kw):
        out = Path(argv[argv.index("--out-dir") + 1])
        (out / f"MET:{out.name}").write_bytes(b"")
        (out / f"MET:{out.name}.receipt.json").write_text("{}")
        return Done()

    monkeypatch.setattr(door.subprocess, "run", run)
    result = door._stage_intermediate_from_table(type("A", (), {"workers": 1})(), value,
                                                 type("S", (), {"note": print}))
    assert result["returncode"] == 0 and result["files"] >= 2
    met = Path(value["paths"]["met"])
    assert all((met / f"MET:f{lead:03d}").is_symlink() for lead in (0, 6))
    assert not list(met.glob("MET:*.receipt.json"))


@pytest.mark.parametrize("extra", [("--source", "gfs", "--boundary-source", "gefs", "--member", "4"),
                                   ("--source", "gefs", "--member", "3", "--boundary-cycle", "2026-12-06T18"),
                                   ("--source", "gefs", "--member", "3", "--boundary-source", "ifs-ens")])
def test_off_a_split_member_plan_is_the_tips_key_for_key(tmp_path, extra):
    """Split member series the tip already planned (another row, another cycle) gain no key without the option: the
    plan, the receipt and the ensemble record are the tip's bytes (check-hex-boundary-mix, 7 Dec 2026)."""
    value = door.plan(build_parser().parse_args([
        "regional", "--point", "41.5,-75.0", "--cycle", "2026-12-07T00", "--hours", "6", "--fine-dx-m", "3000",
        "--radius-km", "220", "--background-km", "96", "--work-dir", str(tmp_path / "run"), *extra]))
    assert value["split_boundary"] and value["member"] is not None and "boundary_member" not in value


def test_the_record_names_the_start_member_on_ensemble_edges_without_the_option():
    from woof.hex import regional_ensemble as re_

    split = {"member": 3, "member_rows": ["rrfs-ens", "gefs"], "boundary_source": {"id": "gefs"},
             "split_boundary": True}
    assert re_._edges_member({"plan": split}) == 3
    assert re_._edges_member({"plan": dict(split, member_rows=["rrfs-ens"], boundary_source={"id": "rrfs"})}) is None
    assert re_._edges_member({"plan": dict(split, boundary_member=5)}) == 5


def test_off_the_plan_is_the_tips_key_for_key(tmp_path):
    """No --boundary-member: an unsplit member region and a deterministic one plan exactly as before (no new key)."""
    same = _regional(tmp_path / "a", "gefs", "2026-11-11T12", "--member", "0")
    assert "boundary_member" not in same and not same["split_boundary"]
    given = _regional(tmp_path / "b", "gefs", "2026-11-11T12", "--member", "0", "--boundary-member", "0")
    assert "boundary_member" not in given and not given["split_boundary"]
    plain = _regional(tmp_path / "c", "gfs", "2026-12-07T00")
    assert "boundary_member" not in plain and not plain["split_boundary"]
    assert json.dumps(same, sort_keys=True).replace(str(tmp_path / "a"), "X") == \
        json.dumps(given, sort_keys=True).replace(str(tmp_path / "b"), "X")


def test_a_boundary_member_is_refused_before_the_mesh_when_it_would_be_ignored_or_does_not_exist(tmp_path):
    with pytest.raises(door.RegionalRefusal, match="--boundary-member 3: gfs boundaries declare no members"):
        _regional(tmp_path, "gefs", "2026-11-11T12", "--member", "0", "--boundary-source", "gfs",
                  "--boundary-member", "3")
    with pytest.raises(door.RegionalRefusal, match=r"^--boundary-member '31' is not a member of gefs \(published: "
                                                   r"gep01\.\.gep30, control gec00\)$"):
        _regional(tmp_path, "gfs", "2026-11-11T12", "--boundary-source", "gefs", "--boundary-member", "31")
    with pytest.raises(door.RegionalRefusal, match=r"^--boundary-member 'pf51' is not a member of ifs-ens"):
        _regional(tmp_path, "gfs", "2026-11-11T12", "--boundary-source", "ifs-ens", "--boundary-member", "pf51")
    # The publisher's own tag reads as its number (gep07 = member 7 of gefs).
    assert _regional(tmp_path, "gfs", "2026-12-07T00", "--boundary-source", "gefs",
                     "--boundary-member", "gep07")["boundary_member"] == 7


def test_the_boundary_member_is_in_the_receipt(tmp_path, monkeypatch):
    value = _regional(tmp_path, "gfs", "2026-12-07T00", "--boundary-source", "gefs", "--boundary-member", "3")
    monkeypatch.setattr(door, "plan", lambda _args: value)
    args = build_parser().parse_args([
        "regional", "--point", "50.0,10.0", "--cycle", "2026-12-07T00", "--source", "gfs",
        "--work-dir", str(tmp_path / "run"), "--stage", "mesh", "--skip", "mesh"])
    door.run_regional(args)
    receipt = json.loads((tmp_path / "run" / "regional-receipt.json").read_text())
    assert receipt["boundary_member"] == 3 and receipt["boundary_source"] == "gefs"


def test_an_ensemble_pairs_its_members_with_boundary_members():
    """One member for all, one per member in --members order (a lagged copy takes its member's), else refused."""
    from woof.hex.init_sources import load_table, resolve_source
    from woof.hex.member_spec import parse_member_spec, with_lags

    table = load_table()
    gefs, ifs = resolve_source(table, "gefs"), resolve_source(table, "ifs-ens")
    members = with_lags(parse_member_spec("1-3", gefs, table), [0, 6])
    assert door.ensemble_boundary_members(members, None, ifs) == {m.key: None for m in members}
    one = door.ensemble_boundary_members(members, "7", ifs)
    assert set(one.values()) == {"7"} and len(one) == 6
    each = door.ensemble_boundary_members(members, "11,12,13", ifs)
    assert each == {"gep01": "11", "gep02": "12", "gep03": "13",
                    "gep01-l06": "11", "gep02-l06": "12", "gep03-l06": "13"}
    with pytest.raises(door.RegionalRefusal, match="names 2 members of ifs-ens for 3 start members"):
        door.ensemble_boundary_members(members, "11,12", ifs)
    with pytest.raises(door.RegionalRefusal, match=r"^--boundary-member '51': '51' is not a member of ifs-ens "
                                                   r"\(published: 1\.\.50, no control\)$"):
        door.ensemble_boundary_members(members, "51", ifs)
    with pytest.raises(door.RegionalRefusal, match="gfs boundaries declare no members"):
        door.ensemble_boundary_members(members, "3", resolve_source(table, "gfs"))


@pytest.fixture
def engine_ok(monkeypatch):
    """The installed engine counts as 3.0.13 (the REFS member compose's minimum) for planning."""
    import woof
    monkeypatch.setattr(woof, "__version__", "3.0.13", raising=False)


def _refs(tmp_path, *extra):
    """The real case's region (3 km, 220 km at 41.5N 75.0W) from REFS m003 of 2026-12-07 00Z, 6 h."""
    return door.plan(build_parser().parse_args([
        "regional", "--point", "41.5,-75.0", "--cycle", "2026-12-07T00", "--source", "rrfs-ens", "--member", "m003",
        "--hours", "6", "--fine-dx-m", "3000", "--radius-km", "220", "--background-km", "96",
        "--work-dir", str(tmp_path / "run"), *extra]))


@pytest.mark.parametrize("row,token,number", [("gefs", "3", 3), ("gefs", "gep03", 3), ("ifs-ens", "3", 3),
                                              ("aifs-ens", "m3", 3), ("gefs", "0", 0)])
def test_a_refs_start_takes_a_global_ensemble_members_edges(tmp_path, monkeypatch, engine_ok, row, token, number):
    value = _refs(tmp_path / row, "--boundary-source", row, "--boundary-member", token)
    assert value["member"] == 3 and value["boundary_member"] == number and value["split_boundary"]
    assert value["member_rows"] == ["rrfs-ens", row] and value["boundary_source"]["id"] == row
    start, edges = door._met_series(value)
    assert door._series_words(start) == ["--member", "3"] and start["member"] == 3 and edges["member"] == number
    seen = []

    class Done:
        returncode = 0

    def run(argv, **_kw):
        seen.append(list(argv))
        (Path(argv[argv.index("--out-dir") + 1]) / f"MET:{len(seen)}").write_bytes(b"")
        return Done()

    monkeypatch.setattr(door.subprocess, "run", run)
    door._stage_intermediate_from_table(type("A", (), {"workers": 1})(), edges, type("S", (), {"note": print}))
    assert seen and {argv[argv.index("--member") + 1] for argv in seen} == {str(number)}
    assert {argv[argv.index("--source") + 1] for argv in seen} == {row}


def test_a_refs_start_takes_another_refs_members_edges(tmp_path, engine_ok):
    value = _refs(tmp_path, "--boundary-member", "m001")
    assert value["boundary_source"]["id"] == "rrfs-ens" and value["split_boundary"] and value["boundary_member"] == 1
    start, edges = door._met_series(value)
    assert door._series_words(start) == ["--member", "3"]
    # the edges stay as published: a lent cloud companion is for the state the run starts from
    assert door._series_words(edges) == ["--member", "1", "--start-condensate", "source"]
    assert edges["paths"]["met"].endswith("lbc-met") and edges["paths"]["grib"].endswith("grib/boundaries")
    same = _refs(tmp_path / "same", "--boundary-member", "3")
    assert not same["split_boundary"] and "boundary_member" not in same
    with pytest.raises(door.RegionalRefusal, match=r"^--boundary-member 'm006' is not a member of rrfs-ens "
                                                   r"\(published: m001\.\.m005, no control\)$"):
        _refs(tmp_path / "bad", "--boundary-member", "m006")


def test_a_refs_ensemble_pairs_members_and_extras_with_edges():
    from woof.hex.init_sources import load_table, resolve_source
    from woof.hex.member_spec import parse_member_spec, with_lags

    table = load_table()
    refs, gefs = resolve_source(table, "rrfs-ens", coverage="limited_area"), resolve_source(table, "gefs")
    members = with_lags(parse_member_spec("all,rrfs,hrrr", refs, table), [0, 6])
    assert len(members) == 14
    paired = door.ensemble_boundary_members(members, "1-7", gefs)
    assert paired["m001"] == paired["m001-l06"] == "1" and paired["m005"] == "5"
    assert paired["rrfs"] == paired["rrfs-l06"] == "6" and paired["hrrr"] == paired["hrrr-l06"] == "7"
    with pytest.raises(door.RegionalRefusal, match="names 5 members of gefs for 7 start members"):
        door.ensemble_boundary_members(members, "1-5", gefs)


def _ensemble_args(tmp_path, *words):
    from woof.hex import regional_ensemble as re_
    from woof.hex.cli import _fold_stochastic_switches

    args = re_.regional_parser().parse_args([
        "--point=41.5,-75.0", "--radius-km", "220", "--fine-dx-m", "3000", "--background-km", "96",
        "--cycle", "2026-12-07T00", "--hours", "6", "--forecast-arg=--physics-suite=hrrrv5", "--source", "rrfs-ens",
        "--work-dir", str(tmp_path), *words])
    _fold_stochastic_switches(args)
    return args


def test_the_ensemble_door_gives_each_member_its_boundary_member(tmp_path, engine_ok):
    """--members all,rrfs,hrrr --lagged 0,6 --boundary-source gefs --boundary-member 1-6: m00k (and m00k-l06) take
    gep0k, hrrr (no boundary rule of its own) takes gep06; rrfs keeps its own edges (its row admits no gefs), so it
    is not counted in the pairing.  THE BREAKAGE (2026-12-07): with 1-7 the member
    named for rrfs was dropped without a word, and one per member that takes GEFS edges (1-6) was refused."""
    from woof.hex import regional_ensemble as re_

    args = _ensemble_args(tmp_path, "--members", "all,rrfs,hrrr", "--lagged", "0,6", "--boundary-source", "gefs",
                          "--boundary-member", "1-6")
    _, requests = re_.member_requests(args, tmp_path)
    got = {r["key"]: (r["boundary_source"], r.get("boundary_member")) for r in requests}
    assert got["m001"] == got["m001-l06"] == ("gefs", "1") and got["m005"] == ("gefs", "5")
    assert got["rrfs"] == got["rrfs-l06"] == ("rrfs", None) and got["hrrr"] == got["hrrr-l06"] == ("gefs", "6")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="names 7 members of gefs for 6 start members"):
        re_.member_requests(_ensemble_args(tmp_path / "seven", "--members", "all,rrfs,hrrr", "--lagged", "0,6",
                                           "--boundary-source", "gefs", "--boundary-member", "1-7"), tmp_path)
    # one member for all still gives every taker those edges, and the extra that keeps its own takes none
    _, one = re_.member_requests(_ensemble_args(tmp_path / "one", "--members", "all,rrfs", "--boundary-source", "gefs",
                                                "--boundary-member", "3"), tmp_path)
    assert {r["key"]: r.get("boundary_member") for r in one} == {
        "m001": "3", "m002": "3", "m003": "3", "m004": "3", "m005": "3", "rrfs": None}
    # no member takes the boundary row's edges: the member would be ignored, so it is refused
    with pytest.raises(re_.RegionalEnsembleRefusal, match="no member of --members 'rrfs' takes its edges from gefs"):
        re_.member_requests(_ensemble_args(tmp_path / "none", "--members", "rrfs", "--boundary-source", "gefs",
                                           "--boundary-member", "3"), tmp_path)
    parser = re_.regional_parser()
    base = re_.namespace_argv(args, parser, re_.ENSEMBLE_DESTS | re_.MEMBER_DESTS)
    assert not any("--boundary-member" in word for word in base)
    m002 = next(r for r in requests if r["key"] == "m002")
    assert "--boundary-member=2" in re_.member_argv(args, m002, base, parser)
    rrfs = next(r for r in requests if r["key"] == "rrfs")
    assert not any("--boundary-member" in word for word in re_.member_argv(args, rrfs, base, parser))


def test_an_ensemble_of_refs_members_with_another_refs_members_edges_plans_each_member(tmp_path, engine_ok):
    from woof.hex import regional_ensemble as re_

    planned = re_.plan_members(_ensemble_args(tmp_path, "--members", "1-3", "--boundary-member", "m005"))
    plans = {m["key"]: m["plan"] for m in planned["members"]}
    assert {key: (p["member"], p["boundary_member"], p["split_boundary"]) for key, p in plans.items()} == {
        "m001": (1, 5, True), "m002": (2, 5, True), "m003": (3, 5, True)}
    rows = {m["key"]: re_._edges_member(m) for m in planned["members"]}
    assert rows == {"m001": 5, "m002": 5, "m003": 5}
    # Unset: each member's own edges, and the record names its own member.
    planned = re_.plan_members(_ensemble_args(tmp_path / "own", "--members", "1-2"))
    assert {m["key"]: re_._edges_member(m) for m in planned["members"]} == {"m001": 1, "m002": 2}
    assert all("boundary_member" not in m["plan"] for m in planned["members"])
    with pytest.raises(re_.RegionalEnsembleRefusal, match="names 2 members of rrfs-ens for 3 start members"):
        re_.member_requests(_ensemble_args(tmp_path, "--members", "1-3", "--boundary-member", "4,5"), tmp_path)


def test_the_brand_names_another_members_edges(tmp_path, engine_ok):
    from types import SimpleNamespace

    gefs = door.member_brand_argv(SimpleNamespace(brand=None), _refs(tmp_path / "g", "--boundary-source", "gefs",
                                                                     "--boundary-member", "3"))
    assert gefs[1].endswith("Init REFS m003 7 Dec 2026 00Z · Edges GEFS gep03"), gefs
    refs = door.member_brand_argv(SimpleNamespace(brand=None), _refs(tmp_path / "r", "--boundary-member", "m001"))
    assert refs[1].endswith("Init REFS m003 7 Dec 2026 00Z · Edges REFS m001"), refs
    aifs = door.member_brand_argv(SimpleNamespace(brand=None), _refs(tmp_path / "a", "--boundary-source", "aifs-ens",
                                                                     "--boundary-member", "3"))
    assert aifs[1].endswith("· Edges AIFS-ENS pf03"), aifs  # not "pf", which names every AIFS ENS member alike
    control = door.member_brand_argv(SimpleNamespace(brand=None), _refs(tmp_path / "c", "--boundary-source", "aifs-ens",
                                                                        "--boundary-member", "0"))
    assert control[1].endswith("· Edges AIFS-ENS cf"), control
    own = door.member_brand_argv(SimpleNamespace(brand=None), _refs(tmp_path / "o"))
    assert own[1].endswith("Init REFS m003 7 Dec 2026 00Z"), own
