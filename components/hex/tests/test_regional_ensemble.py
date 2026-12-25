"""``woof hex regional --members SPEC [--lagged]`` (woof.hex.regional_ensemble) and the rows it is admitted with."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from woof.hex import device_admission as da
from woof.hex import global_ensemble as ge
from woof.hex import regional_ensemble as re_


def _args(*words):
    parser = re_.regional_parser()
    from woof.hex.cli import _fold_stochastic_switches
    args = parser.parse_args(list(words))
    _fold_stochastic_switches(args)
    return args, parser


CASE = ("--point=41.5,-75.0", "--radius-km", "220", "--fine-dx-m", "3000", "--background-km", "96",
        "--cycle", "2026-12-07T00", "--hours", "6", "--forecast-arg=--physics-suite=hrrrv5")


# ---------------------------------------------------------------------------
# the door words
# ---------------------------------------------------------------------------
def test_regional_help_lists_members_and_one_member_runs_are_not_an_ensemble(tmp_path):
    parser = re_.regional_parser()
    assert "--members" in parser.format_help() and "--lagged" in parser.format_help()
    args, _ = _args(*CASE, "--source", "rrfs", "--work-dir", str(tmp_path))
    assert not re_.ensemble_requested(args)
    args, _ = _args(*CASE, "--source", "rrfs", "--work-dir", str(tmp_path), "--members", "rrfs,hrrr")
    assert re_.ensemble_requested(args)


def test_ensemble_words_without_members_are_refused(tmp_path):
    args, _ = _args(*CASE, "--source", "rrfs", "--work-dir", str(tmp_path), "--lagged", "0,6", "--no-sppt")
    assert re_.ensemble_requested(args)
    with pytest.raises(re_.RegionalEnsembleRefusal, match="--lagged, --stochastic, --sppt or --skeb shape an ensemble"):
        re_.run_regional_ensemble(args)


def test_member_words_give_the_same_member_door_back(tmp_path):
    args, parser = _args(*CASE, "--source", "rrfs", "--work-dir", str(tmp_path), "--members", "rrfs",
                         "--forecast-arg=--sppt", "--geog", "/geog", "--point=-33.9,151.2")
    words = re_.namespace_argv(args, parser, re_.ENSEMBLE_DESTS)
    again = parser.parse_args(words)
    for dest in ("point", "radius_km", "fine_dx_m", "background_km", "cycle", "hours", "forecast_arg", "geog",
                 "source", "work_dir"):
        assert getattr(again, dest) == getattr(args, dest), dest
    assert "--members" not in " ".join(words)


# ---------------------------------------------------------------------------
# the plan: members, lags, boundaries
# ---------------------------------------------------------------------------
def test_member_requests_cross_the_spec_with_the_lags(tmp_path):
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "3,rrfs,hrrr",
                    "--lagged", "0,6")
    start, requests = re_.member_requests(args, tmp_path)
    assert start["id"] == "gefs"
    assert [r["key"] for r in requests] == ["gep03", "rrfs", "hrrr", "gep03-l06", "rrfs-l06", "hrrr-l06"]
    lagged = requests[3]
    assert (lagged["member"], lagged["source_cycle"], lagged["lead_hours"], lagged["lag_hours"]) == (
        3, "2026-12-06T18", 6, 6)
    assert all(r["valid_time"] == "2026-12-07_00:00:00" for r in requests)
    # The start row's members take its default edges; a deterministic member taken as an extra member reads its own
    # later leads at its edges.
    assert requests[0]["boundary_source"] is None
    assert requests[1]["boundary_source"] == "rrfs" and requests[2]["boundary_source"] == "hrrr"
    assert requests[0]["work_dir"] == str(tmp_path / "members" / "gep03")
    # --boundary-source applies where the member's row admits it, else the member keeps its own row.
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "3,rrfs,hrrr",
                    "--boundary-source", "gfs")
    _start, requests = re_.member_requests(args, tmp_path)
    assert [r["boundary_source"] for r in requests] == ["gfs", "gfs", "gfs"]


@pytest.mark.parametrize("source", ["hrrr", "rrfs", "gfs", "ifs"])
def test_eight_members_of_a_region_are_generated_from_one_deterministic_start(tmp_path, source, monkeypatch):
    """`--source hrrr --members 1-8` was refused with "it declares no members", though the help offers it."""
    from woof.hex import regional_door

    def plan(namespace):
        return {"point_deg": [41.5, -75.0], "radius_km": 220.0, "fine_dx_m": 3000.0, "background_km": 96.0,
                "drawn_shape": None, "mesh_row": None, "forecast_args": [], "hours": 6, "member": None,
                "start_time": "2026-12-07_00:00:00", "source": {"id": namespace.source},
                "paths": {"vertical_spec": "v", "init": str(Path(namespace.work_dir) / "init" / "init.nc")}}

    monkeypatch.setattr(regional_door, "plan", plan)
    args, _ = _args(*CASE, "--source", source, "--work-dir", str(tmp_path), "--members", "1-8")
    planned = re_.plan_members(args)
    members = planned["members"]
    assert [m["key"] for m in members] == [f"mem{n:03d}" for n in range(1, 9)]
    assert not [m for m in members if m.get("refused")]
    # One start: the first member prepares it, the others read its folder.
    assert "start_from" not in members[0] and {m["start_from"] for m in members[1:]} == {"mem001"}
    assert {m["plan"]["paths"]["init"] for m in members} == {str(tmp_path / "members" / "mem001" / "init" / "init.nc")}
    # Each member keeps its own folder and its own stochastic stream.
    rows = [{"run_id": m["key"], "member": m["member"], "provenance": re_._provenance(m)} for m in members]
    re_._member_stochastic(args, rows, rows)
    assert all(row["stochastic"]["sppt"] and row["stochastic"]["skeb"] for row in rows)
    assert len({row["stochastic"]["member"] for row in rows}) == 8
    assert len({m["work_dir"] for m in members}) == 8
    # With both schemes off the eight would be one forecast eight times.
    args, _ = _args(*CASE, "--source", source, "--work-dir", str(tmp_path), "--members", "1-8", "--no-sppt",
                    "--no-skeb")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="needs independent SPPT/SKEB members"):
        re_.plan_members(args)


def test_generated_members_share_one_preparation_and_are_lost_with_it(tmp_path, monkeypatch):
    """Eight members of one start fetch, decode and interpolate it once; its loss is every reader's loss, and a rerun
    gives all of them back."""
    args, _ = _args(*CASE, "--source", "hrrr", "--work-dir", str(tmp_path), "--members", "1-2", "--lagged", "0,6")
    requests = []
    for key, number, cycle, lag, owner in (("mem001", 1, "2026-12-07T00", 0, None),
                                           ("mem002", 2, "2026-12-07T00", 0, "mem001"),
                                           ("mem001-l06", 1, "2026-12-06T18", 6, None),
                                           ("mem002-l06", 2, "2026-12-06T18", 6, "mem001-l06")):
        base = tmp_path / "members" / (owner or key)
        requests.append({"key": key, "row": "hrrr", "member": None, "generated_member": number, "member_tag": key[:6],
                         "source_cycle": cycle, "lead_hours": lag, "lag_hours": lag, "argv": ["regional", key],
                         "valid_time": "2026-12-07_00:00:00", "boundary_source": None,
                         "work_dir": str(tmp_path / "members" / key),
                         **({"start_from": owner, "start_dir": str(base)} if owner else {}),
                         "plan": {"start_time": "2026-12-07_00:00:00", "hours": 6, "point_deg": [41.5, -75.0],
                                  "radius_km": 220.0, "fine_dx_m": 3000.0, "forecast_args": [],
                                  "paths": {"init": str(base / "init" / "init.nc")}}})
    planned = {"run": str(tmp_path), "start_row": "hrrr", "members": requests}
    for request in requests:
        mesh = Path(request["work_dir"]) / "mesh"
        mesh.mkdir(parents=True)
        (mesh / "q.point-generate.json").write_text(json.dumps({"cull": {"lbc_dir": str(mesh / "q.lbc")}}))
    ran, broken = [], {"mem001-l06"}

    def cli(argv, log, env):
        key = argv[1]
        ran.append(key)
        if key in broken:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("woof hex: the download stopped\n")
            return 2
        work = tmp_path / "members" / key
        (work / "init").mkdir(exist_ok=True)
        (work / "init" / "init.nc").write_bytes(b"x")
        (work / "mesh" / "q.lbc").mkdir(exist_ok=True)
        (work / "mesh" / "q.lbc" / "lbc-door-receipt.json").write_text("{}")
        return 0

    class Status:
        def stage(self, *_, **__): pass
        def step(self, *_, **__): pass
        def note(self, *_, **__): pass

    monkeypatch.setattr(ge, "_cli", cli)
    record = re_.Record(tmp_path, planned, args)
    arrived = []
    re_._stage_prep(args, planned, record, re_.PREP_STAGES, Status(), {}, ready=lambda r: arrived.append(r["key"]))
    assert sorted(ran) == ["mem001", "mem001-l06"]                 # one preparation for each start
    assert arrived == ["mem001", "mem002"]
    assert {m["init"] for m in record.alive()} == {str(tmp_path / "members" / "mem001" / "init" / "init.nc")}
    assert {m["lbc_dir"] for m in record.alive()} == {str(tmp_path / "members" / "mem001" / "mesh" / "q.lbc")}
    assert {m["key"]: m["reason"] for m in record.data["missing"]} == {
        "mem001-l06": "woof hex: the download stopped", "mem002-l06": "woof hex: the download stopped"}
    assert record.member("mem002")["start_from"] == "mem001" and record.member("mem002")["generated_member"] == 2
    ran.clear(), broken.clear()
    re_._stage_prep(args, planned, record, re_.PREP_STAGES, Status(), {})
    assert ran == ["mem001-l06"] and not record.data["missing"]


def test_generated_members_take_a_global_ensemble_s_edges_one_each(tmp_path):
    """`--boundary-source gefs --boundary-member 1-3` gives three generated members three different edges."""
    args, _ = _args(*CASE, "--source", "hrrr", "--work-dir", str(tmp_path), "--members", "1-3",
                    "--boundary-source", "gefs", "--boundary-member", "4-6")
    _start, requests = re_.member_requests(args, tmp_path)
    assert [r["boundary_member"] for r in requests] == ["4", "5", "6"]
    for request in requests:
        request["plan"] = {"paths": {"init": request["key"]}}
    assert re_.share_starts(requests) == {"mem001": ["mem001"], "mem002": ["mem002"], "mem003": ["mem003"]}


def test_boundary_source_the_start_row_cannot_take_is_refused_not_dropped(tmp_path):
    """--boundary-source applies as for one member: a start-row member whose row refuses those edges stops the
    ensemble in one line (it was given its own edges without a word); a deterministic extra keeps its own row."""
    args, _ = _args(*CASE, "--source", "rrfs-ens", "--work-dir", str(tmp_path), "--members", "3,rrfs,hrrr",
                    "--boundary-source", "hrrr")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="rrfs-ens members cannot use hrrr boundaries"):
        re_.member_requests(args, tmp_path)
    args, _ = _args(*CASE, "--source", "rrfs-ens", "--work-dir", str(tmp_path), "--members", "3,rrfs,hrrr",
                    "--boundary-source", "gfs")
    _start, requests = re_.member_requests(args, tmp_path)
    assert [r["boundary_source"] for r in requests] == ["gfs", "gfs", "gfs"]


def test_a_lag_onto_an_unpublished_cycle_is_one_missing_member(tmp_path):
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "3", "--lagged", "0,3")
    _start, requests = re_.member_requests(args, tmp_path)
    assert "refused" not in requests[0]
    assert "does not publish" in requests[1]["refused"]


def test_members_exclude_member_and_boundary_cycle(tmp_path):
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "1-3", "--member", "2")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="excludes --member"):
        re_.member_requests(args, tmp_path)
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "3",
                    "--boundary-cycle", "2026-12-06T18")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="--boundary-cycle does not apply"):
        re_.member_requests(args, tmp_path)


def test_a_refused_member_is_recorded_and_every_member_refused_stops_the_door(tmp_path, monkeypatch):
    from woof.hex import regional_door

    def plan(namespace):
        if namespace.source == "hrrr":
            raise regional_door.RegionalRefusal("hrrr: refused for the test")
        return {"point_deg": [41.5, -75.0], "radius_km": 220.0, "fine_dx_m": 3000.0, "background_km": 96.0,
                "drawn_shape": None, "mesh_row": None, "forecast_args": [], "hours": 6,
                "paths": {"vertical_spec": "v", "init": str(tmp_path / "i.nc")}}

    monkeypatch.setattr(regional_door, "plan", plan)
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "3,hrrr")
    planned = re_.plan_members(args)
    by = {m["key"]: m for m in planned["members"]}
    assert by["hrrr"]["refused"] == "hrrr: refused for the test" and "plan" in by["gep03"]
    words = by["gep03"]["argv"]
    assert "--member=3" in words and f"--work-dir={tmp_path / 'members' / 'gep03'}" in words
    assert "--source=gefs" in words and "--cycle=2026-12-07T00" in words and "--members" not in " ".join(words)
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "hrrr")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="every member of --members 'hrrr' was refused"):
        re_.plan_members(args)


# ---------------------------------------------------------------------------
# the shared mesh
# ---------------------------------------------------------------------------
def test_each_member_links_the_shared_mesh_and_owns_its_rows_and_boundaries(tmp_path):
    shared = tmp_path / "mesh"
    shared.mkdir()
    (shared / "q.grid.nc").write_bytes(b"grid")
    (shared / "mesh-rows.json").write_text('{"rows": []}')
    (shared / "q-cull.lbc").mkdir()
    receipt = {"cull": {"grid": str(shared / "q.grid.nc"), "lbc_dir": str(shared / "q-cull.lbc"), "row": "q"}}
    (shared / "q.point-generate.json").write_text(json.dumps(receipt))
    member = re_.link_member_mesh(shared, tmp_path / "members" / "m003" / "mesh")
    assert (member / "q.grid.nc").is_symlink() and (member / "q.grid.nc").read_bytes() == b"grid"
    assert not (member / "mesh-rows.json").is_symlink()
    assert not (member / "q-cull.lbc").exists()
    own = json.loads((member / "q.point-generate.json").read_text())
    assert own["cull"]["lbc_dir"] == str(member / "q-cull.lbc")
    assert own["cull"]["grid"] == str(shared / "q.grid.nc")
    # Linking again (a second invocation) keeps what the member wrote.
    (member / "mesh-rows.json").write_text('{"rows": ["stamped"]}')
    re_.link_member_mesh(shared, member)
    assert "stamped" in (member / "mesh-rows.json").read_text()


# ---------------------------------------------------------------------------
# the global door is unchanged; a regional member carries its boundaries
# ---------------------------------------------------------------------------
def test_global_roster_and_case_are_unchanged_and_a_regional_member_names_its_boundaries(tmp_path):
    value = {"paths": {"grid": str(tmp_path / "x1.40962.grid.nc")}, "mesh": {"id": "global-120km"}}
    assert ge.member_case(value, {"start_time": "2026-12-07_00:00:00"}).startswith("hex-global-120km-native-")
    value["mesh"]["runtime_name"] = "q3.96.30120.n41.50w75.00"
    assert ge.member_case(value, {"start_time": "2026-12-07_00:00:00"}) == "q3.96.30120.n41.50w75.00-2026120700"
    member = {"run_id": "m003", "init": "/i.nc", "lbc_dir": "/m003/lbc", "init_source": "REFS m003",
              "start_time": "s", "hours": 6.0, "history_from_minutes": 0, "provenance": {"a": 1},
              "stochastic": {"sppt": True}}
    forecast = {"commands": {"forecast": ["forecast", "--init", "x", "--lbc-dir", "/first/lbc", "--out", "o",
                                          "--scratch", "s"]}}
    argv = ge.member_forecast_argv(forecast, member, tmp_path, tmp_path, 2)
    assert argv[argv.index("--lbc-dir") + 1] == "/m003/lbc" and argv[argv.index("--init-source") + 1] == "REFS m003"
    del member["lbc_dir"], member["init_source"]
    argv = ge.member_forecast_argv(forecast, member, tmp_path, tmp_path, 2)
    assert argv[argv.index("--lbc-dir") + 1] == "/first/lbc"
    assert argv[argv.index("--init-source") + 1] == json.dumps({"a": 1}, sort_keys=True)
    assert ge.admission_configuration("global", "arwen") == "global"
    assert ge.admission_configuration("point-cull", "arwen") == "limited-area"
    assert ge.admission_configuration("point-cull", "mpas") == "global"


# ---------------------------------------------------------------------------
# the measured regional rows
# ---------------------------------------------------------------------------
SCOUT_SOLO = 11_219_166_647        # the roster's solo floor for this member (scout's refusal, 2026-12-07)
SCOUT_STOCHASTIC = 56_843_896
SCOUT_FREE = 33_179_631_616


def test_three_regional_hrrrv5_members_fit_a_32_gb_card():
    """THE BREAKAGE: 'co-tenancy refuses 3 members: table limit 1, memory limit 2 ... shortfall 648400013 bytes'
    for three 30,120-cell hrrrv5 members that peak 8.5 GB each."""
    increment = da.mpas_member_increment_bytes(30_120, 59, suite="hrrrv5", mesh_kind="point-cull")
    assert increment is not None and increment < SCOUT_SOLO
    admitted = da.admit_co_tenancy(mesh_kind="point-cull", cells=30_120, levels=59, members=3,
                                   card_bytes=int(31.8 * 1024**3), free_bytes=SCOUT_FREE,
                                   solo_required_bytes=SCOUT_SOLO, member_additional_bytes=(SCOUT_STOCHASTIC,) * 3,
                                   member_increment_bytes=increment)
    assert admitted["memory_limited_members"] >= 3 and admitted["table_maximum_members"] == 3


def test_rows_measured_on_a_suite_price_only_that_suite():
    # Callers that name no suite read the general rows only, as before (the global door is unchanged).
    assert da.mpas_member_increment_bytes(30_120, 59) is None
    assert da.mpas_member_increment_bytes(30_120, 59, suite="hrrrv5", mesh_kind="global") is None
    assert da.mpas_member_increment_bytes(30_120, 59, suite="convection_permitting", mesh_kind="point-cull") is None
    general = da.mpas_member_increment_bytes(40_962, 55)
    assert da.mpas_member_increment_bytes(40_962, 55, suite="convection_permitting", mesh_kind="global") == general
    # The 55-level regional table on a 32 GB card that reports 31.8 GiB is unchanged above 30,120 cells.
    table, _ = da.co_tenancy_limits(mesh_kind="point-cull", cells=40_000, levels=55, card_bytes=int(31.8 * 1024**3),
                                    free_bytes=int(31 * 1024**3), solo_required_bytes=8 << 30)
    assert table == 2


def test_a_prepared_member_keeps_its_start_and_boundaries_and_drops_its_source(tmp_path):
    for name in ("met", "grib", "lbc-met", "init", "mesh"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "f").write_bytes(b"x" * 10)
    shared = tmp_path / "elsewhere"
    shared.mkdir()
    (tmp_path / "grib").rename(tmp_path / "grib-real")
    (tmp_path / "grib").symlink_to(shared)       # a --grib-dir the caller named is never deleted
    assert re_._drop_spent_inputs(tmp_path) == 20
    assert not (tmp_path / "met").exists() and not (tmp_path / "lbc-met").exists()
    assert (tmp_path / "init" / "f").is_file() and (tmp_path / "mesh" / "f").is_file() and shared.is_dir()


def test_a_member_lost_in_preparation_is_tried_again_by_the_next_preparation(tmp_path, monkeypatch):
    from woof.hex import global_ensemble

    calls = []
    monkeypatch.setattr(global_ensemble, "_cli", lambda argv, log, env: calls.append(argv[0]) or 0)
    monkeypatch.setattr(re_, "link_member_mesh", lambda shared, member: None)

    class Status:
        def stage(self, *a, **k): pass
        def step(self, *a, **k): pass

    class Rec:
        data = {"missing": [{"key": "b", "stage": "init", "reason": "x"}, {"key": "c", "stage": "forecast", "reason": "y"}],
                "members": []}
        rows = {k: {"key": k, "stages": {}} for k in "abc"}
        def alive(self): return [{"key": "a"}]
        def member(self, key): return self.rows[key]
        def keep(self, key): self.data["missing"] = [m for m in self.data["missing"] if m["key"] != key]
        def save(self): pass

    record = Rec()
    planned = {"run": str(tmp_path), "members": [
        {"key": k, "plan": {"paths": {}}, "argv": [k], "work_dir": str(tmp_path / k)} for k in "abc"]}
    for k in "abc":
        (tmp_path / k / "mesh").mkdir(parents=True)
    monkeypatch.setattr(re_, "_fill_paths", lambda member, request: None)
    re_._stage_prep(argparse.Namespace(init_jobs=1), planned, record, ["intermediate", "init", "lbc"], Status(), {})
    assert sorted(calls) == ["a", "b"]
    assert [m["key"] for m in record.data["missing"]] == ["c"]


def test_a_lost_member_keeps_the_door_s_own_sentence(tmp_path):
    log = tmp_path / "m.log"
    log.write_text("FETCH fetch --source rrfs-ens\nwoof hex: one source time on one worker needs 4944909669 bytes\n"
                   "COMPOSE rrfs-ens over the 369 x 279 box, 7 hours\n", encoding="utf-8")
    assert re_._member_reason(log).startswith("woof hex: one source time")


def test_the_asked_source_cache_is_the_one_members_share(tmp_path):
    parser = re_.regional_parser()
    request = {"row": "gefs", "source_cycle": "2026-12-07T00", "work_dir": str(tmp_path / "RUN" / "members" / "gep01"),
               "lead_hours": 0, "member": 1}
    if not any("--source-cache" in a.option_strings for a in parser._actions):
        pytest.skip("this build has no --source-cache")
    asked = argparse.Namespace(source_cache=tmp_path / "shared")
    assert f"--source-cache={tmp_path / 'shared'}" in re_.member_argv(asked, request, [], parser)
    plain = argparse.Namespace(source_cache=None)
    assert f"--source-cache={tmp_path / 'RUN' / 'source-cache'}" in re_.member_argv(plain, request, [], parser)


def test_member_rows_price_only_their_own_route(monkeypatch):
    arwen = da.MpasMemberRow(levels=55, cells=30_120, solo_peak_mib=10_000.0, peaks_mib=((2, 13_000.0),),
                             receipt="test", mesh_kind="point-cull", route="arwen")
    monkeypatch.setattr(da, "MPAS_MEMBER_ROWS", (*(r for r in da.MPAS_MEMBER_ROWS if r.route == "mpas"), arwen))
    # The ArWen row prices the ArWen route's regional members only; the MPAS route and globes are as before.
    assert da.mpas_member_increment_bytes(30_120, 55, mesh_kind="point-cull", route="arwen") == int(
        round(3_000.0 * (1.0 + da.ROUTE_RUN_MARGIN) * da.MIB))
    assert da.mpas_member_increment_bytes(30_120, 55, mesh_kind="global", route="arwen") is None
    assert da.mpas_member_increment_bytes(40_962, 55) == da.mpas_member_increment_bytes(40_962, 55, route="mpas")
    assert all(row.route == "mpas" for row in da.MPAS_MEMBER_ROWS
               if row not in (arwen, da.MPAS_REGIONAL_ARWEN_ROW))


# ---------------------------------------------------------------------------
# a run made stage by stage keeps every lost member, with the words that lost it
# ---------------------------------------------------------------------------
def _record(tmp_path, prior=None):
    run = tmp_path / "RUN"
    run.mkdir(exist_ok=True)
    if prior is not None:
        (run / "ensemble.json").write_text(json.dumps(prior))
    plan = {"start_time": "2026-12-07_00:00:00", "hours": 6, "point_deg": [41.5, -75.0], "radius_km": 220.0,
            "fine_dx_m": 3000.0, "background_km": 96.0, "forecast_args": ["--physics-suite=arwen_mpas_column"]}
    planned = {"start_row": "rrfs-ens", "members": [
        {"key": k, "row": "rrfs-ens", "member": i + 1, "member_tag": f"m00{i + 1}", "source_cycle": "2026-12-07T00",
         "lead_hours": 0, "lag_hours": 0, "valid_time": "2026-12-07_00:00:00", "boundary_source": None,
         "work_dir": str(run / "members" / k), "plan": plan} for i, k in enumerate(("m001", "m002", "m003"))]}
    args = argparse.Namespace(members="1-3", lagged=None)
    return re_.Record(run, planned, args), planned


def test_a_member_lost_by_its_forecast_stays_missing_when_the_next_stage_reopens_the_record(tmp_path):
    """THE BREAKAGE (real case, WOOF-ArWen route, 2026-12-07): ensemble.json listed only the member lost in preparation;
    the six whose forecasts failed were dropped from ``missing`` when the products stage reopened the record."""
    record, planned = _record(tmp_path)
    for key in ("m001", "m002", "m003"):
        record.member(key)["outcome"] = "ran"
    record.lose("m001", "intermediate", "woof hex: refused in preparation")
    record.lose("m002", "forecast", "CompositeTransactionError: composite step at 576.0 s was refused")
    record.save()
    again, _ = _record(tmp_path, json.loads((tmp_path / "RUN" / "ensemble.json").read_text()))
    assert {(m["key"], m["stage"]) for m in again.data["missing"]} == {("m001", "intermediate"), ("m002", "forecast")}
    assert [m["key"] for m in again.alive()] == ["m003"]
    # The forecast stage tries its own losses again (and products' losses); preparation losses stay lost.
    assert again.retry(("forecast", "products")) == ["m002"]
    assert [m["key"] for m in again.alive()] == ["m002", "m003"]


def test_a_member_whose_source_changed_does_not_inherit_the_old_loss(tmp_path):
    record, _ = _record(tmp_path)
    record.lose("m002", "forecast", "old failure")
    record.save()
    prior = json.loads((tmp_path / "RUN" / "ensemble.json").read_text())
    prior["members"][1]["source_cycle"] = "2026-12-06T18"      # another cycle: another member
    again, _ = _record(tmp_path, prior)
    assert again.data["missing"] == []


def test_a_member_refused_by_its_plan_is_judged_by_the_next_plan(tmp_path):
    """THE BREAKAGE THIS PREVENTS (0.7.15): a member whose cycle was not posted yet stayed missing with the old words when
    the same order was given an hour later, though every order plans every member anew."""
    record, _ = _record(tmp_path)
    record.lose("m002", "plan", "rrfs-ens 2026-12-07T00 is not posted yet")
    record.save()
    again, _ = _record(tmp_path, json.loads((tmp_path / "RUN" / "ensemble.json").read_text()))
    assert again.data["missing"] == []


def test_a_lost_preparation_names_the_engine_error_not_the_version_banner(tmp_path):
    """THE BREAKAGE (real case, 2026-12-07): three companion-condensate members killed by the host mid-compose were
    recorded with the engine's version banner, the only ``woof hex:`` line in the member door's log."""
    work = tmp_path / "m001"
    (work / "logs").mkdir(parents=True)
    (work / "met").mkdir()
    log = work / "logs" / "ensemble-intermediate-init-lbc.log"
    log.write_text("log: x/regional.log\nwoof hex: woof 3.0.12 -- source tree at /e  !! VERSION IS BORROWED: ...\n"
                   "FETCH fetch --source rrfs-ens\nCOMPOSE rrfs-ens over the 369 x 279 box, 7 hours\n", encoding="utf-8")
    (work / "met" / "source-intermediate.log").write_text(
        'Traceback (most recent call last):\n  File "b.py", line 1, in run_engine\n'
        "RuntimeError: gpuwm_mapped_engine compose exited -9 without a gpuwm-mapped-refusal-v1 object\n",
        encoding="utf-8")
    assert re_._member_reason(log, work).startswith("RuntimeError: gpuwm_mapped_engine compose exited -9")
    # Without the stage logs the banner is still never the reason.
    assert "VERSION IS BORROWED" not in re_._member_reason(log)


def test_no_banner_form_is_a_lost_member_s_reason(tmp_path):
    """THE BREAKAGE (2026-12-07, no network): both members of an editable install were
    recorded with "woof hex: gpuwm 3.0.12 -- editable source at ...", the banner form the pattern missed; a wheel
    install prints "-- installed wheel at"."""
    for where in ("editable source at /e, git 0478d11aba8a on b (worktree unverified)",
                  "installed wheel at /v/lib/python3.12/site-packages/gpuwm", "source tree at /e"):
        log = tmp_path / "door.log"
        log.write_text(f"log: x/regional.log\nwoof hex: woof 3.0.13 -- {where}\nFETCH fetch --source rrfs-ens\n"
                       "ValueError: the fetch did not finish\n", encoding="utf-8")
        assert re_._member_reason(log) == "ValueError: the fetch did not finish"
        log.write_text(f"woof hex: woof 3.0.13 -- {where}\nwoof hex: woof fetch --source rrfs-ens failed; see "
                       "m/fetch.log\n", encoding="utf-8")
        assert re_._member_reason(log) == "woof hex: woof fetch --source rrfs-ens failed; see m/fetch.log"


def test_companion_condensate_members_are_prepared_at_the_engine_s_own_price(monkeypatch):
    monkeypatch.setattr(ge, "_available_host_bytes", lambda: 70 << 30)
    monkeypatch.setattr(re_.os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
    assert re_.prep_jobs("auto", 5) == 4
    assert re_.prep_jobs("auto", 5, re_.PREP_HOST_BYTES_COMPANION) == 2
    assert re_.prep_jobs("3", 5, re_.PREP_HOST_BYTES_COMPANION) == 3     # an explicit count is the caller's


def test_a_roster_keeps_the_local_memory_store_for_the_whole_run():
    """THE BREAKAGE (REFS region ensemble, arwen_mpas_column, RTX 5090, 2026-12-07): roster members failed with
    cudaErrorLaunchFailure and kernel Xid 13 SKEDCHECK05_LOCAL_MEMORY_TOTAL_SIZE while phase boundaries reset the
    store the members' streams share."""
    from woof.hex import multi_member
    from woof.hex.device_memory_release import DevicePhaseRelease

    release = DevicePhaseRelease(pool=False, lmem=True, environ={})
    receipt = multi_member.pin_local_memory_store(release)
    assert release.lmem is False and receipt["lmem_release"] == "off" and receipt["was"] is True


def test_the_global_door_prices_its_members_exactly_as_before_the_mesh_kind_parameter():
    """global_ensemble's mesh_kind generalisation (memory_group_limit, group_limit, cards_per_member, run_forecasts)
    leaves the global door's price unchanged: before, it read the general rows (no suite, no kind) on the MPAS route
    and nothing on the WOOF-ArWen route, and the ``global`` footprint configuration and co-tenancy rows."""
    suites = (None, "hrrrv5", "convection_permitting", "mesoscale_reference", "tempo_edmf", "arwen_mpas_column")
    shapes = {(r.cells + d, r.levels) for r in da.MPAS_MEMBER_ROWS for d in (-1, 0, 1)} | {(2_621_442, 55), (10, 1)}
    for cells, levels in sorted(shapes):
        for suite in suites:
            for route in ("mpas", "arwen"):
                before = da.mpas_member_increment_bytes(cells, levels) if route == "mpas" else None
                assert da.mpas_member_increment_bytes(cells, levels, suite=suite, mesh_kind="global",
                                                      route=route) == before, (cells, levels, suite, route)
                assert ge.admission_configuration("global", route) == "global"


def test_a_prepared_member_is_not_prepared_again(tmp_path, monkeypatch):
    """THE BREAKAGE (real case, 2026-12-07): rerunning the preparation to recover one lost member fetched and
    composed all fourteen again, about 200 s each."""
    from woof.hex import global_ensemble

    calls = []
    monkeypatch.setattr(global_ensemble, "_cli", lambda argv, log, env: calls.append(argv[0]) or 0)
    record, planned = _record(tmp_path)
    run = tmp_path / "RUN"
    (run / "mesh").mkdir(exist_ok=True)
    for request in planned["members"]:
        work = Path(request["work_dir"])
        request["argv"] = [request["key"]]
        request["plan"] = {**request["plan"], "paths": {"init": str(work / "init" / "init.nc")}}
        (work / "mesh").mkdir(parents=True)
        lbc = work / "mesh" / "q-cull.lbc"
        (work / "mesh" / "q.point-generate.json").write_text(json.dumps({"cull": {"lbc_dir": str(lbc)}}))
        if request["key"] != "m002":            # m002 has no start yet
            (work / "init").mkdir()
            (work / "init" / "init.nc").write_bytes(b"x")
            lbc.mkdir()
            (lbc / "lbc-door-receipt.json").write_text("{}")
    record.lose("m003", "lbc", "lost")        # a lost member is prepared again whatever its folder holds

    class Status:
        def stage(self, *a, **k): pass
        def step(self, *a, **k): pass

    result = re_._stage_prep(argparse.Namespace(init_jobs=1), {"run": str(run), **planned}, record,
                             ["intermediate", "init", "lbc"], Status(), {})
    assert sorted(calls) == ["m002", "m003"]
    assert result["already_prepared"] == ["m001"]
    assert record.member("m001")["init"].endswith("m001/init/init.nc")


def test_a_lost_forecast_names_the_member_s_own_error(tmp_path):
    out = tmp_path / "g01" / "m001"
    out.mkdir(parents=True)
    (out / "member-traceback.log").write_text(
        "Traceback (most recent call last):\n  File \"x.py\", line 1\n"
        "woof.netcdf_bridge.NetcdfBridgeMissing: rw_netcdf is not installed, so this NetCDF source cannot be decoded.\n"
        "\n# this install carries no Rust sources -- the wheel ships none --\n"
        "  # this line repeats; a second clone into it just errors.\n", encoding="utf-8")
    log = tmp_path / "g01.log"
    log.write_text("  # this line repeats; a second clone into it just errors.\n", encoding="utf-8")
    reason = re_._forecast_reason({"forecast": str(out), "forecast_log": str(log)})
    assert reason.startswith("woof.netcdf_bridge.NetcdfBridgeMissing: rw_netcdf is not installed")


def test_three_resident_arwen_members_of_the_refs_region_fit_a_32_gb_card():
    """The measured WOOF-ArWen row admits three resident members of the 30,120-cell 55-level cull on an RTX 5090 (the
    roster's solo floor, 11,899 MiB, plus the measured increment each), where a whole solo floor each admitted two."""
    increment = da.mpas_member_increment_bytes(30_120, 55, mesh_kind="point-cull", route="arwen")
    assert increment is not None and increment < 11_899 * da.MIB
    card = int(31.8 * 1024**3)
    admitted = da.admit_co_tenancy(mesh_kind="point-cull", cells=30_120, levels=55, members=3, card_bytes=card,
                                   free_bytes=card, solo_required_bytes=11_899 * da.MIB,
                                   member_additional_bytes=(SCOUT_STOCHASTIC,) * 3, member_increment_bytes=increment)
    assert admitted["memory_limited_members"] >= 3
    # The globe and the MPAS route read no ArWen row.
    assert da.mpas_member_increment_bytes(30_120, 55, mesh_kind="global", route="arwen") is None


def test_a_member_lost_in_preparation_starts_again_from_its_downloads_not_its_half_written_intermediates(
        tmp_path, monkeypatch):
    """THE BREAKAGE (real case, 2026-12-07): a member whose compose the host killed left met/ behind, and the next
    preparation was refused ("met holds intermediate hours; pass a fresh --out-dir")."""
    from woof.hex import global_ensemble

    seen = {}
    monkeypatch.setattr(global_ensemble, "_cli", lambda argv, log, env: seen.setdefault(
        argv[0], sorted(p.name for p in (tmp_path / argv[0]).iterdir())) and 0)
    monkeypatch.setattr(re_, "link_member_mesh", lambda shared, member: None)
    monkeypatch.setattr(re_, "_fill_paths", lambda member, request: None)
    for k in "ab":
        for name in ("mesh", "met", "lbc-met", "grib"):
            (tmp_path / k / name).mkdir(parents=True)

    class Status:
        def stage(self, *a, **k): pass
        def step(self, *a, **k): pass

    class Rec:
        data = {"missing": [{"key": "b", "stage": "intermediate", "reason": "x"}], "members": []}
        rows = {k: {"key": k, "stages": {}} for k in "ab"}
        def alive(self): return [{"key": "a"}]
        def member(self, key): return self.rows[key]
        def keep(self, key): self.data["missing"] = [m for m in self.data["missing"] if m["key"] != key]
        def save(self): pass

    planned = {"run": str(tmp_path), "members": [
        {"key": k, "plan": {"paths": {}}, "argv": [k], "work_dir": str(tmp_path / k)} for k in "ab"]}
    re_._stage_prep(argparse.Namespace(init_jobs=1), planned, Rec(), ["intermediate", "init", "lbc"], Status(), {})
    assert seen["b"] == ["grib", "mesh"]                      # the lost member: downloads kept, intermediates gone
    assert seen["a"] == ["grib", "lbc-met", "mesh", "met"]    # a member not lost is left as it is


def test_ensemble_maps_older_than_a_member_forecast_are_set_aside_not_refused(tmp_path):
    import os
    record, _ = _record(tmp_path)
    run = tmp_path / "RUN"
    (run / "ensemble-products").mkdir()
    receipt = run / "ensemble-products" / "ensemble-products.json"
    receipt.write_text("{}")
    os.utime(receipt, (1_000_000, 1_000_000))
    forecast = run / "ensemble" / "t2-g01" / "m001"
    forecast.mkdir(parents=True)
    record.member("m001")["forecast"] = str(forecast)
    moved = re_._set_aside_stale_ensemble_products(run, record)
    assert moved and Path(moved).name.startswith("ensemble-products.before-") and not (run / "ensemble-products").exists()
    assert (Path(moved) / "ensemble-products.json").is_file()
    # Maps newer than every forecast stay where they are.
    (run / "ensemble-products").mkdir()
    (run / "ensemble-products" / "ensemble-products.json").write_text("{}")
    assert re_._set_aside_stale_ensemble_products(run, record) is None


def test_every_forecast_attempt_gets_its_own_group_names(tmp_path):
    from woof.hex.global_ensemble import forecast_prefix
    assert forecast_prefix(tmp_path / "ensemble") == ""
    for name in ("g01", "t2-g01"):
        (tmp_path / "ensemble" / name).mkdir(parents=True)
        assert forecast_prefix(tmp_path / "ensemble") == {"g01": "t2-", "t2-g01": "t3-"}[name]


def test_each_member_s_maps_name_its_own_start(tmp_path, monkeypatch):
    """THE BREAKAGE (real case 2026-12-07): the ensemble rendered every member's maps
    with the run's own brand ("Region 2.5 km · Init 7 Dec 2026 00Z"), so members could not be told apart and the 18Z
    lagged members named the 00Z cycle; the one-member door names its member (regional_door.member_brand_argv)."""
    from woof.hex import forecast_door, global_ensemble
    record, planned = _record(tmp_path)
    lagged = dict(planned["members"][1], key="m002-l06", source_cycle="2026-12-06T18", lead_hours=6, lag_hours=6,
                  work_dir=str(tmp_path / "RUN" / "members" / "m002-l06"))
    for request in planned["members"]:
        request["plan"] = dict(request["plan"], source={"id": "rrfs-ens"}, member=request["member"],
                               cycle="2026-12-07T00", lead_hours=0)
    lagged["plan"] = dict(lagged["plan"], source={"id": "rrfs-ens"}, member=2, cycle="2026-12-06T18", lead_hours=6)
    planned["members"] = [planned["members"][2], lagged]
    planned["run"] = str(tmp_path / "RUN")
    record = re_.Record(tmp_path / "RUN", planned, argparse.Namespace(members="3,2", lagged="0,6"))
    mesh = tmp_path / "RUN" / "members" / "m003" / "mesh"
    mesh.mkdir(parents=True)
    (mesh / "x.point-generate.json").write_text(json.dumps({"cull": {"grid": str(tmp_path / "grid.nc")}}))
    record.data["region"]["mesh"] = "q3.96.30120.n41.50w75.00"
    for member in record.data["members"]:
        forecast = Path(member["work_dir"]) / "forecast"
        forecast.mkdir(parents=True)
        member.update(forecast=str(forecast), init=str(forecast / "init.nc"), outcome="ran")
    seen = {}

    def command(request, history, labels=()):
        seen[str(request.out)] = list(labels)
        return ["woof hex", "products", "--out", str(request.out)]

    monkeypatch.setattr(forecast_door, "products_command_for_this_install", command)
    monkeypatch.setattr(forecast_door, "history_files", lambda forecast: [])
    monkeypatch.setattr(global_ensemble, "_cli", lambda argv, log, env: 0)

    class Quiet:
        def stage(self, *a, **k): pass
        def step(self, *a, **k): pass
    re_._stage_products(argparse.Namespace(brand=None, model_label=None, view_label=None), planned, record, Quiet(), {})
    brands = {Path(out).parent.name: labels[labels.index("--brand") + 1] for out, labels in seen.items()}
    assert "Init REFS m003 7 Dec 2026 00Z" in brands["m003"] and "Region 3 km" in brands["m003"]
    assert "Init REFS m002 6 Dec 2026 18Z +6h" in brands["m002-l06"]


def test_the_deterministic_extras_name_their_own_model_and_cycle_on_their_maps():
    """THE BREAKAGE (real case 2026-12-07): rrfs, hrrr and their -l06 extras read
    the run brand "Region 2.5 km · Init 7 Dec 2026 00Z" on a 3 km mesh."""
    plain = argparse.Namespace(brand=None)
    hrrr = re_._member_brand(plain, {"source": {"id": "hrrr"}, "cycle": "2026-12-06T18", "fine_dx_m": 3000.0,
                                     "lead_hours": 6})
    assert hrrr[0] == "--brand" and "Region 3 km" in hrrr[1] and "Init HRRR 6 Dec 2026 18Z +6h" in hrrr[1]
    rrfs = re_._member_brand(plain, {"source": {"id": "rrfs"}, "cycle": "2026-12-07T00", "fine_dx_m": 3000.0,
                                     "lead_hours": 0})
    assert "Init RRFS 7 Dec 2026 00Z" in rrfs[1] and not rrfs[1].endswith("h")
    # a brand the caller gave is the caller's
    assert re_._member_brand(argparse.Namespace(brand="Mine"), {"source": {"id": "hrrr"}, "cycle": "2026-12-06T18",
                                                                "fine_dx_m": 3000.0}) == []


@pytest.mark.parametrize("words", [("--members-per-card", "x"), ("--members-per-card", "0"), ("--init-jobs", "0"),
                                   ("--cards-per-member", "0"), ("--init-jobs", "-2")])
def test_a_wrong_group_word_is_refused_before_any_mesh(tmp_path, words):
    """THE BREAKAGE (2026-12-07): `--members-per-card x` planned and prepared every
    member, then stopped at the forecast stage on a ValueError traceback; `--init-jobs 0` only after the shared mesh."""
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path / "RUN"), "--members", "1-2", *words)
    with pytest.raises(re_.RegionalEnsembleRefusal, match=f"{words[0]} is a positive integer or auto"):
        re_.plan_members(args)
    assert not (tmp_path / "RUN").exists()


def test_every_forecast_try_in_one_run_folder_gets_its_own_group_prefix(tmp_path):
    # Measured on the real case: the third --stage forecast in one ensemble folder
    # stopped with "invalid literal for int() with base 10: '2-'".
    from woof.hex.global_ensemble import forecast_prefix
    folder = tmp_path / "ensemble"
    assert forecast_prefix(folder) == ""
    for made, want in (("g01", "t2-"), ("t2-g01", "t3-"), ("t3-g01", "t4-")):
        (folder / made).mkdir(parents=True)
        assert forecast_prefix(folder) == want


@pytest.mark.parametrize("value", ["off", "[1, 2]"])
def test_stochastic_that_is_not_a_json_object_is_refused_before_any_mesh(tmp_path, value):
    """regional --members ... --stochastic off ran the mesh and every member's preparation (~2.5 min), then ended on
    a bare 'Expecting value' line."""
    args, _ = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path / "RUN"), "--members", "1-2",
                    "--stochastic", value)
    with pytest.raises(re_.RegionalEnsembleRefusal, match="--stochastic .* is not a JSON object") as caught:
        re_.plan_members(args)
    assert not (tmp_path / "RUN").exists() and '"member"' not in str(caught.value)


# ---------------------------------------------------------------------------
# every member's maps are drawn hour by hour while the forecast runs
# ---------------------------------------------------------------------------
CULL_ROW = "q3.96.30120.n41.50w75.00"


def _live_case(tmp_path, monkeypatch, *, products=True, ahead=False, drawn=("m003",), fail_once=(), maps_fail=()):
    """A two-member REFS region (m003, and m002 lagged 6 h with its own brand) run through the door's real stage
    loop, forecast stage, record and products pass; only the card (run_forecasts, ForecastsBeside), the first look's
    thread and the products binary are stand-ins.  The stand-in run_forecasts starts the looks as the real one does
    (global_ensemble.member_looks on the group value), so what each look would draw is what the door handed it.
    ``drawn``: members whose look rendered a frame (its receipt() names the file); ``fail_once``: members whose first
    forecast try fails; ``maps_fail``: members whose own maps fail, in a run that ends with the ensemble's maps (the
    caller starts it)."""
    import threading
    import time

    from woof.hex import first_look, forecast_door, mesh_rows, regional_door

    run = tmp_path / "RUN"
    args, _ = _args(*CASE, "--source", "rrfs-ens", "--work-dir", str(run), "--members", "3,2", "--lagged", "0,6",
                    *(() if maps_fail else ("--skip", "ensemble-products")))
    args.prepare_ahead = ahead
    args.no_products = not products
    grid = run / "mesh" / "q.grid.nc"
    base = {"start_time": "2026-12-07_00:00:00", "hours": 6, "point_deg": [41.5, -75.0], "radius_km": 220.0,
            "fine_dx_m": 3000.0, "background_km": 96.0, "forecast_args": ["--physics-suite=hrrrv5"],
            "source": {"id": "rrfs-ens"}}
    requests = []
    for key, number, cycle, lag in (("m003", 3, "2026-12-07T00", 0), ("m002-l06", 2, "2026-12-06T18", 6)):
        work = run / "members" / key
        (work / "mesh" / "q-cull.lbc").mkdir(parents=True)
        (work / "mesh" / "q.point-generate.json").write_text(json.dumps(
            {"cull": {"grid": str(grid), "row": CULL_ROW, "lbc_dir": str(work / "mesh" / "q-cull.lbc")}}))
        (work / "init").mkdir()
        (work / "init" / "init.nc").write_bytes(b"x")
        requests.append({"key": key, "row": "rrfs-ens", "member": number, "member_tag": f"m00{number}",
                         "source_cycle": cycle, "lead_hours": lag, "lag_hours": lag,
                         "valid_time": "2026-12-07_00:00:00", "boundary_source": None, "work_dir": str(work),
                         "argv": ["regional", key],
                         "plan": dict(base, member=number, cycle=cycle, lead_hours=lag,
                                      paths={"init": str(work / "init" / "init.nc")})})
    planned = {"run": str(run), "start_row": "rrfs-ens", "label": "REFS", "members": requests, "shape": {}}
    seen = {"run_forecasts": [], "beside": [], "looks": {}, "labels": {}, "products": {}}
    failing = set(fail_once)

    def mesh(args, planned, record, status):
        record.data["region"]["mesh"] = CULL_ROW
        return {"returncode": 0}

    def prep(args, planned, record, stages, status, env, ready=None, reserve_bytes=0):
        for request in planned["members"]:
            member = record.member(request["key"])
            member.update(init=request["plan"]["paths"]["init"],
                          lbc_dir=str(Path(request["work_dir"]) / "mesh" / "q-cull.lbc"))
            record.keep(request["key"])
            if ready is not None:
                ready(request)
        return {"seconds": 0.0, "members": {}}

    def forecast_argv(args, record, request, member, wanted, recentred):
        recentred[member["key"]] = None
        return ["forecast", "--mesh", CULL_ROW, "--grid", str(grid), "--init", member["init"], "--lbc-dir",
                member["lbc_dir"], "--init-source", f"REFS {member['key']}", "--start-time", member["valid_time"],
                "--hours", "6", "--out", "o", "--scratch", "s"]

    class Look:
        def __init__(self, forecast, *, grid, init, start_time, out, case, extra=(), log=None, receipt=None,
                     gate=None, **_):
            self.key = Path(forecast).name
            self.path = Path(receipt)
            seen["looks"][self.key] = {"out": Path(out), "case": case, "extra": list(extra), "receipt": self.path,
                                       "start_time": start_time, "grid": str(grid), "init": str(init)}

        def start(self):
            # The real look writes its receipt before the first frame (first_look.FirstLook.run).
            self.path.write_text(json.dumps({"schema": "gpuwm-hex.live-frames/v1", "drawn": []}))

        def finish(self):
            return {"status": "drawing"}

        def receipt(self):
            return self.path if self.key in drawn else None

    def run_forecasts(value, members, args, status, env, live=False, ensemble=None, group_size=None, prefix="",
                      mesh_kind="global", closed=None):
        seen["run_forecasts"].append(live)
        out = Path(value["paths"]["work"]) / "ensemble" / f"{prefix}g01"
        out.mkdir(parents=True, exist_ok=True)
        looks = ge.member_looks(value, members, out, len(ensemble or members), args,
                                threading.Semaphore(1)) if live else {}
        for m in members:
            (out / m["run_id"]).mkdir(exist_ok=True)
            rc = 1 if m["run_id"] in failing else 0
            failing.discard(m["run_id"])
            (out.parent / f"{prefix}g01.log").write_text("RuntimeError: the test's failed try\n" if rc else "")
            m.update(group=f"{prefix}g01", card="0", forecast=str(out / m["run_id"]), forecast_returncode=rc,
                     forecast_log=str(out.parent / f"{prefix}g01.log"))
            look = looks.get(m["run_id"])
            if look is not None:
                m["first_look"] = look.finish()
                m["live_frames"] = str(look.receipt()) if look.receipt() else None
        return {"members_per_group": 2, "cards": ["0"], "cards_per_member": 1,
                "groups": [{"group": f"{prefix}g01", "seconds": 1.0}]}

    class Beside:
        def __init__(self, value, args, status, env, ensemble, live=False, mesh_kind="global", prefix=""):
            seen["beside"].append(live)
            self.value, self.args, self.status, self.ensemble, self.live, self.prefix = (
                value, args, status, ensemble, live, prefix)
            self.members, self.began = [], time.monotonic()

        def put(self, member):
            self.members.append(member)

        def close(self):
            pass

        def join(self):
            return dict(run_forecasts(self.value, self.members, self.args, self.status, {}, live=self.live,
                                      ensemble=self.ensemble, prefix=self.prefix, mesh_kind="point-cull"),
                        prepared_ahead=True)

    def products_command(request, history, labels=()):
        seen["labels"][Path(request.out).name] = list(labels)
        return ["woof hex", "products", "--forecast", str(request.out), "--mesh", str(request.grid), "--init",
                str(request.init), "--out", str(request.out / "products"), "--simulation-start", request.start_time,
                *labels]

    def cli(argv, log, env):
        if "--ensemble" in argv:
            seen["ensemble"] = json.loads((run / "ensemble.json").read_text())
        elif argv[0] == "products":
            out = Path(argv[argv.index("--out") + 1])
            seen["products"][out.parent.name] = list(argv)
            if out.parent.name in maps_fail:
                return 1
            (out / argv[argv.index("--case") + 1]).mkdir(parents=True, exist_ok=True)
            (out / argv[argv.index("--case") + 1] / "products-manifest.json").write_text("{}")
        return 0

    monkeypatch.setattr(re_, "plan_members", lambda args: planned)
    monkeypatch.setattr(re_, "_stage_mesh", mesh)
    monkeypatch.setattr(re_, "_stage_prep", prep)
    monkeypatch.setattr(re_, "_forecast_host_reserve", lambda args, planned: 0)
    monkeypatch.setattr(re_, "_member_forecast_argv", forecast_argv)
    monkeypatch.setattr(regional_door, "_sync_mesh_rows_to_init", lambda rows, init, **_: {"n_levels": 59})
    monkeypatch.setattr(regional_door, "_init_levels", lambda init: 59)
    monkeypatch.setattr(mesh_rows, "_dimensions", lambda path: {"nCells": 30_120})
    monkeypatch.setattr(ge, "run_forecasts", run_forecasts)
    monkeypatch.setattr(ge, "ForecastsBeside", Beside)
    monkeypatch.setattr(first_look, "FirstLook", Look)
    monkeypatch.setattr(forecast_door, "products_command_for_this_install", products_command)
    monkeypatch.setattr(forecast_door, "history_files", lambda forecast: [])
    monkeypatch.setattr(ge, "_cli", cli)
    if not maps_fail:
        assert re_.run_regional_ensemble(args) == 0
    return run, args, planned, seen


def test_a_member_whose_own_maps_failed_is_not_a_missing_member(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): a region whose members' own maps all failed stopped before the
    ensemble's maps, though every forecast was there."""
    run, args, planned, seen = _live_case(tmp_path / "one", monkeypatch, maps_fail=("m003",))
    assert re_.run_regional_ensemble(args) == 0
    assert [m["outcome"] for m in seen["ensemble"]["members"]] == ["ran", "ran"]
    said = capsys.readouterr().out
    assert "2 of 2 members" in said and "failed at: m003 (products)" in said and "; missing" not in said

    run, args, planned, seen = _live_case(tmp_path / "all", monkeypatch, maps_fail=("m003", "m002-l06"))
    with pytest.raises(re_.RegionalEnsembleRefusal, match="every member's forecast is in"):
        re_.run_regional_ensemble(args)
    assert [m["outcome"] for m in seen["ensemble"]["members"]] == ["ran", "ran"]    # the ensemble's maps were drawn


def test_a_member_whose_pool_failed_keeps_its_own_maps_and_is_pooled_again(tmp_path):
    record, _ = _record(tmp_path)
    key = record.data["members"][0]["key"]
    record.member(key)["outcome"] = "ran"
    record.lose(key, "pool", "the pool's program stopped")
    assert key in [m["key"] for m in record.alive()] and record.member(key)["outcome"] == "ran"
    assert record.retry(("forecast", *re_.AFTER_FORECAST)) == [key] and record.data["missing"] == []


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize("products", [True, False])
def test_members_draw_their_maps_while_the_forecast_runs_when_the_products_stage_follows(tmp_path, monkeypatch,
                                                                                        products, ahead):
    """THE BREAKAGE (production run_cc942b74c69d0da5, woof hex 0.7.8, REFS 17 Dec 06Z m001-m003, 220 km region,
    6 h): every member's forecast ran with live=False, so the first of 2,006 maps came only after the forecast's last
    output time (705 s run, a 330 s first-map stage).  The global ensemble door asks for live draws whenever the
    products stage follows (live="products" in stages), --prepare-ahead included; so does this door now."""
    run, _args_, _planned, seen = _live_case(tmp_path, monkeypatch, products=products, ahead=ahead)
    asked = seen["beside"] if ahead else seen["run_forecasts"]
    assert asked == [products]
    assert sorted(seen["looks"]) == (["m002-l06", "m003"] if products else [])
    for key in seen["looks"]:
        # The receipt the worker waits for, written before the first frame.
        assert seen["looks"][key]["receipt"] == run / "members" / key / "live-frames.json"
        assert (run / "members" / key / "live-frames.json").is_file()


def test_a_member_tried_again_alone_draws_live_too(tmp_path, monkeypatch):
    run, _args_, _planned, seen = _live_case(tmp_path, monkeypatch, fail_once=("m002-l06",))
    assert seen["run_forecasts"] == [True, True]
    record = json.loads((run / "ensemble.json").read_text())
    member = next(m for m in record["members"] if m["key"] == "m002-l06")
    assert member["outcome"] == "ran" and member["group"] == "r1-g01" and member["live_frames"] is None


@pytest.mark.parametrize("ahead", [False, True])
def test_each_live_look_writes_the_tree_case_and_labels_of_its_member_s_full_pass(tmp_path, monkeypatch, ahead):
    """The look and the full pass write one tree: RUN/members/<key>/products/<case>, with the same words.  A look
    drawn with the global words ("Hex forecast, member m003 of 2") would title the live hours unlike the rest, and a
    case the pass does not name would make the pass ignore the receipt and draw every hour again."""
    run, _args_, _planned, seen = _live_case(tmp_path, monkeypatch, ahead=ahead)
    for key in ("m003", "m002-l06"):
        look, command = seen["looks"][key], seen["products"][key]
        # The group value's paths.work is RUN and the roster's run_id the member key: the look's tree is the pass's.
        assert look["out"] == Path(command[command.index("--out") + 1]) == run / "members" / key / "products"
        assert look["case"] == command[command.index("--case") + 1] == f"{CULL_ROW}-2026120700"
        assert look["extra"] == seen["labels"][key]
        assert look["start_time"] == command[command.index("--simulation-start") + 1]
        assert not any("Hex forecast, member" in word for word in look["extra"])
    brand = seen["looks"]["m002-l06"]["extra"]
    assert "Init REFS m002 6 Dec 2026 18Z +6h" in brand[brand.index("--brand") + 1]
    brand = seen["looks"]["m003"]["extra"]
    assert "Init REFS m003 7 Dec 2026 00Z" in brand[brand.index("--brand") + 1]


def test_the_full_pass_keeps_the_hours_the_look_made_and_the_record_carries_the_receipt(tmp_path, monkeypatch):
    """members[].live_frames in RUN/ensemble.json names the look's receipt when the look rendered a frame (else
    null); the products command takes it (--live-frames) only then, in this invocation and in a later --stage
    products that reopens the record."""
    run, args, planned, seen = _live_case(tmp_path, monkeypatch, drawn=("m003",))
    receipt = str(run / "members" / "m003" / "live-frames.json")
    command = seen["products"]["m003"]
    assert command[command.index("--live-frames") + 1] == receipt
    assert "--live-frames" not in seen["products"]["m002-l06"]
    record = {m["key"]: m for m in json.loads((run / "ensemble.json").read_text())["members"]}
    assert record["m003"]["live_frames"] == receipt and record["m002-l06"]["live_frames"] is None
    # A later invocation reopens the record and keeps the receipt for its products stage.
    assert re_.Record(run, planned, args).member("m003")["live_frames"] == receipt
    seen["products"].clear()
    args.stage = "products"
    assert re_.run_regional_ensemble(args) == 0
    command = seen["products"]["m003"]
    assert command[command.index("--live-frames") + 1] == receipt
    assert "--live-frames" not in seen["products"]["m002-l06"]
    # A receipt that is no longer on disk is not handed on.
    Path(receipt).unlink()
    seen["products"].clear()
    assert re_.run_regional_ensemble(args) == 0
    assert "--live-frames" not in seen["products"]["m003"]


def test_the_global_door_s_member_looks_keep_their_words_and_a_member_may_name_its_own(tmp_path, monkeypatch):
    import threading

    from woof.hex import first_look

    looks = {}

    class Look:
        def __init__(self, forecast, **kwargs):
            looks[Path(forecast).name] = kwargs

        def start(self):
            pass

    monkeypatch.setattr(first_look, "FirstLook", Look)
    value = {"paths": {"work": str(tmp_path), "grid": str(tmp_path / "x1.40962.grid.nc")},
             "mesh": {"id": "global-120km"}}
    member = {"run_id": "m001", "init": "/i.nc", "start_time": "2026-12-07_00:00:00"}
    args = argparse.Namespace(model_label=None, brand="WOOF Hex", view_label=None)
    ge.member_looks(value, [member], tmp_path / "g01", 2, args, threading.Semaphore(1))
    look = looks["m001"]
    # The global words, byte for byte.
    assert look["extra"] == ["--source-label", "Hex forecast, member m001 of 2", "--brand", "WOOF Hex"]
    assert look["case"] == ge.member_case(value, member) and look["case"].startswith("hex-global-120km-native-")
    assert look["out"] == tmp_path / "members" / "m001" / "products"
    assert look["receipt"] == tmp_path / "members" / "m001" / "live-frames.json"
    # A door whose full pass names other words hands them to the look.
    named = dict(member, look_case="q-2026120700", look_labels=["--brand", "WOOF Hex · Region 3 km"])
    ge.member_looks(dict(value, look_args=["--region", "r"]), [named], tmp_path / "g01", 2, args,
                    threading.Semaphore(1))
    assert looks["m001"]["case"] == "q-2026120700"
    assert looks["m001"]["extra"] == ["--brand", "WOOF Hex · Region 3 km", "--region", "r"]


# ---------------------------------------------------------------------------
# members with physics of their own (--member-physics)
# ---------------------------------------------------------------------------
def test_member_physics_are_dealt_in_turn_or_named():
    keys = ["gep01", "gep02", "gep03", "gep04"]
    assert re_.member_physics(None, keys) == {}
    assert re_.member_physics("hrrrv5,rrfs_v2_dev", keys) == {
        "gep01": "hrrrv5", "gep02": "rrfs_v2_dev", "gep03": "hrrrv5", "gep04": "rrfs_v2_dev"}
    assert re_.member_physics("gep03=mesoscale_reference,hrrrv5", keys) == {
        "gep01": "hrrrv5", "gep02": "hrrrv5", "gep03": "mesoscale_reference", "gep04": "hrrrv5"}
    with pytest.raises(re_.RegionalEnsembleRefusal, match="names gep09; the members are gep01"):
        re_.member_physics("gep09=hrrrv5,hrrrv5", keys)
    with pytest.raises(re_.RegionalEnsembleRefusal, match="no physics to gep02, gep03, gep04"):
        re_.member_physics("gep01=hrrrv5", keys)
    with pytest.raises(re_.RegionalEnsembleRefusal, match="is not SUITE or MEMBER=SUITE"):
        re_.member_physics("hrrrv5,,", keys)


def test_members_of_a_region_run_their_own_physics_on_one_mesh(tmp_path, monkeypatch):
    """A member whose physics was not the first member's was refused ("another mesh, vertical grid, physics")."""
    from woof.hex import mesh_rows, regional_door

    def plan(namespace):
        return {"point_deg": [41.5, -75.0], "radius_km": 220.0, "fine_dx_m": 3000.0, "background_km": 96.0,
                "drawn_shape": None, "mesh_row": None, "forecast_args": list(namespace.forecast_arg), "hours": 6,
                "member": None, "start_time": "2026-12-07_00:00:00", "source": {"id": namespace.source},
                "paths": {"vertical_spec": "v", "init": str(Path(namespace.work_dir) / "init" / "init.nc")}}

    monkeypatch.setattr(regional_door, "plan", plan)
    case = [word for word in CASE if "--physics-suite" not in word]
    words = [*case, "--source", "hrrr", "--work-dir", str(tmp_path), "--members", "1-6", "--member-physics",
             "hrrrv5,convection_permitting,mesoscale_reference"]
    args, _ = _args(*words)
    members = re_.plan_members(args)["members"]
    assert not [m["refused"] for m in members if m.get("refused")]
    assert [m["plan"]["forecast_args"] for m in members[:3]] == [
        ["--physics-suite=hrrrv5"], ["--physics-suite=convection_permitting"], ["--physics-suite=mesoscale_reference"]]
    # hrrrv5 has a start of its own (RUC's nine soil levels, L60); MPAS-A's two suites read one start.
    assert [m.get("start_from") for m in members] == [None, None, "mem002", "mem001", "mem002", "mem002"]
    # Two physics on one start are two forecasts with no random physics at all; two of one physics are one.
    args, _ = _args(*[w if w != "1-6" else "1-3" for w in words], "--no-sppt", "--no-skeb")
    assert not [m for m in re_.plan_members(args)["members"] if m.get("refused")]
    args, _ = _args(*words, "--no-sppt", "--no-skeb")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="needs independent SPPT/SKEB members"):
        re_.plan_members(args)
    args, _ = _args(*words, "--forecast-arg=--physics-suite=hrrrv5")
    with pytest.raises(re_.RegionalEnsembleRefusal, match="names each member's suite"):
        re_.plan_members(args)

    # The forecast stage: a plan, runtime rows and levels for each physics, on the shared mesh.
    monkeypatch.setattr(regional_door, "_sync_mesh_rows_to_init", lambda rows, init, **_: {})
    monkeypatch.setattr(regional_door, "_init_levels", lambda init: 59 if "mem001" in str(init) else 55)
    monkeypatch.setattr(mesh_rows, "_dimensions", lambda path: {"nCells": 30_120})
    args, _ = _args(*words)
    planned = re_.plan_members(args)
    record = re_.Record(tmp_path, planned, args)
    (tmp_path / "mesh").mkdir()
    (tmp_path / "mesh" / "mesh-rows.json").write_text("[]")
    shapes, rows = re_._GroupShapes(args, planned, record, {}), []
    for request in planned["members"]:
        member = record.member(request["key"])
        member.update(init=request["plan"]["paths"]["init"], lbc_dir="lbc")
        argv = ["forecast", "--mesh", CULL_ROW, "--grid", "q.grid.nc", "--init", member["init"], "--init-source", "HRRR",
                "--start-time", "2026-12-07_00:00:00", "--hours", "6", *request["plan"]["forecast_args"]]
        assert shapes.admit(member, argv)
        rows.append(shapes.roster(member, argv, {}))
    assert [row["forecast_value"]["vertical"]["n_vert_levels"] for row in rows[:3]] == [59, 55, 55]
    assert [Path(row["forecast_env"]["WOOF_HEX_MESH_ROWS"].split(":")[0]).name for row in rows[:2]] == [
        "mesh-rows.hrrrv5.json", "mesh-rows.convection_permitting.json"]
    assert record.member("mem003")["physics_suite"] == "mesoscale_reference"
    assert not record.data["missing"]


@pytest.mark.parametrize("arriving", [False, True])
def test_a_card_group_holds_members_of_one_physics(tmp_path, monkeypatch, arriving):
    import queue
    import threading

    launched = []

    def cli(argv, log, env):
        roster = json.loads(Path(argv[argv.index("--members") + 1]).read_text())
        launched.append((argv[argv.index("--physics-suite") + 1], [row["run_id"] for row in roster],
                         env["WOOF_HEX_MESH_ROWS"]))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ok\n")
        return 0

    class Status:
        def stage(self, *_, **__): pass
        def step(self, *_, **__): pass
        def note(self, *_, **__): pass

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    monkeypatch.setattr(ge, "_cli", cli)
    monkeypatch.setattr(ge, "cards_per_member", lambda *_, **__: 1)
    monkeypatch.setattr(ge, "group_limit", lambda plan, *_: 2)
    monkeypatch.setattr(ge, "member_host_bytes", lambda *_: 0)

    def value(suite, levels):
        return {"paths": {"work": str(tmp_path)}, "mesh": {"cells": 30_120, "id": "q"},
                "vertical": {"n_vert_levels": levels},
                "commands": {"forecast": ["forecast", "--mesh", "q", "--grid", "g", "--init", "i", "--hours", "6",
                                          "--physics-suite", suite, "--out", "o", "--scratch", "s"]}}

    plans = {"hrrrv5": value("hrrrv5", 59), "convection_permitting": value("convection_permitting", 55)}
    members = []
    for number in range(1, 7):
        suite = ("hrrrv5", "convection_permitting")[(number - 1) % 2]
        members.append({"run_id": f"mem{number:03d}", "member": number, "init": str(tmp_path / "init.nc"),
                        "start_time": "2026-12-07_00:00:00", "hours": 6.0, "history_from_minutes": 0,
                        "provenance": {"source": "hrrr", "source_cycle": "c", "source_member": None, "lead_hours": 0,
                                       "lag_hours": 0},
                        "forecast_physics": suite, "forecast_value": plans[suite],
                        "forecast_env": {"WOOF_HEX_MESH_ROWS": f"rows.{suite}"}})
    (tmp_path / "init.nc").write_bytes(b"x")
    args = _args(*CASE, "--source", "hrrr", "--work-dir", str(tmp_path), "--members", "1-6")[0]
    args.devices = "0"
    if arriving:
        feed, closed = queue.Queue(), threading.Event()
        for member in members:
            feed.put(member)
        closed.set()
        result = ge.run_forecasts(plans["hrrrv5"], feed, args, Status(), {}, ensemble=members, closed=closed)
    else:
        result = ge.run_forecasts(plans["hrrrv5"], members, args, Status(), {})
    assert not result["failed"]
    assert sorted(launched) == sorted([
        ("hrrrv5", ["mem001", "mem003"], "rows.hrrrv5"), ("hrrrv5", ["mem005"], "rows.hrrrv5"),
        ("convection_permitting", ["mem002", "mem004"], "rows.convection_permitting"),
        ("convection_permitting", ["mem006"], "rows.convection_permitting")])
    assert {row["physics_suite"] for row in result["groups"]} == set(plans)
