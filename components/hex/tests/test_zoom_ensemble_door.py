"""The zoom-globe ensemble door (experimental, opt-in): ``mesh-plan --global-mesh --generate --run --members SPEC``.

Before this door the zoom globe ran one member (``--member N``); ``--members`` was not a word of mesh-plan, so a zoom
ensemble was one door command per member, each building the same mesh, static, RRFS fork static and drag statistics.
"""
from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from woof.hex import device_admission, ensemble_products, global_ensemble
from woof.hex.cli import build_parser
from woof.hex.global_ensemble import ZoomEnsemble, ZoomEnsembleRefusal, zoom_ensemble_door
from woof.hex.init_sources import Cycle, load_table, resolve_source

POINT = ["mesh-plan", "--global-mesh", "--point", "35.5,-97.5", "--fine-dx-m", "3000", "--radius-km", "150",
         "--background-km", "96", "--card", "32gb"]


def parse(*words):
    return build_parser("mesh-plan").parse_args([*POINT, *words])


def door(tmp_path, *words):
    arguments = parse("--generate", "--run", "--out-dir", str(tmp_path / "run"), "--source", "gefs",
                      "--cycle", "2026-12-09T00", "--hours", "3", *words)
    return arguments, zoom_ensemble_door(arguments)


def test_mesh_plan_takes_members_and_the_one_member_door_is_unchanged(tmp_path):
    # Fails before: mesh-plan had no --members (argparse exits 2).
    arguments, zoom = door(tmp_path, "--members", "0-4")
    assert isinstance(zoom, ZoomEnsemble) and arguments.members == "0-4"
    one = parse("--generate", "--run", "--out-dir", str(tmp_path / "one"), "--source", "gefs", "--member", "3")
    assert zoom_ensemble_door(one) is None
    assert (one.members, one.lagged, one.members_per_card, one.init_jobs) == (None, None, "auto", "auto")


@pytest.mark.parametrize("words, said", [
    (("--lagged", "0,6"), "--lagged"),
    (("--members-per-card", "2"), "--members-per-card"),
    (("--init-jobs", "4"), "--init-jobs"),
    (("--stochastic-seed", "7"), "--stochastic-seed"),
    (("--prepare-ahead",), "--prepare-ahead"),
])
def test_an_ensemble_word_without_members_is_refused_not_ignored(tmp_path, words, said):
    arguments = parse("--generate", "--run", "--out-dir", str(tmp_path), *words)
    with pytest.raises(ZoomEnsembleRefusal, match=said):
        zoom_ensemble_door(arguments)


@pytest.mark.parametrize("words, said", [
    (("--plan-only",), "--plan-only prices one member"),
    (("--member", "3"), "excludes --member 3"),
    (("--staged", "/x"), "--staged holds one start"),
    (("--forecast-arg=--samehost-devices=0,1",), "--cards-per-member"),
    (("--members-per-card", "0"), "positive integer or auto"),
    (("--stochastic", "[1]"), "JSON object"),
])
def test_members_on_a_road_that_runs_no_ensemble_is_refused(tmp_path, words, said):
    arguments = parse("--generate", "--run", "--out-dir", str(tmp_path), "--members", "0-4", *words)
    with pytest.raises(ZoomEnsembleRefusal, match=said):
        zoom_ensemble_door(arguments)
    without_run = parse("--generate", "--out-dir", str(tmp_path), "--members", "0-4")
    with pytest.raises(ZoomEnsembleRefusal, match="is a run"):
        zoom_ensemble_door(without_run)


def test_plan_names_each_gefs_member_its_clock_and_its_own_start(tmp_path):
    table = load_table()
    _, zoom = door(tmp_path, "--members", "0-2", "--lagged", "0,6")
    members = zoom.plan(table, resolve_source(table, "gefs"), Cycle.parse("2026-12-09T00"), 0)
    assert [m["key"] for m in members] == ["gec00", "gep01", "gep02", "gec00-l06", "gep01-l06", "gep02-l06"]
    lagged = zoom.member("gep02-l06")
    assert (lagged["member"], lagged["source_cycle"], lagged["lead_hours"], lagged["start_time"]) == (
        2, "2026-12-08T18", 6, "2026-12-09_00:00:00")
    assert zoom.member("gec00")["word"] == "--member" and zoom.member("gec00")["member"] == 0
    # Every member its own start, in its own folder; the run ids are the keys (stochastic identities hash them).
    assert len(zoom.inputs) == 6
    assert lagged["init"] == str(tmp_path / "run" / "members" / "gep02-l06" / "init" / "init.nc")
    assert not zoom.missing


def test_a_member_the_row_does_not_post_is_refused_by_name_and_the_rest_are_planned(tmp_path):
    table = load_table()
    _, zoom = door(tmp_path, "--members", "1-2", "--lagged", "0,3")
    # GEFS posts 00/06/12/18Z: a 3 h lag selects 21Z, which no member has.
    zoom.plan(table, resolve_source(table, "gefs"), Cycle.parse("2026-12-09T00"), 0)
    assert [m["key"] for m in zoom.alive()] == ["gep01", "gep02"]
    assert [(m["key"], m["stage"]) for m in zoom.missing] == [("gep01-l03", "plan"), ("gep02-l03", "plan")]
    assert "unpublished cycle" in zoom.missing[0]["reason"]
    _, only = door(tmp_path / "b", "--members", "1-2", "--lagged", "3")
    with pytest.raises(ZoomEnsembleRefusal, match="every member"):
        only.plan(table, resolve_source(table, "gefs"), Cycle.parse("2026-12-09T00"), 0)


def test_a_row_without_members_runs_generated_identities_on_one_shared_start(tmp_path):
    table = load_table()
    arguments = parse("--generate", "--run", "--out-dir", str(tmp_path / "run"), "--source", "gfs",
                      "--cycle", "2026-12-09T00", "--hours", "3", "--members", "1-3")
    zoom = zoom_ensemble_door(arguments)
    members = zoom.plan(table, resolve_source(table, "gfs"), Cycle.parse("2026-12-09T00"), 0)
    assert [m["key"] for m in members] == ["mem001", "mem002", "mem003"]
    assert len(zoom.inputs) == 1 and {m["init"] for m in members} == {
        str(tmp_path / "run" / "inits" / "gfs-2026-12-09T00-f000" / "init" / "init.nc")}
    assert all(m["word"] is None and m["provenance"]["generated_member"] == n for n, m in enumerate(members, 1))
    off = parse("--generate", "--run", "--out-dir", str(tmp_path / "off"), "--source", "gfs", "--cycle",
                "2026-12-09T00", "--members", "1-3", "--stochastic", '{"sppt": false, "skeb": false}')
    with pytest.raises(ZoomEnsembleRefusal, match="repeat one forecast"):
        zoom_ensemble_door(off).plan(table, resolve_source(table, "gfs"), Cycle.parse("2026-12-09T00"), 0)


def test_a_vr_globe_reads_no_uniform_globe_co_tenancy_row():
    # The breakage: as "global" a 92,818-cell zoom member read the uniform rows (3 a 32 GB card).
    card = 32 * 1024**3
    kwargs = dict(cells=92_818, levels=55, card_bytes=card, free_bytes=card, solo_required_bytes=10 << 30)
    assert device_admission.co_tenancy_limits(mesh_kind="global", **kwargs)[0] == 3
    assert device_admission.co_tenancy_limits(mesh_kind=global_ensemble.ZOOM_MESH_KIND, **kwargs)[0] == 1
    value = {"mesh": {"cells": 92_818}, "vertical": {"n_vert_levels": 59}, "commands": {"forecast": ["forecast"]}}
    args = Namespace(members_per_card="auto", devices=None)
    original = global_ensemble.memory_group_limit
    global_ensemble.memory_group_limit = lambda *a, **k: pytest.fail("a table limit of 1 needs no card probe")
    try:
        import woof.hex.global_door as global_door
        saved = global_door._visible_cards
        global_door._visible_cards = lambda: [card]
        try:
            assert global_ensemble.group_limit(value, args, mesh_kind="vr-globe") == 1
        finally:
            global_door._visible_cards = saved
    finally:
        global_ensemble.memory_group_limit = original


def test_first_look_takes_the_zoom_region_views_and_nothing_else_changes(tmp_path, monkeypatch):
    seen = []

    class Look:
        def __init__(self, *a, **k):
            seen.append(k["extra"])

        def start(self):
            pass

    import woof.hex.first_look as first_look
    monkeypatch.setattr(first_look, "FirstLook", Look)
    monkeypatch.setattr(global_ensemble, "member_case", lambda value, m: "case")
    value = {"paths": {"work": str(tmp_path), "grid": "g.nc"}}
    member = {"run_id": "gep01", "key": "gep01", "init": "i.nc", "start_time": "2026-12-09_00:00:00"}
    args = Namespace(model_label=None, brand=None, view_label=None)
    global_ensemble.member_looks(value, [member], tmp_path, 2, args, None)
    global_ensemble.member_looks({**value, "look_args": ["--region", "ok=region:35,-97,600,600"]}, [member],
                                 tmp_path, 2, args, None)
    assert seen[0] == ["--source-label", "Hex forecast, member gep01 of 2"]
    assert seen[1] == [*seen[0], "--region", "ok=region:35,-97,600,600"]


def test_the_first_start_builds_the_mesh_only_files_and_every_other_start_reads_them(tmp_path):
    table = load_table()
    _, zoom = door(tmp_path, "--members", "1-4", "--init-jobs", "3")
    zoom.plan(table, resolve_source(table, "gefs"), Cycle.parse("2026-12-09T00"), 0)
    used = {}

    def stage(argv, name, folder, reap_after=None):
        out = Path(argv[argv.index("--out-dir") + 1])
        if "--from-decoded" in argv:
            out.mkdir(parents=True, exist_ok=True)
            (out / "init.nc").write_bytes(b"init")
            used[out.parent.name] = argv[argv.index("--static") + 1]
            if out.parent.name == "gep01":
                (out / "init.nc.rrfs-static.nc").write_bytes(b"fork static")
                (out / "ugwp_oro_data.nc").write_bytes(b"drag")
        return {"returncode": 0, "wall_seconds": 0.1, "log": str(folder / f"{name}.log")}

    zoom._stage = stage
    zoom.start(["python", "-m", "woof.hex.cli"], ["--jobs", "8"], {})
    zoom.static_built(tmp_path / "mesh.grid.nc", tmp_path / "mesh.static.nc", tmp_path / "v.json")
    zoom.wait_prepared()
    shared = str(tmp_path / "run" / "members" / "gep01" / "init" / "init.nc.rrfs-static.nc")
    assert used["gep01"] == str(tmp_path / "mesh.static.nc")
    assert {used[key] for key in ("gep02", "gep03", "gep04")} == {shared}
    assert zoom.shared["gsl_drag_file"].endswith("gep01/init/ugwp_oro_data.nc")
    record = json.loads((tmp_path / "run" / "ensemble.json").read_text())
    assert record["schema"] == "gpuwm-hex.zoom-ensemble/v1" and record["missing"] == []


def test_a_member_whose_start_fails_twice_is_missing_with_its_reason_and_the_rest_go_on(tmp_path):
    table = load_table()
    _, zoom = door(tmp_path, "--members", "1-3")
    zoom.plan(table, resolve_source(table, "gefs"), Cycle.parse("2026-12-09T00"), 0)

    def stage(argv, name, folder, reap_after=None):
        out = Path(argv[argv.index("--out-dir") + 1])
        log = folder / f"{name}.log"
        folder.mkdir(parents=True, exist_ok=True)
        if out.parent.name == "gep02" and "--stop-after" in argv:
            log.write_text("woof hex: GEFS gep02 f000 is not posted (HTTP 404)\n")
            return {"returncode": 1, "wall_seconds": 0.1, "log": str(log)}
        if "--from-decoded" in argv:
            out.mkdir(parents=True, exist_ok=True)
            (out / "init.nc").write_bytes(b"init")
        return {"returncode": 0, "wall_seconds": 0.1, "log": str(log)}

    zoom._stage = stage
    zoom.start(["python"], [], {})
    zoom.static_built(tmp_path / "g", tmp_path / "s", tmp_path / "v")
    zoom.wait_prepared()
    assert zoom.missing == [{"key": "gep02", "stage": "decode",
                             "reason": "woof hex: GEFS gep02 f000 is not posted (HTTP 404)"}]
    assert [m["key"] for m in zoom.alive()] == ["gep01", "gep03"]
    assert zoom.inputs["gefs-2026-12-09T00-f000-gep02"]["retried"][0]["stage"] == "decode"


def test_ensemble_maps_read_the_zoom_record(tmp_path):
    forecast = tmp_path / "ensemble" / "g01" / "gep01"
    forecast.mkdir(parents=True)
    (tmp_path / "ensemble.json").write_text(json.dumps({
        "schema": "gpuwm-hex.zoom-ensemble/v1", "source": "gefs",
        "members": [{"key": "gep01", "run_id": "gep01", "outcome": "ran", "forecast": str(forecast)},
                    {"key": "gep02", "run_id": "gep02", "outcome": "missing"}],
        "missing": [{"key": "gep02", "stage": "decode", "reason": "not posted"}]}))
    record, ran, missing = ensemble_products.read_ensemble(tmp_path)
    assert [ensemble_products.member_key(r) for r in ran] == ["gep01"]
    assert ensemble_products.missing_reason(missing[0], record) == {"key": "gep02", "stage": "decode",
                                                                    "reason": "not posted"}


def test_view_windows_come_from_the_first_member_products_manifest(tmp_path):
    zoom = ZoomEnsemble(Namespace(out_dir=tmp_path))
    manifest = tmp_path / "products-manifest.json"
    manifest.write_text(json.dumps({"views": [
        {"view": "global", "window": "latlon:-90,90,-180,179.8,0.2", "rc": 0},
        {"view": "refined-core", "window": "mesh", "rc": 0},
        {"view": "refined-context", "window": "lambert:35.5,-97.5,1.0,1400,980,30.5,40.5,-97.5", "rc": 0},
        {"view": "tropical-cyclone", "window": "region:1,1,1,1", "rc": 0}]}))
    zoom.members = [{"key": "gep01", "products": str(manifest)}]

    class Done:
        def result(self):
            return None

    windows = zoom._view_windows({"gep01": Done()})
    assert list(windows) == ["refined-core", "refined-context", "global"]
    assert windows["refined-core"] == "mesh"


def _blend(tmp_path, source, *words):
    arguments = parse("--generate", "--run", "--out-dir", str(tmp_path / "run"), "--source", source,
                      "--cycle", "2026-12-09T00", "--hours", "3", *words)
    return zoom_ensemble_door(arguments)


def test_blend_members_take_the_half_that_has_members(tmp_path):
    table = load_table()
    refs = _blend(tmp_path, "refs-gfs", "--members", "1-3")
    refs.plan(table, resolve_source(table, "refs-gfs"), Cycle.parse("2026-12-09T00"), 0)
    assert [(m["key"], m["word"], m["member"], m["row"]) for m in refs.members] == [
        ("m001", "--member", 1, "refs-gfs"), ("m002", "--member", 2, "refs-gfs"), ("m003", "--member", 3, "refs-gfs")]
    outside = _blend(tmp_path / "o", "hrrr-gefs", "--members", "0-1")
    outside.plan(table, resolve_source(table, "hrrr-gefs"), Cycle.parse("2026-12-09T00"), 0)
    assert [(m["key"], m["word"]) for m in outside.members] == [("gec00", "--outside-member"),
                                                                ("gep01", "--outside-member")]
    twice = _blend(tmp_path / "t", "hrrr-gefs", "--members", "0-1", "--outside-member", "5")
    with pytest.raises(ZoomEnsembleRefusal, match="name them in --members"):
        twice.plan(table, resolve_source(table, "hrrr-gefs"), Cycle.parse("2026-12-09T00"), 0)


def test_a_blend_with_two_ensemble_halves_needs_the_other_half_member_once(tmp_path):
    table = load_table()
    bare = _blend(tmp_path, "refs-gefs", "--members", "1-2")
    with pytest.raises(ZoomEnsembleRefusal, match="every member"):
        bare.plan(table, resolve_source(table, "refs-gefs"), Cycle.parse("2026-12-09T00"), 0)
    paired = _blend(tmp_path / "p", "refs-gefs", "--members", "1-2", "--outside-member", "3")
    paired.plan(table, resolve_source(table, "refs-gefs"), Cycle.parse("2026-12-09T00"), 0)
    assert [m["key"] for m in paired.alive()] == ["m001", "m002"]


def test_the_record_says_a_member_ran_the_moment_its_forecast_ends(tmp_path, monkeypatch):
    # The breakage (queue box, 10 Dec 2026): a run stopped at its card's wind-down had three finished forecasts and its
    # ensemble.json still called all five missing, because "ran" was written only after the last member.
    import time as _time
    table = load_table()
    _, zoom = door(tmp_path, "--members", "1-2")
    zoom.plan(table, resolve_source(table, "gefs"), Cycle.parse("2026-12-09T00"), 0)
    zoom.stages["prepare"] = {}

    class Status:
        def __getattr__(self, name):
            return lambda *a, **k: None

    zoom.status = Status()
    seen = {}

    def fake_run_forecasts(value, members, args, status, env, live=False, ensemble=None, group_size=None, prefix="",
                           mesh_kind="global"):
        import os as _os
        seen["threads"] = _os.environ.get("RAYON_NUM_THREADS")
        seen["live_draws"] = global_ensemble.LIVE_DRAWS
        seen["forecast_threads"] = env.get("RAYON_NUM_THREADS")
        members[0].update(forecast_returncode=0, forecast=str(tmp_path / "f1"), group="g01")
        _time.sleep(2.5)
        record = json.loads((tmp_path / "run" / "ensemble.json").read_text())
        seen.update({m["key"]: m["outcome"] for m in record["members"]})
        members[1].update(forecast_returncode=0, forecast=str(tmp_path / "f2"), group="g02")
        return {"groups": [{"group": "g01", "seconds": 1.0}, {"group": "g02", "seconds": 1.0}], "members_per_group": 1,
                "cards_per_member": 1, "cards": ["0"], "cards_unused": []}

    monkeypatch.setattr(global_ensemble, "run_forecasts", fake_run_forecasts)
    monkeypatch.setattr(zoom, "_member_products", lambda *a, **k: None)
    monkeypatch.setattr(zoom, "_view_windows", lambda drawn: {})
    monkeypatch.setattr(zoom, "_ensemble_products", lambda windows: {})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("RAYON_NUM_THREADS", "176")
    monkeypatch.setattr(global_ensemble, "LIVE_DRAWS", "auto")
    monkeypatch.setattr(global_ensemble.os, "sched_getaffinity", lambda pid: set(range(192)))
    zoom.env = {"RAYON_NUM_THREADS": "176"}
    zoom.run({"paths": {"work": str(tmp_path / "run")}})
    # One card queue: one live draw and one maps pass, each on half the cores; the forecasts keep the caller's 176.
    assert (seen.pop("threads"), seen.pop("live_draws"), seen.pop("forecast_threads")) == ("96", "1", "176")
    assert zoom.stages["drawing"] == {"card_queues": 1, "live_draws": 1, "maps_passes": 1, "threads_per_draw": 96,
                                      "cores": 192}
    import os as _os
    assert _os.environ["RAYON_NUM_THREADS"] == "176" and global_ensemble.LIVE_DRAWS == "auto"
    assert seen == {"gep01": "ran", "gep02": "missing"}
    assert [m["outcome"] for m in zoom.members] == ["ran", "ran"]


def test_zoom_queue_help_describes_behavior_with_or_without_the_flag(capsys):
    import inspect

    assert "closed" in inspect.signature(global_ensemble.run_forecasts).parameters
    with pytest.raises(SystemExit) as result:
        parse("--help")
    assert result.value.code == 0
    assert "zoom ensembles already queue ready members" in " ".join(capsys.readouterr().out.split())
