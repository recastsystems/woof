"""The moving ensemble must not reuse identity, clocks, or mesh covariances."""
import json
from pathlib import Path

import pytest

from woof.hex.cli import build_parser
from woof.hex.moving_members import (
    ROSTER_SCHEMA, MovingCaseError, moving_roster, moving_ensemble_products, stage_case,
)

CASES = Path(__file__).parents[1] / "verification/moving48/cases"


@pytest.fixture(autouse=True)
def _every_card_is_visible(monkeypatch):
    """The doors here name card 3; a card lease shows the tests one card, and --devices indexes the visible ones."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


@pytest.fixture
def prepared(tmp_path):
    case = CASES / "tc-wp-2025110812.json"
    stage = tmp_path / "prepared"
    stage.mkdir()
    (stage / "stage.json").write_text(json.dumps(dict(source="gfs", cycle="2025-11-08T12")))
    member = dict(name="start", dt_seconds=18.75, center_deg=[13.3, 128.3])
    for key in ("grid", "static", "init", "mesh_rows"):
        path = stage / key
        path.write_bytes(key.encode())
        member[key] = str(path)
    (stage / "family.json").write_text(json.dumps([member]))
    return case, stage


def manifest(tmp_path, rows, **extra):
    path = tmp_path / "roster.json"
    path.write_text(json.dumps(dict(schema=ROSTER_SCHEMA, members=rows, **extra)))
    return path


def test_front_door_defaults_are_eight_members_without_changing_forecast_defaults():
    args = build_parser().parse_args(["moving-ensemble", "--case", "c", "--casedir", "d",
                                     "--out", "o", "--hours", "6"])
    assert args.count == 8 and args.seed is None    # made from the case's start time
    assert args.handler.__name__ == "run_moving_ensemble"


def test_default_roster_pins_source_and_preserves_stochastic_identity(prepared):
    case, stage = prepared
    rows = moving_roster(case, stage)
    assert len(rows) == 8
    assert len({r["stochastic"]["member"] for r in rows}) == 8
    assert all(r["stochastic"]["sppt"] and r["stochastic"]["skeb"] for r in rows)
    assert all(r["weight"] == .125 for r in rows)
    assert {r["physics"] for r in rows} == {"thompson-radii-off", "thompson-radii-on"}   # the case names no physics
    assert len({r["provenance"]["init_sha256"] for r in rows}) == 1
    assert all(r["provenance"]["cycle"] == "2025-11-08T12" for r in rows)


def test_source_member_and_enabled_forcing_are_separate_provenance(prepared, tmp_path):
    case, stage = prepared
    (stage / "stage.json").write_text(json.dumps(dict(
        source="gefs", source_member=3, cycle="2025-11-08T12")))
    rows = moving_roster(case, stage, count=2, manifest=manifest(tmp_path, [
        dict(id="a", forecast_flags=["--physics", "config_microp_scheme=mp_wsm6"]),
        dict(id="b", forecast_flags=["--physics", "config_microp_scheme=mp_thompson"])],
        stochastic=dict(sppt=False, skeb=False)))
    assert all(r["provenance"]["source_member"] == 3 for r in rows)
    assert all(r["provenance"]["perturbation"] == dict(sppt=False, skeb=False) for r in rows)


def source_case(tmp_path, member=3, source="gefs"):
    body = json.loads((CASES / "tc-wp-2025110812.json").read_text())
    body.update(init_source=source, init_member=member)
    path = tmp_path / "source-case.json"
    path.write_text(json.dumps(body))
    return path


def test_stage_selects_and_caches_the_table_declared_source_member(tmp_path, monkeypatch):
    from woof.hex import init_sources
    case = source_case(tmp_path)
    acquired = []

    def acquire(plans, *args, **kwargs):
        acquired.extend(plans)
        return [dict(file=str(tmp_path / p.filename)) for p in plans]

    met = tmp_path / "met"
    met.write_text("decoded fixture")
    monkeypatch.setattr(init_sources, "acquire", acquire)
    monkeypatch.setattr(init_sources, "resolve_writer", lambda _: "unused")
    monkeypatch.setattr(init_sources, "resolve_vtable", lambda _: "unused")
    monkeypatch.setattr(init_sources, "decode", lambda *args: dict(met=str(met)))
    stage = stage_case(case, tmp_path / "prepared", log=lambda _: None)
    assert acquired and all("gep03" in p.url for p in acquired)
    assert stage["source_member"] == 3
    acquired.clear()
    assert stage_case(case, tmp_path / "prepared", log=lambda _: None) == stage
    assert acquired == []


@pytest.mark.parametrize("lead", [0, 6])
def test_gfs_stage_from_a_forecast_hour_or_without_its_donor_keeps_cold_soil(tmp_path, monkeypatch, lead):
    # A GFS moving case from a later hour (its donor is analysis-only), or one whose archive lacks the donor, stages
    # without it and initializes without a donor instead of refusing (WOOF 0.4.10 candidate canary, 2026-10-31).
    from woof.hex import init_sources
    body = json.loads((CASES / "tc-wp-2025110812.json").read_text())
    body.update(init_source="gfs", init_lead_hours=lead)
    case = tmp_path / "gfs-case.json"
    case.write_text(json.dumps(body))
    roles = []

    def acquire(plans, *args, **kwargs):
        roles.extend(p.role for p in plans)
        if any(p.role == "cold-soil-donor" for p in plans):
            init_sources._refuse("gfs.t12z.sfcanl.nc: no address has it (HTTP 404).")
        return [dict(role=p.role, file=str(tmp_path / p.filename), sha256="0") for p in plans]

    met = tmp_path / "met"
    met.write_text("decoded fixture")
    monkeypatch.setattr(init_sources, "acquire", acquire)
    monkeypatch.setattr(init_sources, "resolve_writer", lambda _: "unused")
    monkeypatch.setattr(init_sources, "resolve_vtable", lambda _: "unused")
    monkeypatch.setattr(init_sources, "decode", lambda *args: dict(met=str(met)))
    stage = stage_case(case, tmp_path / "prepared", log=lambda _: None)
    assert ("cold-soil-donor" in roles) == (lead == 0)
    flags = init_sources.cold_soil_init_flags(stage.get("products", []), init_sources.resolve_source(
        init_sources.load_table(), "gfs").get("cold_soil"))
    assert flags == []


@pytest.mark.parametrize("previous", [
    dict(source="gefs", source_member=2, cycle="2025-11-08_12:00:00"),
    dict(source="gfs", cycle="2025-11-08_12:00:00"),
    dict(source="gefs", source_member=3, cycle="2025-11-08_06:00:00"),
])
def test_restage_cannot_relabel_prepared_initial_conditions(tmp_path, previous):
    case = source_case(tmp_path)
    folder = tmp_path / "prepared"
    folder.mkdir()
    path = folder / "stage.json"
    original = json.dumps(previous)
    path.write_text(original)
    (folder / "family.json").write_text("[]")
    with pytest.raises(MovingCaseError, match="initial conditions cannot be mislabeled"):
        stage_case(case, folder)
    assert path.read_text() == original


@pytest.mark.parametrize("member", [True, -1, 3.0, "3"])
def test_stage_rejects_noninteger_member_before_fetch(tmp_path, member):
    with pytest.raises(MovingCaseError, match="nonnegative integer"):
        stage_case(source_case(tmp_path, member), tmp_path / "prepared")


@pytest.mark.parametrize("source,member,match", [
    ("gefs", None, "is an ensemble"),
    ("gefs", 31, "outside.*declared members"),
    ("gfs", 3, "declares no members"),
])
def test_source_table_admission_runs_before_cached_stage_reuse(tmp_path, source, member, match):
    from woof.hex.init_sources import InitSourceRefusal
    case = source_case(tmp_path, member, source)
    folder = tmp_path / "prepared"
    folder.mkdir()
    met = folder / "met"
    met.write_text("cached fixture")
    (folder / "stage.json").write_text(json.dumps(dict(
        source=source, source_member=member, cycle="2025-11-08_12:00:00", met=str(met))))
    with pytest.raises(InitSourceRefusal, match=match):
        stage_case(case, folder)


def test_default_roster_admits_shared_member_forcing(prepared):
    from woof.hex.drivers.fullstep_lts_forecast_v841 import require_stochastic_support
    case, stage = prepared
    for row in moving_roster(case, stage):
        require_stochastic_support(row['stochastic'])


def test_weighted_member_selection_is_explicit_and_order_independent(prepared, tmp_path):
    case, stage = prepared
    a = moving_roster(case, stage, manifest=manifest(tmp_path, [
        dict(id="a", weight=16), dict(id="b", weight=6)]), count=2)
    b = moving_roster(case, stage, manifest=manifest(tmp_path, [
        dict(id="b", weight=6), dict(id="a", weight=16)]), count=2)
    assert {r["id"]: r["stochastic"] for r in a} == {r["id"]: r["stochastic"] for r in b}
    assert a[0]["weight"] == pytest.approx(16/22)


@pytest.mark.parametrize("change,match", [
    (dict(id="../escape"), "unsafe"),
    (dict(weight=0), "weight"),
    (dict(weight=float("nan")), "weight"),
    (dict(forecast_flags=["--out=other"]), "controller"),
    (dict(forecast_flags=["--stochastic", "{}"]), "controller"),
    (dict(forecast_flags=["--dt", "1"]), "controller"),
    (dict(forecast_flags=["--receipt", "other.json"]), "controller"),
    (dict(forecast_flags=["--no-fullstep-local-timestep"]), "controller"),
    (dict(forecast_flags=["--hour", "1"]), "invalid forecast"),
    (dict(forecast_flags="--physics x"), "argv"),
    (dict(stochastic=dict(member=1)), "identity"),
])
def test_bad_rosters_fail_before_forecast_or_output_creation(prepared, tmp_path, change, match):
    case, stage = prepared
    with pytest.raises(MovingCaseError, match=match):
        moving_roster(case, stage, manifest=manifest(tmp_path, [dict({"id": "a"}, **change), dict(id="b")]), count=2)


def test_wrong_source_clock_is_rejected(prepared):
    case, stage = prepared
    (stage / "stage.json").write_text(json.dumps(dict(source="gfs", cycle="2025-11-08T06")))
    with pytest.raises(MovingCaseError, match="cycle"):
        moving_roster(case, stage)


def test_dateline_mean_missing_fix_and_weighted_intensity_do_not_hide_members(tmp_path):
    rows = []
    for name, lon, pressure, weight, good in [
        ("a", 179., 980., .6, True), ("b", -179., 1000., .3, True),
        ("c", 0., 0., .1, False),
    ]:
        root = tmp_path / name
        root.mkdir()
        (root / "controller.json").write_text(json.dumps(dict(frames=[
            dict(model_seconds=3600, fix=dict(ok=good, lat=0., lon=lon,
                mslp_min_hpa=pressure, vmax10_ms=None))])))
        rows.append(dict(id=name, weight=weight, out=str(root)))
    product = moving_ensemble_products(rows, tmp_path)
    lead = product["leads"][0]
    assert abs(lead["lon"]) > 179
    assert lead["fixes"] == 2 and lead["members_expected"] == 3
    assert lead["included_weight"] == pytest.approx(.9)
    assert 100 < lead["track_rms_km"] < 110
    assert lead["mslp_min_hpa"]["p50"] == 980
    assert lead["vmax10_ms"]["count"] == 0
    assert lead["vmax10_ms"]["p50"] is None


def test_identical_disabled_perturbation_branches_are_not_counted_twice(prepared, tmp_path):
    case, stage = prepared
    with pytest.raises(MovingCaseError, match="duplicate a forecast"):
        moving_roster(case, stage, manifest=manifest(tmp_path, [dict(id="a"), dict(id="b")],
            stochastic=dict(sppt=False, skeb=False)), count=2)


def test_missing_entire_member_remains_in_expected_count(tmp_path):
    root = tmp_path / "a"
    root.mkdir()
    (root / "controller.json").write_text(json.dumps(dict(frames=[
        dict(model_seconds=3600, fix=dict(ok=True, lat=10., lon=20.,
             mslp_min_hpa=990., vmax10_ms=20.))])))
    product = moving_ensemble_products([dict(id="a", weight=.5, out=str(root)),
        dict(id="b", weight=.5, out=str(tmp_path / "absent"))], tmp_path)
    assert product["leads"][0]["members_expected"] == 2
    assert product["leads"][0]["fixes"] == 1
    assert product["leads"][0]["included_weight"] == .5


def test_large_finite_weights_preserve_positive_normalized_mass(prepared, tmp_path):
    case, stage = prepared
    rows = moving_roster(case, stage, manifest=manifest(tmp_path, [
        dict(id="a", weight=1e308), dict(id="b", weight=1e308)]), count=2)
    assert [r["weight"] for r in rows] == [.5, .5]


@pytest.mark.parametrize("cycle", ["2025-11-08_12:00:00", "2025-11-08T12", "2025110812"])
def test_native_stage_cycle_and_case_clock_compare_as_instants(prepared, cycle):
    case, stage = prepared
    (stage / "stage.json").write_text(json.dumps(dict(source="gfs", cycle=cycle)))
    rows = moving_roster(case, stage)
    assert all(r["provenance"]["cycle"] == cycle for r in rows)


def test_native_track_plume_retains_missing_member_fixes_and_valid_clock(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from woof.hex import moving_members, render_door

    renderer = tmp_path / "rw_wrfbatch"
    renderer.write_bytes(b"test-only native invocation substitute")
    monkeypatch.setitem(sys.modules, "woof", NS(rustwx=NS(renderer_env=lambda: {})))
    monkeypatch.setattr(render_door, "resolve_renderer_exe", lambda: renderer)
    monkeypatch.setattr(render_door, "resolve_basemap_dir", lambda _: tmp_path)
    monkeypatch.setattr(render_door, "renderer_environment", lambda _: {})
    def execute(command, **kwargs):
        Path(command[-1]).write_bytes(b"test-only picture substitute")
        return NS(returncode=0, stdout="RENDERED", stderr="")
    monkeypatch.setattr(moving_members.subprocess, "run", execute)
    product = dict(members=[dict(id="a", weight=.25), dict(id="b", weight=.75)], tracks=[
        dict(id="a", seconds=0, ok=True, lat=10., lon=20., mslp_min_hpa=980., vmax10_ms=25.),
        dict(id="a", seconds=1800, ok=False)])
    moving_members.render_moving_tracks(product, tmp_path, "2025-11-08_12:00:00")
    native = json.loads((tmp_path / "native-tracks.json").read_text())
    assert native["tracks"][0]["fixes"][0] == dict(valid="2025-11-08T12:00:00+00:00",
        lat=10., lon=20., mslp_pa=98000., max_wind10_ms=25.)
    assert native["tracks"][0]["fixes"][1] is None
    assert native["tracks"][1]["fixes"] == [None, None]
    assert native["tracks"][1]["weight"] == .75
    receipt = json.loads((tmp_path / "track-render-receipt.json").read_text())
    assert receipt["command"][1] == "--tc-track-plume"
    assert receipt["wrapper"] == "woof.rustwx"



def test_member_raw_waits_for_a_slow_product_stage(tmp_path):
    """A passed member's grid stays while its detached product stage still draws."""
    import subprocess
    import sys
    from woof.hex.moving_members import retire_member_raw
    run = tmp_path / "member-005" / "run"
    segments = []
    for index in range(2):
        segment = run / f"segment-00{index}"
        (segment / "fc").mkdir(parents=True)
        segments.append(dict(path=str(segment), rc=0))
    (run / "controller.json").write_text(json.dumps(dict(segments=segments)))
    grid = run / "members" / "mn02550e27700.grid.nc"
    grid.parent.mkdir()
    grid.write_bytes(b"0" * 2048)
    first, last = (Path(s["path"]) / "fc" for s in segments)
    (first / "products.log").write_text("PRODUCTS done maps=319 point_pictures=2 failed_views=none\n")
    (last / "products.log").write_text("PRODUCTS view=global window=global\n")
    slow = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)",
                             "products", "--forecast", str(last)])
    try:
        assert retire_member_raw(run, min_bytes=1) is None
        assert grid.is_file()
    finally:
        slow.kill()
        slow.wait()
    (last / "products.log").write_text("PRODUCTS done maps=43 point_pictures=1 failed_views=none\n")
    deleted = retire_member_raw(run, min_bytes=1)
    assert [d["path"] for d in deleted] == [str(grid)] and not grid.exists()


def test_retire_member_raw_is_a_front_door_option():
    args = build_parser().parse_args(["moving-ensemble", "--case", "c", "--casedir", "d",
                                     "--out", "o", "--hours", "6", "--retire-member-raw"])
    assert args.retire_member_raw


# ------------------------------------------------------------------- the ensemble's own maps, on a window that stands still


def _moving_run(tmp_path, names=("a", "b"), failed=()):
    """A finished moving-ensemble folder: each member started on one mesh, moved after an hour to another, and wrote the
    hour of the move on both."""
    root = tmp_path / "ensemble"
    rows = []
    for number, name in enumerate(names):
        run = root / name / "run"
        prepared = tmp_path / "prepared" / name
        prepared.mkdir(parents=True)
        members, segments = {}, []
        for index, (centre, hours) in enumerate(((13.0, (0, 1)), (14.5 + number, (1, 2)))):
            member = f"m{index}"
            grid, init = prepared / f"{member}.grid.nc", prepared / f"{member}.init.nc"
            grid.write_bytes(f"{name}{member}".encode()), init.write_bytes(b"init")
            members[member] = dict(name=member, grid=str(grid), init=str(init), center_deg=[centre, 128.0 - number],
                                   status="ready")
            segment = run / f"segment-{index:03d}"
            (segment / "fc").mkdir(parents=True)
            for hour in hours:
                (segment / "fc" / f"history.2025-11-08_{12 + hour:02d}.00.00.nc").write_bytes(b"frame")
            command = ["forecast", "--grid", str(grid), "--init", str(init)]
            record = dict(index=index, path=str(segment), member=member, command=command, rc=0)
            (segment / "command.json").write_text(json.dumps(record))
            segments.append(record)
        (run / "controller.json").write_text(json.dumps(dict(segments=segments, members=members, frames=[])))
        (run.parent / "case.json").write_text(json.dumps(dict(
            start_time="2025-11-08_12:00:00", mesh=dict(fine_km=3.0, fine_radius_km=300.0))))
        rows.append(dict(id=name, weight=0.5, out=str(run), status="failed" if name in failed else "passed",
                         provenance=dict(source="gefs", source_member=number + 1, cycle="2025-11-08T12")))
    (root / "ensemble-receipt.json").write_text(json.dumps(dict(
        schema="gpuwm-hex.moving-ensemble/v1", status="passed", members=rows)))
    return root


@pytest.fixture
def drawn(monkeypatch):
    """The products stage with the converter, the card, the renderer and the engine's collector stood in for."""
    from types import SimpleNamespace as NS
    np = pytest.importorskip("numpy")
    collector_module = pytest.importorskip("woof.ensemble.batch_product_output")
    from woof import rustwx
    from woof.hex import ensemble_products as ep, render_door
    calls, submitted = [], []

    def convert(exe, *, histories, mesh, init, scratch, window, **kwargs):
        calls.append(dict(histories=[str(p) for p in histories], mesh=str(mesh), init=str(init), window=window))
        (Path(scratch) / "frames").mkdir(parents=True, exist_ok=True)
        for path in histories:
            stamp = Path(path).name[len("history."):-3]
            (Path(scratch) / "frames" / f"wrfout_d01_{stamp.replace('.', '_')}").write_text(str(path))
        return {}, []

    class Collector:
        def __init__(self, root, **kwargs):
            self.root = Path(root)

        def submit(self, *, streamed, valid_time, member_id, **kwargs):
            submitted.append((member_id, valid_time.hour, str(streamed.history_fields()["path"])))

        def finish_run(self):
            manifest = self.root / "d01" / "ensemble-manifest.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps(dict(frames=[dict(valid_time=str(h), status="complete", maps=["m.png"])
                                                        for h in sorted({h for _, h, _ in submitted})])))
            return {}

    lattice = (np.zeros((2, 2), np.float32), np.ones((2, 2), np.float32))
    monkeypatch.setattr(render_door, "convert_frames", convert)
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda exe=None: Path("rw_mpas_convert"))
    monkeypatch.setattr(render_door, "resolve_renderer_exe", lambda exe=None: Path("rw_wrfbatch"))
    monkeypatch.setattr(rustwx, "find_ensemble_product_renderer", lambda renderer: Path("rw_ensbatch"))
    monkeypatch.setattr(rustwx, "require_ensemble_diagnostic_reducer", lambda path: path)
    for name, value in dict(require_one_renderer_build=lambda path: None, renderer_record=lambda path: {},
                            _require_netcdf_reader=lambda: None, _optional_render_products=lambda r, asked=(): (),
                            frame_spacing=lambda path: 3000.0,
                            _cuda=lambda: NS(cuda=NS(Device=lambda: NS(id=0))),
                            read_frame=lambda path, extra=(), skip=(): ({"path": np.array(Path(path).read_text())}, *lattice)
                            ).items():
        monkeypatch.setattr(ep, name, value)
    monkeypatch.setattr(collector_module, "HeadlineDiagnosticCollector", Collector)
    return NS(calls=calls, submitted=submitted)


def test_members_on_their_own_moving_meshes_meet_on_one_still_window(tmp_path, drawn):
    from woof.hex import ensemble_products as ep

    root = _moving_run(tmp_path)
    receipt = ep.run_ensemble_products(root, keep_member_frames=False)
    assert len({c["window"] for c in drawn.calls}) == 1 and drawn.calls[0]["window"].startswith("lambert:")
    # each frame from the mesh it was written on, and the hour of a move from the mesh the member moved to
    assert len({c["mesh"] for c in drawn.calls}) == 4
    for call in drawn.calls:
        index = call["mesh"][-len("m0.grid.nc")+1]
        assert all(f"segment-00{index}" in path for path in call["histories"])
        assert call["init"].endswith(f"m{index}.init.nc")
    assert sorted((m, h, p.split("segment-")[1][:3]) for m, h, p in drawn.submitted) == [
        (m, h, s) for m in (0, 1) for h, s in ((12, "000"), (13, "001"), (14, "001"))]
    assert receipt["ensemble_schema"] == "gpuwm-hex.moving-ensemble/v1" and receipt["maps"] == 3
    assert [m["meshes"] for m in receipt["members"]] == [2, 2] and receipt["missing"] == []
    assert receipt["soundings"] is None and receipt["ensemble"].endswith("ensemble-receipt.json")


def test_rain_so_far_never_falls_at_a_point_when_the_region_moves(tmp_path, drawn, monkeypatch):
    # THE BREAKAGE THIS PREVENTS: the engine's collector refuses a total that falls, so the maps stopped at the first move
    np = pytest.importorskip("numpy")
    from woof.ensemble import batch_product_output
    from woof.hex import ensemble_products as ep

    rain = {12: [0.0, 0.0], 13: [0.4, 1.0], 14: [0.12, 3.0]}
    lattice = (np.zeros((1, 2), np.float32), np.ones((1, 2), np.float32))
    monkeypatch.setattr(ep, "read_frame", lambda path, extra=(), skip=(): (
        {"path": np.array(Path(path).read_text()), "RAINNC": np.array([rain[int(Path(path).name[-8:-6])]], np.float32)}, *lattice))
    seen = {}
    submit = batch_product_output.HeadlineDiagnosticCollector.submit

    def record(self, *, streamed, valid_time, member_id, **kwargs):
        seen[member_id, valid_time.hour] = streamed.history_fields()["RAINNC"].tolist()
        submit(self, streamed=streamed, valid_time=valid_time, member_id=member_id, **kwargs)

    monkeypatch.setattr(batch_product_output.HeadlineDiagnosticCollector, "submit", record)
    receipt = ep.run_ensemble_products(_moving_run(tmp_path), keep_member_frames=False)
    for member in (0, 1):
        assert seen[member, 13] == [[pytest.approx(0.4), 1.0]] and seen[member, 14] == [[pytest.approx(0.4), 3.0]]
    assert receipt["totals_over_moves"]["points_kept"] == 2
    assert receipt["totals_over_moves"]["largest_fall_mm"] == pytest.approx(0.28)


def test_a_point_off_the_mesh_stays_off_and_members_keep_their_own_totals():
    np = pytest.importorskip("numpy")
    from woof.hex.moving_ensemble import StillTotals

    totals = StillTotals()
    totals.hold("a", {"RAINC": np.array([2.0, 2.0, np.nan])})
    after = {"RAINC": np.array([1.0, np.nan, 5.0]), "T2": np.array([1.0, 1.0, 1.0])}
    totals.hold("a", after)
    np.testing.assert_array_equal(after["RAINC"], [2.0, np.nan, 5.0])
    other = {"RAINC": np.array([1.0, 1.0, 1.0])}
    totals.hold("b", other)
    assert other["RAINC"].tolist() == [1.0, 1.0, 1.0] and totals.points == 1


def test_a_member_that_failed_is_named_and_left_out_of_the_maps(tmp_path, drawn):
    from woof.hex import ensemble_products as ep

    receipt = ep.run_ensemble_products(_moving_run(tmp_path, ("a", "b", "c"), failed=("b",)), keep_member_frames=False)
    assert [m["key"] for m in receipt["members"]] == ["a", "c"]
    assert receipt["missing"] == [{"key": "b", "stage": "forecast", "reason": "its forecast failed"}]


@pytest.mark.parametrize("centres, kind", [
    ([(13.0, 128.0), (22.0, 120.0)], "lambert"), ([(-15.0, 179.0), (-20.0, -178.0)], "lambert"),
    ([(3.0, 90.0), (8.0, 85.0)], "latlon")])
def test_the_still_window_holds_every_refined_area(centres, kind):
    from woof.hex import moving_ensemble as me
    from woof.hex.render_door import lambert_ijll

    window = me.fixed_window("mesh", [dict(centres=centres)], dict(fine_km=3.0, fine_radius_km=300.0))
    assert window.startswith(kind + ":")
    values = [float(v) for v in window.split(":")[1].split(",")]
    if kind == "latlon":
        south, north, west, east, step = values
        assert south <= min(a for a, _ in centres) - 2.6 and north >= max(a for a, _ in centres) + 2.6
        assert west <= min(o for _, o in centres) - 2.6 and east >= max(o for _, o in centres) + 2.6
        for span in (north - south, east - west):
            assert abs(span / step - round(span / step)) < 1e-6 and span / step < me.MAX_POINTS
        return
    lat, lon, dx, nx, ny, t1, t2, stand = values
    assert dx >= 3000.0 and nx <= me.MAX_POINTS and ny <= me.MAX_POINTS
    spec = dict(centre_lat=lat, centre_lon=lon, dx_metres=dx, nx=int(nx), ny=int(ny), truelat1=t1, truelat2=t2,
                stand_lon=stand)
    # no edge of the window comes nearer to an area's centre than the area's own radius
    from woof.hex.moving_case import great_circle_km
    edges = [(i, j) for i in range(1, int(nx) + 1, 20) for j in (1, int(ny))]
    edges += [(i, j) for j in range(1, int(ny) + 1, 20) for i in (1, int(nx))]
    for centre in centres:
        assert min(great_circle_km(centre, lambert_ijll(spec, i, j)) for i, j in edges) > 300.0


def test_a_window_that_follows_a_mesh_is_refused_by_name(tmp_path, drawn):
    from woof.hex import ensemble_products as ep

    with pytest.raises(ep.EnsembleProductsError, match="these members' meshes move"):
        ep.run_ensemble_products(_moving_run(tmp_path), window="global")
    with pytest.raises(ep.EnsembleProductsError, match="export-only: a storm-following ensemble"):
        ep.run_ensemble_products(tmp_path / "ensemble", frames="export-only")


def _door(tmp_path, monkeypatch, *words, maps=0):
    """The whole door with the controller, the track pictures and the maps' command stood in for."""
    from woof.hex import moving_members as mm

    calls = []

    class Proc:
        pid = 0

        def __init__(self, command, **kwargs):
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "controller.json").write_text(json.dumps(dict(summary=dict(status="passed"), segments=[],
                frames=[dict(model_seconds=0, fix=dict(ok=True, lat=13., lon=128., mslp_min_hpa=990., vmax10_ms=30.))])))

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(mm.subprocess, "Popen", Proc)
    monkeypatch.setattr(mm, "render_moving_tracks", lambda *a: "track.png")
    monkeypatch.setattr(mm, "plot_moving_ensemble", lambda *a: "chart.png")
    monkeypatch.setattr("woof.hex.global_ensemble._cli", lambda argv, log, env: calls.append((argv, env)) or maps)
    monkeypatch.setattr(mm, "retire_member_raw", lambda out: calls.append(("retire", out)) or [])
    args = build_parser().parse_args(["moving-ensemble", "--out", str(tmp_path / "out"), "--hours", "1",
                                      "--devices", "3", *words])
    return mm.run_moving_ensemble(args), json.loads((tmp_path / "out" / "ensemble-receipt.json").read_text()), calls


def test_the_door_ends_with_the_ensembles_maps_and_keeps_the_frames_until_then(prepared, tmp_path, monkeypatch):
    case, stage = prepared
    code, receipt, calls = _door(tmp_path, monkeypatch, "--case", str(case), "--casedir", str(stage), "--count", "2",
                                 "--retire-member-raw")
    assert code == 0 and receipt["ensemble_maps"]["status"] == "passed"
    assert calls[0] == (["products", "--ensemble", str(tmp_path / "out"), "--no-member-frames"],
                        {"CUDA_VISIBLE_DEVICES": "3"})
    assert [c[0] for c in calls[1:]] == ["retire", "retire"]


def test_the_maps_can_be_left_out_and_a_map_failure_keeps_the_members(prepared, tmp_path, monkeypatch, capsys):
    case, stage = prepared
    words = ("--case", str(case), "--casedir", str(stage), "--count", "2")
    (tmp_path / "one").mkdir(), (tmp_path / "two").mkdir()
    _, receipt, calls = _door(tmp_path / "one", monkeypatch, *words, "--skip", "ensemble-products")
    assert "ensemble_maps" not in receipt and calls == []
    code, receipt, calls = _door(tmp_path / "two", monkeypatch, *words, "--retire-member-raw", maps=1)
    assert code == 0 and receipt["status"] == "passed" and receipt["ensemble_maps"]["status"] == "failed"
    assert len(calls) == 1                       # nothing deleted: the printed command can still draw them
    assert "woof hex products --ensemble" in capsys.readouterr().err


def test_the_sources_members_are_staged_and_prepared_by_name(tmp_path, monkeypatch):
    from woof.hex import moving_members as mm

    staged, shared = [], []

    def stage(path, folder, log=print):
        case = json.loads(Path(path).read_text())
        staged.append((folder.name, case["init_source"], case.get("init_member")))
        (folder / "stage.json").write_text(json.dumps(dict(source=case["init_source"], cycle="2025-11-08T12",
                                                           source_member=case.get("init_member"))))

    def prepare(path, folder, **kwargs):
        shared.append((folder / "start.grid.nc").exists())
        member = dict(name="start", dt_seconds=18.75, center_deg=[13.3, 128.3])
        for key, name in (("grid", "start.grid.nc"), ("static", "start.static.nc"), ("init", "start.init.nc"),
                          ("mesh_rows", "start-rows.json")):
            if not (folder / name).exists():
                (folder / name).write_bytes(f"{key} {folder.name if key == 'init' else ''}".encode())
            member[key] = str(folder / name)
        (folder / "family.json").write_text(json.dumps([member]))

    monkeypatch.setattr(mm, "stage_case", stage)
    monkeypatch.setattr(mm, "prepare_case", prepare)
    case = CASES / "tc-wp-2025110812.json"
    code, receipt, _ = _door(tmp_path, monkeypatch, "--case", str(case), "--casedir", str(tmp_path / "prep"),
                             "--source", "gefs", "--members", "1-3,gfs")
    assert code == 0
    rows = receipt["members"]
    assert [(r["id"], r["provenance"]["source"], r["provenance"]["source_member"]) for r in rows] == [
        ("gep01", "gefs", 1), ("gep02", "gefs", 2), ("gep03", "gefs", 3), ("gfs", "gfs", None)]
    assert sorted(staged) == [("gep01", "gefs", 1), ("gep02", "gefs", 2), ("gep03", "gefs", 3), ("gfs", "gfs", None)]
    assert shared == [False, True, True, True]   # the mesh is built once
    assert len({r["provenance"]["init_sha256"] for r in rows}) == 4
    assert {r["physics"] for r in rows} == {"thompson-radii-off", "thompson-radii-on"}   # the case names no physics
    assert all(r["stochastic"]["sppt"] and r["stochastic"]["skeb"] for r in rows)


def test_numbers_on_a_source_with_one_forecast_are_members_from_it(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from woof.hex import moving_ensemble as me, moving_members as mm

    prepared = []
    monkeypatch.setattr(mm, "stage_case", lambda path, folder, log=print: None)
    monkeypatch.setattr(mm, "prepare_case", lambda path, folder, **kwargs: prepared.append(folder.name))
    args = NS(case=CASES / "tc-wp-2025110812.json", casedir=tmp_path, members="1-4", source=None, manifest=None,
              geog=None, prep_threads=1)
    roster, count = me.starts(args, log=lambda text: None)
    body = json.loads(roster.read_text())
    assert count == 4 and prepared == ["gfs"]
    assert [m["id"] for m in body["members"]] == ["mem001", "mem002", "mem003", "mem004"]
    assert {Path(m["casedir"]).name for m in body["members"]} == {"gfs"}


def test_the_packaged_roster_keeps_the_default_physics_of_a_case_that_names_none(prepared, tmp_path):
    """Fails before: the rows set an option of the default suite and no suite, so each segment took the WOOF-ArWen suite and
    was refused before its first step."""
    from woof.hex.global_door import forecast_arg_physics
    from woof.hex.moving_case import load_case, resolve_physics

    case, stage = prepared
    body = json.loads(case.read_text())
    body["physics_args"] = []
    body["vertical_spec"] = str(Path(__file__).parents[1] / body["vertical_spec"])
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(body))
    suite = forecast_arg_physics(load_case(plain)["physics_args"])["suite"]
    rows = moving_roster(plain, stage, count=2)
    assert len({r["physics"] for r in rows}) == 2
    for row in rows:
        # what the member's own case file holds, read again by its controller and its segments
        member = dict(body, physics_args=row["forecast_flags"])
        assert forecast_arg_physics(resolve_physics(member))["suite"] == suite == "convection_permitting"
        assert any("config_microp_re" in flag for flag in row["forecast_flags"])


def test_one_member_and_a_roster_beside_members_are_refused(tmp_path):
    from types import SimpleNamespace as NS
    from woof.hex import moving_ensemble as me

    args = NS(case=CASES / "tc-wp-2025110812.json", casedir=tmp_path, members="gfs", source=None, manifest=None,
              geog=None, prep_threads=1)
    with pytest.raises(MovingCaseError, match="at least two"):
        me.starts(args)
    args.manifest = tmp_path / "roster.json"
    with pytest.raises(MovingCaseError, match="a roster already"):
        me.starts(args)
