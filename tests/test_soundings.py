from pathlib import Path

import pytest

from woof.soundings import inventory, point
from woof.ensemble.request import EnsembleRequest


def test_plain_ensemble_inventory_ignores_aggregate_and_render(tmp_path):
    for name in ("members/m000/d01/wrfout_d01_2026-01-01_00_00_00",
                 "members/m001/d01/wrfout_d01_2026-01-01_00_00_00",
                 "mean/d01/wrfout_d01_2026-01-01_00_00_00",
                 ".ensemble-resume/generations/1/members/m000/d01/wrfout_d01_2026-01-01_00_00_00"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    rows = inventory(tmp_path)
    assert {(r["member"], r["domain"]) for r in rows} == {("m000", "d01"), ("m001", "d01")}


def test_store_inventory_and_station_catalogue(tmp_path):
    path = tmp_path / "d02-3km" / "f000.rws"
    path.parent.mkdir()
    path.touch()
    assert inventory(tmp_path)[0]["domain"] == "d02-3km"
    assert point("TEST", {"TEST": [35, -97]}) == {"label": "TEST", "lat": 35., "lon": -97.}
    assert point("site=35,-97")["label"] == "site"
    with pytest.raises(ValueError):
        point("91,0")


def test_ensemble_sounding_product_keeps_profiles_and_positional_api():
    assert EnsembleRequest(2, True).keep_member_files
    request = EnsembleRequest.from_mapping({"members": 2, "sounding_points": ["35,-97"]})
    assert request.receipt()["sounding_points"] == ["35,-97"]


def test_a_sounding_does_not_keep_every_members_history_files(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: one requested point kept every member's full files, about 86 MB an hour each, though
    the run already writes each member's column store."""
    monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    wanted = {"members": 2, "sounding_points": ["35,-97"]}
    assert not EnsembleRequest.from_mapping(wanted).keep_member_files
    assert EnsembleRequest.from_mapping({**wanted, "keep_member_files": True}).keep_member_files
    monkeypatch.setenv("WOOF_COLUMNS", "off")     # no store to cut from: the files are kept
    assert EnsembleRequest.from_mapping(wanted).keep_member_files


class _Renderer:
    """rw_soundings' request, and its manifest written as the binary writes it."""

    def __init__(self, monkeypatch, tmp_path, not_drawn=(), fail=None):
        import io
        import json
        from woof import soundings
        self.requests = []
        outer = self

        class Popen:
            def __init__(self, argv, **_):
                request = json.loads(Path(argv[1]).read_text())
                outer.requests.append(request)
                self.stderr = io.StringIO("" if fail is None else f"soundings: {fail}\n")
                if fail is None:
                    (Path(request["out"]) / "soundings-manifest.json").write_text(
                        json.dumps({"schema": "gpuwm-soundings.v1", "pictures": [], "not_drawn": list(not_drawn)}))

            def wait(self):
                return 0 if fail is None else 1

        monkeypatch.setattr(soundings, "binary", lambda: tmp_path / "rw_soundings")
        monkeypatch.setattr(soundings.subprocess, "Popen", Popen)


def _member_run(root, count, listing=True):
    import json
    from woof.ensemble.lineage import build_lineage
    for member in range(count):
        path = root / "columns" / "members" / f"member-{member:04d}" / "d01" / "20260101T000000Z.wcol"
        path.parent.mkdir(parents=True)
        path.touch()
    if listing:
        records = [build_lineage({"member": i, "source": "gefs", "cycle": "2026-01-01T00", "seed": i}) for i in range(count)]
        (root / "ensemble-run.json").write_text(json.dumps({"request": {"provenance": records}}))


def test_the_sounding_modes_asked_for_are_the_ones_drawn(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: ``--mode mean`` on an 8-member ensemble drew the mean and all 8 members."""
    from woof.soundings import render_run
    _member_run(tmp_path, 8)
    renderer = _Renderer(monkeypatch, tmp_path)
    names = [f"member-{i:04d}" for i in range(8)]
    for modes, drawn in ((("mean",), ["mean"]), (("all",), ["all"]), (("members",), names),
                         (("mean", "members", names[3]), ["mean", *names]), (None, ["mean", "all", *names])):
        render_run(tmp_path, points=["35,-97"], modes=modes)
        assert renderer.requests[-1]["modes"] == drawn
    assert all(Path(row["path"]).suffix == ".wcol" for row in renderer.requests[-1]["sources"])


def test_a_point_off_every_domain_is_named_before_the_run():
    from types import SimpleNamespace
    from woof.soundings import points_off_grid
    from woof.static.projection import grids_from_projection_config
    run = lambda nx, ny, dx: SimpleNamespace(nx=nx, ny=ny, dx=dx, dy=dx)  # noqa: E731
    experiment = SimpleNamespace(
        projection=SimpleNamespace(map_proj="lambert", ref_lat=35.0, ref_lon=-97.0, truelat1=33.0, truelat2=37.0, stand_lon=-97.0),
        domains=(SimpleNamespace(grid_id=1, parent_id=0, run=run(100, 100, 3000.0), i_parent_start=1, j_parent_start=1,
                                 parent_grid_ratio=1),))
    try:
        grids_from_projection_config(experiment)
    except Exception as error:  # noqa: BLE001
        pytest.fail(f"the test's experiment no longer has the runner's shape: {error}")
    off = points_off_grid(["here=35,-97", "far=48,2"], experiment)
    assert set(off) == {"far"} and "outside the domain" in off["far"]


@pytest.mark.parametrize("fail", [None, "no sounding was drawn: far (48,2) is outside the grid on d01"])
def test_a_finished_ensemble_stays_finished_when_a_sounding_cannot_be_drawn(tmp_path, monkeypatch, capsys, fail):
    """THE BREAKAGE THIS PREVENTS: every member finished, one point lay off the grid, and the run was marked failed."""
    from types import SimpleNamespace
    from woof.ensemble.production import PreparedEnsembleSession
    _member_run(tmp_path, 2)
    _Renderer(monkeypatch, tmp_path, fail=fail, not_drawn=[
        {"point": "far", "domain": "d01", "reason": "(48,2) is outside the grid", "times": ["2026-01-01T00:00:00Z"]}])
    manifest = {"status": "PASS", "products": {}}
    session = SimpleNamespace(request=SimpleNamespace(sounding_points=("here=35,-97", "far=48,2")))
    PreparedEnsembleSession._draw_soundings(session, tmp_path, manifest)
    assert manifest["status"] == "PASS" and "outside the grid" in manifest["soundings_not_drawn"][0]["reason"]
    assert "not drawn" in capsys.readouterr().out
    assert ("soundings" in manifest["products"]) is (fail is None)


@pytest.mark.parametrize("options", [
    {"sounding_points": [123]},
    {"sounding_points": ["35,-97"], "keep_member_files": "yes"},
])
def test_invalid_sounding_request_values(options):
    with pytest.raises(ValueError):
        EnsembleRequest.from_mapping({"members": 2, **options})


def test_public_sounding_member_listing_and_legend_keep_family_and_model(tmp_path):
    import json
    from woof.soundings import member_listing, lineage_viewer
    from woof.ensemble.lineage import build_lineage
    records = [build_lineage({"member": i, "source": source, "cycle": "2022-06-13T00", "seed": i})
               for i, source in enumerate(("earth2-fcn3", "gefs"))]
    (tmp_path / "ensemble-run.json").write_text(json.dumps({"request": {"provenance": records}}))
    listing = member_listing(tmp_path)
    assert listing[0]["label"] == "member-0000 (ai: earth2-fcn3)"
    assert listing[1]["label"] == "member-0001 (physics: gefs)"
    output = tmp_path / "render"
    output.mkdir()
    pictures = []
    for mode in ("all", "member-0000", "member-0001"):
        path = output / (mode + ".png")
        path.with_suffix(".json").write_text(json.dumps({"mode": mode, "valid": "2022-06-13T06:00Z", "members": [{"member": "member-0000"}]}))
        pictures.append({"png": str(path)})
    (output / "soundings-manifest.json").write_text(json.dumps({"pictures": pictures}))
    lineage_viewer(output, listing)
    page = (output / "index.html").read_text()
    assert 'id="member-picker"' in page
    assert "ai: earth2-fcn3" in page and "physics: gefs" in page
    data = json.loads((output / "all.json").read_text())
    assert data["members"][0]["provenance"] == records[0]
    assert json.loads((output / "soundings-manifest.json").read_text())["member_listing"] == listing


def test_host_labels_every_sounding_through_the_settings_env(monkeypatch):
    """A host that launches `woof ensemble` (WOOF) names its soundings top right with WOOF_SOUNDINGS_SETTINGS."""
    from woof import soundings
    monkeypatch.setenv(soundings.SETTINGS_ENV, '{"brand": "WOOF Regional", "init": "2026-10-23T12:00Z"}')
    assert soundings.env_settings() == {"brand": "WOOF Regional", "init": "2026-10-23T12:00Z"}
    monkeypatch.setenv(soundings.SETTINGS_ENV, "brand=WOOF")
    with pytest.raises(ValueError, match="JSON object"):
        soundings.env_settings()
    monkeypatch.delenv(soundings.SETTINGS_ENV)
    assert soundings.env_settings() == {}


def _global_run(root):
    """A zoom globe's run folder: three grids of one forecast, each calling itself d01, listed finest first."""
    import json
    rows = [{"view": "refined-core", "window": "region:36,-97,600,500", "spacing_km": 3.0, "bounds": None,
             "centre": {"lat": 36.0, "lon": -97.0, "half_extent_km": 250.0}},
            {"view": "north-america", "window": "region:40,-97,7000,4600", "spacing_km": 25.0, "bounds": None,
             "centre": {"lat": 40.0, "lon": -97.0, "half_extent_km": 2300.0}},
            {"view": "global", "window": "global", "spacing_km": 60.0, "bounds": [-180.0, -90.0, 179.0, 90.0]}]
    case = root / "products" / "case"
    for row in rows:
        row["folder"] = f"{row['view']}/columns/d01"
        for hour in (12, 13):
            path = case / row["folder"] / f"20261216T{hour}0000Z.wcol"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    (case / "columns-index.json").write_text(json.dumps({"schema": "gpuwm-hex.columns-index/v1", "views": rows}))


def test_a_global_run_draws_each_point_from_the_finest_grid_that_covers_it(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a global run's folder ended in "duplicate input for member det at the same valid
    time", since every grid of the run calls itself d01."""
    import json
    from woof import soundings
    _global_run(tmp_path)
    calls = []

    def draw(exe, sources, resolved, output, modes, *_):
        assert {row["domain"] for row in sources} == {Path(row["path"]).parts[-4] for row in sources}
        name, place = sources[0]["domain"], resolved[0]
        calls.append((place["label"], name, len(sources), tuple(modes)))
        if (name, place["label"]) == ("refined-core", "edge"):
            raise RuntimeError("sounding renderer exited 1: edge is outside the grid")
        (output / "soundings-manifest.json").write_text(json.dumps({"pictures": [{"png": f"{name}/{place['label']}.png"}]}))

    monkeypatch.setattr(soundings, "binary", lambda: tmp_path / "rw_soundings")
    monkeypatch.setattr(soundings, "_draw", draw)
    places = ["core=36.2,-97.4", "edge=38.2,-97", "coast=47.5,-122.3", "suva=-18.1,178.4"]
    manifest = soundings.render_run(tmp_path, points=places)
    rows = json.loads(manifest.read_text())["pictures"]
    assert {Path(row["png"]).stem: row["view"] for row in rows} == {
        "core": "refined-core", "edge": "north-america", "coast": "north-america", "suva": "global"}
    assert all(count == 2 and modes == ("mean",) for _, _, count, modes in calls)
    # One grid named: every point it covers from that grid.
    calls.clear()
    soundings.render_run(tmp_path, points=places[:1], domain="global")
    assert calls == [("core", "global", 2, ("mean",))]
    with pytest.raises(ValueError, match="refined-core, north-america, global"):
        soundings.render_run(tmp_path, points=places[:1], domain="d01")
    with pytest.raises(RuntimeError, match="is outside refined-core"):
        soundings.render_run(tmp_path, points=["far=0,0"], domain="refined-core")
    # A folder of several forecasts names them.
    _global_run(tmp_path / "second")
    with pytest.raises(ValueError, match="holds 2 forecasts"):
        soundings.render_run(tmp_path, points=places[:1])
