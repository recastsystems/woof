"""The doctor checks the archive the mesh static builder will open."""

from woof import rustwx_static
from woof.hex import doctor


def test_geography_finding_tracks_missing_partial_and_complete_archives(tmp_path, monkeypatch):
    root = tmp_path / "geog"
    monkeypatch.setattr(rustwx_static, "geog_root_candidates", lambda: (root,))
    # a fresh install: no archive yet is the first-run state, named with its one command, and it does not block
    fresh = doctor.check_geography()
    assert fresh[0].status == doctor.INFO and not fresh[0].required and not doctor.blocking_gaps(fresh)
    assert fresh[0].remedy == "woof fetch-geog --datasets mesh"
    assert "not fetched yet" in fresh[0].detail
    root.mkdir()
    assert doctor.check_geography()[0].status == doctor.INFO
    # a dataset directory without its WPS index (an interrupted extraction) is a required gap
    (root / rustwx_static.REQUIRED_GEOG_DATASETS[0]).mkdir()
    partial = doctor.check_geography()[0]
    assert partial.status == doctor.MISSING and partial.required
    assert partial.remedy == "woof fetch-geog --datasets mesh"
    for name in rustwx_static.REQUIRED_GEOG_DATASETS:
        directory = root / name
        directory.mkdir(exist_ok=True)
        (directory / "index").touch()
    assert doctor.check_geography()[0].status == doctor.VERIFIED


def test_a_fresh_install_doctor_exits_zero_and_names_the_geography_fetch(tmp_path, monkeypatch):
    """woof hex 0.7.1 from PyPI into an empty home: `woof hex doctor` exited 1 naming one required item, the
    unstaged geography, before `woof fetch-geog --datasets mesh` had run.  The geography alone no longer sets the
    exit code, and the report names the command."""
    monkeypatch.setattr(rustwx_static, "geog_root_candidates", lambda: (tmp_path / "geog",))
    findings = doctor.check_geography()
    report = doctor.render(findings, explain=False)
    assert "woof fetch-geog --datasets mesh" in report and "not fetched yet" in report
    assert doctor.blocking_gaps(findings) == []
    assert report.startswith("woof hex doctor: ONE STEP LEFT before the first forecast: the land and terrain data\n"
                             "  next: woof fetch-geog --datasets mesh\n")


def test_the_fork_static_geography_is_reported_beside_the_mesh_static(tmp_path, monkeypatch):
    """render-anywhere item 2 (hex 0.6.2): doctor said the geography was complete, and every hrrrv5 init on it stopped
    for want of modis_landuse_20class_15s, which only the fork static reads. Doctor now names it, says the init
    fetches it by itself (62 MB, pinned, from the first source woof's table names), and does not block on it."""
    from woof import geog_assets
    from woof.hex.mpasphys.rrfs import cold_start_rrfs as cs

    root = tmp_path / "geog"
    monkeypatch.setattr(rustwx_static, "geog_root_candidates", lambda: (root,))
    monkeypatch.setattr(rustwx_static, "default_geog_root", lambda: root)
    # fetch-geog's own dataset check is tested in woof; here a staged dataset is a directory
    monkeypatch.setattr(geog_assets, "validate_dataset_dir", lambda r, name: ((r / name).is_dir(), ""))
    row = cs.producer_for_suite("hrrrv5")[1]
    for name in {n.split("/")[0] for n in cs.static_geog_datasets(row).values()} - {"modis_landuse_20class_15s"}:
        (root / name).mkdir(parents=True, exist_ok=True)
    found = doctor.check_suite_geography()
    assert len(found) == 1, found
    assert found[0].status == doctor.INFO and not doctor.blocking_gaps(found)
    assert "lacks modis_landuse_20class_15s" in found[0].detail
    pin = geog_assets.archive_for("modis_landuse_20class_15s")
    assert "fetches modis_landuse_20class_15s by itself" in found[0].detail
    assert f"from {pin.download_source or pin.available_sources[0]}, size and sha256 pinned" in found[0].detail
    (root / "modis_landuse_20class_15s").mkdir()
    assert doctor.check_suite_geography()[0].status == doctor.VERIFIED


def test_the_manual_asks_for_no_soilgrids_links(tmp_path):
    """The troubleshooting chapter told a new user to link the soilgrids folders to the WPS_GEOG root by hand
    after the static build had learned to read them where `woof fetch-geog` puts them (a 102,914-cell zoom-globe
    static was built from a plain fetch-geog folder on 21 Dec 2026, soilgrids/texture_top read in place)."""
    from pathlib import Path

    from woof.hex.prep_store import GEOG_CONTAINERS, resolve_geog_dataset_dir

    manual = Path(__file__).resolve().parents[1] / "docs" / "manual"
    for page in ("04-meshes-and-static.md", "08-troubleshooting.md"):
        text = " ".join((manual / page).read_text(encoding="utf-8").split())
        assert "bridge the soilgrids" not in text and "nested layout trap" not in text, page
    assert {name for name, container in GEOG_CONTAINERS.items() if container == "soilgrids"} == {
        "soilcomp", "texture_top", "texture_bot", "texture_layer1", "texture_layer2", "texture_layer3",
        "texture_layer4"}
    nested = tmp_path / "soilgrids" / "soilcomp"
    nested.mkdir(parents=True)
    (nested / "index").touch()
    assert resolve_geog_dataset_dir(tmp_path, "soilcomp") == nested
