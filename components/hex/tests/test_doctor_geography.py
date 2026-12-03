"""The doctor checks the archive the mesh static builder will open."""

from woof import rustwx_static
from woof.hex import doctor


def test_geography_finding_tracks_missing_partial_and_complete_archives(tmp_path, monkeypatch):
    root = tmp_path / "geog"
    monkeypatch.setattr(rustwx_static, "geog_root_candidates", lambda: (root,))
    missing = doctor.check_geography()[0]
    assert missing.status == doctor.MISSING and missing.required
    assert missing.remedy == "woof fetch-geog --datasets mesh"
    root.mkdir()
    assert doctor.check_geography()[0].status == doctor.MISSING
    for name in rustwx_static.REQUIRED_GEOG_DATASETS:
        directory = root / name
        directory.mkdir()
        (directory / "index").touch()
    assert doctor.check_geography()[0].status == doctor.VERIFIED


def test_the_fork_static_geography_is_reported_beside_the_mesh_static(tmp_path, monkeypatch):
    """render-anywhere item 2 (hex 0.6.2): doctor said the geography was complete, and every hrrrv5 init on it stopped
    for want of modis_landuse_20class_15s, which only the fork static reads. Doctor now names it, says the init
    fetches it by itself (62 MB from NCAR, pinned), and does not block on it."""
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
    assert "fetches modis_landuse_20class_15s by itself" in found[0].detail and "ncar" in found[0].detail
    (root / "modis_landuse_20class_15s").mkdir()
    assert doctor.check_suite_geography()[0].status == doctor.VERIFIED
