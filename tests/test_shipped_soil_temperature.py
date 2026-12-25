"""``woof fetch-geog`` copies the finished deep-soil temperature out of the package.

THE BREAKAGE THIS PREVENTS: every fresh install read 459 MB of ERA5 to write two 69 kB tiles that never change."""
from __future__ import annotations

import json

import pytest

from woof import geog_assets

NAME = "soiltemp_era5_1deg"


def _fetch(root, **options):
    said = []

    def no_network(*_args, **_kwargs):
        raise AssertionError("the deep-soil temperature opened a connection")

    geog_assets.fetch_geog(root=root, datasets=(NAME,), source="hf", progress=said.append,
                           urlopen_fn=no_network, **options)
    return said


def test_the_finished_dataset_is_staged_without_a_download_or_a_native_reader(tmp_path, monkeypatch):
    def no_build(*_args, **_kwargs):
        raise AssertionError("the deep-soil temperature was built from ERA5")
    monkeypatch.setattr(geog_assets, "produce_dataset", no_build)
    said = _fetch(tmp_path)
    ok, detail = geog_assets.validate_dataset_dir(tmp_path, NAME)
    assert ok, detail
    assert any("need staging: 0 " in line for line in said), said
    provenance = json.loads((tmp_path / NAME / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert "Copernicus Climate Change Service" in provenance["attribution"]
    for name, digest in provenance["sha256"].items():
        assert geog_assets.sha256_file(tmp_path / NAME / name) == digest
    assert any("skipped" in line for line in _fetch(tmp_path))


def test_a_damaged_package_copy_is_refused(tmp_path, monkeypatch):
    import shutil
    shipped = tmp_path / "geog"
    shutil.copytree(geog_assets.SHIPPED_GEOG, shipped)
    (shipped / NAME / "index").write_text("type=continuous\n", encoding="utf-8")
    monkeypatch.setattr(geog_assets, "SHIPPED_GEOG", shipped)
    with pytest.raises(geog_assets.GeogFetchError, match="reinstall woof"):
        geog_assets.stage_shipped_dataset(tmp_path, NAME, progress=lambda _line: None)
    assert not (tmp_path / NAME).exists()


def test_a_rebuild_goes_to_the_source_even_when_the_dataset_is_there(tmp_path, monkeypatch):
    _fetch(tmp_path)
    asked = []

    def build(root, dataset, *, progress):
        asked.append(dataset)
        return geog_assets.stage_shipped_dataset(root, dataset, progress=progress)
    monkeypatch.setattr(geog_assets, "produce_dataset", build)
    said = _fetch(tmp_path, rebuild=True)
    assert asked == [NAME]
    assert any("459" in line or "437" in line for line in said if "need staging" in line), said


def test_the_package_copy_is_what_the_producer_row_describes():
    provenance = json.loads((geog_assets.SHIPPED_GEOG / NAME / "PROVENANCE.json").read_text(encoding="utf-8"))
    producer = geog_assets.GEOG_PRODUCERS[geog_assets.archive_for(NAME).producer]
    assert provenance["request"] == producer.request
    assert (provenance["source"], provenance["licence"], provenance["attribution"]) == \
        (producer.source, producer.licence, producer.attribution)
