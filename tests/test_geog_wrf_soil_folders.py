"""``fetch-geog --datasets wrf`` stages the two soil folders the WRF door reads, not all seven.

THE BREAKAGE THIS PREVENTS: the regional setup downloaded the 864 MB soilgrids
archive and unpacked all seven of its folders, 13.1 GB, where the WRF static
builder reads texture_top and texture_bot (1.9 GB on disk, 31.7 MB by byte
range out of the same archive).
"""

from __future__ import annotations

from pathlib import Path

from woof import geog_area, geog_assets
from woof.doctor import _short_geog_datasets
from woof.geog_assets import (GEOG_CONSUMER_WRF, parse_children, parse_datasets, part_sizes,
                               validate_dataset_dir)

WRF = ("texture_top", "texture_bot")


def test_the_wrf_door_asks_for_two_of_the_seven_soil_folders():
    assert parse_children("wrf") == {"soilgrids": WRF}
    for raw in ("default", "all", "wrf,mesh", "wrf,soilgrids", "soilgrids", "mesh"):
        assert parse_children(raw) == {}, raw
    assert part_sizes("soilgrids") == (864_090_244, 13_138_518_107)
    download, unpacked = part_sizes("soilgrids", WRF)
    assert download < 40e6 and unpacked < 2.0e9


def test_the_stated_size_of_the_wrf_set_is_what_it_stages():
    wrf = parse_datasets("wrf")
    whole = geog_assets.size_phrase(wrf)
    part = geog_assets.size_phrase(wrf, consumers=(GEOG_CONSUMER_WRF,))
    unpacked = [float(text.split("~")[2].split(" GB")[0]) for text in (whole, part)]
    assert unpacked[0] - unpacked[1] > 10, (whole, part)


def _fake_fetch(tiles, fetched):
    def fetch(table, names, folder, urls, *, opener=None, workers=8):
        assert table is tiles and urls and urls[0].endswith("soilgrids.tar.bz2")
        for name in names:
            fetched.append(name)
            path = Path(folder) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith("/index"):
                path.write_text(tiles.index_text[name], encoding="utf-8")
            else:
                with open(path, "wb") as sink:  # sparse, at the member's own size
                    sink.truncate(tiles.members[name][1])
    return fetch


def test_fetch_geog_wrf_stages_the_two_folders_with_a_receipt(tmp_path, monkeypatch):
    tiles = geog_area.table("soilgrids.tar.bz2")
    fetched: list[str] = []
    monkeypatch.setattr(geog_area, "fetch_members", _fake_fetch(tiles, fetched))
    root = tmp_path / "geog"
    staged = geog_assets.fetch_geog(root=root, datasets=("soilgrids",), source="hf",
                                    progress=lambda line: None, children=parse_children("wrf"))
    assert staged == 1
    assert sorted(path.name for path in (root / "soilgrids").iterdir()) == sorted(WRF)
    assert {name.split("/")[1] for name in fetched} == set(WRF)
    recorded = geog_assets._load_manifest(root)["archives"]["soilgrids.tar.bz2"]
    assert recorded["byte_ranges"] is True
    assert recorded["datasets"]["soilgrids"]["children"] == list(WRF)
    assert recorded["datasets"]["soilgrids"]["bytes"] == part_sizes("soilgrids", WRF)[1]
    # The WRF door's question passes; the mesh door's (every folder) does not,
    # so `--datasets mesh` stages the whole archive over it.
    assert validate_dataset_dir(root, "soilgrids", children=WRF)[0]
    ok, detail = validate_dataset_dir(root, "soilgrids")
    assert not ok and "soilcomp" in detail
    # Run again: nothing to do.
    fetched.clear()
    assert geog_assets.fetch_geog(root=root, datasets=("soilgrids",), source="hf",
                                  progress=lambda line: None, children=parse_children("wrf")) == 0
    assert not fetched
    # woof doctor does not call the two folders a short soil tree.
    assert not [line for line in _short_geog_datasets(root) if line.startswith("soilgrids")]
