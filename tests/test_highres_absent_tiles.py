"""A terrain tile the host answers as not published is remembered, so a domain
whose published tiles are cached prepares without the internet.

Breakage: a coastal 1 km downscaled child whose tiles were prefetched hours
before stopped at its start when the connection was down, because the
all-sea tile was asked for again at every preparation."""

from pathlib import Path

import pytest

from woof.static import highres_fetch as hf
from woof.static.highres_fetch import FootprintBBox


SEA = "N26_00_W097_00"   # all water off the Texas coast: GLO-30 publishes no such tile


@pytest.fixture
def host(monkeypatch):
    """A stand-in for the tile host: every tile is published except SEA;
    with host['down'] every request fails as a closed connection does."""
    state = {"asked": [], "down": False, "answer": 404}

    def fetch_file(url, path, *, urlopen=None, **_):
        path = Path(path)
        if path.is_file():
            return hf.FetchedFile(path, url, "0" * 64, path.stat().st_size, "", True)
        state["asked"].append(url)
        if state["down"]:
            raise hf.HighresFetchRefusal("the connection failed -- [Errno 111] Connection refused")
        if SEA in url or "N26W097" in url or "n27w097" in url:
            raise hf.SourceAbsent(f"{url} -> HTTP {state['answer']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"tile")
        return hf.FetchedFile(path, url, "0" * 64, 4, "", False)

    monkeypatch.setattr(hf, "fetch_file", fetch_file)
    return state


BOX = FootprintBBox(lat_min=26.9, lat_max=28.2, lon_min=-97.6, lon_max=-96.2)


def test_an_unpublished_copernicus_tile_is_not_asked_for_again(tmp_path, host):
    fetched, absent = hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    assert absent == (SEA,) and len(fetched) == 5
    marker = hf.absent_marker(tmp_path / "copernicus_dem_glo30" / f"Copernicus_DSM_COG_10_{SEA}_DEM.tif")
    assert marker.is_file() and "HTTP 404" in marker.read_text()

    # The internet is down now: the cached tiles and the remembered absence are enough
    host["asked"].clear()
    host["down"] = True
    fetched, absent = hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    assert absent == (SEA,) and len(fetched) == 5 and host["asked"] == []


def test_deleting_the_marker_asks_again(tmp_path, host):
    hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    marker = hf.absent_marker(tmp_path / "copernicus_dem_glo30" / f"Copernicus_DSM_COG_10_{SEA}_DEM.tif")
    marker.unlink()
    host["asked"].clear()
    hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    assert len(host["asked"]) == 1 and SEA in host["asked"][0] and marker.is_file()


def test_a_refused_request_is_not_remembered_as_an_absent_tile(tmp_path, host):
    # A proxy answers 403 for tiles that are published too.
    host["answer"] = 403
    hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    host["asked"].clear()
    hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    assert len(host["asked"]) == 1 and SEA in host["asked"][0]


def test_a_marker_for_another_address_is_not_taken(tmp_path, host):
    path = tmp_path / "copernicus_dem_glo30" / f"Copernicus_DSM_COG_10_{SEA}_DEM.tif"
    path.parent.mkdir(parents=True)
    hf.absent_marker(path).write_text('{"url": "https://elsewhere.example/x.tif", "answer": "HTTP 404"}')
    hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    assert any(SEA in url for url in host["asked"])


def test_srtm_remembers_too(tmp_path, host):
    hf.fetch_srtm_gl1_tiles(BOX, tmp_path)
    host["asked"].clear()
    host["down"] = True
    fetched, absent = hf.fetch_srtm_gl1_tiles(BOX, tmp_path)
    assert absent == ("N26W097",) and host["asked"] == []


def test_3dep_still_asks_every_time(tmp_path, host):
    """3DEP stages new tiles over time, so its absence is not remembered."""
    fetched, absent = hf.fetch_three_dep_tiles(BOX, tmp_path)
    assert absent == ("n27w097",)
    host["down"] = True
    with pytest.raises(hf.HighresFetchRefusal):
        hf.fetch_three_dep_tiles(BOX, tmp_path)


def test_a_network_failure_is_not_remembered_as_absent(tmp_path, host):
    host["down"] = True
    with pytest.raises(hf.HighresFetchRefusal):
        hf.fetch_copernicus_dem_tiles(BOX, tmp_path)
    assert not list((tmp_path / "copernicus_dem_glo30").glob("*.absent.json")) \
        if (tmp_path / "copernicus_dem_glo30").exists() else True
