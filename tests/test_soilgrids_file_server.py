"""SoilGrids windows come from ISRIC's file server when the WCS refuses.

The breakage this prevents (gpuwm 3.0.8 candidate, 2026-11-29): every
default run with a grid at or finer than 600 m and no warm cache stopped
on ``HighresFetchRefusal ... maps.isric.org: HTTP 400``, because the WCS
was the only SoilGrids route and it answers 400 to every request.  The
same SoilGrids 2.0 rasters are published as VRT-indexed GeoTIFF tiles on
``files.isric.org``.

Network-free: the fixture (``tests/data/soilgrids_files``, see its
PROVENANCE.md) is the clay 0-5 cm VRT cut to the sources near one 8 km
window at the corner of four tiles, the exact byte ranges the route
asked the live file server for, and the WCS's own answer for the same
pixels (cut from a window it delivered on 2026-11-11).  The fake host
serves only the recorded ranges and answers every WCS request HTTP 400,
as the live WCS does.
"""
from __future__ import annotations

import email.message
import gzip
import io
import json
import struct
import urllib.error
import urllib.parse
import zlib
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.static import highres_fetch as hf
from woof.static import highres_production as production
from woof.static import rust_bridge

FIXTURE = Path(__file__).parent / "data" / "soilgrids_files"


def _bridge_or_fail():
    """The file-server route's planning and painting are the Rust
    library's; without it the route would read over the network."""
    reason = rust_bridge.unavailable_reason()
    if reason is not None:
        pytest.fail("the Rust static-fields bridge is not loadable, so the "
                    f"SoilGrids file-server route cannot run: {reason}")


def _fixture():
    ranges = json.loads((FIXTURE / "ranges.json").read_text(encoding="utf-8"))
    blob = gzip.decompress((FIXTURE / "ranges.bin.gz").read_bytes())
    footprint = json.loads((FIXTURE / "footprint.json").read_text(
        encoding="utf-8"))
    return {
        "vrt": (FIXTURE / "clay_0-5cm_Q0.5.vrt").read_bytes(),
        "ranges": ranges, "blob": blob,
        "bbox": hf.FootprintBBox(**footprint["bbox"]),
        "window_m": tuple(footprint["window_m"]),
        "wcs": np.load(FIXTURE / "wcs_clay_0-5cm_window.npy"),
    }


class _Response(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}


def _http_error(url: str, code: int):
    return urllib.error.HTTPError(url, code, "Bad Request",
                                  email.message.Message(), None)


class _Host:
    """ISRIC as of 2026-11-29: the WCS answers 400 to everything; the file
    server answers the recorded VRT and the recorded tile ranges.  Every
    layer's VRT and tiles are served from the one recorded layer (clay
    0-5 cm), which is what the windows are compared against."""

    def __init__(self, fixture, *, files_up: bool = True):
        self.fixture = fixture
        self.files_up = files_up
        self.calls: list[tuple[str, int, int | None]] = []

    def __call__(self, url, offset, length=None):
        self.calls.append((url, offset, length))
        parts = urllib.parse.urlsplit(url)
        if parts.netloc == "maps.isric.org":
            raise _http_error(url, 400)
        assert parts.netloc == "files.isric.org", url
        if not self.files_up:
            raise _http_error(url, 503)
        name = parts.path.rsplit("/", 1)[-1]
        if name.endswith(".vrt"):
            body = self.fixture["vrt"][offset:]
            return _Response(body, 206 if offset else 200)
        assert length is not None, f"a tile is read by range only: {url}"
        for row in self.fixture["ranges"]:
            if (row["file"] == name and row["offset"] <= offset
                    and offset + length <= row["offset"] + row["length"]):
                start = row["blob_offset"] + offset - row["offset"]
                body = self.fixture["blob"][start:start + length]
                return _Response(body, 206, {
                    "Content-Range": f"bytes {offset}-{offset + length - 1}"
                                     f"/{row['total']}"})
        pytest.fail(f"the route asked {name} for bytes {offset}+{length}, "
                    "which the recorded read never needed")


def _read_window(path: Path) -> np.ndarray:
    """Band 1 of a window this crate wrote (little-endian, deflate tiles,
    horizontal predictor, Int16): a reader with no GDAL behind it."""
    data = path.read_bytes()
    assert data[:4] == b"II*\x00"
    (ifd,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, ifd)
    tags = {}
    for index in range(count):
        tag, kind, n, value = struct.unpack_from("<HHII", data,
                                                 ifd + 2 + 12 * index)
        size = {3: 2, 4: 4, 12: 8}.get(kind, 1) * n
        raw = (data[ifd + 10 + 12 * index:ifd + 14 + 12 * index]
               if size <= 4 else data[value:value + size])
        fmt = {3: "H", 4: "I", 12: "d"}.get(kind)
        tags[tag] = struct.unpack(f"<{n}{fmt}", raw[:size]) if fmt else raw
    width, height = tags[256][0], tags[257][0]
    tile_w, tile_h = tags[322][0], tags[323][0]
    assert tags[258][0] == 16 and tags[339][0] == 2 and tags[259][0] == 8
    across = -(-width // tile_w)
    out = np.zeros((height, width), np.int16)
    for index, (offset, nbytes) in enumerate(zip(tags[324], tags[325])):
        block = np.frombuffer(zlib.decompress(data[offset:offset + nbytes]),
                              "<u2").reshape(tile_h, tile_w)
        if tags.get(317, (1,))[0] == 2:
            block = np.cumsum(block, axis=1, dtype=np.uint16)
        row, col = divmod(index, across)
        r0, c0 = row * tile_h, col * tile_w
        h, w = min(tile_h, height - r0), min(tile_w, width - c0)
        out[r0:r0 + h, c0:c0 + w] = block[:h, :w].view(np.int16)
    return out


def test_the_footprint_snaps_to_the_recorded_window():
    fixture = _fixture()
    assert hf._soilgrids_window_m(fixture["bbox"]) == fixture["window_m"]


def test_default_soil_reads_the_file_server_while_the_wcs_refuses(tmp_path):
    """Fails before the fix: the WCS was the only route, and its HTTP 400
    stopped the preparation (HighresFetchRefusal)."""
    _bridge_or_fail()
    fixture = _fixture()
    host = _Host(fixture)
    windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host)

    assert len(windows) == 15
    assert set(windows.sources.values()) == {"isric-files"}
    for (component, depth), item in windows.items():
        values = _read_window(item.path)
        # The WCS's own answer for these pixels, value for value (its
        # nodata 0 included, written for the file server's -32768).
        np.testing.assert_array_equal(values, fixture["wcs"],
                                      err_msg=f"{component} {depth}")
        assert item.url.startswith("https://files.isric.org/")
    assert (fixture["wcs"] == 0).any() and (fixture["wcs"] > 0).any()
    # The first source is asked first and never the WCS.
    assert not any("maps.isric.org" in url for url, _, _ in host.calls)
    # Windowed: tiles are read by range only, and far less than whole.
    tile_reads = [call for call in host.calls if call[1:] != (0, None)]
    assert tile_reads and all(length is not None
                              for _, _, length in tile_reads)
    asked = sum(length for _, _, length in tile_reads)
    totals = {row["file"]: row["total"] for row in fixture["ranges"]}
    assert asked < 0.25 * 15 * sum(totals.values())
    receipt = windows.receipt()
    assert receipt["transfer"]["isric-files"]["requests"] == len(host.calls)
    assert receipt["refusals"] == {}


def test_a_second_preparation_is_served_from_the_cache(tmp_path):
    _bridge_or_fail()
    fixture = _fixture()
    hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=_Host(fixture))
    again = _Host(fixture)
    windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=again)
    assert again.calls == []
    assert all(item.cache_hit for item in windows.values())
    assert set(windows.sources.values()) == {"isric-files"}


def test_a_window_cached_from_the_wcs_stays_a_hit_and_is_named(tmp_path):
    """Windows the WCS delivered before it broke are the same pixels; a
    preparation over them asks nobody, and the receipt says the WCS."""
    fixture = _fixture()
    x0, x1, y0, y1 = fixture["window_m"]
    key = f"x{x0:.0f}_{x1:.0f}_y{y0:.0f}_{y1:.0f}"
    cache = tmp_path / "soilgrids_v2"
    cache.mkdir()
    for component in hf.SOILGRIDS_COMPONENTS:
        for depth in hf.SOILGRIDS_DEPTHS:
            path = cache / f"{component}_{depth}_Q0.5_{key}.tif"
            path.write_bytes(b"II*\x00 a cached WCS window")
            hf.record_local_artifact(path, url=hf.SOILGRIDS_WCS_URL.format(
                component=component, depth=depth, x0=x0, x1=x1, y0=y0,
                y1=y1))
    host = _Host(fixture)
    windows = hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host)
    assert host.calls == []
    assert set(windows.sources.values()) == {"isric-wcs"}


def test_every_source_refusing_names_each_and_what_it_said(tmp_path,
                                                          monkeypatch):
    """No silent fall-back to the 30-arc-second soil: both rows refuse,
    and the refusal names both and their answers."""
    monkeypatch.setattr(hf, "_sleep", lambda _seconds: None)
    fixture = _fixture()
    host = _Host(fixture, files_up=False)
    with pytest.raises(hf.HighresFetchRefusal) as caught:
        hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=host)
    text = str(caught.value)
    assert "isric-files (files.isric.org)" in text and "HTTP 503" in text
    assert "isric-wcs (maps.isric.org)" in text and "HTTP 400" in text
    # A source that refused is not asked again for the other layers.
    assert sum("maps.isric.org" in url for url, _, _ in host.calls) == 1


def test_the_wcs_alone_refuses_as_it_did_before(tmp_path):
    fixture = _fixture()
    with pytest.raises(hf.HighresFetchRefusal) as caught:
        hf.fetch_soilgrids(fixture["bbox"], tmp_path, urlopen=_Host(fixture),
                           sources=(hf.SOILGRIDS_SOURCES[1],))
    assert "HTTP 400" in str(caught.value)


def test_the_receipt_names_the_soil_source(tmp_path, monkeypatch):
    _bridge_or_fail()
    fixture = _fixture()
    monkeypatch.setattr(production, "_fetch_terrain",
                        lambda *a, **k: (None, {"terrain_bytes_fetched": 0}))
    raster = SimpleNamespace(receipt=lambda: {"source": "landcover"})
    monkeypatch.setattr(production, "fetch_landcover",
                        lambda *a, **k: ([], raster))

    def outside(*_args, **_kwargs):
        raise hf.CoverageError("outside the land-cover raster")

    monkeypatch.setattr(production, "derive_landcover_window", outside)
    host = _Host(fixture)
    _, _, soil, manifest = production._fetch_and_bind(
        fixture["bbox"], tmp_path, date(2026, 11, 29),
        coverage=SimpleNamespace(), urlopen=host)
    assert len(soil) == 15
    fetch = manifest["soilgrids_fetch"]
    assert set(fetch["sources"].values()) == {"isric-files"}
    assert fetch["transfer"]["isric-files"]["bytes"] == manifest[
        "bytes_fetched"] > 0
    assert all(row["url"].startswith("https://files.isric.org/")
               for row in fetch["layer_indexes"].values())


def test_a_grid_coarser_than_600_m_never_reaches_the_soil_fetch(monkeypatch):
    """The default for grids coarser than 600 m is unchanged: a 3 km grid
    takes no high-resolution block at all, and a 1 km grid builds terrain
    alone, so neither reaches ``fetch_soilgrids``."""
    from woof.static.lambert import LambertGrid

    def grid(dx):
        return LambertGrid(ref_lat=37.62, ref_lon=-122.2, truelat1=30.0,
                           truelat2=60.0, stand_lon=-122.2, dx=dx, dy=dx,
                           e_we=21, e_sn=21)

    def no_soil(*_args, **_kwargs):
        raise AssertionError("a grid coarser than 600 m fetched SoilGrids")

    monkeypatch.setattr(production, "fetch_soilgrids", no_soil)
    monkeypatch.setattr(production, "_fetch_and_bind", no_soil)
    terrain_only = object()
    monkeypatch.setattr(production, "_apply_terrain_only",
                        lambda *a, **k: terrain_only)
    assert production.default_static_highres([3000.0]) is None
    config = production.default_static_highres([3000.0, 1000.0])
    one_km = grid(1000.0)
    assert production.grid_highres_config(config, one_km) is config
    assert production._apply(
        {}, one_km, config=production.grid_highres_config(config, one_km),
        case_date=date(2026, 11, 29), landuse_attrs={},
        urlopen=None) is terrain_only
