"""The gfs_v17 start's soil-colour tiles, and the builder's downloads, are fetched again on a transient network
failure. THE BREAKAGE IT PREVENTS: the 0.7.10 release door's two-rank gfs_v17 run (120 km, GFS 2026-12-16T12) stopped
at "Remote end closed connection without response": the server dropped one of the six parallel tile requests (tile 2),
and each was tried once."""
import hashlib
import http.client
import io
import urllib.error
import urllib.request

import pytest

from woof.hex import assets
from woof.hex import gfs_v17_builder as builder
from woof.hex import gfs_v17_start as start

DATA = b"soil colour tile bytes"


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _fake_net(monkeypatch, failures):
    """urlopen that raises failures[url] (a list, consumed in order) before answering DATA."""
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        queue = failures.get(url, [])
        if queue:
            raise queue.pop(0)
        return _Response(DATA)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(start, "O3MR_RETRY_BASE_S", 0.0)
    return calls


def _tiles(monkeypatch, tmp_path):
    monkeypatch.setattr(assets, "hex_cache_root", lambda: tmp_path)
    monkeypatch.delenv("WOOF_OFFLINE", raising=False)
    monkeypatch.setattr(start, "SOIL_COLOR_PINS", {t: (len(DATA), hashlib.sha256(DATA).hexdigest()) for t in range(1, 7)})
    return f"{start.FIX_BUCKET}/C768.mx025.soil_color.tile2.nc"


def test_a_dropped_tile_request_is_tried_again(monkeypatch, tmp_path):
    url = _tiles(monkeypatch, tmp_path)
    calls = _fake_net(monkeypatch, {url: [http.client.RemoteDisconnected("Remote end closed connection without response")]})
    paths = start.soil_color_tiles()
    assert [p.read_bytes() for p in paths] == [DATA] * 6
    assert calls.count(url) == 2 and len(calls) == 7
    assert not list(paths[0].parent.glob("*.part"))


def test_a_missing_tile_stops_at_once(monkeypatch, tmp_path):
    url = _tiles(monkeypatch, tmp_path)
    calls = _fake_net(monkeypatch, {url: [urllib.error.HTTPError(url, 404, "Not Found", None, None)]})
    with pytest.raises(urllib.error.HTTPError):
        start.soil_color_tiles()
    assert calls.count(url) == 1


def test_a_builder_download_is_tried_again(monkeypatch, tmp_path):
    url = "https://example.invalid/donor.grib2"
    calls = _fake_net(monkeypatch, {url: [ConnectionResetError(104, "Connection reset by peer")]})
    out = builder._download(url, tmp_path / "donor.grib2")
    assert out.read_bytes() == DATA and calls == [url, url]
