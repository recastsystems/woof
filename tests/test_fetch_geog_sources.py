"""The geography door asks every source of an archive before it gives up.

The breakage: on 3 Dec 2026 a public server refused a rented machine with
HTTP 403.  The geography door asked only one source per archive, so one
refusal from the project's mirror ended the fetch although NCAR serves the
same pinned bytes.
"""

from __future__ import annotations

import io
import json
import urllib.error
from dataclasses import replace

import pytest

from woof import geog_assets
from woof.geog_assets import GEOG_FETCH_MANIFEST_NAME, fetch_geog
from test_fetch_geog import _build_archive, _fake_transport, _pin


def _refusing_mirror(files):
    served = _fake_transport(files)

    def urlopen_fn(request):
        if request.full_url.startswith(geog_assets.HF_MIRROR_BASE_URL):
            served.calls.append(request)
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden",
                                         {}, io.BytesIO())
        return served(request)
    urlopen_fn.calls = served.calls
    return urlopen_fn


def test_a_refusing_mirror_is_passed_over_and_ncar_serves_the_same_pin(
        tmp_path, monkeypatch):
    monkeypatch.delenv(geog_assets.GEOG_URL_BASE_ENV, raising=False)
    payload = _build_archive(("lake_depth",))
    pin = replace(_pin("lake_depth", payload), required_by=(),
                  optional_for=(geog_assets.GEOG_CONSUMER_WRF,),
                  available_sources=("hf", "ncar"))
    monkeypatch.setattr(geog_assets, "GEOG_ARCHIVES", (pin,))
    transport = _refusing_mirror({pin.filename: payload})
    assert fetch_geog(root=tmp_path, datasets=("lake_depth",), source="hf",
                      urlopen_fn=transport, progress=lambda message: None) == 1
    asked = [call.full_url for call in transport.calls]
    assert asked[0].startswith(geog_assets.HF_MIRROR_BASE_URL)
    assert any(url.startswith(geog_assets.NCAR_BASE_URL) for url in asked)
    record = json.loads((tmp_path / GEOG_FETCH_MANIFEST_NAME).read_text())[
        "archives"][pin.filename]
    assert record["source"] == "ncar"
    assert record["url"].startswith(geog_assets.NCAR_BASE_URL)


def test_when_every_source_fails_the_refusal_names_each_and_the_hand_fix(
        tmp_path, monkeypatch):
    monkeypatch.delenv(geog_assets.GEOG_URL_BASE_ENV, raising=False)
    payload = _build_archive(("lake_depth",))
    pin = replace(_pin("lake_depth", payload), required_by=(),
                  optional_for=(geog_assets.GEOG_CONSUMER_WRF,),
                  available_sources=("hf", "ncar"))
    monkeypatch.setattr(geog_assets, "GEOG_ARCHIVES", (pin,))

    def urlopen_fn(request):
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {},
                                     io.BytesIO())

    with pytest.raises(geog_assets.GeogFetchError) as failure:
        fetch_geog(root=tmp_path, datasets=("lake_depth",), source="hf",
                   urlopen_fn=urlopen_fn, progress=lambda message: None)
    text = str(failure.value)
    assert "[1] " + geog_assets.HF_MIRROR_BASE_URL in text
    assert "[2] " + geog_assets.NCAR_BASE_URL in text
    assert pin.archive_sha256 in text and "To fix it by hand" in text


def test_a_refusing_ncar_is_passed_over_and_the_mirror_serves_the_same_pin(
        tmp_path, monkeypatch):
    """Recast WOOF asks NCAR first. On 18 Dec 2026 NCAR refused connections and a fresh fetch stopped there,
    although the mirror serves the same pinned bytes."""
    monkeypatch.delenv(geog_assets.GEOG_URL_BASE_ENV, raising=False)
    payload = _build_archive(("lake_depth",))
    pin = replace(_pin("lake_depth", payload), required_by=(),
                  optional_for=(geog_assets.GEOG_CONSUMER_WRF,),
                  available_sources=("hf", "ncar"))
    monkeypatch.setattr(geog_assets, "GEOG_ARCHIVES", (pin,))
    served = _fake_transport({pin.filename: payload})

    def urlopen_fn(request):
        if request.full_url.startswith(geog_assets.NCAR_BASE_URL):
            served.calls.append(request)
            raise urllib.error.URLError(ConnectionRefusedError("refused"))
        return served(request)

    assert fetch_geog(root=tmp_path, datasets=("lake_depth",),
                      source=geog_assets.resolve_source(None, False),
                      urlopen_fn=urlopen_fn, progress=lambda message: None) == 1
    assert served.calls[0].full_url.startswith(geog_assets.NCAR_BASE_URL)
    record = json.loads((tmp_path / GEOG_FETCH_MANIFEST_NAME).read_text())[
        "archives"][pin.filename]
    assert record["source"] == "hf"
    assert record["url"].startswith(geog_assets.HF_MIRROR_BASE_URL)


def test_accepting_changed_ncar_bytes_never_turns_to_the_mirror(tmp_path, monkeypatch):
    monkeypatch.delenv(geog_assets.GEOG_URL_BASE_ENV, raising=False)
    payload = _build_archive(("lake_depth",))
    pin = replace(_pin("lake_depth", payload), required_by=(),
                  optional_for=(geog_assets.GEOG_CONSUMER_WRF,),
                  available_sources=("hf", "ncar"))
    monkeypatch.setattr(geog_assets, "GEOG_ARCHIVES", (pin,))
    asked = []

    def urlopen_fn(request):
        asked.append(request.full_url)
        raise urllib.error.URLError(ConnectionRefusedError("refused"))

    with pytest.raises(geog_assets.GeogFetchError):
        fetch_geog(root=tmp_path, datasets=("lake_depth",), source="ncar", allow_drift=True,
                   urlopen_fn=urlopen_fn, progress=lambda message: None)
    assert asked and all(url.startswith(geog_assets.NCAR_BASE_URL) for url in asked)
