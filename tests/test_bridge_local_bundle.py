"""An offline site, or one ahead of a release's published assets, stages on-demand tools locally.

The 3.0.8 usability round: ``rw_soundings`` (the column and sounding
renderer) is fetched on demand from the release bundle by HTTP range, the
release answered 404 before it was published, and rows 10 and 11 wrote no
column store ("RendererUnavailable ... HTTP Error 404").  Nothing an offline
site could set helped: ``WOOF_BRIDGE_ASSET_URL_BASE`` was a URL base for a
range server, and ``fetch-bridges --partial`` refused ``--from``.  These hold
the fix: the variable may name a local folder holding the bundle (or a
``file://`` URL, or the zip itself), every on-demand staging reads it there
under the same pins, and the failure names that way.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import pytest

from woof import bridge_assets as assets
from woof import bridges
from woof.bridge_partial import fetch_partial


_PAYLOADS = {"rw_soundings": b"sounding launcher" * 20,
             "rw_wrfbatch": b"renderer" * 300,
             "rw_fetch": b"gpuwm-rw-fetch-v1\0" + b"fetch" * 300}
_BUNDLE_NAME = "gpuwm-bridges-v3.0.8-linux-x86_64.zip"


def _no_network(_request):
    raise AssertionError("a local bundle was read over the network")


@pytest.fixture
def local_bundle(tmp_path, monkeypatch):
    folder = tmp_path / "packet"
    folder.mkdir()
    archive = folder / _BUNDLE_NAME
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, payload in _PAYLOADS.items():
            zf.writestr(name, payload)
    data = archive.read_bytes()
    bundle = assets.BundlePin("linux-x86_64", _BUNDLE_NAME, len(data),
                              hashlib.sha256(data).hexdigest(), tuple(
        assets.BinaryPin(name, name, len(payload), hashlib.sha256(payload).hexdigest())
        for name, payload in _PAYLOADS.items()))
    pins = assets.BridgePins("v3.0.8", {bundle.platform: bundle})
    monkeypatch.setattr(assets, "verify_contract_marker", lambda *_: None)
    monkeypatch.delenv(assets.ASSET_URL_BASE_ENV, raising=False)
    return pins, bundle, folder, archive


@pytest.mark.parametrize("spelling", ["folder", "file-url", "archive"])
def test_the_variable_names_a_local_bundle_and_the_tool_is_read_from_it(
        local_bundle, tmp_path, monkeypatch, spelling):
    pins, bundle, folder, archive = local_bundle
    value = {"folder": str(folder), "file-url": folder.resolve().as_uri(),
             "archive": str(archive)}[spelling]
    monkeypatch.setenv(assets.ASSET_URL_BASE_ENV, value)
    dest = tmp_path / "bridges"
    installed = fetch_partial(pins, bundle, dest, ["rw_soundings"],
                              progress=lambda *_: None, urlopen_fn=_no_network)
    assert {path.name for path in installed} == {"rw_soundings"}
    assert (dest / "rw_soundings").read_bytes() == _PAYLOADS["rw_soundings"]


def test_a_bundle_that_is_not_this_release_is_refused(local_bundle, tmp_path, monkeypatch):
    from dataclasses import replace

    pins, bundle, folder, _archive = local_bundle
    monkeypatch.setenv(assets.ASSET_URL_BASE_ENV, str(folder))
    other = replace(bundle, sha256="0" * 64)
    with pytest.raises(assets.BridgeAssetError, match="SHA-256"):
        fetch_partial(pins, other, tmp_path / "bridges", ["rw_soundings"],
                      urlopen_fn=_no_network)
    assert not (tmp_path / "bridges" / "rw_soundings").exists()


def test_a_folder_without_the_bundle_says_which_file_it_needs(local_bundle, tmp_path, monkeypatch):
    pins, bundle, _folder, _archive = local_bundle
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(assets.ASSET_URL_BASE_ENV, str(empty))
    with pytest.raises(assets.BridgeAssetError, match=_BUNDLE_NAME.replace(".", r"\.")):
        fetch_partial(pins, bundle, tmp_path / "bridges", ["rw_soundings"],
                      urlopen_fn=_no_network)


def test_fetch_bridges_partial_reads_from_a_folder(local_bundle, tmp_path, monkeypatch):
    pins, _bundle, folder, _archive = local_bundle
    monkeypatch.setattr(assets, "load_pins", lambda: pins)
    monkeypatch.setattr(assets, "host_platform", lambda: "linux-x86_64")
    monkeypatch.setattr(assets, "_default_urlopen", _no_network)
    parser = argparse.ArgumentParser()
    assets.register_cli(parser.add_subparsers(dest="command"))
    dest = tmp_path / "bridges"
    args = parser.parse_args(["fetch-bridges", "--partial", "--artifact", "rw_soundings",
                              "--from", str(folder), "--dest", str(dest)])
    assert assets.fetch_bridges_main(args) == 0
    assert (dest / "rw_soundings").read_bytes() == _PAYLOADS["rw_soundings"]


def test_the_on_demand_failure_names_the_local_route(local_bundle, tmp_path, monkeypatch):
    pins, _bundle, _folder, _archive = local_bundle
    from woof import bridge_partial

    monkeypatch.setattr(assets, "load_pins", lambda: pins)
    monkeypatch.setattr(assets, "host_platform", lambda: "linux-x86_64")
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: tmp_path / "bridges")

    def not_published(*_args, **_kwargs):
        raise assets.BridgeAssetError(
            "partial fetch failed: the release bundle could not be read from "
            "https://example.invalid: HTTP Error 404: Not Found")

    monkeypatch.setattr(bridge_partial, "fetch_partial", not_published)
    monkeypatch.delitem(bridges._ON_DEMAND_ATTEMPTS, "rw_soundings", raising=False)
    try:
        assert bridges._fetch_on_demand_locked("rw_soundings") is False
        said = bridges.on_demand_failure("rw_soundings")
    finally:
        bridges._ON_DEMAND_ATTEMPTS.pop("rw_soundings", None)
    assert "HTTP Error 404" in said
    assert assets.ASSET_URL_BASE_ENV in said and _BUNDLE_NAME in said


def test_the_default_route_is_the_release_asset_the_packet_carries(monkeypatch):
    """Once the release is published, the default path is the packet's own zip name."""

    monkeypatch.delenv(assets.ASSET_URL_BASE_ENV, raising=False)
    bundle = assets.BundlePin("linux-x86_64", _BUNDLE_NAME, 1, "0" * 64, ())
    pins = assets.BridgePins("v3.0.8", {bundle.platform: bundle})
    assert assets.bundle_url(pins, bundle) == (
        f"{bridges.REPOSITORY_URL}/releases/download/v3.0.8/{_BUNDLE_NAME}")


def test_staging_on_first_use_is_a_progress_line_not_a_warning(local_bundle, tmp_path,
                                                               monkeypatch, capsys):
    """The 3.0.11 fresh-install walk: every first run printed "warning: rw_soundings is
    fetched on demand ...", ordinary first-use staging labelled as a warning."""

    pins, _bundle, folder, _archive = local_bundle
    monkeypatch.setattr(assets, "load_pins", lambda: pins)
    monkeypatch.setattr(assets, "host_platform", lambda: "linux-x86_64")
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: tmp_path / "bridges")
    monkeypatch.setenv(assets.ASSET_URL_BASE_ENV, str(folder))
    monkeypatch.delitem(bridges._ON_DEMAND_ATTEMPTS, "rw_soundings", raising=False)
    try:
        assert bridges._fetch_on_demand_locked("rw_soundings") is True
    finally:
        bridges._ON_DEMAND_ATTEMPTS.pop("rw_soundings", None)
    err = capsys.readouterr().err
    assert "warning:" not in err
    assert (f"note: staging rw_soundings on first use: the platform wheel does not carry it, "
            f"so its pinned copy is fetched from this release's bundle into {tmp_path / 'bridges'}"
            in err)
    assert (tmp_path / "bridges" / "rw_soundings").read_bytes() == _PAYLOADS["rw_soundings"]
