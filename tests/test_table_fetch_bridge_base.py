"""The bridge asset base serves a table only when it holds it.

Breakage (3.0.8 packet, fresh install, 30 Nov 2026): with
``WOOF_BRIDGE_ASSET_URL_BASE`` set to the packet folder -- the documented
offline form for the bridge bundle and the kernel images -- ``woof
fetch-tables --wif`` looked for ``QNWFA_QNIFA_SIGMA_MONTHLY.dat`` in the packet
("missing scheme" for a plain path, "No such file" for a file:// URL), and the
Thompson fork tables did the same, so neither reached its pinned public source
and a regional start refused for want of the WIF dataset.  The packet carries
bridges and kernel images, not tables.

These drive the real Rust transfer (rw_fetch) over file:// sources declared in a
fixture source table, so no network is touched.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import table_assets
from woof.core.thompson_contract import TableAsset
from woof.table_assets import TableAssetError

PAYLOAD = b"pinned table bytes\n"
ASSET = TableAsset("coeff.dat", len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())


@pytest.fixture
def declared_source(tmp_path, monkeypatch):
    """A source table whose one row is a packaged copy of ASSET (package://)."""

    package = tmp_path / "package data"
    package.mkdir()
    (package / ASSET.filename).write_bytes(PAYLOAD)
    table = tmp_path / "sources.toml"
    table.write_text('schema = "gpuwm-table-sources-v1"\n[[source]]\n'
                     f'filename = "{ASSET.filename}"\nversion = "pinned-fixture"\n'
                     f'bytes = {ASSET.bytes}\nsha256 = "{ASSET.sha256}"\n'
                     'url = "package://bridge_base_fixture/coeff.dat"\n', encoding="utf-8")
    monkeypatch.setattr(table_assets, "TABLE_SOURCE_PATH", table)
    monkeypatch.setitem(sys.modules, "bridge_base_fixture",
                        SimpleNamespace(data_root=lambda: package))
    monkeypatch.delenv(table_assets.ASSET_URL_BASE_ENV, raising=False)
    return package


def _packet(tmp_path: Path) -> Path:
    """A packet-shaped folder: release assets, no tables."""

    packet = tmp_path / "packet-0123456789ab"
    packet.mkdir()
    (packet / "gpuwm-bridges-v0.0.0-linux-x86_64.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    return packet


@pytest.mark.parametrize("form", ["path", "file-url"])
def test_a_packet_base_without_the_table_falls_through_to_its_pinned_source(
        tmp_path, monkeypatch, declared_source, form):
    packet = _packet(tmp_path)
    value = str(packet) if form == "path" else packet.resolve().as_uri()
    monkeypatch.setenv("WOOF_BRIDGE_ASSET_URL_BASE", value)
    landed = table_assets.fetch_asset_from_sources(tmp_path / "staged", ASSET)
    assert landed.read_bytes() == PAYLOAD


def test_a_base_folder_holding_the_table_serves_it(tmp_path, monkeypatch, declared_source):
    packet = _packet(tmp_path)
    (packet / ASSET.filename).write_bytes(PAYLOAD)
    # The declared source is gone: only the folder can deliver the bytes.
    (declared_source / ASSET.filename).unlink()
    monkeypatch.setenv("WOOF_BRIDGE_ASSET_URL_BASE", str(packet))
    landed = table_assets.fetch_asset_from_sources(tmp_path / "staged", ASSET)
    assert landed.read_bytes() == PAYLOAD


def test_other_bytes_in_the_base_folder_never_land_and_are_passed_over(
        tmp_path, monkeypatch, declared_source, capsys):
    """Another table set's same-named file (the fork and classic freezeH2O.dat share a name and a size)."""
    packet = _packet(tmp_path)
    (packet / ASSET.filename).write_bytes(b"other table bytes!\n")  # same length, other bytes
    monkeypatch.setenv("WOOF_BRIDGE_ASSET_URL_BASE", str(packet))
    landed = table_assets.fetch_asset_from_sources(tmp_path / "staged", ASSET)
    assert landed.read_bytes() == PAYLOAD
    assert "passing over it" in capsys.readouterr().err
    # With no declared source left, the other bytes still never land.
    (declared_source / ASSET.filename).unlink()
    with pytest.raises(TableAssetError, match="pinned object refused"):
        table_assets.fetch_asset_from_sources(tmp_path / "other", ASSET)
    assert not (tmp_path / "other" / ASSET.filename).exists()


def test_offline_refusal_names_the_file_its_pin_and_the_folder(
        tmp_path, monkeypatch, declared_source):
    packet = _packet(tmp_path)
    (declared_source / ASSET.filename).unlink()  # the "network" is down
    monkeypatch.setenv("WOOF_BRIDGE_ASSET_URL_BASE", str(packet))
    with pytest.raises(TableAssetError) as refused:
        table_assets.fetch_asset_from_sources(tmp_path / "staged", ASSET,
                                              offline_command="woof fetch-tables --wif --from DIR")
    message = str(refused.value)
    assert f"place {ASSET.filename} ({ASSET.bytes:,} B, SHA-256 {ASSET.sha256[:12]}...)" in message, message
    assert f"in {packet}," in message, message
    assert "WOOF_BRIDGE_ASSET_URL_BASE" in message, message
    assert "`woof fetch-tables --wif --from DIR`" in message, message
    assert "missing scheme" not in message, message


def test_the_wif_source_is_not_the_bridge_base(monkeypatch, tmp_path):
    from woof.ingest.wif_dataset import WIF_DATASET_DOWNLOAD_BASE, WIF_DATASET_FILE

    monkeypatch.delenv(table_assets.ASSET_URL_BASE_ENV, raising=False)
    monkeypatch.setenv("WOOF_BRIDGE_ASSET_URL_BASE", str(_packet(tmp_path)))
    assert table_assets.wif_asset_url_base() == WIF_DATASET_DOWNLOAD_BASE
    assert table_assets.wif_asset_source() == (
        WIF_DATASET_DOWNLOAD_BASE + "/" + WIF_DATASET_FILE + ".bz2", "bz2")
