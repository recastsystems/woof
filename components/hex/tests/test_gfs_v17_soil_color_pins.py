# SPDX-License-Identifier: Apache-2.0
"""The six C768 soil-colour tiles the gfs_v17 start fetches are pinned by size and sha256.

THE BREAKAGE THIS PREVENTS: the tiles were fetched from NOAA with no check, so a truncated or replaced file would have
given Noah-MP a wrong soil colour on every land cell without a word; and with WOOF_OFFLINE=1 a missing tile must stop
the start naming the file and its URL, not try the network.
"""
from __future__ import annotations

import re

import pytest

from woof.hex import gfs_v17_start as s


def test_every_tile_is_pinned():
    assert sorted(s.SOIL_COLOR_PINS) == [1, 2, 3, 4, 5, 6]
    for size, digest in s.SOIL_COLOR_PINS.values():
        assert size > 0 and re.fullmatch(r"[0-9a-f]{64}", digest)


def test_offline_refuses_a_missing_tile_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match=r"C768\.mx025\.soil_color\.tile1\.nc.*noaa-nws-global-pds"):
        s.soil_color_tiles()


def test_a_wrong_tile_in_the_cache_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path))
    folder = tmp_path / "gfs-fix" / "orog" / "20240917" / "C768" / "sfc"
    folder.mkdir(parents=True)
    (folder / "C768.mx025.soil_color.tile1.nc").write_bytes(b"not a tile")
    with pytest.raises(ValueError, match=r"tile1\.nc is wrong"):
        s.soil_color_tiles()
