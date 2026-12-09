"""WOOF_GFS_V17_START_FAST: the faster gfs_v17 start build has its own switch (experimental, 3.0.11).

3.0.9 tied the faster build (indexed ring search, land-only categorical remap, ozone in slabs) to GPUWM_FWD_SPEED=1,
which changes forecast values, so a user who wanted a quicker start had to take a different forecast with it. With
the switch unset a run builds its start as in 3.0.9 (THE BREAKAGE THIS PREVENTS: a plain run's start built a new way
before the two builds are shown to write the same bytes).
"""
from __future__ import annotations

import pytest

from woof import gfs_v17_start as S


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("WOOF_GFS_V17_START_FAST", "GPUWM_FWD_SPEED", "WOOF_GFS_V17_START_INDEXED", "WOOF_GFS_V17_OZONE_SLAB"):
        monkeypatch.delenv(k, raising=False)


def test_unset_builds_the_start_as_309(monkeypatch):
    assert not S._start_speed_enabled() and not S._indexed_remap_enabled()
    assert S._ozone_slab_cells() == 1 << 62
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert S._start_speed_enabled() and S._indexed_remap_enabled()
    assert S._ozone_slab_cells() == S.OZONE_SLAB_CELLS


def test_one_opts_in_without_fwd_speed(monkeypatch):
    monkeypatch.setenv("WOOF_GFS_V17_START_FAST", "1")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "0")
    assert S._start_speed_enabled() and S._indexed_remap_enabled()


def test_zero_builds_the_308_way(monkeypatch):
    monkeypatch.setenv("WOOF_GFS_V17_START_FAST", "0")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert not S._start_speed_enabled() and not S._indexed_remap_enabled()
    assert S._ozone_slab_cells() == 1 << 62


def test_the_indexed_search_keeps_its_own_word(monkeypatch):
    monkeypatch.setenv("WOOF_GFS_V17_START_FAST", "1")
    monkeypatch.setenv("WOOF_GFS_V17_START_INDEXED", "0")
    assert S._start_speed_enabled() and not S._indexed_remap_enabled()


def test_a_bad_value_is_refused_by_name(monkeypatch):
    monkeypatch.setenv("WOOF_GFS_V17_START_FAST", "maybe")
    with pytest.raises(ValueError, match="WOOF_GFS_V17_START_FAST"):
        S._start_speed_enabled()
