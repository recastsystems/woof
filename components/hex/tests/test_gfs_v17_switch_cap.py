"""The binary32 state switch is never priced above the plain gfs_v17 state at the same shape.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026): past 55 levels the gfs_v17:binary32 key scaled
its 55-level curve by levels, so 120 km at 127 levels with GPUWM_FWD_SPEED=1 was priced at 42,768.5 MiB free while
the binary64 state of the same shape is held to 31,642.6 MiB by a completed 32 GB run: a 32 GB card was refused only
with the speed switch on (docs/gfs-v17.md says the 127-level grid fits 32 GB and fast mode runs on it).
"""
from __future__ import annotations

import pytest

from woof.hex import device_admission as da
from woof.hex import forecast_door as fd

MIB = 1024 * 1024
C120, C60 = 40_962, 163_842
FREE32, TOTAL32 = int(31_642.6 * MIB), int(32_149.8 * MIB)


@pytest.fixture(autouse=True)
def _measured_rows_alone(monkeypatch):
    """The measured rows' own prices: gpuwm 3.0.18 reads the drag coordinate without the step-1 copy gpuwm 3.0.14 to
    3.0.17 make, which test_gfs_v17_step_one_copy_price.py prices."""
    monkeypatch.setattr("woof.hex.gfs_v17_drag_coordinate.installed_gpuwm", lambda: "3.0.18")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("WOOF_GFS_V17_FP32_POOL", "GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)


def _verdict(cells, levels, free, total):
    model = da.replace(fd.FOOTPRINT_MODEL, levels=levels) if levels != fd.FOOTPRINT_MODEL.levels else None
    return fd.admission_verdict(mesh="x1.40962" if cells == C120 else "x1.163842", cells=cells, free_bytes=free,
                                total_bytes=total, headroom_bytes=None, registry={}, model=model, suite="gfs_v17")


def test_fast_switch_at_127_levels_is_priced_no_higher_than_binary64():
    fast = da.arwen_suite_floor_bytes(C120, 127, "gfs_v17:binary32")
    plain = da.arwen_suite_floor_bytes(C120, 127, "gfs_v17")
    assert fast <= plain
    assert fast <= int(31_642.6 * MIB)


def test_fast_switch_120km_127_levels_is_admitted_on_a_32gb_card(monkeypatch):
    assert _verdict(C120, 127, FREE32, TOTAL32).admitted                 # binary64, as before
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert da.admission_suite("gfs_v17") == "gfs_v17:binary32"
    verdict = _verdict(C120, 127, FREE32, TOTAL32)
    assert verdict.admitted, verdict.required_bytes / MIB


def test_cap_never_lowers_a_shape_the_switch_was_measured_at():
    # 60 km at 55 levels: the binary32 card-fit row (31,600 MiB, two 24 h runs of 0.7.8) stands, less the physics
    # scratch a card without room for it does not hold (woof.hex.physics_scratch).
    assert abs(da.arwen_suite_floor_bytes(C60, 55, "gfs_v17:binary32") - int((31_600.0 - 2_723.0) * MIB)) <= MIB
    # 120 km at 55 levels: the binary32 card-fit row (13,112 MiB) stands.
    assert abs(da.arwen_suite_floor_bytes(C120, 55, "gfs_v17:binary32") - int(13_112.0 * MIB)) <= MIB
    assert da.switch_base_suite("gfs_v17:binary32") == "gfs_v17"
    assert da.switch_base_suite("gfs_v17") is None and da.switch_base_suite("tempo_edmf") is None


def test_shared_card_floor_is_capped_the_same_way():
    fast = da.arwen_shared_card_floor_bytes([C120], 127, "gfs_v17:binary32")
    plain = da.arwen_shared_card_floor_bytes([C120], 127, "gfs_v17")
    assert fast <= plain
