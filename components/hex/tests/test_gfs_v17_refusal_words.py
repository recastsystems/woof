"""A gfs_v17 memory refusal names only remedies that are true for the card it read.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026, one 16 GB card, 15,610.5 MiB free of 15,841.8):
the plain global run from a GFS start (gfs_v17, 120 km, 55 levels) was refused asking 20,002.4 MiB, and the text
ended by offering a smaller --memory-margin (18,184.0 MiB at margin 0: it cannot fit), named neither
GPUWM_FWD_SPEED=1 (13,112 MiB, which fits) nor --physics-row mpas, and with the switch on quoted the uncapped
16,838 MiB curve beside a 13,112 MiB ask.
"""
from __future__ import annotations

import pytest

from woof.hex import device_admission as da
from woof.hex import forecast_door as fd

MIB = 1024 * 1024
C120 = 40_962
FREE16, TOTAL16 = int(15_610.5 * MIB), int(15_841.8 * MIB)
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


def _refusal(free, total, levels=55):
    model = da.replace(fd.FOOTPRINT_MODEL, levels=levels) if levels != fd.FOOTPRINT_MODEL.levels else None
    verdict = fd.admission_verdict(mesh="x1.40962", cells=C120, free_bytes=free, total_bytes=total,
                                   headroom_bytes=None, registry={}, model=model, suite="gfs_v17")
    assert not verdict.admitted
    with pytest.raises(fd.ForecastDoorRefusal) as refused:
        fd.require_admitted(verdict)
    return verdict, str(refused.value)


def test_16gb_refusal_names_the_fast_switch_and_the_mpas_row_and_no_margin_that_cannot_fit():
    verdict, text = _refusal(FREE16, TOTAL16)
    assert verdict.suite_runs["margin_zero_bytes"] > FREE16
    assert "give --memory-margin a smaller share" not in text
    assert "A smaller --memory-margin does not fit this card" in text and "18,184.0 MiB" in text
    assert "GPUWM_FWD_SPEED=1" in text and "WOOF_GFS_V17_FP32_POOL=1" in text
    assert "which this card has free" in text
    assert "--physics-row mpas" in text


def test_margin_is_still_offered_where_margin_zero_fits():
    # 120 km, 55 levels, binary64 at margin 0 is 18,184 MiB: a card with 19,000 MiB free is short only by the margin.
    _, text = _refusal(int(19_000.0 * MIB), int(19_500.0 * MIB))
    assert "give --memory-margin a smaller share" in text


def test_capped_binary32_words_quote_the_cap_not_only_the_curve(monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    words = da.arwen_suite_runs_words(C120, 55, "gfs_v17:binary32")
    assert "asked 13,112.0 MiB" in words and "a completed run of this shape or larger caps it" in words
    model = None
    verdict = fd.admission_verdict(mesh="x1.40962", cells=C120, free_bytes=int(12_000.0 * MIB),
                                   total_bytes=TOTAL16, headroom_bytes=None, registry={}, model=model,
                                   suite="gfs_v17")
    with pytest.raises(fd.ForecastDoorRefusal) as refused:
        fd.require_admitted(verdict)
    assert "asked 13,112.0 MiB" in str(refused.value)


def test_uncapped_shape_words_are_unchanged():
    words = da.arwen_suite_runs_words(163_842, 55, "gfs_v17")
    assert "asked" not in words
