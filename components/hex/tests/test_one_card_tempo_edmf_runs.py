"""The one-card door prices tempo_edmf from its measured one-card runs on the WOOF-ArWen route.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 suite speed fold, RTX 5090, 26 Nov 2026): 60 km L127 tempo_edmf was predicted at
25,114.3 MiB + 3,961.8 MiB margin and admitted with 31,642.6 MiB free; both trees ran out of memory (the card at
31,990 MiB). 60 km L55, which ran in 24,288 MiB, stays admitted on that card.
"""
from __future__ import annotations

import pytest

from woof.hex import device_admission as da
from woof.hex import forecast_door as fd

MIB = 1024 * 1024
CELLS = 163_842
FREE, TOTAL = int(31_642.6 * MIB), int(32_149.8 * MIB)   # the RTX 5090's reading in the failed run's ADMISSION line
CARD = da.CardProfile("RTX 5090 (32,607 MiB, sm_120)", 170, 1536)


def _model(levels):
    return fd.resolve_admission_model(_Request(levels))


class _Request:
    def __init__(self, levels):
        self.levels = levels
        self.init = "init.nc"
        self.model = None
        self.stop_on_refusal = False
        self.physics_overrides = ()
        self.physics_backend = "wsm6_column"
        self.local_timestep = False
        self.fullstep_local_timestep = False
        self.physics_suite = "tempo_edmf"
        self.cells = CELLS
        self.lbc_dir = None


@pytest.fixture(autouse=True)
def _card(monkeypatch):
    monkeypatch.setattr(fd, "read_card_profile", lambda device=0: CARD)
    monkeypatch.setattr(fd, "_vertical_interfaces", lambda init: _Request.current + 1)


def _verdict(levels, suite="tempo_edmf", run_margin=None):
    _Request.current = levels
    return fd.admission_verdict(mesh="x1.163842", cells=CELLS, free_bytes=FREE, total_bytes=TOTAL,
                                headroom_bytes=None, registry={}, model=_model(levels), suite=suite,
                                run_margin=run_margin)


def test_60km_l127_is_priced_at_or_above_what_it_held_when_it_ran_out():
    verdict = _verdict(127)
    assert verdict.required_bytes >= 31_990 * MIB * 1.10 - MIB
    assert verdict.required_bytes >= 45_256 * MIB * 1.10 - MIB   # the run measured on a 96 GB card, 30 Nov 2026
    assert verdict.required_bytes > FREE and not verdict.admitted
    assert verdict.suite_runs["suite"] == "tempo_edmf" and verdict.suite_runs["levels"] == 127


def test_the_refusal_names_the_measured_runs_and_the_ways_on():
    with pytest.raises(fd.ForecastDoorRefusal) as refused:
        fd.require_admitted(_verdict(127))
    words = str(refused.value)
    assert "tempo_edmf on one card" in words and "measured one-card runs" in words
    assert "--samehost-devices" in words and "--memory-margin" in words and "Forecast has not started" in words


def test_the_old_price_admitted_it():
    """Without the suite (the door before this fix) the same card admitted the run that ran out of memory."""
    verdict = _verdict(127, suite=None)
    assert verdict.admitted and verdict.suite_runs is None
    assert verdict.required_bytes < 31_990 * MIB


def test_60km_l55_that_ran_stays_admitted():
    verdict = _verdict(55)
    assert verdict.admitted
    assert verdict.required_bytes >= 24_288 * MIB


def test_memory_margin_replaces_the_run_margin_on_the_measured_curve():
    tight = _verdict(127, run_margin=0.0)
    # The curve with no margin: on the column-level line through the completed runs, above the run measured on a
    # 96 GB card (45,256 MiB) and the failed run's 31,990 (tests/test_arwen_l127_admission.py).
    assert tight.required_bytes == pytest.approx(da.arwen_suite_curve_mib(CELLS, 127, "tempo_edmf") * MIB, abs=MIB)
    assert tight.required_bytes > 45_256 * MIB
    assert not tight.admitted   # the run needed more than the card held even with no margin


def test_suites_without_runs_keep_the_footprint_row():
    assert da.arwen_suite_floor_bytes(CELLS, 127, "convection_permitting") is None
    assert da.arwen_suite_floor_bytes(CELLS, 127, None) is None
    model = da.model_for_card(CARD, "global")
    base = da.required_free_bytes(CELLS, model)
    assert da.route_required_free_bytes(CELLS, model, route="arwen", suite=None) == base
    assert da.route_required_free_bytes(CELLS, model, route="arwen", suite="tempo_edmf") > base


def test_every_arwen_row_is_a_tempo_edmf_one_card_run():
    # gfs_v17 (tests/test_gfs_v17_admission.py), rrfs_v2_dev (tests/test_zoom_rrfs_v2_dev_price.py) and
    # rrfs_v2_tempo_candidate (tests/test_rrfs_v2_tempo_candidate_price.py) have rows of their own beside these.
    assert {peak.suite for peak in da.ARWEN_ROUTE_RUN_PEAKS} == {"tempo_edmf", "gfs_v17", "gfs_v17:binary32",
                                                                "rrfs_v2_dev", "rrfs_v2_tempo_candidate"}
    assert all(peak.route == "arwen" and peak.receipt for peak in da.ARWEN_ROUTE_RUN_PEAKS)
