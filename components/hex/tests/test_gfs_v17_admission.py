"""gfs_v17 is priced from its own measured one-card runs, with the binary32 state under its own key.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 with gfs_v17, 1 Dec 2026): with no rows of its own a 60 km 55-level gfs_v17
run was priced from the general curve (14,000.8 MiB required in the door's own receipts), so a 32 GB card was admitted
for the default binary64 state, whose run holds 37,713 MiB.  Now that card is refused by name, the refusal names the
switch that runs there (WOOF_GFS_V17_FP32_POOL=1) on a larger card, and tempo_edmf's prices do not move.

THE BREAKAGE THE 60 km BINARY32 FLOOR PREVENTS (woof hex 0.7.5 user run, 4 Dec 2026): the binary32 state at 60 km had
been admitted on a 32 GB card from four runs of 1 Dec, made before the scalar sub-steps of 0.7.4; a plain 6 h run from
GFS 4 Dec 00Z sub-stepped its scalars and ran out of card memory there twice, part-way through.  It is refused before
the start now.
"""
from __future__ import annotations

import pytest

from woof.hex import device_admission as da
from woof.hex import forecast_door as fd

MIB = 1024 * 1024
C120, C60 = 40_962, 163_842
FREE32, TOTAL32 = int(31_642.6 * MIB), int(32_149.8 * MIB)   # the 32 GB card's ADMISSION reading in the gfs_v17 runs
FREE96, TOTAL96 = int(97_000.0 * MIB), int(97_400.0 * MIB)   # a 96 GB card, idle
POOL = "WOOF_GFS_V17_FP32_POOL"


@pytest.fixture(autouse=True)
def _measured_rows_alone(monkeypatch):
    """The measured rows' own prices: gpuwm 3.0.18 reads the drag coordinate without the step-1 copy gpuwm 3.0.14 to
    3.0.17 make, which test_gfs_v17_step_one_copy_price.py prices."""
    monkeypatch.setattr("woof.hex.gfs_v17_drag_coordinate.installed_gpuwm", lambda: "3.0.18")


def _verdict(cells, levels, free, total, *, suite="gfs_v17"):
    model = da.replace(fd.FOOTPRINT_MODEL, levels=levels) if levels != fd.FOOTPRINT_MODEL.levels else None
    return fd.admission_verdict(mesh="x1.40962" if cells == C120 else "x1.163842", cells=cells, free_bytes=free,
                                total_bytes=total, headroom_bytes=None, registry={}, model=model, suite=suite)


@pytest.fixture(autouse=True)
def _clean_switch(monkeypatch):
    for name in (POOL, "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)


def test_every_row_covers_its_peak_and_each_key_has_rows():
    rows = [peak for peak in da.ARWEN_ROUTE_RUN_PEAKS if str(peak.suite).startswith("gfs_v17")]
    assert {peak.suite for peak in rows} == {"gfs_v17", "gfs_v17:binary32"}
    superseded = da.superseded_floors(rows)
    for peak in rows:
        assert peak.route == "arwen" and peak.ranks == 1 and not peak.ngw
        if peak in superseded:    # a floor a later completed run contradicts: of a build since fixed, no point
            assert peak.lower_bound
            continue
        assert da.arwen_suite_curve_mib(peak.cells, peak.levels, peak.suite) >= peak.peak_mib - 1e-6
        if peak.lower_bound:      # a run that ran out of memory: a floor, never a point of the line
            continue
        fixed, slope = da.arwen_column_level_line(peak.suite)
        assert slope > 0 and fixed + slope * peak.levels * peak.cells >= peak.peak_mib - 1e-6
        for word in ("RTX", "GeForce", "B200", "B300", "H100", "H200", "A100", "box ", "lane"):
            assert word not in peak.receipt, (word, peak.receipt)


def test_60km_default_state_is_refused_on_a_32gb_card_naming_the_switch():
    verdict = _verdict(C60, 55, FREE32, TOTAL32)
    assert not verdict.admitted
    assert verdict.required_bytes >= 37_713.0 * 1.10 * MIB - MIB
    assert verdict.suite_runs["suite"] == "gfs_v17" and "37,713 MiB" in verdict.suite_runs["runs"]
    assert POOL in verdict.suite_runs["switch"]
    with pytest.raises(fd.ForecastDoorRefusal) as refused:
        fd.require_admitted(verdict)
    assert f"{POOL}=1" in str(refused.value) and "gfs_v17 on one card" in str(refused.value)


def test_60km_binary32_state_is_admitted_on_an_idle_32gb_card_and_refused_beside_another_job(monkeypatch):
    """Two 24 h runs of 0.7.8 completed there (ARWEN_CARD_FITS); 0.7.5 to 0.7.7 refused every 32 GB card."""
    monkeypatch.setenv(POOL, "1")
    verdict = _verdict(C60, 55, FREE32, TOTAL32)
    assert verdict.admitted and abs(verdict.required_bytes - int(28_877.0 * MIB)) <= MIB
    assert _verdict(C60, 55, int(29_500 * MIB), TOTAL32).admitted        # a display and a browser beside it (0.7.15)
    beside = _verdict(C60, 55, int(28_600 * MIB), TOTAL32)               # 3 GB held by something else
    assert not beside.admitted and beside.suite_runs["suite"] == "gfs_v17:binary32"
    with pytest.raises(fd.ForecastDoorRefusal) as refused:
        fd.require_admitted(beside)
    assert "Forecast has not started" in str(refused.value)
    assert _verdict(C60, 55, FREE96, TOTAL96).admitted
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "strict")   # the engine runs the binary32 state in fast numerics only
    assert _verdict(C60, 55, FREE96, TOTAL96).suite_runs["suite"] == "gfs_v17"      # priced as the default state
    assert not _verdict(C60, 55, FREE32, TOTAL32).admitted                           # and refused on the 32 GB card


def test_127_levels_120km_fits_the_32gb_card_and_60km_a_96gb_card():
    assert _verdict(C120, 127, FREE32, TOTAL32).admitted
    assert not _verdict(C60, 127, FREE32, TOTAL32).admitted
    big = _verdict(C60, 127, FREE96, TOTAL96)
    assert big.admitted and big.required_bytes >= 74_342.0 * 1.10 * MIB - MIB


def test_60km_binary32_state_fits_what_an_idle_32gb_card_reads(monkeypatch):
    # An idle card reads 31,642.5 or 31,642.6 MiB free; a price at that figure was refused "short by 0.0 MiB" before.
    monkeypatch.setenv(POOL, "1")
    fit = da.arwen_card_fit(C60, 55, "gfs_v17:binary32")
    assert fit is not None and fit.cells == C60 and fit.free_mib == 31_600.0
    for free_mib in (31_642.5, 31_642.6, 32_149.8):
        assert _verdict(C60, 55, int(free_mib * MIB), TOTAL32).admitted, free_mib
    # One column more asks one column's rise more (no step at the completed shape, 0.7.12). The 60 km globe with a 30 km
    # box (184,939 cells) fits too with the compact scratch; a mesh a little larger asks more than an idle card has.
    assert _verdict(163_843, 55, int(31_642.6 * MIB), TOTAL32).admitted
    assert da.arwen_suite_floor_bytes(163_843, 55, "gfs_v17:binary32", numerics="fast") < int(28_878.0 * MIB)
    assert _verdict(184_939, 55, int(31_642.6 * MIB), TOTAL32).admitted
    assert not _verdict(190_000, 55, int(31_642.6 * MIB), TOTAL32).admitted


def test_a_card_fit_only_caps_its_own_shape():
    at = da.arwen_suite_floor_bytes(C120, 127, "gfs_v17", numerics="fast")   # the row is a default-numerics run
    assert abs(at - int(31_600.0 * MIB)) <= MIB                       # under the idle 32 GB card's 31,642.6 (0.7.8)
    curve = da.arwen_suite_curve_mib(C120, 127, "gfs_v17")
    assert int(round(curve * 1.10 * MIB)) > at                       # the margin alone would refuse that card
    other = da.arwen_suite_floor_bytes(C120, 55, "gfs_v17")
    assert other >= da.arwen_suite_curve_mib(C120, 55, "gfs_v17") * 1.10 * MIB - MIB


def test_tempo_edmf_prices_do_not_move():
    for cells, levels, mib in ((C60, 55, 29_899), (C120, 127, 21_516)):
        assert round(da.arwen_suite_floor_bytes(cells, levels, "tempo_edmf") / MIB) == mib
    assert da.admission_suite("tempo_edmf", {POOL: "1"}) == "tempo_edmf"


# 15 km (x1.2621442, 55 levels) by card count, local columns a rank: six cards 444,107 to 444,566, eight about 333,400,
# four about 664,000. This release's own multi-card run: 30 km on two 96 GB cards (97,887 MiB; the door read 96,752
# free), 327,681 local columns a rank, 82,888 and 83,213 MiB a card at its peak (1 Hz card readings, 120 of 120 steps).
LOCAL15_6, LOCAL15_8, LOCAL15_4, FREE96_BOX, CARD96 = 444_566, 333_400, 664_000, 96_752.0, 97_887.0
LOCAL30_2, PEAK30_2 = 327_681, 83_213.0


@pytest.mark.parametrize("local", [444_107, 444_260, LOCAL15_6])
def test_15km_on_six_96gb_cards_is_refused_without_a_run_of_this_code(local):
    """THE BREAKAGE THIS PREVENTS (woof hex 0.7.0, 1 Dec 2026): a card-fit row admitted six 96 GB cards at 96,650 MiB a
    card from a run of an earlier tree, while this release's runs hold more a column (60 km on one card 40,923 MiB at
    its peak against that tree's 37,713): six cards were let in with 100 MiB to spare for a run whose first steps would
    not fit. No run of this code backs six cards, so the line through this release's runs decides."""
    assert da.arwen_card_fit(local, 55, "gfs_v17") is None
    assert da.arwen_shared_card_floor_bytes([local], 55, "gfs_v17") > CARD96 * MIB
    assert "444,566" not in da.arwen_card_fit_words(55, "gfs_v17")


def test_15km_on_eight_96gb_cards_is_admitted_and_the_two_card_run_is_priced_over_its_peak():
    assert da.arwen_shared_card_floor_bytes([LOCAL15_8], 55, "gfs_v17") < FREE96_BOX * MIB
    need = da.arwen_shared_card_floor_bytes([LOCAL30_2], 55, "gfs_v17")
    assert PEAK30_2 * MIB <= need <= FREE96_BOX * MIB       # over what the cards held, inside what they offer


def test_15km_on_four_cards_is_refused_and_the_one_card_prices_stand():
    assert da.arwen_shared_card_floor_bytes([LOCAL15_4], 55, "gfs_v17") > 97_887 * MIB
    assert round(da.arwen_suite_floor_bytes(C60, 55, "gfs_v17") / MIB) == 47_559
    assert round(da.arwen_suite_floor_bytes(C60, 127, "gfs_v17") / MIB) == 95_658
    assert round(da.arwen_suite_floor_bytes(C120, 55, "tempo_edmf") / MIB) == round(
        da.arwen_suite_curve_mib(C120, 55, "tempo_edmf") * 1.10)


def test_the_binary32_state_on_six_cards_is_priced_from_its_own_runs(monkeypatch):
    monkeypatch.setenv(POOL, "1")
    key = da.admission_suite("gfs_v17")
    assert key == "gfs_v17:binary32"
    assert da.arwen_shared_card_floor_bytes([LOCAL15_6], 55, key) < da.arwen_shared_card_floor_bytes(
        [LOCAL15_6], 55, "gfs_v17")


def test_the_several_card_refusal_names_the_binary32_switch_and_its_price(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: six 96 GB cards at 15 km are refused in binary64, and the several-card refusal did
    not say that the same six cards are priced inside the card under WOOF_GFS_V17_FP32_POOL=1."""
    monkeypatch.delenv(POOL, raising=False)
    words = da.arwen_shared_card_switch_words([LOCAL15_6], 55, "gfs_v17")
    under = da.arwen_shared_card_floor_bytes([LOCAL15_6], 55, "gfs_v17:binary32")
    assert words.startswith(f"; {POOL}=1 (") and f"{under / MIB:,.0f} MiB free on this card" in words
    assert under < CARD96 * MIB < da.arwen_shared_card_floor_bytes([LOCAL15_6], 55, "gfs_v17")
    assert da.arwen_shared_card_switch_words([C60], 55, "tempo_edmf") == ""          # a suite with no switch
    monkeypatch.setenv(POOL, "1")
    assert da.arwen_shared_card_switch_words([LOCAL15_6], 55, "gfs_v17") == ""       # already on: nothing to name


def test_the_same_host_refusal_carries_the_switch_words():
    import inspect

    from woof.hex.drivers import samehost_forecast_v841 as driver

    source = inspect.getsource(driver)
    refusal = source[source.index("device memory admission refused"):]
    assert "arwen_shared_card_switch_words(local" in refusal[:3000]


def test_120km_binary32_state_fits_a_shared_24gb_card(monkeypatch):
    """A fresh install of 0.7.5 on a 24 GB card: 120 km with the binary32 state was priced at 18,521.8 MiB free and
    refused with 16,285.6 MiB free, a run that holds 11,734 to 11,920 MiB (the 5 Dec plain 6 h runs)."""
    monkeypatch.setenv(POOL, "1")
    fit = da.arwen_card_fit(C120, 55, "gfs_v17:binary32")
    assert fit is not None and fit.free_mib == pytest.approx(11_920.0 * 1.10)
    verdict = _verdict(C120, 55, int(16_285.6 * MIB), int(24_100.7 * MIB))
    assert verdict.admitted and verdict.required_bytes <= 13_112.0 * MIB + MIB
    assert not _verdict(C120, 55, int(12_000.0 * MIB), int(24_100.7 * MIB)).admitted

