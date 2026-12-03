"""A declared card is priced at the legacy RRTMG width the run takes there.

Breakage (26 Nov 2026, the plain 3 km Regional default moving to the HRRR
suite, thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1): `woof domain
--vram-gib 96` printed and sized a 316 x 306 x 49 domain at a 15.85 GiB peak
envelope, the check it runs on its own output priced 20.61 GiB, and the
forecast held 19.2-22.4 GiB on an RTX PRO 6000 (gpuwm 2.9.13, the live
workers' engine; 312-316 x 262-264 x 49 runs: 19,554-22,944 MiB).  The
wizard's resident road asked :func:`estimate_phases` without a planner
machine, so the legacy call was priced at one wave while the run took four.
The ensemble door priced each live member the same way, and packed five
members on a card where four fit.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

from woof.config import RunConfig
from woof.core import preflight as pf
from woof.core.streaming import planner_machine
from woof.experiment import experiment_from_run_config

GIB = 1 << 30
#: The declared 96 GB card's free figure the wizard sizes with
#: (domain_wizard.card_assumed_free_gib(96)).
DECLARED_FREE = int(90.24 * GIB)


def _hrrr_suite(nx=316, ny=306, pbl=5):
    """The HRRR suite's memory-relevant selectors at the site's 3 km box.

    ``pbl=1`` swaps MYNN for YSU: a legacy-RRTMG configuration that borrows
    no transient block, so its call still takes the wide width where the
    card has room (perf/308-hrrr-suite-memory)."""
    cfg = RunConfig(nx=nx, ny=ny, nz=49, dx=3000.0, dy=3000.0,
                    ztop=20000.0, dt=15.0, run_seconds=7200.0,
                    moist=True, moist_cq=True, mp_physics=28,
                    bl_pbl_physics=pbl, sf_sfclay_physics=5 if pbl == 5 else 1,
                    sf_surface_physics=3, num_soil_layers=9, cu_physics=0,
                    ra_lw_physics=4, ra_sw_physics=4,
                    ra_rrtmg_variant="rrtmg_legacy")
    return experiment_from_run_config(cfg, datetime(2024, 5, 21, 18))


def _phases(exp, **kwargs):
    return pf.estimate_phases(exp, source=None, forcing_interval_seconds=3600.0,
                              vram_gib=96.0, **kwargs)


def test_a_declared_card_prices_the_width_a_planner_machine_of_the_same_free_figure_does():
    exp = _hrrr_suite(pbl=1)
    profile = pf.card_local_memory_profile(96.0)
    machine = planner_machine(vram_bytes=DECLARED_FREE, name="declared card",
                              device_profile=profile)
    declared = _phases(exp, profile=profile, card_free_bytes=DECLARED_FREE)
    machined = _phases(exp, profile=profile, machine=machine)
    assert declared.forecast.legacy_radiation_widths
    assert declared.forecast_envelope_bytes == machined.forecast_envelope_bytes


def test_the_one_wave_price_is_what_the_wizard_printed_and_is_below_the_measured_peak():
    exp = _hrrr_suite(pbl=1)
    one_wave = _phases(exp).forecast_envelope_bytes
    taken = _phases(exp, card_free_bytes=DECLARED_FREE).forecast_envelope_bytes
    # A legacy call with room takes the wide width and is priced at it.
    assert taken > one_wave + 3 * GIB


def test_the_borrowing_hrrr_suite_keeps_one_wave_at_any_free_figure():
    # MYNN's workspace and the legacy engines borrow one transient block on a
    # single domain (woof.core.transient_block), so the call keeps one wave
    # and the price carries the block once.  Measured against this price on
    # the real emitted configurations (RTX PRO 6000, 26 Nov 2026): 316 x 306 x 49
    # 13.12 GiB under a 14.15 GiB wizard figure, 790 x 630 x 49 32.17 under
    # 34.86.
    from woof.core.mynn_pbl_scratch import mynn_pbl_borrowed_bytes
    for nx, ny in ((316, 306), (790, 630)):
        exp = _hrrr_suite(nx, ny)
        declared = _phases(exp, card_free_bytes=DECLARED_FREE).forecast
        assert not declared.legacy_radiation_widths
        cfg = exp.domains[0].run
        full, held = mynn_pbl_borrowed_bytes(pf.mynn_pbl_column_chunk(cfg), cfg.nz,
                                             bl_mynn_version=cfg.bl_mynn_version)
        assert held < full
        assert declared.transient_block_credit_bytes >= full - held
        assert declared.history_snapshot_bytes > 0


def test_a_machine_figure_wins_over_a_declared_one():
    exp = _hrrr_suite()
    small = planner_machine(vram_bytes=int(14 * GIB), name="small card",
                            device_profile=pf.card_local_memory_profile(None))
    with_both = _phases(exp, machine=small, card_free_bytes=DECLARED_FREE)
    machine_only = _phases(exp, machine=small)
    assert with_both.forecast_envelope_bytes == machine_only.forecast_envelope_bytes


def test_the_wizard_resident_road_hands_its_free_figure_to_the_phase_estimate(monkeypatch):
    from woof import domain_wizard
    seen = {}

    def fake(exp, **kwargs):
        seen.update(kwargs)
        return "phases"

    monkeypatch.setattr(domain_wizard, "estimate_phases", fake)
    exp = _hrrr_suite()
    assert domain_wizard._sizing_phases_for_card(
        exp, free_bytes=DECLARED_FREE, source=None) == "phases"
    assert seen["card_free_bytes"] == DECLARED_FREE
    assert seen["machine"] is None


def test_an_ensemble_member_is_priced_at_the_card_free_bytes():
    from woof.ensemble.production import _member_card_free_bytes
    assert _member_card_free_bytes(SimpleNamespace(available_bytes=DECLARED_FREE)) == DECLARED_FREE
    assert _member_card_free_bytes(SimpleNamespace(available_bytes=None)) is None
    assert _member_card_free_bytes(SimpleNamespace()) is None
    assert _member_card_free_bytes(SimpleNamespace(available_bytes=True)) is None
    # Priced at the card's free bytes a member carries the four-wave call,
    # so a 96 GB card fits fewer members than the one-wave price says.
    exp = _hrrr_suite(pbl=1)
    one = pf.estimate_experiment(exp, vram_gib=96.0).peak_envelope_bytes
    taken = pf.estimate_experiment(exp, vram_gib=96.0,
                                   card_free_bytes=DECLARED_FREE).peak_envelope_bytes
    assert DECLARED_FREE // taken < DECLARED_FREE // one


def test_morrison_is_unchanged_by_a_declared_free_figure():
    """The light suite has no legacy call: its price is the same either way."""
    cfg = RunConfig(nx=316, ny=306, nz=49, dx=3000.0, dy=3000.0, ztop=20000.0,
                    dt=15.0, run_seconds=7200.0, moist=True, moist_cq=True,
                    mp_physics=10, bl_pbl_physics=1, sf_sfclay_physics=91,
                    sf_surface_physics=2, cu_physics=0)
    exp = experiment_from_run_config(cfg, datetime(2024, 5, 21, 18))
    assert (_phases(exp).forecast_envelope_bytes
            == _phases(exp, card_free_bytes=DECLARED_FREE).forecast_envelope_bytes)


#: (grid, itemized subtotal, pool-held peak, device peak), GiB: the HRRR
#: suite alone on a whole RTX PRO 6000, gpuwm 2.9.13, 26 Nov 2026, priced on
#: this tree at the card's free bytes and its 188-SM census
#: (preflight.WIDE_LEGACY_POOL_GAP_ROWS).
MEASURED_WHOLE_CARD = (
    ("316x306x49 Iowa 2 h", 16.49, 18.14, 21.31),
    ("790x630x49 Iowa 2 h", 33.07, 38.13, 41.22),
    ("316x264x49 New York 12 h", 15.23, 16.82, 19.20),
    ("312x262x49 Sierra 12 h", 15.07, 19.77, 22.23),
)


def test_the_wide_legacy_row_covers_every_measured_peak():
    row = pf.WIDE_LEGACY_POOL_GAP_ROWS[0]
    margin = row["ratio"] + pf.FORECAST_PEAK_RATIO_SAFETY
    non_pool = 2.52 + pf.ENVELOPE_UNMODELLED_BYTES / GIB   # 188-SM census
    worst = max((peak - non_pool) / subtotal
                for _, subtotal, _, peak in MEASURED_WHOLE_CARD)
    assert row["ratio"] >= worst
    for grid, subtotal, held, peak in MEASURED_WHOLE_CARD:
        envelope = margin * subtotal + non_pool
        assert peak <= envelope <= 1.25 * peak, (grid, envelope, peak)
    # The conus-3km box: within 15 % of what it held.
    assert margin * 33.07 + non_pool <= 1.15 * 41.22


def test_a_wide_hrrr_suite_call_is_priced_on_the_measured_ratio_without_the_byte_bound():
    # The single-domain suite borrows a transient block and never goes wide
    # (perf/308-hrrr-suite-memory), so the wide row's ratio stays off it.
    exp = _hrrr_suite()
    taken = pf.estimate_experiment(exp, vram_gib=96.0, card_free_bytes=DECLARED_FREE,
                                   **pf.single_card_residue_terms(exp))
    assert not taken.legacy_radiation_widths
    assert taken.pool_residue_cap_bytes == pf.RANK_POOL_RESIDUE_BOUND_BYTES
    # One wave (no free figure, or a grid too large for a wide call) keeps
    # the A13 bound full HRRR on one card was admitted on.
    one = pf.estimate_experiment(exp, vram_gib=96.0, **pf.single_card_residue_terms(exp))
    assert not one.legacy_radiation_widths
    assert one.pool_residue_cap_bytes == pf.RANK_POOL_RESIDUE_BOUND_BYTES
    assert one.headroom == pf.FORECAST_POOL_HEADROOM


def test_a_light_suite_with_a_wide_legacy_call_keeps_its_margin():
    """The OKC shape (Thompson, YSU, legacy RRTMG) is not the measured suite."""
    cfg = RunConfig(nx=150, ny=150, nz=49, dx=3000.0, dy=3000.0, ztop=20000.0,
                    dt=12.0, run_seconds=21600.0, moist=True, moist_cq=True,
                    mp_physics=8, bl_pbl_physics=1, ra_lw_physics=4, ra_sw_physics=4,
                    ra_rrtmg_variant="rrtmg_legacy")
    exp = experiment_from_run_config(cfg, datetime(2024, 5, 25, 18))
    wide = pf.estimate_experiment(exp, card_free_bytes=int(30.9 * GIB))
    assert wide.legacy_radiation_widths
    assert wide.headroom == pf.FORECAST_POOL_HEADROOM
