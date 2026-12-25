"""A plain MPAS suite's one-card price is one curve over every card's measured runs, plus each card's own fixed term.

THE BREAKAGE THIS PREVENTS (a site plan-only read of the AR + core zoom globe, 10 Dec 2026): ``mesh-plan
--global-mesh --spec ar.json --plan-only`` priced convection_permitting on one card at 53,138 MiB on a 32 GB card and
32,646 MiB on a 96 GB card (301,346 columns, 55 levels), although the 96 GB card has the larger fixed term: each card
class was priced from its own rows (on the 32 GB card one strict-numerics run of 119,691 cells carried cell-linear).
hrrrv5 was 73,143 MiB at the same mesh and about 125,700 MiB at 495,454 cells, where a 96 GB card held 82,884 MiB.
The site's meter and admission showed two fits for one run.
"""
import pytest

from woof.hex import card_fit, device_admission, mesh_ask, mesh_point

AR_COLUMNS = 301_346          # the AR + core row's columns, the published 0.7.6 generator's own dry run
MARGIN = 1.0 + card_fit.WHOLE_RUN_MARGIN


def one_card(key, cells, suite, levels, dt=18.0, **kwargs):
    return card_fit.predict(cells, card=mesh_point.resolve_card(key), levels=levels, dt_seconds=dt, hours=1.0,
                            suite=suite, **kwargs)


def test_the_card_fixed_terms_are_the_two_card_scaled_mechanisms():
    small, large = card_fit.card_fixed_mib("32gib-170sm", 55), card_fit.card_fixed_mib("96gib-188sm", 55)
    assert small == pytest.approx(3542.57, abs=0.05) and large == pytest.approx(3732.84, abs=0.05)
    assert card_fit.card_fixed_mib("16gib-70sm", 55) == pytest.approx(1612.73, abs=0.05)
    # the local-memory store is frame x resident threads: 188 - 170 SM of 1,536 threads at 7,216 B
    assert large - small == pytest.approx(7216 * 18 * 1536 / 2**20, abs=0.01)


@pytest.mark.parametrize("suite,levels,dt", [("convection_permitting", 55, 18.0), ("hrrrv5", 59, 20.0)])
def test_the_ar_row_is_one_price_on_32_and_96_gb_cards(suite, levels, dt):
    small = one_card("32gb", AR_COLUMNS, suite, levels, dt)
    large = one_card("96gb", AR_COLUMNS, suite, levels, dt)
    fixed = card_fit.card_fixed_mib("96gib-188sm", levels) - card_fit.card_fixed_mib("32gib-170sm", levels)
    # the larger card never prices lower, and the two differ by its larger fixed term (with the margin) only
    assert 0.0 <= large["predicted_peak_mib"] - small["predicted_peak_mib"] <= fixed * MARGIN + 0.01
    for fit in (small, large):
        assert fit["whole_run_floor"]["curve_less_card_fixed_mib"] == pytest.approx(
            large["whole_run_floor"]["curve_less_card_fixed_mib"], abs=0.001)
        assert fit["required_free_mib"] >= fit["forecast_admission_mib"] - 0.001     # never under the door's ask


def test_the_hrrrv5_line_holds_the_measured_1000_km_zoom_globe():
    # the recorded run: hrrrv5 96 -> 3 km, 1,000 km core, 495,454 cells, 82,884 MiB of a 96 GB card (31 Oct 2026)
    fit = one_card("96gb", 495_454, "hrrrv5", 59, 20.0)
    assert abs(fit["predicted_peak_mib"] / 82_884 - 1.0) <= 0.10, fit["predicted_peak_mib"]
    assert fit["fits"]


def _measured_one_card_runs():
    rows = [row for row in card_fit.shipped_observations()
            if int(row.get("cards", 1)) == 1 and row.get("route") == "mpas" and row.get("profile") is None
            and row["status"] in card_fit.CURVE_STATUSES
            and row.get("suite") in ("convection_permitting", "hrrrv5") and row.get("card_capacity_mib") is None]
    for peak in device_admission.MPAS_ROUTE_RUN_PEAKS:
        suite = peak.suite or "convection_permitting"       # the door's general rows (card_fit.GENERAL_ROUTE_SUITE)
        if suite in ("convection_permitting", "hrrrv5") and peak.ranks == 1:
            rows.append({"id": peak.receipt[:60], "suite": suite, "levels": peak.levels, "cells": peak.cells,
                         "card": {170: "32gib-170sm", 188: "96gib-188sm"}[peak.multiprocessors],
                         "status": "complete", "peak_process_vram_mib": peak.peak_mib})
    return rows


@pytest.mark.parametrize("row", _measured_one_card_runs(), ids=lambda row: str(row["id"])[:70])
def test_no_measured_run_is_priced_under_what_it_held_on_any_card(row):
    """Admission at launch is never looser than a measured run: on its own card and on every other class, a size
    that was run (or ran out of memory) is asked at least its peak (less the fixed-term difference) plus the margin,
    and a size that ran out of memory on a card is refused there."""
    for key in ("16gb", "32gb", "96gb"):
        card = mesh_point.resolve_card(key)
        fit = one_card(key, int(row["cells"]), row["suite"], int(row["levels"]))
        need = float(row["peak_process_vram_mib"] if row["status"] == "complete" else row["at_least_mib"])
        need += card_fit.card_fixed_mib(card["admission_card"], int(row["levels"])) - card_fit.card_fixed_mib(
            str(row["card"]), int(row["levels"]))
        retired = (fit["whole_run_floor"] or {}).get("superseded_out_of_memory_floors") or ()
        if row["id"] in retired:
            continue                                   # a later completed run on no more memory retired this floor
        if fit["whole_run_floor"] and "one curve" in fit["whole_run_floor"]["basis"]:
            assert fit["required_free_mib"] >= need * MARGIN - 0.01, (key, fit["required_free_mib"], need)
        if row["status"] != "complete" and card["admission_card"] == row["card"]:
            assert not fit["fits"], key


def test_an_out_of_memory_floor_under_a_later_completed_run_on_no_more_memory_is_dropped():
    base = dict(route="mpas", suite="convection_permitting", levels=55, numerics="fast", card="32gib-170sm")
    runs = [dict(base, id="small", cells=100_000, status="complete", peak_process_vram_mib=14_000.0),
            dict(base, id="old-oom", cells=200_000, status="out_of_memory", peak_process_vram_mib=32_000.0,
                 at_least_mib=34_000.0),
            dict(base, id="new", cells=210_000, status="complete", peak_process_vram_mib=24_000.0)]
    kept = card_fit.one_card_peak(205_000, card="32gib-170sm", levels=55, route="mpas",
                                  suite="convection_permitting", capacity_mib=32_607, observations=runs)
    assert kept["superseded_out_of_memory_floors"] == ["old-oom"]
    assert kept["rests_on"] == ["small", "new"]
    # a completed run on a larger card does not retire a smaller card's floor
    roomy = [*runs[:2], dict(runs[2], card="96gib-188sm")]
    held = card_fit.one_card_peak(205_000, card="32gib-170sm", levels=55, route="mpas",
                                  suite="convection_permitting", capacity_mib=32_607, observations=roomy)
    assert held["superseded_out_of_memory_floors"] == [] and "old-oom" in held["rests_on"]


def test_the_held_ar_run_retires_the_old_32_gb_floor_on_every_class():
    """q-e8-ar-held32d (10 Dec 2026): the AR + core row, 301,378 cells, completed at 26,340 MiB on an RTX PRO 6000 held
    to an RTX 5090's 31,642.6 MiB free, so the 0.4.9 run that ran a 5090 out of memory at 286,530 cells (at least
    33,580 MiB) no longer prices any card; the held run prices only cards with no more memory than it had."""
    floor = "vrfs-r700-286530-55l-170sm-mpas-cp-1card-oom"
    held = "e8-ar-core-301378-55l-188sm-held-to-31643mib-free-mpas-cp-1card-1h-20261210"
    for key in ("32gb", "96gb"):
        fit = one_card("32gb" if key == "32gb" else "96gb", AR_COLUMNS, "convection_permitting", 55)
        assert floor in fit["whole_run_floor"]["superseded_out_of_memory_floors"], key
        assert (held in fit["whole_run_floor"]["observations"]) == (key == "32gb"), key
    # on a 32 GB card the price rests on the held run (its peak less the 188 SM term plus the 170 SM term, plus 10 %)
    small = one_card("32gb", 301_378, "convection_permitting", 55)
    expected = (26_340.0 - card_fit.card_fixed_mib("96gib-188sm", 55) + card_fit.card_fixed_mib("32gib-170sm", 55))
    assert small["whole_run_floor"]["curve_mib"] >= expected - 0.01


def test_every_plan_memory_row_names_the_runs_it_rests_on():
    _step, _runs, memory = mesh_ask.price(AR_COLUMNS, 3000.0, ramp=True, cards=("32gb", "96gb"))
    peaks = set()
    for key in ("32gb", "96gb"):
        for suite in ("convection_permitting", "hrrrv5"):
            entry = memory[f"{key}/{suite}"]
            for count, row in entry["cards"].items():
                assert row["rests_on"], (key, suite, count)
            solo = entry["cards"]["1"]
            assert solo["card_fixed_mib"] > 0
            peaks.add((suite, solo["peak_less_card_fixed_mib"]))
    assert len(peaks) == 2                     # one run peak per suite, whatever the card class
    lines = mesh_ask.price_lines(_step, _runs, memory)
    assert any(line.startswith("    1 card rests on a run peak of ") and "this card's fixed" in line for line in lines)
