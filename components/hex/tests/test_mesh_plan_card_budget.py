"""A plan's --card fit is priced against the free memory the forecast door admits on, not the card's nameplate.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026): `mesh-plan --card rtx-5070-ti` priced a 3 km
hrrrv5 region against the 16,303 MiB nameplate and said it fit; the forecast door read 15,610.5 MiB free of a
15,841.8 MiB CUDA total on that idle card and refused the built 51,801-cell mesh needing 15,979.2 MiB in 1.84 s.
The one-card row was moved to that reading first; the 2-, 4- and 8-card rows (card_fit.predict, by_card_count) and
the global plans still compared each card's need with the nameplate, so a row said N cards fit where the forecast
door then refuses each card.  Every row is now priced on the same basis.
"""
from __future__ import annotations

import pytest

from woof.hex import card_fit, mesh_point
from woof.hex.mesh_ask import price_lines


def test_rtx_5070_ti_is_priced_against_its_idle_free_memory():
    card = mesh_point.resolve_card("rtx-5070-ti")
    assert card["nameplate_mib"] == 16_303
    assert card["usable_mib"] == pytest.approx(15_610.5)
    # The largest region that fit the nameplate needs more than the idle card has free: the plan must say no.
    at_nameplate = mesh_point.device_verdict(1_000, card, budget_mib=16_303.0)["cells_that_fit"]
    verdict = mesh_point.device_verdict(at_nameplate, card)
    assert verdict["required_free_mib"] > 15_610.5
    assert not verdict["fits"], verdict
    assert verdict["budget_mib"] == pytest.approx(15_610.5, abs=0.1)
    assert verdict["budget_basis"].startswith("the free memory the forecast door read on an idle card")
    assert verdict["cells_that_fit"] < at_nameplate


def test_a_class_with_no_idle_reading_says_its_budget_is_the_nameplate():
    card = mesh_point.resolve_card("a100-80gb")
    assert card["usable_mib"] == card["nameplate_mib"]
    assert "nameplate (no idle free reading of this class is recorded" in card["usable_basis"]
    for spelling, idle in (("32gb", 31_642.6), ("96gb", 96_691.6)):
        assert mesh_point.resolve_card(spelling)["usable_mib"] == pytest.approx(idle)


def test_explicit_vram_budget_is_unchanged():
    card = mesh_point.resolve_card("32gb")
    small = mesh_point.device_verdict(42_000, card, budget_mib=4_000.0)
    assert small["budget_mib"] == pytest.approx(4_000.0) and small["budget_basis"] == "--vram-gib"


def test_plan_memory_line_names_its_budget_basis():
    entry = {"levels": 59, "fewest_cards_that_fit": None,
             "cards": {"1": {"peak_mib_per_card": 15_000, "required_free_mib": 16_500, "fits": False,
                             "cells_that_fit": 48_000}},
             "budget_mib": 15_610.5, "budget_basis": "the free memory the forecast door read on an idle card"}
    lines = price_lines({"dt_seconds": 18.0, "courant_limit_seconds": 20.0, "basis": "b"}, {}, {"rtx-5070-ti/hrrrv5": entry})
    assert any("each card priced against 15,610.5 MiB (the free memory the forecast door read on an idle card)" in line
               for line in lines)


def _boundary_cells(card, *, cards, levels, suite, regional, nameplate, usable):
    """The fewest cells whose per-card need is over the idle free reading, found at the nameplate budget; the need
    there must still be inside the nameplate (a row the nameplate admits and the idle-free budget refuses)."""
    def need(cells):
        return card_fit.predict(cells, card=card, levels=levels, dt_seconds=20.0, hours=1.0, suite=suite,
                                cards=cards, regional=regional, budget_mib=nameplate)["required_free_mib"]
    low, high = 1_000 * cards, 4_000_000 * cards
    assert need(low) < usable < need(high)
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if need(mid) <= usable else (low, mid)
    assert usable < need(high) <= nameplate, (high, need(high))
    return high


@pytest.mark.parametrize("spelling,cards,regional,suite,levels", [
    ("rtx-5070-ti", 2, True, "hrrrv5", 59),
    ("rtx-5070-ti", 4, True, "hrrrv5", 59),
    ("96gb", 2, True, "hrrrv5", 59),
    ("96gb", 4, False, "convection_permitting", 55),
])
def test_a_multi_card_row_is_priced_against_the_idle_free_reading(spelling, cards, regional, suite, levels):
    card = mesh_point.resolve_card(spelling)
    nameplate, usable = float(card["nameplate_mib"]), float(card["usable_mib"])
    cells = _boundary_cells(card, cards=cards, levels=levels, suite=suite, regional=regional,
                            nameplate=nameplate, usable=usable)
    at_nameplate = card_fit.predict(cells, card=card, levels=levels, dt_seconds=20.0, hours=1.0, suite=suite,
                                    cards=cards, regional=regional, budget_mib=nameplate)
    assert at_nameplate["fits"]
    fit = card_fit.predict(cells, card=card, levels=levels, dt_seconds=20.0, hours=1.0, suite=suite, cards=cards,
                           regional=regional)
    # The same need (the measured runs are still chosen by the card's memory), priced against what the door reads.
    assert fit["required_free_mib"] == pytest.approx(at_nameplate["required_free_mib"])
    assert fit["budget_mib"] == pytest.approx(usable)
    assert fit["budget_basis"].startswith("the free memory the forecast door read on an idle card")
    assert not fit["fits"], fit
    rows = card_fit.by_card_count(cells, card=card, levels=levels, dt_seconds=20.0, hours=1.0, suite=suite,
                                  regional=regional)
    assert not next(row for row in rows["by_cards"] if row["cards"] == cards)["fits"]
    assert rows["budget_mib"] == pytest.approx(usable)


def test_plan_rows_name_the_budget_of_every_card():
    from woof.hex.mesh_ask import price

    card = mesh_point.resolve_card("rtx-5070-ti")
    cells = _boundary_cells(card, cards=2, levels=59, suite="hrrrv5", regional=True,
                            nameplate=float(card["nameplate_mib"]), usable=float(card["usable_mib"]))
    step, runs, memory = price(float(cells), 3000.0, ramp=False, cards=["rtx-5070-ti"], suites=(("hrrrv5", 59),),
                               regional=True, regional_memory={})
    entry = memory["rtx-5070-ti/hrrrv5"]
    assert not entry["cards"]["2"]["fits"], entry
    assert entry["budget_mib"] == pytest.approx(15_610.5)
    assert any("each card priced against 15,610.5 MiB" in line for line in price_lines(step, runs, memory))


def test_a_vram_budget_still_prices_every_row():
    card = mesh_point.resolve_card("32gb")
    fit = card_fit.predict(200_000, card=card, levels=59, dt_seconds=20.0, hours=1.0, suite="hrrrv5", cards=2,
                           regional=True, budget_mib=40_000.0)
    assert fit["budget_mib"] == pytest.approx(40_000.0) and fit["budget_basis"] == "--vram-gib"
