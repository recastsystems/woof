"""Every several-card door keeps the one-card door's margin over a rank's price; filling cards needs the override.

THE BREAKAGE THIS PREVENTS (two rented 8-card machines, 26 Nov 2026): 15 km on three 96 GB cards completed with every card at
96.5 to 97.0 GB and the pool evicting cached blocks 41 to 43 times a rank, and tempo_edmf at 15 km and 127 levels on
eight cards filled its cards (96,676 to 97,186 MiB); both were admitted by default, while one card (24 km) was refused
without --memory-margin. A run that fills its cards to the top is not a default, on one card or on several.
"""
import pytest

from woof.hex import device_admission
from woof.hex.drivers import samehost_forecast_v841 as samehost
from woof.hex.mpasphys import memory_admission, rank_ledger as rl

MIB = rl.MIB
EMPTY = 96_693 * MIB                    # what an empty 96 GB RTX PRO 6000 reports free
RANK_15KM_8 = (334_953, 1_007_286)      # largest rank of the 8-way partition of x1.2621442


def test_one_margin_for_one_card_and_for_ranks():
    assert rl.margin_fraction() == device_admission.ROUTE_RUN_MARGIN == pytest.approx(0.10)
    assert rl.margin_fraction(0.02) == 0.02
    assert rl.with_margin(1000 * MIB) == 1100 * MIB


def test_15km_on_three_cards_needs_the_override_and_the_default_answer_is_four():
    # the plan doors (no partition): 4 by default
    assert rl.cards_needed(2_621_442, 55, "mesoscale_reference", EMPTY)["cards"] == 4
    # the forecast door on the real 3-card partition: its largest rank is priced at an empty card's free memory
    how = rl.rank_ledger(1_000_000, 55, suite="mesoscale_reference")   # any rank-ledger price, for its words
    words = memory_admission.rank_margin_refusal(0, EMPTY, EMPTY, how, None)
    assert words and "--memory-margin 0 " in words and "Use more cards" in words
    assert memory_admission.rank_margin_refusal(0, EMPTY, EMPTY, how, 0.0) is None     # the explicit override admits
    # and 4 cards, the default answer, keep the margin with room to spare
    four = rl.cards_needed(2_621_442, 55, "mesoscale_reference", EMPTY)["by_cards"][3]
    assert four["cards"] == 4 and four["fits"] and four["admit_bytes"] <= EMPTY
    assert memory_admission.rank_margin_refusal(0, four["required_bytes"], EMPTY, how, None) is None
    # co-tenant ranks on one card carry their own margin: not read here
    assert memory_admission.rank_margin_refusal(0, EMPTY, EMPTY, {"method": "co-tenant"}, None) is None


def test_15km_at_127_levels_on_eight_cards_needs_the_override():
    priced = rl.arwen_rank_ledger(*RANK_15KM_8, 127, suite="tempo_edmf", species=14, species_per_pass=1)
    need = priced["required_bytes"]
    assert need <= EMPTY < rl.with_margin(need)          # it fits only by filling the card: refused by default
    fraction = rl.override_fraction(need, EMPTY)
    assert fraction is not None and rl.with_margin(need, fraction) <= EMPTY
    request = type("Request", (), {"memory_margin": None})()
    words = samehost.arwen_override_words(need, EMPTY, request)
    assert f"--memory-margin {fraction:g}" in words and "two hosts" in words and "Fewer levels" in words
    explicit = type("Request", (), {"memory_margin": fraction})()
    assert samehost.arwen_override_words(need, EMPTY, explicit) == ""
    # at seven species a pass (how it ran out of memory) no override admits it
    seven = rl.arwen_rank_ledger(*RANK_15KM_8, 127, suite="tempo_edmf", species=14, species_per_pass=7)
    assert rl.override_fraction(seven["required_bytes"], EMPTY) is None


def test_13km_and_10km_default_counts():
    assert rl.cards_needed(3_485_322, 55, "mesoscale_reference", EMPTY)["cards"] == 5
    assert rl.cards_needed(3_485_322, 55, "mesoscale_reference", EMPTY, run_margin=0.0)["cards"] == 4
    assert rl.cards_needed(5_898_242, 55, "mesoscale_reference", EMPTY)["cards"] == 8
