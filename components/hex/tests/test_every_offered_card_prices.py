# SPDX-License-Identifier: Apache-2.0
"""Every card ``--card`` offers is priced by every door that calls card_fit.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.7 rc, an L40S box, 12 Dec 2026): mesh_point.CARD_ALIASES offers the cards
with no measured row (a100, a100-80gb, a100-40gb, l40s, h200, mi300x; DERIVED_CARDS, since 0.7.3), but
card_fit.predict read only device_admission.KNOWN_CARDS, so ``woof hex mesh-plan --global-mesh --card l40s``
stopped in about a second with KeyError 'l40s' before any mesh was made.
"""

from __future__ import annotations

import pytest

from woof.hex import card_fit, device_admission, mesh_point

OFFERED = sorted(mesh_point.CARD_ALIASES)
DERIVED = sorted(k for k, row in mesh_point.CARD_ALIASES.items() if row[0] in mesh_point.DERIVED_CARDS)


def test_the_table_offers_derived_cards():
    assert {"l40s", "a100", "h200", "mi300x"} <= set(DERIVED)
    for key in OFFERED:
        admission_key = mesh_point.CARD_ALIASES[key][0]
        assert admission_key in device_admission.KNOWN_CARDS or admission_key in mesh_point.DERIVED_CARDS, key


@pytest.mark.parametrize("key", OFFERED)
@pytest.mark.parametrize("cards", [1, 2])
def test_card_fit_predict_prices_every_offered_card(key, cards):
    """The zoom-globe and global-mesh doors (mesh_plan_door.run_global_mesh, the b200 receipt, the measured-row fit)
    all price through card_fit.predict."""
    card = mesh_point.resolve_card(key)
    fit = card_fit.predict(81_186, card=card, levels=55, dt_seconds=18.0, hours=1.0, cards=cards)
    assert fit, key


@pytest.mark.parametrize("key", OFFERED)
def test_card_fixed_term_and_regional_verdict_price_every_offered_card(key):
    card = mesh_point.resolve_card(key)
    assert card_fit.card_fixed_mib(str(card["admission_card"]), 55) > 0
    assert mesh_point.device_verdict(50_000, card, levels=55)


def test_a_derived_card_is_labelled_derived_once(capsys):
    mesh_point._ANNOUNCED_DERIVED.discard("l40s")
    card = mesh_point.resolve_card("l40s")
    for _ in range(2):
        card_fit.predict(81_186, card=card, levels=55, dt_seconds=18.0, hours=1.0)
    out = capsys.readouterr().out
    assert out.count("--card l40s: no measured row; priced from its published CUDA properties (derived)") == 1
    assert mesh_point.admission_profile("l40s").name.startswith("NVIDIA L40S")


@pytest.mark.parametrize("size", ["8gb", "10gb", "12gb", "16gb", "24gb", "32gb", "40gb", "48gb", "80gb", "96gb"])
def test_a_card_can_be_named_by_its_memory(size):
    """THE BREAKAGE (0.7.13): ``mesh-plan --card 12gb`` stopped with "not a card this plan can price"."""

    card = mesh_point.resolve_card(size)
    gib = int(size[:-2])
    assert (gib - 3.1) * 1024 < card["nameplate_mib"] <= gib * 1024
    assert card["usable_mib"] <= card["nameplate_mib"]
