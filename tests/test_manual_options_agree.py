"""Item 60: the manual and the configuration table give this release's options.

The manual's title said it was written against engine 2.5; its dynamics
chapter said the importer accepts only h_sca_adv_order = 5 and the solver
stops at 256 levels, while the code takes orders 0 and 2 to 6 and 1,024
levels.  The configuration table said the same about the orders.
"""
from __future__ import annotations

import re
from pathlib import Path

from woof.config import VERTICAL_ADV_ORDERS, advection_order_refusal
from woof.core.acoustic import MAX_ACOUSTIC_LEVELS

REPO = Path(__file__).resolve().parents[1]
HORIZONTAL = (0, 2, 3, 4, 5, 6)


def _allowed(name):
    text = (REPO / "docs/public/CONFIGURATION.md").read_text(encoding="utf-8")
    row = re.search(rf"^\| `{name}` \| `{name}` \| [^|]+ \| ([^|]+) \|", text, re.M)
    return tuple(int(v) for v in row.group(1).split(","))


def test_the_configuration_table_lists_the_orders_the_code_accepts():
    for value in range(-1, 8):
        ok = advection_order_refusal(v_sca_adv_order=3, v_mom_adv_order=3,
                                     h_mom_adv_order=value) is None
        assert ok == (value in _allowed("h_mom_adv_order")), value
    assert _allowed("h_sca_adv_order") == HORIZONTAL
    assert _allowed("v_sca_adv_order") == tuple(VERTICAL_ADV_ORDERS)
    assert _allowed("v_mom_adv_order") == tuple(VERTICAL_ADV_ORDERS)


def test_the_manual_states_the_current_limits():
    manual = (REPO / "docs/manual").glob("*.md")
    text = "\n".join(page.read_text(encoding="utf-8") for page in manual)
    title = (REPO / "docs/manual/index.md").read_text(encoding="utf-8").splitlines()[0]
    assert "2.5" not in title, title
    assert "accepts only the Registry default" not in text
    assert "the solver now admits 256" not in text
    assert MAX_ACOUSTIC_LEVELS == 1024 and "admits 1,024 levels" in text


def test_the_limits_chapter_does_not_list_what_ships():
    text = (REPO / "docs/manual/09-limits-and-roadmap.md").read_text(encoding="utf-8")
    assert "nz above 128 admitted but unrun" not in text
    assert "None of it ships in 2.5.0" not in text
    assert "would let an authored mapping run through `woof sim`" not in text
