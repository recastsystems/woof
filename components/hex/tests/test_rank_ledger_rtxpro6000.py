"""Two RTX PRO 6000 Blackwell cards price a limited-area hrrrv5 rank from their own measured row.

THE BREAKAGE THIS PREVENTS (3 Dec 2026, four-card RTX PRO 6000 host): with no row for this card the admission priced
two-card regional hrrrv5 ranks from the hex0.5.0 global row, 30-38 % above the measured peaks (250 m r105, 737,580
cells: 79,763 MiB asked per card, 61,129 MiB held), and refused 180 m domains two cards hold.
"""
from types import SimpleNamespace

import pytest

from woof.hex.mpasphys import rank_ledger

CARD = SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell Server Edition", multiprocessors=188,
                       max_threads_per_sm=1536)
MEASURED = {138269: 26271, 302856: 51557, 371985: 61129}


@pytest.fixture(autouse=True)
def _default_numerics(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for name in ("GPUWM_FWD_SPEED", "WOOF_HEX_FAST_DYCORE", "WOOF_HEX_FAST_IO"):
        monkeypatch.delenv(name, raising=False)
    rank_ledger.table.cache_clear()   # another test may have cached a substituted ledger
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")   # the battery may have bound strict already
    yield
    rank_ledger.table.cache_clear()


@pytest.mark.parametrize("local", sorted(MEASURED))
def test_rtx_pro_6000_regional_row_covers_every_measured_rank(local):
    priced = rank_ledger.rank_ledger(local, 59, suite="hrrrv5", regional_card=CARD)
    assert priced["row"] == "hrrrv5-59l-rtxpro6000-regional"
    mib = priced["required_bytes"] / 1048576
    assert mib >= MEASURED[local], (local, mib)            # never below what a card held
    assert mib <= MEASURED[local] * 1.06 + 1024, (local, mib)  # and not the 30-38 % surplus of the global row


def test_outside_the_measured_range_falls_back_to_the_general_rows():
    priced = rank_ledger.rank_ledger(500000, 59, suite="hrrrv5", regional_card=CARD)
    assert priced["row"] != "hrrrv5-59l-rtxpro6000-regional"


def test_another_card_does_not_take_this_row():
    h100 = SimpleNamespace(name="NVIDIA H100 NVL", multiprocessors=132, max_threads_per_sm=2048)
    priced = rank_ledger.rank_ledger(302856, 59, suite="hrrrv5", regional_card=h100)
    assert priced["row"] != "hrrrv5-59l-rtxpro6000-regional"
