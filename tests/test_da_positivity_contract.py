"""The policy that bounds an analysis and the gate that refuses one agree.

Two contracts decide whether an analysed state survives the next leg, and they
are written in different files.  ``woof.core.health.rule_for_field`` says
which fields the pre-leg gate refuses below zero; the tuple
``woof.da.positivity.NON_NEGATIVE_FIELDS`` says which fields the positivity
policy (``apply_positivity``, which the ensemble cycle runs) has an opinion
about.  A field in the first and not in the second is analysed with nothing
bounding it and then refused by the gate one leg later, in another process,
with no clue pointing back here.

That is not hypothetical.  The aerosol-aware tracers ``nwfa``/``nifa`` joined
the health contract before they joined the policy's list, and a real radar
cycle saved a generation whose water-friendly aerosol number reached
-2.96e9 kg^-1 in 4,178 cells.

The driver-side refusal these contracts once fed (``merge_hotstart_increments``
in ``tools/da_cycle_prepared.py``) was removed with that driver in 3.0.3
(f4962a4014); what is left to hold is the agreement itself, on this tree.
"""

from __future__ import annotations

from woof.core.health import rule_for_field
from woof.da import positivity as pos


def test_the_two_contracts_agree_on_the_tree_as_it_stands():
    """The guard is green here, which is the point: it fires on a STALE
    installed package, not on this tree."""
    floored_at_zero = tuple(
        name for name in pos.NON_NEGATIVE_FIELDS
        if rule_for_field(name).lower == 0.0)
    assert floored_at_zero, "the health gate floors some of these at zero"
    for name in ("nwfa", "nifa", "qv", "qg", "nc"):
        assert name in pos.NON_NEGATIVE_FIELDS
        assert rule_for_field(name).lower == 0.0


def test_every_analysed_field_the_gate_floors_at_zero_is_bounded():
    """The fields a cycle analyses: any the gate floors at zero, the policy
    bounds.  A floor above zero (thp's 100 K) is not a positivity question."""
    analysed = ("thp", "qv", "u", "v", "qs", "qg", "qc", "nc", "qr", "nr",
                "qi", "ni", "nwfa", "nifa")
    assert rule_for_field("thp").lower == 100.0
    assert "thp" not in pos.NON_NEGATIVE_FIELDS
    floored = [name for name in analysed
               if rule_for_field(name).lower == 0.0]
    assert floored, "the health gate floors some analysed fields at zero"
    unbounded = [name for name in floored
                 if name not in pos.NON_NEGATIVE_FIELDS]
    assert unbounded == [], (
        f"the health gate refuses {unbounded} below zero and the positivity "
        "policy does not bound them")
