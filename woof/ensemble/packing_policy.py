"""Measured ordinary-member concurrency, below the live memory ceiling."""
from __future__ import annotations


# Selected from the regional throughput sweep documented in
# docs/dev/ensemble-packing-benchmark.md. This bounds ordinary models and
# component cohorts; qualified native member batches keep their own policy.
DEFAULT_ORDINARY_MEMBER_CAP = 2
#: Under the interpreter lock (the sweep above) two members at once were the most that paid. On free-threaded
#: CPython 3.14t, the installer's interpreter, the default physics measured faster with every member the card held.
FREE_THREADED_MEASUREMENT = (
    "21 Dec 2026, one RTX PRO 6000 Blackwell card held still (b4timed), the 300 x 240 3 km Vienna start of 21 Dec 00 UTC on "
    "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1 with the adaptive clock, 1800 model seconds: one member "
    "18.0 s and 24.5 s of forecast (first and last arm), two at once 22.3 s each, four at once 32.1 s each")
POLICY = "gpuwm-ordinary-member-packing-policy-v1"


def ordinary_member_policy(request, *, concurrent):
    """Resolve an explicit cap or the default without changing the request.

    Admission still prices the complete selected physics on each sampled
    card. A small card can execute fewer members, including a streamed
    member. Sequential checkpoint/radar/binding routes keep their policy.
    """
    explicit = request.max_ordinary_members_per_device
    selected = explicit
    source = "explicit_request" if explicit is not None else "existing_memory_admission"
    if explicit is None and concurrent and request.members > 1 and request.recipe != "wofs":
        from woof.free_threading import gil_enabled
        if gil_enabled():
            selected = DEFAULT_ORDINARY_MEMBER_CAP
            source = "measured_default"
        else:
            # On free-threaded Python the members' host threads run at once, so members past two still add
            # speed: the card's free memory decides (FREE_THREADED_MEASUREMENT).
            source = "live_memory_admission_free_threaded"
    elif explicit is None and concurrent and request.recipe == "wofs":
        source = "live_memory_admission"
    return selected, {"schema": POLICY, "source": source,
        "max_ordinary_members_per_device": selected,
        "physical_memory_ceiling": "unchanged_per_card_admission",
        "numerics": "original_member_physics_and_clocks"}
