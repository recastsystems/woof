"""Named profile siblings used by prepared runner menus."""
from __future__ import annotations

PROFILE_SIBLINGS = (
    (
        "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1",
        "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1",
    ),
    (
        "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1",
        "thompson-mp8-mynn-mynn-ruc-monthly-rrtmg-legacy-v1",
    ),
    (
        "thompson-mp8-mynn-mynn-ruc-monthly-rrtmg-legacy-v1",
        "thompson-mp8-mynn-mynn-ruc-monthly-solar-rrtmg-legacy-v1",
    ),
)

# Slab has no immutable native-HRRR benchmark contract. Only prepared
# runner menus offer this sibling; retain the native sibling inventory.
# NOAA's RRFS v2 schemes; no WRF option runs TEMPO, so no native-HRRR contract.
# Before the monthly-albedo rows, which then stand between it and their base
# as they do in the registry's route.
PREPARED_PROFILE_SIBLINGS = PROFILE_SIBLINGS[:1] + (
    (
        "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1",
        "tempo-mynn-mynn-ruc-rte-rrtmgp-v1",
    ),
) + PROFILE_SIBLINGS[1:] + (
    (
        "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1",
        "morrison-mp10-ysu-mm5-slab-kf-rte-rrtmgp-v1",
    ),
    # The RAP configuration (no native-HRRR contract either): the HRRR suite with Grell-Freitas cumulus, the
    # default for a plain run whose finest grid is 4 km or coarser
    # (woof.physics_menu.COARSE_GRID_PROFILE_ID).
    (
        "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1",
        "thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1",
    ),
)


def with_profile_siblings(profiles, *, siblings=PROFILE_SIBLINGS):
    """Insert siblings beside their bases without creating a first offer.

    The table order handles siblings whose base is another sibling. Profiles
    outside the sibling table retain their order, and generation is stable.
    """
    result = list(profiles)
    for base, sibling in siblings:
        if base not in result:
            continue
        if sibling in result:
            result.remove(sibling)
        result.insert(result.index(base) + 1, sibling)
    return tuple(result)
