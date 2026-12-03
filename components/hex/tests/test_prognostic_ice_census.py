"""The LSM execution census follows the classification the step actually ran as woof's prognostic ice evolves.

The census authority on the suite route with woof's prognostic sea ice is the step's converted classification
(``_engine_ice_census``, written by woof.hex.engine_ice_crossing before the step's physics); with no such census it is
the init classification. Noah-MP's host layout cache is never read: the engine's device-resident layout never builds
it, and the earlier test passed against that dead branch (census fix, 27 Nov 2026)."""
from types import SimpleNamespace

import pytest

from woof.hex.cuda_arwen_physics_v841 import (
    PersistentTwoPhaseCudaPhysicsBackendV841 as Backend,
    _GLACIER_CUDA_PROVENANCE,
)

INITIAL = dict(sflx_land_columns=1, open_water_columns=1, sea_ice_columns=2, glacier_columns=0)


def backend(*, live=None, published):
    b = SimpleNamespace(
        _constructor=SimpleNamespace(expected_surface_classification=lambda: INITIAL),
        _seam=SimpleNamespace(_driver=SimpleNamespace(noahmp_params=SimpleNamespace(
            # a stale host cache, present only to show it is never read
            _surface_layout_cache=(None, None, {"census": dict(land=9, water=9, sea_ice=9, glacier=9)}))),
            last_noahmp_census=dict(published)),
    )
    if live is not None:
        b._engine_ice_census = dict(live)
    return b


def test_a_converted_ice_crossing_is_the_census_authority():
    # one sea-ice column melted to open water this step: the converted classification is what Noah-MP ran
    live = dict(land=1, water=2, sea_ice=1, glacier=0)
    b = backend(live=live, published=live)
    assert dict(Backend._validate_noahmp_census(b, require=True)) == live


def test_with_no_converted_census_the_init_classification_is_the_authority():
    init = dict(land=1, water=1, sea_ice=2, glacier=0)
    assert dict(Backend._validate_noahmp_census(backend(published=init), require=True)) == init
    with pytest.raises(ValueError, match="census/provenance"):
        Backend._validate_noahmp_census(backend(published=dict(init, sea_ice=1, water=2)), require=True)


@pytest.mark.parametrize("key,value", [("sea_ice", 2), ("glacier_path", "host")])
def test_executed_layout_and_cuda_provenance_still_checked(key, value):
    live = dict(land=1, water=1, sea_ice=1, glacier=1)
    published = {**live, "glacier_path": _GLACIER_CUDA_PROVENANCE, key: value}
    with pytest.raises(ValueError, match="census/provenance"):
        Backend._validate_noahmp_census(backend(live=live, published=published), require=True)
