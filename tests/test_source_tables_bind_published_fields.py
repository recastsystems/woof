"""Every packaged source table reads the snow and sea ice its files publish, or the start says it does not.

THE BREAKAGE THIS PREVENTS (20 Dec 2026): the ECMWF open-data, GEFS and GDAS tables carried "not yet bound" for snow
their files publish, so every winter start from them outside the US began on bare ground, and GDAS starts ran all sea
ice as open water. A policy text is a note to nobody: nothing read it, and nothing failed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pytest

import woof
from woof import source_authorities
from woof.source_adapters import packaged_profile_sources

AUTHORITIES = Path(woof.__file__).parent / "authorities"
SNOW = ("snow_water_equivalent", "snow_depth")
FIELDS = (*SNOW, "sea_ice_fraction")

#: What a table may say of a field it does not bind.  True: the field is not in the source's files, or the start gets it
#: another way.  A text that is not here fails, so a new one is read by a person before it ships.
ABSENT = frozenset((
    "not_published_by_the_ai_model",
    "not_published_in_aifs_single_surface_set",
    "not_published_in_operational_product",
    "not_published_in_source_surface_set",
    "not_published_on_the_dwd_regular_latlon_product_set",
    "not_in_narr_fixed_file",
    "source_absent_explicit_zero_pending_suite_policy",
))
PROVIDED = frozenset((
    "borrowed_from_same_cycle_analysis",
    "from_snow_water_placed_by_height",
    "published_depth_placed_by_height",
    "published_as_snow_depth_plus_density_not_directly_published",
    "published_by_companion_pressure_level_source_not_borrowed_here",
    "read_from_the_member_file_not_from_this_land_file",
    "read_from_the_member_file_not_from_this_sea_ice_file",
    # The depth is made from the bound snow water at real.exe's 200 kg m-3, or the water from the bound depth.
    "from_snow_depth_at_wrf_density",
    "explicit_zero_with_adapter_validation",
    "not_selected",
))

#: Published fields a table does not read, each with the reason the start is still right or says what it lacks.
NOT_READ = {
}

#: Sources whose start has no snow field, and no sea ice.
BARE_GROUND = set()
OPEN_SEA = {"narr"}


def _tables():
    return sorted(AUTHORITIES.glob("*.mapping.json"))


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_walk_sees_every_table():
    assert len(_tables()) >= 60
    # A companion table rewritten without its readers stops every start that borrows from it ("contributing mapping
    # hash differs"); on 20 Dec 2026 that was the IFS, ECMWF ensemble, AIFS and HAFS starts at once.
    packaged = {hashlib.sha256(path.read_bytes()).hexdigest() for path in AUTHORITIES.rglob("*.json")}
    for path in AUTHORITIES.glob("*.composition.json"):
        for digest in re.findall(r'"([0-9a-f]{64})"', path.read_text(encoding="utf-8")):
            assert digest in packaged, f"{path.name} pins {digest[:12]}, which is no packaged document"


@pytest.mark.parametrize("path", _tables(), ids=lambda path: path.name.removesuffix(".mapping.json"))
def test_a_table_reads_the_snow_and_ice_its_files_publish(path):
    table, name = _load(path), path.name.removesuffix(".mapping.json")
    policies = (table.get("target") or {}).get("initialization_policies") or {}
    for field in FIELDS:
        if field in table["fields"]:
            continue
        if field == "snow_depth" and {"snow_water_equivalent", "snow_density"} <= set(table["fields"]):
            continue  # the depth is made from these two
        policy = policies.get(field)
        if (name, field) in NOT_READ:
            continue
        assert policy in ABSENT | PROVIDED, (
            f"{path.name}: {field} is not bound and the table says {policy!r}. If the source publishes it, bind it; if "
            "it does not, say so with a text of this test's list")


def test_every_exception_is_still_one():
    for name, field in NOT_READ:
        assert field not in _load(AUTHORITIES / f"{name}.mapping.json")["fields"], (name, field)


def _start_fields(profile):
    """What a packaged profile's start has: its own table's fields and those its composition borrows."""
    files = source_authorities.packaged_authorities(profile)
    fields = set(_load(files["mapping"])["fields"])
    for row in (_load(files["composition"]).get("field_sources") or {}).values():
        fields |= set(row["fields"])
    return fields


@pytest.mark.parametrize("source,profile", sorted(packaged_profile_sources().items()))
def test_a_source_starts_with_snow_and_ice_or_is_named_here(source, profile):
    """Whatever the tables say, a start without snow or without sea ice is one of these, and its first lines say so."""
    fields = _start_fields(profile)
    assert bool(set(SNOW) & fields) != (source in BARE_GROUND), source
    assert ("sea_ice_fraction" in fields) != (source in OPEN_SEA), source


def test_a_start_without_sea_ice_says_so(capsys):
    from woof.ingest import snow_placement

    snow_placement._SAID.clear()
    snow_placement.announce_open_sea("some-source")
    assert capsys.readouterr().err.startswith("warning: sea ice: the sea begins without ice: some-source gives no sea ice")
    snow_placement.announce_open_sea("some-source")
    assert capsys.readouterr().err == ""
    snow_placement._SAID.clear()
