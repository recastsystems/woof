"""REFS members on the three further RRFS v1 domains: Alaska 3 km
polar-stereographic (GDT 3.20), Hawaii and Puerto Rico 2.5 km Mercator
(GDT 3.10).

Every grid number below was read from Section 3 of the real 2026-12-07 00Z
f000 files on noaa-rrfs-ops-pds (deterministic prslev and member
prslevnomads alike).  The Rust side (mapped-engine ``mercator.rs`` and the
``grib.rs`` fixture test) reads real records; this file holds the Python
contract: coverage windows, mapping validation, the source rows, the routes
and the WPS map_source rows.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof import fetch_routes, mapped_source, source_adapters
from woof.source_coverage import (COVERAGE_WINDOW_TYPES, MercatorWindow,
                                   PolarStereographicWindow)

AUTHORITIES = Path(mapped_source.__file__).with_name("authorities")
DOMAINS = ("ak", "hi", "pr")

#: (window, a point inside, a point outside, the published last point)
WINDOWS = {
    "ak": (PolarStereographicWindow(nx=1649, ny=1105, lat1=40.53, lon1=181.429,
                                    dx_m=2976.0, lad=60.0, lov=210.0),
           (61.22, -149.90), (34.05, -118.24), None),
    "hi": (MercatorWindow(nx=321, ny=225, lat1=18.072699, lon1=198.474999,
                          dx_m=2500.0, lad=20.0),
           (21.31, -157.86), (25.0, -157.86), (23.087799, 206.130990)),
    "pr": (MercatorWindow(nx=544, ny=310, lat1=15.0, lon1=284.5, dx_m=2500.0,
                          lad=20.0),
           (18.47, -66.11), (25.8, -80.2), (22.005, 297.491)),
}


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_window_puts_the_first_point_at_one_one_and_holds_its_island(domain):
    window, inside, outside, last = WINDOWS[domain]
    grid = window.grid()
    x, y = grid.latlon_to_ij(window.lat1, window.lon1 - 360.0)
    assert abs(float(x) - 1.0) < 1e-9 and abs(float(y) - 1.0) < 1e-9
    assert not bool(window.outside(*inside))
    assert bool(window.outside(*outside))
    if last is not None:
        lat2, lon2 = grid.ij_to_latlon(float(window.nx), float(window.ny))
        assert abs(float(lat2) - last[0]) < 1e-3
        assert abs(float(lon2) - (last[1] - 360.0)) < 1e-3
    assert "source index" in window.locate(*outside)
    south, west, north, east = window.envelope()
    assert south <= inside[0] <= north


def test_the_alaska_envelope_stops_short_of_the_pole_it_does_not_hold():
    window = WINDOWS["ak"][0]
    assert bool(window.outside(90.0, 0.0))
    assert window.envelope()[2] < 80.0


def test_the_coverage_families_are_registry_types():
    assert PolarStereographicWindow in COVERAGE_WINDOW_TYPES
    assert MercatorWindow in COVERAGE_WINDOW_TYPES


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_source_row_is_a_runnable_member_row_with_its_own_window(domain):
    adapter = source_adapters.get_source_adapter(f"rrfs-ens-{domain}")
    assert adapter.runnable
    assert adapter.packaged_profile == f"rrfs-ens-{domain}-member-companion-grib2-v1"
    assert adapter.member_set == f"rrfs-ops-subset-{domain}-grib2-members-v1"
    assert adapter.coverage_window == WINDOWS[domain][0]
    # The CONUS row is untouched by its siblings.
    conus = source_adapters.get_source_adapter("rrfs-ens")
    assert conus.packaged_profile == "rrfs-ens-member-companion-grib2-v1"
    assert conus.member_set == "rrfs-ops-subset-grib2-members-v1"


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_route_names_the_domain_member_and_its_own_companion(domain):
    resolution = "3km" if domain == "ak" else "2p5km"
    plan = fetch_routes.resolve_request(f"rrfs-ens-{domain}", cycle=datetime(2026, 12, 7, 0),
                                        hours=1, member="m003")
    names = sorted(item.name for item in plan.objects)
    for lead in ("f000", "f001"):
        assert (f"upstream/rrfsens.20261207/00/m003/rrfs.t00z.m003.prslevnomads.{resolution}."
                f"{lead}.{domain}.grib2") in names
        assert (f"upstream/rrfsens.20261207/00/m003/rrfs.t00z.m003.2dfldnomads.{resolution}."
                f"{lead}.{domain}.grib2") in names
        assert f"upstream/rrfs.20261207/00/rrfs.t00z.prslev.{resolution}.{lead}.{domain}.grib2" in names
        assert f"upstream/rrfs.20261207/00/rrfs.t00z.2dfld.{resolution}.{lead}.{domain}.grib2" in names
    assert not any(".conus." in name for name in names)
    route = fetch_routes.route_for(f"rrfs-ens-{domain}")
    assert route.prep["member_prep"] == f"rrfs-ops-subset-{domain}-grib2-members-v1"


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_domain_mappings_validate_and_differ_from_conus_only_in_grid_and_names(domain):
    for stem, conus in ((f"rw-wps-rrfs-ens-member-companion-{domain}-grib2",
                         "rw-wps-rrfs-ens-member-companion-grib2"),
                        (f"rw-wps-rrfs-prslev-2dfld-{domain}-grib2",
                         "rw-wps-rrfs-prslev-2dfld-grib2")):
        path = AUTHORITIES / f"{stem}.mapping.json"
        mapping = mapped_source.load_mapping(path)
        assert mapping is not None
        ours = json.loads(path.read_text(encoding="utf-8"))
        theirs = json.loads((AUTHORITIES / f"{conus}.mapping.json").read_text(encoding="utf-8"))
        assert ours["grid"]["family"] == ("polar_stereographic" if domain == "ak" else "mercator")
        for key in ("fields", "coordinates", "derivations"):
            assert ours[key] == theirs[key], key


@pytest.mark.parametrize("change", [{"dy_m": 2600.0}, {"lov": 5.0}, {"latin2": 21.0}])
def test_a_mercator_the_transcription_cannot_draw_is_refused(change, tmp_path):
    doc = json.loads((AUTHORITIES / "rw-wps-rrfs-ens-member-companion-hi-grib2.mapping.json")
                     .read_text(encoding="utf-8"))
    doc["grid"]["parameters"].update(change)
    path = tmp_path / "bad.mapping.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="a mercator grid declares"):
        mapped_source.load_mapping(path)


def test_the_declared_mercator_source_grid_is_the_window_grid():
    doc = json.loads((AUTHORITIES / "rw-wps-rrfs-ens-member-companion-pr-grib2.mapping.json")
                     .read_text(encoding="utf-8"))
    grid = mapped_source.declared_projected_source_grid(
        {"family": "mercator", "parameters": doc["grid"]["parameters"]})
    window = WINDOWS["pr"][0].grid()
    lat = np.array([15.0, 18.47, 22.0])
    lon = np.array([-75.5, -66.11, -62.6])
    assert np.allclose(grid.latlon_to_ij(lat, lon), window.latlon_to_ij(lat, lon), atol=1e-9)


def test_each_domain_composition_writes_the_rrfs_map_source():
    fields = json.loads((AUTHORITIES / "wps-intermediate-fields.v1.json").read_text(encoding="utf-8"))
    for domain in DOMAINS:
        composition = json.loads(
            (AUTHORITIES / f"rw-wps-rrfs-ens-member-companion-{domain}-grib2.composition.json")
            .read_text(encoding="utf-8"))
        assert fields["map_sources"][composition["name"]] == "NCEP HRRR Model"
        assert (composition["field_sources"]["deterministic_companion"]["source_id"]
                == f"noaa-rrfs-{domain}-pressure-plus-surface-grib2-native")
