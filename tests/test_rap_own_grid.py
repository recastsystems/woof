"""RAP on its own 13 km rotated lattice: rap13 (wrfprs) and rap-native-na (wrfnat).

NOAA publishes RAP's full North American domain under NCEP's local grid
template 3.32769.  grib-core restates it in GDT 3.1's terms and the mapped
engine places it and turns its winds; their own tests hold that on the real
Section 3 bytes.  This file holds the Python contract: the rows, the coverage
window a plan is checked against, the profiles, and the records a fetch takes
from real NCEP indexes.
"""

from __future__ import annotations

import gzip
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof import fetch_routes, mapped_source, source_adapters
from woof.boundary_fields import source_boundary_species
from woof.fetch import record_profile_plan
from woof.initial_source import initial_state_profile, own_start_request
from woof.source_authorities import packaged_authorities
from woof.source_coverage import (COVERAGE_WINDOW_TYPES, RotatedLatLonWindow,
                                   _root_coverage_gap)

DATA = Path(__file__).parent / "data"
ROWS = {"rap13": "rap-wrfprs-grib2-v1", "rap-native-na": "rap-wrfnat-grib2-v1"}
#: Every row on a rotated lat-lon grid: ECCC's two regional GEM rows had no
#: declared window, so a plan outside them failed only after the download.
ROTATED = {**ROWS, "gem-hrdps": "gem-hrdps-grib2-v1", "gem-rdps": "gem-rdps-grib2-v1"}
HYDRO = ("cloud_water_mixing_ratio", "cloud_ice_mixing_ratio", "rain_water_mixing_ratio",
         "snow_mixing_ratio", "graupel_or_hail_mixing_ratio")
#: The real index beside rap.t18z.wrfprsf00.grib2: 2021 spells cloud water
#: CLWMR, 2024 CLMR; both list 791 records.
INDEXES = ("20211210", "20240521")


def _index(day: str) -> list[tuple[str, str]]:
    text = gzip.decompress((DATA / f"rap_wrfprs_{day}_t18z_f00.idx.gz").read_bytes()).decode()
    return [tuple(line.split(":")[3:5]) for line in text.splitlines() if line]


def _taken(select, records):
    return [record for record in records
            if any(re.fullmatch(name, record[0]) and re.fullmatch(level, record[1])
                   for name, level in select)]


@pytest.mark.parametrize("source", sorted(ROTATED))
def test_each_row_is_runnable_and_its_window_is_the_grid_its_profile_declares(source):
    adapter = source_adapters.get_source_adapter(source)
    assert adapter.runnable and adapter.packaged_profile == ROTATED[source]
    mapping = mapped_source.load_mapping(packaged_authorities(ROTATED[source])["mapping"])
    assert mapping["grid"]["family"] == "rotated_latitude_longitude"
    assert mapping["grid"]["wind_basis"] == "grid_relative_with_rotation"
    window = adapter.coverage_window
    assert isinstance(window, RotatedLatLonWindow) and RotatedLatLonWindow in COVERAGE_WINDOW_TYPES
    declared = mapping["grid"]["parameters"]
    for name in ("nx", "ny", "lat1", "lon1", "dlat_deg", "dlon_deg", "south_pole_lat",
                 "south_pole_lon", "rotation_angle"):
        assert getattr(window, name) == declared[name], name


def test_the_window_lies_where_the_file_says_its_corners_are():
    """The first and last points are octets 47-54 and 73-80 of the real
    2026-11-17 18Z wrfprs Section 3; the centre is octets 56-63."""

    window = source_adapters.get_source_adapter("rap13").coverage_window
    latitude, longitude = window.grid().ij_to_latlon(
        np.array([1.0, 953.0]), np.array([1.0, 834.0]))
    assert np.allclose(latitude, [-10.590603, 46.591976], atol=1e-4)
    assert np.allclose(longitude % 360.0, [220.914154, 22.661009], atol=1e-4)
    assert np.allclose(window.centre(), (54.0, -106.0), atol=1e-3)
    # It holds the pole, so the envelope reaches it.
    assert window.envelope()[2] == 90.0
    for name, point in {"Anchorage": (61.2, -149.9), "Miami": (25.8, -80.2),
                        "Mexico City": (19.4, -99.1), "Honolulu": (21.3, -157.9),
                        "Reykjavik": (64.1, -21.9), "London": (51.5, -0.1),
                        "San Juan": (18.4, -66.1)}.items():
        assert not bool(window.outside(*point)), name
    for name, point in {"Madrid": (40.4, -3.7), "Rome": (41.9, 12.5),
                        "Tokyo": (35.7, 139.7), "Lima": (-12.0, -77.0)}.items():
        assert bool(window.outside(*point)), name
    assert "rotated lat-lon grid at 0.121833 degree" in window.locate(41.9, 12.5)


def test_the_canadian_windows_hold_canada_and_not_the_far_side():
    hrdps = source_adapters.get_source_adapter("gem-hrdps").coverage_window
    rdps = source_adapters.get_source_adapter("gem-rdps").coverage_window
    for window in (hrdps, rdps):
        for point in ((45.5, -73.6), (51.0, -114.1), (49.3, -123.1), (44.6, -63.6)):
            assert not bool(window.outside(*point)), point
    assert bool(hrdps.outside(29.8, -95.4)) and not bool(rdps.outside(29.8, -95.4))
    for window in (hrdps, rdps):
        assert bool(window.outside(41.9, 12.5)) and bool(window.outside(-33.9, 151.2))


def test_a_plan_outside_the_lattice_is_refused_before_a_download():
    """Breakage it prevents: a root over Spain was refused only after the
    whole cycle had been downloaded and decoded."""

    def gap(latitude, longitude):
        return _root_coverage_gap(
            {"map_proj": "lambert", "ref_lat": latitude, "ref_lon": longitude,
             "truelat1": latitude - 10.0, "truelat2": latitude + 10.0, "stand_lon": longitude},
            400, 360, source="rap13", root_dx_m=3000.0)

    assert gap(61.2, -149.9) is None
    assert gap(53.8, -8.5) is None
    refused = gap(40.4, -3.7)
    assert "953x834 rotated lat-lon grid" in refused and "centred at (54.00, -106.00)" in refused


@pytest.mark.parametrize("profile", ["rap-wrfprs-grib2-v1", "rap-wrfprs-state-grib2-v1"])
def test_the_pressure_profiles_read_the_published_specific_humidity(profile):
    """wrfprs carries SPFH on all 39 levels.  Breakage it prevents: the awip32
    row's conversion from RH, which that product needs because it has no SPFH."""

    mapping = json.loads(packaged_authorities(profile)["mapping"].read_text())
    (selector,) = mapping["fields"]["specific_humidity"]["selectors"]
    assert (selector["discipline"], selector["category"], selector["parameter"],
            selector["level_type"]) == (0, 1, 0, 100)
    assert "relative_humidity" not in mapping["fields"]
    assert [row["operation"] for row in mapping["derivations"]] == ["pressure_from_vertical_coordinate"]


@pytest.mark.parametrize("day", INDEXES)
def test_a_boundary_fetch_takes_the_mapped_records_of_a_real_index(day):
    records = _index(day)
    assert len(records) == 791
    plan = fetch_routes.resolve_request("rap13", cycle=datetime.strptime(day, "%Y%m%d").replace(hour=18),
                                        hours=1)
    assert [obj.key for obj in plan.objects] == [
        f"rap.{day}/rap.t18z.wrfprsf00.grib2", f"rap.{day}/rap.t18z.wrfprsf01.grib2"]
    taken = _taken(plan.objects[0].record_index["select"], records)
    # 5 fields x 39 levels, 7 records at the surface (WEASD is listed twice:
    # the water equivalent and its accumulation), 2 m T and q, 10 m wind and
    # 18 soil nodes.
    assert len(taken) == 225
    assert ("TMP", "1013.2 mb") not in taken
    for name in ("HGT", "TMP", "SPFH", "UGRD", "VGRD"):
        assert sum(record[0] == name and record[1].endswith(" mb") for record in taken) == 39
    for name in ("TSOIL", "SOILW"):
        assert sum(record[0] == name for record in taken) == 9
    assert not {record[0] for record in taken} & {"CLMR", "CLWMR", "CIMIXR", "RWMR", "SNMR", "GRLE"}


@pytest.mark.parametrize("day", INDEXES)
def test_a_start_takes_the_condensates_under_either_index_name(day):
    """Breakage it prevents: the 2021 index's CLWMR matched nothing, and the
    whole 236 MB object moved for 100 MB of records."""

    cycle = datetime.strptime(day, "%Y%m%d").replace(hour=18)
    plan = record_profile_plan(fetch_routes.resolve_request("rap13", cycle=cycle, hours=0),
                               initial_state_profile("rap13"))
    records = _index(day)
    select = plan.objects[0].record_index["select"]
    for clause in select:
        assert _taken([clause], records), clause
    taken = _taken(select, records)
    water = {"20211210": "CLWMR", "20240521": "CLMR"}[day]
    for name in (water, "CIMIXR", "RWMR", "SNMR", "GRLE", "SPFH"):
        assert sum(record[0] == name and record[1].endswith(" mb") for record in taken) == 39, name
    assert ("RH", "2 m above ground") in taken


def test_a_rap13_start_carries_the_five_and_its_boundary_rows_water_vapour():
    start = json.loads(packaged_authorities(initial_state_profile("rap13"))["mapping"].read_text())
    edge = json.loads(packaged_authorities("rap-wrfprs-grib2-v1")["mapping"].read_text())
    assert set(HYDRO) <= set(start["fields"]) and not set(HYDRO) & set(edge["fields"])
    assert source_boundary_species("rap13") == ()
    assert own_start_request({"source": "rap13", "cycle": "2024-05-21T18", "hours": 6}) == {
        "source": "rap13", "cycle": "2024-05-21T18", "hours": 0, "as_posted": False}
    # The hybrid-level row carries them at the start and at the edges.
    assert source_boundary_species("rap-native-na") == ("qc", "qr", "qi", "qs", "qg")
    native = json.loads(packaged_authorities("rap-wrfnat-grib2-v1")["mapping"].read_text())
    assert set(HYDRO) <= set(native["fields"]) and "pressure_vertical_velocity" in native["fields"]


def test_the_exported_start_file_names_the_condensates_of_the_rap_state_profile():
    """The WPS-file door writes a condensate only for the compositions its table
    names.  Breakage it prevents: an exported rap13 start without cloud or rain."""

    table = json.loads((Path(mapped_source.__file__).with_name("authorities")
                        / "wps-intermediate-fields.v1.json").read_text(encoding="utf-8"))
    name = json.loads(packaged_authorities("rap-wrfprs-state-grib2-v1")["composition"].read_text())["name"]
    gated = {row["field"]: row["compositions"] for row in table["bindings"] if row.get("compositions")}
    for field in (*HYDRO, "relative_humidity_2m"):
        assert name in gated[field], field


def test_an_archive_wrfnat_without_an_index_is_not_waited_for():
    """noaa-rap-pds holds no wrfnat .idx before April 2024: a cycle of 2021 is
    ready when its objects are."""

    posting = fetch_routes.posting_for("rap-native-na")
    assert posting.ready_check == "objects"
    assert fetch_routes.posting_for("rap13").ready_check == "objects_and_index"
    plan = fetch_routes.resolve_request("rap-native-na", cycle=datetime(2021, 12, 10, 18), hours=0)
    assert [obj.key for obj in plan.objects] == ["rap.20211210/rap.t18z.wrfnatf00.grib2"]
