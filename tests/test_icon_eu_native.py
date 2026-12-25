"""ICON-EU on its native grid 62: DWD's v1 octets against the shipped rows.

From 2026-12-01 DWD publishes ICON-EU only on its native triangular mesh, under
the v1 URL tree (open-data notice of 2 Sep 2026).  The fixture beside this file
holds GRIB2 Sections 0 through 6, verbatim, of one real v1 object per field of
the 2026-11-25 12 UTC run, with each object's v1 key and the local name the
route writes it under.  Checked here against those bytes, with no network:

* every field the normalization document declares, its seven selector values,
  the mesh identity (template 101, 768,608 cells, grid 62 and its UUID, centre
  78), product template 0, the reference time and the lead in minutes;
* the route planner turns each real key into the local name the document's
  object grammar parses, so the inventory, the remap and the output names are
  the ones the packaged ICON-EU mapping already reads;
* the registry coverage window is inside the mesh's measured cell extent.

Source: Deutscher Wetterdienst (CC BY 4.0).
"""
from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path

import pytest

from woof import fetch_routes, source_adapters
from woof import source_normalization as norm

MISSING_OCTET = 0xFF
MISSING_WORD = 0xFFFF_FFFF

FIXTURE = (Path(__file__).with_name("fixtures")
           / "icon-eu-v1-2026112512-headers.json")
# The column cloud, rain and snow and the three cloud covers, from a later cycle: DWD keeps a run for a day.
CLOUD_FIXTURE = FIXTURE.with_name("icon-eu-v1-2026122012-cloud-headers.json")
GRID_62_UUID = "832c1507fbc73eb384139890094d2c60"


def sections(header: bytes) -> dict[int, bytes]:
    """Split one GRIB2 message prefix into its numbered sections."""

    assert header[:4] == b"GRIB" and header[7] == 2
    found: dict[int, bytes] = {}
    offset = 16
    while offset < len(header):
        length = int.from_bytes(header[offset:offset + 4], "big")
        found[header[offset + 4]] = header[offset:offset + length]
        offset += length
    return found


def surface(scale_octet: int, raw: int) -> float:
    if scale_octet == MISSING_OCTET or raw == MISSING_WORD:
        return 0.0
    scale = -(scale_octet & 0x7F) if scale_octet & 0x80 else scale_octet
    value = -(raw & 0x7FFF_FFFF) if raw & 0x8000_0000 else raw
    return value / 10.0 ** scale


def observed(row) -> dict[str, object]:
    """The identity octets of one fixture object (as tests/test_gdt101_real_bytes.py reads them)."""

    header = base64.b64decode(row["header_base64"])
    part = sections(header)
    s1, s3, s4 = part[1], part[3], part[4]
    word = lambda s, a: int.from_bytes(s[a:a + 4], "big")   # noqa: E731
    half = lambda s, a: int.from_bytes(s[a:a + 2], "big")   # noqa: E731
    return {
        "discipline": header[6], "centre": half(s1, 5),
        "reference_time": (half(s1, 12), s1[14], s1[15], s1[16], s1[17], s1[18]),
        "cells": word(s3, 6), "grid_template": half(s3, 12),
        "product_template": half(s4, 7), "category": s4[9], "parameter": s4[10],
        "time_unit": s4[17], "forecast_time": word(s4, 18),
        "level_type": s4[22], "level_value": surface(s4[23], word(s4, 24)),
        "second_level_type": s4[28], "second_level_value": surface(s4[29], word(s4, 30)),
    }


@pytest.fixture(scope="module")
def fixture():
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in (FIXTURE, CLOUD_FIXTURE)]
    for document in documents:
        assert document["schema"] == "gpuwm-source-real-byte-headers-v1"
        assert document["licence"] == "CC BY 4.0"
    return {"objects": [{**row, "cycle": datetime.strptime(document["cycle"], "%Y%m%d%H")}
                        for document in documents for row in document["objects"]]}


@pytest.fixture(scope="module")
def spec():
    return norm.load_normalization("icon-eu-gdt101-pressure-v1")


def test_the_fixture_covers_every_field_the_document_declares(fixture, spec):
    named = {norm.parse_object(spec, Path("/f") / row["object"]).field
             for row in fixture["objects"]}
    assert named == set(spec.fields), sorted(set(spec.fields) - named)
    assert "FR_ICE" not in spec.fields      # ICON-EU publishes no sea-ice fraction


@pytest.mark.parametrize("index", range(29))
def test_every_real_v1_object_carries_the_declared_identity(fixture, spec, index):
    row = fixture["objects"][index]
    obj = norm.parse_object(spec, Path("/not-downloaded") / row["object"])
    header = base64.b64decode(row["header_base64"])
    seen = observed(row)
    assert seen["grid_template"] == spec.native_grid["grid_template"] == 101
    assert seen["cells"] == spec.native_grid["cells"] == 768_608
    assert seen["centre"] == spec.native_grid["originating_centre"] == 78
    s3 = sections(header)[3]
    # GDT 3.101: numberOfGridUsed (3 octets) then the grid's UUID.
    assert int.from_bytes(s3[15:18], "big") == 62
    assert s3[19:35].hex() == GRID_62_UUID
    assert seen["product_template"] == 0
    assert seen["reference_time"] == tuple(row["cycle"].timetuple()[:6])
    declared = obj.selector
    assert (seen["discipline"], seen["category"], seen["parameter"]) == declared[:3]
    assert seen["level_type"] == declared[3]
    assert seen["level_value"] == pytest.approx(declared[4], abs=1e-9)
    assert seen["second_level_type"] == declared[5]
    assert seen["second_level_value"] == pytest.approx(declared[6], abs=1e-9)
    assert seen["time_unit"] == 0
    assert seen["forecast_time"] * 60 == (obj.lead or 0) * 3600


def test_the_planner_writes_each_real_key_under_the_name_the_document_parses(fixture, spec):
    plan = fetch_routes.resolve_request(
        "icon-eu", cycle=datetime(2026, 11, 25, 12), hours=3)
    base = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/"
    by_url = {obj.url: obj.relpath for obj in plan.objects}
    cloud = fetch_routes.resolve_request(
        "icon-eu", cycle=datetime(2026, 12, 20, 12), hours=3)
    names = {**by_url, **{obj.url: obj.relpath for obj in cloud.objects}}
    for row in fixture["objects"]:
        assert names[base + row["key"]] == row["object"]
    # Every planned object, invariants and coordinates included, parses as
    # one complete normalization inventory: nothing is left unnamed.
    objects = norm.validate_inventory(
        spec, [Path("/not-downloaded") / name for name in by_url.values()])
    assert len(objects) == len(plan.objects) == 132 * 4 + 4
    assert {o.field for o in objects if o.kind == "time-invariant"} == {
        "CLAT", "CLON", "FR_LAND", "HSURF"}
    # The remapped intermediates carry the retired regular product's names.
    assert {o.output_name for o in objects if o.field == "T" and o.level == 850} == {
        f"icon-eu_europe_regular-lat-lon_pressure-level_2026112512_{lead:03d}_850_T.grib2"
        for lead in range(4)}


def test_the_coverage_window_sits_inside_the_published_cells(spec):
    window = source_adapters.get_source_adapter("icon-eu").coverage_window
    halo = float(spec.target["halo_degrees"])
    step = float(spec.target["step_degrees"])
    # The largest box the remapper admits as inside grid 62 (measured from
    # the 2026-11-25 12Z CLAT/CLON): the window plus halo and one step lies
    # inside it, and the window is wider than the retired regular product.
    box = (25.0, -25.1875, 71.4375, 63.75)
    assert window.south - halo - step >= box[0] and window.west - halo - step >= box[1]
    assert window.north + halo + step <= box[2] and window.east + halo + step <= box[3]
    assert (window.south, window.west, window.north, window.east) == (
        25.5625, -24.625, 70.875, 63.1875)
    assert window.south < 29.5 and window.north > 70.5
    assert window.nx == round((window.east - window.west) / step) + 1
    assert window.ny == round((window.north - window.south) / step) + 1
