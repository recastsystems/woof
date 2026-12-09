"""The REFS member rows of the three further RRFS v1 domains: Alaska 3 km
polar-stereographic, Hawaii and Puerto Rico 2.5 km Mercator.

The rows are table data over the same packaged start road as ``rrfs-ens``;
what is new is their maps.  A region is checked against the row's declared
window before any download or mesh (``packaged_intermediate.coverage_refusal``),
so these tests hold the windows to real places and the row shape to the
CONUS member row's.
"""

from __future__ import annotations

import pytest

from woof.hex import packaged_intermediate as packaged
from woof.hex.init_sources import load_table, resolve_source

DOMAINS = {
    # row id: (family, a 3 km / 2.5 km region the proof runs, a place off the map)
    "rrfs-ens-ak": ("polar_stereographic", (61.2, -149.9, 220.0), (34.05, -118.24)),
    "rrfs-ens-hi": ("mercator", (21.45, -157.95, 120.0), (25.5, -150.0)),
    "rrfs-ens-pr": ("mercator", (18.2, -66.5, 220.0), (25.8, -80.2)),
}


def test_the_domain_rows_are_the_last_three_rows_of_the_packaged_table():
    import json
    from importlib.resources import files
    rows = json.loads(files("woof.hex").joinpath("data/init-sources.v1.json").read_text(encoding="utf-8"))["sources"]
    assert [row["id"] for row in rows[-3:]] == ["rrfs-ens-ak", "rrfs-ens-hi", "rrfs-ens-pr"]
    assert [row["id"] for row in rows].index("rrfs-ens") < len(rows) - 3


@pytest.mark.parametrize("row_id", sorted(DOMAINS))
def test_a_domain_row_resolves_with_its_aliases_and_engine_route(row_id):
    table = load_table()
    row = resolve_source(table, row_id, coverage="limited_area")
    suffix = row_id.rsplit("-", 1)[1]
    assert resolve_source(table, f"refs-{suffix}", coverage="limited_area")["id"] == row_id
    assert row["engine_source_id"] == row_id
    assert row["intermediate"]["row"] == row_id
    assert row["label"] == "REFS"
    assert row["members"]["perturbed"] == {"first": 1, "last": 5, "tag": "m{member:03d}"}
    assert row["boundaries"]["default"] == row_id
    assert packaged.handles(row_id)


@pytest.mark.parametrize("row_id", sorted(DOMAINS))
def test_the_window_holds_the_proof_region_and_refuses_a_place_off_the_map(row_id):
    family, (lat, lon, radius), off = DOMAINS[row_id]
    row = resolve_source(load_table(), row_id, coverage="limited_area")
    assert row["coverage_window"]["family"] == family
    window = packaged.coverage_window(row)
    assert type(window).__name__ == {"polar_stereographic": "PolarStereographicWindow",
                                     "mercator": "MercatorWindow"}[family]
    assert packaged.coverage_refusal(row, (lat, lon), radius, margin_km=30) is None
    refusal = packaged.coverage_refusal(row, off, 50.0)
    assert refusal is not None
    assert refusal.startswith(f"This region reaches past {row['coverage_label']} by about ")
    assert refusal.endswith("Move it inside the map or start from GFS.")


def test_an_engine_without_the_window_families_is_named(monkeypatch):
    from woof import source_coverage
    row = resolve_source(load_table(), "rrfs-ens-hi", coverage="limited_area")
    monkeypatch.delattr(source_coverage, "MercatorWindow")
    with pytest.raises(ValueError, match="needs woof 3.0.13 or later"):
        packaged.coverage_window(row)


def test_the_conus_rows_keep_their_lambert_window():
    table = load_table()
    for row_id in ("rrfs", "hrrr"):
        row = next(r for r in table["sources"] if r["id"] == row_id)
        if row.get("coverage_window"):
            assert type(packaged.coverage_window(row)).__name__ == "LambertGridWindow"


@pytest.mark.parametrize("row_id", sorted(DOMAINS))
def test_the_window_is_the_grid_the_engine_mapping_declares(row_id):
    """The door's window (checked before any download) and the engine's mapping (checked against each record's
    Section 3) state one grid: a window that drifts from the mapping admits regions the compose then refuses, or
    refuses regions the map holds."""
    import json
    from importlib.resources import files
    row = resolve_source(load_table(), row_id, coverage="limited_area")
    suffix = row_id.rsplit("-", 1)[1]
    mapping = json.loads(files("woof").joinpath(
        f"authorities/rw-wps-rrfs-ens-member-companion-{suffix}-grib2.mapping.json").read_text(encoding="utf-8"))
    grid, window = mapping["grid"], row["coverage_window"]
    parameters = grid["parameters"]
    assert window["family"] == grid["family"] == row["grid"]["family"]
    assert (window["nx"], window["ny"]) == (parameters["nx"], parameters["ny"])
    assert (window["lat1"], window["lon1"]) == (parameters["lat1"], parameters["lon1"])
    assert window["dx_m"] == parameters["dx_m"] == parameters["dy_m"]
    assert window["lad"] == parameters["latin1"] == parameters["latin2"]
    assert window.get("lov", 0.0) == parameters["lov"]
    assert window.get("earth_radius_m", 6371229.0) == parameters["earth_radius_m"]
