"""The AIFS start with the same cycle's IFS soil below 28 cm (row ``aifs-ifs-soil``).

THE BREAKAGE THIS PREVENTS.  AIFS open data publishes two soil layers (0-7 and 7-28 cm).  NOAA's RRFS start-state
program (case 7, hrrrv5 and the RRFS suites) fills RUC's nine nodes from the first guess only when it carries RUC's
nine nodes or four layers; with two it takes neither branch and every land cell starts at 0 K through all nine
levels, which the producer route refuses after case 7 (ed290e74).  The row adds IFS's layers 3 and 4 (28-100 and
100-289 cm) of the same cycle and lead, on the identical grid, so the first guess is the IFS row's four-layer column.
"""

from __future__ import annotations

import json

import pytest

from woof.hex import init_sources as src

TABLE = src.load_table()
ROW = src.resolve_source(TABLE, "aifs-ifs-soil")


def _index(records):
    return "\n".join(json.dumps(r) for r in records)


def test_the_row_validates_and_declares_four_soil_layers():
    src.validate_row(ROW)
    assert ROW["first_guess"]["nfgsoillevels"] == 4
    assert src.resolve_vtable(ROW).is_file()
    # the plain aifs row is unchanged: it keeps its two layers and its own posting time
    aifs = src.resolve_source(TABLE, "aifs")
    assert aifs["first_guess"]["nfgsoillevels"] == 2 and aifs["posting"]["lag_minutes"] == 326
    assert not any(p["role"] == "deep_soil_donor" for p in aifs["products"])


@pytest.mark.parametrize("lead", [0, 6, 144])
def test_every_lead_reads_aifs_and_only_ifs_soil_layers_3_and_4_of_the_same_cycle_and_lead(lead):
    cycle = src.Cycle.parse("2026-11-10T06")
    plans = src.plan_products(ROW, cycle, None, lead)
    donors = [p for p in plans if p.role == "deep_soil_donor"]
    primaries = [p for p in plans if p.role == "primary"]
    assert len(donors) == 1 and len(primaries) == 1
    donor = donors[0]
    assert f"/20261110/06z/ifs/0p25/oper/20261110060000-{lead}h-oper-fc.grib2" in donor.url
    assert f"/aifs-single/0p25/oper/20261110060000-{lead}h-oper-fc.grib2" in primaries[0].url
    ifs_index = _index([
        {"levtype": "sol", "param": "sot", "levelist": str(n), "_offset": 10 * n, "_length": 5} for n in (1, 2, 3, 4)
    ] + [
        {"levtype": "sol", "param": "vsw", "levelist": str(n), "_offset": 100 + 10 * n, "_length": 5} for n in (1, 2, 3, 4)
    ] + [{"levtype": "sfc", "param": "2t", "_offset": 500, "_length": 5}])
    kept = src.select_index_records(ifs_index, donor.index_select)
    # never IFS's layers 1-2 (AIFS's own are the start's), never an atmosphere or surface record
    assert sorted((r["param"], r["levelist"]) for r in kept) == [("sot", "3"), ("sot", "4"), ("vsw", "3"), ("vsw", "4")]


def test_the_ladder_stops_where_ifs_stops():
    # IFS's 06 and 18 UTC runs end at 144 h; AIFS goes on to 360 h on every cycle. A lead without IFS soil is refused
    # before anything is fetched, not after the AIFS bytes were paid for.
    src.plan_products(ROW, src.Cycle.parse("2026-11-10T12"), None, 360)
    with pytest.raises(src.InitSourceRefusal, match="outside the row's forecast cadence"):
        src.plan_products(ROW, src.Cycle.parse("2026-11-10T06"), None, 150)
    with pytest.raises(src.InitSourceRefusal, match="outside the row's forecast cadence"):
        src.plan_products(ROW, src.Cycle.parse("2026-11-10T12"), None, 3)


def test_the_donor_records_decode_through_the_rows_own_vtable_as_layers_3_and_4():
    # The ECMWF Vtable maps level pairs (2,3) and (3,4) on surface 151 to ST028100/ST100289 and SM028100/SM100289,
    # the IFS row's deep layers, so the donor needs no Vtable of its own.
    text = src.resolve_vtable(ROW).read_text()
    for name in ("ST028100", "ST100289", "SM028100", "SM100289"):
        assert name in text
    donor = next(p for p in ROW["products"] if p["role"] == "deep_soil_donor")
    assert set(donor["fields"]) == {"ST028100", "ST100289", "SM028100", "SM100289"}


def test_the_row_waits_for_the_later_of_the_two_postings():
    assert ROW["posting"]["lag_minutes"] == src.resolve_source(TABLE, "ifs")["posting"]["lag_minutes"]
    assert ROW["attribution"] == src.resolve_source(TABLE, "aifs")["attribution"]


# ------------------------------------------------------------------------------------------------ the ensemble
ENS = src.resolve_source(TABLE, "aifs-ens-ifs-soil")


@pytest.mark.parametrize("lead", [0, 6, 144])
def test_an_ensemble_member_reads_its_own_file_and_the_same_ifs_soil(lead):
    """The AIFS ensemble publishes two soil layers as the single AIFS does: the same four IFS records fill the column."""
    src.validate_row(ENS)
    assert ENS["first_guess"]["nfgsoillevels"] == 4
    cycle = src.Cycle.parse("2026-12-22T06")
    single, member, other = (src.plan_products(row, cycle, number, lead) for row, number in ((ROW, None), (ENS, 3), (ENS, 7)))
    deep = [next(p for p in plans if p.role == "deep_soil_donor") for plans in (single, member, other)]
    assert len({(p.url, json.dumps(p.index_select)) for p in deep}) == 1            # one download for every member
    primary = [p for p in member if p.role == "primary"]
    assert len(primary) == 1 and f"/aifs-ens/0p25/enfo/20261222060000-{lead}h-enfo-pf.grib2" in primary[0].url
    # Without the deep soil the member's products are the aifs-ens row's, file for file.
    plain = src.plan_products(src.resolve_source(TABLE, "aifs-ens"), cycle, 3, lead)
    assert [p.url for p in plain] == [p.url for p in member if p.role != "deep_soil_donor"]
    with pytest.raises(src.InitSourceRefusal, match="outside the row's forecast cadence"):
        src.plan_products(ENS, cycle, 3, 150)                                       # IFS's 06 UTC run ends at 144 h


@pytest.mark.parametrize("name, deeper", [("aifs", "aifs-ifs-soil"), ("aifs-ens", "aifs-ens-ifs-soil")])
def test_a_run_on_ruc_starts_from_the_row_with_four_soil_layers(name, deeper, capsys):
    """An AIFS ensemble at 3 km on hrrrv5 was refused after ten minutes of mesh and download, for its two soil layers."""
    row = src.resolve_source(TABLE, name)
    src._SAID.clear()
    assert src.ruc_soil_row(TABLE, row, suite="hrrrv5")["id"] == deeper
    assert src.ruc_soil_row(TABLE, row, suite="rrfs_v2_dev")["id"] == deeper
    said = capsys.readouterr().err
    assert f"{name} has 2 soil layers and hrrrv5 needs four: the start is {deeper}" in said
    for suite in (None, "convection_permitting", "gfs_v17"):                        # Noah's starts keep their row
        assert src.ruc_soil_row(TABLE, row, suite=suite) is row
    for other in ("gfs", "ifs", "icon"):
        assert src.ruc_soil_row(TABLE, src.resolve_source(TABLE, other), suite="hrrrv5")["id"] == other
    bare = {k: v for k, v in row.items() if k != "ruc_soil_row"}
    with pytest.raises(src.InitSourceRefusal, match="has 2 soil layers, and the RUC land surface of hrrrv5"):
        src.ruc_soil_row(TABLE, bare, suite="hrrrv5")


def _region(tmp_path, *words):
    from woof.hex.cli import build_parser
    return build_parser().parse_args([
        "regional", "--point=47.5,-100.0", "--radius-km", "60", "--fine-dx-m", "3000", "--background-km", "96",
        "--cycle", "2026-12-22T12", "--hours", "6", "--work-dir", str(tmp_path / "run"), *words])


@pytest.mark.parametrize("suite, row", [("hrrrv5", "aifs-ens-ifs-soil"), ("convection_permitting", "aifs-ens")])
def test_a_3_km_region_of_an_ensemble_member_plans_the_row_its_land_surface_needs(tmp_path, suite, row):
    from woof.hex import regional_door as door
    value = door.plan(_region(tmp_path, "--source", "aifs-ens", "--member", "3", f"--forecast-arg=--physics-suite={suite}"))
    assert value["source"]["id"] == row and value["member"] == 3 and value["member_rows"] == [row]
    assert not value.get("split_boundary")                                          # the edges are the same member's


def test_a_regional_ensemble_of_aifs_members_on_hrrrv5_is_planned(tmp_path):
    from woof.hex import regional_ensemble as ens
    args = _region(tmp_path, "--source", "aifs-ens", "--members", "3", "--forecast-arg=--physics-suite=hrrrv5")
    row, requests = ens.member_requests(args, tmp_path / "run")
    assert row["id"] == "aifs-ens-ifs-soil" and [(r["row"], r["member"], r["boundary_source"]) for r in requests] == [
        ("aifs-ens-ifs-soil", 3, None)]
