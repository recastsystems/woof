"""The Alaska HRRR and the NAM as starts of a region: table rows over woof's packaged sources of the same names."""
from __future__ import annotations

import json
from importlib.resources import files

import pytest

from woof.hex import packaged_intermediate as packaged
from woof.hex.init_sources import InitSourceRefusal, Cycle, admit_column_top, admit_cycle, load_table, resolve_source

ROWS = {
    # row: (its aliases, a place on its map, a place off it, the engine's mapping)
    "hrrr-ak": (("hrrr-alaska", "hrrrak"), (61.2, -149.9), (47.6, -122.3), "rw-wps-hrrr-ak-prs-grib2"),
    "nam": (("nam-12km", "nam12"), (39.0, -95.0), (61.2, -149.9), "rw-wps-nam218-forecast-grib2"),
}


def row(name):
    return resolve_source(load_table(), name, coverage="limited_area")


@pytest.mark.parametrize("name", ROWS)
def test_the_row_starts_a_region_on_its_own_map_through_the_packaged_road(name):
    aliases, on, off, _ = ROWS[name]
    entry = row(name)
    assert all(row(alias)["id"] == name for alias in aliases)
    assert packaged.handles(name) and entry["boundaries"]["selectable"] == ["gfs", name]
    assert packaged.coverage_refusal(entry, on, 250.0, margin_km=30.0) is None
    assert packaged.coverage_refusal(entry, off, 250.0).startswith(f"This region reaches past {entry['coverage_label']}")


@pytest.mark.parametrize("name", ROWS)
def test_the_rows_map_levels_and_soil_are_those_gpuwm_reads(name):
    entry = row(name)
    mapping = json.loads(files("woof").joinpath(f"authorities/{ROWS[name][3]}.mapping.json").read_text(encoding="utf-8"))
    grid, window = mapping["grid"], entry["coverage_window"]
    assert window["family"] == grid["family"] == entry["grid"]["family"]
    for key in ("nx", "ny", "lat1", "lon1", "dx_m"):
        assert (window[key] - grid["parameters"][key]) % 360 == pytest.approx(0.0), key
    levels = mapping["coordinates"]["vertical"]["levels"]
    donor = json.loads(files("woof").joinpath(f"authorities/{ROWS[name][3]}.composition.json").read_text())["upper_air_donor"]
    assert donor["source_id"] == "gfs" and max(donor["levels_pa"]) < min(levels)
    assert entry["first_guess"]["nfglevels"] == len(levels) + 1 + len(donor["levels_pa"])
    if name == "hrrr-ak":
        low = entry["cycles"]["low_top"]
        assert low["hpa"] == min(levels) / 100 and donor["before_archive"] == "own_column"
        assert donor["transport"]["valid_from"].startswith(low["until"])


def test_a_nam_region_reads_the_hours_nam_has_files_for():
    from woof.hex.hrrr_intermediate import IntermediateRefusal

    assert packaged.own_step(row("nam"), tuple(range(7))) == (0, 3, 6)
    assert packaged.own_step(row("nam"), (6, 7, 8, 9)) == (6, 9) and packaged.own_step(row("nam"), (5,)) == (5,)
    assert packaged.own_step(row("hrrr-ak"), tuple(range(4))) == (0, 1, 2, 3)
    with pytest.raises(IntermediateRefusal, match="nam has a file every 3 h from f000: end --hours on 6"):
        packaged.own_step(row("nam"), tuple(range(5)))


def test_a_nam_cycle_after_its_last_one_is_refused_before_any_download():
    admit_cycle(row("nam"), Cycle.parse("2026-11-03T06"))
    with pytest.raises(InitSourceRefusal, match="NCEP retired the NAM, and its last cycle is 2026-11-03T06"):
        admit_cycle(row("nam"), Cycle.parse("2026-11-03T12"))


def test_an_unknown_name_gets_the_near_ones_and_not_the_whole_table():
    with pytest.raises(InitSourceRefusal) as refused:
        resolve_source(load_table(), "hrrr-alska", coverage="limited_area")
    assert "near it: hrrr-ak" in str(refused.value) and len(str(refused.value)) < 200


@pytest.mark.parametrize("name, cycle", [("hrrr-ak", "2026-12-20T12"), ("hrrr-ak", "2021-03-22T12"), ("nam", "2021-09-16T00")])
def test_hrrrv5_starts_from_both_with_gfs_above_their_levels(name, cycle):
    admit_column_top(row(name), Cycle.parse(cycle), "hrrrv5")


def test_an_alaska_hrrr_older_than_gfss_archive_starts_the_suites_with_a_lower_top_only():
    old = Cycle.parse("2021-03-22T09")
    admit_column_top(row("hrrr-ak"), old, "convection_permitting")
    with pytest.raises(InitSourceRefusal, match=r"ends at 50 hPa, below hrrrv5's model top .* use a cycle from 2021-03-22T12 on"):
        admit_column_top(row("hrrr-ak"), old, "hrrrv5")


def test_a_gpuwm_without_the_air_above_is_named_at_the_plan(monkeypatch):
    """With gpuwm 3.0.20 hrrrv5 from either passed the plan and stopped in the start program, after mesh and download."""
    import woof.source_authorities as authorities
    known = authorities.packaged_composition

    def before(profile):
        return {key: value for key, value in known(profile).items() if key != "upper_air_donor"}

    for name in ROWS:
        cycle = Cycle.parse("2026-04-01T12")
        admit_column_top(row(name), cycle, "hrrrv5")
        with monkeypatch.context() as patch:
            patch.setattr(authorities, "packaged_composition", before)
            admit_column_top(row(name), cycle, "convection_permitting")
            with pytest.raises(InitSourceRefusal, match=rf"hrrrv5 from source '{name}' needs an engine of gpuwm 3\.1 or later"):
                admit_column_top(row(name), cycle, "hrrrv5")
