"""Observed lake ice (woof.ingest.lake_ice): the table, the decision rule,
the field edit, the acquisition ladder and the loud fallback.

The Rust reader itself is tested in tools/grib1_bridge/src/ims_snow_ice.rs;
the end-to-end witness (a GFS start of 2025-02-20 12Z against IMS 1 km) is
recorded with the 2.9.1 lake-ice fix evidence.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

from woof.ingest import lake_ice


def test_the_table_rows_are_ims_1km_then_4km():
    rows = lake_ice.load_lake_ice_sources()
    assert [row.id for row in rows] == ["ims-1km", "ims-4km"]
    day = datetime(2025, 2, 20)
    assert rows[0].urls(day)[0].endswith("/1km/2025/ims2025051_00UTC_1km_v1.3.asc.gz")
    assert rows[1].urls(day)[0].endswith("/4km/2025/ims2025051_00UTC_4km_v1.3.asc.gz")


def _counts(*rows):
    return np.array(rows, dtype=np.uint32)


def test_water_pixels_decide_where_the_analysis_maps_water():
    counts = _counts(
        [0, 3, 0, 6, 0],   # mostly ice -> frozen
        [0, 6, 0, 3, 0],   # mostly open -> open
        [0, 4, 1, 4, 0],   # tie, centre ice -> frozen
        [0, 4, 1, 4, 0],   # tie, centre water -> open
        [0, 1, 0, 0, 8],   # one open pixel among snowy shore -> open (water decides)
    )
    centre = np.array([3, 1, 3, 1, 4])
    frozen, observed = lake_ice.classify_frozen(counts, centre)
    assert frozen.tolist() == [True, False, True, False, False]
    assert observed.all()


def test_snow_cover_decides_a_lake_the_water_mask_does_not_carry():
    counts = _counts([0, 0, 2, 0, 7], [0, 0, 7, 0, 2], [0, 0, 0, 0, 0])
    frozen, observed = lake_ice.classify_frozen(counts, np.array([4, 2, 0]))
    assert frozen.tolist() == [True, False, False]
    assert observed.tolist() == [True, True, False]


def test_window_radius_is_half_a_cell_in_pixels():
    assert lake_ice.window_radius(1000.0, 1000.0) == 0
    assert lake_ice.window_radius(3000.0, 1000.0) == 1
    assert lake_ice.window_radius(12000.0, 4000.0) == 1
    assert lake_ice.window_radius(1000.0, 4000.0) == 0


def test_apply_freezes_and_caps_and_keeps_the_forcing_ice():
    seaice = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    skin = np.array([[273.6, 250.0], [265.0, 280.0]])
    frozen = np.array([[True, True], [False, False]])
    fields = {"SEAICE": seaice, "SKINTEMP": skin.astype(np.float32)}
    out, capped, receipt = lake_ice.apply_lake_ice(
        fields, skin, frozen, skin_name="SKINTEMP")
    assert out["SEAICE"].dtype == np.float32
    assert out["SEAICE"].tolist() == [[1.0, 1.0], [1.0, 0.0]]
    assert capped.tolist() == [[271.4, 250.0], [265.0, 280.0]]
    assert np.allclose(out["SKINTEMP"], capped)
    assert fields["SEAICE"][0, 0] == 0.0  # the caller's field is not edited
    assert receipt["cells_newly_frozen"] == 2
    assert receipt["skin_capped_cells"] == 1


def test_apply_writes_both_ice_names_a_field_set_carries():
    fields = {"XICE": np.zeros((1, 2)), "SEAICE": np.zeros((1, 2))}
    out, _, _ = lake_ice.apply_lake_ice(
        fields, np.full((1, 2), 260.0), np.array([[True, False]]))
    assert out["XICE"].tolist() == [[1.0, 0.0]]
    assert out["SEAICE"].tolist() == [[1.0, 0.0]]


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_acquisition_walks_back_a_day_when_the_newest_is_not_posted(tmp_path):
    asked = []

    def opener(request, timeout):
        asked.append(request.full_url)
        if "2025051" in request.full_url:
            raise HTTPError(request.full_url, 404, "Not Found", None, None)
        return _Response(b"\x1f\x8b" + b"\0" * 32)

    observation, attempts = lake_ice.acquire_observed_lake_ice(
        datetime(2025, 2, 20, 12), cache_root=tmp_path, opener=opener)
    assert observation is not None
    assert observation.source.id == "ims-1km"
    assert observation.valid_time == datetime(2025, 2, 19)
    assert observation.path.parent == tmp_path / "ims-1km"
    assert "HTTP 404" in attempts[0]
    # A second preparation reads the cached file and asks nothing.
    asked.clear()

    def no_network(request, timeout):
        raise AssertionError("cached analysis was fetched again")

    again, _ = lake_ice.acquire_observed_lake_ice(
        datetime(2025, 2, 19, 18), cache_root=tmp_path, opener=no_network)
    assert again.path == observation.path


def test_no_network_stops_at_the_first_failure_and_says_why(tmp_path):
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        raise URLError("Name or service not known")

    observation, attempts = lake_ice.acquire_observed_lake_ice(
        datetime(2025, 2, 20, 12), cache_root=tmp_path, opener=opener)
    assert observation is None
    assert len(calls) == 1
    assert "Name or service not known" in attempts[0]


def test_offline_a_cached_older_day_or_4km_file_is_still_used(tmp_path):
    """Breakage (2.9.1 verify): offline, the first refused connection ended
    the search, so yesterday's cached 1 km file, or today's cached 4 km
    file, was never read and the run fell back to the forcing's ice, which
    the configuration reference says an offline machine avoids by putting
    the file in the cache."""
    rows = lake_ice.load_lake_ice_sources()
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        raise URLError("connection refused")

    # Yesterday's 1 km analysis is in the cache; today's is not.
    yesterday = datetime(2025, 2, 19)
    cached = tmp_path / rows[0].id / Path(rows[0].urls(yesterday)[0]).name
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"\x1f\x8b" + b"\0" * 32)
    observation, attempts = lake_ice.acquire_observed_lake_ice(
        datetime(2025, 2, 20, 12), cache_root=tmp_path, opener=opener)
    assert observation is not None and observation.path == cached
    assert observation.valid_time == yesterday
    assert len(calls) == 1 and "connection refused" in attempts[0]
    # Only the 4 km row's file for today is cached.
    cached.unlink()
    four = tmp_path / rows[1].id / Path(rows[1].urls(datetime(2025, 2, 20))[0]).name
    four.parent.mkdir(parents=True)
    four.write_bytes(b"\x1f\x8b" + b"\0" * 32)
    calls.clear()
    observation, _ = lake_ice.acquire_observed_lake_ice(
        datetime(2025, 2, 20, 12), cache_root=tmp_path, opener=opener)
    assert observation is not None and observation.source.id == rows[1].id
    assert len(calls) == 1


def test_a_failed_acquisition_falls_back_loudly(monkeypatch, capsys):
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice",
                        lambda valid_time: (None, ["https://x/y: HTTP 404"]))
    provider = lake_ice.resolve_lake_ice_provider(
        "observed", datetime(2025, 2, 20, 12), where="a test start")
    # Nothing is asked until a domain with lake cells asks (door item 7).
    assert provider.observation is None and provider.fallback is None
    fields = {"SEAICE": np.zeros((1, 1))}
    out, skin, receipt = provider.freeze(
        fields, np.ones((1, 1)), lat=np.zeros((1, 1)), lon=np.zeros((1, 1)),
        lake_mask=np.ones((1, 1), bool), dx_m=3000.0, where="domain 1")
    assert "HTTP 404" in provider.fallback
    err = capsys.readouterr().err
    assert "warning: lake ice:" in err and "start as open water" in err
    assert "a test start" in err and "[ingest] lake_ice" in err
    assert out is fields and receipt["fallback"]


def test_wps_choice_reads_nothing(monkeypatch):
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice",
                        lambda valid_time: pytest.fail("wps acquired an analysis"))
    provider = lake_ice.resolve_lake_ice_provider(
        "wps", datetime(2025, 2, 20, 12), where="x")
    assert provider.identity() == {"choice": "wps"}


def test_an_unknown_choice_is_refused_by_name():
    with pytest.raises(ValueError, match="lake_ice must be"):
        lake_ice.resolve_lake_ice_provider("ice", datetime(2025, 1, 1), where="x")


def test_the_gfs_policy_defaults_to_observed_and_keeps_wps(tmp_path):
    from woof.case_data import GFS_LAKE_ICE_CHOICES, gfs_preparation_policy

    assert GFS_LAKE_ICE_CHOICES == lake_ice.LAKE_ICE_CHOICES
    assert gfs_preparation_policy(None)["gfs_lake_ice"] == "observed"


def _packaged_mappings():
    import json
    from pathlib import Path
    import woof

    for path in sorted((Path(woof.__file__).parent / "authorities").glob("rw-wps-*.mapping.json")):
        yield json.loads(path.read_text(encoding="utf-8"))["name"]


def test_every_source_without_its_own_lake_ice_starts_from_the_observed(monkeypatch):
    """THE BREAKAGE: small winter lakes started open from every source but GFS."""
    from woof import numerics
    from woof.case_data import gfs_preparation_policy

    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    choice = gfs_preparation_policy(None)["lake_ice"]
    chosen = {name: lake_ice.start_choice(choice, source_id=name) for name in _packaged_mappings()}
    for name in ("ecmwf-open-data-ifs-oper-0p25-grib2-native", "ecmwf-aifs-single-oper-grib2-native",
                 "ncep-gdas-pgrb2-0p25-grib2-native", "dwd-icon-global-13km-remapped-pressure-grib2",
                 "msc-gdps-global-pressure-grib2-native", "msc-hrdps-continental-pressure-grib2-native",
                 "ncep-gefs-atmos-member-pgrb2a-plus-pgrb2b-half-degree"):
        assert chosen[name] == "observed", name
    own = {name for name, value in chosen.items() if value == lake_ice.OWN_ICE}
    assert set(chosen.values()) == {"observed", lake_ice.OWN_ICE}
    assert own and all("hrrr" in name or "rrfs" in name for name in own)
    # A lake model's own ice, read from the files, stands too; a declared choice always does.
    assert lake_ice.start_choice(choice, own=True) == "wps"
    assert lake_ice.start_choice("observed", own=True) == "observed"
    assert lake_ice.start_choice("wps", source_id="ecmwf-anything") == "wps"
    # Strict numerics and wrf_compat keep real.exe's ice, and GFS its own default.
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    strict = gfs_preparation_policy(None)
    assert (strict["lake_ice"], strict["gfs_lake_ice"]) == ("wps", "observed")


def test_lake_ice_is_the_key_and_its_older_name_is_still_read():
    from woof.case_data import gfs_preparation_policy

    for ingest in ({"lake_ice": "wps"}, {"gfs_lake_ice": "wps"}, {"lake_ice": "wps", "gfs_lake_ice": "wps"}):
        policy = gfs_preparation_policy(None, ingest)
        assert (policy["lake_ice"], policy["gfs_lake_ice"]) == ("wps", "wps"), ingest
    with pytest.raises(ValueError, match="older name"):
        gfs_preparation_policy(None, {"lake_ice": "wps", "gfs_lake_ice": "observed"})


def test_a_mapped_start_is_frozen_where_the_analysis_has_ice(monkeypatch):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Met:
        fields: dict
        water_temperature: object = None

    class Grid:
        def latlon_mass(self):
            return np.full((2, 2), lat), np.zeros((2, 2))

    lat, lake = 48.0, np.array([[True, True], [False, False]])
    frozen = np.array([[True, False], [False, False]])
    observed = lake_ice.ObservedLakeIce(lake_ice.load_lake_ice_sources()[0], None, "0" * 64, datetime(2026, 12, 20), "")
    asked = []
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice",
                        lambda valid_time: (asked.append(valid_time), (observed, []))[1])
    monkeypatch.setattr(lake_ice, "decide_lake_ice", lambda *a, **k: lake_ice.LakeIceDecision(
        frozen, {"lake_cells": 2, "frozen_by_water_mask": 1, "frozen_by_snow_cover": 0, "uncovered_cells": 0}))
    monkeypatch.setattr(lake_ice, "announce", lambda *a, **k: None)
    skin = np.array([[251.0, 251.0], [250.0, 250.0]], np.float32)
    met = Met({"SKINTEMP": skin, "XICE": np.zeros((2, 2), np.float32)}, np.full((2, 2), 273.15))
    provider = lake_ice.resolve_lake_ice_provider("observed", datetime(2026, 12, 20, 6), where="x")
    out, receipt = lake_ice.freeze_start(met, provider, grid=Grid(), lake=lake, dx_m=3000.0, where="domain 1")
    assert out.fields["XICE"].tolist() == [[1.0, 0.0], [0.0, 0.0]] and receipt["cells_newly_frozen"] == 1
    # The ice is as cold as the air above it, the open lake no colder than it freezes.
    assert out.fields["SKINTEMP"][0, 0] == 251.0
    assert out.water_temperature[0].tolist() == [lake_ice.FROZEN_LAKE_SKIN_CAP_K, 273.15]
    assert met.fields["XICE"].max() == 0.0
    # The source's own ice: the start as it is.
    same, receipt = lake_ice.freeze_start(met, lake_ice.resolve_lake_ice_provider(
        "wps", datetime(2026, 12, 20), where="x"), grid=Grid(), lake=lake, dx_m=3000.0, where="domain 1")
    assert same is met and receipt == {"choice": "wps"}
    # The analysis ends at the equator: a southern domain asks for nothing.
    lat = -40.0
    provider = lake_ice.resolve_lake_ice_provider("observed", datetime(2026, 7, 20), where="x")
    same, receipt = lake_ice.freeze_start(met, provider, grid=Grid(), lake=lake, dx_m=3000.0, where="domain 1")
    assert same is met and "no lake north" in receipt["analysis"] and len(asked) == 1


def _own_case(monkeypatch, *, frozen=None):
    """Five lakes of an HRRR start under 247 K air.

    An open Great Lake, a frozen bay, a small lake HRRR has under a frozen
    skin without ice, one it has at the sea's -1.6 C without ice, and one it
    does not resolve, whose skin is the air's.  ``frozen`` is what the
    analysis says; None is a day without one.
    """
    asked, sampled = [], []
    ice = np.array([[0.0, 1.0, 0.0, 0.0, 0.0]], np.float32)
    skin = np.array([[277.0, 262.0, 248.0, 271.5, 247.0]], np.float32)
    observed = lake_ice.ObservedLakeIce(
        lake_ice.load_lake_ice_sources()[0], Path("ims2026354.asc.gz"), "0" * 64, datetime(2026, 12, 20), "")

    def acquire(valid_time):
        asked.append(valid_time)
        return (None, ["https://x/y: no route to host"]) if frozen is None else (observed, [])

    def decide(observation, lat, lon, mask, *, dx_m):
        sampled.append(np.array(mask))
        said = np.asarray(frozen, dtype=bool) & mask
        return lake_ice.LakeIceDecision(said, {
            "provider": "ims-1km", "file": "ims2026354.asc.gz", "analysis_valid_time": "2026-12-20T00:00:00",
            "lake_cells": int(mask.sum()), "frozen_cells": int(said.sum())})

    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", acquire)
    monkeypatch.setattr(lake_ice, "decide_lake_ice", decide)
    provider = lake_ice.resolve_lake_ice_provider(
        lake_ice.start_choice("auto", source_id="noaa-hrrr-alaska-pressure-grib2-native"),
        datetime(2026, 12, 20, 12), where="a test start")

    def freeze(ice=ice, skin=skin, t2=247.0):
        return provider.freeze(
            {"SEAICE": ice, "SKINTEMP": skin, "T2": np.full((1, 5), t2, np.float32)}, skin, lat=np.full((1, 5), 71.0), lon=np.full((1, 5), -157.0),
            lake_mask=np.ones((1, 5), bool), dx_m=3000.0, where="domain 1", skin_name="SKINTEMP",
            skin_from_air=np.array([[False] * 4 + [True]]))

    return freeze, ice, skin, asked, sampled


def test_a_small_lake_hrrr_holds_frozen_without_ice_starts_frozen(monkeypatch, capsys):
    """THE BREAKAGE: 197 of 290 lake cells near Utqiagvik began as open water at 0 C under -26 C air
    (Alaska HRRR of 2026-12-20 12Z), because a source with ice of its own was never asked about."""
    freeze, ice, skin, asked, sampled = _own_case(monkeypatch, frozen=[[True] * 5])
    fields, capped, receipt = freeze()
    # The analysis would freeze the first lake too, but HRRR has it open at 4 C: HRRR's word stands.
    assert fields["SEAICE"].tolist() == [[0.0, 1.0, 1.0, 1.0, 1.0]]
    # Ice put on water HRRR has at -1.6 C is as cold as the air; the others keep HRRR's skin.
    assert capped.tolist() == fields["SKINTEMP"].tolist() == [[277.0, 262.0, 248.0, 247.0, 247.0]]
    assert sampled[0].tolist() == [[False, False, True, True, True]] and len(asked) == 1
    assert (receipt["cold_without_ice"], receipt["cells_newly_frozen"]) == (3, 3)
    said = capsys.readouterr().err
    assert "3 of 5 lake cell(s) on domain 1 below freezing without ice" in said and "froze 3 of them" in said and len(said.splitlines()) == 1


def test_a_cold_lake_the_analysis_sees_open_stays_open(monkeypatch):
    """And is open water: at HRRR's skin real.exe's seaice_threshold gave it a land mask and an ice column."""
    freeze, ice, *_ = _own_case(monkeypatch, frozen=[[False] * 5])
    fields, capped, _ = freeze()
    assert fields["SEAICE"].tolist() == ice.tolist()
    assert capped.tolist() == [[277.0, 262.0, 273.15, 273.15, 273.15]]


@pytest.mark.parametrize("skins, t2", [
    ([277.0, 278.5, 276.1, 275.0, 274.2], 262.0),    # the Great Lakes in December
    ([273.15, 273.2, 273.5, 273.16, 274.0], 250.0),  # at the freezing point
    ([301.0, 299.0, 303.0, 295.0, 290.0], 300.0),    # summer
    # Utqiagvik, 14 July 2026: 80 lakes HRRR has at the sea's -1.6 C, the analysis still iced, air of 6 C.
    ([271.55, 271.6, 272.0, 273.0, 272.9], 279.0),
])
def test_an_open_lake_is_never_asked_about(monkeypatch, capsys, skins, t2):
    freeze, ice, _, asked, _ = _own_case(monkeypatch, frozen=[[True] * 5])
    fields, _, receipt = freeze(ice=np.zeros((1, 5), np.float32), skin=np.array([skins], np.float32), t2=t2)
    assert fields["SEAICE"].max() == 0.0 and receipt["cold_without_ice"] == 0
    assert asked == [] and capsys.readouterr().err == ""


def test_without_the_days_analysis_hrrrs_own_skin_decides_and_one_line_says_so(monkeypatch, capsys):
    freeze, *_ = _own_case(monkeypatch, frozen=None)
    fields, skin, receipt = freeze()
    assert skin.tolist() == [[277.0, 262.0, 248.0, 273.15, 273.15]]
    # HRRR's own frozen skin is ice; its -1.6 C water and the lake it does not resolve stay open.
    assert fields["SEAICE"].tolist() == [[0.0, 1.0, 1.0, 0.0, 0.0]]
    assert receipt["fallback"] and receipt["frozen_cells"] == 1
    said = capsys.readouterr().err
    assert len(said.splitlines()) == 1 and said.startswith("warning: lake ice: the source holds 3 of 5")
    assert "no route to host" in said and "1 start frozen" in said and "2 start as open water" in said


def test_a_start_before_the_first_analysis_asks_for_no_file(tmp_path):
    observation, attempts = lake_ice.acquire_observed_lake_ice(
        datetime(2011, 1, 15), cache_root=tmp_path,
        opener=lambda *a, **k: pytest.fail("a file that was never posted was asked for"))
    assert observation is None and all("begins on 2014-12-02" in line for line in attempts)


def test_the_decision_receipt_carries_no_wall_time(monkeypatch, tmp_path):
    """The receipt is bound into the prepared cache's source identity.

    THE BREAKAGE (the recorded run, 2026-10-26): it carried the
    sampling wall time, so two preparations of the same inputs differed
    (0.082 vs 0.08 s) and a checkpoint resume's forcing continuation
    refused with "continuation changes its immutable prepared head cache".
    """
    source = lake_ice.load_lake_ice_sources()[0]
    observation = lake_ice.ObservedLakeIce(
        source=source, path=tmp_path / "ims.asc.gz", sha256="0" * 64,
        valid_time=datetime(2026, 10, 25), url="https://example.invalid/ims")
    monkeypatch.setattr(lake_ice, "sample_ims_codes", lambda path, lat, lon, *, radius: (
        _counts(*[[0, 0, 0, 0, 0]] * len(lat)), np.zeros(len(lat), dtype=np.uint8),
        {"backend": "test"}))
    lat, lon = np.full((2, 3), 35.0), np.full((2, 3), -97.0)
    mask = np.array([[True, False, True], [False, True, False]])
    one = lake_ice.decide_lake_ice(observation, lat, lon, mask, dx_m=3000.0).receipt
    two = lake_ice.decide_lake_ice(observation, lat, lon, mask, dx_m=3000.0).receipt
    assert "seconds" not in one
    assert one == two


def test_the_rule_answers_a_caller_that_writes_its_own_start(monkeypatch, capsys):
    """woof hex asks ``decide_cold`` on a list of cells and writes its own init: the same lakes as WOOF-ArWen's start, and a
    line that names no switch of WOOF-ArWen's."""
    freeze, ice, skin, asked, _ = _own_case(monkeypatch, frozen=[[1, 1, 1, 1, 1]])
    ours, _, _ = freeze()
    monkeypatch.setattr(lake_ice, "decide_lake_ice", lambda observation, lat, lon, mask, *, dx_m: lake_ice.LakeIceDecision(
        np.array(mask), {"provider": "ims-1km", "file": "x", "analysis_valid_time": "y", "frozen_cells": int(mask.sum())}))
    capsys.readouterr()
    cold, frozen, receipt = lake_ice.resolve_lake_ice_provider(lake_ice.OWN_ICE, datetime(2026, 12, 20, 12), where="x").decide_cold(
        ice[0], skin[0], np.full(5, 247.0), lat=np.full(5, 71.0), lon=np.full(5, -157.0), lake_mask=np.ones(5, bool), dx_m=3000.0,
        skin_from_air=np.array([False] * 4 + [True]))
    assert cold.tolist() == frozen.tolist() == [False, False, True, True, True]
    assert ((ours["SEAICE"][0] > 0) == (frozen | (ice[0] > 0))).all() and capsys.readouterr().err == ""
    lake_ice.announce_cold(receipt, where="this start", keep="")
    assert capsys.readouterr().err.rstrip().endswith("Every other lake keeps the source's ice.")


def test_every_file_made_from_hrrr_or_rrfs_carries_the_lakes_own_skin():
    """THE BREAKAGE THIS PREVENTS (HRRR, 10 Dec 2025 14Z, Lake Superior): hex read a lake's skin as a mean with the frozen
    ground round it, and 58 lake cells HRRR has above freezing began as ice."""
    import json

    contract = json.loads((Path(lake_ice.__file__).parents[1] / "authorities" / "wps-intermediate-fields.v1.json").read_text("utf-8"))
    row, = (b for b in contract["bindings"] if b["wps"] == "LAKESKIN")
    assert (row["field"], row["units"], row["axis"], row["nearest"]) == ("skin_temperature", "K", "surface", True)
    assert set(row["compositions"]) == {name for name, source in contract["map_sources"].items() if source == "NCEP HRRR Model"}
