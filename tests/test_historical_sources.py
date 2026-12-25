"""Historical driving sources and the archive-outage message.

What these hold:

* An analysis series (NAM 218) is one route row: each lead of the window is
  the analysis VALID that many hours after the start, named by its valid
  time, so a window that crosses midnight names the next day's files.
* A host that answers 404 for a cycle whose posting window ended long ago
  is reported as MISSING from that archive, with the status and the URL,
  not as "has not posted by <a time years gone>".
* A host that answers 503 is reported as an OUTAGE, with the status.
* Both list the other doors that hold that date, read from the tables.
* A live cycle that is simply late still says "has not posted by".
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from woof import fetch_as_posted
from woof import fetch_endpoints
from woof import fetch_routes
from woof import source_adapters
from woof import source_authorities
from woof import source_readiness as readiness

KY = datetime(2012, 3, 2, 12)


def _keys(source, cycle, hours, cadence):
    plan = fetch_routes.resolve_request(source, cycle=cycle, hours=hours,
                                        cadence=cadence)
    return [obj.key for obj in plan.objects]


def test_nam218_window_is_named_by_valid_time():
    assert _keys("nam218", KY, 6, 6) == [
        "2012/20120302.nam.t12z.awphys00.grb2.tm00",
        "2012/20120302.nam.t18z.awphys00.grb2.tm00",
    ]


def test_nam218_window_crosses_midnight_into_the_next_days_files():
    assert _keys("nam218", datetime(2012, 3, 2, 18), 12, 6) == [
        "2012/20120302.nam.t18z.awphys00.grb2.tm00",
        "2012/20120303.nam.t00z.awphys00.grb2.tm00",
        "2012/20120303.nam.t06z.awphys00.grb2.tm00",
    ]


def test_nam218_reads_ncar_first_and_ncei_under_its_own_names_where_it_holds_grib2():
    """NCEI's objects were read on 2026-12-15: GRIB1 (.grb, about 120 MB) before
    2017-03-21, then NCAR's own GRIB2 files under two folders and names.
    Breakage it prevents: the second door named .grb2 files that never existed
    for 2012, at an address NCEI has since retired."""

    ncei = "https://www.ncei.noaa.gov/oa/prod-model/north-american-mesoscale-model/access/"
    cases = {
        KY: (["gdex"], "2012/20120302.nam.t12z.awphys00.grb2.tm00", None),
        datetime(2018, 5, 1, 12): (["gdex", "ncei"], "2018/20180501.nam.t12z.awphys00.tm00.grib2",
                                   ncei + "historical/analysis/201805/20180501/namanl_218_20180501_1200_000.grb2"),
        datetime(2021, 12, 10, 18): (["gdex", "ncei-2020"], "2021/20211210.nam.t18z.awphys00.tm00.grib2",
                                     ncei + "analysis/202112/20211210/nam_218_20211210_1800_000.grb2"),
    }
    for cycle, (names, key, second) in cases.items():
        ladder = fetch_endpoints.serving_ladder("nam218", cycle=cycle)
        assert [endpoint.name for endpoint in ladder] == names, cycle
        assert ladder[0].url(key) == "https://osdf-director.osg-htc.org/ncar/rda/d609000/" + key
        if second is not None:
            assert ladder[1].url(key) == second


def test_nam218_after_the_archive_renamed_its_files_is_fetched_under_the_new_name():
    """3.0.11 to 3.0.15 refused every cycle from 2017-03-21 12Z."""

    assert _keys("nam218", datetime(2021, 12, 10, 18), 12, 6) == [
        "2021/20211210.nam.t18z.awphys00.tm00.grib2",
        "2021/20211211.nam.t00z.awphys00.tm00.grib2",
        "2021/20211211.nam.t06z.awphys00.tm00.grib2",
    ]


def test_a_window_across_the_model_change_is_refused_before_a_download():
    """The 2017-03-21 12Z analysis has another model terrain (up to 146 m from
    the 06Z one's), and two other analyses move a few points by centimetres.
    Breakage it prevents: the files were downloaded, and the preparation then
    stopped on "terrain supplement changes across supplied valid times"."""

    for start, hours, at in ((datetime(2017, 3, 21, 6), 6, "2017-03-21T12"),
                             (datetime(2017, 3, 21, 0), 18, "2017-03-21T12"),
                             (datetime(2013, 7, 25, 0), 12, "2013-07-25T12"),
                             (datetime(2019, 8, 21, 6), 12, "2019-08-21T12")):
        with pytest.raises(ValueError, match=f"crosses {at}, and the model terrain changes.*Start at {at}"):
            _keys("nam218", start, hours, 6)
    # Each side of it is a plain window.
    assert _keys("nam218", datetime(2017, 3, 21, 0), 6, 6) == [
        "2017/20170321.nam.t00z.awphys00.grb2.tm00",
        "2017/20170321.nam.t06z.awphys00.grb2.tm00",
    ]
    assert _keys("nam218", datetime(2017, 3, 21, 12), 12, 6) == [
        "2017/20170321.nam.t12z.awphys00.tm00.grib2",
        "2017/20170321.nam.t18z.awphys00.tm00.grib2",
        "2017/20170322.nam.t00z.awphys00.tm00.grib2",
    ]


def test_the_date_chooser_offers_a_closed_archive_s_dates():
    """Breakage it prevents: the chooser asked an archive that has ended about
    today, found no cycle, and refused every date of it: the two GEFS v11
    archives, and NAM 218 once its row had an end."""

    from woof.source_availability import availability, validate_cycle

    now = datetime(2026, 12, 15, 15)
    for source, hours, last, held, refused in (
            ("nam218", 12, "2026-11-02T18", ("2012-03-02T12", "2017-03-21T12", "2021-12-10T18"), "2017-03-21T06"),
            ("gefs-v11", 24, "2020-09-23T06", ("2019-02-01T00",), "2020-09-24T00"),
            ("gefs-v11-flat", 24, "2018-07-26T18", ("2017-05-01T12",), "2018-08-01T00")):
        document = availability(source, hours, now=now)
        assert document["cycle_hours"] == [0, 6, 12, 18], source
        assert document["latest_candidate"] == last, source
        for cycle in (*held, last):
            assert validate_cycle(document, cycle)[0] == cycle
        with pytest.raises(ValueError):
            validate_cycle(document, refused)


def test_nam218_ends_with_nam_s_last_run_and_says_so():
    assert _keys("nam218", datetime(2026, 11, 3, 0), 6, 6)[-1] == (
        "2026/20261103.nam.t06z.awphys00.tm00.grib2")
    for cycle, hours in ((datetime(2026, 11, 3, 12), 6), (datetime(2026, 11, 3, 0), 12)):
        with pytest.raises(ValueError, match="ended before 2026-11-03T12 UTC"):
            _keys("nam218", cycle, hours, 6)
    from woof.source_cycles import cycle_grid_for
    assert cycle_grid_for("nam218").record_end == datetime(2026, 11, 3, 6)


def test_the_nam218_profile_finds_every_field_once_in_a_renamed_file():
    """The Rust inventory of the real 2021-12-10 18Z analysis (446 fields,
    complex packing), one row per field: the profile's grid is the file's and
    every selector names exactly one record (one per level on the ladder)."""

    import csv
    import gzip
    import io
    import json

    raw = gzip.decompress((Path(__file__).parent / "data" / "nam218_20211210_t18z_inventory.tsv.gz").read_bytes())
    rows = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
    assert len(rows) == 446
    mapping = json.loads(source_authorities.packaged_authorities(
        "nam218-analysis-grib2-v1")["mapping"].read_text())
    grid = mapping["grid"]["parameters"]
    for row in rows:
        assert row["gdt"] == "30" and int(row["resolution_flags"], 16) & 0x08
        for column, name in (("nx", "nx"), ("ny", "ny"), ("lat1", "lat1"), ("lon1", "lon1"),
                             ("dx", "dx_m"), ("dy", "dy_m"), ("lov", "lov"), ("latin1", "latin1")):
            assert float(row[column]) == float(grid[name]), column

    def found(selector):
        return [row for row in rows if all(
            float(row[key]) == float(value) for key, value in selector.items() if key != "format")]

    levels = sorted(mapping["coordinates"]["vertical"]["levels"])
    for name, field in mapping["fields"].items():
        for selector in field["selectors"]:
            hits = found(selector)
            if "vertical" in field["source_axes"]:
                assert sorted(float(row["level_value"]) for row in hits) == levels, name
            else:
                assert len(hits) == 1, (name, selector)


def test_nam218_is_a_runnable_mapped_source_with_pinned_documents():
    adapter = source_adapters.get_source_adapter("nam218")
    assert adapter.runnable and adapter.runner == "mapped_composition_v1"
    assert adapter.record_kind == "reanalysis"
    assert source_adapters.get_source_adapter("namanl") is adapter
    profile = source_authorities.packaged_profile(adapter.packaged_profile)
    assert profile["data_role"] == "nam218_in_band_surface"
    # The byte pins hold: a changed document is refused by name.
    for doc in ("mapping", "composition", "provenance"):
        path = (source_authorities.Path(source_authorities.__file__).parent
                / "authorities" / profile["files"][doc])
        import hashlib
        assert hashlib.sha256(path.read_bytes()).hexdigest() == profile["sha256"][doc]


def test_valid_time_tokens_are_table_tokens():
    assert {"VYYYY", "VYYYYMMDD", "VHH"} <= fetch_routes.PATH_TOKENS


def test_alternatives_for_a_2012_cycle_skip_the_failed_host():
    others = fetch_endpoints.alternatives_for(
        "gfs", KY, exclude_host="www.ncei.noaa.gov")
    assert "--source era5 --era5-provider arco" in others
    assert "--source nam218 --transport gdex" in others
    assert not any("ncei" in text for text in others)


# ----------------------------------------------------------------------
# The stop message, driven through the poster's own _stop


class _Window:
    source = "gfs"
    member = None
    cycle = KY
    transport = "ncei-0p5"
    start_lead = 0


def _poster(now):
    poster = fetch_as_posted.PostingLoop.__new__(fetch_as_posted.PostingLoop)
    poster.window = _Window()
    poster.budget = 120.0
    poster.wait_timeout_minutes = None
    poster._rows = {0: {"expected_at": None, "late_at": None, "state": "asked"}}
    poster._lock = fetch_as_posted.threading.RLock()
    poster._watch_stop = fetch_as_posted.threading.Event()
    poster.now = lambda: now
    poster.document = {"cycle": "2012-03-02T12"}
    return poster


def _need(late):
    return readiness.Need(role="start", source="gfs", lead=0, expected_at=late - timedelta(hours=2),
                          late_at=late)


def _stop(tmp_path, now, late, status, answer):
    url = ("https://www.ncei.noaa.gov/oa/prod-model/global-forecast-system/"
           "access/grid-004-0.5-degree/forecast/201203/20120302/"
           "gfs_4_20120302_1200_000.grb2")
    fetch_endpoints._note_answer(url, status)
    poster = _poster(now)
    poster.folder = tmp_path
    poster._mark = lambda *a, **k: None
    with pytest.raises(fetch_as_posted.SourceBehind) as caught:
        poster._stop(0, answer, need=_need(late), url=url)
    return caught.value


def test_a_404_for_a_cycle_years_old_is_missing_not_late(tmp_path):
    late = datetime(2012, 3, 2, 17, 30)
    stop = _stop(tmp_path, datetime(2026, 12, 3, 7, 0), late, 404,
                 readiness.NOT_POSTED)
    said = str(stop)
    assert "has not posted" not in said
    assert "is not in this archive" in said and "HTTP 404" in said
    assert "--source era5 --era5-provider arco" in said
    assert stop.record["cause"] == "missing"
    assert stop.record["code"] == "source_behind"
    assert stop.record["http_status"] == 404


def test_a_503_is_an_outage_with_its_status(tmp_path):
    late = datetime(2012, 3, 2, 17, 30)
    stop = _stop(tmp_path, datetime(2026, 12, 3, 7, 0), late, 503,
                 readiness.NOT_HEARD)
    said = str(stop)
    assert "HTTP 503" in said and "down or overloaded" in said
    assert "has not posted" not in said
    assert stop.record["cause"] == "outage"


def test_a_live_cycle_that_is_late_still_says_late(tmp_path):
    late = datetime(2026, 12, 3, 6, 0)
    stop = _stop(tmp_path, datetime(2026, 12, 3, 7, 0), late, 404,
                 readiness.NOT_POSTED)
    assert "has not posted by" in str(stop)
    assert stop.record["cause"] == "late"


# ----------------------------------------------------------------------
# NARR: one tar per day, each valid time read from its member


def test_narr_window_reads_one_day_archive_and_one_fixed_file():
    plan = fetch_routes.resolve_request("narr", cycle=KY, hours=3)
    assert plan.leads == (0, 3)
    assert [obj.key for obj in plan.objects] == [
        "NARRraw/201203/merged_AWIP32.20120302.tar", "FIXED/rr-fixed.grb"]
    assert [(step.lead, step.name, [p.member for p in step.parts])
            for step in plan.compose] == [
        (0, "composed/narr_2012030212.grb", ["merged_AWIP32.2012030212"]),
        (3, "composed/narr_2012030215.grb", ["merged_AWIP32.2012030215"])]
    assert [str(p) for p in plan.supplement_files] == ["rr-fixed.grb"]


def test_narr_window_across_midnight_reads_both_days():
    plan = fetch_routes.resolve_request("narr", cycle=datetime(2012, 3, 2, 21), hours=6)
    assert [obj.key for obj in plan.objects if obj.role == "day"] == [
        "NARRraw/201203/merged_AWIP32.20120302.tar",
        "NARRraw/201203/merged_AWIP32.20120303.tar"]
    assert [step.parts[0].member for step in plan.compose] == [
        "merged_AWIP32.2012030221", "merged_AWIP32.2012030300",
        "merged_AWIP32.2012030303"]


def test_a_member_part_is_read_from_the_archive_in_place(tmp_path):
    import io
    import tarfile
    day = tmp_path / "merged_AWIP32.20120302.tar"
    with tarfile.open(day, "w") as archive:
        for hour, body in (("12", b"GRIB-twelve-7777"), ("15", b"GRIB-fifteen-7777")):
            info = tarfile.TarInfo(f"merged_AWIP32.20120302{hour}")
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    part = fetch_routes.ComposePart(role="day", relpath=day.name,
                                    member="merged_AWIP32.2012030215")
    assert fetch_routes._part_bytes(tmp_path, part) == b"GRIB-fifteen-7777"
    missing = fetch_routes.ComposePart(role="day", relpath=day.name,
                                       member="merged_AWIP32.2012030218")
    with pytest.raises(ValueError, match="holds no member"):
        fetch_routes._part_bytes(tmp_path, missing)


def test_narr_configs_carry_its_100_hpa_top():
    from woof.domain_wizard import emitted_model_top_pa
    assert emitted_model_top_pa("narr") == 10000.0
    assert emitted_model_top_pa("nam218") == 5000.0


def test_a_lambert_grib1_mapping_passes_the_python_contract():
    from woof import mapped_source
    import json
    mapping = json.loads((source_authorities.Path(source_authorities.__file__).parent
                          / "authorities" / "rw-wps-narr-221-grib1.mapping.json").read_text())
    declared = mapped_source._validate_grid_declaration(mapping["grid"], "grib1")
    assert declared["family"] == "lambert_conformal"
    assert declared["wind_basis"] == "earth_relative"


def test_narr_builds_no_start_and_says_why():
    """NARR's terrain and surface pressure disagree in hills: refused by name.

    The download stays (the route resolves), the plan and the preparation
    refuse with the measured reason and the doors that work for 2012.
    """
    from woof import domain_wizard, source_adapters
    adapter = source_adapters.get_source_adapter("narr")
    assert not adapter.runnable
    assert "61.7 m RMS" in adapter.composition_requirement
    assert fetch_routes.resolve_request("narr", cycle=KY, hours=3)
    with pytest.raises(ValueError, match="NARR starts are refused") as raised:
        domain_wizard.resolve_source("narr")
    assert "--source nam218" in str(raised.value)
