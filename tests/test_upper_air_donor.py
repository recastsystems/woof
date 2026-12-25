"""The declared upper-air donor above a source that tops out low (ECCC's HRDPS at 50 hPa).

The breakage: the RRFS producer's case 7 (hrrrv5, lapse-rate mode) refused
every HRDPS start, "temperature extrapolation above the first-guess column
top is not implemented for the lapse-rate mode", because the RRFS v2 L60 grid
tops at 25.9 km and HRDPS's column stops at 50 hPa.  The composition now
declares GFS above it; these tests hold the plan, the WPS record append and
the blend that leaves no seam at the source's top.
"""

from __future__ import annotations

import json
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HRDPS_PA = [101500, 100000, 98500, 97000, 95000, 92500, 90000, 87500, 85000, 80000, 75000, 70000,
            65000, 60000, 55000, 50000, 45000, 40000, 35000, 30000, 27500, 25000, 22500, 20000,
            17500, 15000, 10000, 5000]


def _donor(name="rw-wps-gem-hrdps-grib2"):
    from woof.ingest.upper_air_donor import validate_upper_air_donor

    composition = json.loads((ROOT / "woof" / "authorities" / f"{name}.composition.json")
                             .read_text(encoding="utf-8"))
    return validate_upper_air_donor(composition["upper_air_donor"])


def test_hrdps_gets_gfs_above_its_50_hpa_top_and_its_top_level_blended():
    from woof.ingest.upper_air_donor import plan_levels

    plan = plan_levels(HRDPS_PA, _donor())
    assert plan["source_top_pa"] == 5000.0
    assert plan["append_pa"][0] == 4000.0 and plan["append_pa"][-1] == 100.0
    assert len(plan["append_pa"]) == 10
    # 100 hPa (the blend bottom) is the source's own; 50 hPa (its top) is the donor's.
    assert plan["blend"] == [(5000.0, 1.0)]


def test_a_source_that_already_reaches_the_donor_levels_gets_nothing():
    from woof.ingest.upper_air_donor import plan_levels

    plan = plan_levels(HRDPS_PA + [3000, 2000, 1000, 700, 500, 300, 100], _donor())
    assert plan["append_pa"] == [] and plan["blend"] == []


def test_the_packaged_hrdps_composition_validates_with_its_donor():
    from woof.mapped_composition import load_composition

    authorities = ROOT / "woof" / "authorities"
    contract = load_composition(authorities / "rw-wps-gem-hrdps-grib2.composition.json",
                                authorities / "rw-wps-gem-hrdps-grib2.mapping.json")
    assert contract["upper_air_donor"]["source_id"] == "gfs"


def test_an_undeclared_key_is_refused():
    from woof.ingest.upper_air_donor import validate_upper_air_donor

    raw = json.loads((ROOT / "woof" / "authorities" / "rw-wps-gem-hrdps-grib2.composition.json")
                     .read_text(encoding="utf-8"))["upper_air_donor"]
    with pytest.raises(ValueError, match="unknown key"):
        validate_upper_air_donor({**raw, "levels": [100]})


def _group(field, level, data, *, nx, ny):
    def record(body):
        return struct.pack(">i", len(body)) + body + struct.pack(">i", len(body))
    header = bytearray(156)
    header[0:24] = b"2026-10-07_18:00:00".ljust(24)
    header[28:60] = b"gem-hrdps".ljust(32)
    header[60:69] = field.ljust(9).encode()
    header[69:94] = b"K".ljust(25)
    header[94:140] = field.ljust(46).encode()
    header[140:144] = struct.pack(">f", float(level))
    header[144:156] = struct.pack(">iii", nx, ny, 0)
    projection = b"SWCORNER" + struct.pack(">fffff", 45.0, -76.0, 0.5, 0.5, 6371.229)
    return b"".join(record(body) for body in (
        struct.pack(">i", 5), bytes(header), projection, struct.pack(">i", 1),
        np.asarray(data, dtype=">f4").tobytes()))


def test_the_box_gains_the_donor_column_and_its_top_meets_the_donor(tmp_path, monkeypatch):
    from woof.ingest import upper_air_donor
    from woof.ingest.upper_air_donor import _groups, append_upper_air_to_wps

    nx, ny = 3, 2
    path = tmp_path / "MET_2026-10-07_18"
    blob = b""
    for level in (10000, 5000):
        blob += _group("TT", level, np.full((ny, nx), 215.0), nx=nx, ny=ny)
        blob += _group("UU", level, np.full((ny, nx), 10.0), nx=nx, ny=ny)
        blob += _group("PRES", level, np.full((ny, nx), float(level)), nx=nx, ny=ny)
    blob += _group("TT", 200100, np.full((ny, nx), 290.0), nx=nx, ny=ny)
    path.write_bytes(blob)
    donor = _donor()
    calls = {}

    def fake_fetch(donor_, cycle, lead, root, records):
        calls["records"] = records
        calls["cycle"] = (cycle, lead)
        return tmp_path / "donor.grib2", {"url": "test"}

    def fake_decode(donor_, grib, wanted):
        planes = {name: {level: np.full((181, 360), 200.0 + level / 1000.0) for level in levels}
                  for name, levels in wanted.items()}
        return planes, np.linspace(90.0, -90.0, 181), np.arange(0.0, 360.0, 1.0)

    (tmp_path / "donor.grib2").write_bytes(b"GRIB7777")
    monkeypatch.setattr(upper_air_donor, "_fetch", fake_fetch)
    monkeypatch.setattr(upper_air_donor, "_decode", fake_decode)
    receipt = append_upper_air_to_wps(path, donor, valid_time=datetime(2026, 10, 7, 18))
    assert receipt["appended_levels"] == 10
    assert receipt["fields"] == ["TT", "UU", "PRES"]
    assert calls["cycle"] == (datetime(2026, 10, 7, 18), 0)
    # TT and UU at 50 hPa (the blend) and 40-1 hPa; PRES is the level itself, never fetched.
    assert {name for name, _ in calls["records"]} == {"TMP", "UGRD"}
    assert ("TMP", "50 mb") in calls["records"] and ("TMP", "1 mb") in calls["records"]
    groups = {(field, level): np.frombuffer(body[4], ">f4").reshape(ny, nx)
              for field, level, body in _groups(path.read_bytes())}
    assert groups[("TT", 10000.0)][0, 0] == pytest.approx(215.0)       # below the blend: the source's own
    assert groups[("TT", 5000.0)][0, 0] == pytest.approx(205.0)        # its top: the donor's
    assert groups[("TT", 100.0)][0, 0] == pytest.approx(200.1, abs=1e-4)
    assert groups[("PRES", 1000.0)][1, 2] == 1000.0
    assert groups[("TT", 200100.0)][0, 0] == 290.0
    assert len([key for key in groups if key[0] == "UU"]) == 12


def test_a_constant_field_fills_the_donor_levels_without_a_record(tmp_path, monkeypatch):
    """Breakage it prevents: a source that carries condensate at its top (RAP's
    wrfprs) was refused the donor's column, because GFS publishes none up there."""

    from woof.ingest import upper_air_donor
    from woof.ingest.upper_air_donor import (_groups, append_upper_air_to_wps,
                                              validate_upper_air_donor)

    donor = _donor()
    donor["fields"]["QC"] = {"constant": 0.0}
    donor = validate_upper_air_donor(donor)
    for bad in ({"constant": "0"}, {"constant": True}, {"constant": 0.0, "index": "CLMR"}):
        with pytest.raises(ValueError, match="a constant field is"):
            validate_upper_air_donor({**donor, "fields": {**donor["fields"], "QC": bad}})

    nx, ny = 3, 2
    path = tmp_path / "MET_2024-05-21_18"
    blob = b""
    for level in (10000, 5000):
        blob += _group("TT", level, np.full((ny, nx), 215.0), nx=nx, ny=ny)
        blob += _group("QC", level, np.full((ny, nx), 2.0e-6), nx=nx, ny=ny)
    path.write_bytes(blob)
    asked = []

    def fake_fetch(donor_, cycle, lead, root, records):
        asked.extend(records)
        return tmp_path / "donor.grib2", {"url": "test"}

    def fake_decode(donor_, grib, wanted):
        return ({name: {level: np.full((181, 360), 205.0) for level in levels} for name, levels in wanted.items()},
                np.linspace(90.0, -90.0, 181), np.arange(0.0, 360.0, 1.0))

    (tmp_path / "donor.grib2").write_bytes(b"GRIB7777")
    monkeypatch.setattr(upper_air_donor, "_fetch", fake_fetch)
    monkeypatch.setattr(upper_air_donor, "_decode", fake_decode)
    append_upper_air_to_wps(path, donor, valid_time=datetime(2024, 5, 21, 18))
    assert {name for name, _ in asked} == {"TMP"}
    cloud = {level: np.frombuffer(body[4], ">f4").reshape(ny, nx)[0, 0]
             for field, level, body in _groups(path.read_bytes()) if field == "QC"}
    assert cloud[10000.0] == pytest.approx(2.0e-6)   # below the blend: the source's own
    assert cloud[5000.0] == cloud[100.0] == 0.0      # its top and above: the constant
    assert len(cloud) == 12


@pytest.mark.parametrize("name", ["rw-wps-hrrr-ak-prs-grib2", "rw-wps-nam218-analysis-grib2", "rw-wps-nam218-forecast-grib2"])
def test_the_alaska_hrrr_and_the_nam_get_gfs_above_their_50_hpa_top(name):
    """Breakage it prevents: hrrrv5 (woof hex) could not start from either, because their columns end at 50 hPa."""

    from woof.ingest.upper_air_donor import plan_levels

    donor = _donor(name)
    levels = json.loads((ROOT / "woof" / "authorities" / f"{name}.mapping.json").read_text(encoding="utf-8"))
    levels = levels["coordinates"]["vertical"]["levels"]
    plan = plan_levels(levels, donor)
    assert plan["append_pa"] == [4000, 3000, 2000, 1500, 1000, 700, 500, 300, 200, 100]
    # GFS publishes no 75 hPa level: the source keeps its own there and meets GFS at 50 hPa.
    assert 7500 in levels and plan["blend"] == [(5000.0, 1.0)]
    # Both publish cloud and precipitation up to their top; the air above has none.
    assert all(donor["fields"][field] == {"constant": 0.0} for field in ("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP"))


def test_a_start_older_than_the_donors_archive_keeps_its_own_column(tmp_path, monkeypatch):
    """Breakage it prevents: the Alaska HRRR's archive begins in July 2018 and GFS's on this road in March 2021; the
    starts in between, which need no air above 50 hPa, would have been refused with the donor."""

    from woof.ingest import upper_air_donor
    from woof.ingest.upper_air_donor import append_upper_air_to_wps, validate_upper_air_donor

    path = tmp_path / "MET_2020-07-11_21"
    path.write_bytes(b"".join(_group("TT", level, np.full((2, 3), 215.0), nx=3, ny=2) for level in (7500, 5000)))
    before = path.read_bytes()
    monkeypatch.setattr(upper_air_donor, "_fetch", lambda *a, **k: pytest.fail("a donor before its archive was asked for"))
    alaska = _donor("rw-wps-hrrr-ak-prs-grib2")
    receipt = append_upper_air_to_wps(path, alaska, valid_time=datetime(2020, 7, 11, 21), primary_cycle=datetime(2020, 7, 11, 18))
    assert receipt["appended_levels"] == 0 and "begins 2021-03-22" in receipt["note"]
    assert path.read_bytes() == before
    # A source that does not ask for this is refused there, as before.
    with pytest.raises(ValueError, match="predates its archive"):
        append_upper_air_to_wps(path, _donor(), valid_time=datetime(2020, 7, 11, 21))
    with pytest.raises(ValueError, match="before_archive"):
        validate_upper_air_donor({**alaska, "before_archive": "refuse"})


def test_a_gfs_that_cannot_be_read_is_one_sentence_and_leaves_the_file(tmp_path, monkeypatch):
    """Breakage it prevents: both cycles out of reach ended the export in a RuntimeError traceback, and woof hex, which
    shows the command's own sentence, showed woof's version line as the reason. A ValueError is printed as a sentence."""
    from woof.ingest import upper_air_donor
    from woof.ingest.upper_air_donor import append_upper_air_to_wps

    path = tmp_path / "MET_2026-04-01_12"
    path.write_bytes(b"".join(_group("TT", level, np.full((2, 3), 215.0), nx=3, ny=2) for level in (7500, 5000)))
    before = path.read_bytes()

    def refused(donor, cycle, lead, *rest):
        raise OSError("connection refused")

    monkeypatch.setattr(upper_air_donor, "_fetch", refused)
    with pytest.raises(ValueError) as said:
        append_upper_air_to_wps(path, _donor("rw-wps-nam218-analysis-grib2"), valid_time=datetime(2026, 4, 1, 12),
                                primary_cycle=datetime(2026, 4, 1, 12))
    words = str(said.value)
    assert "ends at 50 hPa" in words and "GFS's air above it could not be read for 2026-04-01 12Z" in words
    assert "2026-04-01 12Z f000" in words and "2026-04-01 06Z f006" in words and "start from gfs" in words
    assert path.read_bytes() == before


@pytest.mark.parametrize("height_name", ["GHT", "HGT", "GEOPT"])
@pytest.mark.parametrize("name", ["rw-wps-gem-hrdps-grib2", "rw-wps-hrrr-ak-prs-grib2", "rw-wps-nam218-analysis-grib2",
                                  "rw-wps-nam218-forecast-grib2"])
def test_the_heights_go_on_from_the_sources_own_top(tmp_path, monkeypatch, name, height_name):
    """Breakage it prevents: the Alaska HRRR's 50 hPa surface lies 37 m under GFS's (20 December 2026, 12 UTC). With
    GFS's own heights from 50 hPa on, the layer from 75 to 50 hPa was 36 m thicker than its air is warm: the start
    program read the pressure off those heights, so the air above began 0.4 K colder than either model has it. HRDPS and
    woof hex's ICON, IFS and WeatherNext 2 rows (HGT, or GEOPT with a scale) had the same step."""

    from woof.ingest import upper_air_donor
    from woof.ingest.upper_air_donor import _groups, append_upper_air_to_wps

    rd_g, nx, ny = 287.0 / 9.80665, 3, 2
    donor, scale = _donor(name), 9.80665 if height_name == "GEOPT" else 1.0
    donor = {**donor, "fields": {**donor["fields"], height_name: {**donor["fields"]["GHT"], **(
        {"scale": scale} if height_name == "GEOPT" else {})}}}
    levels = [10000, 7500, 5000]
    air = {10000: 221.0, 7500: 223.0, 5000: 224.0}
    height = {10000: 15500.0}
    for low, high in zip(levels, levels[1:]):
        height[high] = height[low] + rd_g * 0.5 * (air[low] + air[high]) * np.log(low / high)
    path = tmp_path / "MET_2026-12-20_12"
    outside = np.zeros((ny, nx), bool)
    outside[0, 0] = True   # a point of the box beyond the source's map: no value there
    path.write_bytes(b"".join(
        _group(field, level, np.where(outside, -1.0e30, factor * table[level]), nx=nx, ny=ny)
        for level in levels for field, table, factor in (("TT", air, 1.0), (height_name, height, scale))))

    def donor_air(level):
        return 226.0 + 2.0 * np.log(5000.0 / level)

    def donor_height(level):   # GFS's own column: 37 m higher at 50 hPa, in balance with its own air
        steps = np.linspace(np.log(5000.0), np.log(level), 200)
        air_ = 226.0 + 2.0 * (np.log(5000.0) - steps)
        return height[5000] + 37.0 - rd_g * float(np.sum(0.5 * (air_[1:] + air_[:-1]) * np.diff(steps)))

    def fake_decode(donor_, grib, wanted):
        table = {"TT": donor_air, height_name: donor_height}
        return ({field: {level: np.full((181, 360), table[field](level)) for level in at} for field, at in wanted.items()},
                np.linspace(90.0, -90.0, 181), np.arange(0.0, 360.0, 1.0))

    (tmp_path / "donor.grib2").write_bytes(b"GRIB7777")
    monkeypatch.setattr(upper_air_donor, "_fetch", lambda *a, **k: (tmp_path / "donor.grib2", {"url": "test"}))
    monkeypatch.setattr(upper_air_donor, "_decode", fake_decode)
    receipt = append_upper_air_to_wps(path, donor, valid_time=datetime(2026, 12, 20, 12))
    held = {(field, level): np.frombuffer(body[4], ">f4").reshape(ny, nx) / (1.0 if field == "TT" else scale)
            for field, level, body in _groups(path.read_bytes())}
    column = sorted((level for field, level in held if field == height_name), reverse=True)
    assert column == [10000, 7500, 5000, 4000, 3000, 2000, 1500, 1000, 700, 500, 300, 200, 100]
    for low, high in zip(column, column[1:]):
        thick = held[(height_name, high)][1, 1] - held[(height_name, low)][1, 1]
        warm = rd_g * 0.5 * (held[("TT", low)][1, 1] + held[("TT", high)][1, 1]) * np.log(low / high)
        assert thick == pytest.approx(warm, abs=1.0), (low, high)   # a metre is 0.1 K of the layer
    if donor["blend"]["bottom_pa"] <= 7500:   # under the blend the source's height is its own to the last figure
        assert held[(height_name, 7500.0)][1, 1] == pytest.approx(height[7500], abs=0.01)
        assert receipt["height_step_m"]["mean"] == pytest.approx(37.0 - rd_g * 0.5 * 2.0 * np.log(1.5), abs=0.05)
    # Above the seam each layer is as thick as GFS's; a point off the source's map takes GFS's height as it is.
    assert held[(height_name, 100.0)][1, 1] - held[(height_name, 5000.0)][1, 1] == pytest.approx(
        donor_height(100.0) - donor_height(5000.0), abs=0.02)
    assert held[(height_name, 5000.0)][0, 0] == pytest.approx(donor_height(5000.0), abs=0.01)
    assert receipt["height_step_m"]["mean"] == pytest.approx(
        donor_height(5000.0) - held[(height_name, 5000.0)][1, 1], abs=0.05)
