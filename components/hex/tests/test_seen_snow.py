"""ERA5's thin snow above 1,500 m is kept only as far as NOAA's snow map sees it (woof.hex.seen_snow)."""
import datetime as dt
import gzip

import numpy as np
import pytest

from woof.hex import init_sources, numerics, seen_snow as S
from woof.hex.wps_intermediate import WpsIntermediateReader
from woof.hex.hrrr_intermediate import LatLonTarget

ROW = {"id": "era5", "decode": {"snow_map": "ims"}}
SMALL = {**S.MAPS["ims"], "cells": 64, "cell_m": 384000.0, "window_cells": 1}


@pytest.fixture(autouse=True)
def _fast(monkeypatch, tmp_path):
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.delenv(S.ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def test_both_era5_rows_ask_for_the_map_and_no_other_source_does():
    rows = init_sources.load_table()["sources"]
    assert {row["id"] for row in rows if (row.get("decode") or {}).get("snow_map")} == {"era5", "era5-cds"}


def test_the_maps_grid():
    """The pole is the corner of the four middle cells; down is 80 W, and the first row is the bottom one."""
    row = S.MAPS["ims"]
    assert [int(v) for v in S.map_cell(row, np.array(90.0), np.array(0.0))] == [3072, 3072]
    j, i = S.map_cell(row, np.array([60.0, 60.0, 31.0]), np.array([-80.0, 10.0, 91.0]))
    assert j[0] < 3072 and abs(i[0] - 3072) <= 1 and abs(j[1] - 3072) <= 1 and i[1] > 3072
    assert 0 <= j[2] < 6144 and j[2] > 3072 and i[2] > 3072         # Lhasa: up and to the right


def test_what_a_point_keeps():
    water = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 80.0, 5.0, 5.0, 0.0])
    height = np.array([4500.0, 4500.0, 4500.0, 4500.0, 900.0, 4500.0, 4500.0, 4500.0, 4500.0])
    land = np.array([True, True, True, True, True, True, False, True, True])
    share = np.array([0.0, 0.25, 0.5, 1.0, 0.0, 0.0, 0.0, np.nan, 0.0])
    assert S.kept(water, height, land, share).tolist() == [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def _map(seen):
    """A small map of land, with snow where ``seen(row, column)`` says."""
    j, i = np.mgrid[0:64, 0:64]
    classes = np.where(seen(j, i), 4, 2)
    return gzip.compress(b"a header line\n" + b"\n".join(bytes(line + 48) for line in classes.astype(np.uint8)) + b"\n")


def _write(path, snow, height=4000.0):
    from test_water_start import _write as write
    box = LatLonTarget(south=30.0, west=86.0, dlat=0.25, dlon=0.25, nx=24, ny=16)
    lat, lon = box.mesh()
    full = lambda value: np.broadcast_to(np.asarray(value, float), lat.shape).copy()
    return write(path, box, {"SNOW": full(snow), "SOILHGT": full(height), "LANDSEA": full(1.0)}), lat, lon


def _snow(met):
    with WpsIntermediateReader(met) as reader:
        return np.asarray(next(reader.iter_fields(include={"SNOW"})).values)


def test_a_first_guess_loses_the_snow_nobody_sees(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(S.MAPS, "ims", SMALL)
    met, _, _ = _write(tmp_path / "MET:2026-11-27_00", 6.0)
    fetch = lambda row, valid: (_map(lambda j, i: np.zeros_like(j, bool)), "https://example.invalid/map")
    record = S.keep_seen_snow(ROW, met, dt.datetime(2026, 11, 27), fetch=fetch)
    assert record["applied"] and record["points_lowered"] == record["points_bare_now"] == record["points_with_thin_snow"] > 0
    assert np.all(_snow(met) == 0) and "NOAA's snow map" in capsys.readouterr().err
    for snow, height, seen in ((6.0, 4000.0, True), (90.0, 4000.0, False), (6.0, 800.0, False)):
        met, _, _ = _write(tmp_path / "MET:2026-11-27_00", snow, height)
        before = met.read_bytes()
        S.keep_seen_snow(ROW, met, dt.datetime(2026, 11, 27), fetch=lambda row, valid: (_map(lambda j, i: np.full(j.shape, seen)), "x"))
        assert met.read_bytes() == before


def test_a_start_goes_on_with_the_sources_snow_when_there_is_no_map(tmp_path, monkeypatch, capsys):
    met, _, _ = _write(tmp_path / "MET:2026-11-27_00", 6.0)
    before = met.read_bytes()

    def none(row, valid):
        raise OSError("the archive does not answer")
    record = S.keep_seen_snow(ROW, met, dt.datetime(2026, 11, 27), fetch=none)
    assert not record["applied"] and "does not answer" in record["reason"] and "stays as it is" in capsys.readouterr().err
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    assert "WOOF_OFFLINE" in S.keep_seen_snow(ROW, met, dt.datetime(2026, 11, 27))["reason"]
    assert "begins on" in S.keep_seen_snow(ROW, met, dt.datetime(1999, 1, 1))["reason"]
    monkeypatch.setenv(S.ENV, "off")
    assert S.keep_seen_snow(ROW, met, dt.datetime(2026, 11, 27), fetch=none)["reason"].startswith(S.ENV)
    monkeypatch.delenv(S.ENV)
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert "strict" in S.keep_seen_snow(ROW, met, dt.datetime(2026, 11, 27), fetch=none)["reason"]
    assert S.keep_seen_snow({"id": "ifs", "decode": {}}, met, dt.datetime(2026, 11, 27)) is None
    assert met.read_bytes() == before


def test_the_newest_day_at_or_before_the_start_is_read_and_kept(monkeypatch):
    import urllib.error
    from woof.hex import net_retry
    asked = []

    def read(url, **kwargs):
        asked.append(url.rsplit("/", 1)[1])
        if "2026354" in url:
            raise urllib.error.HTTPError(url, 404, "not posted yet", {}, None)
        return b"map"
    monkeypatch.setattr(net_retry, "read_url", read)
    raw, url = S.fetch_map(S.MAPS["ims"], dt.datetime(2026, 12, 20, 12))
    assert raw == b"map" and asked == ["ims2026354_00UTC_4km_v1.3.asc.gz", "ims2026353_00UTC_4km_v1.3.asc.gz"]
    asked.clear()
    assert S.fetch_map(S.MAPS["ims"], dt.datetime(2026, 12, 19, 6)) == (raw, url) and asked == []
    S.fetch_map(S.MAPS["ims"], dt.datetime(2010, 5, 1, 0, tzinfo=dt.timezone.utc))
    assert asked == ["ims2010121_00UTC_4km_v1.2.asc.gz"]


def test_an_unknown_map_is_refused_by_name():
    row = next(r for r in init_sources.load_table()["sources"] if r["id"] == "era5")
    with pytest.raises(init_sources.InitSourceRefusal, match="snow_map 'modis' is not a map this build reads"):
        init_sources.validate_row({**row, "decode": {**row["decode"], "snow_map": "modis"}})
