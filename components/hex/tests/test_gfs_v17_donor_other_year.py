"""The gfs_v17 start older than the first GFS netCDF surface analysis: one test per rule
(woof.hex.gfs_v17_builder: DONOR_FIRST, other_year_cycles, gfs_surface_donor_other_year, nsst_cold_start and the
first lines).  CPU only."""
from datetime import datetime, timezone

import numpy as np
import pytest

from woof.hex import gfs_v17_builder as B


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def test_an_older_start_takes_the_same_day_and_hour_of_the_nearest_year_the_bucket_holds():
    now = utc(2026, 12, 4, 7)
    cycles = B.other_year_cycles(utc(2019, 12, 2, 18), now=now)
    assert cycles[0] == utc(2021, 12, 2, 18) and cycles[-1] == utc(2026, 12, 2, 18)
    # before 22 Mar 2021 12Z in the year: that year has no netCDF analysis, so the next year is the nearest
    assert B.other_year_cycles(utc(2016, 1, 15, 6), now=now)[0] == utc(2022, 1, 15, 6)
    assert B.other_year_cycles(utc(2016, 3, 22, 6), now=now)[0] == utc(2022, 3, 22, 6)
    assert B.other_year_cycles(utc(2016, 3, 22, 12), now=now)[0] == utc(2021, 3, 22, 12)
    # 29 February takes the 28th; an hour between cycles takes its cycle; nothing in the future
    assert B.other_year_cycles(utc(2016, 2, 29, 21), now=now)[0] == utc(2022, 2, 28, 18)
    assert all(c <= now for c in B.other_year_cycles(utc(2019, 12, 31, 18), now=now))


def test_a_start_before_the_first_netcdf_analysis_fetches_another_years(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv("WOOF_OFFLINE", raising=False)
    fetched = []

    def fetch(url, out):
        fetched.append(url)
        if "gfs.2019" in url or "gfs.20211202" in url:   # not in the bucket: the next year is tried
            raise OSError("404")
        out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(b"y")
        return out
    path, offset, url = B.gfs_surface_donor(utc(2019, 12, 2, 18), {}, fetch=fetch)
    assert url.endswith("gfs.20221202/18/atmos/gfs.t18z.sfcanl.nc") and path.read_bytes() == b"y"
    assert offset < 0 and B.donor_from_other_year(offset)
    assert any("gfs.20191202/18" in u for u in fetched)      # its own cycle was tried first
    assert not B.donor_from_other_year(0.0) and not B.donor_from_other_year(6.0)


def test_a_start_after_the_first_analysis_with_none_near_it_still_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="2025-01-01 00Z or up to 6 h"):
        B.gfs_surface_donor(utc(2025, 1, 1), {})
    with pytest.raises(FileNotFoundError, match="older than the first GFS netCDF surface analysis"):
        B.gfs_surface_donor(utc(2019, 12, 2, 18), {})


def test_a_donor_from_another_year_has_its_nsst_profile_cold_started(tmp_path):
    from netCDF4 import Dataset
    path = tmp_path / "donor.nc"
    with Dataset(path, "w") as d:
        d.createDimension("time", 1); d.createDimension("grid_yt", 2); d.createDimension("grid_xt", 3)
        for name in ("xt", "xz", "dtcool", "zc", "qrain", "tprcp", "crain", "tref", "vtype"):
            d.createVariable(name, "f4", ("time", "grid_yt", "grid_xt"))[:] = 7.0
    done = B.nsst_cold_start(path)
    with Dataset(path) as d:
        for name in ("xt", "dtcool", "zc", "qrain", "tprcp", "crain"):
            assert np.all(d[name][:] == 0.0), name
        assert np.all(d["xz"][:] == 20.0)
        assert np.all(d["tref"][:] == 7.0) and np.all(d["vtype"][:] == 7.0)   # foundation and fixed fields kept
    assert set(done) == {"xt", "xz", "dtcool", "zc", "qrain", "tprcp", "crain"}


def test_the_cold_start_is_the_engines_own_nsst_cold_start():
    nsst = pytest.importorskip("woof.ocean.nsst")
    state = nsst.cold_start(np.array([290.0]), xp=np)
    names = {"z_c": "zc", "c_0": "c0", "c_d": "cd", "w_0": "w0", "w_d": "wd", "d_conv": "dconv",
             "dt_cool": "dtcool"}
    for name in nsst.PROGNOSTIC:
        if name == "tref":
            continue
        assert B.NSST_COLD_START[names.get(name, name)] == float(state[name][0]), name


def test_the_first_lines_say_the_donor_is_another_years_and_cold_started():
    report = {"source": "cfs", "provided": ["tmpsfc"], "substitutes": {"sfcr": "gfs-donor"},
              "gfs_donor": {"file": "/c/gfs-sfcanl/2021120218/gfs.t18z.sfcanl.nc", "hours_before_start": -17544.0,
                            "other_year": True, "cold_started": ["xt"]},
              "soil": {"source_layers_m": [], "gfs_layers_m": [], "soil_below": "refuse",
                       "moisture_scaling": "knots", "liquid": "koren-ck0"},
              "ozone": {"from": "source", "file": "/x/EXTRA"}}
    text = "\n".join(B.first_lines(report))
    assert "older than the first GFS netCDF surface analysis (2021-03-22 12Z)" in text
    assert "gfs.t18z.sfcanl.nc of 2021-12-02 18Z" in text and "NSST profile cold-started" in text
