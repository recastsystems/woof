"""CO2 history tables for runs before 2020: pinned for 1957-2019, staged only for the year a run needs.

THE BREAKAGE THIS PREVENTS (4 Dec 2026): every gfs_v17 forecast of a year before 2020 (a cfs start of 2 Dec 2019,
any ERA5 or GDEX archive start) stopped at its first radiation call with "no CO2 history table at or before 2019"."""
from __future__ import annotations

import hashlib

import pytest

from woof.core import gfs_radiation_fix as grf

ENV = ("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_PHOTOCHEM_DIR", "WOOF_GFS_MERRA2_DIR", "WOOF_GFS_FIX_DIR",
       "WOOF_GFS_RADIATION_URL_BASE", "WOOF_GFS_RADIATION_AUTO_FETCH", "WOOF_OFFLINE")


def test_the_manifest_pins_one_noaa_table_for_every_year_from_1957_to_2019():
    m = grf.load_radiation_fix_manifest()
    rows = m["co2_by_year_files"]
    assert [grf._co2_year(r["runtime_name"]) for r in rows] == list(range(1957, 2020))
    assert len(m["radiation_files"]) == 17 and m["totals"]["co2_by_year_files"] == 63
    for r in rows:
        assert r["tier"] == "fetched-by-year" and len(r["sha256"]) == 64 and r["bytes"] > 0
        assert r["url"] == "https://noaa-nws-global-pds.s3.amazonaws.com/" + r["noaa_key"]
        assert r["noaa_key"].endswith("/co2dat_4a/global_" + r["runtime_name"])
    assert grf.manifest_entry("global_co2historicaldata_2019.txt")["runtime_name"] == "co2historicaldata_2019.txt"


def test_only_a_year_older_than_the_staged_tables_takes_one_by_year_table():
    m = grf.load_radiation_fix_manifest()
    assert grf.co2_by_year_entry(None, manifest=m) is None
    assert grf.co2_by_year_entry(2026, manifest=m) is None and grf.co2_by_year_entry(2020, manifest=m) is None
    assert grf.co2_by_year_entry(2019, manifest=m)["runtime_name"] == "co2historicaldata_2019.txt"
    assert grf.co2_by_year_entry(1979, manifest=m)["runtime_name"] == "co2historicaldata_1979.txt"
    assert grf.co2_by_year_entry(1940, manifest=m) is None


def _mirror_manifest(tmp_path, years):
    mirror = tmp_path / "mirror"
    mirror.mkdir()

    def row(name, key, payload, tier="fetched"):
        (mirror / key).parent.mkdir(parents=True, exist_ok=True)
        (mirror / key).write_bytes(payload)
        return {"runtime_name": name, "aliases": [], "tier": tier, "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(), "noaa_key": key,
                "url": f"https://noaa-nws-global-pds.s3.amazonaws.com/{key}"}
    m = {"schema": grf.GFS_RADIATION_MANIFEST_SCHEMA, "wheel_files": [], "photochem_files": [], "merra2_files": [],
         "radiation_files": [row("co2historicaldata_2020.txt", "c/2020", b"2020"),
                             row("co2historicaldata_2021.txt", "c/2021", b"2021")],
         "co2_by_year_files": [row(f"co2historicaldata_{y}.txt", f"c/{y}", str(y).encode(), "fetched-by-year")
                               for y in years]}
    return mirror, m


def test_staging_a_2019_run_fetches_that_years_table_and_nothing_else(tmp_path, monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("WOOF_CACHE_DIR", str(tmp_path / "cache"))
    mirror, m = _mirror_manifest(tmp_path, (2011, 2018, 2019))
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: m)
    staged = grf.stage_gfs_v17_fix_files(year=2019, url_base=str(mirror), include_photochem=False)
    names = sorted(p.name for p in staged["radiation"])
    assert names == ["co2historicaldata_2019.txt", "co2historicaldata_2020.txt", "co2historicaldata_2021.txt"]
    cache = tmp_path / "cache" / "gfs_v17"
    assert grf.co2_history_file(cache, 2019).endswith("co2historicaldata_2019.txt")
    assert not (cache / "co2historicaldata_2018.txt").exists()
    staged = grf.stage_gfs_v17_fix_files(year=2026, url_base=str(mirror), include_photochem=False)
    assert sorted(p.name for p in staged["radiation"]) == ["co2historicaldata_2020.txt", "co2historicaldata_2021.txt"]
    with pytest.raises(FileNotFoundError, match="at or before 2015"):
        grf.co2_history_file(cache, 2015)


def test_the_engines_own_door_stages_the_older_years_table_too(tmp_path, monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("WOOF_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("WOOF_GFS_RADIATION_URL_BASE", str(tmp_path / "mirror"))
    mirror, m = _mirror_manifest(tmp_path, (2011,))
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: m)
    folder = grf.ensure_radiation_data_dir(year=2011)
    assert grf.co2_history_file(folder, 2011).endswith("co2historicaldata_2011.txt")


def test_staging_an_older_years_table_names_it_once(tmp_path, monkeypatch, capsys):
    """The 3.0.11 fresh-install walk: a 2018 run staged co2historicaldata_2018.txt with no line;
    the table was named only in the physics provenance JSON."""
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("WOOF_CACHE_DIR", str(tmp_path / "cache"))
    mirror, m = _mirror_manifest(tmp_path, (2011, 2018))
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: m)
    grf.stage_gfs_v17_fix_files(year=2018, url_base=str(mirror), include_photochem=False)
    cache = tmp_path / "cache" / "gfs_v17"
    line = (f"note: gfs_v17 radiation: staged the CO2 history table co2historicaldata_2018.txt "
            f"for a 2018 start into {cache}")
    assert capsys.readouterr().err.splitlines() == [line]
    # Already in the cache: nothing staged, nothing said; a year the release carries: nothing.
    grf.stage_gfs_v17_fix_files(year=2018, url_base=str(mirror), include_photochem=False)
    grf.stage_gfs_v17_fix_files(year=2026, url_base=str(mirror), include_photochem=False)
    assert capsys.readouterr().err == ""


def test_the_engines_own_door_names_the_table_it_stages(tmp_path, monkeypatch, capsys):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("WOOF_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("WOOF_GFS_RADIATION_URL_BASE", str(tmp_path / "mirror"))
    _mirror, m = _mirror_manifest(tmp_path, (2011,))
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: m)
    grf.ensure_radiation_data_dir(year=2011)
    assert "staged the CO2 history table co2historicaldata_2011.txt for a 2011 start" in capsys.readouterr().err
