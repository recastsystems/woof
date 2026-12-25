"""`woof verify ice` reads a run folder.

Named breakage: the ice scorer took only a hand-written REQUEST.json listing
the ensemble product NetCDF files and an IEM ASOS CSV, so a forecaster with
a finished freezing-rain ensemble had no way to score it from the run's own
folder.  The door now finds the run's ice product frames per domain, fetches
the ASOS reports with weather codes for the domain and span, writes the
request and runs the Rust binder on it.
"""
import json
from pathlib import Path

import netCDF4
import numpy as np
import pytest
from conftest import requires_netcdf_bridge

from woof.ensemble import ice_accretion as ice


def _frame(path: Path, valid: str, *, ice_products=True, lat0=40.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as nc:
        nc.setncattr("ensemble_contract", "gpuwm-resident-ensemble-products.v1")
        nc.setncattr("valid_time", valid)
        if ice_products:
            nc.setncattr("ice_accretion_sampling", json.dumps(
                {"method": "saved-frame-right-endpoint", "intervals_hours": [1.0]}))
        nc.createDimension("south_north", 3)
        nc.createDimension("west_east", 4)
        lat = nc.createVariable("XLAT", "f4", ("south_north", "west_east"))
        lon = nc.createVariable("XLONG", "f4", ("south_north", "west_east"))
        lat[:] = lat0 + np.arange(3)[:, None] * np.ones((1, 4))
        lon[:] = -95.0 + np.arange(4)[None, :] * np.ones((3, 1))


def _run(tmp_path):
    run = tmp_path / "run"
    for domain in ("d01", "d02"):
        products = run / domain / "ensemble" / "products"
        for hour in (0, 1, 2):
            _frame(products / f"ensemble_2026-01-10T0{hour}-00-00.nc",
                   f"2026-01-10T0{hour}:00:00", ice_products=domain == "d01" or hour != 1)
    # Not frames: an unfinished file, a quarantined copy, a member's own folder.
    (run / "d01/ensemble/products/ensemble_2026-01-10T03-00-00.nc.pending").write_bytes(b"")
    _frame(run / ".quarantine/d01/ensemble/products/ensemble_2026-01-10T00-00-00.nc",
           "2026-01-10T00:00:00")
    _frame(run / "d01/ensemble/packs/ensemble_2026-01-10T00-00-00.nc", "2026-01-10T00:00:00")
    return run


@requires_netcdf_bridge
def test_the_run_folder_gives_each_domain_its_ice_frames_in_time_order(tmp_path):
    frames = ice.run_ice_frames(_run(tmp_path))
    assert list(frames) == ["d01", "d02"]
    assert [p.name for p in frames["d01"]] == [
        "ensemble_2026-01-10T00-00-00.nc", "ensemble_2026-01-10T01-00-00.nc",
        "ensemble_2026-01-10T02-00-00.nc"]
    # d02's hour-1 frame has no ice products, so it is not one of its ice frames.
    assert [p.name for p in frames["d02"]] == [
        "ensemble_2026-01-10T00-00-00.nc", "ensemble_2026-01-10T02-00-00.nc"]


@requires_netcdf_bridge
def test_one_request_per_domain_with_the_fetched_reports(tmp_path):
    run = _run(tmp_path)
    asked = []

    def fetch(frames, cache):
        asked.append((frames, cache))
        cache.mkdir(parents=True, exist_ok=True)
        out = cache / "asos.csv"
        out.write_text("station,valid,lat,lon,tmpf,wxcodes\n")
        return out

    made = ice.requests_for_run(run, tmp_path / "out", fetch=fetch, max_distance_km=20)
    assert [m[0] for m in made] == ["d01", "d02"]
    request = json.loads(made[0][1].read_text())
    assert [Path(p).name for p in request["frames"]][0] == "ensemble_2026-01-10T00-00-00.nc"
    assert request["asos_csv"].endswith("out/d01/obs/asos.csv")
    assert request["max_distance_km"] == 20.0
    assert made[0][2] == tmp_path / "out" / "d01"
    assert len(asked) == 2


@requires_netcdf_bridge
def test_given_reports_are_used_and_one_domain_writes_into_outdir(tmp_path):
    run = _run(tmp_path)
    reports = tmp_path / "asos.csv"
    reports.write_text("station,valid,lat,lon,wxcodes\n")

    def no_fetch(frames, cache):
        raise AssertionError("fetched although reports were given")

    made = ice.requests_for_run(run, tmp_path / "out", domain="d02", asos_csv=reports,
                                mping_json=reports, fetch=no_fetch)
    assert [(m[0], m[2]) for m in made] == [("d02", tmp_path / "out")]
    request = json.loads(made[0][1].read_text())
    assert request["asos_csv"] == str(reports.resolve()) == request["mping_json"]
    assert "max_distance_km" not in request


@requires_netcdf_bridge
def test_a_run_without_ice_products_is_refused_by_name(tmp_path):
    run = tmp_path / "run"
    _frame(run / "d01/ensemble/products/ensemble_2026-01-10T00-00-00.nc",
           "2026-01-10T00:00:00", ice_products=False)
    with pytest.raises(SystemExit, match="holds no ensemble product frames with ice products"):
        ice.requests_for_run(run, tmp_path / "out", fetch=None)
    with pytest.raises(SystemExit, match="on d03"):
        ice.requests_for_run(_run(tmp_path), tmp_path / "out", domain="d03", fetch=None)


@requires_netcdf_bridge
def test_the_fetch_asks_iem_for_the_weather_codes_over_the_frame_box(tmp_path, monkeypatch):
    from woof.verify.ensemble import obs
    frames = ice.run_ice_frames(_run(tmp_path))["d01"]
    seen = {}

    def stations(networks):
        seen["networks"] = networks
        return [{"id": "KIN", "lat": 41.0, "lon": -93.0}, {"id": "KOUT", "lat": 35.0, "lon": -93.0}]

    def get(url, timeout=None):
        seen.setdefault("urls", []).append(url)
        return b"station,valid,lat,lon,tmpf,wxcodes,metar,ice_accretion_1hr\n"

    monkeypatch.setattr(obs, "iem_stations", stations)
    monkeypatch.setattr(obs.grib, "get", get)
    out = ice.fetch_ice_asos(frames, tmp_path / "obs")
    assert out.exists() and seen["networks"]
    (url,) = seen["urls"]
    assert "station=KIN" in url and "KOUT" not in url
    for name in ("tmpf", "wxcodes", "metar", "ice_accretion_1hr"):
        assert f"data={name}" in url
    assert "year1=2026&month1=1&day1=9&hour1=23&minute1=50" in url
    assert "year2=2026&month2=1&day2=10&hour2=2&minute2=10" in url


@requires_netcdf_bridge
def test_the_door_runs_the_binder_once_per_domain(tmp_path, monkeypatch):
    import subprocess
    from woof import bridges
    run = _run(tmp_path)
    binary = tmp_path / "rw_ice_verify"
    binary.write_bytes(b"gpuwm-ice-observation-binding.v1")
    monkeypatch.setenv("WOOF_ICE_VERIFY", str(binary))
    monkeypatch.setattr(bridges, "find_artifact", lambda env, name: binary)
    reports = tmp_path / "asos.csv"
    reports.write_text("station,valid,lat,lon,wxcodes\n")
    calls = []
    real_run = subprocess.run

    def fake_run(argv, *args, **kwargs):
        # Only the binder is doubled; the NetCDF reader's own calls go through.
        if argv[0] != str(binary):
            return real_run(argv, *args, **kwargs)
        if len(argv) == 3:  # a binding (REQUEST OUTDIR), not a probe of the binary
            calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert ice.main(["verify", str(run), str(tmp_path / "out"), "--asos-csv", str(reports)]) == 0
    assert [Path(c[1]).parent.name for c in calls] == ["d01", "d02"]
    # The REQUEST.json form is unchanged.
    calls.clear()
    assert ice.main(["verify", str(reports), str(tmp_path / "o2")]) == 0
    assert calls == [[str(binary), str(reports), str(tmp_path / "o2")]]
