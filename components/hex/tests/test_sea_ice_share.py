"""The open water between the floes in a start from HRRR (woof.hex.sea_ice_share).

THE BREAKAGE THIS PREVENTS: HRRR publishes its sea ice as 0 or 1, and every cell of the pack began as one closed sheet."""
from datetime import datetime, timezone

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import numerics, sea_ice_share as S  # noqa: E402
from woof.hex.hrrr_intermediate import LatLonTarget, write_intermediate  # noqa: E402

BOX = LatLonTarget(south=60.0, west=-175.0, dlat=0.25, dlon=0.25, nx=60, ny=40)
START = "2026-12-20_13:00:00"


def _write(path, ice, land):
    records = [dict(field=name, units="", description="", level=200100.0, values=np.asarray(v, np.float32))
               for name, v in (("SEAICE", ice), ("LANDSEA", land))]
    write_intermediate(path, records, valid_time=datetime(2026, 12, 20, 12), forecast_hour=0.0, map_source="NCEP", target=BOX)
    return path


#: whole ice in loose pack, in closed pack, at the edge GFS does not see, beside land, open water, and frozen land.
CELLS = [(62.05, -170.1), (68.0, -170.1), (62.05, -174.0), (62.05, -161.0), (62.05, -165.0), (68.0, -162.0)]


def _files(tmp_path):
    lat, lon = BOX.mesh()
    land = lon > -162.0
    flag = _write(tmp_path / "MET", np.where((lon < -166.0) | (lon > -161.9), 1.0, 0.0), land)
    share = np.where(lat > 66.0, 1.0, np.where(lon < -172.0, 0.05, 0.8))
    gfs = _write(tmp_path / "GFS", np.where(land, 0.0, share), land)
    init = tmp_path / "init.nc"
    with netCDF4.Dataset(init, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", len(CELLS))
        ds.createVariable("latCell", "f8", ("nCells",))[:] = np.radians([c[0] for c in CELLS])
        ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians([c[1] % 360 for c in CELLS])
        ds.createVariable("landmask", "i4", ("nCells",))[:] = [0, 0, 0, 0, 0, 1]
        for name, values in (("xice", [1, 1, 1, 1, 0, 0]), ("skintemp", [250, 245, 260, 251, 273, 240]),
                             ("sst", [250, 245, 260, 251, 273, 240])):
            ds.createVariable(name, "f4", ("Time", "nCells"))[:] = np.array([values], np.float32)
    return init, flag, gfs


def _read(init):
    with netCDF4.Dataset(init) as ds:
        return {name: np.asarray(ds[name][0]) for name in ("xice", "skintemp", "sst")}


def test_ice_given_as_yes_or_no_takes_the_share_that_gfs_sees(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    init, flag, gfs = _files(tmp_path)
    asked = []
    record = S.place_share(init, flag, START, fetch=lambda when: (asked.append(when), (gfs, "address"))[1])
    assert asked == [datetime(2026, 12, 20, 13, tzinfo=timezone.utc)]
    assert record["applied"] and (record["cells_of_whole_ice"], record["cells_parted"]) == (4, 1)
    got = _read(init)
    np.testing.assert_allclose(got["xice"], [0.8, 1, 1, 1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(got["skintemp"], [0.8 * 250 + 0.2 * S.SEA_K, 245, 260, 251, 273, 240], atol=1e-3)
    np.testing.assert_allclose(got["sst"], [S.SEA_K, 245, 260, 251, 273, 240], atol=1e-4)
    assert "20.0 %" not in capsys.readouterr().err


def test_a_start_is_left_alone_without_need_or_without_a_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    init, flag, gfs = _files(tmp_path)
    before = init.read_bytes()

    def none(when):
        raise OSError("no line")

    assert "no line" in S.place_share(init, flag, START, fetch=none)["reason"]
    assert "one closed sheet" in capsys.readouterr().err
    # A source with shares of its own (GFS) is not asked about.
    assert "gives a share" in S.place_share(init, gfs, START, fetch=none)["reason"]
    monkeypatch.setenv(S.ENV, "off")
    assert S.ENV in S.place_share(init, flag, START, fetch=none)["reason"]
    monkeypatch.delenv(S.ENV)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert "strict" in S.place_share(init, flag, START, fetch=none)["reason"]
    assert init.read_bytes() == before


def test_the_newest_posted_cycle_is_read_once(tmp_path, monkeypatch):
    import urllib.error
    from woof.hex import assets, gfs_v17_start
    from woof.hex.gfs_v17_rows import gefs
    monkeypatch.delenv("WOOF_OFFLINE", raising=False)
    monkeypatch.setattr(assets, "user_cache_home", lambda: tmp_path)
    program = tmp_path / "decoder"
    program.write_text('#!/bin/sh\nwhile [ "$1" != --out ]; do shift; done\ncat "$3" > "$2"\n')
    program.chmod(0o755)
    monkeypatch.setattr(gfs_v17_start, "engine_met_intermediate", lambda: program)
    calls = []

    def get(url, span=None):
        calls.append((url, span))
        if "t12z" in url:
            raise urllib.error.HTTPError(url, 404, "not posted", {}, None)
        return b"ice" if span else (b"1:0:d=2026122006:LAND:surface:anl:\n2:10:d=2026122006:ICEC:surface:anl:\n"
                                    b"3:30:d=2026122006:TMP:surface:anl:\n")

    monkeypatch.setattr(gefs, "_get", get)
    start = datetime(2026, 12, 20, 14, tzinfo=timezone.utc)
    file, url = S.fetch_share(start)
    assert file.read_bytes() == b"iceice" and "gfs.20261220/06/atmos/gfs.t06z" in url
    assert [span for _, span in calls] == [None, None, (0, 9), (10, 29)]
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    assert S.fetch_share(start)[0] == file and len(calls) == 4
