"""A 20CRv3 start survives both of PSL's services failing: the fetch remakes PSL's files from NCAR's copy, and a shared
store hands every fetched file to the next machine.

THE BREAKAGE THIS PREVENTS (17 Dec 2026): PSL's subset and OPeNDAP services both read-timed-out on
cold 1925 files while a 2015 request answered in 0.2 s; a paid box lost its first attempt after 38 min of fetching and
a second machine's repro of the same start took 52 min. These tests run the real acquisition (woof.cf_archive_fetch.acquire,
with the installed rw_netcdf reader and invariant binding) against a local THREDDS server whose subset service, file
server and OPeNDAP service time out (OPeNDAP answers only the soil files, which NCAR's copy lacks), and a local NCAR
server that answers HTTP byte ranges, and check: the 13 fields and 2 invariants NCAR holds are remade on PSL's grid with
PSL's attributes, by the table's interpolation; the soil files come through OPeNDAP; each failed service is asked once
and then left alone; and with the store set, a second machine with an empty cache asks nobody. No network beyond
127.0.0.1.
"""
from __future__ import annotations

from datetime import datetime
import http.server
import io
import json
import sys
import threading
import time
import types
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest

from woof import cf_archive_fetch as cf
from woof import fetch
from tests.test_cf_archive_opendap_twin import HOURS_2015, Thredds, _ncss_file, archive  # noqa: F401 - fixture

TIMES = HOURS_2015 + 3.0 * np.arange(2917, 2920)  # 2015-12-31 15, 18, 21Z
GAUSS = np.sort(np.degrees(np.arcsin(np.polynomial.legendre.leggauss(256)[0])))[::-1]  # T254, north to south
RING = np.arange(512) * (360.0 / 512)


def _field(name: str, lat, lon, level_index, time_index):
    """NCAR's value of an emulated field: linear in latitude and longitude, so budget interpolation keeps it."""
    seed = sum(map(ord, name)) % 50
    lat, lon = np.meshgrid(lat, lon, indexing="ij")
    return 200.0 + seed + 0.5 * lat + 0.01 * lon + 2.0 * level_index + 0.1 * time_index


def _ncar_files(table: dict, folder: Path) -> dict[str, bytes]:
    """NCAR's files as its server holds them (NetCDF-4): for each field the mirror remakes, the three analyses over
    20 to 60 N and 240 to 300 E (enough for the Missouri box); the two invariants, global."""
    import netCDF4
    folder.mkdir(parents=True, exist_ok=True)
    rows = np.flatnonzero((GAUSS > 20) & (GAUSS < 60))
    columns = np.flatnonzero((RING > 240) & (RING < 300))
    files = {}
    for key, field in table["fields"].items():
        if field.get("refused"):
            continue
        path = folder / f"{field['source_variable']}-{len(files)}.nc"
        with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
            nc.createDimension("time", len(TIMES))
            levels = field.get("levels")
            if levels is not None:
                nc.createDimension("isobaricInhPa", len(levels))
                level = nc.createVariable("isobaricInhPa", "i8", ("isobaricInhPa",))
                level[:] = np.asarray(levels, dtype="i8")
            nc.createDimension("latitude", len(rows))
            nc.createDimension("longitude", len(columns))
            time_ = nc.createVariable("time", "f8", ("time",))
            time_.units = "hours since 1800-01-01 00:00:00.0"
            time_[:] = TIMES
            nc.createVariable("latitude", "f8", ("latitude",))[:] = GAUSS[rows]
            nc.createVariable("longitude", "f8", ("longitude",))[:] = RING[columns]
            dims = ("time",) + (("isobaricInhPa",) if levels is not None else ()) + ("latitude", "longitude")
            values = nc.createVariable(field["source_variable"], "f4", dims, zlib=True, complevel=1,
                                       chunksizes=(1,) + ((1,) if levels is not None else ()) + (len(rows), len(columns)),
                                       fill_value=np.float32(9999.0))
            for t in range(len(TIMES)):
                for k in range(len(levels) if levels is not None else 1):
                    slab = _field(key, GAUSS[rows], RING[columns], k, t).astype("f4")
                    values[(t, k) if levels is not None else (t,)] = slab
        files["/" + field["file"].format(year=2015)] = path.read_bytes()
    for path_, field in table["invariants"].items():
        path = folder / f"{field['source_variable']}.nc"
        with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
            nc.createDimension("latitude", 256)
            nc.createDimension("longitude", 512)
            nc.createVariable("latitude", "f8", ("latitude",))[:] = GAUSS
            nc.createVariable("longitude", "f8", ("longitude",))[:] = RING
            grid = np.add.outer(np.arange(256), np.arange(512)) % 2 if field["method"] == "nearest" else \
                100.0 + 2.0 * GAUSS[:, None] + 0.5 * RING[None, :]
            nc.createVariable(field["source_variable"], "f4", ("latitude", "longitude"))[:] = grid
        files["/" + field["file"]] = path.read_bytes()
    return files


class Ncar:
    """A local file server that answers HEAD and HTTP byte ranges, as NCAR's does."""

    def __init__(self, files: dict[str, bytes]):
        self.files, self.requests = files, []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _body(self):
                owner.requests.append((self.command, self.path, self.headers.get("Range")))
                return owner.files.get(urlsplit(self.path).path)

            def do_HEAD(self):
                body = self._body()
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self):
                body = self._body()
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                wanted = self.headers.get("Range")
                if wanted:
                    first, _, last = wanted.split("=", 1)[1].partition("-")
                    first, last = int(first), min(int(last) if last else len(body) - 1, len(body) - 1)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
                    body = body[first:last + 1]
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"


class ColdThredds(Thredds):
    """PSL on a cold year: every service times out, except OPeNDAP for the soil files."""

    def answer(self, handler):
        path = urlsplit(handler.path).path
        if "/dodsC/" in path and "/subsfc" not in path:
            with self.lock:
                self.inflight -= 1
            handler.counted = False
            time.sleep(2.0)
            handler.close_connection = True
            return
        return super().answer(handler)


def _with_mirror(tmp_path: Path, base: str) -> dict:
    """The moved fetch table's 20CRv3 row given the real mirror table, its roots pointed at ``base``."""
    table = json.loads(cf.TABLE.read_text(encoding="utf-8"))  # the archive fixture's moved copy
    mirror = json.loads((Path(cf.__file__).with_name("authorities") / "20crv3-rda-mirror.v1.json").read_text())
    mirror["roots"] = [base]
    mirror["tries"] = 1
    (tmp_path / "mirror.json").write_text(json.dumps(mirror), encoding="utf-8")
    table["sources"]["20crv3-cf"]["mirror"] = "mirror.json"
    cf.TABLE.write_text(json.dumps(table), encoding="utf-8")
    return mirror


def _missouri(out: Path) -> dict:
    return cf.acquire(source="20crv3-cf", cycle=datetime(2015, 12, 31, 15), hours=6, cadence=3,
                      area=fetch.parse_area("32.63,-99.01,44.21,-83.22"), out=out, workers=2)


def test_both_psl_services_failing_hands_the_start_to_ncar(tmp_path, archive, capsys):
    from scipy.io import netcdf_file
    mirror = json.loads((Path(cf.__file__).with_name("authorities") / "20crv3-rda-mirror.v1.json").read_text())
    with ColdThredds(ncss="timeout", file="timeout") as psl, Ncar(_ncar_files(mirror, tmp_path / "ncar")) as ncar:
        archive(psl.base)
        _with_mirror(tmp_path, ncar.base)
        manifest = _missouri(tmp_path / "inputs")
        said = capsys.readouterr().err
        asked_psl, asked_ncar = list(psl.requests), list(ncar.requests)
        _missouri(tmp_path / "rerun")  # this machine's cache holds every answer: nobody is asked again
        assert psl.requests == asked_psl and ncar.requests == asked_ncar
    served = {entry["path"]: entry.get("served", {}).get("served_by") for entry in manifest["files"]}
    soil = {"tsoil.2015.nc", "soilw.2015.nc"}
    assert {name for name, by in served.items() if by == "opendap"} == soil
    assert len([name for name, by in served.items() if by == "mirror"]) == 15
    # Each failed PSL service is asked once and then left alone; OPeNDAP goes on serving the soil it answers.
    assert len([p for p in asked_psl if "/ncss/" in p]) == 1 and len([p for p in asked_psl if "/fileServer/" in p]) == 1
    cold = [p for p in asked_psl if "/dodsC/" in p and "/subsfc" not in p]
    assert len(cold) == 1, cold
    assert psl.most == 1
    assert "asking NCAR RDA ds131.3" in said and "from NCAR RDA ds131.3" in said
    # PSL's grid, times, levels and attributes; each value the budget interpolation of NCAR's (a linear field stays
    # linear: the value at the 1 degree point itself).
    with netcdf_file(tmp_path / "inputs" / "air.2015.nc", "r", mmap=False) as nc:
        assert nc.version_byte == 1
        assert nc.variables["lat"].data.tolist() == list(range(33, 45))
        assert nc.variables["lon"].data.tolist() == list(range(261, 278))
        assert nc.variables["time"].data.tolist() == TIMES.tolist()
        assert nc.variables["level"].data.tolist() == mirror["fields"]["prs/air"]["levels"]
        air = nc.variables["air"]
        assert air.dimensions == ("time", "level", "lat", "lon")
        expected = np.stack([np.stack([_field("prs/air", np.arange(33, 45), np.arange(261, 278), k, t)
                                       for k in range(28)]) for t in range(3)])
        assert np.abs(air.data.astype("f8") - expected).max() < 2e-3
        assert air.statistic == b"Ensemble Mean" and air.level_desc == b"Pressure Levels"
        assert air.dataset == b"NOAA/CIRES/DOE 20th Century Reanalysis version 3mo"
        assert nc.variables["time"].units == b"hours since 1800-1-1 00:00:0.0"
        assert nc.variables["time"].actual_range.tolist() == [1884648.0, 1893405.0]
        assert b"NCAR RDA ds131.3" in nc.History and b"budget" in nc.History
        assert (float(nc.geospatial_lon_min), float(nc.geospatial_lon_max)) == (-99.5, -82.5)
    with netcdf_file(tmp_path / "inputs" / "shum.2015.nc", "r", mmap=False) as nc:
        assert nc.variables["level"].data.tolist() == mirror["fields"]["prs/shum"]["levels"]
        assert nc.variables["shum"].data.shape == (3, 21, 12, 17)
    # The invariants: the height bilinear (each pole the mean of NCAR's outermost row), the land mask nearest.
    with netcdf_file(tmp_path / "inputs" / "published-height.nc", "r", mmap=False) as nc:
        height = nc.variables["hgt"].data[0].astype("f8")
        lat = np.arange(-90.0, 91.0)
        inner = 100.0 + 2.0 * lat[1:-1, None] + 0.5 * np.arange(360.0)[None, :]
        assert np.abs(height[1:-1, :359] - inner[:, :359]).max() < 2e-3
        pole = (100.0 + 2.0 * GAUSS[-1] + 0.5 * RING).mean()
        assert abs(height[0, 0] - pole) < 2e-3
    with netcdf_file(tmp_path / "inputs" / "published-land.nc", "r", mmap=False) as nc:
        land = nc.variables["land"].data[0]
        assert set(np.unique(land).tolist()) == {0.0, 1.0}
    assert manifest["invariant_binding"]["latitude_count"] == 12


def test_the_mirror_maps_each_psl_file_and_refuses_the_soil_by_name():
    url = ("https://psl.noaa.gov/thredds/ncss/grid/Datasets/20thC_ReanV3/prsSI/shum.1925.nc?var=shum&north=44.21"
           "&south=32.63&west=-99.0&east=-83.0&horizStride=1&time_start=1925-03-18T18:00:00Z"
           "&time_end=1925-03-18T21:00:00Z&timeStride=1&accept=netcdf")
    plan = cf.mirror_plan(url)
    assert (plan["key"], plan["era"], plan["year"]) == ("prs/shum", "SI", 1925)
    assert plan["field"]["file"].format(year=1925) == "anl/anl_mean_1925_SPFH_pres.nc"
    attributes = dict(cf._mirror_attributes(plan["field"]["variable_attributes"], plan["table"]["eras"]["SI"],
                                            plan["table"]["era_attributes"]["SI"]["prs/shum"]))
    assert attributes["dataset"].endswith("version 3si") and attributes["standard_name"] == "specific_humidity"
    soil = cf.mirror_plan(url.replace("prsSI/shum", "subsfcSI/tsoil").replace("var=shum", "var=tsoil"))
    assert "2 of PSL's 4 soil layers" in soil["field"]["refused"]
    land = cf.mirror_plan("https://psl.noaa.gov/thredds/fileServer/Datasets/20thC_ReanV3/timeInvariantSI/land.nc")
    assert land["kind"] == "invariant" and land["field"]["method"] == "nearest"
    assert cf.mirror_plan("https://example.org/thredds/ncss/grid/x/air.2015.nc?var=air") is None


def test_budget_interpolation_weighs_only_points_with_values():
    lat, lon = np.arange(30.0, 40.0, 0.5), np.arange(260.0, 270.0, 0.5)
    values = np.ones((lat.size, lon.size))
    values[:, lon < 265.0] = np.nan  # the western half has no value
    interpolation = {"subpoints": [-0.4, -0.2, 0.0, 0.2, 0.4], "minimum_weight": 0.5}
    # 264.6: its sub-points 264.2 to 265.0 carry 1.8 of 5 parts of valid weight in longitude (36 %): no value.
    # 264.8: 2.8 of 5 (56 %): the mean of the valid part alone.
    out = cf._budget(values, lat, lon, False, np.array([35.0]), np.array([262.0, 264.6, 264.8, 265.0, 268.0]),
                     interpolation, 1.0)
    assert np.isnan(out[0, 0]) and np.isnan(out[0, 1])
    assert out[0, 2] == 1.0 and out[0, 3] == 1.0 and out[0, 4] == 1.0


class _S3:
    def __init__(self):
        self.objects, self.calls = {}, []

    def get_object(self, Bucket, Key):
        self.calls.append(("get", Key))
        if (Bucket, Key) not in self.objects:
            raise type("NoSuchKey", (Exception,), {})(f"An error occurred (NoSuchKey): {Key}")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def download_file(self, Bucket, Key, Filename):
        self.calls.append(("download", Key))
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])

    def upload_file(self, Filename, Bucket, Key):
        self.calls.append(("upload", Key))
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()

    def put_object(self, Bucket, Key, Body):
        self.calls.append(("put", Key))
        self.objects[(Bucket, Key)] = Body


def test_the_shared_store_hands_every_file_to_the_next_machine(tmp_path, archive, monkeypatch):
    s3 = _S3()
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda name: s3))
    monkeypatch.setattr(cf, "_STORES", {})
    monkeypatch.setenv(cf.STORE_ENV, "s3://woof-ops/cf-archive")
    with Thredds(ncss="ok", file="ok") as server:
        archive(server.base)
        times = cf.validate_window("20crv3-cf", datetime(2015, 12, 31, 15), 6, 3)
        items = cf.plans("20crv3-cf", times, fetch.parse_area("32.63,-99.01,44.21,-83.22"))
        for item in items:
            server.canned[item["url"][len(server.base):]] = _ncss_file(item["url"][len(server.base):])
        _missouri(tmp_path / "first")
        assert len(s3.objects) == 2 * len(items)
        assert all(key.startswith("cf-archive/") for _, key in s3.objects)
        asked = len(server.requests)
        # Another machine: its own empty cache, the same store; PSL is not asked at all.
        monkeypatch.setenv(cf.CACHE_ENV, str(tmp_path / "other-cache"))
        server.ncss = server.file = "timeout"
        _missouri(tmp_path / "second")
        assert len(server.requests) == asked
    for item in items:
        assert (tmp_path / "second" / item["name"]).read_bytes() == (tmp_path / "first" / item["name"]).read_bytes()


def test_a_store_without_boto3_is_refused_by_name(tmp_path, archive, monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", None)
    monkeypatch.setattr(cf, "_STORES", {})
    monkeypatch.setenv(cf.STORE_ENV, "s3://woof-ops/cf-archive/")
    with Thredds(ncss="timeout", file="timeout") as server:
        archive(server.base)
        with pytest.raises(RuntimeError, match="boto3 is not installed"):
            _missouri(tmp_path / "inputs")
        assert not server.requests


def test_the_read_timeout_is_a_setting(monkeypatch):
    monkeypatch.delenv(cf.READ_ENV, raising=False)
    assert cf._read_timeout() == cf.READ_TIMEOUT_S
    monkeypatch.setenv(cf.READ_ENV, "900")
    assert cf._read_timeout() == 900.0
    monkeypatch.setenv(cf.READ_ENV, "soon")
    with pytest.raises(ValueError, match=cf.READ_ENV):
        cf._read_timeout()


class RudeNcar(Ncar):
    """NCAR as it answered on 17 Dec 2026: the first byte-range request for each file gets HTTP 429 (Retry-After 1),
    and the first range asked of one file after that stalls past the read timeout and drops."""

    def __init__(self, files: dict[str, bytes], stall_s: float):
        super().__init__(files)
        self.refused, self.stalled, self.lock = set(), set(), threading.Lock()
        owner, polite = self, self.httpd.RequestHandlerClass

        class Rude(polite):
            def do_GET(self):
                path = urlsplit(self.path).path
                if self.headers.get("Range") and path in owner.files:
                    with owner.lock:
                        refuse = path not in owner.refused
                        owner.refused.add(path)
                        stall = not refuse and not owner.stalled
                        if stall:
                            owner.stalled.add(path)
                    if refuse:
                        owner.requests.append(("GET 429", self.path, self.headers.get("Range")))
                        self.send_response(429)
                        self.send_header("Retry-After", "1")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if stall:
                        owner.requests.append(("GET stalled", self.path, self.headers.get("Range")))
                        time.sleep(stall_s)
                        self.close_connection = True
                        return
                return polite.do_GET(self)

        self.httpd.RequestHandlerClass = Rude


def test_ncar_answering_429_and_a_stalled_range_still_feeds_the_start(tmp_path, archive, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (17 Dec 2026): with PSL down a 20CRv3 start went to NCAR, whose hosts answered one
    request with nothing for over 100 s and others with HTTP 429; netCDF-C's byte-range reader failed the whole file on
    one such answer and every try began again from nothing, so the start failed after 802 s. The relay waits out a 429,
    asks a stalled range again, and the start is remade from NCAR as if every answer had come at once."""
    from scipy.io import netcdf_file
    monkeypatch.setenv(cf.READ_ENV, "2")
    mirror = json.loads((Path(cf.__file__).with_name("authorities") / "20crv3-rda-mirror.v1.json").read_text())
    with ColdThredds(ncss="timeout", file="timeout") as psl, \
            RudeNcar(_ncar_files(mirror, tmp_path / "ncar"), stall_s=5.0) as ncar:
        archive(psl.base)
        _with_mirror(tmp_path, ncar.base)
        manifest = _missouri(tmp_path / "inputs")
    served = {entry["path"]: entry.get("served", {}).get("served_by") for entry in manifest["files"]}
    assert len([name for name, by in served.items() if by == "mirror"]) == 15
    # every file NCAR served by byte range was first refused with a 429, and one range stalled past the timeout
    assert "/anl/anl_mean_2015_HGT_pres.nc" in ncar.refused and len(ncar.refused) >= 10 and len(ncar.stalled) == 1
    with netcdf_file(tmp_path / "inputs" / "air.2015.nc", "r", mmap=False) as nc:
        expected = np.stack([np.stack([_field("prs/air", np.arange(33, 45), np.arange(261, 278), k, t)
                                       for k in range(28)]) for t in range(3)])
        assert np.abs(nc.variables["air"].data.astype("f8") - expected).max() < 2e-3


def test_a_value_of_exactly_9999_is_a_value(tmp_path, archive, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (17 Dec 2026, the relay's first start compared with PSL's own answers): NCAR's NetCDF
    gives every variable cfgrib's _FillValue 9999, and the reader masked a 250 hPa height of exactly 9999 m, so the
    budget interpolation left that point out and its 1 degree neighbours came out several metres off. 20CRv3 has no
    missing point in the fields the mirror remakes: every value is a value."""
    from scipy.io import netcdf_file
    module = sys.modules[__name__]
    plain = module._field
    lat_index = int(np.argmin(np.abs(GAUSS - 38.0)))
    lon_index = int(np.argmin(np.abs(RING - 268.0)))

    def spiked(name, lat, lon, level_index, time_index):
        values = plain(name, lat, lon, level_index, time_index)
        if name == "prs/hgt" and level_index == 0 and time_index == 0:
            rows = np.flatnonzero(np.isclose(lat, GAUSS[lat_index]))
            columns = np.flatnonzero(np.isclose(lon, RING[lon_index]))
            if rows.size and columns.size:
                values[rows[0], columns[0]] = 9999.0
        return values

    monkeypatch.setattr(module, "_field", spiked)
    mirror = json.loads((Path(cf.__file__).with_name("authorities") / "20crv3-rda-mirror.v1.json").read_text())
    with ColdThredds(ncss="timeout", file="timeout") as psl, Ncar(_ncar_files(mirror, tmp_path / "ncar")) as ncar:
        archive(psl.base)
        _with_mirror(tmp_path, ncar.base)
        _missouri(tmp_path / "inputs")
    with netcdf_file(tmp_path / "inputs" / "hgt.2015.nc", "r", mmap=False) as nc:
        hgt = nc.variables["hgt"].data[0, 0].astype("f8")  # 15Z, the first level
        lats = nc.variables["lat"].data.astype("f8")
        lons = nc.variables["lon"].data.astype("f8")
    row = int(np.argmin(np.abs(lats - GAUSS[lat_index])))
    column = int(np.argmin(np.abs(lons - RING[lon_index])))
    linear = plain("prs/hgt", lats[row:row + 1], lons[column:column + 1], 0, 0)[0, 0]
    # The spike (9999 m among values near 300 m) is in the budget interpolation: the nearest 1 degree point rises by
    # metres or more. Masked, it stays on the linear field.
    assert hgt[row, column] - linear > 50.0, (hgt[row, column], linear)
