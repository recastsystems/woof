"""A 20CRv3 start survives PSL's subset service failing: the fetch asks the same server's OPeNDAP twin.

THE BREAKAGE THIS PREVENTS (17 Dec 2026, from about 00:10Z): NOAA PSL's THREDDS subset service read-timed-out most
requests while its catalog and OPeNDAP endpoint answered, and every 20CRv3 start failed with "CF archive acquisition
failed after bounded retries ... The read operation timed out" (gpuwm 3.0.16, the R8.3 start matrix's 20crv3-cf
missouri cell at 00:13Z). These tests run the real acquisition (woof.cf_archive_fetch.acquire, with the installed
rw_netcdf reader and invariant binding) against a local THREDDS server whose subset service and file server time out
and whose OPeNDAP service answers in DAP2, and check: the start's 17 files arrive through OPeNDAP with the subset
service's variables, values and attributes for the same box, times and levels; the subset and file services are each
asked once and then left alone; never more than one request at a time reaches the host; a 429 is not handed over; and
with the subset service answering, its bytes are used untouched and OPeNDAP is never asked. No network beyond
127.0.0.1.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import http.server
import io
import json
import re
import struct
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pytest

from woof import cf_archive_fetch as cf
from woof import fetch

ROOT = "/thredds/{service}/Datasets/20thC_ReanV3"
HOURS_2015 = 1884648.0  # hours since 1800-01-01 of 2015-01-01 00Z, PSL's own time axis (DAS actual_range)
LAT = np.arange(-90.0, 91.0, dtype="f4")  # PSL's 20CRv3 axes as its OPeNDAP service gives them: south to north
LON = np.arange(0.0, 360.0, dtype="f4")
MISSING = -9.96921e36
LEVELS = {"prs": np.array([1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300,
                           250, 200, 150, 100, 70, 50, 30, 20, 10, 5, 1], dtype="f4"),
          "subsfc": np.array([0.05, 0.25, 0.7, 1.5], dtype="f4")}


def _dataset(path: str):
    """(variable, levels or None, times) of an emulated 20CRv3 file, from its path under the archive root."""
    directory, name = path.split("/")[-2:]
    if directory == "timeInvariantSI":
        return name.split(".")[0], None, np.array([315552.0])
    stem = re.sub(r"(SI|MO)$", "", directory)
    variable = name.split(".")[0]
    return variable, LEVELS.get(stem), HOURS_2015 + 3.0 * np.arange(2920)


def _values(variable, ti, ki, ji, ii):
    seed = int(hashlib.sha256(variable.encode()).hexdigest()[:4], 16) % 97
    grid = np.ix_(*(np.asarray(index, dtype="f8") for index in ([ti] if ki is None else [ti, ki]) + [ji, ii]))
    if variable == "land":  # a fraction, as the binding checks
        return np.asarray((grid[-2] + grid[-1]) % 2 + 0 * grid[0], dtype="f4")
    value = 250.0 + seed + 0.001 * grid[0] + 0.01 * grid[-2] + 0.0001 * grid[-1]
    if ki is not None:
        value = value - 2.0 * grid[1]
    if variable == "tsoil":  # a lake column: PSL stores its missing_value there
        value = np.where((grid[-2] == 133) & (grid[-1] == 272), MISSING, value)
    return np.asarray(value, dtype="f4")


def _dims(variable, levels, times):
    return [("time", len(times))] + ([("level", len(levels))] if levels is not None else []) + [("lat", 181), ("lon", 360)]


def _das(variable, levels, invariant: bool) -> str:
    units = {"hgt": "m", "land": "1"}.get(variable, "K") if invariant else "K"
    lines = ['Attributes {',
             '    lat {', '        String units "degrees_north";', '        Float32 actual_range 90.0, -90.0;',
             '        String long_name "Latitude";', '        String axis "Y";', '    }',
             '    lon {', '        String units "degrees_east";', '        Float32 actual_range 0.0, 359.0;',
             '        String axis "X";', '    }',
             '    time {', '        String units "hours since 1800-1-1 00:00:0.0";', '        String axis "T";',
             '        Float64 actual_range 1884648.0, 1893405.0;', '        UInt32 _ChunkSizes 1;', '    }']
    if levels is not None:
        lines += ['    level {', '        String units "millibar";', '        String axis "Z";', '    }']
    lines += [f'    {variable} {{', f'        String units "{units}";', '        String statistic "Ensemble Mean";',
              '        Float32 missing_value -9.96921E36;', '        Float32 valid_range -1500.0, 60000.0;',
              '        UInt32 _ChunkSizes 1, 181, 360;', '    }',
              '    NC_GLOBAL {', '        String Conventions "CF-1.2";',
              '        String comments "Data are from \nNOAA/CIRES/DOE \\"V3\\"";', '    }',
              '    DODS_EXTRA {', '        String Unlimited_Dimension "time";', '    }', '}']
    return "\n".join(lines) + "\n"


def _dds_line(kind, name, dims):
    return f"{kind} {name}" + "".join(f"[{d} = {n}]" for d, n in dims) + ";"


class Thredds:
    """A local THREDDS server: ``ncss`` and ``file`` say how its subset service and file server answer
    ("timeout": hold the request past the client's read timeout, then drop it; "ok": answer; "429": refuse)."""

    def __init__(self, ncss="timeout", file="timeout", canned=None):
        self.ncss, self.file, self.canned = ncss, file, canned or {}
        self.requests: list[str] = []
        self.inflight = self.most = 0
        self.lock = threading.Lock()
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                with owner.lock:
                    owner.requests.append(self.path)
                    owner.inflight += 1
                    owner.most = max(owner.most, owner.inflight)
                self.counted = True
                try:
                    owner.answer(self)
                finally:
                    with owner.lock:
                        owner.inflight -= int(self.counted)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def answer(self, handler):
        path = urlsplit(handler.path).path
        mode = self.ncss if "/ncss/" in path else self.file if "/fileServer/" in path else "dap"
        if mode == "timeout":
            # Never answered: counted in flight when it arrives (another request already open would show), then
            # held past the client's 0.5 s read timeout and dropped.
            with self.lock:
                self.inflight -= 1
            handler.counted = False
            time.sleep(2.0)
            handler.close_connection = True
            return
        if mode == "429":
            return self.send(handler, 429, b"Too Many Requests", {"Retry-After": "1"})
        if mode == "ok":
            return self.send(handler, 200, self.canned[handler.path])
        dataset, _, suffix = path.rpartition(".")
        variable, levels, times = _dataset(dataset)
        dims = _dims(variable, levels, times)
        coords = {"time": times, "level": levels, "lat": LAT, "lon": LON}
        if suffix == "dds":
            body = "Dataset {\n" + "".join(f"    {_dds_line('Float64' if d == 'time' else 'Float32', d, [(d, n)])}\n"
                                          for d, n in dims) + "    Grid {\n     ARRAY:\n        " + \
                _dds_line("Float32", variable, dims) + "\n     MAPS:\n" + "".join(
                    f"        {_dds_line('Float64' if d == 'time' else 'Float32', d, [(d, n)])}\n" for d, n in dims) + \
                f"    }} {variable};\n}} {dataset};\n"
            return self.send(handler, 200, body.encode())
        if suffix == "das":
            return self.send(handler, 200, _das(variable, levels, "timeInvariant" in dataset).encode())
        assert suffix == "dods", handler.path
        constraint = unquote(urlsplit(handler.path).query)
        dds, data = [], io.BytesIO()
        for item in constraint.split(","):
            name, slabs = re.fullmatch(r"(\w+)((?:\[\d+:\d+:\d+\])*)", item).groups()
            picks = [range(int(a), int(c) + 1, int(b)) for a, b, c in re.findall(r"\[(\d+):(\d+):(\d+)\]", slabs)]
            if name == variable:
                index = [np.asarray(p) for p in picks]
                values = _values(variable, index[0], index[1] if levels is not None else None, index[-2], index[-1])
                sized = [(d, len(p)) for (d, _), p in zip(dims, picks)]
                dds.append("    Grid {\n     ARRAY:\n        " + _dds_line("Float32", name, sized) + "\n     MAPS:\n"
                           + "".join(f"        {_dds_line('Float64' if d == 'time' else 'Float32', d, [(d, n)])}\n"
                                     for d, n in sized) + f"    }} {name};")
                for array in [values] + [np.asarray(coords[d])[np.asarray(p)] for (d, _), p in zip(dims, picks)]:
                    self.xdr(data, array)
            else:
                vector = np.asarray(coords[name])
                vector = vector[np.asarray(picks[0])] if picks else vector
                dds.append("    " + _dds_line("Float64" if name == "time" else "Float32", name, [(name, len(vector))]))
                self.xdr(data, vector)
        body = ("Dataset {\n" + "\n".join(dds) + f"\n}} {dataset};\n\nData:\n").encode() + data.getvalue()
        return self.send(handler, 200, body)

    @staticmethod
    def xdr(stream, array):
        flat = np.ascontiguousarray(array).ravel()
        stream.write(struct.pack(">II", flat.size, flat.size))
        stream.write(flat.astype(">f8" if flat.dtype.itemsize == 8 else ">f4").tobytes())

    def send(self, handler, status, body, headers=None):
        handler.send_response(status)
        for key, value in (headers or {}).items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        # The request leaves the in-flight count before its body goes out. The client sends its next request the
        # moment it has read this body, which can be before this thread gets back to do_GET's finally: counted
        # there, a loaded host saw two in flight from a client that asks one at a time (3.0.17 Stage 1 on E3).
        with self.lock:
            self.inflight -= int(handler.counted)
            handler.counted = False
        handler.wfile.write(body)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"


@pytest.fixture()
def archive(tmp_path, monkeypatch):
    """The 20CRv3 table row pointed at a local server; machine state, cache and locks private to the test."""
    try:
        from woof.netcdf_bridge import resolve_netcdf_bin
        resolve_netcdf_bin()
    except Exception as error:  # noqa: BLE001 - the acquisition reads and binds with the installed bridge
        pytest.skip(f"rw_netcdf bridge not installed: {error}")
    monkeypatch.setenv(cf.STATE_ENV, str(tmp_path / "state"))
    monkeypatch.setenv(cf.CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setenv("WOOF_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.setenv(cf.WAIT_ENV, "20")
    monkeypatch.setattr(cf, "READ_TIMEOUT_S", 0.5, raising=False)  # the server holds a timed-out request for 2 s
    monkeypatch.setattr(cf, "_COORDINATES", {}, raising=False)
    table = json.loads(cf.TABLE.read_text(encoding="utf-8"))

    def point(base: str) -> None:
        row = table["sources"]["20crv3-cf"]
        row["ncss_root"] = base + ROOT.format(service="ncss/grid")
        row["file_root"] = base + ROOT.format(service="fileServer")
        row["courtesy"]["backoff_seconds"] = [1, 1, 1]
        row.pop("mirror", None)  # no network: a test that wants the mirror points it at a local server
        moved = tmp_path / "native-cf-fetch.v1.json"
        moved.write_text(json.dumps(table), encoding="utf-8")
        monkeypatch.setattr(cf, "TABLE", moved)
    return point


def _missouri(out: Path) -> dict:
    """The R8.3 start matrix's missouri cell: 2015-12-31 15Z, 6 h, its box."""
    return cf.acquire(source="20crv3-cf", cycle=datetime(2015, 12, 31, 15), hours=6, cadence=3,
                      area=fetch.parse_area("32.63,-99.01,44.21,-83.22"), out=out, workers=2)


def _number(value) -> float:
    return float(np.atleast_1d(value)[0])


def test_a_timed_out_subset_service_hands_the_start_to_opendap(tmp_path, archive, capsys):
    from scipy.io import netcdf_file
    with Thredds(ncss="timeout", file="timeout") as server:
        archive(server.base)
        manifest = _missouri(tmp_path / "inputs")
        said = [line for line in capsys.readouterr().err.splitlines() if "OPeNDAP service" in line]
        first = list(server.requests)
        # A rerun on this machine asks nobody: the twin's answers are cached apart from the subset service's bytes.
        _missouri(tmp_path / "rerun")
        assert server.requests == first
    ncss = [p for p in server.requests if "/ncss/" in p]
    files = [p for p in server.requests if "/fileServer/" in p]
    assert len(ncss) == 1 and len(files) == 1  # each failed service is asked once, then left alone
    assert server.most == 1  # one request at a time to the host, both endpoints together
    # Each service's first failure says what it was; every later file says the service was left alone.
    assert len(said) == 17 and len([line for line in said if "timed out" in line]) == 2, said
    assert len([line for line in said if line.endswith("so it was not asked; asking its OPeNDAP service")]) == 15
    assert not [line for line in said if line.count("PSL") > 1 or line.count("THREDDS") > 1], said
    entries = {entry["path"]: entry for entry in manifest["files"]}
    assert len([e for e in entries.values() if e.get("served", {}).get("served_by") == "opendap"]) == 17
    assert manifest["valid_times"] == ["2015-12-31T15:00:00", "2015-12-31T18:00:00", "2015-12-31T21:00:00"]
    # The subset service's selection for this box (its own answer of 30 Nov 2026, kept in a node cache):
    # lat 33..44 (12 rows), lon 261..277 (17 columns), times 15, 18, 21Z, all 28 pressure levels.
    with netcdf_file(tmp_path / "inputs" / "air.2015.nc", "r", mmap=False) as nc:
        assert nc.version_byte == 1
        assert nc.variables["lat"].data.tolist() == list(range(33, 45))
        assert nc.variables["lon"].data.tolist() == list(range(261, 278))
        assert nc.variables["time"].data.tolist() == [HOURS_2015 + 3.0 * i for i in (2917, 2918, 2919)]
        assert nc.variables["level"].data.tolist() == LEVELS["prs"].tolist()
        air = nc.variables["air"]
        assert air.dimensions == ("time", "level", "lat", "lon")
        expected = _values("air", np.arange(2917, 2920), np.arange(28), np.arange(123, 135), np.arange(261, 278))
        assert air.data.dtype.itemsize == 4 and air.data.tobytes() == expected.astype(">f4").tobytes()
        assert air.statistic == b"Ensemble Mean" and air.coordinates == b"time level lat lon "
        assert np.atleast_1d(air.missing_value).astype("f4").tobytes() == np.float32(-9.96921e36).tobytes()
        assert not hasattr(air, "_ChunkSizes") and nc.variables["time"].calendar == b"gregorian"
        assert nc.comments == b'Data are from \nNOAA/CIRES/DOE "V3"'
        assert (_number(nc.geospatial_lat_min), _number(nc.geospatial_lat_max)) == (32.5, 44.5)
        assert (_number(nc.geospatial_lon_min), _number(nc.geospatial_lon_max)) == (-99.5, -82.5)
        assert b"OPeNDAP" in nc.History
    # Missing data is NaN, as the subset service writes it (netCDF-Java's enhanced read), not PSL's stored marker.
    with netcdf_file(tmp_path / "inputs" / "tsoil.2015.nc", "r", mmap=False) as nc:
        soil = nc.variables["tsoil"].data
        assert np.argwhere(np.isnan(soil)).tolist() == [[t, k, 10, 11] for t in range(3) for k in range(4)]
        assert not (soil == np.float32(MISSING)).any()
    # The published invariants came whole, and the Rust binding read them.
    with netcdf_file(tmp_path / "inputs" / "published-height.nc", "r", mmap=False) as nc:
        assert nc.variables["hgt"].data.shape == (1, 181, 360)
    assert manifest["invariant_binding"]["latitude_count"] == 12
    assert manifest["invariant_binding"]["longitude_count"] == 17
    assert (tmp_path / "rerun" / "air.2015.nc").read_bytes() == (tmp_path / "inputs" / "air.2015.nc").read_bytes()


def test_a_429_is_not_handed_to_opendap(tmp_path, archive, monkeypatch):
    # No request here is meant to time out. At the fixture's 0.5 s a host at load 96 let one, which is handed over
    # rightly, and every file after it went to OPeNDAP (3.0.20 Stage 1).
    monkeypatch.setattr(cf, "READ_TIMEOUT_S", 60.0)
    with Thredds(ncss="429", file="429") as server:
        archive(server.base)
        with pytest.raises(RuntimeError, match="429"):
            _missouri(tmp_path / "inputs")
    assert server.requests and not [p for p in server.requests if "/dodsC/" in p]


def _ncss_file(path: str) -> bytes:
    """What the subset service would answer for ``path`` (classic NetCDF, its selection), or a published file."""
    from scipy.io import netcdf_file
    parts = urlsplit(path)
    variable, levels, times = _dataset(parts.path)
    query = {key: value[0] for key, value in parse_qs(parts.query).items()}
    if query:
        ti = np.arange(2917, 2920)
        ji, ii = np.arange(123, 135), np.arange(261, 278)
    else:
        ti, ji, ii = np.arange(1), np.arange(181), np.arange(360)
    ki = np.arange(len(levels)) if levels is not None else None
    buffer = io.BytesIO()
    nc = netcdf_file(buffer, "w", version=1)
    names = ["time"] + (["level"] if levels is not None else []) + ["lat", "lon"]
    for name, index in zip(names, [ti] + ([ki] if ki is not None else []) + [ji, ii]):
        nc.createDimension(name, len(index))
        source = {"time": times, "level": levels, "lat": LAT, "lon": LON}[name]
        vector = nc.createVariable(name, "f8" if name == "time" else "f4", (name,))
        vector[:] = np.asarray(source)[index]
        if name == "time":
            vector.units = "hours since 1800-1-1 00:00:0.0"
    field = nc.createVariable(variable, "f4", tuple(names))
    field[:] = _values(variable, ti, ki, ji, ii)
    field.statistic = "Ensemble Mean"
    field.units = {"hgt": "m", "land": "1"}.get(variable, "K") if not query else "K"
    nc.flush()
    raw = buffer.getvalue()
    nc.close()
    return raw


def test_an_answering_subset_service_is_used_untouched(tmp_path, archive):
    with Thredds(ncss="ok", file="ok") as server:
        archive(server.base)
        times = cf.validate_window("20crv3-cf", datetime(2015, 12, 31, 15), 6, 3)
        items = cf.plans("20crv3-cf", times, fetch.parse_area("32.63,-99.01,44.21,-83.22"))
        for item in items:
            server.canned[item["url"][len(server.base):]] = _ncss_file(item["url"][len(server.base):])
        manifest = _missouri(tmp_path / "inputs")
    assert not [p for p in server.requests if "/dodsC/" in p]
    for item in items:
        received = (tmp_path / "inputs" / item["name"]).read_bytes()
        assert received == server.canned[item["url"][len(server.base):]], item["name"]
    assert not any("served" in entry for entry in manifest["files"])
