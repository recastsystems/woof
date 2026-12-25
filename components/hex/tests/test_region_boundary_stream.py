"""A region's boundary hours: kept-alive downloads, hours streamed to the forecast, and each hour read around the region.

THE BREAKAGE (hex region from ICON, 100 km at 3 km, 24 h; a recorded gate run on a cold box and its
home reproduction, 12 Dec 2026): "Preparing the region" took 439 s on the box (first map 622 s against 300 s). The
country door waited for all 25 hourly boundary hours, 121 whole-globe DWD objects each, every object on its own TLS
connection, and remapped and decoded every hour to the whole sphere for a cut that reached 79 km from its centre.
"""
from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from woof.hex import init_sources, lbc_producer
from woof.hex.lbc_stream import checked_marker


# ---------------------------------------------------------------------------------------------------------------
# kept-alive connections
# ---------------------------------------------------------------------------------------------------------------
class _Objects(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    connections: set = set()

    def do_GET(self):  # noqa: N802
        type(self).connections.add(self.client_address)
        body = (self.path * 50).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if self.path.startswith("/then-close"):
            self.close_connection = True     # the host's idle timeout: closed with no "Connection: close" said

    def log_message(self, *args):
        pass


@pytest.fixture
def objects_server():
    _Objects.connections = set()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Objects)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_objects_read_one_after_another_share_one_kept_alive_connection(objects_server, monkeypatch):
    monkeypatch.setattr(init_sources, "KEPT_ALIVE", True)
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    init_sources._IDLE.clear()
    bodies = [init_sources._http_get(f"{objects_server}/object-{n}.grib2") for n in range(12)]
    assert bodies[3] == ("/object-3.grib2" * 50).encode()
    assert len(_Objects.connections) == 1, f"{len(_Objects.connections)} connections for 12 objects"


def test_a_connection_the_host_closed_is_replaced_without_a_failed_attempt(objects_server, monkeypatch):
    monkeypatch.setattr(init_sources, "KEPT_ALIVE", True)
    init_sources._IDLE.clear()
    init_sources._http_get(f"{objects_server}/then-close")
    time.sleep(0.2)
    started = time.monotonic()
    assert init_sources._http_get(f"{objects_server}/b") == ("/b" * 50).encode()
    assert time.monotonic() - started < 1.5  # no backoff: the stale connection was not counted as a failure


def test_keep_alive_off_goes_back_to_a_connection_per_object(objects_server, monkeypatch):
    monkeypatch.setattr(init_sources, "KEPT_ALIVE", False)
    for n in range(4):
        init_sources._http_get(f"{objects_server}/c{n}")
    assert len(_Objects.connections) == 4


# ---------------------------------------------------------------------------------------------------------------
# the boundary hour's window
# ---------------------------------------------------------------------------------------------------------------
WHOLE = "0 -90 0.25 0.25 1440 721"


def _points(target):
    lon0, lat0, dlon, dlat = (float(x) for x in target.split()[:4])
    nx, ny = (int(x) for x in target.split()[4:])
    return {((lon0 + i * dlon) % 360.0, lat0 + j * dlat) for i in range(nx) for j in range(ny)}


def test_a_window_keeps_the_whole_grids_own_points_around_the_region():
    window = (-45.1, 102.3, -21.5, 130.7)
    cut = init_sources.windowed_target(WHOLE, window)
    assert cut == "102.25 -45.25 0.25 0.25 115 96"
    whole = _points(WHOLE)
    kept = _points(cut)
    assert kept <= whole
    lons, lats = {p[0] for p in kept}, {p[1] for p in kept}
    assert min(lons) <= 102.3 and max(lons) >= 130.7 and min(lats) <= -45.1 and max(lats) >= -21.5


def test_no_window_or_a_window_over_everything_keeps_the_rows_grid():
    assert init_sources.windowed_target(WHOLE, None) == WHOLE
    assert init_sources.windowed_target(WHOLE, (-90, 0, 90, 360)) == WHOLE


def test_a_window_with_south_above_north_is_refused():
    with pytest.raises(Exception, match="S < N"):
        init_sources.parse_remap_window("10,100,5,120")


def test_boundary_hours_from_icon_are_cut_and_the_start_is_whole():
    commands = lbc_producer.source_endpoint_commands(
        source="icon", cycle="2026-12-12T06", hours=3, out_dir=Path("/tmp/x"), remap_window=(-45.1, 102.3, -21.5, 130.7))
    assert not _windowed(commands[0]["argv"])
    for item in commands[1:]:
        assert "--remap-window=-45.1000,102.3000,-21.5000,130.7000" in item["argv"]
    # The words parse as init-source reads them: a southern window's "-45..." given as its own word was read as a flag
    # and every boundary hour exited 2 (the first after run on a home node, 12 Dec 2026).
    completed = subprocess.run([sys.executable, "-m", "woof.hex.cli", *commands[1]["argv"], "--list"],
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr[-2000:]


def _windowed(argv):
    return any(word.startswith("--remap-window=") for word in argv)


def test_a_regular_grid_row_takes_no_window():
    commands = lbc_producer.source_endpoint_commands(
        source="gfs", cycle="2026-12-12T06", hours=2, out_dir=Path("/tmp/x"), remap_window=(-45, 100, -20, 130))
    assert not any(_windowed(item["argv"]) for item in commands)


# ---------------------------------------------------------------------------------------------------------------
# streamed hours
# ---------------------------------------------------------------------------------------------------------------
def _fake_endpoints(tmp_path, hours=5):
    commands = []
    for lead in range(hours):
        stamp = f"2026-12-12_{6 + lead:02d}:00:00"
        commands.append({"valid_time": stamp, "boundary_only": bool(lead),
                         "argv": ["init-source", "--source", "icon", "--cycle", "2026-12-12T06", "--lead-hours",
                                  str(lead), "--stop-after", "decode", "--out-dir",
                                  str(tmp_path / f"endpoint-{lead:04d}")]})
    return commands


def _fake_runner(order, fail_at=None, delay=0.0):
    lock = threading.Lock()

    def run(argv):
        out = Path(argv[argv.index("--out-dir") + 1])
        lead = int(argv[argv.index("--lead-hours") + 1])
        with lock:
            order.append((lead, argv[argv.index("--objects-at-once") + 1] if "--objects-at-once" in argv else None))
        time.sleep(delay)
        if lead == fail_at:
            return 3
        out.mkdir(parents=True, exist_ok=True)
        met = out / f"MET:2026-12-12_{6 + lead:02d}"
        met.write_bytes(f"hour {lead}".encode())
        (out / "init-source-receipt.json").write_text(json.dumps({
            "valid_time": f"2026-12-12_{6 + lead:02d}:00:00",
            "decode": {"met": str(met), "met_sha256": lbc_producer.sha256(met)}}))
        return 0
    return run


def test_streamed_hours_come_two_at_a_time_in_order_each_published_with_its_ready_marker(tmp_path):
    order = []
    met_dir = tmp_path / "boundary-met"
    lbc_producer.produce_source_endpoints(_fake_endpoints(tmp_path), met_dir, workers=8,
                                          runner=_fake_runner(order, delay=0.05), stream=True)
    assert [lead for lead, _ in order][:2] in ([0, 1], [1, 0])
    assert {objects for _, objects in order} == {"32"}          # 8 hours' 8 streams, shared by the 2 in flight
    for lead in range(5):
        marker = met_dir / f"MET:2026-12-12_{6 + lead:02d}.ready.json"
        data = checked_marker(marker, schema=lbc_producer.INTERMEDIATE_READY)
        assert data.read_bytes() == f"hour {lead}".encode() and not data.is_symlink()


def test_unstreamed_hours_keep_their_links_and_no_marker(tmp_path):
    met_dir = tmp_path / "boundary-met"
    lbc_producer.produce_source_endpoints(_fake_endpoints(tmp_path, 3), met_dir, workers=8, runner=_fake_runner([]))
    assert (met_dir / "MET:2026-12-12_07").is_symlink()
    assert not list(met_dir.glob("*.ready.json"))


def test_a_failed_hour_is_named_at_once_for_the_boundary_writer(tmp_path):
    met_dir = tmp_path / "boundary-met"
    with pytest.raises(Exception, match="2026-12-12_08:00:00 exited 3"):
        lbc_producer.produce_source_endpoints(_fake_endpoints(tmp_path), met_dir, workers=8,
                                              runner=_fake_runner([], fail_at=2), stream=True)
    failed = json.loads((met_dir / lbc_producer.ENDPOINTS_FAILED).read_text())
    assert failed["valid_time"] == "2026-12-12_08:00:00"


def test_the_boundary_writer_stops_by_name_when_an_hour_failed(tmp_path, monkeypatch):
    """lbc --stream waited 1800 s for an hour whose download had failed; it now stops at once, naming it."""
    from argparse import Namespace
    from woof.hex.hrrr_intermediate import IntermediateRefusal
    monkeypatch.setattr(lbc_producer, "lbc_physics_mode", lambda engine, mode, hydrometeors=None: ([], None))
    met_dir, out = tmp_path / "boundary-met", tmp_path / "lbc"
    met_dir.mkdir()
    (met_dir / lbc_producer.ENDPOINTS_FAILED).write_text(json.dumps({"valid_time": "2026-12-12_06:00:00",
                                                                      "error": "HTTP 404"}))
    arguments = Namespace(start_time="2026-12-12_06:00:00", stop_time="2026-12-12_08:00:00", out_dir=str(out),
                          met_dir=str(met_dir), physics_mode="correct", grid=str(tmp_path / "init.nc"))
    started = time.monotonic()
    with pytest.raises(IntermediateRefusal, match="source endpoint failed"):
        lbc_producer.run_stream(arguments, tmp_path / "rw_mpas_lbc")
    assert time.monotonic() - started < 5
    assert "source endpoint failed" in (out / "lbc-failed.json").read_text()


# ---------------------------------------------------------------------------------------------------------------
# the country door's plan
# ---------------------------------------------------------------------------------------------------------------
def _plan(tmp_path, *extra):
    argv = [sys.executable, "-m", "woof.hex.cli", "country", "--point", "-33.300,116.500", "--radius-km", "50",
            "--fine-dx-m", "3000", "--background-km", "96", "--cycle", "2026-12-12T06", "--hours", "24",
            "--history-every-minutes", "60", "--work-dir", str(tmp_path / "run"), "--skip", "score",
            "--stage", "plan", *extra]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr[-3000:]
    return json.loads(completed.stdout)


def test_an_icon_region_streams_its_boundaries_and_cuts_its_boundary_hours(tmp_path):
    plan = _plan(tmp_path, "--source", "icon", "--forecast-arg=--physics-suite=convection_permitting")
    assert plan["boundary_stream"] is True
    south, west, north, east = plan["boundary_window"]
    assert south < -33.3 < north and west < 116.5 < east
    assert all(_windowed(item["argv"]) for item in plan["boundary_endpoints"][1:])
    assert not _windowed(plan["boundary_endpoints"][0]["argv"])


def test_a_gfs_region_streams_and_takes_no_window(tmp_path):
    plan = _plan(tmp_path, "--source", "gfs", "--forecast-arg=--physics-suite=convection_permitting")
    assert plan["boundary_stream"] is True and plan["boundary_window"] is None


def test_streaming_off_and_a_producer_suite_keep_every_hour_before_the_forecast(tmp_path):
    assert _plan(tmp_path, "--source", "icon", "--boundary-stream", "off")["boundary_stream"] is False
    assert _plan(tmp_path, "--source", "gfs", "--forecast-arg=--physics-suite=hrrrv5")["boundary_stream"] is False


def test_a_window_at_the_seam_or_near_a_pole_is_not_cut():
    from woof.hex.country_door import boundary_window
    assert boundary_window((51.5, -0.1), 50, 96) is None
    assert boundary_window((78.0, 15.0), 50, 96) is None
    assert boundary_window((-33.3, 116.5), 50, 96) is not None


# ---------------------------------------------------------------------------------------------------------------
# the fold check of hex-region-stream-0706 (12 Dec 2026)
# ---------------------------------------------------------------------------------------------------------------
def test_dwd_rows_take_two_hours_at_once_and_byte_range_rows_keep_all_their_workers(tmp_path):
    icon = _fake_endpoints(tmp_path, 3)
    gfs = [dict(item, argv=[("gfs" if word == "icon" else word) for word in item["argv"]]) for item in icon]
    assert lbc_producer.stream_hours_at_once(icon, 8) == 2
    assert lbc_producer.stream_hours_at_once(gfs, 8) == 8


def test_a_byte_range_row_streams_its_hours_eight_at_once_in_time_order(tmp_path):
    lock, running, peak, order = threading.Lock(), [0], [0], []

    def run(argv):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        try:
            return _fake_runner(order, delay=0.1)(argv)
        finally:
            with lock:
                running[0] -= 1
    commands = [dict(item, argv=[("gfs" if word == "icon" else word) for word in item["argv"]])
                for item in _fake_endpoints(tmp_path, 10)]
    lbc_producer.produce_source_endpoints(commands, tmp_path / "met", workers=8, runner=run, stream=True)
    assert peak[0] == 8
    # In time order: the first eight hours started are hours 0 to 7 (eight threads reach the runner in any order).
    assert sorted(lead for lead, _ in order[:8]) == list(range(8))
    assert {objects for _, objects in order} == {None}     # byte ranges: the per-object count does not apply


def test_the_first_failed_hour_keeps_its_own_words(tmp_path):
    def run(argv):
        lead = int(argv[argv.index("--lead-hours") + 1])
        time.sleep(0.05 * lead)
        return 3 if lead in (1, 2) else _fake_runner([])(argv)
    with pytest.raises(Exception):
        lbc_producer.produce_source_endpoints(_fake_endpoints(tmp_path), tmp_path / "met", workers=8, runner=run,
                                              stream=True)
    failed = json.loads((tmp_path / "met" / lbc_producer.ENDPOINTS_FAILED).read_text())
    assert failed["message"] == "boundary source endpoint 2026-12-12_07:00:00 exited 3"


def test_a_streamed_forecast_stopped_by_its_boundaries_refuses_with_the_endpoints_own_exit():
    from woof.hex.country_door import stream_refusal
    ended = {"forecast_ok": False, "endpoint_failed": "boundary source endpoint 2026-12-12_09:00:00 exited 2",
             "lbc": {"error": "boundary hour 2026-12-12_09:00:00 has no intermediate"}}
    assert stream_refusal(ended) == "boundary source endpoint 2026-12-12_09:00:00 exited 2"
    assert stream_refusal({"forecast_ok": False, "lbc": {"error": "[Errno 28] No space left on device"}}) == \
        "the boundary writer stopped: [Errno 28] No space left on device"
    assert stream_refusal({"forecast_ok": False, "lbc": {"running": True}}) is None
    assert stream_refusal({"forecast_ok": True, "endpoint_failed": "x"}) is None


def test_a_failure_marker_is_written_beside_a_partial_one_left_by_a_full_disk(tmp_path):
    failed = tmp_path / "lbc-failed.json"
    failed.with_name(failed.name + ".partial").write_text("")       # what atomic_json leaves when its write fails
    lbc_producer.atomic_json_replace(failed, {"error": "x"})
    assert json.loads(failed.read_text()) == {"error": "x"}


def test_an_endpoint_started_after_stop_never_runs():
    from woof.hex.country_door import _SourceBesideMesh
    source = _SourceBesideMesh([], Path("/nonexistent"), 1, lambda *a, **k: [], stream=False)
    source.stop()
    assert source.run(["version"]) == 1 and source.running == []
