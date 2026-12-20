"""HRRR's native objects are downloaded once per box (woof.fetch_store), and `woof go` honours [fetch] out.

The breakage these hold shut (1 km domains prepared on one machine from one
HRRR cycle, 14 Dec 2026, their own prepare logs): every `woof go` prepare
downloaded its own 3.5 GiB of wrfnat and soil records into its own run folder
(302.6 s on its own, 359-1,496 s when prepares shared the link), because the HRRR route
never used the box store the table routes share objects through, and `go`
ignored the configuration's [fetch] out.  No network here: the Rust backbone
is replaced by a stand-in that writes what a record selection writes.
"""

from __future__ import annotations

from datetime import datetime
import json
import multiprocessing
import os
from pathlib import Path
import time

import pytest

from woof import fetch, fetch_store
from tools import download_hrrr_native_subset as hrrr_transport

CYCLE = datetime(2026, 12, 13, 12)
HOURS = (0, 1, 2)


def _grib2_stream(messages: int, tag: int = 0) -> bytes:
    one = (b"GRIB" + b"\x00\x00" + b"\x00" + b"\x02"
           + (20).to_bytes(8, "big") + b"7777")
    # The tag rides in the reserved octets so two cycles' bytes differ.
    first = (b"GRIB" + tag.to_bytes(2, "big") + b"\x00" + b"\x02"
             + (20).to_bytes(8, "big") + b"7777")
    return first + one * (messages - 1)


def _backbone(log: Path | None = None, delay: float = 0.0, calls: list | None = None):
    def fake(*, cycle, hour, kind, mode, out, analyzed_aerosol=False, **_ignored):
        if calls is not None:
            calls.append((cycle, hour, kind))
        if log is not None:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"{cycle:%Y%m%d%H} {hour} {kind}\n")
        if delay:
            time.sleep(delay)
        if kind == "atmosphere":
            records = hrrr_transport.atmosphere_record_count(analyzed_aerosol=analyzed_aerosol)
            name = f"hrrr.t{cycle:%H}z.wrfnatf{hour:02d}.grib2"
        else:
            records = hrrr_transport.SOIL_RECORD_COUNT
            name = f"hrrr.t{cycle:%H}z.wrfprsf{hour:02d}.grib2"
        (out / name).write_bytes(_grib2_stream(records, tag=cycle.day * 100 + cycle.hour))
        (out / f"{name}.idx").write_text(f"1:0:d={cycle:%Y%m%d%H}:{kind}:\n", encoding="ascii")
        return {"name": name, "idx_name": f"{name}.idx", "mode": "idx-subset",
                "mode_reason": "fixture", "bytes": records * 20, "wall_seconds": 0.1,
                "source": "aws", "grib_url": f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/{name}",
                "selected_record_count": records,
                "probe": {"idx_covers_object": True, "idx_record_count": records},
                **({"optional_surface": []} if kind == "atmosphere" else {})}
    return fake


def _fetch(out: Path, *, cycle=CYCLE, hours=HOURS, **options) -> dict:
    fetch.fetch_hrrr(cycle=cycle, hours=tuple(hours), area=None, out=out, transport="s3",
                     engine="rust", engine_bin=Path("rw_fetch"), mode="auto",
                     progress=lambda _line: None, **options)
    return json.loads((out / fetch.FETCH_MANIFEST_NAME).read_text())


def _payload(manifest: dict) -> list[dict]:
    return [entry for entry in manifest["files"] if entry["role"] in ("atmosphere", "soil")]


@pytest.fixture
def backbone(monkeypatch):
    from test_fetch import _install_runtime_surface_inputs
    _install_runtime_surface_inputs(monkeypatch)
    calls: list = []
    monkeypatch.setattr(fetch, "_rw_fetch_hrrr", _backbone(calls=calls))
    return calls


def test_a_second_folder_links_every_object_and_downloads_nothing(tmp_path, backbone):
    first = _fetch(tmp_path / "run-a" / "downloads" / "k1")
    assert len(backbone) == 2 * len(HOURS)
    backbone.clear()
    second = _fetch(tmp_path / "run-b" / "downloads" / "k2")
    assert backbone == []
    assert second["forecast_hours"] == list(HOURS)
    for one, two in zip(_payload(first), _payload(second)):
        assert (one["name"], one["sha256"], one["bytes"], one["records"]) == (
            two["name"], two["sha256"], two["bytes"], two["records"])
        assert one["downloaded"] is True and two["downloaded"] is False
        assert two["box_store"]
        a = tmp_path / "run-a" / "downloads" / "k1" / one["name"]
        b = tmp_path / "run-b" / "downloads" / "k2" / two["name"]
        assert os.path.samefile(a, b)  # a link, not a second copy on disk
    # The index the backbone kept beside each object comes along with it.
    for name in ("hrrr.t12z.wrfnatf00.grib2.idx", "hrrr.t12z.wrfprsf00.grib2.idx"):
        assert (tmp_path / "run-b" / "downloads" / "k2" / name).is_file()
    assert second["box_store"]["linked_files"] == 2 * len(HOURS)
    assert first["box_store"]["stored_files"] == 2 * len(HOURS)
    # The same bars, each kind's as the first download resolved it (their order is completion order).
    assert sorted(first["record_bars"], key=lambda bar: bar["kind"]) == sorted(
        second["record_bars"], key=lambda bar: bar["kind"])
    assert (tmp_path / "run-a" / "downloads" / "k1" / "SHA256SUMS").read_bytes() == (
        tmp_path / "run-b" / "downloads" / "k2" / "SHA256SUMS").read_bytes()


def test_another_cycle_and_a_longer_window_download_only_what_is_new(tmp_path, backbone):
    _fetch(tmp_path / "a")
    backbone.clear()
    _fetch(tmp_path / "b", hours=(0, 1, 2, 3))
    assert sorted((hour, kind) for _cycle, hour, kind in backbone) == [(3, "atmosphere"), (3, "soil")]
    backbone.clear()
    other = datetime(2026, 12, 13, 18)
    _fetch(tmp_path / "c", cycle=other)
    assert len(backbone) == 2 * len(HOURS)
    assert {cycle for cycle, _hour, _kind in backbone} == {other}


def test_a_stored_object_changed_in_place_is_downloaded_again(tmp_path, backbone):
    first = _fetch(tmp_path / "a")
    # The stored f00 atmosphere object, named by the receipt of a folder that linked it.
    second = _fetch(tmp_path / "b")
    stored = Path(_payload(second)[0]["box_store"])
    data = bytearray(stored.read_bytes())
    # A reserved octet of the last message: same size, inode, mtime and
    # envelope count; only the digest moves.
    data[len(data) - 20 + 4] ^= 0xFF
    stat = stored.stat()
    with open(stored, "r+b") as handle:
        handle.write(bytes(data))
    os.utime(stored, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    backbone.clear()
    third = _fetch(tmp_path / "c")
    assert [(hour, kind) for _cycle, hour, kind in backbone] == [(0, "atmosphere")]
    good = _payload(first)[0]["sha256"]
    assert _payload(third)[0]["sha256"] == good and _payload(third)[0]["downloaded"] is True
    # The store now serves the fresh bytes again.
    backbone.clear()
    fourth = _fetch(tmp_path / "d")
    assert backbone == [] and _payload(fourth)[0]["sha256"] == good


def test_the_front_door_knows_when_the_store_holds_the_whole_request(tmp_path, backbone, monkeypatch):
    """Such a request asks no host and runs no as-posted loop (fetch.main)."""
    assert fetch.hrrr_box_store_holds(tmp_path / "b", cycle=CYCLE, hours=HOURS) is None
    _fetch(tmp_path / "a")
    assert fetch.hrrr_box_store_holds(tmp_path / "b", cycle=CYCLE, hours=HOURS) == "s3"
    assert fetch.hrrr_box_store_holds(tmp_path / "b", cycle=CYCLE, hours=(0, 1, 2, 3)) is None
    assert fetch.hrrr_box_store_holds(tmp_path / "b", cycle=CYCLE, hours=HOURS,
                                      mode="full-file") is None
    monkeypatch.setenv(fetch_store.STORE_ENV, "off")
    assert fetch.hrrr_box_store_holds(tmp_path / "b", cycle=CYCLE, hours=HOURS) is None


def test_with_the_store_off_each_folder_downloads_its_own(tmp_path, backbone, monkeypatch):
    monkeypatch.setenv(fetch_store.STORE_ENV, "off")
    _fetch(tmp_path / "a")
    _fetch(tmp_path / "b")
    assert len(backbone) == 4 * len(HOURS)


def _member(out: str, store: str, log: str) -> None:
    os.environ[fetch_store.STORE_ENV] = store
    monkeypatch = pytest.MonkeyPatch()
    from test_fetch import _install_runtime_surface_inputs
    _install_runtime_surface_inputs(monkeypatch)
    fetch._rw_fetch_hrrr = _backbone(log=Path(log), delay=0.4)
    _fetch(Path(out))


def test_two_fetches_at_once_download_each_object_once_and_agree(tmp_path):
    store, log = tmp_path / "store", tmp_path / "downloads.log"
    ctx = multiprocessing.get_context("spawn")
    children = [ctx.Process(target=_member, args=(str(tmp_path / f"p{index}"), str(store), str(log)))
                for index in range(2)]
    for child in children:
        child.start()
    for child in children:
        child.join(180)
        assert child.exitcode == 0
    lines = log.read_text().splitlines()
    assert len(lines) == 2 * len(HOURS) and len(set(lines)) == len(lines)
    one = json.loads((tmp_path / "p0" / fetch.FETCH_MANIFEST_NAME).read_text())
    two = json.loads((tmp_path / "p1" / fetch.FETCH_MANIFEST_NAME).read_text())
    assert [(e["name"], e["sha256"]) for e in _payload(one)] == [
        (e["name"], e["sha256"]) for e in _payload(two)]
    for entry in _payload(one):
        assert os.path.samefile(tmp_path / "p0" / entry["name"], tmp_path / "p1" / entry["name"])
        assert fetch.sha256_file(tmp_path / "p1" / entry["name"]) == entry["sha256"]


def test_go_honours_fetch_out_as_the_download_root(tmp_path):
    from woof.go_cli import configured_download_dir, managed_download_dir

    request = {"source": "hrrr", "cycle": "2026-12-13T12", "hours": 7,
               "area": "40,-100,45,-95"}
    shared = tmp_path / "inputs" / "hrrr" / "2026-12-13T12"
    absolute = configured_download_dir({**request, "out": str(shared)}, request,
                                       config_dir=tmp_path / "cfg", outdir_given=True)
    assert absolute == managed_download_dir(tmp_path / "x", request, cache_root=shared)
    assert absolute.parent == shared
    # Another place on the same cycle is another request: its own folder, beside it.
    other = {**request, "area": "30,-92,35,-87"}
    assert configured_download_dir({**other, "out": str(shared)}, other,
                                   config_dir=tmp_path, outdir_given=True).parent == shared
    assert configured_download_dir({**other, "out": str(shared)}, other, config_dir=tmp_path,
                                   outdir_given=True) != absolute
    # A relative out is the configuration's (D-11) when the run writes beside it ...
    relative = configured_download_dir({**request, "out": "data/hrrr"}, request,
                                       config_dir=tmp_path / "cfg", outdir_given=False)
    assert relative.parent == (tmp_path / "cfg" / "data" / "hrrr").resolve()
    # ... and not written into by a run whose output is elsewhere.
    assert configured_download_dir({**request, "out": "data/hrrr"}, request,
                                   config_dir=tmp_path / "cfg", outdir_given=True) is None
    assert configured_download_dir(request, request, config_dir=tmp_path,
                                   outdir_given=False) is None


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="permission bits do not bind on this platform or for root")
def test_an_out_this_account_cannot_write_falls_back_to_the_run_cache(tmp_path):
    from woof.go_cli import configured_download_dir

    locked = tmp_path / "readonly"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        request = {"source": "hrrr", "cycle": "2026-12-13T12", "hours": 7}
        assert configured_download_dir({**request, "out": str(locked / "hrrr")}, request,
                                       config_dir=tmp_path, outdir_given=True) is None
    finally:
        locked.chmod(0o755)



def test_prepare_only_refuses_a_root_outside_hrrr_before_the_fetch(tmp_path, capsys, monkeypatch):
    """`go --prepare-only` asks plan review's coverage question before anything is fetched.

    The breakage (14 Dec 2026, its own prepare log): the route skipped that review, so a 1,024 km root at 2 km
    centred at 45.54 N, 122.65 W fetched 3.3 GiB of HRRR in 207.5 s before the root preparation refused it.
    107 km south the same root is covered.
    """
    import re

    from woof.cli import main as cli_main
    from woof.experiment import load_experiment
    from woof.source_coverage import config_source_coverage_refusal

    emitted = tmp_path / "pnw.toml"
    rc = cli_main(["domain", "--point=45.0,-121.0", "--root-dx", "3", "--source", "hrrr",
                   "--cycle", "2026-07-29T18", "--hours", "1", "--vram-gib", "8",
                   "--out", str(emitted)])
    assert rc == 0, capsys.readouterr().out
    text = emitted.read_text(encoding="utf-8")

    def wide_box(lat: float) -> Path:
        edited = text
        for key, value in (("ref_lat", f"{lat:.4f}"), ("ref_lon", "-122.6500"), ("stand_lon", "-122.6500"),
                           ("truelat1", f"{lat - 2.5:.2f}"), ("truelat2", f"{lat + 2.5:.2f}")):
            edited = re.sub(rf"(?m)^{key} = .*$", f"{key} = {value}", edited, count=1)
        for key, value in (("nx", "512"), ("ny", "512"), ("dx", "2000.0"), ("dy", "2000.0")):
            edited = re.sub(rf"(?m)^{key} = [0-9.]+$", f"{key} = {value}", edited, count=1)
        path = tmp_path / f"wide-{lat:.2f}.toml"
        path.write_text(edited, encoding="utf-8")
        return path

    north, south = wide_box(45.54), wide_box(44.58)
    assert config_source_coverage_refusal(load_experiment(south), "hrrr") is None
    assert config_source_coverage_refusal(load_experiment(north), "hrrr") is not None

    def no_fetch(*_args, **_kwargs):
        raise AssertionError("the fetch started for a root the source does not cover")

    monkeypatch.setattr(fetch, "fetch_hrrr", no_fetch)
    capsys.readouterr()
    rc = cli_main(["go", str(north), "--outdir", str(tmp_path / "run"), "--prepare-only"])
    said = capsys.readouterr()
    assert rc != 0
    assert "does not cover this domain" in said.out + said.err
    assert not any((tmp_path / "run").rglob("*.grib2"))
