"""One copy of each fetched object per box (woof.fetch_store), through the table routes.

The breakage these hold shut (a 16-member storm-scale WOOF-ArWen run,
10 Dec 2026): GFS 00Z, 17 files and 3,544 MB, was downloaded into 18 run
folders on one box (63.79 GB through its 30 fetch connection slots), and
HRRR 06Z 17 and 19 times.  No network here: the route's ladder transfer is
replaced by a counting stand-in that writes what a record selection writes.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import threading
import time

import pytest

from woof import fetch_connections, fetch_pool, fetch_routes, fetch_store

CYCLE = datetime(2026, 11, 18, 0)


def _body(key: str) -> bytes:
    return b"GRIB" + hashlib.sha256(key.encode()).digest() * 64 + b"7777"


def _stand_in(calls, *, selected=True, delay=0.0, log=None):
    def transfer(plan, obj, dest, *, magic, fetch, opener, progress, ladder=None, records=True):
        calls.append(obj.relpath)
        if log is not None:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(obj.relpath + "\n")
        if delay:
            time.sleep(delay)
        body = _body(obj.key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        entry = {"name": dest.name, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                 "url": f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/{obj.key}", "endpoint": "aws"}
        if selected:
            entry.update(selected_records=3, requests=2)
        return entry
    return transfer


def _fetch(out: Path, hours: int = 6) -> dict:
    plan = fetch_routes.resolve_request("gfs-pressure", cycle=CYCLE, hours=hours)
    return fetch_routes.run_plan(plan, out=out, progress=lambda *_: None, probe=lambda url: True)


def test_two_run_folders_download_each_object_once(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls))
    first = _fetch(tmp_path / "m5c-go" / "downloads" / "a")
    second = _fetch(tmp_path / "m2s-go" / "downloads" / "b")

    assert sorted(calls) == sorted(entry["relpath"] for entry in first["files"])
    assert first["concurrency"]["downloaded_files"] == 3
    assert second["concurrency"]["downloaded_files"] == 0
    assert second["concurrency"]["reused_files"] == 3
    assert second["concurrency"]["reused_bytes"] == first["concurrency"]["downloaded_bytes"]
    for one, two in zip(first["files"], second["files"]):
        assert one["sha256"] == two["sha256"] and one["bytes"] == two["bytes"]
        a = tmp_path / "m5c-go" / "downloads" / "a" / one["relpath"]
        b = tmp_path / "m2s-go" / "downloads" / "b" / two["relpath"]
        assert a.read_bytes() == b.read_bytes() == _body(fetch_routes.resolve_request(
            "gfs-pressure", cycle=CYCLE, hours=6).objects[first["files"].index(one)].key)
        assert os.path.samefile(a, b)  # a link, not a second copy on disk


def test_an_overlapping_request_shares_the_leads_it_has_in_common(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls))
    _fetch(tmp_path / "short", hours=6)
    longer = _fetch(tmp_path / "long", hours=12)
    assert len(calls) == 5  # f000-f006 once, then only f009 and f012
    assert longer["concurrency"]["reused_files"] == 3
    assert longer["concurrency"]["downloaded_files"] == 2


def test_fetches_running_at_once_wait_for_one_download(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls, delay=0.3))
    results = {}

    def member(name):
        results[name] = _fetch(tmp_path / name)

    threads = [threading.Thread(target=member, args=(f"m{index}",)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(calls) == 3
    assert sum(result["concurrency"]["downloaded_files"] for result in results.values()) == 3
    assert sum(result["concurrency"]["reused_files"] for result in results.values()) == 9


def _process_member(out, store, log):
    os.environ[fetch_store.STORE_ENV] = store
    from woof import fetch_routes as routes
    routes._download_along_ladder = _stand_in([], delay=0.3, log=log)
    plan = routes.resolve_request("gfs-pressure", cycle=CYCLE, hours=6)
    routes.run_plan(plan, out=Path(out), progress=lambda *_: None, probe=lambda url: True)


def test_separate_processes_on_one_box_download_each_object_once(tmp_path):
    store, log = tmp_path / "store", tmp_path / "downloads.log"
    ctx = multiprocessing.get_context("spawn")
    children = [ctx.Process(target=_process_member, args=(str(tmp_path / f"p{index}"), str(store), str(log)))
                for index in range(3)]
    for child in children:
        child.start()
    for child in children:
        child.join(120)
        assert child.exitcode == 0
    assert len(log.read_text().splitlines()) == 3


def test_a_whole_object_moved_for_a_selection_stays_in_its_own_folder(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls, selected=False))
    _fetch(tmp_path / "a")
    second = _fetch(tmp_path / "b")
    assert len(calls) == 6
    assert second["concurrency"]["downloaded_files"] == 3


def test_a_changed_stored_copy_is_fetched_again(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls))
    first = _fetch(tmp_path / "a")
    stored = Path(first["files"][0]["box_store"])
    (tmp_path / "a" / first["files"][0]["relpath"]).unlink()
    stored.write_bytes(b"GRIB damaged 7777")
    second = _fetch(tmp_path / "b")
    assert len(calls) == 4
    assert second["files"][0]["downloaded"] is True
    assert (tmp_path / "b" / second["files"][0]["relpath"]).read_bytes() == _body(
        fetch_routes.resolve_request("gfs-pressure", cycle=CYCLE, hours=6).objects[0].key)


def test_a_substituted_transport_keeps_its_own_bytes(tmp_path, monkeypatch):
    seen = []

    def offline(url, dest, *, magic, opener=None):
        seen.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_body(url))
        return {"name": dest.name, "bytes": dest.stat().st_size, "sha256": "x", "url": url}

    plan = fetch_routes.resolve_request("gfs-pressure", cycle=CYCLE, hours=6)
    for name in ("a", "b"):
        fetch_routes.run_plan(plan, out=tmp_path / name, downloader=offline,
                              progress=lambda *_: None, probe=lambda url: True)
    assert len(seen) == 6
    assert not (Path(os.environ[fetch_store.STORE_ENV]) / "gfs-pressure").exists()


def test_the_store_can_be_switched_off(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls))
    monkeypatch.setenv(fetch_store.STORE_ENV, "off")
    _fetch(tmp_path / "a")
    _fetch(tmp_path / "b")
    assert len(calls) == 6


def test_unused_old_objects_are_pruned_and_linked_ones_kept(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls))
    payload = _fetch(tmp_path / "a")
    slots = [Path(entry["box_store"]) for entry in payload["files"]]
    (tmp_path / "a" / payload["files"][0]["relpath"]).unlink()  # that run folder's copy is gone
    root = Path(os.environ[fetch_store.STORE_ENV])
    later = time.time() + 25 * 3600
    fetch_store._pruned.discard(str(root))
    assert fetch_store.prune(root, now=later) == 1
    assert not slots[0].exists() and slots[1].exists() and slots[2].exists()
    fetch_store._pruned.discard(str(root))
    assert fetch_store.prune(root, now=time.time()) == 0


def test_a_fetch_starts_before_the_store_is_cleared(tmp_path, monkeypatch):
    # 21 Dec 2026: 105 s with nothing printed before the first byte of a regional start, while the process walked a
    # shared store of 79,965 folders.
    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls))
    release, cleared = threading.Event(), threading.Event()

    def slow(root, **_options):
        release.wait(30)
        cleared.set()
        return 0

    monkeypatch.setattr(fetch_store, "prune", slow)
    threading.Timer(10, release.set).start()  # the old order ends too, late
    try:
        _fetch(tmp_path / "a")
        assert calls and not cleared.is_set()
    finally:
        release.set()
    root = Path(os.environ[fetch_store.STORE_ENV])
    for _ in range(200):
        if (root / fetch_store.PRUNE_STAMP).is_file():
            break
        time.sleep(0.05)
    assert cleared.is_set() and (root / fetch_store.PRUNE_STAMP).is_file()
    # cleared a moment ago, by this process or another: no walk
    assert fetch_store.prune_behind(root) is None


@pytest.mark.skipif(os.name == "nt", reason="an open lock file cannot be removed there; the locks stay")
def test_the_locks_of_objects_that_are_gone_go_and_a_waiting_fetch_takes_the_new_one(tmp_path):
    root = tmp_path / "store"
    slot = fetch_store.object_slot(root, source="hrrr", key="hrrr.20261130/conus/x.grib2", selection={})
    fetch_store.hold(fetch_store.lock_path(slot), name="x").release()
    fetch_store._pruned.discard(str(root))
    fetch_store.prune(root, now=time.time())
    assert fetch_store.lock_path(slot).exists()  # not old yet
    stale = open(fetch_store.lock_path(slot), "a+b")  # a fetch that has opened the lock and not taken it
    fetch_store._pruned.discard(str(root))
    fetch_store.prune(root, now=time.time() + 25 * 3600)
    assert not slot.parent.exists()
    assert fetch_store._try_lock(stale) and fetch_store._lock_removed(stale)
    held = fetch_store.hold(fetch_store.lock_path(slot), name="x")
    assert fetch_store.lock_path(slot).exists() and not fetch_store._lock_removed(held._handle)
    held.release()
    stale.close()


def test_the_default_store_sits_on_the_fetch_folder_s_own_file_system(tmp_path, monkeypatch):
    monkeypatch.delenv(fetch_store.STORE_ENV, raising=False)
    root = fetch_store.store_root(tmp_path / "runs" / "m5c-go" / "downloads" / "x")
    assert root is not None and root.name in (fetch_store.STORE_NAME, "fetch-store")
    assert root.parent.stat().st_dev == tmp_path.stat().st_dev
    assert tmp_path.resolve().is_relative_to(root.parent.resolve()) or os.name == "nt"


def test_a_busy_box_does_not_shrink_a_default_pool_to_one_file(monkeypatch):
    # Seven other woof processes hold 29 of the box's 30 slots at the instant
    # this fetch sizes its pool (storm-scale member a8ifs: ECMWF's 17
    # files then came one after another for 61.5 s).
    monkeypatch.setattr(fetch_connections, "free_slots", lambda: 1)
    monkeypatch.delenv("WOOF_FETCH_ROW", raising=False)
    row = fetch_pool.worker_profile()["workers"]
    assert fetch_pool.resolve_file_workers(None) == row
    assert fetch_pool.resolve_file_workers(row) == row
    # Each file's streams still come from what is free: one apiece.
    assert fetch_pool.chunk_streams_per_file(None, files=17) == 1


def test_an_assigned_share_still_bounds_the_pool(monkeypatch):
    monkeypatch.setattr(fetch_connections, "free_slots", lambda: 1)
    token = fetch_connections.ASSIGNED_SHARE.set(3)
    try:
        assert fetch_pool.resolve_file_workers(None) == 3
    finally:
        fetch_connections.ASSIGNED_SHARE.reset(token)


# ---------------------------------------------------------------------------
# The roster's GEFS donor: built once per box and cycle (python -m woof.ensemble.roster donor)
# ---------------------------------------------------------------------------

def _donor_roster():
    from woof.ensemble import roster as R
    return R.validate({
        "schema": "gpuwm.roster.v1", "roster": "storm-scale-8", "cycle": "2026-11-18T06", "hours": 12,
        "place": {"lat": 30.0, "lon": -80.0},
        "centre": {"hex": {"source": "hrrr-gfs", "cycle": "2026-11-18T06", "boundaryCycle": "2026-11-18T00"},
                   "regional": {"initialSource": "hrrr-gfs", "cycle": "2026-11-18T06",
                                "source": "gfs-pressure", "boundaryCycle": "2026-11-18T00"}},
        "hex": {"coreRadiusKm": 600, "fineDxM": 3000, "backgroundKm": 96, "physics": "hrrrv5"},
        "regional": {"domain": {"lat": 30.5, "lon": -80.5, "widthKm": 1500, "heightKm": 1100},
                     "dxKm": 3, "physics": "hrrr"},
        "lattice": {"kind": "regional-domain", "mask": "hex-core"},
        "donors": {"gefs": {"cycle": "2026-11-18T00", "validAt": "2026-11-18T06",
                            "select": {"fields": ["z500", "u850", "v850", "mslp"], "leadsHours": [6, 12],
                                       "box": "regional.domain"}}},
        "rows": [{"id": "m5", "engine": "regional", "start": "centre",
                  "perturbation": {"kind": "anomaly", "donor": "gefs", "member": "eof2", "sign": 1,
                                   "scale": 1.0, "at": ["start", "boundaries"]},
                  "stochastic": {"sppt": True, "skeb": True, "seed": 5}}]})


def _donor_stand_ins(monkeypatch, calls):
    import numpy as np
    from woof.ensemble import roster as R

    def ranged(url, destination, wanted, *, retries=5):
        calls.append(url)
        time.sleep(0.05)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"GRIB" + url.encode() + b"7777")
        return {"url": url, "cached": False, "records": len(wanted), "bytes": destination.stat().st_size}

    def decode(files, box):
        seed = int(hashlib.sha256(files["a"].read_bytes()).hexdigest()[:8], 16)
        return {"seed": seed}, (np.arange(3.0), np.arange(4.0))

    def assemble(planes):
        return np.random.default_rng(planes["seed"]).random((2, 3, 4)).astype(np.float32)

    monkeypatch.setattr(R, "_ranged", ranged)
    monkeypatch.setattr(R, "_decode_member", decode)
    monkeypatch.setattr(R, "_assemble", assemble)


def test_a_second_donor_for_the_same_cycle_is_linked_not_fetched(tmp_path, monkeypatch):
    from woof.ensemble import roster as R
    calls: list[str] = []
    _donor_stand_ins(monkeypatch, calls)
    roster = _donor_roster()
    first = R.prepare_gefs_donor(roster, tmp_path / "donor-gefs-2026111800", members=("p01", "p02"),
                                 log=lambda *_: None)
    fetched = len(calls)
    assert fetched == 2 * 2 * 3  # two members, three knots (f006, f012, f018), a and b files
    second = R.prepare_gefs_donor(roster, tmp_path / "donor16-gefs-2026111800", members=("p01", "p02"),
                                  log=lambda *_: None)
    assert len(calls) == fetched
    assert first.read_bytes() == second.read_bytes()
    document = json.loads(second.read_text())
    store = R.DonorStore(second)
    for name in document["files"]:
        assert os.path.samefile(first.parent / name, second.parent / name)
    assert store.document["files"] == json.loads(first.read_text())["files"]


def test_donors_asked_for_at_once_build_once(tmp_path, monkeypatch):
    from woof.ensemble import roster as R
    calls: list[str] = []
    _donor_stand_ins(monkeypatch, calls)
    roster = _donor_roster()
    paths = {}

    def build(name):
        paths[name] = R.prepare_gefs_donor(roster, tmp_path / name, members=("p01", "p02"), log=lambda *_: None)

    threads = [threading.Thread(target=build, args=(f"d{index}",)) for index in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(calls) == 12
    assert len({path.read_bytes() for path in paths.values()}) == 1


# ---------------------------------------------------------------------------
# Decode as the leads land: a GFS-edged member starts on its start needs
# ---------------------------------------------------------------------------

def test_gfs_pressure_prepares_as_its_leads_land_and_derived_terrain_stays_whole():
    from woof import runplan, source_cli
    from types import SimpleNamespace
    # A storm-scale ensemble's centre: HRRR inside, GFS 00Z at the edges.
    assert source_cli.as_posted_refusal("gfs-pressure") is None
    assert runplan._staged_beside_refusal({"source": "gfs-pressure"}, SimpleNamespace(domains=(object(),)),
                                          separate_initial=True) is None
    # ECMWF open data derives terrain from the window's first lead where a lead has no orography.
    assert "whole_cycle" in source_cli.as_posted_refusal("ecmwf-open-data")
    # Not yet shown equal at working size.
    assert "whole_cycle" in source_cli.as_posted_refusal("gdas")


def test_as_posted_the_start_and_first_edge_land_before_the_rest_move(tmp_path, monkeypatch):
    # A storm-scale ensemble's centre member at 518 x 380 x 49 (a 16 GB card, 11 Dec 2026): with 17 GFS leads
    # moving ten at a time, f006 landed at 123.8 s and the preparation beside the fetch waited for it.
    order: list[tuple[str, str]] = []
    lock = threading.Lock()
    inner = _stand_in([], delay=0.2)

    def transfer(plan, obj, dest, **kwargs):
        with lock:
            order.append(("start", obj.relpath))
        entry = inner(plan, obj, dest, **kwargs)
        with lock:
            order.append(("end", obj.relpath))
        return entry

    monkeypatch.setattr(fetch_routes, "_download_along_ladder", transfer)
    plan = fetch_routes.resolve_request("gfs-pressure", cycle=CYCLE, hours=12)
    leads = []
    payload = fetch_routes.run_plan(plan, out=tmp_path / "a", progress=lambda *_: None, probe=lambda url: True,
                                    on_lead=lambda lead, entries, composed: leads.append(lead))
    first = {obj.relpath for obj in plan.objects if obj.lead in plan.leads[:2]}
    later_starts = [index for index, (kind, name) in enumerate(order) if kind == "start" and name not in first]
    first_ends = [index for index, (kind, name) in enumerate(order) if kind == "end" and name in first]
    assert len(first) == 2 and max(first_ends) < min(later_starts)
    assert leads == list(plan.leads)
    assert payload["concurrency"]["files"] == len(plan.objects)
    assert payload["concurrency"]["start_needs_first"]["files"] == 2


def test_as_posted_later_leads_wait_for_the_separate_start(tmp_path, monkeypatch):
    order: list[str] = []
    inner = _stand_in([])

    def transfer(plan, obj, dest, **kwargs):
        order.append(obj.relpath)
        return inner(plan, obj, dest, **kwargs)

    monkeypatch.setattr(fetch_routes, "_download_along_ladder", transfer)
    plan = fetch_routes.resolve_request("gfs-pressure", cycle=CYCLE, hours=12)
    token = fetch_routes.LATER_LEADS_AFTER.set(lambda: order.append("analysis down"))
    try:
        fetch_routes.run_plan(plan, out=tmp_path / "a", progress=lambda *_: None, probe=lambda url: True,
                              on_lead=lambda *_: None)
    finally:
        fetch_routes.LATER_LEADS_AFTER.reset(token)
    assert order.index("analysis down") == 2 and len(order) == len(plan.objects) + 1


def test_leads_of_one_archive_object_have_their_own_slots(tmp_path):
    """THE BREAKAGE THIS PREVENTS (11 to 20 Dec 2026): one GEFS reforecast object holds every lead, the slot's key did
    not name the lead, and every later lead was linked to the first one's records; each such start was refused."""
    from types import SimpleNamespace

    from woof import fetch_routes

    plan = SimpleNamespace(source_id="gefs-reforecast", companion_cache=None, supplement=None)

    def slot(lead, member_index):
        obj = SimpleNamespace(key="GEFSv12/reforecast/2019/2019011500/c00/Days:1-10/weasd_sfc_2019011500_c00.grib2",
                              url="", record_index=None, member_index=member_index, member_ordinal=0, index_key="x.idx",
                              lead=lead, role="state")
        return fetch_routes._box_store_slot(tmp_path, plan, obj)

    assert slot(3, {"format": "wgrib2"}) != slot(6, {"format": "wgrib2"})
    assert slot(3, {"format": "wgrib2"}) == slot(3, {"format": "wgrib2"})
    assert slot(3, None) == slot(6, None)                  # an object without members is one lead's already


def test_a_request_the_store_holds_asks_no_host_and_waits_for_nothing(tmp_path, monkeypatch):
    """With every object in the box store, a fetch into a new folder links them at once.

    The breakage (AIGFS 2026-12-21T00Z on the four-card machine, 21 Dec 2026): `woof go` into a new folder asked
    NOMADS whether each lead was posted for 24 s of its fetch stage while all four objects sat in the store, then
    linked them in under a second; a longer window waited minutes the same way.
    """
    from woof import fetch, runplan

    calls: list[str] = []
    monkeypatch.setattr(fetch_routes, "_download_along_ladder", _stand_in(calls))
    plan = fetch_routes.resolve_request("gfs-pressure", cycle=CYCLE, hours=6)
    later = tmp_path / "m2s-go" / "downloads" / "b"
    assert not fetch_routes.request_stored(plan, later)
    _fetch(tmp_path / "m5c-go" / "downloads" / "a")
    assert fetch_routes.request_stored(plan, later) and len(calls) == 3

    monkeypatch.setattr(fetch, "_route_stream_downloader", lambda *args: None)
    monkeypatch.setattr(fetch, "_posting_loop", lambda *a, **k: pytest.fail("a posting wait for stored objects"))
    monkeypatch.setattr(fetch, "require_published_cycle", lambda *a, **k: pytest.fail("a host was asked"))
    args = runplan._parse_fetch_arguments(["--source", "gfs-pressure", "--cycle", f"{CYCLE:%Y-%m-%dT%H}",
                                           "--hours", "6", "--out", str(later)])
    assert fetch._fetch_main(args) == 0
    assert len(calls) == 3  # every object linked, none moved again
    manifest = json.loads((later / "fetch-manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 3


def _grib2(codes) -> bytes:
    """One GRIB2 message a (discipline, category, parameter): the sections a walk reads, no field."""
    out = b""
    for discipline, category, parameter in codes:
        section4 = (34).to_bytes(4, "big") + b"\x04" + bytes(4) + bytes([category, parameter]) + bytes(23)
        body = section4 + b"7777"
        out += b"GRIB\x00\x00" + bytes([discipline, 2]) + (16 + len(body)).to_bytes(8, "big") + body
    return out


def test_a_folder_an_earlier_version_filled_gets_the_records_it_lacks(tmp_path, monkeypatch):
    """RRFS files of 3.0.20 and earlier hold no cloud and no rain; 3.1 reads both at the edges.  A run that went on in
    such a folder called them already present and stopped in preparation for want of cloud ice (24 December 2026)."""
    from woof.fetch import PROFILE_IDX_NAMES

    codes = {name: code for code, name in PROFILE_IDX_NAMES.items()}
    old = {"prslev": ["HGT", "TMP", "SPFH", "UGRD", "VGRD"],
           "2dfld": ["PRES", "HGT", "TMP", "LAND", "ICEC", "WEASD", "SNOD", "SPFH", "UGRD", "VGRD", "TSOIL", "SOILW"]}
    new = {"prslev": old["prslev"] + ["CLMR", "ICMR", "RWMR", "SNMR", "GRLE"], "2dfld": old["2dfld"] + ["RH"]}
    holds, calls, said = old, [], []

    def transfer(plan, obj, dest, *, magic, fetch, opener, progress, ladder=None, records=True):
        calls.append(obj.role)
        body = _grib2(codes[name] for name in holds[obj.role])
        dest.write_bytes(body)
        return {"name": dest.name, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "url": "https://x/" + obj.key,
                "endpoint": "aws", "selected_records": len(holds[obj.role])}

    monkeypatch.setattr(fetch_routes, "_download_along_ladder", transfer)
    monkeypatch.setattr(fetch_store, "store_root", lambda out: None)
    plan = fetch_routes.resolve_request("rrfs", cycle=datetime(2026, 12, 22, 18), hours=0)

    def run():
        calls.clear()
        return fetch_routes.run_plan(plan, out=tmp_path, progress=lambda text, *_: said.append(text),
                                     probe=lambda url: True)

    run()
    # As the earlier version left it: its receipts do not name their selection.
    for path in [tmp_path / "fetch-manifest.json", *(tmp_path / ".fetch-verified").iterdir()]:
        path.write_text("\n".join(line for line in path.read_text().splitlines() if "record_select" not in line)
                        .replace(",\n    }", "\n    }").replace(",\n  }", "\n  }"))
        json.loads(path.read_text())
    assert not fetch_routes.request_cached(plan, tmp_path)
    holds = new
    run()
    assert sorted(calls) == ["2dfld", "prslev"]
    assert any("without CLMR, GRLE, ICMR, RH, RWMR, SNMR" in line for line in said)
    assert not list(tmp_path.glob("*reject*")) and fetch_routes.request_cached(plan, tmp_path)
    run()
    assert calls == []

    # What the provider did not publish is asked for once, not at every start.
    holds = old
    for path in tmp_path.glob("rrfs.*"):
        path.unlink()
    run()
    run()
    assert calls == []
