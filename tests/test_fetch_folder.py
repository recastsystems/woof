"""A run never moves a file it finds in the folder it was given (woof.fetch_folder).

The breakage these hold shut (``woof go CONFIG --data-dir D``, HRRR 19 May 2025
20Z, 15 Dec 2026): D held files its manifest did not list beside the lead
markers of the fetch that brought them.  The preparation started on the markers
while the fetch moved those files aside to download them again, and the run
ended with "No such file or directory".  No network here: the host is a table
of made-up GRIB messages with their index, and the Rust backbone a stand-in
that cuts them as the real one does.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from woof import fetch, fetch_as_posted, fetch_endpoints
from woof import source_readiness as readiness
from tools import download_hrrr_native_subset as transport

CYCLE = datetime(2025, 5, 19, 20)
EXTRAS = ("OMEGA", "QNC", "QNI", "QNR")
AREA = "31.0,-103.0,39.5,-92.0"


class Host:
    """Every object of one cycle: ``(variable, level, message)`` rows and their index."""

    def __init__(self, cycle=CYCLE):
        self.cycle = cycle
        self.downloads: list[tuple[int, str]] = []
        #: Called before each download lands.
        self.before = lambda hour, kind: None

    def rows(self, hour: int, product: str):
        if product == "wrfnat":
            every = transport.atmosphere_selectors(EXTRAS, analyzed_aerosol=True)
            names = [tuple(selector.split("|")[-1].split(":", 1)) for selector in every]
            names += list(transport.OPTIONAL_SURFACE_FIELDS) + [("REFC", "entire atmosphere")]
        else:
            names = [tuple(selector.split("|")[-1].split(":", 1))
                     for selector in transport.soil_selectors()] + [("GUST", "surface")]
        # A message's length says its cycle, hour, product and place.
        seed = self.cycle.day * 3 + self.cycle.hour + hour * 5 + (product == "wrfprs")
        found = []
        for at, (name, level) in enumerate(names):
            size = 20 + (at * 7 + seed) % 61
            found.append((name, level, b"GRIB\0\0\0\2" + size.to_bytes(8, "big")
                          + bytes([at % 251]) * (size - 20) + b"7777"))
        return found

    def index(self, hour: int, product: str) -> bytes:
        lines, offset = [], 0
        for number, (name, level, message) in enumerate(self.rows(hour, product), 1):
            lines.append(f"{number}:{offset}:d={self.cycle:%Y%m%d%H}:{name}:{level}:anl:")
            offset += len(message)
        return ("\n".join(lines) + "\n").encode("ascii")

    def whole(self, hour: int, product: str) -> bytes:
        return b"".join(message for _n, _l, message in self.rows(hour, product))

    def cut(self, hour: int, product: str, selectors) -> tuple[bytes, int]:
        wanted = {pair for selector in selectors
                  for pair in fetch._expand_selector(selector)}
        taken = [message for name, level, message in self.rows(hour, product)
                 if (name, level) in wanted]
        return b"".join(taken), len(taken)

    def backbone(self, *, cycle, hour, kind, mode, out, analyzed_aerosol=False,
                 extras=(), **_ignored):
        self.before(hour, kind)
        self.downloads.append((hour, kind))
        if kind == "atmosphere":
            optional = transport.optional_surface_selectors(transport.OPTIONAL_SURFACE_FIELDS)
            data, records = self.cut(hour, "wrfnat", transport.atmosphere_selectors(
                extras, analyzed_aerosol=analyzed_aerosol) + optional)
            name = f"hrrr.t{cycle:%H}z.wrfnatf{hour:02d}.grib2"
        else:
            optional = None
            data, records = self.cut(hour, "wrfprs", transport.soil_selectors())
            name = f"hrrr.t{cycle:%H}z.wrfprsf{hour:02d}.grib2"
        assert not (Path(out) / name).exists(), f"{name} is somebody's file"
        (Path(out) / name).write_bytes(data)
        return {"name": name, "idx_name": None, "mode": "idx-subset",
                "mode_reason": "fixture", "bytes": len(data), "wall_seconds": 0.1,
                "source": "aws", "grib_url": f"https://example.invalid/{name}",
                "selected_record_count": records,
                "probe": {"idx_covers_object": True, "idx_record_count": records},
                **({"optional_surface": list(optional)} if optional else {})}

    def answer(self, url):
        hour = int(url.split("wrf", 1)[1][4:6])
        product = "wrf" + url.split("wrf", 1)[1][:3]
        assert url.endswith(".idx") and f"{self.cycle:%Y%m%d}" in url, url
        return self.index(hour, product), {}


@pytest.fixture
def host(monkeypatch):
    from test_fetch import _install_runtime_surface_inputs
    _install_runtime_surface_inputs(monkeypatch)
    from woof import fetch_store, rustwx_fetch

    # Every download here is this folder's own, so each one is counted.
    monkeypatch.setenv(fetch_store.STORE_ENV, "off")
    host = Host()
    monkeypatch.setattr(fetch, "_rw_fetch_hrrr", host.backbone)
    monkeypatch.setattr(transport, "_request_bytes", lambda url: host.answer(url))
    monkeypatch.setattr(rustwx_fetch, "find_fetch_bin", lambda: Path("rw_fetch"))
    monkeypatch.setattr(fetch, "select_fetch_engine", lambda *_a, **_k: fetch.FetchEngineChoice(
        engine="rust", binary=Path("rw_fetch"), selection="rust"))
    posted = {"answer": readiness.POSTED, "endpoint": "s3", "url": None}
    monkeypatch.setattr(readiness, "lead_answer", lambda *_a, **_k: dict(posted))
    monkeypatch.setattr(readiness, "need_answer", lambda *_a, **_k: dict(posted))
    monkeypatch.setattr(fetch, "require_published_cycle", lambda *_a, **_k: None)
    monkeypatch.setattr(fetch, "_posted_hrrr_transport", lambda *_a, **_k: "s3")
    monkeypatch.setattr(fetch, "resolve_hrrr_transport", lambda *_a, **_k: "s3")
    return host


def run_fetch(out, *, hours=2, note=None, extras=EXTRAS, aerosol=False, area=AREA, options=()):
    """``woof fetch``, as a run starts it when ``note`` is given."""

    from woof.cli import parse_fetch_arguments

    args = parse_fetch_arguments([
        "--source", "hrrr", "--cycle", f"{CYCLE:%Y-%m-%dT%H}", "--hours", str(hours),
        f"--area={area}", "--out", str(out),
        "--native-extras", ",".join(extras) or "none",
        *(["--analyzed-aerosol"] if aerosol else []), *options])
    args.folder_note = note
    assert args.func(args) == 0
    return args


def names(hours=(0, 1, 2)):
    return [f"hrrr.t20z.{kind}f{hour:02d}.grib2" for hour in hours
            for kind in ("wrfnat", "soil")]


def stamps(folder, only=None):
    """Each file's name, inode, size, times and bytes: what "left in place" means."""

    found = {}
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and (only is None or path.name in only):
            stat = path.stat()
            found[path.name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns,
                                hashlib.sha256(path.read_bytes()).hexdigest())
    return found


def moved(folder):
    return [path.name for path in Path(folder).rglob("*")
            if any(mark in path.name for mark in (".rejected-", "quarantine-", ".inventory-change-"))]


def listed(folder):
    manifest = json.loads((Path(folder) / fetch.FETCH_MANIFEST_NAME).read_text())
    return sorted(entry["name"] for entry in manifest["files"]
                  if entry["role"] in ("atmosphere", "soil"))


def note_of(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------


def test_a_marked_lead_is_never_moved_while_the_fetch_goes_on(host, tmp_path, monkeypatch):
    """The reported run: a manifest that lists f00 only, beside the markers of all three leads."""

    folder = tmp_path / "D"
    run_fetch(folder)
    run_fetch(folder, hours=0)
    assert listed(folder) == sorted(names((0,)))
    assert (folder / "posting" / "f002.json").is_file()
    before = stamps(folder, names())
    host.downloads.clear()
    # A preparation reads what a marker names the moment the marker is there.
    missing = []

    def watch(*_args):
        for marker in (folder / "posting").glob("f[0-9]*.json"):
            for item in json.loads(marker.read_text())["objects"]:
                if not (folder / item["name"]).is_file():
                    missing.append((marker.name, item["name"]))
    host.before = watch
    real = fetch._quarantine_rejected
    monkeypatch.setattr(fetch, "_quarantine_rejected",
                        lambda *args, **kwargs: (real(*args, **kwargs), watch())[0])
    run_fetch(folder, note=tmp_path / "run" / "fetch-folder.json")
    assert missing == []
    assert moved(folder) == []
    assert stamps(folder, names()) == before
    assert host.downloads == []  # every file here matches, so none is fetched again
    assert listed(folder) == sorted(names())
    assert note_of(tmp_path / "run" / "fetch-folder.json")["folder"] == str(folder)


def test_a_marker_whose_file_is_gone_or_shorter_does_not_start_a_preparation(host, tmp_path):
    folder = tmp_path / "D"
    run_fetch(folder)
    (folder / names()[2]).unlink()
    (folder / names()[4]).write_bytes(b"GRIB")
    seen = []
    host.before = lambda hour, kind: seen.append(
        sorted(path.name for path in (folder / "posting").glob("f[0-9]*.json")))
    run_fetch(folder)
    assert seen and all("f001.json" not in there and "f002.json" not in there
                        for there in seen[:1])
    assert listed(folder) == sorted(names())


def test_a_fetch_run_again_never_narrows_the_receipt(host, tmp_path, monkeypatch):
    """Run again over a finished window, the receipt listed f00 alone, then f01: a fetch
    stopped there left files no receipt listed, the state of the reported run."""

    folder = tmp_path / "D"
    run_fetch(folder)
    seen = []
    real = fetch.write_fetch_manifest
    monkeypatch.setattr(fetch, "write_fetch_manifest", lambda out, payload: (
        seen.append(payload["forecast_hours"]), real(out, payload))[1])
    run_fetch(folder)
    assert seen and all(hours == [0, 1, 2] for hours in seen)


def test_files_downloaded_by_hand_are_used_where_they_match_and_left_where_they_do_not(
        host, tmp_path, capsys):
    """Whole objects somebody downloaded, one of them of another day and one cut short."""

    folder = tmp_path / "D"
    folder.mkdir()
    other = Host(datetime(2025, 5, 18, 20))
    (folder / names()[0]).write_bytes(host.whole(0, "wrfnat"))
    (folder / names()[2]).write_bytes(other.whole(1, "wrfnat"))
    (folder / names()[4]).write_bytes(host.whole(2, "wrfnat")[:-9])
    for hour in (0, 1, 2):
        (folder / f"hrrr.t20z.wrfprsf{hour:02d}.grib2").write_bytes(host.whole(hour, "wrfprs"))
    (folder / "notes.txt").write_text("mine")
    before = stamps(folder)
    note = tmp_path / "run" / "fetch-folder.json"
    args = run_fetch(folder, note=note)
    assert stamps(folder) == before
    said = note_of(note)
    chosen = Path(said["folder"])
    assert chosen.parent == folder and chosen.name.startswith("request-") and args.out == chosen
    assert set(said["left"]) == {names()[2], names()[4]}
    assert "its messages are not the ones" in said["left"][names()[2]]
    assert "not a whole GRIB file" in said["left"][names()[4]]
    assert said["used"] == [names()[0]]
    assert listed(chosen) == sorted(names()) and moved(folder) == []
    assert os.path.samefile(chosen / names()[0], folder / names()[0])
    assert (0, "atmosphere") not in host.downloads and len(host.downloads) == 5
    manifest = json.loads((chosen / fetch.FETCH_MANIFEST_NAME).read_text())
    entry = next(item for item in manifest["files"] if item["name"] == names()[0])
    assert entry["mode"] == "full-file" and entry["downloaded"] is False
    out = capsys.readouterr().out
    assert names()[2] in out and str(chosen) in out
    # The run says it too, as notes, the one form every launch relays to the terminal.
    from woof import fetch_folder

    run_folder = fetch_folder.RunFolder(note.parent, folder, what="a woof go run",
                                        say=fetch_folder.say_note)
    note.write_text(json.dumps(said))
    assert run_folder.settled() and run_folder.folder == chosen
    run_folder.release()
    told = capsys.readouterr().err.splitlines()
    assert told and all(line.startswith("note: ") for line in told)
    assert any(names()[2] in line for line in told) and str(chosen) in told[-1]
    # The same run again finds its own folder whole and downloads nothing.
    host.downloads.clear()
    assert run_fetch(folder, note=note).out == chosen
    assert host.downloads == [] and stamps(folder) == before


def test_the_users_own_wrfprs_file_stays_when_only_the_soil_is_fetched(host, tmp_path):
    """The backbone lands the soil records under the name of the whole wrfprs file."""

    folder = tmp_path / "D"
    run_fetch(folder, hours=1)
    own = folder / "hrrr.t20z.wrfprsf02.grib2"
    own.write_bytes(host.whole(2, "wrfprs"))
    before = stamps(folder, [own.name, *names((0, 1))])
    run_fetch(folder, note=tmp_path / "n.json")
    assert stamps(folder, before) == before and moved(folder) == []
    assert listed(folder) == sorted(names())
    assert not list(folder.glob(".landing-*"))


def test_a_half_finished_fetch_resumes_in_its_own_folder(host, tmp_path):
    """One hour landed and was never claimed; its soil file was fetched again every time."""

    folder = tmp_path / "D"
    run_fetch(folder)
    manifest = json.loads((folder / fetch.FETCH_MANIFEST_NAME).read_text())
    manifest["files"] = [item for item in manifest["files"] if item.get("forecast_hour") == 0]
    manifest["forecast_hours"] = [0]
    (folder / fetch.FETCH_MANIFEST_NAME).write_text(json.dumps(manifest))
    for name in (names()[4], names()[5], "posting/f001.json", "posting/f002.json"):
        (folder / name).unlink()
    before = stamps(folder, names((0, 1)))
    host.downloads.clear()
    note = tmp_path / "n.json"
    run_fetch(folder, note=note)
    assert note_of(note)["folder"] == str(folder) and note_of(note)["left"] == {}
    assert sorted(host.downloads) == [(2, "atmosphere"), (2, "soil")]
    assert stamps(folder, names((0, 1))) == before and listed(folder) == sorted(names())


def test_files_fetched_without_the_starts_own_records_are_named_and_left(host, tmp_path):
    """A folder an earlier release fetched: no vertical velocity and no numbers in it."""

    folder = tmp_path / "D"
    run_fetch(folder, extras=())
    before = stamps(folder)
    note = tmp_path / "n.json"
    args = run_fetch(folder, note=note)
    said = note_of(note)
    assert said["left"] == {name: "it was fetched without OMEGA, QNC, QNI, QNR"
                            for name in names() if "wrfnat" in name}
    assert sorted(said["used"]) == sorted(name for name in names() if "soil" in name)
    assert stamps(folder) == before and listed(args.out) == sorted(names())


def test_more_records_than_asked_for_still_serve(host, tmp_path):
    folder = tmp_path / "D"
    run_fetch(folder)
    before = stamps(folder, names())
    host.downloads.clear()
    note = tmp_path / "n.json"
    run_fetch(folder, note=note, extras=("OMEGA",))
    assert note_of(note)["folder"] == str(folder) and host.downloads == []
    assert stamps(folder, names()) == before
    manifest = json.loads((folder / fetch.FETCH_MANIFEST_NAME).read_text())
    assert manifest["native_extras"] == list(EXTRAS)


OTHER_RUN = """
import sys
from woof import fetch_folder
held = fetch_folder.Use(sys.argv[1], sys.argv[2] or None, "a woof go run")
print("held", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def other_run():
    """Another process that reads a folder until it is told to stop."""

    started = []

    def start(folder, key=""):
        process = subprocess.Popen(
            [sys.executable, "-c", OTHER_RUN, str(folder), key or ""],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            cwd=Path(fetch.__file__).resolve().parents[1])
        started.append(process)
        assert process.stdout.readline().strip() == "held"
        return process
    yield start
    for process in started:
        process.stdin.close()
        process.wait(30)


def test_two_runs_share_a_folder_for_one_request_and_not_for_two(host, tmp_path, other_run):
    from woof import fetch_folder

    folder = tmp_path / "D"
    first = run_fetch(folder, note=tmp_path / "a.json")
    key = note_of(tmp_path / "a.json")["request"]
    assert first.out == folder
    before = stamps(folder)
    running = other_run(folder, key)
    assert [one["pid"] for one in fetch_folder.readers(folder)] == [running.pid]
    # The same request: the same folder.
    assert run_fetch(folder, note=tmp_path / "b.json").out == folder
    # One hour less of the same cycle would have written the receipt and the
    # markers the first run is reading over again.
    before = stamps(folder)
    host.downloads.clear()
    second = run_fetch(folder, hours=1, note=tmp_path / "c.json").out
    assert second.parent == folder and host.downloads == []
    assert "using it for another request" in note_of(tmp_path / "c.json")["why"]
    assert stamps(folder) == before
    # Another physics reads the aerosol numbers these files lack.
    third = run_fetch(folder, aerosol=True, note=tmp_path / "d.json").out
    assert third.parent == folder and third != second and stamps(folder) == before
    assert moved(folder) == []


def test_a_plain_fetch_moves_nothing_another_process_reads(host, tmp_path, other_run):
    """``woof fetch`` still replaces what its checks reject, once nobody reads it."""

    from woof import fetch_folder

    folder = tmp_path / "D"
    run_fetch(folder, extras=())
    before = stamps(folder, names())
    running = other_run(folder)
    with pytest.raises(fetch_folder.FolderInUse, match=f"pid {running.pid}"):
        run_fetch(folder)
    with pytest.raises(fetch_folder.FolderInUse, match="is left as it is"):
        run_fetch(folder, options=("--force-refetch",))
    assert stamps(folder, names()) == before and moved(folder) == []
    running.stdin.close()
    running.wait(30)
    run_fetch(folder)
    assert moved(folder) and listed(folder) == sorted(names())


def test_a_fetchs_own_new_file_may_still_be_set_aside_while_a_preparation_waits(tmp_path, other_run):
    """``woof fetch --as-posted`` beside ``woof prep --as-posted``: a download that fails its
    count has no marker, so nobody reads it, and asking for it again needs its name free."""

    from woof import fetch_folder, fetch_guard

    folder = tmp_path / "D"
    folder.mkdir()
    (folder / "old.grib2").write_bytes(b"old")
    (folder / "leads").mkdir()
    (folder / "leads" / "old.grib2").write_bytes(b"old")
    settled = fetch_folder.settle(folder, request={"a": 1}, examine=None)
    other_run(folder)
    (folder / "new.grib2").write_bytes(b"new")
    assert fetch_guard.quarantine(folder / "new.grib2").is_file()
    (folder / "leads" / "new.grib2").write_bytes(b"new")
    assert fetch_guard.quarantine(folder / "leads" / "new.grib2").is_file()
    for old in (folder / "old.grib2", folder / "leads" / "old.grib2"):
        with pytest.raises(fetch_folder.FolderInUse):
            fetch_guard.quarantine(old)
    settled.release()


def test_asking_from_many_threads_never_takes_an_ended_run_for_a_live_one(tmp_path):
    """Each transfer asks before it moves a file, so several ask at once."""

    from concurrent.futures import ThreadPoolExecutor

    from woof import fetch_folder

    held = fetch_folder.Use(tmp_path, "k", "a woof go run")
    with held._path.open("rb") as stream:
        stream.seek(1)  # Windows lets nobody read the locked first byte
        left = b"\0" + stream.read()
    held.release()
    held._path.write_bytes(left)  # what a killed run leaves behind
    with ThreadPoolExecutor(max_workers=16) as pool:
        assert not any(pool.map(lambda _n: fetch_folder.users(tmp_path), range(400)))


def test_two_runs_of_one_process_are_still_two_runs(host, tmp_path):
    """A window that hosts two launches: the second sees the first's folder in use."""

    from woof import fetch_folder

    folder = tmp_path / "D"
    with fetch_folder.Use(folder, "first", "a woof go run"):
        second = run_fetch(folder, note=tmp_path / "n.json").out
    assert second.parent == folder and second.name.startswith("request-")


def test_a_run_stopped_beside_another_of_its_request_leaves_that_one_waiting(
        host, tmp_path, other_run):
    """The record that ends a stopped run's own preparation would end the other run's too."""

    from woof import go_cli

    folder = tmp_path / "D"
    launched = time.time() - 1.0
    run_fetch(folder)
    (folder / "posting" / "f002.json").unlink()
    plan = {"data": folder, "source": "hrrr", "cycle": f"{CYCLE:%Y-%m-%dT%H}"}
    failed = folder / "posting" / "failed.json"
    running = other_run(folder, "same")
    go_cli._record_fetch_end(folder / "posting", plan, since=launched, error=None, stopped=True)
    assert not failed.exists()
    running.stdin.close()
    running.wait(30)
    go_cli._record_fetch_end(folder / "posting", plan, since=launched, error=None, stopped=True)
    assert json.loads(failed.read_text())["code"] == go_cli.FETCH_STOPPED_CODE


def test_go_waits_for_its_own_fetch_to_name_the_folder(tmp_path):
    """A schedule another run writes into the same folder is not this run's."""

    from woof import fetch_folder, go_cli

    folder, chosen = tmp_path / "D", tmp_path / "D" / "request-x"
    for where in (folder, chosen):
        (where / "posting").mkdir(parents=True)
        (where / "posting" / "schedule.json").write_text(json.dumps(
            {"source": "gfs", "cycle": "2025-05-19T20", "leads": []}))
    plan = {"data": folder, "source": "gfs", "cycle": "2025-05-19T20"}
    run_folder = fetch_folder.RunFolder(tmp_path / "run", folder, what="a woof go run")

    class Beside:
        launched = time.time() - 1.0
        looked = 0

        def running(self):
            self.looked += 1
            if self.looked == 3:
                fetch_folder.write_note(run_folder.note, fetch_folder.Settled(
                    folder=chosen, key="k", asked=folder))
            return True
    beside = Beside()
    beside.run_folder = run_folder
    assert go_cli._await_posting(beside, plan) == chosen / "posting"
    assert beside.looked >= 3 and plan["data"] == chosen
    run_folder.release()


def test_a_hand_started_preparation_says_which_folder_it_reads(tmp_path, monkeypatch):
    from woof import fetch_folder

    folder = tmp_path / "D"
    (folder / "posting").mkdir(parents=True)
    tokens = ["--source", "gfs", "--as-posted", str(folder / "posting"),
              f"--input-list={folder / 'inputs.txt'}"]
    assert fetch_folder.prep_folders(tokens) == [folder, folder]
    monkeypatch.delenv(fetch_folder.HELD_ENV, raising=False)
    with fetch_folder.reading(fetch_folder.prep_folders(tokens)):
        held = list(fetch_folder._uses_root(folder).glob("*.lock"))
        assert len(held) == 1
    assert list(fetch_folder._uses_root(folder).glob("*.lock")) == []
    monkeypatch.setenv(fetch_folder.HELD_ENV, "1")
    assert fetch_folder.read_by_hand(folder) is None


def test_a_donor_in_the_given_folder_follows_the_run(tmp_path):
    """``--supplement PMSL=D/pmsl.grib2`` is bound by its path inside the source folder."""

    from woof import fetch_folder

    folder, chosen = tmp_path / "D", tmp_path / "D" / "request-x"
    chosen.mkdir(parents=True)
    (folder / "pmsl.grib2").write_bytes(b"donor")
    run_folder = fetch_folder.RunFolder(tmp_path / "run", folder, what="a woof go run")
    given = [f"PMSL={folder / 'pmsl.grib2'}"]
    assert run_folder.supplements(folder, given) == given
    run_folder.folder = chosen
    assert run_folder.supplements(folder, given) == [f"PMSL={(chosen / 'pmsl.grib2').resolve()}"]
    assert os.path.samefile(chosen / "pmsl.grib2", folder / "pmsl.grib2")


def test_an_empty_folder_is_fetched_into_as_before(host, tmp_path):
    """The bytes, the receipt's files and the markers are the ones a plain fetch writes."""

    plain, run = tmp_path / "plain", tmp_path / "run"
    run_fetch(plain)
    run_fetch(run, note=tmp_path / "n.json")
    assert {path.name for path in plain.rglob("*")} == {path.name for path in run.rglob("*")}
    assert (plain / "SHA256SUMS").read_bytes() == (run / "SHA256SUMS").read_bytes()


# ---------------------------------------------------------------------------
# the other sources


def test_a_table_route_uses_matching_objects_and_leaves_the_rest(tmp_path, monkeypatch):
    from woof import fetch_adoption, fetch_folder, fetch_routes
    from woof.fetch_examine import examine_route

    plan = fetch_routes.resolve_request("hrrr-prs", cycle=CYCLE, hours=1, out=tmp_path / "D")
    folder = tmp_path / "D"
    good, bad = plan.objects[0], plan.objects[1]
    for obj, body in ((good, b"good"), (bad, b"bad")):
        path = folder / obj.relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)

    def adopt(path, obj, *, progress, **_ignored):
        if path.read_bytes() != b"good":
            progress(f"fetch adoption {obj.relpath}: aws rejected: host size 9 differs from local size 3")
            return None
        return {"name": path.name, "bytes": 4, "sha256": hashlib.sha256(b"good").hexdigest(),
                "url": "https://example.invalid/good", "endpoint": "aws", "adoption": {"method": "size-md5"}}
    monkeypatch.setattr(fetch_adoption, "adopt", adopt)
    found = examine_route(folder, plan)
    assert list(found.usable) == [good.relpath]
    assert found.refused == {bad.relpath: "host size 9 differs from local size 3"}
    settled = fetch_folder.settle(
        folder, request={"source": plan.source_id}, note=tmp_path / "n.json",
        examine=lambda where: examine_route(where, plan))
    try:
        assert settled.folder.parent == folder
        taken = []

        def download(url, dest, **_ignored):
            taken.append(Path(dest).name)
            Path(dest).write_bytes(b"GRIB-new")
            return {"name": Path(dest).name, "bytes": 8, "url": url,
                    "sha256": hashlib.sha256(b"GRIB-new").hexdigest()}
        monkeypatch.setattr(fetch_routes, "_verify_payload", lambda *_a, **_k: None)
        monkeypatch.setattr(fetch_routes, "_run_compose", lambda *_a, **_k: [])
        fetch_routes.run_plan(plan, out=settled.folder, downloader=download,
                              probe=lambda _url: False, settled=settled,
                              progress=lambda _line: None)
        assert good.relpath not in taken and Path(bad.relpath).name in taken
        assert (settled.folder / good.relpath).read_bytes() == b"good"
        assert (folder / bad.relpath).read_bytes() == b"bad"
        assert moved(folder) == []
    finally:
        settled.release()


def test_gfs_crops_of_another_area_do_not_stop_the_run(tmp_path, monkeypatch):
    """They carry no area of their own, so the run refused the folder by its receipt and ended."""

    from woof import fetch_folder
    from woof.fetch_examine import examine_gfs

    folder = tmp_path / "D"
    folder.mkdir()
    name = "gfs.t20z.pgrb2.0p25.f000.subset.grib2"
    (folder / name).write_bytes(Host().whole(0, "wrfprs"))
    here = fetch.Area(lat_south=30.0, lon_west=-100.0, lat_north=40.0, lon_east=-90.0)
    there = fetch.Area(lat_south=40.0, lon_west=-100.0, lat_north=50.0, lon_east=-90.0)
    fetch.write_fetch_manifest(folder, fetch._manifest_payload(
        source="gfs", cycle=CYCLE, hours=(0,), area=there, files=[{
            "name": name, "role": "gfs-subset", "forecast_hour": 0,
            "bytes": (folder / name).stat().st_size,
            "sha256": fetch.sha256_file(folder / name), "url": None}]))

    def look(area):
        return examine_gfs(folder, source="gfs", cycle=CYCLE, area=area, hours=(0,),
                           mode_of=lambda _folder: "nomads-cgi-subset")
    assert look(there).ours and list(look(there).usable) == [name]
    found = look(here)
    assert found.other == "its receipt is for another area"
    assert found.refused == {name: "its receipt is for another area"} and not found.usable
    settled = fetch_folder.settle(folder, request={"area": "here"}, note=tmp_path / "n.json",
                                  examine=lambda where: look(here) if where == folder
                                  else examine_gfs(where, source="gfs", cycle=CYCLE, area=here,
                                                   hours=(0,), mode_of=lambda _f: "nomads-cgi-subset"))
    settled.release()
    assert settled.folder.parent == folder and (folder / name).is_file()


def test_whole_gfs_objects_downloaded_by_hand_are_told_by_the_hosts_index(tmp_path, monkeypatch):
    from woof.fetch_examine import examine_gfs

    host = Host()
    folder = tmp_path / "D"
    folder.mkdir()
    for hour in (0, 3):
        (folder / f"gfs.t20z.pgrb2.0p25.f{hour:03d}").write_bytes(host.whole(hour, "wrfprs"))
    monkeypatch.setattr(transport, "_request_bytes",
                        lambda url: (host.index(int(url[:-4][-3:]), "wrfprs"), {}))

    def look():
        return examine_gfs(folder, source="gfs", cycle=CYCLE, area=None, hours=(0, 3),
                           mode_of=lambda _folder: "nomads-cgi-subset",
                           hosts=[rung.name for rung in fetch_endpoints.ladder("gfs")][:1])
    assert sorted(look().usable) == ["gfs.t20z.pgrb2.0p25.f000", "gfs.t20z.pgrb2.0p25.f003"]
    (folder / "gfs.t20z.pgrb2.0p25.f003").write_bytes(host.whole(6, "wrfprs"))
    found = look()
    assert list(found.usable) == ["gfs.t20z.pgrb2.0p25.f000"]
    assert "its messages are not the ones" in found.refused["gfs.t20z.pgrb2.0p25.f003"]


# ---------------------------------------------------------------------------
# the fold check, 15 Dec 2026


def test_a_plain_fetch_still_sets_a_killed_handoffs_orphan_aside_and_says_so(host, tmp_path, capsys):
    """A kill between the soil's landing and its rename leaves a cut under the wrfprs name."""

    folder = tmp_path / "D"
    run_fetch(folder, hours=0)
    orphan = folder / "hrrr.t20z.wrfprsf01.grib2"
    orphan.write_bytes(b"half a handoff")
    run_fetch(folder, hours=1)
    assert not orphan.exists() and len(moved(folder)) == 1
    assert "f01 soil orphaned hrrr.t20z.wrfprsf01.grib2" in capsys.readouterr().out
    assert listed(folder) == sorted(names((0, 1)))


def test_matching_gfs_crops_are_used_beside_one_that_does_not_match(tmp_path, monkeypatch):
    """The run said "used, not downloaded again" and downloaded every crop."""

    from test_fetch import _fake_gfs_download
    from tools import download_gfs_native_subset as crops

    from woof import fetch_folder
    from woof.fetch_examine import examine_gfs

    area = fetch.parse_area("30,-100,40,-90")
    taken = []

    def download(url, destination, **options):
        taken.append(Path(destination).name[:-len(".subset.grib2")][-4:])
        _fake_gfs_download(url, destination, **options)
    monkeypatch.setattr(crops, "_download", download)
    request = dict(cycle=datetime(2026, 7, 28, 6), hours=(0, 3, 6), area=area, progress=lambda _line: None,
                   derived_bar=lambda _cycle, **_options: fetch.GFS_SUBSET_RECORD_COUNT)
    folder = tmp_path / "D"
    fetch.fetch_gfs(out=folder, **request)
    bad = folder / "gfs.t06z.pgrb2.0p25.f003.subset.grib2"
    bad.write_bytes(bad.read_bytes()[:-5] + b"X7777")
    before = stamps(folder)
    taken.clear()
    settled = fetch_folder.settle(
        folder, request={"a": 1}, note=tmp_path / "n.json",
        examine=lambda where: examine_gfs(where, source="gfs", cycle=request["cycle"], area=area,
                                          hours=(0, 3, 6), mode_of=lambda _folder: "nomads-cgi-subset"))
    try:
        assert settled.folder.parent == folder and list(settled.refused) == [bad.name]
        fetch.fetch_gfs(out=settled.folder, settled=settled, **request)
    finally:
        settled.release()
    assert taken == ["f003"]
    for hour in ("000", "006"):
        name = f"gfs.t06z.pgrb2.0p25.f{hour}.subset.grib2"
        assert os.path.samefile(folder / name, settled.folder / name)
    assert stamps(folder) == before and moved(folder) == []


def test_whole_gfs_objects_for_some_hours_only_are_named(tmp_path):
    from woof.fetch_examine import examine_gfs

    folder = tmp_path / "D"
    folder.mkdir()
    (folder / "gfs.t20z.pgrb2.0p25.f000").write_bytes(Host().whole(0, "wrfprs"))
    found = examine_gfs(folder, source="gfs", cycle=CYCLE, area=None, hours=(0, 3),
                        mode_of=lambda _folder: "nomads-cgi-subset")
    assert list(found.refused) == ["gfs.t20z.pgrb2.0p25.f000"] and not found.ours


def test_what_a_stopped_run_brought_into_its_own_folder_is_used_by_the_next(tmp_path):
    """The given folder holds a wrong file, so each run goes in a folder inside it."""

    from woof import fetch_folder
    from woof.fetch_folder import Found

    def examine(folder):
        found = Found()
        for path in sorted(folder.glob("*.grib2")) if folder.is_dir() else ():
            if path.read_bytes() == b"good":
                found.usable[path.name] = {"name": path.name, "sha256": "x"}
            else:
                found.refused[path.name] = "cut short"
        return found

    folder = tmp_path / "D"
    folder.mkdir()
    (folder / "f00.grib2").write_bytes(b"good")
    (folder / "f01.grib2").write_bytes(b"wrong")

    def settle():
        settled = fetch_folder.settle(folder, request={"a": 1}, examine=examine,
                                      note=tmp_path / "n.json", progress=lambda _line: None)
        settled.release()
        return settled
    stopped = settle()
    for name, body in (("f00.grib2", b"good"), ("f01.grib2", b"good"), ("f02.grib2", b"half")):
        stopped.folder.mkdir(exist_ok=True)
        (stopped.folder / name).write_bytes(body)
    following = settle()
    assert following.folder not in (folder, stopped.folder)
    assert {name: path for name, (path, _entry) in following.known.items()} == {
        "f00.grib2": folder / "f00.grib2", "f01.grib2": stopped.folder / "f01.grib2"}


def test_a_shared_companion_cache_never_deletes_a_file_it_finds(tmp_path):
    from woof import fetch_routes

    dest = tmp_path / "D" / "member.grib2"
    dest.parent.mkdir()
    dest.write_bytes(b"somebody's")
    said = []

    def download():
        dest.write_bytes(b"GRIB-new")
        return {"name": dest.name, "bytes": 8, "sha256": "x" * 64}
    fetch_routes._through_companion_cache(tmp_path / "cache" / dest.name, dest, download,
                                          progress=said.append, source="rrfs-ens")
    aside = [path for path in dest.parent.iterdir() if path != dest]
    assert [path.read_bytes() for path in aside] == [b"somebody's"]
    assert dest.read_bytes() == b"GRIB-new" and any(aside[0].name in line for line in said)


def test_cf_archive_files_that_match_are_used_and_a_stopped_binding_does_not_end_the_run(
        tmp_path, monkeypatch):
    from types import SimpleNamespace

    from woof import cf_archive_fetch as cf, fetch_folder, netcdf_bridge

    taken = []
    monkeypatch.setenv(cf.CACHE_ENV, "off")
    monkeypatch.setenv(cf.STATE_ENV, str(tmp_path / "state"))

    def download(url, path, *_args, **_options):
        taken.append(url)
        path.write_bytes(url.encode())

    def run(argv, **_options):
        if argv[1] == "--abi":
            return SimpleNamespace(stdout="bind_published_invariants_v1")
        Path(argv[6]).write_bytes(b"bound")
        return SimpleNamespace(stdout=json.dumps({"schema": "gpuwm-published-invariant-binding-v1"}))
    monkeypatch.setattr(netcdf_bridge, "resolve_netcdf_bin", lambda: Path("reader"))
    monkeypatch.setattr(netcdf_bridge, "_run", run)
    monkeypatch.setattr(cf, "_download", download)
    monkeypatch.setattr(cf, "_validate", lambda *_args: None)
    source, cycle, area = "20crv3-cf", datetime(1925, 3, 18, 12), fetch.parse_area("25,-110,50,-75")
    times = cf.validate_window(source, cycle, 3, 3)
    items, identity = cf.plans(source, times, area), cf.request_identity(source, times, area)

    def acquire(folder, settled=None):
        return cf.acquire(source=source, cycle=cycle, hours=3, cadence=3, area=area, out=folder,
                          workers=1, settled=settled)

    def settle(folder):
        return fetch_folder.settle(folder, request={"a": 1}, note=tmp_path / "n.json",
                                   examine=lambda where: cf.examine(where, items=items, identity=identity),
                                   progress=lambda _line: None)
    folder = tmp_path / "D"
    acquire(folder)
    whole = settle(folder)
    whole.release()
    assert whole.folder == folder
    # Stopped between the two files of the binding, and one archive file damaged.
    (folder / "invariant.provenance.json").unlink()
    (folder / items[0]["name"]).write_bytes(b"damaged")
    before = stamps(folder)
    taken.clear()
    settled = settle(folder)
    try:
        assert set(settled.refused) == {items[0]["name"], "invariant.nc"}
        acquire(settled.folder, settled)
    finally:
        settled.release()
    assert taken == [items[0]["url"]]
    assert stamps(folder) == before and moved(folder) == []


def test_gfs_records_of_an_earlier_version_are_taken_again(tmp_path):
    """A GFS folder of 3.0.20 or earlier holds no cloud and no rain, which 3.1 reads: a run that went on in it started
    with a clear sky (24 December 2026).  The run's files go in a folder of its own and the old ones stay."""
    from woof.fetch_examine import examine_gfs

    folder, name = tmp_path / "D", "gfs.t20z.pgrb2.0p25.f000"
    folder.mkdir()
    body = Host().whole(0, "wrfprs")
    (folder / name).write_bytes(body)
    today = fetch.gfs_record_selection("gfs", (500.0, 1000.0))
    old = {**today, "select": [["|".join(sorted(set(today["select"][0][0].split("|")) - {"CLMR", "CLWMR", "ICMR", "RWMR"})),
                                today["select"][0][1]]]}

    def look(selection):
        receipt = {"schema": "gpuwm-fetch-manifest-v1", "source": "gfs", "cycle": CYCLE.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "area": None, "mode": fetch.GFS_RECORDS_MODE, "forecast_hours": [0], "record_selection": selection,
                   "files": [{"name": name, "role": "gfs-records", "forecast_hour": 0, "bytes": len(body),
                              "sha256": hashlib.sha256(body).hexdigest()}]}
        (folder / "fetch-manifest.json").write_text(json.dumps(receipt))
        found = examine_gfs(folder, source="gfs", cycle=CYCLE, area=None, hours=(0,),
                            mode_of=lambda _folder: fetch.GFS_RECORDS_MODE)
        return found, fetch.cached_request_complete(folder, source="gfs", cycle=CYCLE, area=None, hours=(0,))

    found, whole = look(today)
    assert found.ours and list(found.usable) == [name] and whole
    found, whole = look(old)
    assert not found.ours and not whole
    assert found.refused == {name: "an earlier woof fetched it without CLMR, CLWMR, ICMR, RWMR, which this version reads"}
    assert (folder / name).read_bytes() == body
