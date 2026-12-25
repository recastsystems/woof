"""A late lead taken from the cycle before (``--when-late previous-cycle``)."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import struct

import pytest

from woof import earlier_cycle, fetch, fetch_routes, go_cli, runplan
from woof.cli import build_parser
from tests.test_fetch_as_posted import (  # noqa: F401 - fixtures
    CYCLE, SOURCE, _python_route_transport, fetch_args, markers, on_schedule, replay)


def message(cycle: datetime, hours: int, *, template: int = 0, unit: int = 1, per_hour: int = 1,
            body: bytes = b"field") -> bytes:
    """A GRIB2 message: identification, one product definition, some data."""

    first = struct.pack(">IBHHBBBH5BBB", 21, 1, 7, 0, 2, 1, 1, cycle.year, cycle.month, cycle.day,
                        cycle.hour, cycle.minute, cycle.second, 0, 1)
    pad = b"\x00\x00" if template in (40, 41, 42, 43) else b""
    count = hours * per_hour
    raw = (-count) | 0x80000000 if count < 0 else count
    fourth = struct.pack(">HH", 0, template) + b"\x01\x02" + pad + bytes(6) + struct.pack(">BI", unit, raw) + bytes(12)
    fourth = struct.pack(">IB", len(fourth) + 5, 4) + fourth
    seventh = struct.pack(">IB", len(body) + 5, 7) + body
    sections = first + fourth + fourth + seventh
    return (b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", 16 + len(sections) + 4) + sections + b"7777")


def dates(blob: bytes) -> list[tuple[datetime, int]]:
    """``(reference time, forecast time)`` of every product in ``blob``."""

    found, at, reference = [], 0, None
    while at < len(blob):
        if blob[at:at + 4] == b"GRIB":
            at += 16
        elif blob[at:at + 4] == b"7777":
            at += 4
        else:
            length, number = struct.unpack(">IB", blob[at:at + 5])
            section = blob[at:at + length]
            if number == 1:
                year, *rest = struct.unpack(">H5B", section[12:19])
                reference = datetime(year, *rest)
            if number == 4:
                shift = 2 if struct.unpack(">H", section[7:9])[0] in (40, 41, 42, 43) else 0
                raw = struct.unpack(">I", section[18 + shift:22 + shift])[0]
                found.append((reference, -(raw & 0x7FFFFFFF) if raw >> 31 else raw))
            at += length
    return found


def test_the_dates_are_written_and_nothing_else(tmp_path):
    old, new = datetime(2026, 12, 20, 18), datetime(2026, 12, 21)
    path = tmp_path / "gfs"
    blob = (message(old, 12) + message(old, 12, unit=0, per_hour=60) + message(old, 12, template=40)
            + message(old, 3, template=8))
    path.write_bytes(blob)
    assert earlier_cycle.redate_grib2(path, new) == 4
    after = path.read_bytes()
    assert dates(after) == [(new, 6)] * 2 + [(new, 360)] * 2 + [(new, 6)] * 2 + [(new, -3)] * 2
    assert len(after) == len(blob)
    assert earlier_cycle.redate_grib2(path, old) == 4
    assert path.read_bytes() == blob


def test_a_file_whose_dates_cannot_be_written_is_said(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(message(CYCLE, 6, template=48))
    with pytest.raises(earlier_cycle.CannotStandIn, match="template 4.48"):
        earlier_cycle.redate_grib2(path, CYCLE + timedelta(hours=6))
    path.write_bytes(b"CDF\x01" + bytes(40))
    with pytest.raises(earlier_cycle.CannotStandIn, match="not a GRIB2 file"):
        earlier_cycle.redate_grib2(path, CYCLE)


@pytest.mark.parametrize("name, its_lead, expected", [
    ("gfs.t06z.pgrb2.0p25.f012", 12, "gfs.t12z.pgrb2.0p25.f006"),
    ("gfs.t06z.pgrb2.0p25.f012.subset.grib2", 12, "gfs.t12z.pgrb2.0p25.f006.subset.grib2"),
    ("hrrr.t06z.wrfnatf12.grib2", 12, "hrrr.t12z.wrfnatf06.grib2"),
    ("hrrr.t06z.soilf12.grib2", 12, "hrrr.t12z.soilf06.grib2")])
def test_a_file_takes_the_run_s_name(name, its_lead, expected):
    assert earlier_cycle.lead_name(name, cycle=datetime(2026, 12, 20, 12), lead=6, its_lead=its_lead) == expected


def test_the_newest_cycle_that_reaches_the_hour_is_asked_first():
    noon = datetime(2026, 12, 20, 12)
    assert list(earlier_cycle.candidates("gfs", noon, 6))[:2] == [
        (noon - timedelta(hours=6), 12), (noon - timedelta(hours=12), 18)]
    # HRRR's hourly cycles stop at f18; the synoptic ones go on to f48.
    assert next(iter(earlier_cycle.candidates("hrrr", noon, 20)))[0] == noon - timedelta(hours=6)


@pytest.fixture
def two_cycles(replay, monkeypatch):  # noqa: F811
    """The gefs window with f006 never posted, and the cycle before beside it."""

    early = CYCLE - timedelta(hours=6)

    def build(*, missing=(6,), early_leads=(12, 15, 18)):
        server, clock = replay(lambda lead, clock: None if lead in missing else on_schedule(lead, clock))
        for path, (_blob, at) in list(server.objects.items()):
            if not path.endswith(".idx"):
                lead = int(path[-3:])
                server.objects[path] = (message(CYCLE, lead, body=path.encode()), at)
        its = fetch_routes.resolve_request(SOURCE, cycle=early, hours=18, cadence=3)
        for obj in its.objects:
            if obj.lead in early_leads:
                server.objects["/" + obj.key] = (message(early, obj.lead, body=obj.key.encode()),
                                                 CYCLE - timedelta(hours=1))
                server.objects["/" + obj.key + ".idx"] = (b"1:0:d=x\n", CYCLE - timedelta(hours=1))
        return server, clock

    return build


def test_a_late_hour_is_finished_on_the_cycle_before(two_cycles, tmp_path, capsys):
    server, _clock = two_cycles()
    out = tmp_path / "gefs"
    assert fetch.fetch_main(fetch_args(out, "--when-late", "previous-cycle")) == 0
    said = capsys.readouterr().out
    assert "f006 is late; its hour is taken from 2026-09-29T06Z f012" in said
    found = {marker["lead"]: marker for marker in markers(out)}
    assert sorted(found) == [0, 3, 6, 9, 12]
    assert [lead for lead, marker in found.items() if "earlier_cycle" in marker] == [6]
    assert found[6]["earlier_cycle"] == {"cycle": "2026-09-29T06Z", "lead": 12}
    # The preparation reads one cycle: every file is dated from the run's.
    manifest = json.loads((out / "fetch-manifest.json").read_text())
    assert manifest["complete"] is True
    for entry in manifest["files"]:
        assert dates((out / entry["relpath"]).read_bytes()) == [(CYCLE, entry["lead"])] * 2
    taken = [entry for entry in manifest["files"] if entry["lead"] == 6]
    assert taken and all("t06z" in entry["url"] and entry["url"].endswith("f012") for entry in taken)
    held = earlier_cycle.record(out)
    assert sorted(held) == sorted(entry["relpath"] for entry in taken)
    # The same command finds them here, and asks for nothing again.
    before = len(server.gets)
    assert fetch.fetch_main(fetch_args(out, "--when-late", "previous-cycle")) == 0
    assert len(server.gets) == before


def test_the_run_s_own_hour_replaces_it_once_a_plain_fetch_asks(two_cycles, tmp_path):
    server, _clock = two_cycles()
    out = tmp_path / "gefs"
    assert fetch.fetch_main(fetch_args(out, "--when-late", "previous-cycle")) == 0
    for path, (blob, at) in list(server.objects.items()):
        if at is None:
            server.objects[path] = (blob, CYCLE)
    assert fetch.fetch_main(fetch_args(out)) == 0
    assert not earlier_cycle.record(out)
    manifest = json.loads((out / "fetch-manifest.json").read_text())
    assert all("t12z" in entry["url"] for entry in manifest["files"])
    assert all("earlier_cycle" not in marker for marker in markers(out))


def test_the_start_is_never_another_cycle_s(two_cycles, tmp_path):
    two_cycles(missing=(0,), early_leads=(6, 9, 12))
    out = tmp_path / "gefs"
    assert fetch.fetch_main(fetch_args(out, "--when-late", "previous-cycle")) == 75
    assert json.loads((out / "posting" / "failed.json").read_text())["lead"] == 0


def test_with_no_earlier_cycle_the_run_stops_as_before(two_cycles, tmp_path):
    two_cycles(early_leads=())
    out = tmp_path / "gefs"
    assert fetch.fetch_main(fetch_args(out, "--when-late", "previous-cycle")) == 75


def test_the_stop_offers_the_cycle_before(two_cycles, tmp_path, capsys):
    two_cycles()
    assert fetch.fetch_main(fetch_args(tmp_path / "gefs")) == 75
    assert "--when-late previous-cycle" in " ".join(capsys.readouterr().err.split())


def test_a_legacy_lead_is_fetched_beside_the_folder_and_taken(tmp_path):
    noon, six = datetime(2026, 12, 20, 12), datetime(2026, 12, 20, 6)
    earlier = earlier_cycle.Earlier(six, 12, "s3", None)
    asked = []

    def transfer(folder: Path) -> Path:
        asked.append(folder)
        folder.mkdir(parents=True)
        (folder / "gfs.t06z.pgrb2.0p25.f012").write_bytes(message(six, 12))
        (folder / "fetch-manifest.json").write_text(json.dumps({"files": [
            {"name": "gfs.t06z.pgrb2.0p25.f012", "forecast_hour": 12, "url": "https://x/f012",
             "role": "gfs-records", "sha256": "0" * 64, "bytes": 1},
            {"name": "gfs-series.tsv", "forecast_hour": None}]}))
        return folder / "fetch-manifest.json"

    out = tmp_path / "gfs"
    for _again in range(2):
        assert earlier_cycle.take_lead(out, source="gfs", cycle=noon, lead=6, earlier=earlier,
                                       transfer=transfer) == ["gfs.t12z.pgrb2.0p25.f006"]
    assert len(asked) == 1
    entry = earlier_cycle.standing(out, "gfs.t12z.pgrb2.0p25.f006")
    assert entry["forecast_hour"] == 6 and entry["url"] == "https://x/f012"
    assert entry["earlier_cycle"] == {"cycle": "2026-12-20T06Z", "lead": 12, "sha256": "0" * 64}
    assert dates((out / "gfs.t12z.pgrb2.0p25.f006").read_bytes()) == [(noon, 6)] * 2
    assert sorted(path.name for path in (out / "posting").iterdir()) == ["earlier-cycle.json"]
    # A file changed since is not taken for it.
    (out / "gfs.t12z.pgrb2.0p25.f006").write_bytes(b"x")
    assert earlier_cycle.standing(out, "gfs.t12z.pgrb2.0p25.f006") is None


def test_every_door_carries_the_choice(tmp_path):
    fetch.validate_fetch_hints({"source": "gefs", "when_late": "previous-cycle"}, source="t.toml")
    with pytest.raises(ValueError, match="when_late = 'wait'"):
        fetch.validate_fetch_hints({"source": "gefs", "when_late": "wait"}, source="t.toml")
    with pytest.raises(ValueError, match="as_posted = false"):
        fetch.validate_fetch_hints({"source": "gefs", "when_late": "previous-cycle", "as_posted": False},
                                   source="t.toml")
    assert runplan._fetch_arguments_from_hints(
        {"source": "gefs", "when_late": "previous-cycle"}, out=tmp_path)[:4] == [
            "--source", "gefs", "--when-late", "previous-cycle"]
    args = build_parser().parse_args(["go", "x.toml", "--when-late", "previous-cycle"])
    assert go_cli._posting_options(args) == {"--when-late": "previous-cycle"}
    assert go_cli._recipe_posting(args) == {"when_late": "previous-cycle"}
