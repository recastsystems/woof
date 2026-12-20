"""Host work taken off the forecast thread (boundary receipts, time-ledger rows) keeps its checks and its rows.

Breakage each case prevents:
- a boundary receipt hashed once and then trusted after its data file changed would admit changed bytes;
- a background check that fails must not mark a receipt as checked (the admission refuses it by name);
- the time ledger's background writer must append the same rows, in stamped order, and drain them at exit;
- each off switch (WOOF_HEX_LBC_VERIFY_AHEAD=0, WOOF_HEX_LEDGER_BACKGROUND=0) restores the old path.
"""
from datetime import datetime, timedelta
import json
import os

import pytest

from woof.hex import lbc_stream, time_ledger
from woof.hex.lbc_stream import FORMAT, READY, SERIES, atomic_json, checked_marker, file_name, sha256


def _receipt(root, stamp, payload):
    path = root / file_name(stamp)
    path.write_bytes(payload)
    marker = path.with_name(path.name + ".ready.json")
    atomic_json(marker, {"schema": READY, "valid_time": stamp, "path": str(path),
                         "bytes": path.stat().st_size, "sha256": sha256(path)})
    return path, marker


def _stamps(n=3):
    start = datetime(2026, 8, 20, 18)
    return [(start + timedelta(hours=hour)).strftime(FORMAT) for hour in range(n)]


@pytest.fixture
def counted_hash(monkeypatch):
    calls = []
    real = lbc_stream.sha256

    def counting(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(lbc_stream, "sha256", counting)
    with lbc_stream._VERIFIED_LOCK:
        lbc_stream._VERIFIED.clear()
        lbc_stream._VERIFYING.clear()
    return calls


def test_a_receipt_is_hashed_once_while_its_files_are_unchanged(tmp_path, monkeypatch, counted_hash):
    monkeypatch.delenv("WOOF_HEX_LBC_VERIFY_AHEAD", raising=False)
    stamp = _stamps(1)[0]
    path, marker = _receipt(tmp_path, stamp, b"a" * 4096)
    for _ in range(3):
        assert checked_marker(marker, schema=READY, valid_time=stamp) == path
    assert counted_hash == [str(path)]


def test_off_switch_hashes_on_every_admission(tmp_path, monkeypatch, counted_hash):
    monkeypatch.setenv("WOOF_HEX_LBC_VERIFY_AHEAD", "0")
    stamp = _stamps(1)[0]
    path, marker = _receipt(tmp_path, stamp, b"a" * 4096)
    for _ in range(3):
        assert checked_marker(marker, schema=READY, valid_time=stamp) == path
    assert counted_hash == [str(path)] * 3


def test_changed_bytes_after_a_check_are_hashed_again_and_refused(tmp_path, monkeypatch, counted_hash):
    monkeypatch.delenv("WOOF_HEX_LBC_VERIFY_AHEAD", raising=False)
    stamp = _stamps(1)[0]
    path, marker = _receipt(tmp_path, stamp, b"a" * 4096)
    assert checked_marker(marker, schema=READY, valid_time=stamp) == path
    before = path.stat()
    path.write_bytes(b"b" * 4096)                     # same size, new bytes
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError, match="complete-file hash mismatch"):
        checked_marker(marker, schema=READY, valid_time=stamp)
    assert len(counted_hash) == 2


def test_verify_ahead_checks_ready_hours_so_admission_does_not_hash(tmp_path, monkeypatch, counted_hash):
    monkeypatch.delenv("WOOF_HEX_LBC_VERIFY_AHEAD", raising=False)
    times = _stamps(3)
    atomic_json(tmp_path / "lbc-series.json", {"schema": SERIES, "valid_times": times})
    receipts = [_receipt(tmp_path, stamp, bytes([65 + i]) * 8192) for i, stamp in enumerate(times[:2])]
    lbc_stream.verify_ahead(tmp_path)                   # the third hour has no receipt yet: left to its admission
    with lbc_stream._VERIFIED_LOCK:
        pending = list(lbc_stream._VERIFYING.values())
    for done in pending:
        assert done.wait(120)
    assert sorted(counted_hash) == sorted(str(path) for path, _ in receipts)
    for stamp, (path, marker) in zip(times, receipts):
        assert checked_marker(marker, schema=READY, valid_time=stamp) == path
    assert len(counted_hash) == 2


def test_a_failed_background_check_is_refused_at_admission(tmp_path, monkeypatch, counted_hash):
    monkeypatch.delenv("WOOF_HEX_LBC_VERIFY_AHEAD", raising=False)
    times = _stamps(2)
    atomic_json(tmp_path / "lbc-series.json", {"schema": SERIES, "valid_times": times})
    receipts = [_receipt(tmp_path, stamp, b"c" * 2048) for stamp in times]
    path, marker = receipts[0]
    document = json.loads(marker.read_text())
    document["sha256"] = "0" * 64
    marker.write_text(json.dumps(document))
    lbc_stream.verify_ahead(tmp_path)
    with lbc_stream._VERIFIED_LOCK:
        pending = list(lbc_stream._VERIFYING.values())
    for done in pending:
        assert done.wait(120)
    with pytest.raises(ValueError, match="complete-file hash mismatch"):
        checked_marker(marker, schema=READY, valid_time=times[0])


def _ledger_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def fresh_writer(monkeypatch):
    pytest.importorskip("woof.timeline.ledger")
    monkeypatch.delenv("WOOF_TIME_LEDGER", raising=False)
    time_ledger.close_writer()
    time_ledger._writer.update(queue=None, thread=None, pid=None, closed=False)
    yield
    time_ledger.close_writer()
    time_ledger._writer.update(queue=None, thread=None, pid=None, closed=False)
    time_ledger.configure(None)


STAGES = [("prep.host", "begin"), ("prep.host", "end"), ("prep.destination", "mark"),
          ("prep.host", "begin"), ("prep.host", "end")]


def _emit_all(run):
    time_ledger.configure(run)
    for stage, phase in STAGES:
        time_ledger.emit(stage, phase)


def test_background_ledger_appends_the_same_rows_in_order_and_drains_at_close(tmp_path, monkeypatch, fresh_writer):
    monkeypatch.delenv("WOOF_HEX_LEDGER_BACKGROUND", raising=False)
    run = tmp_path / "run"
    run.mkdir()
    _emit_all(run)
    assert time_ledger._writer["thread"] is not None and time_ledger._writer["pid"] == os.getpid()
    time_ledger.close_writer()
    rows = _ledger_rows(run / "timeline.jsonl")
    assert [(row["stage"], row["phase"]) for row in rows] == STAGES
    monos = [row["t_mono"] for row in rows]
    assert monos == sorted(monos)
    time_ledger.emit("prep.host", "begin")              # after close: appended on the calling thread at once
    assert [(row["stage"], row["phase"]) for row in _ledger_rows(run / "timeline.jsonl")][-1] == ("prep.host", "begin")


def test_rows_keep_the_destination_and_ids_of_their_stamp(tmp_path, monkeypatch, fresh_writer):
    monkeypatch.delenv("WOOF_HEX_LEDGER_BACKGROUND", raising=False)
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    monkeypatch.setenv("WOOF_TIME_LEDGER", str(first))
    monkeypatch.setenv("WOOF_RUN_ID", "run-a")
    monkeypatch.setenv("WOOF_RENTAL_ID", "rental-a")
    time_ledger.configure(tmp_path / "absent")
    time_ledger.emit("prep.door", "begin")
    monkeypatch.setenv("WOOF_TIME_LEDGER", str(second))
    monkeypatch.setenv("WOOF_RUN_ID", "run-b")
    monkeypatch.setenv("WOOF_RENTAL_ID", "rental-b")
    time_ledger.flush()
    (row,) = _ledger_rows(first)
    assert (row["stage"], row["run_id"], row["rental_id"]) == ("prep.door", "run-a", "rental-a")
    assert not second.exists()


def test_flush_appends_what_is_queued(tmp_path, monkeypatch, fresh_writer):
    monkeypatch.delenv("WOOF_HEX_LEDGER_BACKGROUND", raising=False)
    run = tmp_path / "run"
    run.mkdir()
    _emit_all(run)
    time_ledger.flush()
    assert [(row["stage"], row["phase"]) for row in _ledger_rows(run / "timeline.jsonl")] == STAGES


def test_ledger_off_switch_appends_on_the_calling_thread(tmp_path, monkeypatch, fresh_writer):
    monkeypatch.setenv("WOOF_HEX_LEDGER_BACKGROUND", "0")
    run = tmp_path / "run"
    run.mkdir()
    _emit_all(run)
    assert time_ledger._writer["thread"] is None
    assert [(row["stage"], row["phase"]) for row in _ledger_rows(run / "timeline.jsonl")] == STAGES


# 0.7.10: the radiation batches and the specified-zone buffers (on by default, each with an off switch).

def test_radiation_wide_is_on_by_default_off_by_its_switch_and_for_members_sharing_a_card(monkeypatch):
    lw = pytest.importorskip("woof.hex.mpasphys.rrtmg_lw_v842")
    for name in ("WOOF_HEX_RADIATION_WIDE", "WOOF_HEX_MEMBER_MEMORY"):
        monkeypatch.delenv(name, raising=False)
    assert lw.radiation_wide_on()
    monkeypatch.setenv("WOOF_HEX_MEMBER_MEMORY", "compact")
    assert lw.radiation_wide_on()
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv("WOOF_HEX_RADIATION_WIDE", off)
        assert not lw.radiation_wide_on()
    monkeypatch.delenv("WOOF_HEX_RADIATION_WIDE")
    monkeypatch.setenv("WOOF_HEX_MEMBER_MEMORY", "shared-card")
    assert not lw.radiation_wide_on()


def test_speczone_reuse_is_on_by_default_and_off_by_its_switch(monkeypatch):
    rf = pytest.importorskip("woof.hex.cuda_regional_forecast_v841")
    monkeypatch.delenv("WOOF_HEX_SPECZONE_REUSE", raising=False)
    assert rf._speczone_reuse_on()
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv("WOOF_HEX_SPECZONE_REUSE", off)
        assert not rf._speczone_reuse_on()
