"""A source's one-stream objects come several at once, fewer when the host asks to slow down; a prep-store entry
describes the bytes the store holds."""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from woof.hex import init_sources as s
from woof.hex import prep_store as ps


def _acquire(tmp_path, monkeypatch, slow_after=None):
    seen, lock, live, later, noted = [], threading.Lock(), [0, 0], [], []

    def whole(plan, target, jobs=1):
        with lock:
            live[0] += 1
            live[1] = max(live[1], live[0])
            if slow_after is not None and len(seen) >= slow_after:
                later.append(live[0])
            if slow_after is not None and len(seen) >= slow_after - 1 and not noted:
                noted.append(1)
                s._note_slowdown()  # the host answered 503 to this object's read
        time.sleep(0.05)
        Path(target).write_bytes(b"GRIB" + plan.filename.encode())
        with lock:
            seen.append(jobs)
            live[0] -= 1
        return {"mode": "test", "streams": jobs}

    monkeypatch.setattr(s, "_fetch_whole", whole)
    plans = [SimpleNamespace(transport="https", index_url=None, codec=None, streams=1, filename=f"o{i}.grib2",
                             url=f"https://example.invalid/o{i}", url_mirrors=(), index_mirrors=(), role="primary",
                             fields=None, reason=None, product_id=f"o{i}", remap=None) for i in range(64)]
    s.acquire(plans, tmp_path / "products", cycle=None, jobs=8)
    return set(seen), live[1], later


def test_one_stream_objects_come_12_at_once_and_are_never_cut_into_jobs_pieces(tmp_path, monkeypatch):
    """ICON's 121 start objects came 8 at once, each cut into --jobs 8 range pieces, 39.6 to 124.1 s (12 Dec 2026);
    12 at once on one stream each, 10.7 to 14.2 s."""
    streams, most, _ = _acquire(tmp_path, monkeypatch)
    assert streams == {1} and most == 12


def test_a_slow_down_answer_halves_the_objects_at_once(tmp_path, monkeypatch):
    _, most, later = _acquire(tmp_path, monkeypatch, slow_after=20)
    assert most == 12 and max(later[24:] or [0]) <= 6


def test_an_entry_staged_twice_describes_the_files_the_store_holds(tmp_path):
    """The second build's receipt differed from the first's under one key (11 Dec 2026): the entry took the second's
    digest beside the first's file, every reader refused it, and the template was built again before every start."""
    import hashlib
    import json
    for name, receipt in (("one", b"{\"built\": 1}"), ("two", b"{\"built\": 22}")):
        run = tmp_path / name
        run.mkdir()
        (run / "grid.nc").write_bytes(b"grid")
        (run / "receipt.json").write_bytes(receipt)
        ps.stage_entry("mesh", "e" * 64, {"spec": 1}, {"grid.nc": run / "grid.nc", "receipt.json": run / "receipt.json"},
                       root=tmp_path / "store")
    entry = next((tmp_path / "store").rglob("entry.json"), None) or next(
        p for p in (tmp_path / "store").rglob("*.json") if b"\"files\"" in p.read_bytes())
    files = json.loads(entry.read_text())["files"]
    held = next((tmp_path / "store").rglob("receipt.json")).read_bytes()
    assert files["receipt.json"] == {"bytes": len(held), "sha256": hashlib.sha256(held).hexdigest()}
