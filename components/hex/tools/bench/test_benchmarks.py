"""CPU checks for the public benchmark page and the measurement instrument."""
import pytest

pytestmark = pytest.mark.skip(reason="Recast WOOF folds the hex model's package, not its benchmark ledger (benchmarks/)")

import hashlib
import json
import os
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import netCDF4
import pytest

import render_benchmarks as page
import run_row as runner


def test_generated_page_matches_ledger():
    rendered = page.render(page.TABLE)
    assert rendered == page.PAGE.read_text()
    assert "[fast](../benchmarks/receipts/verification-30-m30-on.json)" in rendered
    assert "1.64×" in rendered
    assert "](../benchmarks/receipts/submitted-60-cold.json)" not in rendered
    assert "[measured:" not in rendered and "TODO" not in rendered
    kentucky = _sections(rendered)["Kentucky regional scaling and capacity"]
    # The 250 m two-card domain ran with the 0.7.4 work (docs/manual/12-same-host-ranks.md); the page says so.
    assert "No 250 m two-card forecast has completed on record." not in kentucky
    assert "0.7073 s per 1 s step" in " ".join(kentucky.split())
    assert "The weighted 381 km cut has no two-card timing on record." in kentucky


def test_unfilled_slot_in_the_regional_section_is_refused(tmp_path):
    # The page once carried hand prose where this file still held a slot, so the page and its source disagreed.
    ledger = json.loads(page.TABLE.read_text())
    (tmp_path / "receipts").mkdir()
    for entry in [ledger["comparison"], *ledger["runs"]]:
        (tmp_path / entry["receipt"]).write_bytes((page.TABLE.parent / entry["receipt"]).read_bytes())
    path = tmp_path / page.TABLE.name
    path.write_bytes(page.TABLE.read_bytes())
    for prose in page.TABLE.parent.glob("*.md.in"):
        (tmp_path / prose.name).write_bytes(prose.read_bytes())
    for name in ("kentucky-regional.md.in", "gfs_v17-60km.md.in"):
        section = (page.TABLE.parent / name).read_text()
        for slot in ("[measured: big two-card peaks]", "**TODO: commit and receipt**"):
            (tmp_path / name).write_text(section + "\n" + slot + "\n")
            with pytest.raises(ValueError, match="unfilled measurement slot"):
                page.render(path)
        (tmp_path / name).write_text(section)
    assert page.render(path) == page.render(page.TABLE)


def test_a_sections_prose_comes_from_its_source_file():
    """THE BREAKAGE (3f5f3b500): a paragraph on the time to the first file and map was added to the generated ledger
    by hand, so the page no longer matched what the renderer writes and the next render would have dropped it."""

    note = (page.TABLE.parent / "gfs_v17-60km.md.in").read_text().rstrip()
    rendered = page.render(page.TABLE)
    sixty = _sections(rendered)["gfs_v17 at 60 km"]
    assert note in sixty and rendered.count(note) == 1
    assert "first map came at 152.2 s" in " ".join(sixty.split())


def _sections(text):
    parts = text.split("\n## ")
    return {part.split("\n", 1)[0]: part for part in parts[1:]}


def test_rows_without_a_measurement_are_not_drawn():
    # A rate row with both rate cells empty, or a table with no rows, reads as unfinished work.
    rendered = page.render(page.TABLE)
    for line in rendered.splitlines():
        if line.startswith("| ") and not line.startswith("| Cache") and not line.startswith("| Mode"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 10:
                assert cells[5] or cells[6], line
    sections = _sections(rendered)
    fifteen = sections["gfs_v17 at 15 km"]
    assert "Fast mode at 15 km is not part of 0.7.0." in fifteen
    # The four-card rows are pool-only defaults: no fast cell and no ratio.
    rows = [l for l in fifteen.splitlines() if l.startswith("| cold |") or l.startswith("| warm |")]
    assert rows
    for line in rows:
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells[2] == "pool only" and cells[3] == "4" and cells[5] and not cells[6] and not cells[7], line
    regional = sections["hrrrv5 at 3 km"]
    # The three-hour release runs give a rate over hours 2-3 for both modes; one-hour runs give clocks only.
    for cache in ("cold", "warm"):
        line = next(l for l in regional.splitlines() if l.startswith(f"| {cache} | 59 | standard | 1 | 2–3 |"))
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells[5] and cells[6] and cells[8] == "e652bf183", line
    assert "are one-hour forecasts" in regional and "A steady rate requires a second forecast hour." in regional
    for name in ("def-cold", "def-warm", "fwd-cold", "fwd-warm"):
        assert f"(../benchmarks/receipts/verification-3-v2-{name}.json)" in regional
    assert "verification-3-b3-fwd.json" not in rendered
    assert "guards that regional fast configuration" not in rendered


def test_section_without_rows_prints_prose_only(tmp_path):
    ledger = json.loads(page.TABLE.read_text())
    ledger["runs"] = [r for r in ledger["runs"] if r["suite"] == "hrrrv5"]
    (tmp_path / "receipts").mkdir()
    for entry in [ledger["comparison"], *ledger["runs"]]:
        (tmp_path / entry["receipt"]).write_bytes((page.TABLE.parent / entry["receipt"]).read_bytes())
    path = tmp_path / page.TABLE.name
    path.write_text(json.dumps(ledger))
    sections = _sections(page.render(path))
    for name in ("gfs_v17 at 60 km", "gfs_v17 at 30 km", "gfs_v17 at 15 km"):
        assert "|" not in sections[name] and sections[name].strip().count("\n\n") >= 1
    assert "| Mode |" in sections["hrrrv5 at 3 km"]


def test_page_links_resolve():
    text = page.PAGE.read_text()
    targets = re.findall(r"\]\((\.\./[^)#]+)\)", text)
    assert targets
    for target in targets:
        assert (page.PAGE.parent / target).resolve().is_file(), target


def test_missing_and_mismatched_receipts(tmp_path):
    row = json.loads(page.TABLE.read_text())["runs"][0]
    with pytest.raises(ValueError, match="missing benchmark fields"):
        page.validate({k: v for k, v in row.items() if k != "receipt"}, tmp_path)
    with pytest.raises(FileNotFoundError):
        page.validate(row, tmp_path)
    target = tmp_path / row["receipt"]
    target.parent.mkdir()
    target.write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        page.validate(row, tmp_path)
    original = json.loads((page.TABLE.parent / row["receipt"]).read_text())
    original["run"]["first_output_s"] += 1
    runner.save(target, original)
    row["receipt_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="differs from its receipt"):
        page.validate(row, tmp_path)


def test_incomplete_step_and_telemetry_windows(tmp_path):
    with pytest.raises(ValueError, match="incomplete model-step"):
        runner.steady({11: 2}, 360, 2)
    path = tmp_path / "smi.csv"
    path.write_text("2026/12/01 00:00:00.000, gpu, example, 32000, 2000\n"
                    "2026/12/01 00:00:01.000, gpu, example, 32000, 2400\n")
    with pytest.raises(ValueError, match="incomplete 1 Hz"):
        runner.telemetry(path, ["gpu"], runner.datetime(2026, 12, 1), 15)


def test_cold_and_warm_writer_measurements(tmp_path, monkeypatch):
    # A real child writes NetCDF files and emits known steps. Only the forecast and GPU are simulated.
    out = tmp_path / "pair"
    out.mkdir()
    (out / "receipts").mkdir()
    runner.save(out / "reservation.json", {"mode": "fixture"})
    writer = tmp_path / "write.py"
    writer.write_text("""
from datetime import datetime, timedelta
from pathlib import Path
import json, os, sys, time
import netCDF4
folder = Path(sys.argv[1]) / "forecast"
folder.mkdir()
cache = Path(os.environ["CUPY_CACHE_DIR"])
cache.mkdir(parents=True, exist_ok=True)
(cache / "kernel").touch()
time.sleep(1.2)
for h in range(3):
    date = datetime(2024, 5, 21) + timedelta(hours=h)
    target = folder / date.strftime("cuda-history.%Y-%m-%d_%H.%M.%S.nc")
    temp = target if h == 0 else folder / "atomic.tmp"
    with netCDF4.Dataset(temp, "w") as d:
        d.createDimension("nCells", 163842)
        d.createDimension("nVertLevels", 55)
        d.createVariable("theta", "f4")[:] = 275
    if temp != target:
        temp.rename(target)
for step in range(1, 21):
    print(json.dumps({"step": step, "seconds": 2 if step > 10 else 8}))
""")
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!{sys.executable}\n" + """
from datetime import datetime
import time
while True:
    print(datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f") + ", GPU-a, test card, 32000, 2500", flush=True)
    time.sleep(1)
""")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(runner, "cli_command", lambda args, work: [sys.executable, str(writer), str(work)])
    args = SimpleNamespace(km=60, ranks=1, hours=2, levels=55, out=out, pool32=False, mode="fast", checkpoint=None)
    for cache in ("cold", "warm"):
        runner.arm(args, cache, {"engine": "a"*40, "hex": "b"*40}, ["GPU-a"])
        row = runner.finish(out, cache)
        assert row["steady_s_per_fh"] == 20
        assert row["peak_mib_per_card"] == [2500]
        assert row["nonfinite_count"] == 0
        assert 0 < row["first_output_s"] <= row["last_output_closed_s"] <= row["command_wall_s"]
        assert row["steady_hours"] == [2, 2]
        events = json.loads((out / cache / "file-events.json").read_text())
        assert {"closed", "published"} <= {e["event"] for e in events}
        page.validate(row, out)

    target = next((out / "warm/forecast").glob("*.nc"))
    with netCDF4.Dataset(target, "r+") as dataset:
        dataset.variables["theta"][:] = float("nan")
    assert runner.scan([target]) == ((163842, 55), 1)


def test_failed_pool_request_never_produces_rows(tmp_path, monkeypatch):
    runner_path = tmp_path / "pool"
    runner_path.write_text("#!/bin/sh\nexit 75\n")
    runner_path.chmod(0o755)
    output = tmp_path / "requested"
    for key, value in {"BENCH_POOL": runner_path, "BENCH_LEASE": "test",
                       "WOOF_HEX_GLOBAL_CACHE": tmp_path}.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(runner, "revision", lambda *args: "a" * 40)
    monkeypatch.setattr(runner, "cli_command", lambda *args: ["fixture"])
    monkeypatch.setattr(sys, "argv", ["run_row.py", "--km", "30", "--mode", "fast", "--cards", "2",
                                      "--host-mib", "92000", "--out", str(output)])
    assert runner.main() == 75
    argv = json.loads((output / "allocation-request.json").read_text())
    assert argv[1:7] == ["test", "--exclusive", "--cards", "2", "--host-mib", "92000"]
    assert not (output / "rows.json").exists()


def test_recursive_regional_events_include_vertical_grid(tmp_path):
    folder = tmp_path / "forecast"
    events = runner.OutputEvents(folder, recursive=True)
    start = runner.time.monotonic()
    try:
        folder.mkdir()
        events.poll(1, start)
        (folder / "meta").mkdir()
        events.poll(1, start)
        (folder / "meta/zgrid.nc").touch()
        events.poll(1, start)
        assert [item["file"] for item in events.events] == ["meta/zgrid.nc"]
    finally:
        os.close(events.fd)


def test_checkpoint_median_uses_whole_hours_after_warmup():
    steps = {i: (1, 2, 4, 30)[(i - 1) // 2] for i in range(1, 9)}
    assert runner.steady(steps, 1800, 4, checkpoint=True) == 8
    assert runner.steady(steps, 1800, 4) == 24


def test_atomic_publication_keeps_an_unseen_close_unknown(tmp_path):
    folder = tmp_path / "forecast"
    external = tmp_path / "previously-closed.tmp"
    external.touch()
    events = runner.OutputEvents(folder)
    start = runner.time.monotonic()
    try:
        folder.mkdir()
        events.poll(1, start)
        external.rename(folder / "history.nc")
        events.poll(1, start)
        assert len(events.events) == 1
        assert events.events[0]["event"] == "published"
        assert events.events[0]["closed_s"] is None
    finally:
        os.close(events.fd)


def test_hard_link_publication_counts_and_temporaries_drop(tmp_path):
    # The regional history writer stages each file in a scratch folder, links it into place and deletes the stage.
    folder = tmp_path / "forecast"
    events = runner.OutputEvents(folder, recursive=True)
    start = runner.time.monotonic()
    try:
        folder.mkdir()
        events.poll(1, start)
        (folder / "scratch").mkdir()
        events.poll(1, start)
        staged = folder / "scratch/native.nc"
        staged.write_bytes(b"x")
        events.poll(1, start)
        os.link(staged, folder / "history.nc")
        staged.unlink()
        events.poll(1, start)
        (folder / "diag.nc").write_bytes(b"y")
        events.poll(1, start)
        events.settle()
        assert [(e["file"], e["event"]) for e in events.events] == [("history.nc", "linked"), ("diag.nc", "closed")]
        assert events.events[0]["closed_s"] is None
        assert events.events[1]["closed_s"] is not None
    finally:
        os.close(events.fd)


def _samples(path, seconds):
    start = runner.datetime(2026, 12, 2, 18)
    path.write_text("".join(
        (start + runner.timedelta(seconds=t)).strftime("%Y/%m/%d %H:%M:%S.%f") + ", GPU-a, card, 97887, " + str(1000 + int(t)) + "\n"
        for t in seconds))
    return start


def test_sampling_gap_before_the_last_output_refuses(tmp_path):
    path = tmp_path / "smi.csv"
    start = _samples(path, [*range(0, 11), *range(16, 26)])
    with pytest.raises(ValueError, match="before the last output"):
        runner.telemetry(path, ["GPU-a"], start, 20)


def test_sampling_gap_after_the_last_output_is_recorded(tmp_path):
    path = tmp_path / "smi.csv"
    start = _samples(path, [*range(0, 23), 28, 29])
    hardware, peaks, inside, after = runner.telemetry(path, ["GPU-a"], start, 20)
    assert hardware == ("card", 97887)
    assert peaks == [1029]
    assert inside == 1.0 and after == 6.0
