"""A download that waits says so, and a packaged source's download is seen moving (woof.hex.fetch_words)."""

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from types import SimpleNamespace

import pytest

from woof.hex import fetch_words
from woof.hex import hrrr_intermediate as hi


def test_a_download_that_has_not_started_says_so_and_a_moving_one_is_left_alone(monkeypatch):
    said = []
    with fetch_words.listening("fetch hrrr f00", said.append, after=0.2, again=0.3) as heard:
        time.sleep(0.9)
        waiting = list(said)
        for step in range(8):
            heard.event("fetch_progress", file="a", bytes=step)
            time.sleep(0.1)
        moving = list(said)
        for _ in range(6):
            heard.event("fetch_progress", file="a", bytes=7)  # the ticker's word, the same byte count
            time.sleep(0.1)
    assert len(waiting) >= 2 and all("no file has started for" in line for line in waiting)
    assert moving == waiting
    assert "nothing new has arrived for" in said[-1] and len(said) > len(moving)
    assert 0.8 < heard.waited_s < 3


def test_the_hrrr_hour_says_it_waits_and_records_how_long(tmp_path, monkeypatch):
    # 21 Dec 2026: 105 s with nothing printed or saved before the first hour's download began.
    fetch = pytest.importorskip("woof.fetch")
    progress = pytest.importorskip("woof.progress")
    monkeypatch.setattr(fetch_words, "QUIET_AFTER_S", 0.2)
    monkeypatch.setattr(fetch, "select_fetch_engine", lambda *a, **k: SimpleNamespace(engine="rust", binary=None, selection="t"))
    row = hi.source_row("hrrr")
    cycle = datetime(2026, 11, 30, 18)

    def fetch_hrrr(*, cycle, hours, out, analyzed_aerosol=False, extras=(), **_words):
        time.sleep(0.8)
        progress.emit_event("fetch_started", file="a", bytes=0)
        for path in row.hour_files(out, cycle, hours[0]):
            path.write_bytes(b"GRIB")

    monkeypatch.setattr(fetch, "fetch_hrrr", fetch_hrrr)
    said = []
    request = SimpleNamespace(source=row, grib_dir=str(tmp_path / "none"), out_dir=str(tmp_path / "met"), cycle=cycle, workers=1)
    hi._ensure_hour(request, 0, said.append)
    assert any(re.match(r"fetch hrrr f00: no file has started for \d+ s; the download waits", line) for line in said), said
    end = [json.loads(line) for line in (tmp_path / "met/timeline.jsonl").read_text().splitlines()][-1]
    assert 0.7 < end["attrs"]["waited_s"] < 5


def test_a_packaged_download_is_seen_moving(tmp_path):
    # A packaged source printed "FETCH ..." and nothing more until every file had landed.
    log = tmp_path / "fetch.log"
    child = ("import sys,time\n"
             "print('woof fetch: woof 3.0.19 -- installed wheel at x')\n"
             "print('fetch gfs: f000: a starting (host)', flush=True); time.sleep(0.6)\n"
             "print('fetch gfs: 1 of 2 files done, 3.0 MiB, 5.0 MiB/s aggregate', flush=True); time.sleep(0.6)\n")
    said, during = [], []
    with fetch_words.listening("fetch gfs", said.append, log_file=log, after=30):
        with log.open("w") as handle:
            process = subprocess.Popen([sys.executable, "-c", child], stdout=handle, stderr=subprocess.STDOUT)
            while process.poll() is None:
                during = list(said)
                time.sleep(0.05)
    assert during and "starting (host)" in during[0]
    assert [line for line in said if "files done" in line] == ["fetch gfs: 1 of 2 files done, 3.0 MiB, 5.0 MiB/s aggregate"]
    assert not any("installed wheel" in line for line in said)
