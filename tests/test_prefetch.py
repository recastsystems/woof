"""``woof fetch --prefetch CONFIG``: every first-use download at once.

The breakage: on 3 Dec 2026 a rented machine's preparation downloaded its
files one after another (the 2.28 GB land-cover file on one stream) while
the card and most processors waited.
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import pytest

from woof import fetch, prefetch


def test_jobs_run_side_by_side_and_each_is_reported():
    running, most = [0], [0]
    lock = threading.Lock()
    together = threading.Barrier(3, timeout=60)

    def job(n, fail=False):
        def run():
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            try:
                together.wait()  # all three running at once, however late a thread starts; one at a time breaks it
            finally:
                with lock:
                    running[0] -= 1
            if fail:
                raise RuntimeError("HTTP status 403 from the publisher")
            return n * 1_000_000, f"{n} file(s)"
        return run

    lines = []
    done = prefetch.run_jobs(
        [prefetch.Job("a", job(1)), prefetch.Job("b", job(2)),
         prefetch.Job("c", job(3, fail=True))], progress=lines.append)
    assert most[0] == 3
    assert {d.label for d in done} == {"a", "b", "c"}
    failed = [d for d in done if d.error]
    assert [d.label for d in failed] == ["c"] and "403" in failed[0].error
    assert any(line.startswith("  ok      a: 1.0 MB downloaded") for line in lines)
    assert any("FAILED  c" in line for line in lines)


def test_the_plan_holds_geography_tables_and_each_overlay_domain(monkeypatch, tmp_path):
    monkeypatch.setattr(prefetch, "_highres_jobs",
                        lambda path: [prefetch.Job("d04 terrain", lambda: (0, ""))])
    labels = [job.label for job in prefetch.plan(tmp_path / "c.toml",
                                                 gpuwm_argv0=["woof"])]
    assert labels == ["geography (fetch-geog --config)",
                      "lookup tables (fetch-tables)", "d04 terrain"]


def test_prefetch_main_exits_1_when_a_job_failed(monkeypatch, tmp_path):
    monkeypatch.setattr(prefetch, "plan", lambda path: [
        prefetch.Job("ok", lambda: (5, "")),
        prefetch.Job("bad", lambda: (_ for _ in ()).throw(RuntimeError("no")))])
    lines = []
    assert prefetch.prefetch_main(tmp_path / "c.toml", progress=lines.append) == 1
    assert "1 job(s) FAILED" in lines[-1]


def test_the_fetch_command_takes_the_prefetch_form(monkeypatch, tmp_path):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    fetch.register_cli(sub)
    args = parser.parse_args(["fetch", "--prefetch", str(tmp_path / "c.toml")])
    seen = []
    monkeypatch.setattr(prefetch, "prefetch_main",
                        lambda config: seen.append(Path(config)) or 0)
    assert fetch.fetch_main(args) == 0
    assert seen == [tmp_path / "c.toml"]
    bare = parser.parse_args(["fetch"])
    with pytest.raises(SystemExit, match="--source is required"):
        fetch.fetch_main(bare)


def test_a_nest_inside_its_parent_adds_no_second_terrain_job(monkeypatch, tmp_path):
    from datetime import datetime
    from types import SimpleNamespace as NS
    from woof import case_data
    from woof.static import highres_fetch as hf
    from woof.static import highres_production as hp
    from woof.static import projection

    exp = NS(domains=[NS(grid_id=3), NS(grid_id=4)],
             start_time=datetime(2012, 3, 2, 12))
    data = NS(static_highres=NS(enabled=True))
    boxes = {"g3": hf.FootprintBBox(lat_min=36.0, lat_max=39.5,
                                    lon_min=-87.0, lon_max=-81.5),
             "g4": hf.FootprintBBox(lat_min=36.5, lat_max=38.8,
                                    lon_min=-86.0, lon_max=-82.3)}
    monkeypatch.setattr(case_data, "load_experiment_case",
                        lambda path, require_inputs: (exp, data))
    monkeypatch.setattr(projection, "grids_from_projection_config",
                        lambda e: ["g3", "g4"])
    monkeypatch.setattr(hp, "_scope_reaches", lambda config, grid: True)
    monkeypatch.setattr(hp, "grid_highres_config", lambda config, grid: NS(
        cache_root=str(tmp_path), soil_source="none"))
    monkeypatch.setattr(hf, "domain_footprint", lambda grid, halo: boxes[grid])
    monkeypatch.setattr(hp, "_resolve_plan", lambda cfg, bbox: (
        "terrain", NS(source_id="usgs-3dep-13as")))
    labels = [job.label for job in prefetch._highres_jobs(tmp_path / "c.toml")]
    assert labels == ["d03 terrain (usgs-3dep-13as)"]


def test_a_door_run_as_a_command_reports_what_it_put_on_disk(tmp_path):
    """The geography, tables and aerosol doors were reported as 0.0 MB, and the prefetch as 0.00 GB."""
    import sys

    root = tmp_path / "geog"
    (root / "old").mkdir(parents=True)
    (root / "old" / "kept.bin").write_bytes(b"x" * 1000)
    (root / "grown.bin").write_bytes(b"x" * 100)
    inner = tmp_path / "geog" / "other-job"
    inner.mkdir()
    door = ("import pathlib, sys; r = pathlib.Path(sys.argv[1]); "
            "(r / 'new.bin').write_bytes(b'y' * 1_500_000); "
            "(r / 'grown.bin').write_bytes(b'y' * 400); "
            "(r / 'other-job' / 'theirs.bin').write_bytes(b'z' * 999)")
    job = prefetch._command_job("geography", [sys.executable, "-c", door, str(root)],
                                roots=[root], skip=[inner])
    done = prefetch.run_jobs([job], progress=lambda line: None)[0]
    assert done.error is None
    assert done.bytes == 1_500_000 + 300            # the new file and what the other grew by
    assert "1.5 MB downloaded" in done.line() and "2 file(s) new or grown" in done.detail
