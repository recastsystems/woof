"""The column companion is written only when asked, only from whole level hours, in the level writer's order, once
an hour, and follows the level planes as their hours land (woof.hex.store_columns).

THE BREAKAGE THESE PIN: columns made from an hour whose level planes are still being written (the columns would hold
half an hour's codes and the index would call it whole), a run with no level planes given an empty columns folder,
an hour written twice by a second pass, and a follow that never picks up hours as the level writer finishes them.
The engine's own tests hold the files (WCX1 round trip, the header in the first read, a killed hour unlisted, values
equal to the planes: rw-columns); the values check on the real 20 km run is ``rw_mpas_columns check`` (BUILD-A2.md).
"""

from __future__ import annotations

import json
import re
import stat
import threading
import time
from pathlib import Path

import pytest

from woof.hex import store_columns as sc


ROOT = Path(__file__).resolve().parents[1]


def _stub(tmp: Path, fail_step: str | None = None) -> tuple[Path, Path]:
    """An rw_mpas_columns stand-in that writes what the real one writes for each step, and logs its calls."""

    calls = tmp / "calls.jsonl"
    exe = tmp / "bin" / "rw_mpas_columns"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(f"""#!/usr/bin/env python3
import json, sys, pathlib
a = sys.argv[1:]
open({str(calls)!r}, "a").write(json.dumps(a) + "\\n")
root = pathlib.Path(a[a.index("--root") + 1])
cols = root / "columns"
if a[0] == {fail_step!r}:
    sys.stderr.write("rw_mpas_columns: refused\\n")
    sys.exit(1)
if a[0] == "heights":
    (cols / "static").mkdir(parents=True, exist_ok=True)
    (cols / "static" / "zgrid.wcx").write_bytes(b"WCX1")
elif a[0] == "write":
    h = int(a[a.index("--hour") + 1])
    (cols / "hours").mkdir(parents=True, exist_ok=True)
    (cols / "hours" / f"{{h:03d}}.json").write_text(json.dumps({{"hour": h}}))
elif a[0] == "index":
    whole = sorted(int(p.stem) for p in (cols / "hours").glob("*.json"))
    (cols / "index.json").write_text(json.dumps({{"schema": "woof-wxcolumns/1", "hoursWhole": whole, "fields": [1] * 14, "bytes": 1}}))
print(json.dumps({{"ok": True}}))
""")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe, calls


def _levels(out: Path, hours, fields=sc.COLUMN_FIELDS) -> None:
    (out / "levels" / "hours").mkdir(parents=True, exist_ok=True)
    (out / "levels" / "index.json").write_text(json.dumps({"schema": "woof-wxlevels/1",
                                                           "fields": [{"id": f, "grid": "full"} for f in fields]}))
    for h in hours:
        (out / "levels" / "hours" / f"{h:03d}.json").write_text(json.dumps({"hour": h}))


def _calls(calls: Path) -> list[list[str]]:
    if not calls.is_file():
        return []
    return [json.loads(line) for line in calls.read_text().splitlines()]


def test_a_run_with_no_level_planes_gets_no_columns(tmp_path):
    exe, calls = _stub(tmp_path)
    out = tmp_path / "tiles" / "2026112512"
    out.mkdir(parents=True)
    with pytest.raises(sc.ColumnsError, match="no level planes"):
        sc.write_columns(out, zgrid="z.nc", exe=str(exe))
    assert not (out / "columns").exists()
    assert _calls(calls) == []


def test_only_whole_level_hours_in_the_writer_order(tmp_path):
    exe, calls = _stub(tmp_path)
    out = tmp_path / "2026112512"
    _levels(out, [0, 1, 3])
    # An hour still being written by the level writer: a dot file, and a marker that does not parse.
    (out / "levels" / "hours" / ".002.json.123.tmp").write_text("{")
    (out / "levels" / "hours" / "004.json").write_text("{half")
    s = sc.write_columns(out, zgrid="z.nc", mesh="grid.nc", exe=str(exe))
    assert s["hours_done"] == [0, 1, 3]
    assert s["hours_whole"] == [0, 1, 3]
    steps = [c[0] for c in _calls(calls)]
    assert steps == ["heights", "write", "presets", "write", "presets", "write", "presets", "style", "index"]
    hours = [int(c[c.index("--hour") + 1]) for c in _calls(calls) if c[0] == "write"]
    assert hours == [0, 1, 3]


def test_heights_need_a_zgrid_once(tmp_path):
    exe, calls = _stub(tmp_path)
    out = tmp_path / "2026112512"
    _levels(out, [0])
    with pytest.raises(sc.ColumnsError, match="zgrid"):
        sc.write_columns(out, exe=str(exe))
    sc.write_columns(out, zgrid="z.nc", exe=str(exe))
    _levels(out, [0, 1])
    sc.write_columns(out, exe=str(exe))  # the heights are there: no zgrid needed again
    assert [c[0] for c in _calls(calls)].count("heights") == 1


def test_an_hour_already_whole_is_not_written_again(tmp_path):
    exe, calls = _stub(tmp_path)
    out = tmp_path / "2026112512"
    _levels(out, [0, 1])
    sc.write_columns(out, zgrid="z.nc", exe=str(exe))
    n = len(_calls(calls))
    s = sc.write_columns(out, exe=str(exe))
    assert s["hours_done"] == []
    assert len(_calls(calls)) == n, "nothing to do runs nothing"
    s = sc.write_columns(out, exe=str(exe), again=True, hours={1})
    assert s["hours_done"] == [1]
    assert "--force" in _calls(calls)[-3]


def test_follow_takes_hours_as_the_level_planes_land(tmp_path):
    exe, calls = _stub(tmp_path)
    out = tmp_path / "2026112512"
    _levels(out, [0])

    def land():
        for h in (1, 2):
            time.sleep(0.3)
            _levels(out, range(h + 1))

    t = threading.Thread(target=land)
    t.start()
    s = sc.write_columns(out, zgrid="z.nc", exe=str(exe), follow=True, until_hour=2, poll_seconds=0.05, idle_minutes=0.5)
    t.join()
    assert s["hours_done"] == [0, 1, 2]
    assert s["hours_whole"] == [0, 1, 2]


def test_the_program_is_found_beside_the_level_writer(tmp_path, monkeypatch):
    exe, _ = _stub(tmp_path)
    monkeypatch.delenv("RW_MPAS_COLUMNS", raising=False)
    monkeypatch.setenv("RW_MPAS_LEVELS", str(exe.with_name("rw_mpas_levels")))
    assert sc.find_exe() == exe
    monkeypatch.setenv("RW_MPAS_COLUMNS", "/x/rw_mpas_columns")
    assert sc.find_exe() == Path("/x/rw_mpas_columns")


def test_the_column_companion_comes_from_the_wheels_libexec(tmp_path, monkeypatch):
    """hex 0.7.0 candidate: find_exe was called with nothing beside it and read only the environment and PATH, so a
    wheel carrying rw_mpas_columns refused every --columns run. The ladder's libexec rung finds it now; the
    environment still wins."""
    from woof.hex import engines, store_columns
    bundled = tmp_path / "hexcore" / "libexec" / "rw_mpas_columns"
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"#!/bin/sh" + bytes([10]))
    bundled.chmod(0o755)
    for var in (*engines.COLUMNS.env_names, engines.COLUMNS.gpuwm_env, "RW_MPAS_LEVELS", "RW_WXTILES"):
        monkeypatch.delenv(var, raising=False)
    # (WOOF) locate() asks bundled_candidate(spec, fetch=False): WOOF fetches the hex helpers on first use, and a
    # stand-in without the keyword stopped on TypeError before the ladder was read
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec, **_: bundled if spec is engines.COLUMNS else tmp_path / "none")
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: ())
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert store_columns.find_exe() == bundled
    monkeypatch.setenv("RW_MPAS_COLUMNS", str(tmp_path / "hand"))
    assert store_columns.find_exe() == tmp_path / "hand"


# The 60 km MPAS-physics route: its history holds no 3-D reflectivity, so its level planes offer none.
MPAS_ROUTE_LEVELS = ("temperature", "theta", "wind_speed", "wind", "u", "v", "w", "rh", "qv", "pressure", "rho", "qc",
                     "qi", "qs", "qr", "qg", "ni", "nr")


def test_level_planes_without_reflectivity_get_columns_without_it(tmp_path):
    """hex 0.7.0 candidate: a level set with no reflectivity (the MPAS-physics route's history holds none) had
    ``write`` asked for every column field, which refused the hour, so the route most runs take got no sections or
    soundings. The fields there are are written, by name, in the writer's order; the one missing is named."""
    exe, calls = _stub(tmp_path)
    out = tmp_path / "2026112618"
    _levels(out, [0, 1], fields=MPAS_ROUTE_LEVELS)
    s = sc.write_columns(out, zgrid="z.nc", exe=str(exe))
    assert s["hours_done"] == [0, 1] and not s["failed"] and not s["steps_failed"]
    assert s["absent"] == ["reflectivity"]
    writes = [c for c in _calls(calls) if c[0] == "write"]
    assert len(writes) == 2
    for c in writes:
        assert c[c.index("--fields") + 1].split(",") == [f for f in sc.COLUMN_FIELDS if f != "reflectivity"]
    assert "without reflectivity" in sc.summary_line(s)


def test_every_field_offered_keeps_the_writers_own_command(tmp_path):
    """The WOOF-ArWen route's planes offer every column field: ``write`` is called as it always was (no --fields), so its
    columns are the same bytes as before."""
    exe, calls = _stub(tmp_path)
    out = tmp_path / "2026112512"
    _levels(out, [0])
    s = sc.write_columns(out, zgrid="z.nc", exe=str(exe))
    assert s["absent"] == []
    (write,) = [c for c in _calls(calls) if c[0] == "write"]
    assert write == ["write", "--root", str(out), "--hour", "0"]


def test_level_planes_without_the_winds_are_refused_by_name(tmp_path):
    exe, calls = _stub(tmp_path)
    out = tmp_path / "2026112618"
    _levels(out, [0], fields=[f for f in MPAS_ROUTE_LEVELS if f not in ("u", "v", "wind", "wind_speed")])
    with pytest.raises(sc.ColumnsError, match="the level planes offer no u, v"):
        sc.write_columns(out, zgrid="z.nc", exe=str(exe))
    assert _calls(calls) == []


def test_a_failed_style_or_index_is_named_not_listed_as_an_hour(tmp_path):
    """hex 0.7.0 candidate: a failed style and index were reported as hours -1 and -2."""
    exe, calls = _stub(tmp_path, fail_step="style")
    out = tmp_path / "2026112512"
    _levels(out, [0])
    s = sc.write_columns(out, zgrid="z.nc", exe=str(exe))
    assert s["failed"] == {} and sorted(s["steps_failed"]) == ["style"]
    line = sc.summary_line(s)
    # Judge the words after the folder: a run folder such as .../20261128-1248/ holds "-1" itself (daily rehearsal).
    said = line.split(": ", 1)[1]
    assert "failed style" in said and "-1" not in said and "hours [" not in said
    assert sc.main([str(out), "--columns-exe", str(exe), "--again"]) == 1


def test_the_column_fields_are_the_renderers():
    """COLUMN_FIELDS mirrors rw-columns' own list (what ``write`` writes untold): the two drifting apart would ask for
    a field set the bundled writer does not make."""
    patch = (ROOT / "docs/s2s/engine-patches/0017-renderer-globe-line.patch").read_text(encoding="utf-8")
    m = re.search(r"pub const COLUMN_FIELDS: &\[&str\] = &\[(.*?)\];", patch, re.S)
    assert m, "rw-columns COLUMN_FIELDS not found in patch 0017"
    assert tuple(re.findall(r'"([a-z_]+)"', m.group(1))) == sc.COLUMN_FIELDS
    assert set(sc.CORE_FIELDS) <= set(sc.COLUMN_FIELDS)
