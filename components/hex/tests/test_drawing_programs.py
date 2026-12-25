"""A program that only draws never decides whether a forecast succeeded.

THE BREAKAGE THIS PREVENTS (a machine with an older C library): the sounding program did not start there, and every
run ended as a failure at its last step with its model work done."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from woof.hex import column_store, drawing_programs, engines

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="asks the Linux loader")


def unloadable(folder: Path, name: str) -> Path:
    """A real program whose C library is not there: the system's own loader refuses it."""

    image = Path("/bin/true").read_bytes()
    if b"\0libc.so.6\0" not in image:
        pytest.skip("this system's /bin/true names no libc.so.6")
    folder.mkdir(parents=True, exist_ok=True)
    program = folder / name
    program.write_bytes(image.replace(b"\0libc.so.6\0", b"\0libX.so.9\0"))
    program.chmod(0o755)
    return program


WHY = "does not load on this machine: it needs libX.so.9, which is not on this system"


def test_the_loader_is_asked_without_running_the_program(tmp_path, monkeypatch):
    assert engines.does_not_load(unloadable(tmp_path, "rw_soundings")) == WHY
    assert engines.does_not_load("/bin/true") is None
    script = tmp_path / "script"
    script.write_text(f"#!/bin/sh\ntouch {tmp_path / 'ran'}\n")
    script.chmod(0o755)
    assert engines.does_not_load(script) is None and not (tmp_path / "ran").exists()
    assert engines.does_not_load(None) is None and engines.does_not_load(tmp_path / "absent") is None


def test_a_newer_c_library_is_named_plainly(tmp_path, monkeypatch):
    program = unloadable(tmp_path, "rw_wrfbatch")
    engines._loader_answer.cache_clear()
    monkeypatch.setattr(engines.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr=(
        f"{program}: /lib/libm.so.6: version `GLIBC_2.9' not found (required by {program})\n"
        f"{program}: /lib/libc.so.6: version `GLIBC_2.43' not found (required by {program})\n")))
    assert engines.does_not_load(program) == ("does not load on this machine: it needs GLIBC_2.43, which is newer than "
                                              "this system's C library")
    engines._loader_answer.cache_clear()


def test_an_engine_that_does_not_load_is_refused_when_it_is_resolved(tmp_path, monkeypatch):
    program = unloadable(tmp_path, engines.CONVERT.name)
    with pytest.raises(engines.EngineRefusal, match="rw_mpas_convert does not load on this machine: it needs libX.so.9"):
        engines.resolve(engines.CONVERT, program)


def test_the_launch_names_each_program_that_does_not_load(tmp_path, monkeypatch, capsys):
    for spec in (engines.CONVERT, engines.RENDERER, engines.POINTS):
        monkeypatch.setenv(spec.env_names[0], "/bin/true")
    monkeypatch.setenv(engines.SOUNDINGS.env_names[0], str(unloadable(tmp_path, "rw_soundings")))
    line, = drawing_programs.launch_check()
    assert line.startswith(f"rw_soundings {WHY}; this run will draw no any-point soundings")
    assert capsys.readouterr().out == f"DRAWING {line}\n"
    monkeypatch.setenv(engines.SOUNDINGS.env_names[0], "/bin/true")
    assert drawing_programs.launch_check() == []


def test_a_sounding_program_that_does_not_load_fails_no_hour(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    monkeypatch.setenv(engines.SOUNDINGS.gpuwm_env, str(unloadable(tmp_path, "rw_soundings")))
    frames = []
    for hour in ("00", "01"):
        frames.append(tmp_path / f"wrfout_d01_2026-05-16_{hour}_00_00")
        frames[-1].write_bytes(b"")
    receipt = column_store.write(frames, tmp_path / "columns")
    assert receipt["files"] == 0 and receipt["failed"] == [] and receipt["missing"] is None
    assert receipt["unavailable"] == f"the sounding program (rw_soundings) {WHY}"
    assert "COLUMNS none: the sounding program" in capsys.readouterr().out


def manifest(**over):
    return {"views": [{"view": "refined-core", "rc": 0, "counts": {"rendered": 4, "failed": 0}}],
            "failed_views": [], "points": {"rc": 0}, **over}


def test_the_record_names_what_a_products_pass_could_not_draw(tmp_path):
    assert drawing_programs.of_manifest(manifest()) == []
    rows = drawing_programs.of_manifest(manifest(
        views=[{"view": "refined-core", "rc": 0, "counts": {}, "soundings_unavailable": "the sounding program does not load"},
               {"view": "global", "rc": 1, "counts": {"failed": 2}},
               {"view": "refined-context", "rc": 1, "counts": {"failed": 0}, "soundings_missing": "soundings missing for 1 hour(s)"}],
        failed_views=["global", "refined-context"], points={"rc": 127, "refusal": "no libX"}))
    assert [row["products"] for row in rows] == ["maps (global)", "point soundings and meteograms", "any-point soundings"]
    draw = drawing_programs.command(tmp_path, tmp_path / "products", None)
    assert draw == f"woof hex products {tmp_path}"
    drawing_programs.write(tmp_path, rows, draw)
    record = json.loads((tmp_path / drawing_programs.RECORD).read_text())
    assert record["forecast"] == "complete" and record["schema"] == "gpuwm.products-missing/v1"
    assert all(row["draw"] == draw for row in record["missing"])
    words = drawing_programs.sentence(drawing_programs.read(tmp_path))
    assert words.startswith("the forecast is complete and its files are kept; not drawn: maps (global) (2 map(s) failed")
    assert words.endswith(f"without running the model again: {draw}")
    drawing_programs.write(tmp_path, [])         # a later pass that drew it all
    assert drawing_programs.read(tmp_path) == [] and not (tmp_path / drawing_programs.RECORD).exists()


def test_a_products_step_that_never_started_is_named_too(tmp_path, capsys):
    found = drawing_programs.finished_without(tmp_path, 2, out=tmp_path / "maps", why="rw_mpas_convert does not load")
    row, = found["products_missing"]
    assert row["why"] == "rw_mpas_convert does not load" and row["draw"].endswith(f"--out {tmp_path / 'maps'}")
    assert "the forecast is complete" in capsys.readouterr().out


def test_a_refused_products_door_leaves_the_record(tmp_path, monkeypatch):
    from woof.hex import products_door
    from woof.hex.errors import MpasPortError
    monkeypatch.delenv("WOOF_HEX_LIVE_DRAW", raising=False)

    def refused(args):
        raise MpasPortError("rw_mpas_convert does not load on this machine: it needs X\n  detail")

    monkeypatch.setattr(products_door, "_run_products", refused)
    with pytest.raises(MpasPortError):
        products_door.run_products(SimpleNamespace(forecast=None, forecast_dir=str(tmp_path), out=None, case=None))
    row, = drawing_programs.read(tmp_path)
    assert row["why"] == "rw_mpas_convert does not load on this machine: it needs X"
