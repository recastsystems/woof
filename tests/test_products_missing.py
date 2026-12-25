"""A program that only draws never undoes a forecast; the exit status says when the maps asked for are missing.

THE BREAKAGE THAT KEEPS (a machine with an older C library): the sounding program did not start there, and every
forecast ended as a failure at its last step with all its model work done. THE BREAKAGE THIS PREVENTS (21 Dec 2026):
a renderer that refused its contract check left `woof go` at exit 0 with no map drawn (test_maps_not_drawn_exit.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from woof import go_cli, live_columns, products_missing, runplan, rustwx, soundings
from woof.cli import main
from test_go_declared_inputs import case, launch_seams  # noqa: F401 - the fixture

pytestmark = pytest.mark.skipif(os.name == "nt", reason="stands in for a Linux program with a shell script")

NEEDS = "it needs GLIBC_2.43, which is newer than this system's C library"


def unloadable(tmp_path, name):
    """A program whose start fails the way the system's loader fails one built against a newer C library."""

    path = tmp_path / "programs" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("#!/bin/sh\n"
                    f"echo \"$0: /lib/x86_64-linux-gnu/libm.so.6: version \\`GLIBC_2.38' not found (required by $0)\" >&2\n"
                    f"echo \"$0: /lib/x86_64-linux-gnu/libc.so.6: version \\`GLIBC_2.43' not found (required by $0)\" >&2\n"
                    "exit 1\n")
    path.chmod(0o755)
    return path


def test_the_loaders_reason_is_said_in_plain_words():
    assert products_missing.loader_words(
        "rw_soundings: /lib/libm.so.6: version `GLIBC_2.9' not found (required by rw_soundings)\n"
        "rw_soundings: /lib/libc.so.6: version `GLIBC_2.43' not found (required by rw_soundings)\n") == NEEDS
    assert products_missing.loader_words(
        "rw_wrfbatch: error while loading shared libraries: libvulkan.so.1: cannot open shared object file: "
        "No such file or directory") == "it needs libvulkan.so.1, which is not on this system"
    assert products_missing.loader_words("thread 'main' panicked at src/main.rs:4") is None
    assert products_missing.loader_words(None) is None


def test_a_sounding_program_that_does_not_load_is_no_renderer(tmp_path, monkeypatch):
    monkeypatch.setenv(soundings.ENV, str(unloadable(tmp_path, "rw_soundings")))
    with pytest.raises(soundings.RendererUnavailable, match="does not load on this machine: it needs GLIBC_2.43"):
        soundings.binary()


def test_a_map_program_that_does_not_load_says_why(tmp_path):
    """A real program whose C library is not there: the system's own loader refuses it."""

    program = tmp_path / "rw_wrfbatch"
    image = Path("/bin/true").read_bytes()
    if b"\0libc.so.6\0" not in image:
        pytest.skip("this system's /bin/true names no libc.so.6")
    program.write_bytes(image.replace(b"\0libc.so.6\0", b"\0libX.so.9\0"))
    program.chmod(0o755)
    ok, why = rustwx.probe_renderer(program)
    assert not ok
    assert why == f"it {products_missing.DOES_NOT_LOAD}: it needs libX.so.9, which is not on this system"


def test_the_store_says_so_when_it_is_armed_and_fails_no_hour(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv(soundings.ENV, str(unloadable(tmp_path, "rw_soundings")))
    said, heard = [], threading.Event()

    def warn(code, message, **_):
        said.append((code, message))
        heard.set()

    store = live_columns.LiveColumns(tmp_path / "run" / "columns", warn=warn)
    assert heard.wait(30)          # before any frame exists
    assert [code for code, _ in said] == ["columns_unavailable"] and NEEDS in said[0][1]
    store.frame_committed(domain=1, valid_time=None, path=tmp_path / "run" / "wrfout_d01_2024-04-26_18_00_00")
    summary = store.stop()
    assert len(said) == 1 and summary["failed"] == [] and summary["missing"] is None
    row = products_missing.columns_row(summary, tmp_path / "run")
    assert row["products"] == "soundings" and NEEDS in row["why"]
    assert row["draw"].startswith(f"woof soundings {tmp_path / 'run'} --columns ")


def test_the_launch_names_a_map_program_that_does_not_load(tmp_path, monkeypatch):
    monkeypatch.setattr(go_cli, "render_extra_missing",
                        lambda: f"the renderer at /x: it {products_missing.DOES_NOT_LOAD}: {NEEDS}")
    line, = products_missing.launch_check(render_products="t2")
    assert NEEDS in line and "The forecast runs" in line
    assert products_missing.launch_check(render_products="none") == []
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)
    assert products_missing.launch_check(render_products="t2") == []


@pytest.mark.parametrize("broken", ["maps", "soundings", "both"])
def test_a_forecast_whose_drawing_program_does_not_load_ends_as_a_success(
        tmp_path, monkeypatch, capsys, launch_seams, broken):  # noqa: F811
    """`woof go`, whole: `completed`, the files kept, and what is missing named with its command; exit 69 when the
    maps are missing (products_missing.MAPS_NOT_DRAWN_EXIT), exit 0 when only the soundings are."""

    config, out = case(tmp_path), tmp_path / "run"
    if broken in ("maps", "both"):
        monkeypatch.setattr(go_cli, "render_extra_missing",
                            lambda: f"the map program (rw_wrfbatch) {products_missing.DOES_NOT_LOAD}: {NEEDS}")
    if broken in ("soundings", "both"):
        monkeypatch.delenv("WOOF_COLUMNS", raising=False)
        monkeypatch.setenv(soundings.ENV, str(unloadable(tmp_path, "rw_soundings")))
    else:
        monkeypatch.setenv("WOOF_COLUMNS", "off")
    code = 0 if broken == "soundings" else products_missing.MAPS_NOT_DRAWN_EXIT
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off", "--no-memory-gate"]) == code
    text = capsys.readouterr()
    assert "go: complete" in text.out and NEEDS in text.err
    assert list(out.glob("wrfout_d*"))
    events = runplan.read_events(out / runplan.EVENTS_FILENAME)
    assert events[-1]["event"] == "completed"
    want = {"maps": ["maps"], "soundings": ["soundings"], "both": ["maps", "soundings"]}[broken]
    rows = events[-1]["products_missing"]
    assert [row["products"].split()[0] for row in rows] == want
    assert all(NEEDS in row["why"] and row["draw"].startswith("woof ") for row in rows)
    record = json.loads((out / products_missing.RECORD).read_text())
    assert record["forecast"] == "complete" and record["missing"] == rows
    codes = [event.get("code") for event in events if event["event"] == "warning"]
    names = [event["event"] for event in events]
    if broken != "soundings":      # said before the model starts
        assert codes.index("drawing_program_unusable") < codes.index("products_missing")
        assert names.index("warning") < names.index("stage_started") or "drawing_program_unusable" in codes
    for row in rows:
        assert row["draw"] in text.err


def test_a_renderer_that_fails_on_a_product_leaves_a_finished_run(tmp_path, monkeypatch, capsys,
                                                                  launch_seams):  # noqa: F811
    config, out = case(tmp_path), tmp_path / "run"

    def failing(label, argv, **kwargs):
        raise go_cli.GoStageFailed(1, "render FAIL: no field for sbcape\nrender: 4 file(s)")

    monkeypatch.setattr(go_cli, "_run_stage", failing)
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off", "--no-memory-gate"]) \
        == products_missing.MAPS_NOT_DRAWN_EXIT
    row, = [r for r in products_missing.read(out) if r["products"].startswith("maps")]
    assert row["why"] == "the renderer exited 1: render FAIL: no field for sbcape"
    assert "render: 4 file(s)" in row["said"]


def test_a_stop_while_drawing_is_still_a_stop(tmp_path, monkeypatch):
    def stopped(*a, **k):
        raise go_cli.GoStageFailed(go_cli.INTERRUPT_EXIT_CODE)

    monkeypatch.setattr(go_cli, "_render_stage", stopped)
    with pytest.raises(go_cli.GoStageFailed):
        go_cli.draw_finished_run({"render_products": "t2", "run": tmp_path}, explain=False)


def test_drawing_what_was_missing_clears_its_row(tmp_path):
    rows = [products_missing.missing_row("maps (t2)", "x", "woof render"),
            products_missing.missing_row("soundings", "y", "woof soundings")]
    assert products_missing.write(tmp_path, rows) == tmp_path / products_missing.RECORD
    (tmp_path / "png").mkdir()
    products_missing.drawn(tmp_path / "png", soundings=False)
    assert [row["products"] for row in products_missing.read(tmp_path)] == ["soundings"]
    products_missing.drawn(tmp_path / "columns", soundings=True)
    assert not (tmp_path / products_missing.RECORD).exists()
    products_missing.write(tmp_path, rows)
    assert products_missing.write(tmp_path, []) is None and not (tmp_path / products_missing.RECORD).exists()


def test_the_message_names_each_product_and_its_command():
    text = products_missing.sentence([products_missing.missing_row("maps", "a\n b", "woof render X"),
                                      products_missing.missing_row("soundings", "c", "woof soundings Y")])
    assert text.splitlines() == [
        "the forecast is complete and its files are kept; not drawn: maps (a b); soundings (c). "
        "Draw them from the finished run, without running the model again:",
        "  woof render X", "  woof soundings Y"]
