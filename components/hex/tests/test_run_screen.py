"""What a running command shows: stages, hours, warnings and the map page; everything else in its output file.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): three 6 h regions printed 4.3 MB on the screen, 4.2 MB of it receipts of
1.4 MB on one line, with the few lines a user needs lost in it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from woof.hex.run_screen import LINE_CHARACTERS, shown

# Lines of a recorded 3 km, 6 h region from ECMWF (paths shortened).
FLOOD = (
    '{"edge_hoist_lpt": {"kernel": "transport_edge_chunk", "owners": 76000, "rows": 55, "chosen": 5}}',
    '{"native_memory_admission": {"route": "mpas", "warning": "none"}}',
    "HOST-BUDGET admit refined-core/series:CONVERT need=1.5G (measured 1.5G at 7 frames) frames=7 waited=0.0s",
    "CONVERT BUDGET\t2026-12-20_13:00:00\tRAINC+RAINNC\tmesh=4.911446630e-4\tgrid=4.863336101e-4",
    "RENDER $ rw_wrfbatch --in frames --out maps --products all",
    "FRAME 2026-12-20T14:00:00 rendered=54 skipped=1 failed=0",
    "  SKIPPED terrain_height frames/wrfout_d01_2026-12-20_14_00_00: static field: does not change",
    "POINTS METEOGRAM\tmunich\tmeteogram_munich_20261220_12.png\tframes=7",
    "DOOR rendered=325 skipped=5 failed=0 out=products",
    "GRATICULE {'step_deg': 2.0, 'lines': 8, 'labels': 6}",
    "PRODUCTS window not requested: qpf_24h: the run's stored frames reach F006; this window needs 24 h",
    "history writer: the gpuwm_direct driver is not used on the MPAS route",
    "hex scalar donor: vertical requires 1, combined requires 2 (steps raised so far 5)",
    "hex scalar transport: Courant number past 1 at this step (sub-steps needed 2): scalars moved in 2 sub-steps of 10 s "
    "(steps so far 900, most needed 3)",
    "hex scalar transport: Courant number past 1 at this step (sub-steps needed 2): scalars moved in 2 sub-steps of 10 s "
    "(steps so far 1000, most needed 3)",
)
WANTED = (
    "woof hex: MPAS suite timestep 18 s (row: the timestep the mesh row was registered with)",
    "START SETTING the source's cloud not in the start: the start has no qi",
    "CORRECT MODE: named gaps (1): WARNING, these corrections are NOT applied in this run",
    "woof hex: fetching kernel-pack-cuda13.4.json (231 MB, once) from the release",
    "woof hex: DEFECT: no prebuilt kernel pack for this card",
    "DOOR rendered=320 skipped=5 failed=5 out=products",
    "PRODUCTS done maps=354 point_pictures=9 failed_views=none store=kept",
    "Traceback (most recent call last):",
    '  File "x.py", line 1, in <module>',
    "MemoryError: 3 GB",
    "hex scalar transport: sub-steps not taken on this layout (3 cells); one transport step per model step",
    "a line of a kind nobody listed",
)


def test_which_lines_the_screen_shows():
    assert [line for line in FLOOD if shown(line)] == []
    assert [line for line in WANTED if not shown(line)] == []


RUN = textwrap.dedent('''
    import json, subprocess, sys, time
    from pathlib import Path
    from woof.hex import run_screen
    from woof.hex.run_status import StatusWriter

    work = Path(sys.argv[1])
    lines = json.loads(Path(sys.argv[2]).read_text())
    status = StatusWriter(work, "regional", stages=("forecast", "products"))
    screen = run_screen.show(status, command="regional", work=work, hours=2, forecast=work / "forecast",
                             maps=work / "forecast" / "products")
    try:
        (work / "forecast").mkdir()
        status.stage("forecast")
        for hour in range(3):
            (work / "forecast" / f"history.2026-12-20_{12 + hour:02d}.00.00.nc").write_text("x")
            time.sleep(0.6)
        for line in lines:
            subprocess.run([sys.executable, "-c", "import sys; print(sys.argv[1])", line])
        print(json.dumps({"schema": "x", "rows": list(range(300000))}), flush=True)
        print(json.dumps({"a": {"b": 1}}, indent=2), flush=True)
        print("woof hex: " + "long " * 500, file=sys.stderr, flush=True)
        status.stage("products")
        (work / "forecast" / "products" / "case").mkdir(parents=True)
        (work / "forecast" / "products" / "case" / "index.html").write_text("x")
        status.done("ok")
    finally:
        screen.close()
    print("after")
''')


def _run(tmp_path, **env):
    import woof.hex

    (tmp_path / "run.py").write_text(RUN)
    (tmp_path / "lines.json").write_text(json.dumps([*FLOOD, *WANTED]))
    done = subprocess.run([sys.executable, str(tmp_path / "run.py"), str(tmp_path / "work"),
                           str(tmp_path / "lines.json")], capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, PYTHONPATH=str(Path(woof.hex.__file__).resolve().parent.parent.parent), **env))
    assert done.returncode == 0, done.stderr
    return done.stdout, tmp_path / "work" / "regional-output.log"


def test_a_run_shows_stages_hours_warnings_and_the_map_page(tmp_path):
    screen, log = _run(tmp_path)
    lines = screen.splitlines()
    # A cut line names the file that has the whole of it.
    assert len(screen) < 5000 and max(map(len, lines)) < LINE_CHARACTERS + 60 + len(str(log))
    order = ["[regional] forecast ...", "[regional] forecast hour 0 of 2", "[regional] forecast hour 1 of 2",
             "[regional] forecast hour 2 of 2", *WANTED, "[regional] products ...", "after"]
    assert [line for line in lines if line in order] == order
    assert any(line.startswith("[regional] forecast: done in ") for line in lines)
    # THE BREAKAGE THIS PREVENTS (0.8.0's first storm run): twenty lines a user reads as warnings, on every storm day.
    parts = [line for line in lines if "moved in up to" in line]
    assert len(parts) == 1 and "in up to 3 parts on 1,000 or more steps" in parts[0]
    assert any(line.startswith("[regional] done in ") and line.endswith("products/case/index.html") for line in lines)
    assert any(line.startswith("woof hex: long") and str(log) in line for line in lines)
    assert not [line for line in lines if line in FLOOD]
    whole = log.read_text()
    assert all(line in whole for line in (*FLOOD, *WANTED)) and '"rows": [0, 1, 2' in whole


def test_the_word_that_shows_everything(tmp_path):
    screen, log = _run(tmp_path, WOOF_HEX_SCREEN="full")
    assert all(line in screen for line in (*FLOOD, *WANTED)) and not log.exists()


def test_the_printed_receipt_names_a_long_list_by_its_length():
    from woof.hex.correct_mode import terminal_record

    record = {"stage_timings": [{"step": n} for n in range(1200)], "short": [1, 2]}
    assert terminal_record(record) == {"stage_timings": "1200 rows, in the receipt file", "short": [1, 2]}
    assert len(record["stage_timings"]) == 1200


@pytest.mark.parametrize("door", ["regional_door.py", "global_door.py", "country_door.py", "regional_ensemble.py"])
def test_the_running_commands_take_the_screen(door):
    import woof.hex

    text = (Path(woof.hex.__file__).resolve().parent / door).read_text(encoding="utf-8")
    assert "run_screen.show(status" in text and "screen.close()" in text


def test_an_ensemble_says_each_member_as_it_ends():
    """THE BREAKAGE THIS PREVENTS (four members at 3 km, 24 Dec 2026): the screen said nothing for 18 minutes."""
    from woof.hex.run_screen import Screen

    class Said(Screen):
        def __init__(self, members):
            super().__init__(None, command="regional", work=Path("w"), members=members)
            self.lines = []
            self._read = lambda: None

        def say(self, text):
            self.lines.append(text)

    done = {"stage": "products", "step": 2, "step_count": 4, "note": "mem002 products exited 0 in 29.0 s"}
    ensemble, plain = Said(True), Said(False)
    for screen in (ensemble, plain):
        screen._event("step", done)
        screen._event("step", {**done, "note": "5 of 9 bytes"})
        screen._event("step", {**done, "note": None})
    ensemble._event("step", {**done, "note": "mem003 products exited 1 in 2.0 s"})
    assert ensemble.lines == ["products: 2 of 4, mem002 products done in 29.0 s",
                              "products: 2 of 4, mem003 products exited 1 in 2.0 s"] and plain.lines == []
