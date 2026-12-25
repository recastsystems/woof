"""Maps more often than hourly: a frame between two hours closes no windowed map, and that is no failure."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import products_door, render_door

REASON = "windows close at whole forecast hours, and this frame is at +000:15 (between F000 and F001)"
NOTHING = "error: batch render incomplete: rendered=0 skipped=2 failed=0"


def _renderer(monkeypatch, stdout, stderr, returncode=1):
    monkeypatch.setattr(render_door, "_run_renderer",
                        lambda command, **options: SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode))


def _frame(tmp_path, products="qpf_1h,uh_2to5km_1h_max"):
    return render_door.render_frame(Path("rw_wrfbatch"), tmp_path / "wrfout_d01", scratch=tmp_path, index=0,
                                    products=products, frames="1", width=1400, height=1000, heavy=False, env={})


def test_a_frame_with_no_window_to_close_is_no_failed_map(tmp_path, monkeypatch):
    _renderer(monkeypatch, f"SKIPPED qpf_1h {REASON}\nSKIPPED uh_2to5km_1h_max {REASON}\n", NOTHING + "\n")
    rendered, skipped, failed, _command = _frame(tmp_path)
    assert rendered == [] and failed == []
    assert [item["product"] for item in skipped] == ["qpf_1h", "uh_2to5km_1h_max"]


@pytest.mark.parametrize("stdout, stderr, returncode", [
    (f"SKIPPED qpf_1h {REASON}\n", NOTHING, 1),                                     # one map without a word
    (f"SKIPPED qpf_1h {REASON}\nSKIPPED uh_2to5km_1h_max {REASON}\n", "error: the store is unreadable", 1),
    (f"SKIPPED qpf_1h {REASON}\nSKIPPED uh_2to5km_1h_max {REASON}\n", NOTHING.replace("failed=0", "failed=1"), 1),
    (f"SKIPPED qpf_1h {REASON}\nSKIPPED uh_2to5km_1h_max {REASON}\n", NOTHING, -9),   # killed
    ("", "", 1),
])
def test_every_other_exit_is_still_a_failure(tmp_path, monkeypatch, stdout, stderr, returncode):
    _renderer(monkeypatch, stdout, stderr, returncode)
    assert len(_frame(tmp_path)[2]) == 1


def test_a_windowed_map_is_due_at_whole_hours_and_a_frames_own_map_always():
    assert [render_door.window_is_due(lead, 1) for lead in (0, 900, 3600, 4500, 7200)] == [False, False, True, False, True]
    assert [render_door.window_is_due(lead, 3) for lead in (3600, 10800, 11700)] == [False, True, False]
    assert all(render_door.window_is_due(lead, 0) for lead in (0, 900, 3600, 4500))


def test_which_frames_close_an_hour():
    frame = lambda name: products_door.closes_an_hour(Path(name), "2026-12-19_12:00:00")
    assert frame("history.2026-12-19_13.00.00.nc") and frame("history.2026-12-19_12.00.00.nc")
    assert not any(frame(f"history.2026-12-19_12.{minute}.00.nc") for minute in (15, 30, 45))
    assert frame("frame-with-no-time.nc")
