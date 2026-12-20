"""A resumed run's history reads as one series, once per valid time.

A forecast resumed from a checkpoint into its own ``--outdir`` writes into
a fresh ``segment-NNN`` folder and leaves the killed attempt's frames where
they are (:func:`woof.stage_reuse.claim_run_output`).  An attempt killed
between checkpoints has already written frames past the checkpoint, and
the segment writes those valid times again.  Every reader that searches the
run root must see each valid time once, the later segment's copy from its
own first frame on, the earlier folder's copy before it.

The layout is the runners' own: ``<outdir>/wrfout/wrfout_dNN_...`` for the
first attempt and ``<outdir>/segment-NNN/wrfout/wrfout_dNN_...`` for each
resume.  None of these readers opens a frame, so the frames are stubs.
"""

from datetime import datetime, timedelta
from pathlib import Path

import pytest

START = datetime(2026, 12, 12, 0, 0, 0)
NAME = "wrfout_d{dom:02d}_%Y-%m-%d_%H_%M_%S"


def _frames(folder: Path, minutes, dom=1):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for minute in minutes:
        path = folder / (START + timedelta(minutes=minute)).strftime(
            NAME.format(dom=dom))
        path.write_bytes(b"stub")
        paths.append(path)
    return paths


def _killed_then_resumed(root: Path):
    """0, 15, 30 from the killed attempt; 30, 45, 60 from the resume
    (checkpoint at 20 minutes).  Returns the expected effective series."""

    first = _frames(root / "wrfout", (0, 15, 30))
    resumed = _frames(root / "segment-001" / "wrfout", (30, 45, 60))
    return first[:2] + resumed


def _minutes(paths):
    out = []
    for path in paths:
        stamp = datetime.strptime(Path(path).name[11:], "%Y-%m-%d_%H_%M_%S")
        out.append(int((stamp - START).total_seconds() // 60))
    return out


def test_shared_helper_returns_one_series_per_domain(tmp_path):
    from woof.stage_reuse import effective_history_frames

    expected = _killed_then_resumed(tmp_path)
    nest_first = _frames(tmp_path / "wrfout", (0, 30), dom=2)
    nest_resumed = _frames(tmp_path / "segment-001" / "wrfout", (30, 60), dom=2)
    series = effective_history_frames(tmp_path)
    assert sorted(series) == ["d01", "d02"]
    assert series["d01"] == expected
    assert series["d02"] == [nest_first[0]] + nest_resumed


def test_second_resume_supersedes_the_first_from_its_own_start(tmp_path):
    from woof.stage_reuse import effective_history_frames

    first = _frames(tmp_path / "wrfout", (0, 15, 30))
    second = _frames(tmp_path / "segment-001" / "wrfout", (30, 45, 60))
    third = _frames(tmp_path / "segment-002" / "wrfout", (60, 75))
    assert effective_history_frames(tmp_path)["d01"] == (
        first[:2] + second[:2] + third)


def test_render_layout_history_frames(tmp_path):
    from woof import render_layout

    expected = _killed_then_resumed(tmp_path)
    frames = render_layout.history_frames(tmp_path)
    assert [frame.path for frame in frames] == expected
    assert _minutes(frame.path for frame in frames) == [0, 15, 30, 45, 60]


def test_render_difference_run_frames(tmp_path):
    from woof.render_difference import run_frames

    expected = _killed_then_resumed(tmp_path)
    assert run_frames(tmp_path) == expected


def test_verification_visuals_discover_histories(tmp_path):
    from woof.verification_visuals import discover_histories

    expected = _killed_then_resumed(tmp_path)
    rows = discover_histories(tmp_path)
    paths = [row["arms"][0]["path"] for row in rows]
    assert paths == [str(path.resolve()) for path in expected]
    assert len({(row["domain"], row["valid_time"]) for row in rows}) == 5


def test_enprod_member_candidates(tmp_path):
    from woof.da.enprod import _wrfout_candidates

    expected = _killed_then_resumed(tmp_path)
    assert _wrfout_candidates(tmp_path) == expected


def test_runplan_chain_summary_counts_each_frame_once(tmp_path):
    from woof.runplan import _chain_summary

    _killed_then_resumed(tmp_path / "run")
    assert _chain_summary(tmp_path)["wrfout_count"] == 5


def test_downscale_parent_run_folder(tmp_path):
    from woof.downscale import _discover_parent_series

    expected = _killed_then_resumed(tmp_path)
    series = _discover_parent_series([tmp_path], None)
    assert series == expected
    assert _minutes(series) == [0, 15, 30, 45, 60]


def test_downscale_history_folder_unchanged(tmp_path):
    """A plain history folder is still read exactly as before."""

    from woof.downscale import _discover_parent_series

    frames = _frames(tmp_path / "wrfout", (0, 15, 30))
    assert _discover_parent_series([tmp_path / "wrfout"], None) == frames


def test_soundings_inventory(tmp_path):
    from woof.soundings import inventory

    expected = _killed_then_resumed(tmp_path)
    rows = inventory(tmp_path)
    assert sorted(row["path"] for row in rows) == sorted(
        str(path.resolve()) for path in expected)
