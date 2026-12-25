"""A run that asked for maps and drew none does not end as a success with nothing drawn.

THE BREAKAGE THIS PREVENTS (21 Dec 2026, four-card machine, jobs 2664 and 2697): the renderer refused its contract check,
`woof go` printed one warning line and exited 0, and lane jobs counted map fixes as proven with no map drawn. The
forecast stays complete and kept; the exit status is 69 (woof.products_missing.MAPS_NOT_DRAWN_EXIT), and nothing in
woof that repeats failed forecasts repeats this one.
"""
from __future__ import annotations

import json
from pathlib import Path

from woof import go_cli, products_missing


def test_maps_missing_is_69_and_soundings_alone_is_0():
    maps = products_missing.missing_row("maps (refc,t2m)", "the renderer refused", "woof render X")
    plain = products_missing.missing_row("maps", "the renderer drew no picture", None)
    sounding = products_missing.missing_row("soundings", "it does not load", "woof soundings Y")
    assert products_missing.MAPS_NOT_DRAWN_EXIT == 69
    assert products_missing.exit_code([]) == 0
    assert products_missing.exit_code([sounding]) == 0
    assert products_missing.exit_code([maps]) == 69
    assert products_missing.exit_code([plain, sounding]) == 69
    assert products_missing.exit_sentence("go", 0) is None
    assert "maps it asked for were not drawn" in products_missing.exit_sentence("go", 69)


def test_the_suite_completes_such_a_row_and_does_not_run_it_again():
    from woof.nwpsuite.recovery import next_action

    action = next_action({"id": "r", "sources": ["gfs"]}, {"exit_code": 69}, {}, now=0, cutoff=10)
    assert action == {"action": "complete", "reason": "products_not_drawn"}
    kinds = json.loads((Path(products_missing.__file__).parent / "data/nwpsuite/door-kinds.v1.json").read_text())
    assert kinds["regional"]["exit_classes"]["69"] == "products_not_drawn"
    assert kinds["command"]["exit_classes"]["69"] == "products_not_drawn"


def test_a_supervised_worker_whose_maps_are_missing_is_not_called_a_failed_worker(capsys):
    from woof.wrfinput_forecast import worker_exit_status

    assert worker_exit_status(69) == 69
    assert capsys.readouterr().err == ""


def test_run_wrfinput_whose_renderer_refused_exits_69_with_the_record(tmp_path, monkeypatch, capsys):
    from woof.wrfinput_forecast import door_products_exit, door_render_plan

    why = "the renderer at /x/rw_wrfbatch failed its contract check: launches, but --abi does not match"
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: why)
    (tmp_path / "wrfout").mkdir()
    (tmp_path / "wrfout" / "wrfout_d01_2024-05-25_18_00_00").write_bytes(b"")
    plan = door_render_plan(tmp_path, render_products="refc,t2m", can_draw=False)
    drawn = go_cli._render_stage(plan, explain=False, door="woof run")
    assert drawn is False
    assert door_products_exit(plan, drawn=drawn, door="woof run") == 69
    row, = products_missing.read(tmp_path)
    assert row["products"] == "maps (refc,t2m)" and "--abi does not match" in row["why"]
    err = capsys.readouterr().err
    assert "not drawn: maps (refc,t2m)" in err and "woof run: exit 69" in err


def test_no_products_asked_is_still_0(tmp_path, monkeypatch):
    from woof.wrfinput_forecast import door_products_exit, door_render_plan

    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: "not usable")
    plan = door_render_plan(tmp_path, render_products="none", can_draw=False)
    assert door_products_exit(plan, drawn=False, door="woof run") == 0
    assert products_missing.read(tmp_path) == []
