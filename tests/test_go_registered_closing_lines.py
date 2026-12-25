"""A registered-route `woof go` (NAM 218, HRRR, staged) ends with the lines the GFS route prints.

THE BREAKAGE (3.0.11 fresh-install walk, 5 Dec 2026): `woof go nam.toml` on the
NAM 218 route ended with "go: complete. Output: ..." and no `forecast validity`,
`time to first plot` or `launch to done` line, which the GFS route has printed
since 2.x; a user comparing runs had to dig them out of events.jsonl.
"""

from __future__ import annotations

import pytest

from woof import LAUNCH_UNIX_MS, go_cli, runplan
from woof.cli import main


def test_the_closing_lines_read_the_completed_event_and_the_launch_instant():
    before, after = go_cli.registered_closing_lines(
        {"summary": {"status": "PASS"}},
        first_plot_unix_ms=LAUNCH_UNIX_MS + 31_400,
        done_unix_ms=LAUNCH_UNIX_MS + 50_900, events_path="run/events.jsonl")
    assert before == ["go: forecast validity PASS"]
    assert after == ["go: time to first plot 0m 31s (first-products event)",
                     "go: launch to done 0m 50s; per-stage timings in run/events.jsonl"]


def test_a_run_with_no_pictures_still_says_launch_to_done():
    before, after = go_cli.registered_closing_lines(
        {"summary": {}}, first_plot_unix_ms=None,
        done_unix_ms=LAUNCH_UNIX_MS + 125_000, events_path="e.jsonl")
    assert before == []
    assert after == ["go: launch to done 2m 05s; per-stage timings in e.jsonl"]


@pytest.mark.parametrize("where", ["www", "chain/www"])  # the HRRR chain keeps its page in chain/
def test_a_nam218_go_prints_them(tmp_path, monkeypatch, capsys, where):
    """The NAM 218 route, end to end through `woof go`, with the plan executor standing in."""

    config = tmp_path / "nam.toml"
    assert main(["domain", "--point", "39.0,-98.0", "--ladder", "12", "--source", "nam218",
                 "--cycle", "2016-05-01T12", "--hours", "6", "--card", "24gb",
                 "--point-extent-km", "2000", "--out", str(config)]) == 0
    from test_go_chain import _staged_geog_tree

    geog = _staged_geog_tree(tmp_path / "geog")
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)
    monkeypatch.setattr(go_cli.capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "memory_gate", lambda plan, **kw: {
        "verdict": "fits", "refuse": False, "warn": False, "free_bytes": 30 * 1024 ** 3})
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)

    def execute(plan, *, events):
        events.emit("first_products_ready", domain=1)
        page = events.path.parent / where / "index.html"
        page.parent.mkdir(parents=True)
        page.write_text("maps", encoding="utf-8")
        events.emit("completed", dry_run=False, summary={"status": "PASS"})
        return 0

    monkeypatch.setattr(runplan, "execute_plan", execute)
    capsys.readouterr()
    rc = main(["go", str(config), "--outdir", str(tmp_path / "run"),
               "--geog-root", str(geog), "--no-memory-gate"])
    out = capsys.readouterr().out
    assert rc == 0, out
    lines = [line for line in out.splitlines() if line.startswith("go: ")]
    assert "go: nam218, 1 domain(s); fetch -> prepare -> forecast -> render" in lines
    # The page that shows the maps is named last.
    assert lines[-1].startswith("go: open this page in a browser to see the maps: ")
    assert lines[-1].endswith("index.html")
    tail = lines[-5:-1]
    assert tail[0] == "go: forecast validity PASS"
    assert tail[1].startswith("go: complete. Output: ")
    assert tail[2].startswith("go: time to first plot ") and tail[2].endswith("(first-products event)")
    assert tail[3].startswith("go: launch to done ") and "events.jsonl" in tail[3]
