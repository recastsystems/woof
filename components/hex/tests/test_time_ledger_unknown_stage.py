"""0.7.6 walk: fast mode printed 'time ledger: cannot append ... unknown C1 stage' for forecast.graph_fallback."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("woof.timeline.taxonomy")


def test_a_stage_the_engine_taxonomy_rejects_is_left_out_without_an_error_line(tmp_path, monkeypatch, capsys):
    from woof.timeline.taxonomy import valid_stage
    from woof.hex import time_ledger

    if valid_stage("forecast.graph_fallback"):
        pytest.skip("this engine's taxonomy takes forecast.graph_fallback")
    ledger = tmp_path / "timeline.jsonl"
    monkeypatch.setenv("WOOF_TIME_LEDGER", str(ledger))
    with time_ledger.member("run-1", card=0, root=tmp_path):
        time_ledger.emit("forecast.graph_fallback", attrs={"reason": "physics_stage_callback"})
        time_ledger.emit("forecast.first_step", "mark")
    time_ledger.flush()
    assert "cannot append" not in capsys.readouterr().err
    stages = [json.loads(line)["stage"] for line in ledger.read_text().splitlines() if line.strip()]
    assert stages == ["forecast.first_step"]
