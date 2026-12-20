"""Every map of a run started from WeatherNext 2 carries the credit its licences ask for.

The breakage: the WOOF-ArWen maps of the first WeatherNext 2 run (2026-12-18) said "source: WOOF 3.0.18" and nothing of
Google DeepMind or ECMWF, whose weights and start data are CC BY 4.0. The hex doors already credit their maps.
"""
from __future__ import annotations

import sys

import pytest

from woof import earth2_job, render, rustwx
from woof.earth2_run import model_table

CREDIT = "\u00a9 Google LLC, \u00a9 2026 ECMWF, CC BY 4.0, modified"


def test_the_label_is_unchanged_without_a_credit_and_ends_with_it_when_set(monkeypatch):
    monkeypatch.delenv(rustwx.SOURCE_CREDIT_ENV, raising=False)
    plain = render.default_source_label()
    assert plain == rustwx.product_source_label() and "\u00b7" not in plain
    monkeypatch.setenv(rustwx.SOURCE_CREDIT_ENV, f"  {CREDIT}\n")
    assert render.default_source_label() == rustwx.product_source_label() == f"{plain} \u00b7 {CREDIT}"
    monkeypatch.setattr(render, "_file_model_label", lambda path: "ArWen Global 0.4.0")
    assert render.source_label_for("tape.nc") == f"ArWen Global 0.4.0 \u00b7 {CREDIT}"
    monkeypatch.setenv(rustwx.SOURCE_CREDIT_ENV, "a | b")           # | divides the map's metadata row
    assert render.default_source_label() == f"{plain} \u00b7 a , b"


@pytest.mark.parametrize("model", ["weathernext2", "weathernext2-model2", "weathernext2-model3",
                                   "weathernext2-model4", "weathernext2-mini"])
def test_every_weathernext2_row_declares_its_credit(model):
    assert model_table()["models"][model]["map_credit"].format(year="2026") == CREDIT


@pytest.mark.parametrize("host, expected", [(None, CREDIT), ("the host's own line", "the host's own line")])
def test_the_jobs_commands_draw_with_the_rows_credit_unless_the_host_names_one(tmp_path, monkeypatch, host, expected):
    if host is None:
        monkeypatch.delenv(rustwx.SOURCE_CREDIT_ENV, raising=False)
    else:
        monkeypatch.setenv(rustwx.SOURCE_CREDIT_ENV, host)
    monkeypatch.setattr(earth2_job, "_gpu_sample", lambda pids: (None, None))
    receipt = {"stages": [], "map_credit": CREDIT, "wall_times_seconds": {}}
    # A letter per character: the child's own stdout encoding is the machine's.
    code = f"import os; print(ascii(os.environ.get({rustwx.SOURCE_CREDIT_ENV!r})))"
    earth2_job._command("render", [sys.executable, "-c", code], tmp_path, receipt)
    assert (tmp_path / "render.log").read_text(encoding="utf-8").strip() == ascii(expected)
    del receipt["map_credit"]
    if host is None:
        earth2_job._command("plain", [sys.executable, "-c", code], tmp_path, receipt)
        assert (tmp_path / "plain.log").read_text(encoding="utf-8").strip() == "None"
