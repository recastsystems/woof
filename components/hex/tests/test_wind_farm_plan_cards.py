"""Row 735 of the 20 Dec 2026 list: turbines on a run over two or more cards stopped only once the forecast started,
after the downloads and the mesh. Every plan refuses them with the card count, as it refuses a region and a boundary
layer without MYNN."""
from __future__ import annotations

from pathlib import Path

import pytest

from woof.hex import card_choice, card_fit, mesh_plan_door
from woof.hex.cli import main
from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal
from woof.hex.wind_farm import plan_refusal

FLAGS = ["--physics-suite", "convection_permitting", "--wind-farms", "uswtdb"]


def _no_native_library(monkeypatch):
    from woof.hex.mpasphys import resources_build

    def refuse(*_a, **_k):
        raise resources_build.PhysicsResourceError("not installed")

    monkeypatch.setattr(resources_build, "resolve_resource", refuse)
    monkeypatch.delenv("MPAS_NATIVE_LIBRARY", raising=False)


def test_one_card_runs_turbines_and_two_are_refused_by_the_plan(monkeypatch):
    _no_native_library(monkeypatch)
    assert forecast_args_slot_refusal(FLAGS) is None
    assert forecast_args_slot_refusal(FLAGS, cards=1) is None
    said = forecast_args_slot_refusal(FLAGS, cards=2)
    assert said is not None and "run on one card" in said and "2 cards" in said
    # the cards the flags name are counted too
    assert "run on one card" in forecast_args_slot_refusal([*FLAGS, "--samehost-devices", "0,1,2"])
    assert forecast_args_slot_refusal([*FLAGS, "--devices", "1"]) is None


def test_the_check_names_no_card_count_without_turbines():
    from types import SimpleNamespace
    assert plan_refusal(SimpleNamespace(wind_farms=None), "bl_ysu", cards=4) is None


def test_a_zoom_globe_on_two_cards_with_turbines_stops_before_the_mesh(monkeypatch, tmp_path, capsys):
    _no_native_library(monkeypatch)
    from woof.hex import engines
    from woof.hex.swath import sizing
    monkeypatch.setattr(engines, "resolve", lambda *a, **k: Path("/engine"))
    monkeypatch.setattr(card_fit, "run_stage", lambda *a, **k: pytest.fail("must not start"))
    monkeypatch.setattr(sizing, "dry_run", lambda spec, **k: {"predicted_cells": 77_000})
    monkeypatch.setattr(mesh_plan_door, "automatic_source",
                        lambda *a, **k: {"source": "gfs", "why": "test", "blend": False, "core": None})
    monkeypatch.setattr(card_choice, "visible_memory", lambda: {})
    assert main(["zoom", "--point", "35.5,-97.5", "--work-dir", str(tmp_path / "z"), "--card", "32gb", "--cards", "2",
                 "--forecast-arg=--physics-suite=convection_permitting", "--forecast-arg=--wind-farms=uswtdb"]) != 0
    said = capsys.readouterr().err
    assert "run on one card" in said and "2 cards" in said and "Nothing was built or downloaded" in said
    assert not (tmp_path / "z").exists()
