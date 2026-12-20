"""Launch declarations must survive planning and worker handoff."""
from dataclasses import replace
import json
import os
import sys
from types import SimpleNamespace

import pytest

from woof.core import streaming
from tilestream import autoplan
from tilestream.test_ledger_gate import _exp

GIB = 1024 ** 3


@pytest.mark.parametrize("command", ["run", "go"])
@pytest.mark.parametrize("flag,value", [("--card", "16gb"), ("--vram-gib", "16")])
def test_launch_budget_reaches_the_forecast(command, flag, value, monkeypatch):
    from woof.cli import build_parser
    from woof.tile_budget_scope import TILE_BUDGET_ENV, tile_budget_scope
    from woof.domain_wizard import resolve_sizing_budget

    monkeypatch.delenv(TILE_BUDGET_ENV, raising=False)
    args = build_parser().parse_args([command, "forecast.toml", flag, value])
    cap = resolve_sizing_budget(None, 16).free_bytes
    machine = autoplan.Machine(44 * GIB, 256 * GIB)
    with tile_budget_scope(args):
        assert os.environ[TILE_BUDGET_ENV] == str(cap)
        exp = _exp(704, "auto")
        assert exp.tiles.vram_budget_bytes == cap
        decision = streaming.cold_single_domain_decision(exp, machine=machine)
        assert decision.stream and decision.budget_bytes <= cap
        assert decision.detail["resident_admission"]["budget_bytes"] == cap
        assert _exp(704, "on", vram_budget_bytes=12 * GIB).tiles.vram_budget_bytes == 12 * GIB
        assert _exp(704, "off").tiles.vram_budget_bytes is None
    assert TILE_BUDGET_ENV not in os.environ


def test_live_memory_can_only_reduce_a_declared_limit():
    machine = autoplan.Machine(8 * GIB, 256 * GIB)
    exp = _exp(704, "auto", vram_budget_bytes=40 * GIB)
    decision = streaming.cold_single_domain_decision(exp, machine=machine)
    assert decision.stream and decision.budget_bytes <= machine.vram_bytes


@pytest.mark.parametrize("cap", [0, -1, True, 0.5, "16gb"])
def test_bytes_are_positive_integers(cap):
    with pytest.raises(ValueError, match="vram_budget_bytes"):
        streaming.StreamingOptions.from_mapping({"mode": "on", "vram_budget_bytes": cap})


def test_pinned_tree_spends_the_budget_once():
    exp = _exp(704, "on", tile_nx=352, tile_ny=352, nbuffers=2, vram_budget_bytes=GIB)
    node = SimpleNamespace(cfg=exp.root, parent=None)
    with pytest.raises(streaming.StreamingRefused, match="bytes"):
        streaming.decide_tree([node], exp.tiles, machine=autoplan.Machine(44 * GIB, 256 * GIB))


def test_domain_override_keeps_the_card_limit():
    options = streaming.StreamingOptions(mode="auto", vram_budget_bytes=12 * GIB)
    domain = SimpleNamespace(tiles=streaming.StreamingOptions(mode="on"))
    selected = streaming.options_for_domain(domain, options)
    assert selected.mode == "on" and selected.vram_budget_bytes == 12 * GIB


@pytest.mark.parametrize("recorded", [False, True])
def test_override_keeps_the_launch_budget(tmp_path, recorded):
    from woof import go_cli, runplan
    plan = SimpleNamespace(run_options={"forecast_tiles": "auto"})
    bundle = {"document": tmp_path / "bundle.json", "layout": "single"}
    options = streaming.StreamingOptions(mode="on", tile_nx=200, tile_ny=160,
                                         vram_budget_bytes=12 * GIB)
    if recorded:
        (tmp_path / go_cli.LAUNCH_TILES_NAME).write_text(json.dumps({"tiles": options.to_mapping()}))
    exp = SimpleNamespace(tiles=streaming.OFF if recorded else options)
    selected = runplan._prepared_launch_tiles(plan, exp, bundle)
    assert selected.mode == "auto" and selected.tile_nx is None
    assert selected.vram_budget_bytes == 12 * GIB


def test_pool_bounds_cached_blocks_and_restores_the_callers_limit(monkeypatch):
    limits = [0]
    pool = SimpleNamespace(get_limit=lambda: limits[-1],
                           set_limit=lambda size: limits.append(size))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(get_default_memory_pool=lambda: pool))
    options = streaming.StreamingOptions(mode="on", vram_budget_bytes=16 * GIB)
    decision = streaming.StreamingDecision(True, "stream")
    with pytest.raises(ArithmeticError), streaming.tile_pool_scope():
        streaming.limit_tile_pool(options, replace(decision, stream=False))
        assert limits == [0]
        streaming.limit_tile_pool(options, decision)
        assert 0 < limits[-1] < options.vram_budget_bytes
        streaming.limit_tile_pool(replace(options, vram_budget_bytes=32 * GIB), decision)
        assert len(limits) == 2
        raise ArithmeticError
    assert len(limits) == 3 and limits[-1] == 0


def test_prepared_initialization_cannot_borrow_space_above_the_budget():
    from woof import prepared_single_domain_forecast as forecast

    request = dict(decision=streaming.StreamingDecision(True, "stream"),
                   reader=SimpleNamespace(arrays={"state/u": {"nbytes": 11 * GIB}}),
                   device_memory=(44 * GIB, 45 * GIB))
    assert forecast._choose_stream_init_road("auto", **request)[0] == "resident"
    request["tile_budget_bytes"] = 12 * GIB
    road, receipt = forecast._choose_stream_init_road("auto", **request)
    assert road == "store" and receipt["device_free_bytes"] == 12 * GIB
    with pytest.raises(ValueError, match=f"{12 * GIB:,} bytes"):
        forecast._choose_stream_init_road("resident", **request)


def test_requested_tiling_is_checked_before_a_prepared_launch():
    from woof.core.resident_admission import memory_gate_override

    exp = _exp(704, "on", tile_nx=352, tile_ny=352, nbuffers=2, vram_budget_bytes=GIB)
    with memory_gate_override(True), pytest.raises(autoplan.CannotPlan, match="vram_budget_bytes"):
        streaming.cold_single_domain_decision(exp, machine=autoplan.Machine(44 * GIB, 256 * GIB))


@pytest.mark.parametrize("gib,refused", [(2, True), (16, False)])
def test_go_review_prices_the_target_without_a_live_device(monkeypatch, gib, refused):
    from pathlib import Path
    from woof import go_cli
    from woof.core import preflight

    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda: None)
    monkeypatch.setattr(preflight, "device_memory_probe_reason", lambda: "offline")
    config = Path(__file__).resolve().parents[1] / "configs" / "hrrr_prs_3km_demo.toml"
    exp = preflight._load_experiment_any(config)
    options = streaming.StreamingOptions(mode="on", vram_budget_bytes=gib * GIB)
    gate = go_cli.memory_gate({"config": config}, experiment=replace(exp, tiles=options))
    assert gate["refuse"] is refused
    assert gate["budget_bytes"] == gib * GIB
    if refused:
        message = go_cli.memory_refusal_text(gate)
        assert f"{gib * GIB:,} bytes" in message and "--no-memory-gate" not in message
    else:
        assert gate["phases"].streamed_forecast
