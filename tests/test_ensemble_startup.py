"""Ensemble start-up: member kernels warm during the preparation, the pack checked up front, the runner's start split.

A storm-scale ensemble, 10 Dec 2026 (518 x 380 x 49 at 3 km, gpuwm 3.0.14 roster door): no kernel pre-warm ran in the
ensemble door (no ``prep.kernel_prewarm`` in a8phys's or r13's timeline.jsonl) and step 1 compiled 26.4 s and 18.2 s;
the engine venv's CuPy/NVRTC pair had no prebuilt pack, which one warning at the first kernel load said; and the
44.5 s from the site ensemble's preparation to its first step could not be split from its timeline.
"""
import argparse
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ---- the ensemble door warms every distinct member configuration -------------------------------------------------

def _warm(tmp_path, monkeypatch, *, script="import sys; sys.exit(0)", wait_s=30.0):
    from woof.ensemble import kernel_warm
    monkeypatch.setattr(kernel_warm, "_disabled_reason", lambda **_: None)
    monkeypatch.setenv("WOOF_TIME_LEDGER", str(tmp_path / "timeline.jsonl"))
    return kernel_warm.EnsembleKernelWarm(tmp_path, wait_s=wait_s, command=[sys.executable, "-c", script])


def test_one_child_per_distinct_member_configuration_in_member_order(tmp_path, monkeypatch):
    from woof import kernel_prewarm
    monkeypatch.setattr(kernel_prewarm, "plan_tag", lambda experiment: experiment.tag)
    warm = _warm(tmp_path, monkeypatch,
                 script="import sys, pathlib; pathlib.Path(sys.argv[1] + '.warmed').write_text('x')")
    configs = []
    for member, tag in enumerate(("thompson-ysu", "thompson-myj", "thompson-ysu", "morrison-ysu")):
        config = tmp_path / f"member-{member}.toml"
        config.write_text("")
        configs.append(config)
        warm.offer(member, config, SimpleNamespace(tag=tag))
    receipt = warm.start().join()
    rows = receipt["configurations"]
    assert [row["members"] for row in rows] == [[0, 2], [1], [3]]
    assert [row["status"] for row in rows] == ["finished"] * 3
    assert sorted(p.name for p in tmp_path.glob("*.warmed")) == ["member-0.toml.warmed", "member-1.toml.warmed",
                                                                  "member-3.toml.warmed"]
    marks = [e["attrs"]["status"] for e in _events(tmp_path / "timeline.jsonl") if e["stage"] == "prep.kernel_prewarm"]
    assert marks == ["started", "finished"] * 3


@pytest.mark.parametrize("given,child", [(None, "0"), ("1", "1")])
def test_a_child_takes_no_decision_about_arwen_plus_for_the_ensemble(tmp_path, monkeypatch, given, child):
    """Whether members take WOOF-ArWen+ is one decision for them all, made when their inputs exist; a child that took it from
    one member's configuration would compile texts that members sharing packed launches never load."""
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    if given is not None:
        monkeypatch.setenv("ARWEN_PLUS", given)
    warm = _warm(tmp_path, monkeypatch, script="import os, sys, pathlib; "
                 "pathlib.Path(sys.argv[1] + '.word').write_text(os.environ['ARWEN_PLUS'])")
    warm.offer(0, tmp_path / "m.toml", SimpleNamespace(domains=()))
    warm.start().join()
    assert (tmp_path / "m.toml.word").read_text() == child


def test_a_late_child_never_holds_the_forecast(tmp_path, monkeypatch):
    from woof import kernel_prewarm
    monkeypatch.setattr(kernel_prewarm, "plan_tag", lambda experiment: experiment.tag)
    warm = _warm(tmp_path, monkeypatch, script="import time; time.sleep(60)", wait_s=0.5)
    for member, tag in enumerate(("a", "b")):
        warm.offer(member, tmp_path / f"m{member}.toml", SimpleNamespace(tag=tag))
    import time
    began = time.monotonic()
    receipt = warm.start().join()
    assert time.monotonic() - began < 20
    assert [row["status"] for row in receipt["configurations"]] == ["stopped", "not started"]


def test_off_switch_starts_nothing(tmp_path, monkeypatch):
    from woof.ensemble import kernel_warm
    monkeypatch.setenv("WOOF_KERNEL_PREWARM", "0")
    monkeypatch.setenv("WOOF_TIME_LEDGER", str(tmp_path / "timeline.jsonl"))
    warm = kernel_warm.EnsembleKernelWarm(tmp_path, wait_s=1, command=[sys.executable, "-c", "raise SystemExit(9)"])
    warm.offer(0, tmp_path / "m.toml", SimpleNamespace(domains=()))
    receipt = warm.start().join()
    assert receipt["reason"] == "WOOF_KERNEL_PREWARM is off"
    assert receipt["configurations"][0]["status"] == "not started"


def test_the_ensemble_door_offers_its_members_and_joins_before_the_runner():
    from woof.ensemble import recipe_door
    source = inspect.getsource(recipe_door.run_recipe_ensemble)
    offer = source.index("kernel_warm.offer(member.index, member_config, member_experiment)")
    start = source.index("kernel_warm.start()")
    # The start-first door joins the pre-warm right before it opens the runner (once member 0 is prepared).
    join = source.index("prewarm = kernel_warm.join()")
    runner = source.index("code = runner.main(")
    assert offer < start < join < runner


# ---- the prebuilt pack, answered before any kernel loads ---------------------------------------------------------

DEMO_BOX = {"cupy": "14.2.0", "nvrtc": [13, 2], "cupy_package": "cupy-cuda12x==14.2.0",
            "nvrtc_package": "nvidia-cuda-nvrtc==13.2.51", "nvrtc_library_sha256": "0" * 64,
            "cache_key": "warm-test", "use_ptx": False, "use_pch": False, "debug": "0"}


def test_the_demo_box_pair_is_reported_mismatched_with_its_remedy():
    from woof.kernel_aot import pack_status
    status = pack_status(DEMO_BOX)
    assert status["status"] == "mismatched"
    assert "cupy-cuda12x==14.2.0" in status["reason"]
    # 3.0.18: the NVRTC 13.2.51 family pack this remedy was once read from is gone (no extra resolves 13.2.51); the
    # remedy is the extra of the box's NVRTC major, its cupy-cuda12x leaving first
    assert status["remedy"] == "pip uninstall cupy-cuda12x && pip install 'recast-woof[gpu-cu13]'"


def test_the_family_pack_matches_its_own_build_identity():
    from woof.kernel_aot import DEFAULT_PACK, pack_status
    from woof.kernel_pack import compiler_of
    family = DEFAULT_PACK.with_name("kernel-pack-cuda13.json")
    built = compiler_of(family)
    if built is None:
        pytest.skip("no CUDA 13 family pack in this install")
    status = pack_status(built)
    assert status["status"] == "matched"
    assert {"pack": "family", "path": str(family)} in status["served_by"]


def test_check_command_exits_3_only_when_required(monkeypatch, capsys):
    from woof import kernel_aot
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: dict(DEMO_BOX))
    monkeypatch.delenv(kernel_aot.REQUIRED_ENV, raising=False)
    assert kernel_aot.main(["check"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "mismatched"
    assert kernel_aot.main(["check", "--require"]) == 3
    monkeypatch.setenv(kernel_aot.REQUIRED_ENV, "1")
    assert kernel_aot.main(["check"]) == 3


def test_go_refuses_before_any_fetch_when_the_box_requires_a_pack(monkeypatch, tmp_path):
    from woof import go_cli, kernel_aot
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: dict(DEMO_BOX))
    monkeypatch.setenv(kernel_aot.REQUIRED_ENV, "1")
    monkeypatch.setattr(go_cli, "_go_config_main", lambda *a, **k: pytest.fail("reached the launch"))
    parser = argparse.ArgumentParser()
    go_cli._add_go_arguments(parser)
    with pytest.raises(go_cli.GoRefusal, match="compiles at first use|compile at first use|first step"):
        go_cli.go_main(parser.parse_args([str(tmp_path / "area.toml")]))


def test_go_is_untouched_without_the_requirement(monkeypatch, tmp_path):
    from woof import go_cli, kernel_aot
    monkeypatch.setattr(kernel_aot, "compiler_identity", lambda: dict(DEMO_BOX))
    monkeypatch.delenv(kernel_aot.REQUIRED_ENV, raising=False)
    monkeypatch.setattr(go_cli, "_go_config_main", lambda *a, **k: 0)
    parser = argparse.ArgumentParser()
    go_cli._add_go_arguments(parser)
    assert go_cli.go_main(parser.parse_args([str(tmp_path / "area.toml")])) == 0


# ---- the runner's start, split in the timeline -------------------------------------------------------------------

def test_progress_phases_become_timeline_spans(tmp_path, monkeypatch):
    monkeypatch.delenv("WOOF_TIME_LEDGER", raising=False)  # a run started in this process names its own file there
    from woof.stage_timing import ForecastLedger
    from woof.timeline.ledger import Ledger
    ledger = Ledger(tmp_path / "timeline.jsonl")
    watch = ForecastLedger(ledger, tmp_path)
    watch.record({"event": "phase", "name": "preflight_verify", "wall_seconds": 5.93,
                  "emitted_unix_ms": 1796945638256})
    watch.record({"event": "phase", "name": "restore_prepared_cache", "wall_seconds": 6.06,
                  "emitted_unix_ms": 1796945644858})
    spans = [(e["stage"], e["phase"]) for e in _events(tmp_path / "timeline.jsonl")]
    assert spans == [("boot.forecast.preflight_verify", "begin"), ("boot.forecast.preflight_verify", "end"),
                     ("boot.forecast.restore_prepared_cache", "begin"), ("boot.forecast.restore_prepared_cache", "end")]
    first = _events(tmp_path / "timeline.jsonl")
    assert abs((first[1]["t_mono"] - first[0]["t_mono"]) - 5.93) < 1e-6


def test_the_runner_and_the_door_clock_their_start():
    from woof import prepared_single_domain_forecast as runner
    from woof.ensemble import recipe_door
    main = inspect.getsource(runner.main)
    assert main.index('_clock("boot.forecast.runner_checks", "begin")') < main.index(
        '_clock("boot.forecast.kernel_cache_census", "end")') < main.index("preflight_prepared_forecast(")
    door = inspect.getsource(recipe_door.run_recipe_ensemble)
    assert door.index('_clocked("boot.forecast.runner_import")') < door.index(
        '_clock("boot.forecast.session_open", "end")') < door.index("code = runner.main(")
