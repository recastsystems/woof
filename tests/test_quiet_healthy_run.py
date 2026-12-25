"""A healthy run prints a warning only where the reader has something to do."""

from types import SimpleNamespace

from woof import go_cli

GIB = 1024 ** 3


def _gate(*, peak, free, budget, warn, refuse=False):
    return {"refuse": refuse, "warn": warn, "free_bytes": free * GIB, "budget_bytes": budget * GIB,
            "phases": SimpleNamespace(peak_envelope_bytes=int(peak * GIB))}


def test_a_run_with_room_to_spare_is_not_warned_about_memory():
    assert go_cli.short_memory_words(_gate(peak=14.0, free=24.0, budget=23.1, warn=False), "c.toml") is None


def test_a_tight_run_is_warned_with_its_numbers():
    words = go_cli.short_memory_words(_gate(peak=23.5, free=24.0, budget=23.1, warn=True), "c.toml")
    assert "23.50 GiB of the 24.00 GiB" in words and "23.10 GiB" in words
    assert "unmeasured" not in words and "Close other programs" in words


def test_an_unmeasured_preparation_alone_is_no_shortage(tmp_path, monkeypatch):
    """The gate names the unmeasured part in its verdict and warns of nothing."""

    from woof.core import preflight
    from tests.test_go_native_launch import emit

    config = emit(tmp_path)
    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda: {
        "free_bytes": 95 * GIB, "total_bytes": 96 * GIB, "profile": None})
    gate = go_cli.memory_gate({"config": config, "source": "icon-eu"})
    assert not gate["phases"].ingest_priced and "NOT PRICED" in gate["verdict"]
    assert not gate["refuse"] and not gate["warn"], gate["verdict"]
    assert go_cli.short_memory_words(gate, config) is None


def test_clouds_missing_at_an_edge_are_told_to_the_log_not_warned(capsys):
    from woof.command_output import AdvisoryLines
    from woof.ingest import lateral_bc

    interval = SimpleNamespace(start_seconds=0.0, end_seconds=3600.0)
    lateral_bc.reset_hydrometeor_ring_ledger()
    lateral_bc._record_ring_interval(
        interval, {("qc", "west"): (0.0, 4.0), ("qr", "west"): (0.1, 4.0), "qc": (3.0, 9.0)})
    said = capsys.readouterr().err
    assert "west edge: cloud water, rain" in said and "qc/west" not in said
    assert AdvisoryLines().shown(said.splitlines()[0]) is None      # stays in the log
    lateral_bc.reset_hydrometeor_ring_ledger()


def test_a_clock_that_runs_as_configured_is_not_a_warning(capsys):
    from dataclasses import replace

    from woof.command_output import AdvisoryLines
    from woof.terrain_clock import adapt_experiment_clock_to_terrain
    from tests.test_terrain_clock import _wind, _wizard_experiment

    exp = _wizard_experiment([(60, 60)], (), 3000.0)
    root = exp.domains[0]
    exp = replace(exp, domains=(replace(root, run=replace(root.run, terrain_clock="pinned")),))
    capsys.readouterr()
    adapted, rows = adapt_experiment_clock_to_terrain(exp, {1: 0.05}, {1: _wind(20.0, crest=900.0)})
    assert adapted is exp
    said = [line for line in capsys.readouterr().err.splitlines() if "time step:" in line]
    assert len(said) == 1 and "as configured" in said[0], said
    assert AdvisoryLines().shown(said[0]) is None
    assert all(row.pinned for row in rows)
