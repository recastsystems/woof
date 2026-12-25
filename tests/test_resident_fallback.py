"""A forecast the card refuses resident says so loudly, and a shared card is asked again first.

THE BREAKAGE (12 Dec 2026): a 256 x 256 x 50 NSSL member started by ``woof run --wrfinput ... --allow-shared-gpu``
on a card where another forecast was ending and an idle worker held memory.  Free card memory sat below the priced
resident envelope for a few seconds; the one admission the run asked refused it; the WRF-input door switched the whole
forecast to host-streamed tiles (``[tiles] mode = 'auto'``) and ran it at 700 to 850 ms a step, eight times slower,
saying so only in a ``[tiles] mode='auto'`` line among the preparation lines.  The other forecast left the card five
seconds later.

What these tests hold:

* every door's ``--no-memory-gate`` and ``--allow-shared-gpu`` reach the process that prices the resident envelope,
  the module door ``python -m woof.wrfinput_forecast`` (a warm leg executor's leg) and ``python -m
  woof.metem_forecast`` included;
* a shared card (``--allow-shared-gpu``, or ``--no-memory-gate``) is asked again over about a minute, each refusal
  logged, before the run leaves the resident road;
* a run that leaves it says so in one plain line before its first step, and its receipt names the road, the price, the
  free memory and every try;
* a run with neither flag asks once and, when it fits, prints nothing new.
"""
from __future__ import annotations

import os

import pytest

from woof.core import resident_admission as ra
from woof.core.resident_admission import MEMORY_GATE_OVERRIDE_ENV
from woof.ingest.memory_refusal import ResidentMemoryRefused

GIB = 1024 ** 3
#: Spelled out, so each test (not the module's collection) is what fails on a source without the switch.
SHARED_GPU_ENV = "WOOF_ALLOW_SHARED_GPU"


def admit_resident_retrying(*args, **kwargs):
    return ra.admit_resident_retrying(*args, **kwargs)


def resident_fallback_receipt(*args, **kwargs):
    return ra.resident_fallback_receipt(*args, **kwargs)


@pytest.fixture(autouse=True)
def _no_door_flags(monkeypatch):
    monkeypatch.delenv(MEMORY_GATE_OVERRIDE_ENV, raising=False)
    monkeypatch.delenv(SHARED_GPU_ENV, raising=False)


def _seen():
    return (os.environ.get(MEMORY_GATE_OVERRIDE_ENV), os.environ.get(SHARED_GPU_ENV))


# ---------------------------------------------------------------------------
# (a) the flags reach the admission on every door
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("argv, shared", [
    (["run", "case.toml", "--no-memory-gate", "--allow-shared-gpu"], True),
    (["go", "case.toml", "--no-memory-gate", "--allow-shared-gpu"], True),
    (["ensemble", "case.toml", "--no-memory-gate", "--allow-shared-gpu"], True),
    (["sim", "prepared", "--experiment-config", "e.toml", "--outdir", "out", "--no-memory-gate"], False),
    (["downscale", "parent-run", "--out", "child", "--no-memory-gate"], False),
], ids=["run", "go", "ensemble", "sim", "downscale"])
def test_each_cli_door_holds_both_flags_for_what_it_starts(monkeypatch, argv, shared):
    """The front door holds both switches while it dispatches, and gives them back.

    ``sim`` and ``downscale`` take no ``--allow-shared-gpu``.  Red before: ``--allow-shared-gpu`` reached no
    process below the door, so nothing below could tell a card shared on purpose from one that is not.
    """
    from woof import cli

    seen = []
    monkeypatch.setattr(cli, "_dispatch", lambda args: seen.append(_seen()) or 0)
    monkeypatch.setattr(cli.capabilities, "require_for_command", lambda *a, **k: None)
    assert cli.main(argv) == 0
    assert seen == [("1", "1" if shared else None)]
    assert _seen() == (None, None)


def test_run_wrfinput_carries_both_flags_to_its_forecast(tmp_path, monkeypatch):
    """``woof run --wrfinput DIR --no-memory-gate --allow-shared-gpu`` (in this process and supervised).

    The door's forecast (``run_wrf_forecast``) runs in this process under ``--no-supervise`` and starts the
    supervised worker with ``dict(os.environ)`` otherwise, so what it sees here is what both see.
    """
    from woof import cli
    from woof import wrfinput_forecast

    seen = []

    def forecast(directory, outdir, **kwargs):
        seen.append((_seen(), kwargs.get("allow_shared_gpu"), kwargs.get("exclusive_gpu")))
        return 0

    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast", forecast)
    monkeypatch.setattr(cli.capabilities, "require_for_command", lambda *a, **k: None)
    directory = tmp_path / "real"
    directory.mkdir()
    for supervise in ([], ["--no-supervise"]):
        assert cli.main(["run", "--wrfinput", str(directory), "--outdir", str(tmp_path / f"o{len(supervise)}"),
                         "--run-seconds", "600", "--products", "none", "--no-memory-gate",
                         "--allow-shared-gpu", *supervise]) == 0
    assert seen == [(("1", "1"), True, True), (("1", "1"), True, False)]
    assert _seen() == (None, None)


@pytest.mark.parametrize("module", ["wrfinput_forecast", "metem_forecast"])
def test_the_module_doors_take_both_flags(tmp_path, monkeypatch, module):
    """``python -m woof.wrfinput_forecast`` and ``python -m woof.metem_forecast`` take ``--no-memory-gate``.

    Red before: neither module door had the flag (argparse stopped with exit 2), so a leg run through the warm leg
    executor could not skip the priced envelope that ``woof run --wrfinput --no-memory-gate`` skips.
    """
    import importlib

    door = importlib.import_module(f"woof.{module}")
    seen = []
    runner = "run_wrf_forecast" if module == "wrfinput_forecast" else "run_metem_forecast"
    monkeypatch.setattr(door, runner, lambda *a, **k: seen.append(_seen()) or 0)
    monkeypatch.setattr("woof.provenance_gate.announce", lambda *a, **k: None)
    flag = "--wrfinput" if module == "wrfinput_forecast" else "--met-em"
    directory = tmp_path / "in"
    directory.mkdir()
    base = [flag, str(directory), "--outdir", str(tmp_path / "out")]
    assert door.main(base + ["--no-memory-gate", "--allow-shared-gpu"]) == 0
    assert door.main(base) == 0
    assert seen == [("1", "1"), (None, None)]
    assert _seen() == (None, None)


def test_a_leg_executor_leg_takes_no_memory_gate(tmp_path, monkeypatch):
    """A warm per-card worker's leg carries ``--no-memory-gate`` into its forecast, then gives it back."""
    from woof import leg_executor
    from woof import wrfinput_forecast

    seen = []
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast", lambda *a, **k: seen.append(_seen()) or 0)
    monkeypatch.setattr("woof.provenance_gate.announce", lambda *a, **k: None)
    directory = tmp_path / "in"
    directory.mkdir()
    result = leg_executor.run_leg({"name": "leg", "argv": ["--wrfinput", str(directory), "--outdir",
                                                            str(tmp_path / "out"), "--no-memory-gate"]})
    assert result["rc"] == 0, result
    assert seen == [("1", None)]
    assert _seen() == (None, None)


# ---------------------------------------------------------------------------
# (c) a shared card is asked again before the run leaves the resident road
# ---------------------------------------------------------------------------


def _refuser(free_by_try, need=10 * GIB):
    calls = []

    def admit_on(machine):
        calls.append(machine)
        free = free_by_try[min(len(calls), len(free_by_try)) - 1]
        if free < need:
            raise ResidentMemoryRefused("refused", need_bytes=need, free_bytes=free,
                                        terms={"model state": need})
        return {"fits": True}
    return admit_on, calls


def test_without_a_flag_the_admission_is_asked_once_and_nothing_is_said():
    admit_on, calls = _refuser([4 * GIB, 20 * GIB])
    lines, slept = [], []
    with pytest.raises(ResidentMemoryRefused) as refused:
        admit_resident_retrying(admit_on, "card", lambda: "again", what="this tree", log=lines.append,
                                sleep=slept.append)
    assert calls == ["card"] and slept == [] and lines == []
    assert refused.value.admission_tries == [{"try": 1, "need_bytes": 10 * GIB, "free_bytes": 4 * GIB,
                                              "waited_s": 0.0}]
    fits, _ = _refuser([20 * GIB])
    assert admit_resident_retrying(fits, "card", lambda: "again", what="this tree", log=lines.append,
                                   sleep=slept.append) == ({"fits": True}, [])
    assert lines == [] and slept == []


@pytest.mark.parametrize("env", [SHARED_GPU_ENV, MEMORY_GATE_OVERRIDE_ENV])
def test_a_shared_card_is_asked_again_until_it_fits(monkeypatch, env):
    monkeypatch.setenv(env, "1")
    admit_on, calls = _refuser([4 * GIB, 6 * GIB, 20 * GIB])
    lines, slept = [], []
    record, tries = admit_resident_retrying(admit_on, "card", lambda: "again", what="this tree",
                                            log=lines.append, sleep=slept.append)
    assert record == {"fits": True}
    assert calls == ["card", "again", "again"]
    assert slept == [5.0, 10.0]
    assert [t["free_bytes"] for t in tries] == [4 * GIB, 6 * GIB]
    assert "try 1 of 5 refused: priced at 10.00 GiB and the card has 4.00 GiB free" in lines[0]
    assert "asked again in 5 s" in lines[0]
    assert lines[-1] == "this tree: admitted resident on try 3 after waiting 15 s for card memory"


def test_a_card_that_stays_short_gives_up_after_about_a_minute(monkeypatch):
    monkeypatch.setenv(SHARED_GPU_ENV, "1")
    admit_on, calls = _refuser([4 * GIB])
    lines, slept = [], []
    with pytest.raises(ResidentMemoryRefused) as refused:
        admit_resident_retrying(admit_on, "card", lambda: "again", what="this tree", log=lines.append,
                                sleep=slept.append)
    assert len(calls) == 5 and slept == [5.0, 10.0, 15.0, 30.0] and sum(slept) == 60.0
    assert len(lines) == 4
    assert [t["waited_s"] for t in refused.value.admission_tries] == [0.0, 5.0, 15.0, 30.0, 60.0]


# ---------------------------------------------------------------------------
# (b) the run that leaves the resident road says so, before its first step and in its receipt
# ---------------------------------------------------------------------------


def test_the_fallback_line_and_receipt_name_the_road_the_price_and_the_free_memory(monkeypatch):
    monkeypatch.setenv(SHARED_GPU_ENV, "1")
    refusal = ResidentMemoryRefused("refused", need_bytes=int(9.5 * GIB), free_bytes=int(7.25 * GIB),
                                    terms={"model state": int(2 * GIB), "physics": int(7.5 * GIB)})
    refusal.admission_tries = [{"try": n + 1, "need_bytes": int(9.5 * GIB), "free_bytes": int(7.25 * GIB),
                                "waited_s": w} for n, w in enumerate((0.0, 5.0, 15.0, 30.0, 60.0))]
    line, receipt = resident_fallback_receipt(refusal, road="streamed through host memory in tiles",
                                              tile_budget_bytes=GIB)
    assert line.startswith("WARNING: this forecast left the resident GPU road and runs streamed through host "
                           "memory in tiles for the whole run")
    assert "priced peak envelope is 9.50 GiB and the card had 7.25 GiB free after 5 tries over 60 s" in line
    assert "\n" not in line
    assert receipt["road"] == "streamed through host memory in tiles"
    assert receipt["envelope_bytes"] == int(9.5 * GIB) and receipt["free_bytes"] == int(7.25 * GIB)
    assert receipt["tile_vram_budget_bytes"] == GIB and len(receipt["tries"]) == 5
    assert receipt["shared_gpu_allowed"] is True and receipt["memory_gate_overridden"] is False
    assert receipt["line"] == line


def test_a_road_with_no_tile_budget_of_its_own_has_a_receipt():
    """THE BREAKAGE THIS PREVENTS (3.1): a WRF-input run the card had no room for, whose domain goes straight into the host
    store, ended with "int() argument must be ... not 'NoneType'" instead of streaming."""
    refusal = ResidentMemoryRefused("refused", need_bytes=3 * GIB, free_bytes=GIB, terms={"model state": GIB})
    line, receipt = resident_fallback_receipt(refusal, road="streamed", tile_budget_bytes=None)
    assert receipt["tile_vram_budget_bytes"] is None and receipt["line"] == line


class _Streamed(Exception):
    """The streamed road's planning, reached after the fallback."""


def _short_then(monkeypatch, tree, *, free_by_read):
    """A card read ``free_by_read[i]`` free on its i-th reading (the last repeats); sleeps recorded."""
    from tilestream import autoplan as ap

    reads = []

    def detect(cls, **kwargs):
        reads.append(1)
        free = free_by_read[min(len(reads), len(free_by_read)) - 1]
        return ap.Machine(vram_bytes=int(free), host_bytes=64 * GIB, name="stand-in card",
                          host_source="explicit")

    monkeypatch.setattr(ap.Machine, "detect", classmethod(detect))
    slept = []
    monkeypatch.setattr(ra, "_sleep", slept.append, raising=False)
    decisions = []
    real = tree.cold_tree_streaming_decision

    def decision(*args, **kwargs):
        decisions.append(1)
        if len(decisions) > 1:
            raise _Streamed()
        return real(*args, **kwargs)

    monkeypatch.setattr(tree, "cold_tree_streaming_decision", decision)
    return reads, slept


def _door(monkeypatch, tmp_path):
    from test_resident_admission import _cyclone, _handed_in_boundaries, _wrf_door
    from woof.core import preflight as pf

    exp = _cyclone("off", single=False)
    boundaries = _handed_in_boundaries(("u", "qv"))
    held = pf.estimate_experiment(exp, forcing_interval_seconds=3600, forcing_intervals=6,
                                  lateral_boundaries=boundaries).peak_envelope_bytes
    tree, inputs, initialization = _wrf_door(monkeypatch, tmp_path, exp, "wrfinput", boundaries)
    out = tmp_path / "out"
    out.mkdir()
    return tree, inputs, initialization, out, held


def test_the_wrfinput_door_says_it_left_the_resident_road(tmp_path, monkeypatch, capsys):
    """No flag, a card one byte short: one try, then the streamed road, said in one WARNING line.

    Red before: the run streamed with only the ``[tiles]`` preparation line.
    """
    tree, inputs, initialization, out, held = _door(monkeypatch, tmp_path)
    reads, slept = _short_then(monkeypatch, tree, free_by_read=[held - 1])
    with pytest.raises(_Streamed):
        tree.run_prepared_tree(inputs, output_directory=out, io_mode="none", initialization=initialization)
    said = capsys.readouterr().out
    warnings = [line for line in said.splitlines() if line.startswith("WARNING: this forecast left the resident")]
    assert len(warnings) == 1, said
    assert f"{held / GIB:.2f} GiB and the card had {(held - 1) / GIB:.2f} GiB free." in warnings[0]
    assert slept == [] and "try 1 of" not in said


def test_the_wrfinput_door_waits_for_a_shared_card_and_stays_resident(tmp_path, monkeypatch, capsys):
    """``--allow-shared-gpu``: short twice, then free; the run is admitted resident on its third try.

    Red before: the first refusal sent the whole run to the streamed road.
    """
    from test_resident_admission import _ConstructorReached

    monkeypatch.setenv(SHARED_GPU_ENV, "1")
    tree, inputs, initialization, out, held = _door(monkeypatch, tmp_path)
    reads, slept = _short_then(monkeypatch, tree, free_by_read=[held - 1, held - 1, held])
    with pytest.raises(_ConstructorReached):
        tree.run_prepared_tree(inputs, output_directory=out, io_mode="none", initialization=initialization)
    said = capsys.readouterr().out
    assert slept == [5.0, 10.0]
    assert said.count("try 1 of 5 refused") == 1 and said.count("try 2 of 5 refused") == 1
    assert "admitted resident on try 3 after waiting 15 s" in said
    assert "WARNING" not in said and "streams through host memory" not in said


def test_the_wrfinput_door_gives_up_a_card_that_stays_short_loudly(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(SHARED_GPU_ENV, "1")
    tree, inputs, initialization, out, held = _door(monkeypatch, tmp_path)
    reads, slept = _short_then(monkeypatch, tree, free_by_read=[held - 1])
    with pytest.raises(_Streamed):
        tree.run_prepared_tree(inputs, output_directory=out, io_mode="none", initialization=initialization)
    said = capsys.readouterr().out
    assert slept == [5.0, 10.0, 15.0, 30.0]
    assert "after 5 tries over 60 s" in said
    assert sum(line.startswith("WARNING: this forecast left the resident") for line in said.splitlines()) == 1


def test_a_run_that_fits_prints_nothing_new(tmp_path, monkeypatch, capsys):
    """The default road: one card reading, admitted, no retry line and no warning."""
    from test_resident_admission import _ConstructorReached

    tree, inputs, initialization, out, held = _door(monkeypatch, tmp_path)
    reads, slept = _short_then(monkeypatch, tree, free_by_read=[held])
    with pytest.raises(_ConstructorReached):
        tree.run_prepared_tree(inputs, output_directory=out, io_mode="none", initialization=initialization)
    said = capsys.readouterr().out
    assert slept == [] and "WARNING" not in said and "try 1 of" not in said and "admitted resident" not in said
