"""A pre-launched move segment defers its device admission until the carrier is sealed.

Breakage prevented: at 470k cells the member being replaced holds ~54 GB of a 96 GB card, so the
next member's process, started early to overlap its host preparation, was refused by admission on
every move and each move fell back to a cold launch.  The decision is taken again once the carrier
exists; it still refuses if the card never frees.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import moving_control


def _carrier(tmp_path):
    path = tmp_path / "boundary.pkl"
    path.write_bytes(b"x")
    path.with_suffix(".pkl.json").write_text("{}")
    return path


def test_deferred_admission_retries_until_the_card_frees(tmp_path):
    answers = iter([False, False, True])
    calls = []
    moving_control.defer_admission(lambda: SimpleNamespace(admitted=next(answers)),
                                   lambda v: calls.append(v.admitted))
    moving_control.wait_for_carrier(_carrier(tmp_path), 5)
    assert calls == [True]  # required once, on the admitted verdict
    assert moving_control._DEFERRED_ADMISSION == []


def test_deferred_admission_still_refuses_when_the_card_never_frees():
    def require(verdict):
        if not verdict.admitted:
            raise RuntimeError("device memory admission refused")

    with pytest.raises(RuntimeError, match="admission refused"):
        moving_control._readmit_until_free(lambda: SimpleNamespace(admitted=False), require,
                                           timeout_seconds=0.05, poll_seconds=0.01)


def test_no_deferred_admission_leaves_the_wait_unchanged(tmp_path):
    moving_control._DEFERRED_ADMISSION.clear()
    assert moving_control.wait_for_carrier(_carrier(tmp_path), 5) >= 0.0


def test_a_card_a_little_fuller_at_a_move_ends_no_run(monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a moving gfs_v17 run of 37,810 cells was admitted with 20,830 MiB
    free for a price of 20,826; at its second move 20,825 were free, and it waited there ten minutes to be refused."""
    from dataclasses import dataclass

    from woof.hex import forecast_door as door

    @dataclass(frozen=True)
    class Request:
        mesh: str = "start"
        cells: int = 37_810
        headroom_bytes: int | None = None
        model: object = None
        stochastic: str | None = None
        physics_suite: str = "gfs_v17"
        memory_margin: float | None = None
        fullstep_local_timestep: bool = True
        fullstep_lts_mode: str = "active"

    monkeypatch.setattr(door, "run_allowance_bytes", lambda request: 0)
    monkeypatch.setattr(door, "ngw_store_bytes", lambda request: 0)
    free = [1 << 50]
    monkeypatch.setattr(door, "measure_device_memory", lambda: (free[0], 24_564 << 20))
    asked = door._admit_alone(Request(), {}).required_bytes
    free[0] = asked - (1 << 20)
    monkeypatch.delenv("WOOF_HEX_MOVING_CHECKPOINT_IN", raising=False)
    assert not door._admit_alone(Request(), {}).admitted                          # a run that starts keeps its price
    monkeypatch.setenv("WOOF_HEX_MOVING_CHECKPOINT_IN", "boundary.pkl")
    verdict = door._admit_alone(Request(), {})
    assert verdict.admitted and verdict.required_bytes == asked                   # the scratch is chosen from the price
    assert "ADMISSION later segment of a moving run: priced at" in capsys.readouterr().out
    assert not door._admit_alone(Request(memory_margin=0.1), {}).admitted         # a margin the user named stays
    free[0] = int(asked / 1.1) - 1                                                # the old member still holds the card
    assert not door._admit_alone(Request(), {}).admitted
    # A run that took the machine's memory at its start takes it after a move: that looks at the whole price.
    taken = machine_memory(monkeypatch, total=asked - (2 << 20))
    free[0] = asked - (300 << 20)
    verdict = door._admit_alone(Request(), {})
    assert verdict.admitted and verdict.required_bytes == asked and taken == [1]


def test_a_later_segment_on_the_mpas_route_is_asked_the_same(tmp_path, monkeypatch):
    from argparse import Namespace

    from netCDF4 import Dataset

    from woof.hex import device_admission as memory, forecast_door as door

    init = tmp_path / "init.nc"
    with Dataset(init, "w") as dataset:
        dataset.createDimension("nCells", 54_194)
        dataset.createDimension("nVertLevels", 59)
    monkeypatch.setattr(door, "read_card_profile", lambda: memory.KNOWN_CARDS["24gib-128sm"])
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_SMALL_WORK", "1")
    arguments = dict(init=init, out=tmp_path / "forecast", mesh="region", physics_suite="hrrrv5",
                     fullstep_local_timestep=True, fullstep_lts_mode="active")

    def run(free_bytes):
        monkeypatch.setattr(door, "measure_device_memory", lambda: (int(free_bytes), 24_564 << 20))
        return door.admit_native_device(Namespace(**arguments), Namespace(suite="hrrrv5"))

    monkeypatch.delenv("WOOF_HEX_MOVING_CHECKPOINT_IN", raising=False)
    asked = run(23_000 << 20).required_bytes
    with pytest.raises(Exception, match="card memory|free"):
        run(asked - 1)
    monkeypatch.setenv("WOOF_HEX_MOVING_CHECKPOINT_IN", "boundary.pkl")
    assert run(asked - 1).admitted and run(asked / 1.09).admitted
    with pytest.raises(Exception, match="card memory|free"):
        run(asked / 1.11)
    # 128,500 cells on a 24 GB card with 24,100 MiB free: the machine's memory, as at the start, not a refusal.
    init.unlink()
    with Dataset(init, "w") as dataset:
        dataset.createDimension("nCells", 128_500)
        dataset.createDimension("nVertLevels", 59)
    taken = machine_memory(monkeypatch, total=24_564 << 20)
    verdict = run(24_100 << 20)
    assert verdict.admitted and verdict.required_bytes > 24_564 << 20 and taken == [1]


def test_a_segment_let_on_at_a_move_takes_the_scratch_its_price_was_made_with(monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): short of its price, a gfs_v17 segment of 110,000 cells took the
    large physics scratch, 1,492 MiB more than the compact one it is priced with."""
    from woof.hex import forecast_door as door, physics_scratch

    monkeypatch.setattr(physics_scratch, "saving_bytes", lambda cells, levels, suite: 1_492 << 20)
    monkeypatch.setenv("WOOF_HEX_MOVING_CHECKPOINT_IN", "boundary.pkl")
    monkeypatch.setenv(physics_scratch.ENV, "")
    monkeypatch.setenv(physics_scratch._MARK, "")
    price = 36_526 << 20
    verdict = moving_control.later_segment_verdict(refused(price, price - (101 << 20)), None)
    assert verdict.admitted and verdict.required_bytes == price
    door._settle_scratch(SimpleNamespace(cells=110_000, model=None, physics_suite="gfs_v17"), verdict)
    assert os.environ[physics_scratch.ENV] == str(physics_scratch.COMPACT_MIB)
    assert "MiB of scratch" in capsys.readouterr().err
    # The decision taken once the old member has left goes through the same choice.
    source = (Path(door.__file__)).read_text()
    deferred = source[source.index("        def _require(verdict, request=request):"):source.index("moving_control.defer_admission(")]
    assert "_settle_scratch(request, verdict)" in deferred


def refused(required, free):
    from woof.hex.forecast_door import AdmissionVerdict

    return AdmissionVerdict(admitted=False, mesh="start", cells=110_000, predicted_bytes=required, headroom_bytes=0,
                            required_bytes=required, free_bytes=free, total_bytes=48 << 30, shortfall_bytes=required - free,
                            fitted_cells=0, alternatives=(), model_provenance="test")


def machine_memory(monkeypatch, total):
    """``--host-memory auto`` on a card of ``total`` bytes in a machine with 64 GiB to give; the list grows when taken."""
    import sys

    from woof.hex import host_memory

    taken = []
    monkeypatch.setitem(sys.modules, "cupy",
                        SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=False))))
    monkeypatch.setenv("WOOF_HEX_HOST_MEMORY", "auto")
    monkeypatch.setattr(host_memory, "why_not", lambda cp: None)
    monkeypatch.setattr(host_memory, "card_bytes", lambda cp: total)
    monkeypatch.setattr(host_memory, "host_free_bytes", lambda: 64 << 30)
    monkeypatch.setattr(host_memory, "install", lambda cp: taken.append(1))
    return taken


def test_a_storm_following_run_of_the_arwen_suite_is_told_of_its_memory(monkeypatch):
    """102,914 cells were let on with 11,496 MiB free for a price of 11,069 and stopped before the first map."""
    from woof.hex import forecast_door as door
    from woof.hex.physics_default import arwen_suite

    def words(suite=arwen_suite(), free=11_496, mode="active"):
        return door.moving_memory_line(
            SimpleNamespace(physics_suite=suite, fullstep_local_timestep=True, fullstep_lts_mode=mode),
            SimpleNamespace(free_bytes=free << 20, required_bytes=11_069 << 20))

    monkeypatch.delenv("WOOF_HEX_MOVING_CHECKPOINT_IN", raising=False)
    monkeypatch.delenv("WOOF_HEX_MOVING_CONTROL", raising=False)
    assert words() is None                                     # no storm followed
    monkeypatch.setenv("WOOF_HEX_MOVING_CONTROL", "control")
    assert "11,069 MiB asked for" in words() and "smaller region" in words()
    assert words(free=31_640) is not None                      # one of four such runs stopped on an empty 32 GB card
    assert words(free=96_000) is None and words(suite="hrrrv5") is None and words(mode="shadow") is None
    monkeypatch.setenv("WOOF_HEX_MOVING_CHECKPOINT_IN", "boundary.pkl")
    assert words() is None                                     # said once, not at every move
