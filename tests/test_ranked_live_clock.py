"""A split run swaps an adaptive step without draining every card first.

The breakage this prevents: RankedRun.sweep drained every card (sync_all)
before taking each new live config.  An adaptive-step run hands it a new dt on
nearly every step, so every step paid one device-wide wait, although swapping
the config only rebinds host objects and no queued kernel reads it.  Any other
change still drains first.
"""
import dataclasses

from tilestream.ranks import _clock_only_change


@dataclasses.dataclass(frozen=True)
class Cfg:
    dt: float = 15.0
    time_step_sound: int = 4
    nx: int = 200
    specified: bool = True


def test_clock_fields_alone_do_not_drain():
    assert _clock_only_change(Cfg(), Cfg(dt=14.2))
    assert _clock_only_change(Cfg(), Cfg(dt=14.2, time_step_sound=6))
    assert _clock_only_change(Cfg(), Cfg())


def test_any_other_change_drains():
    assert not _clock_only_change(Cfg(), Cfg(nx=201))
    assert not _clock_only_change(Cfg(), Cfg(dt=14.2, specified=False))
