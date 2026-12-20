"""A head-bound run whose terrain clock a later boundary interval could move starts on the seal.

THE BREAKAGE (live 3.0.14, 10-15 Dec 2026): a run bound to a preparation head derives its long step from the start state
and the boundary intervals in hand; StreamedClockGuard folds each later interval into that reading and ends the attempt
when one moves the clock, and the forecast runs again from its start time on the seal. Five of 25 ECMWF open-data
regional runs over steep ground were run twice. Now the clock the ground would run under the strongest crest-level wind
a run meets (head_clock_could_move) is read before the head-bound start: where it differs from the head's, the run starts
on the seal; flat ground, where it cannot differ, still starts at its head.

CPU only; no device, no source data.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof import terrain_clock as tc
from test_terrain_clock_review import _stream_fixture


def _steep(basis):
    from woof.acoustic_adaptation import steepest_slope
    from test_terrain_clock import _acoustic

    h = basis.statics[1]["HGT_M"]
    h[:, 7:] = np.minimum(4500., np.arange(h.shape[1] - 7) * 1050.)
    basis.acoustic = _acoustic(basis.experiment, {1: steepest_slope(h, 3000., 3000.).slope})
    return basis


def _head_clock(basis):
    starts = {1: tc.start_winds_from_cache(basis.readers[1], "d01")}
    return tc.clock_for_domains(basis.experiment, basis.acoustic, statics=basis.statics, starts=starts,
                                announce=False)[1]


def test_steep_ground_that_a_later_interval_would_restart_now_waits_for_the_seal():
    from woof.ingest.boundary_stream import StreamedClockChanged
    from woof.prepared_domain_tree_forecast import (
        StreamedClockGuard, TreeHeadNeedsSeal, _require_head_clock_holds, head_clock_could_move)

    basis, bounds = _stream_fixture()
    basis = _steep(basis)
    head = tc.clock_receipt(_head_clock(basis))
    # Before: started at the head, the third interval's 80 m/s moves the clock and the attempt is thrown away.
    guard = StreamedClockGuard(basis, run_clock=head, root_grid_id=1, run_seconds=10800.)
    guard(bounds.intervals[0])
    guard(bounds.intervals[1])
    with pytest.raises(StreamedClockChanged):
        guard(bounds.intervals[2])
    # Now: the head-bound start is refused before any step, and the runner starts on the seal.
    reason = head_clock_could_move(basis, head)
    assert reason is not None and "d01" in reason and "seal" in reason
    with pytest.raises(TreeHeadNeedsSeal, match="could still be moved"):
        _require_head_clock_holds(SimpleNamespace(clock_basis=basis, terrain_clock=head))


def test_flat_ground_still_starts_at_its_head():
    from woof.prepared_domain_tree_forecast import _require_head_clock_holds, head_clock_could_move

    basis, bounds = _stream_fixture()   # ground to 520 m, slope 0.013
    head = tc.clock_receipt(_head_clock(basis))
    assert head_clock_could_move(basis, head) is None
    _require_head_clock_holds(SimpleNamespace(clock_basis=basis, terrain_clock=head))   # no refusal


def test_without_a_basis_or_clock_nothing_changes():
    from woof.prepared_domain_tree_forecast import head_clock_could_move

    basis, _ = _stream_fixture()
    assert head_clock_could_move(None, {"domains": []}) is None
    assert head_clock_could_move(basis, None) is None


@pytest.mark.parametrize("crest,wind", [(300.0, 80.0), (1500.0, 80.0), (5000.0, 80.0), (5001.0, 84.0),
                                        (6500.0, 94.0), (8848.0, 100.0)])
def test_the_wind_bound_is_the_measured_table(crest, wind):
    from woof.prepared_domain_tree_forecast import head_clock_wind_bound

    assert head_clock_wind_bound(crest) == wind
    assert head_clock_wind_bound(9500.0) > max(tc.measured_map().winds)


def test_a_map_that_is_not_monotone_in_wind_is_read_at_every_row(monkeypatch):
    """THE BREAKAGE: the map is not monotone in wind (12 km, crest 5,630 m, slope 0.147: 36 s at 30 m/s and less, 30 s
    at 31-40, 36 s at 41-50, 30 s at 51-60).  A head at 36 s equal to the clock at the bound wind still moved to 30 s
    for a later 31-40 m/s interval and started again; reading the bound alone said nothing could move it."""
    from woof import prepared_domain_tree_forecast as pdtf
    from woof.ingest import boundary_stream

    def step(wind):
        return 36 if wind <= 30 else 30 if wind <= 40 else 36 if wind <= 50 else 30 if wind <= 60 else 36

    def clock_for_domains(experiment, acoustic, *, statics, starts, corridors=None, announce=True):
        return None, {gid: step(source.strongest(5630.0)[0]) for gid, source in starts.items()}

    monkeypatch.setattr(tc, "clock_for_domains", clock_for_domains)
    monkeypatch.setattr(pdtf, "clock_receipt", lambda clock: clock)
    monkeypatch.setattr(boundary_stream, "derived_clock", lambda receipt: dict(receipt))
    monkeypatch.setattr(tc, "measured_map", lambda: SimpleNamespace(winds=(20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)))
    basis = SimpleNamespace(readers={1: None}, experiment=None, acoustic=None, statics=None, reach=None)
    assert step(pdtf.head_clock_wind_bound(5630.0)) == 36          # the bound alone agrees with a 36 s head
    reason = pdtf.head_clock_could_move(basis, {1: 36})
    assert reason is not None and "d01" in reason
    # Where every row up to the bound gives the head's clock, nothing can move it.
    monkeypatch.setattr(tc, "measured_map", lambda: SimpleNamespace(winds=(20.0, 30.0)))
    assert pdtf.head_clock_could_move(basis, {1: 36}) is None
