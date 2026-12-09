"""A split run's radiation computes owned columns; the halo comes from the owners.

BREAKAGE PREVENTED (time).  Each rank of a split run computed legacy RRTMG
over its whole compute window, so every halo column was computed twice: by
its rank and by the rank that owns it.  A rank now computes its owned columns
(RRTMGLegacyRadiation.computing_columns) and the ranks hand each other the
halo columns of every result array (tilestream.radiation_halo).  These tests
hold that the split run still writes every word of the resident one-card
domain with the exchange in use (tilestream.ranks_gate.integrate compares
every carrier, the clock scalars and the canonical digest) on a 1 x 2, a
2 x 1 and a 2 x 2 split (the last runs the two-phase corner order), that the
column subset writes the whole-grid words in its columns, that a failing rank
releases the others from the exchange and reports its own error, and that a
sequential step keeps the whole-window call.
"""
import threading

import numpy as np
import pytest

from conftest import requires_gpu


def _spy(monkeypatch):
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
    from tilestream import radiation_halo

    seen = dict(issued=0, columns=[])
    issue = radiation_halo.RadiationHaloExchange._issue
    subset = RRTMGLegacyRadiation.computing_columns

    def counted_issue(self):
        seen["issued"] += 1
        return issue(self)

    def counted_subset(self, columns):
        seen["columns"].append(int(np.asarray(columns).size))
        return subset(self, columns)

    monkeypatch.setattr(radiation_halo.RadiationHaloExchange, "_issue", counted_issue)
    monkeypatch.setattr(RRTMGLegacyRadiation, "computing_columns", counted_subset)
    return seen


@requires_gpu
@pytest.mark.parametrize("grid", [(1, 2), (2, 1), (2, 2)])
def test_split_radiation_writes_the_resident_words(grid, monkeypatch):
    from tilestream.ranks_gate import config, integrate

    seen = _spy(monkeypatch)
    cfg = config(rung="mynn")
    result = integrate(cfg, grid=grid, mode="threads", nsteps=12, devices=[0])
    assert result["differing"] == [] and result["scalar_equal"]
    assert result["resident_digest"] == result["ranked_digest"]
    calls = result["resident_fires"]["radiation"]
    assert calls >= 2
    assert seen["issued"] == calls
    ranks = grid[0] * grid[1]
    assert len(seen["columns"]) == calls * ranks
    # Owned columns only: together, each call covers the domain once.
    for start in range(0, len(seen["columns"]), ranks):
        assert sum(seen["columns"][start:start + ranks]) == cfg.nx * cfg.ny


@requires_gpu
def test_sequential_split_keeps_the_whole_window_call(monkeypatch):
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream.ranks_gate import config, fixture, make_ranked

    seen = _spy(monkeypatch)
    cfg = config(96, 80, 12, rung="mynn")
    _, bundle = fixture(cfg)
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "sequential")
    run = streamed.tiled_run
    try:
        assert run._radiation_halo is None
        streamed(None, run.cfg)
    finally:
        run.close()
    assert seen["issued"] == 0 and seen["columns"] == []


@requires_gpu
def test_column_subset_writes_the_whole_grid_words():
    import cupy as cp
    from woof.core.physics import _prepare_atmosphere
    from tilestream import harness
    from tilestream.radiation_halo import result_arrays
    from tilestream.ranks_gate import config

    cfg = config(48, 40, 12, rung="mynn")
    geo = harness.make_geography(cfg, terrain=True, periodic_faces=False)
    state, driver = harness.make_physics_state(cfg, 4242, geography=geo)
    radiation = driver.radiation_callable
    atmosphere = _prepare_atmosphere(state)
    # An x-split rank's owned block: rows 0..39, columns 7..30 (not one run).
    rows, cols = np.arange(0, 40), np.arange(7, 31)
    columns = (rows[:, None] * cfg.nx + cols[None, :]).reshape(-1)

    def call(subset):
        if subset is None:
            result = radiation(atmosphere=atmosphere, fields=driver.fields,
                               state=state, cfg=cfg)
        else:
            with radiation.computing_columns(subset):
                result = radiation(atmosphere=atmosphere, fields=driver.fields,
                                   state=state, cfg=cfg)
        return {name: cp.asnumpy(value) for name, value in
                result_arrays(result, (cfg.ny, cfg.nx)).items()}

    whole = call(None)
    part = call(columns)
    assert set(whole) == set(part)
    inside = np.zeros(cfg.ny * cfg.nx, dtype=bool)
    inside[columns] = True
    inside = inside.reshape(cfg.ny, cfg.nx)
    computed = 0
    for name, value in whole.items():
        got = part[name]
        assert got[..., inside].tobytes() == value[..., inside].tobytes(), name
        computed += int(np.count_nonzero(value[..., inside]))
    assert computed
    assert not np.any(part["rthratenlw"][..., ~inside])
    assert not np.any(part["cldfra"][..., ~inside])
    # The shortwave too is computed on the owned columns only.  The breakage this prevents: a
    # subset call that still runs the shortwave over every day column of the window (only
    # time lost, but time is this piece's whole claim).
    shortwave = ["rthratensw", "swdown"] + sorted(
        name for name in part if name.startswith("boundary_fluxes/sw"))
    assert any(np.any(whole[name][..., ~inside]) for name in shortwave), (
        "no daylight outside the subset: the check below would prove nothing")
    for name in shortwave:
        assert not np.any(part[name][..., ~inside]), name


@requires_gpu
def test_a_rank_whose_adapter_does_not_apply_sends_every_rank_to_the_whole_window(monkeypatch):
    """One rank's adapter says it cannot compute its owned columns: the ranks agree, all of
    them make the whole-window call, nobody waits at the exchange, and the split run still
    writes the resident words.  The breakage this prevents: each rank deciding alone, the
    others waiting WAIT_SECONDS at the barrier for a rank that never came, then the run
    stopping."""
    import time
    from tilestream import radiation_halo
    from tilestream.ranks_gate import config, integrate

    seen = _spy(monkeypatch)
    applies = radiation_halo.RankRadiationHalo.applies

    def rank_one_declines(self, radiation):
        return False if self.rank == 1 else applies(self, radiation)

    monkeypatch.setattr(radiation_halo.RankRadiationHalo, "applies", rank_one_declines)
    monkeypatch.setattr(radiation_halo, "WAIT_SECONDS", 3600.0)
    started = time.perf_counter()
    result = integrate(config(rung="mynn"), grid=(1, 2), mode="threads", nsteps=12,
                       devices=[0])
    assert time.perf_counter() - started < 600
    assert result["differing"] == [] and result["scalar_equal"]
    assert result["resident_digest"] == result["ranked_digest"]
    assert seen["issued"] == 0 and seen["columns"] == []


@requires_gpu
def test_the_second_corner_phase_waits_for_the_first(monkeypatch):
    """2 x 2 split: every phase-1 pack and unpack waits on the phase-0 round event of its card
    (seam_plan's corner order: phase 1 packs rows whose x halo phase 0 filled).  The breakage
    this prevents: a corner copied before the band under it arrived, which ranks sharing one
    card cannot show (their streams take turns) and eight cards would."""
    import cupy as cp
    from tilestream import radiation_halo
    from tilestream.ranks_gate import config, integrate

    waits = []
    issue = radiation_halo.RadiationHaloExchange._issue
    record = {}

    def recorded_issue(self):
        real_wait = cp.cuda.Stream.wait_event

        def wait_event(stream, event, *args, **kwargs):
            waits.append((id(stream), id(event)))
            return real_wait(stream, event, *args, **kwargs)

        cp.cuda.Stream.wait_event = wait_event
        try:
            return issue(self)
        finally:
            cp.cuda.Stream.wait_event = real_wait
            record["exchange"] = self

    monkeypatch.setattr(radiation_halo.RadiationHaloExchange, "_issue", recorded_issue)
    result = integrate(config(rung="mynn"), grid=(2, 2), mode="threads", nsteps=12,
                       devices=[0])
    assert result["differing"] == []
    exchange = record["exchange"]
    assert len(exchange._phases) == 2, "a 2 x 2 split has two corner phases"
    rounds = exchange._events["rounds"][0]
    for k, channel in exchange._phases[1]:
        src, dst = channel.seam.src_gpu, channel.seam.dst_gpu
        assert (id(exchange.copy_streams[src]), id(rounds[src])) in waits, k
        assert (id(exchange.unpack_streams[dst]), id(rounds[dst])) in waits, k


@requires_gpu
@pytest.mark.timeout(900)
def test_a_failing_rank_releases_the_others_and_reports_its_own_error(monkeypatch):
    """Rank 1 fails inside its radiation call: rank 0 is released from the exchange at once
    (within 30 s, where its own wait is made 60 s, so only the abort can release it in time),
    the error is rank 1's, and the next sweep on the same run finds both barriers usable again."""
    import time
    from woof.core import health_ledger, streaming
    from woof.core.devices import DeviceOptions
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
    from tilestream import radiation_halo
    from tilestream.ranks import RankedRunError
    from tilestream.ranks_gate import config, fixture, make_ranked

    monkeypatch.setattr(radiation_halo, "WAIT_SECONDS", 60.0)

    cfg = config(96, 80, 12, rung="mynn")
    _, bundle = fixture(cfg)
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run
    assert run._radiation_halo is not None
    subset = RRTMGLegacyRadiation.computing_columns

    def sick(self, columns):
        if threading.current_thread().name.startswith("rank-1-"):
            raise ValueError("rank 1 radiation is sick")
        return subset(self, columns)

    monkeypatch.setattr(RRTMGLegacyRadiation, "computing_columns", sick)
    ledger = health_ledger.HealthLedger(label="executor step ledger")
    try:
        started = time.perf_counter()
        with pytest.raises(RankedRunError, match="rank 1 card") as caught:
            with health_ledger.deferring(ledger):
                streamed(None, run.cfg)
        assert time.perf_counter() - started < 30, "rank 0 waited out the exchange"
        assert isinstance(caught.value.__cause__, ValueError)
        assert "sick" in str(caught.value.__cause__)
        halos = run._radiation_halo
        assert halos._barrier.broken or halos._agreement.broken
        monkeypatch.setattr(RRTMGLegacyRadiation, "computing_columns", subset)
        run.sync_all()
        run._exposed = True      # the failed step half-ran: start again from the store
        run.sweep(1)
        run.sync_all()
        assert not halos._barrier.broken and not halos._agreement.broken
    finally:
        run.close()
