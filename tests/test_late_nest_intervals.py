"""A nest that starts after the run keeps its hourly totals, means and extremes on its own hours.

WRF hands them ``curr_secs2``, the seconds since the DOMAIN started (dyn_em/solve_em.F).  Counted from the run's start
instead, a nest that began 30 minutes in wrote, at the end of its own hours, the unfinished sum of the run's hour:
T2MEAN 26,100 K in air at 290 K, and 2.00 mm of rain where 4.00 fell.  A nest that starts by itself during the run
writes its frames on the run's hours, so its intervals end there and the first one opens on its first step.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core.clock import DomainClock, DomainTicks
from woof.core.state import refresh_model_time

DT = 20.0
LATE = [(0.0, False), (660.0, False), (1800.0, False), (660.0, True)]


def spec(start, spawned, *, dt=DT, history=3600.0):
    """The clock ``resolve_clock`` gives a nest with this start (test_the_clock_names_the_origin holds the two equal)."""
    begin = int(-start % history) if spawned else 0
    return DomainTicks(grid_id=2, parent_id=1, parent_time_step_ratio=1, step_ticks=int(dt), dt_fp32=np.float32(dt),
                       history_ticks=int(history), restart_ticks=None, radt_ticks=None, stepra=None, cudt_ticks=None,
                       stepcu=None, bldt_ticks=None, stepbl=None, start_ticks=int(start), history_begin_ticks=begin,
                       history_birth_frame=bool(begin), interval_origin_ticks=0 if spawned else None)


def walk(state, clock, steps, step):
    """Run ``step`` as the model loop does; yield (own seconds, seconds of the interval, state) at each frame."""
    clock.ticks = clock.spec.start_ticks
    last = 0
    for _ in range(steps):
        refresh_model_time(state, clock, kernel_launch=True)
        step(state)
        clock.advance()
        own = clock.ticks - clock.spec.start_ticks
        if clock.history_due():
            yield own, own - last
            last = own


@pytest.fixture
def fast(monkeypatch):
    from woof import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's step counts")
    monkeypatch.setattr(numerics, "_mode", "fast")


@pytest.mark.parametrize("at_s,spawned", [(0.0, False), (660.0, True), (1800.0, False)])
def test_the_clock_names_the_origin(monkeypatch, at_s, spawned):
    from test_timed_nest_births import _case, _tree, _walk

    if spawned:
        exp = _case(run_s=7200.0, root_history_s=3600.0, at_s=at_s, child_history_s=3600.0)
        model, runner = _tree(monkeypatch, exp, stepped=[])
        _walk(model, exp, runner)
        got = model.node(2).clock.spec
    else:
        from datetime import timedelta
        from woof.core.clock import resolve_clock

        exp = _case(run_s=7200.0, root_history_s=3600.0, child_history_s=3600.0)
        late = replace(exp.domains[1], spawn=None, start_time=exp.start_time + timedelta(seconds=at_s))
        got = resolve_clock(replace(exp, domains=(exp.domains[0], late))).domains[1]
    den = got.start_ticks / at_s if at_s else 1
    want = spec(at_s, spawned)
    assert (got.start_ticks / den, got.interval_origin / den, got.history_begin_ticks / den, got.history_birth_frame) == (
        want.start_ticks, want.interval_origin, want.history_begin_ticks, want.history_birth_frame)


@pytest.mark.parametrize("start,spawned", LATE)
def test_an_interval_closes_on_every_frame_and_the_first_opens_on_the_first_step(fast, start, spawned):
    from woof.core.output_diagnostics import domain_marks

    cfg, state, marks = SimpleNamespace(dt=DT, use_adaptive_time_step=False), SimpleNamespace(), []
    frames = list(walk(state, DomainClock(spec(start, spawned), 1, 10**6), 540,
                       lambda s: marks.append(domain_marks(s, cfg, 60))))
    ends = [int(own / DT) for own, _ in frames]
    assert len(ends) == 3
    assert [n + 1 for n, mark in enumerate(marks) if mark & 2] == ends
    assert [n for n, mark in enumerate(marks) if mark & 1] == [0, *ends][:4 if ends[-1] < len(marks) else 3]


def test_an_adaptive_clock_lands_on_the_nests_own_marks(fast):
    from woof.core.adaptive_clock import _interval_total_ticks

    run = SimpleNamespace(prec_acc_dt=60.0, prec_acc_dt1=60.0, output_diagnostics=1, auxhist3_interval=60)
    assert _interval_total_ticks(run, spec(660.0, False), 1) == [(3600, 660)] * 3
    assert _interval_total_ticks(run, spec(660.0, True), 1) == [(3600, 0)] * 3


@pytest.mark.parametrize("start", [660.0, 1800.0])
def test_calls_with_their_own_period_fall_on_the_steps_of_the_same_nest_started_with_the_run(fast, start):
    """CAM's absorptivities, the level files and the lightning call; counted from the run's start they were taken on
    other steps than the ones they belong to, or never."""
    from woof.core import cam3, level_output, lightning

    period = 1800.0
    cam = SimpleNamespace(dt=DT)
    levels = SimpleNamespace(p_lev_diags=1, z_lev_diags=0, p_lev_interval_s=3600.0, use_adaptive_time_step=False)
    flash = SimpleNamespace(lightning_option=1, lightning_dt=600.0, dt=DT)

    def calls(start):
        from woof.core.domain_step import domain_elapsed
        state = SimpleNamespace(_lightning_host_clock={"activation": 0.0, "calendar": [0] * 6})
        rows = []

        def step(s):
            own = domain_elapsed(s)
            radiation = own % period == 0.0
            due = lightning.lightning_due(s, flash)
            if due:
                s._lightning_host_clock["activation"] = lightning.next_activation(
                    lightning._activation(s), s.elapsed_seconds, DT, 600.0)
            rows.append((radiation and cam3.absorption_due(cam3._absorption_clock(s, cam), DT, period, 7200.0,
                                                           first=own == 0.0),
                         level_output._due(levels, own + DT) == ["p"], due))

        list(walk(state, DomainClock(spec(start, False), 1, 10**6), 1000, step))
        return rows

    late, own = calls(start), calls(0.0)
    assert late == own
    assert [sum(column) for column in zip(*own)] == [3, 5, 34]


@pytest.mark.gpu
@pytest.mark.parametrize("start,spawned", LATE)
def test_hourly_rain_means_and_extremes_of_a_late_nest(fast, start, spawned):
    """Steady rain of 4 mm/h, air that warms by 1 K an hour: each frame holds its own interval, whenever the nest began.

    A nest with a later start time gives the bytes of the same nest run from its own start."""
    cp = pytest.importorskip("cupy")
    late, own = _run(cp, start, spawned), _run(cp, 0.0, False)
    if not spawned:
        for a, b in zip(late, own, strict=True):
            assert a.keys() == b.keys()
            for name in a:
                assert np.array_equal(a[name], b[name]), name
    clock = 0.0
    for frame in late:
        length = frame["length"]
        n = length / DT
        first, last = 290.0 + clock / 3600.0, 290.0 + (clock + length - DT) / 3600.0
        for name in ("prec_acc_nc", "prec_acc_nc1"):
            assert frame[name] == pytest.approx(4.0 * length / 3600.0, rel=2e-4), name
        for form in ("", "clwrf_"):
            low, high, mean = (frame[form + ("t2" if not form else "t2cl") + s] for s in ("min", "max", "mean"))
            assert low == pytest.approx(first, abs=1e-3) and high == pytest.approx(last, abs=1e-3), (form, n)
            assert mean == pytest.approx((first + last) / 2, abs=0.02), (form, n)
        assert frame["rasm_t2_mean"] == pytest.approx((first + last) / 2, abs=0.02)
        clock += length


def _run(cp, start, spawned):
    from datetime import datetime
    from woof.config import RunConfig
    from woof.core import climate_diagnostics, clwrf, output_diagnostics, rasm

    shape = (2, 3)
    base = dict(nx=3, ny=2, nz=10, dx=9000.0, dy=9000.0, ztop=20000.0, dt=DT, run_seconds=14400.0,
                output_interval_s=3600.0, mp_physics=6)
    rain = RunConfig(**base, prec_acc_dt=60.0, prec_acc_dt1=60.0)
    fork = RunConfig(**base, output_diagnostics=1, diag_int=60, wind_int=60)
    stock = RunConfig(**base, output_diagnostics=1, auxhist3_interval=60)
    store = {name: cp.zeros(shape, cp.float32) for name in (
        *output_diagnostics.PRECIP_HISTORY, *climate_diagnostics.PERSISTENT, "cl_zero",
        *clwrf.PERSISTENT, "clwrf_zero", "output_zero")}
    store["prec_acc_epoch"] = cp.zeros(2, cp.float32)
    store["clwrf_nsteps"] = cp.zeros(shape, cp.int32)
    fields = {n: cp.ones(shape, cp.float32) for n in ("t2", "q2", "tsk", "swdown", "swddni", "u10", "v10")}
    amount = cp.full(shape, 4.0 * DT / 3600.0, cp.float32)
    state = SimpleNamespace(
        scratch=lambda s, n, **k: store[n], existing_scratch=store.get,
        physics=SimpleNamespace(fields=fields, cu_raincv=None, native_diagnostic_epoch=datetime(2026, 12, 21),
                                microphysics=SimpleNamespace(rainncv=amount, snowncv=amount * 0, graupelncv=amount * 0)))
    mean_cfg = SimpleNamespace(dt=DT, use_adaptive_time_step=False, mean_freq=3, mean_interval=1)
    held = [np.float32(0), 0]
    clock = DomainClock(spec(start, spawned), 1, 10**6)

    def step(s):
        own = clock.ticks - clock.spec.start_ticks
        fields["t2"].fill(290.0 + own / 3600.0)
        output_diagnostics.update_precipitation(s, rain)
        climate_diagnostics.update(s, fork)
        clwrf.update(s, stock)
        # The RASM mean's restart and finish, on a plain sum.
        reset, finish = rasm._marks(s, mean_cfg, rasm.mean_minutes(mean_cfg))
        held[0], held[1] = (0.0, 0) if reset else held
        held[0] += 290.0 + own / 3600.0
        held[1] += 1
        if finish:
            held[0] /= held[1]

    return [dict(length=length, rasm_t2_mean=held[0], **{n: float(store[n][0, 0]) for n in (
        "prec_acc_nc", "prec_acc_nc1", "t2min", "t2max", "t2mean", "clwrf_t2clmin", "clwrf_t2clmax", "clwrf_t2clmean")})
        for _, length in walk(state, clock, 540, step)]
