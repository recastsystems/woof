"""A rate class steps its scalars in as many passes as its Courant number asks for (woof.hex.fullstep_lts_scalar_substep).

What broke without it: a 48 km class at top rate 16 moved its scalars over 300 s in one transport step past a vertical
Courant number of 1, where the transport's limiter is not monotone; the fixed step takes 2 to 4 passes there.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import fullstep_lts_scalar_substep as lts
from woof.hex.cuda_fullstep_lts_scalars import END, MID, SCALAR_PLANES, START


@pytest.fixture(autouse=True)
def passes_on(monkeypatch):
    monkeypatch.setattr(lts._fixed, "enabled", lambda: True)
    monkeypatch.setattr(lts._fixed, "_observed", lambda: False)


class Rounds:
    """The class exchanger, as the transport sees it."""

    def __init__(self):
        self.log, self.scalar_part = [], (0, 1)

    def scalar_pass(self, index, count):
        self.scalar_part = (index, count)
        self.log.append(("pass", index, count))

    def round_transport(self, scalars):
        self.log.append(("halo", float(np.asarray(scalars).sum())))


def member():
    return SimpleNamespace(index=1, rate=16, exchanger=Rounds(), scalar_steps_raised=0, scalar_passes_most=1)


def stage_arguments(stage, start, scalars, rho, new, speed, dt):
    words = dict(rk_step=stage, config_monotonic=True, config_split_dynamics_transport=True)
    return ("mesh", "context", start, scalars, rho, new, "u", speed, dt * (1.0 / 3.0, 0.5, 1.0)[stage - 1]), words


def column(mesh, context, start, stage, rho, new, u, speed, dt, **words):
    """One explicit upwind stage in a column with unit layers: negative once more than a layer leaves in dt."""
    courant = dt * speed
    below = np.concatenate([[0.0], start[:-1]])
    return SimpleNamespace(scalars=(rho * start - courant * (start - below)) / new)


def drive(transport, start, rho, new, speed, dt):
    stage_scalars = start.copy()
    for stage in (1, 2, 3):
        args, words = stage_arguments(stage, start, stage_scalars, rho, new, speed, dt)
        stage_scalars = transport(*args, **words).scalars
    return stage_scalars


def test_a_layer_that_empties_within_the_class_step_keeps_a_non_negative_tracer():
    start = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    air = np.ones(8)
    once = drive(column, start, air, air, 1.0, 1.7)
    assert once.min() < 0.0
    klass = member()
    twice = drive(lts.class_transport(column, klass, count=lambda a, k: 2, copy=np.array), start, air, air, 1.0, 1.7)
    assert twice.min() >= 0.0
    np.testing.assert_allclose(twice.sum(), start.sum(), rtol=1e-12)
    assert klass.exchanger.scalar_part == (1, 2)


def test_one_pass_runs_the_step_it_ran_before():
    seen = []

    def native(*args, **words):
        seen.append((args, words))
        return column(*args, **words)

    start, air = np.linspace(0.0, 1.0, 6), np.ones(6)
    klass = member()
    result = drive(lts.class_transport(native, klass, count=lambda a, k: 1, copy=np.array), start, air, air, 1.0, 0.4)
    np.testing.assert_array_equal(result, drive(column, start, air, air, 1.0, 0.4))
    assert [args[8] for args, _ in seen] == [0.4 / 3.0, 0.2, 0.4]
    assert all(args[4] is air and args[5] is air for args, _ in seen)
    assert klass.exchanger.log == [("pass", 0, 1)]


def test_the_passes_cover_the_step_and_its_density_once():
    rho, new = np.full(4, 1.0), np.full(4, 1.3)
    seen = []

    def native(mesh, context, start, stage, old, end, u, speed, dt, **words):
        seen.append((words["rk_step"], dt, float(old[0]), float(end[0])))
        return SimpleNamespace(scalars=start.copy())

    klass = member()
    drive(lts.class_transport(native, klass, count=lambda a, k: 3, copy=np.array), np.ones(4), rho, new, 1.0, 300.0)
    assert [s[0] for s in seen] == [1, 2, 3] * 3
    assert [round(s[1], 6) for s in seen] == [round(300.0 / 9, 6), 50.0, 100.0] * 3
    ends = [(s[2], s[3]) for s in seen[2::3]]
    np.testing.assert_allclose(ends, [(1.0, 1.1), (1.1, 1.2), (1.2, 1.3)], rtol=1e-6)
    # passes after the first fill their own halo: the start scalars, then the two predictors
    assert [entry[0] for entry in klass.exchanger.log] == ["pass", "pass", "halo", "halo", "halo", "pass", "halo", "halo", "halo"]


def test_a_stage_without_its_earlier_stages_is_named():
    klass = member()
    transport = lts.class_transport(column, klass, count=lambda a, k: 2, copy=np.array)
    air = np.ones(4)
    args, words = stage_arguments(3, air, air, air, air, 1.0, 1.0)
    with pytest.raises(RuntimeError, match="without its earlier stages"):
        transport(*args, **words)


@pytest.mark.parametrize("count", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("has_middle", [True, False])
def test_the_halo_of_a_pass_is_read_at_the_times_of_that_pass(count, has_middle):
    planes = {START: 0.0, MID: 0.5 if has_middle else np.nan, END: 1.0}
    for index in range(count):
        times = [lts.round_time(entry, index, count) for entry in range(4)]
        assert times[0] == index / count and times[3] == (index + 1) / count and times[1] == times[2]
        for time in times:
            a, b, wa, wb = lts.mail_weights(time, has_middle=has_middle)
            value = wa * planes[a] + (wb * planes[b] if wb else 0.0)
            assert abs(value - time) < 1e-12 and wa + wb == pytest.approx(1.0)


def test_a_coarser_class_stays_at_its_accepted_scalars_and_a_finer_one_is_interpolated():
    spec, weight = lts.pass_spec(0.25, me=1, direct=(True, True, True, False), depth=2, truth_plane=9)
    assert spec[1:4].tolist() == [9, 9, 9] and weight[:2].tolist() == [1.0, 0.0]
    assert spec[4:8].tolist() == [0, 0, 0, 0]                                # its own row
    assert spec[9:11].tolist() == [START, MID] and weight[4:6].tolist() == [0.5, 0.5]
    assert spec[13:15].tolist() == [SCALAR_PLANES + START, SCALAR_PLANES + END] and weight[6:8].tolist() == [0.75, 0.25]
    spec, _ = lts.pass_spec(0.25, me=0, direct=(True, True, True), depth=1, truth_plane=9)
    assert spec[8:12].tolist() == [0, 0, 0, 0]                               # past the depth its halo reaches


def test_the_shares_add_up_to_the_packet_and_the_guard_sees_every_share_still_to_come():
    register, coefficient = np.array([6.0, -3.0]), np.array([1.0, -1.0])
    assert lts.packet_share((0, 1), register, coefficient)[0] is register
    parts = [lts.packet_share((index, 3), register, coefficient) for index in range(3)]
    np.testing.assert_allclose(sum(share for share, _ in parts), register, rtol=1e-12)
    for index, (_, left) in enumerate(parts):
        np.testing.assert_allclose(left * register, sum(s for s, _ in parts[index:]) * coefficient, rtol=1e-12)


def test_the_blocks_of_a_class_take_the_largest_count_any_of_them_needs():
    agree = lts.ClassCount(3)
    found = {}

    def block(rank, needs):
        found[rank] = [agree(need) for need in needs]

    needs = ([1, 4, 1, 2], [3, 1, 1, 2], [1, 2, 1, 5])
    threads = [threading.Thread(target=block, args=(rank, words)) for rank, words in enumerate(needs)]
    [t.start() for t in threads]
    [t.join(timeout=30) for t in threads]
    assert all(found[rank] == [3, 4, 1, 5] for rank in range(3))


def test_a_class_driver_gets_the_passes_and_a_regional_one_keeps_its_own_step(monkeypatch):
    from woof.hex.cuda_driver import CudaDryDycoreDriver
    driver = object.__new__(CudaDryDycoreDriver)
    driver.regional_v841 = None
    klass = SimpleNamespace(driver=driver, index=0, rate=1, exchanger=Rounds())
    law = lts.install(klass)
    name = "advance_scalar_transport_cuda_v841"
    own = driver._step_device_v841.__func__.__globals__[name]
    assert own.native is CudaDryDycoreDriver._step_device_v841.__globals__[name]
    assert lts.receipt([klass], [law]) == [
        {"class": 0, "rate": 1, "law": "passes as the fixed step takes them", "class_steps_with_more_than_one": 0,
         "most_needed": 1}]
    regional = object.__new__(CudaDryDycoreDriver)
    regional.regional_v841 = object()
    assert "regional" in lts.install(SimpleNamespace(driver=regional, index=0, rate=1, exchanger=Rounds()))
    assert "_step_device_v841" not in vars(regional)
    monkeypatch.setattr(lts._fixed, "enabled", lambda: False)
    held = object.__new__(CudaDryDycoreDriver)
    held.regional_v841 = None
    lts.install(SimpleNamespace(driver=held, index=0, rate=1, exchanger=Rounds()))
    assert "_step_device_v841" not in vars(held)
