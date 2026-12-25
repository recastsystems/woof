# SPDX-License-Identifier: Apache-2.0
"""A region moves its water, cloud and rain in parts when a step's Courant number passes 1 (woof.hex.scalar_substep), as a globe does.

The breakage: a region took one step whatever the number was. A cell then gave more than it held, was set back to zero, and
the difference was new water: 0.47 % of the cloud ice of a 2 h forecast at 2.25 km with a 20 s step."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import scalar_substep as S
from woof.hex.cuda_regional_forecast_v841 import scalar_pull_times
from woof.hex.integration import RKSchedule


def _schedule(seconds=1.):
    return RKSchedule.from_mpas(seconds, order=3, acoustic_substeps=6, dynamics_splits=1)


def test_a_strong_wind_makes_no_water_in_parts(monkeypatch, tmp_path):
    """The region's own fast step on a strip, a cloud in a wind of 1.5 cells a step."""
    import shutil
    if shutil.which("g++") is None:
        pytest.skip("needs g++")
    from woof.hex import numerics
    from region_transport_host import Strip, install
    monkeypatch.setattr(numerics, "_mode", "fast")
    install(monkeypatch, tmp_path)
    strip = Strip()
    cloud = np.zeros((1, strip.levels, strip.cells + 1), "f4")
    cloud[..., 9:12] = [1., 3., 1.]
    uh, ww = strip.flow(1.5)
    rho = np.ones((strip.levels, strip.cells + 1), "f4")
    held = cloud.sum()

    def forecast(count):
        plan, scalars = S.SubstepPlan(count=count, needed=count), cloud
        for part in range(count):
            rho0, rho1, schedule = plan.window(part, rho, rho, _schedule())
            scalars = strip.step(scalars, uh, ww, dt=schedule.full_timestep, rho=(rho0, rho1))
        return scalars
    assert forecast(1).sum() > 1.05 * held           # the breakage: one step makes a twentieth more cloud
    np.testing.assert_allclose(forecast(2).sum(), held, rtol=1e-6)


def _region(seconds=20.):
    return SimpleNamespace(outer_dt=np.float32(seconds), time_integration_order=3)


def test_each_part_is_pulled_for_its_length_to_the_boundary_of_its_time():
    region, schedule, rho = _region(20.), _schedule(20.), np.ones((2, 3), "f4")
    whole = [scalar_pull_times(region, stage) for stage in (1, 2, 3)]
    assert [tuple(map(float, w)) for w in whole] == [(np.float32(20) / np.float32(3),) * 2, (10.,) * 2, (20.,) * 2]
    plan = S.SubstepPlan(count=2, needed=2, region=region)
    seen = []
    for part in range(2):
        plan.window(part, rho, rho, schedule)
        seen.append([tuple(map(float, scalar_pull_times(region, stage))) for stage in (1, 2, 3)])
    assert seen[0] == [(pytest.approx(10 / 3),) * 2, (5., 5.), (10., 10.)]
    assert seen[1] == [(pytest.approx(10 / 3), pytest.approx(10 + 10 / 3)), (5., 15.), (10., 20.)]
    plan.close()
    assert [scalar_pull_times(region, stage) for stage in (1, 2, 3)] == whole


def test_a_step_of_one_part_puts_the_region_back(monkeypatch):
    """A run that goes back to a checkpoint in the middle of a split step finds the region's pull whole again."""
    region = _region()
    region.scalar_part = (3, 4)
    S.SubstepPlan(region=region).window(0, None, None, None)
    assert region.scalar_part == (0, 1)


def test_the_plan_counts_the_cells_the_region_keeps(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    seen = {}

    def counts(cp, ww, rho_old, rho_new, rdzw, dt, **words):
        seen.update(words)
        return 1, 3
    monkeypatch.setattr(S, "_transport_counts", counts)
    region = SimpleNamespace(n_cells_solve=7, bdy_mask_cell="rings")
    driver = SimpleNamespace(regional_v841=region, halo_exchanger_v841=None, _scalar_substep_rdzw="held",
                             atmosphere=SimpleNamespace(mesh="mesh"), config=SimpleNamespace(config_monotonic=True))
    pytest.importorskip("cupy")
    plan = S.plan(driver, None, None, None, _schedule(), uh="uh")
    assert plan.count == 3 and plan.region is region
    assert seen["owned_cells"] == 7 and seen["rings"] == "rings" and seen["horizontal"] == ("mesh", "uh")


@pytest.mark.parametrize("regional", [False, True])
def test_ranks_repeat_the_scalar_rounds_of_a_region(regional):
    from woof.hex.partition_executor_v841 import expected_round_sequence
    from woof.hex.partition_samehost_v841 import SameHostHaloExchanger
    one = expected_round_sequence(regional=regional, fct_parts=2)
    exchanger = SameHostHaloExchanger(SimpleNamespace(rank=0), None, expected_sequence=one)
    exchanger.scalar_comm = SimpleNamespace(allgather=lambda local: [local, (1, 3)])
    assert exchanger.agree_scalar_count((2, 1), 8) == (2, 3)
    passes = [r for r in exchanger._expected if r in "DE"]
    a_pass = [r for r in one if r in "DE"]
    assert passes == a_pass * 3 and len(a_pass) == (9 if regional else 6)
    assert [r for r in exchanger._expected if r not in "DE"] == [r for r in one if r not in "DE"]


@pytest.mark.gpu
def test_the_specified_zone_never_chooses_the_count():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.Device().compute_capability
    except Exception:
        pytest.skip("no card")
    rho = cp.ones((3, 9), "f4")
    ww = cp.zeros((4, 9), "f4")
    rings = cp.asarray([7, 6, 5, 4, 3, 2, 1, 0], "i4")          # one garbage cell more in the arrays
    ww[1, 0] = ww[1, 1] = 5.
    ww[1, 8] = 7.
    ww[1, 2] = 2.
    count = lambda **words: S._transport_counts(cp, ww, rho, rho, cp.ones(3, "f4"), 1., owned_cells=8, **words)[0]
    assert count(rings=rings) == 2 and count() == 5
