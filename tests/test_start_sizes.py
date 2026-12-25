"""``WOOF_START_SIZES``: the first radiation call reads the scheme's own sizes of the start's cloud.

THE BREAKAGE THIS PREVENTS (3.0.19): radiation comes before microphysics in a step, so its first call read the sizes the
state was allocated with.  Snow radiated as flakes of 10 um, 20 to 50 times too opaque, for the first radiation interval.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import start_sizes

SCHEMES = sorted(mp for mp, row in start_sizes.ROWS.items() if row[0] is not start_sizes._own_step)
#: Schemes that make their sizes inside the step: the start's come from one step whose other results are put back.
INSIDE = sorted(set(start_sizes.ROWS) - set(SCHEMES))


@pytest.mark.parametrize("how, on", [({}, True), ({start_sizes.ENV: "0"}, False), ({"GPUWM_NUMERICS": "strict"}, False),
                                     ({"GPUWM_WRF_EXACT": "1"}, False), ({"WOOF_FAST_DEFAULTS": "0"}, False)])
def test_plain_runs_size_the_start_and_reference_runs_do_not(monkeypatch, how, on):
    from woof import correct_mode
    from woof.ad.regional import gates
    from woof.core import regional_speed
    for name in (start_sizes.ENV, "GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: how.get("GPUWM_NUMERICS", "fast"))
    monkeypatch.setattr(correct_mode, "resolution_of", lambda cfg: SimpleNamespace(mode="correct"))
    for name, value in how.items():
        monkeypatch.setenv(name, value)
    assert start_sizes.start_sizes_on(SimpleNamespace()) is on
    monkeypatch.setattr(correct_mode, "resolution_of", lambda cfg: SimpleNamespace(mode=correct_mode.PHYSICS_MODE_EXACT))
    assert start_sizes.start_sizes_on(SimpleNamespace()) is False
    assert start_sizes.ENV in regional_speed.FIXES_ON_BY_DEFAULT_ENVS          # a run that turns it off records it
    assert start_sizes.ENV in gates.fixes_the_tape_keeps_off()


def snowy(cp, mp, **how):
    """A column with droplets below, ice and snow aloft, its driver, and the sizes each of its radiation calls reads."""
    from test_restart import _physics_state
    state, cfg, driver = _physics_state(cp, mp_physics=mp, cu_physics=0, ra_physics=0, ra_lw_physics=4, ra_sw_physics=4,
                                        nz=24, ztop=16000.0, cloud_water=3.0e-4, **how)
    f = cp.float32
    if getattr(state, "qs", None) is not None:
        state.qs[14:20], state.qi[17:21] = f(3.0e-4), f(2.0e-5)
    elif getattr(state, "qi", None) is not None:                                # one kind of ice: P3, ISHMAEL
        state.qi[14:21] = f(3.0e-4)
    else:                                                                       # WSM3: below 0 C cloud is ice and rain is snow
        state.qc[14:20], state.qr[14:20] = f(2.0e-5), f(3.0e-4)
    ice = slice(17, 21) if getattr(state, "qs", None) is not None else slice(14, 21)
    for name, levels, number in (("ni", ice, 3.0e5), ("nc", slice(2, 6), 1.0e8), ("qni", ice, 3.0e5), ("ns", slice(14, 20), 2.0e3),
                                 ("qns", slice(14, 20), 2.0e3), ("qndrop", slice(2, 6), 1.0e8)):
        if getattr(state, name, None) is not None:
            getattr(state, name)[levels] = f(number)
    seen, real = [], driver.radiation_callable

    class Watched:
        def __getattr__(self, name):
            return getattr(real, name)

        def __call__(self, *args, **kwargs):
            seen.append({n: cp.asnumpy(getattr(state, n)) for n in start_sizes.RADII if getattr(state, n, None) is not None})
            return real(*args, **kwargs)
    driver.radiation_callable = Watched()
    return state, cfg, driver, seen


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp", SCHEMES)
def test_the_first_radiation_call_reads_the_sizes_the_scheme_gives(monkeypatch, mp):
    import cupy as cp
    from woof.core.dycore import run_steps
    monkeypatch.setattr(start_sizes, "start_sizes_on", lambda cfg: False)
    state, cfg, driver, seen = snowy(cp, mp, dt=0.1)
    run_steps(state, cfg, 1)
    assert len(seen) == 1 and np.ptp(seen[0]["effs"]) == 0 and seen[0]["effs"].max() <= 25.0     # WRF's first call
    monkeypatch.setattr(start_sizes, "start_sizes_on", lambda cfg: True)
    state, cfg, driver, seen = snowy(cp, mp, dt=0.1)
    start = {n: cp.asnumpy(getattr(state, n)) for n in ("qc", "qi", "qs")}
    run_steps(state, cfg, 1)
    after = {n: cp.asnumpy(getattr(state, n)) for n in start_sizes.RADII}      # what the scheme left a moment later
    assert len(seen) == 1
    for mass, radius in (("qs", "effs"), ("qi", "effi")):
        inside = start[mass] > 0
        inside[1:-1] &= (start[mass][:-2] > 0) & (start[mass][2:] > 0)          # away from the edges, where a step moves mass
        first, left = seen[0][radius][inside], after[radius][inside]
        assert np.median(np.abs(first / left - 1.0)) < 0.03, (radius, np.median(first), np.median(left))
    droplets = seen[0]["effc"][start["qc"] > 0]                                 # these evaporate in the step: a fair size
    assert 3.0 < droplets.min() and droplets.max() < 30.0
    print(mp, {n: float(np.median(seen[0][n][start[q] > 0])) for q, n in (("qs", "effs"), ("qi", "effi"), ("qc", "effc"))})
    assert np.median(seen[0]["effs"][start["qs"] > 0]) > 30.0                  # the background is 9.99 um


def _everything(cp, state):
    held = {name: value for name, value in vars(state).items() if isinstance(value, cp.ndarray)}
    held.update({slot: value for slot, value in state._scratch.items() if slot.startswith(("mp_rain", "mp_snow", "mp_graup", "mp_hail", "mp_sr"))})
    return {name: cp.asnumpy(value) for name, value in held.items()}


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp", INSIDE)
def test_a_scheme_that_sizes_inside_its_step_sizes_the_start_and_leaves_the_rest(monkeypatch, mp):
    import cupy as cp
    from woof.core.dycore import run_steps
    from woof.core.physics import _prepare_atmosphere
    monkeypatch.setattr(start_sizes, "start_sizes_on", lambda cfg: True)
    state, cfg, driver, seen = snowy(cp, mp, dt=1.0)
    before = _everything(cp, state)
    numbers = {n: v for n, v in vars(state).items() if isinstance(v, (int, float))}
    assert start_sizes.fill(state, cfg, _prepare_atmosphere(state)) is True
    after = _everything(cp, state)
    changed = sorted(n for n in after if not np.array_equal(after[n], before.get(n, np.zeros_like(after[n])), equal_nan=True))
    assert set(changed) <= set(start_sizes.RADII), changed
    plain = {n: v for n, v in vars(state).items() if isinstance(v, (int, float))}
    assert plain == numbers                                                     # P3 counts its steps on the state
    state, cfg, driver, seen = snowy(cp, mp, dt=1.0)
    run_steps(state, cfg, 1)
    left = {n: cp.asnumpy(getattr(state, n)) for n in seen[0]}
    judged = []
    kinds = (("qr", "effs"), ("qc", "effi")) if mp == 3 else (("qs", "effs"), ("qi", "effi"))
    stays = {n: cp.asnumpy(getattr(state, n)) > 0 for n, _ in kinds if getattr(state, n, None) is not None}
    for mass, radius in kinds:
        if before.get(mass) is None or radius not in left:
            continue
        inside = (before[mass] > 0) & stays[mass]                               # Goddard's sublimates dry ice in one step
        inside[1:-1] &= (before[mass][:-2] > 0) & (before[mass][2:] > 0)
        if mp == 3:
            inside[:14] = False                                                 # the warm cloud
        if not inside.any():
            continue
        judged.append(radius)
        first, then = seen[0][radius][inside], left[radius][inside]
        print(mp, radius, float(np.median(first)), float(np.median(then)), "background", float(before[radius].flat[0]))
        assert np.median(np.abs(first / then - 1.0)) < 0.05
        assert np.ptp(before[radius]) == 0 and np.median(first) != before[radius].flat[0]
    assert judged


@requires_gpu
@pytest.mark.gpu
def test_a_run_that_brings_its_sizes_keeps_them_and_droplets_without_a_number_stay_unsized(monkeypatch):
    import cupy as cp
    from woof.core.physics import _prepare_atmosphere
    monkeypatch.setattr(start_sizes, "start_sizes_on", lambda cfg: True)
    state, cfg, driver, seen = snowy(cp, 28)
    state.effs[15] = cp.float32(123.0)                                          # a checkpoint's, a moved region's
    brought = cp.asnumpy(state.effs)
    assert start_sizes.fill(state, cfg, _prepare_atmosphere(state)) is False
    np.testing.assert_array_equal(cp.asnumpy(state.effs), brought)
    state.effs[...] = cp.float32(9.99)
    state.nc[:, :, :3] = cp.float32(0.0)
    assert start_sizes.fill(state, cfg, _prepare_atmosphere(state)) is True
    droplets = cp.asnumpy(state.effc)[2:6]
    assert np.all(droplets[:, :, :3] == np.float32(2.49)) and np.all(droplets[:, :, 3:] > 3.0)
