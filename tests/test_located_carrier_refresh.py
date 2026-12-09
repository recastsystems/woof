"""A split run's per-step refresh reads each carrier where it lives, not by the walk.

After every step of every rank, ``MultiGPUDomain.refresh_rank`` re-derives the
rank's carrier inventory, because the driver re-binds some carriers every step
(``refresh_arrays`` docstring: the six ``driver/pbl_tendencies/*``).  The walk
that did it classifies every attribute and scratch slot again: 1.5 to 4.0 ms
per rank per step on the 3 km cases, on the stepping thread.  The refresh now
reads each carrier from the place restart's manifest builders read it
(``tilestream.physics_inventory.carrier_locators``).

THE BREAKAGES THESE PIN: a refresh that walks on every step (the cost); a
re-bind the reads do not follow (a seam packs and unpacks an array the carrier
has left, memory the pool may have handed to another array); a carrier no read
reaches that is served anyway; and a read that has drifted from the walk going
unrefused.  CPU only: plain arrays stand in for device arrays, the refresh
moves no bytes.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import multigpu


def _plane():
    return np.zeros((4, 5), np.float32)


def _state():
    """The four homes of the physics_inventory docstring, one carrier or more each."""
    state = SimpleNamespace(
        u=np.zeros((3, 4, 6), np.float32), ww_pp=np.zeros((4, 4, 5), np.float32),
        _scratch={"mp_rainnc": _plane()})
    state.physics = SimpleNamespace(
        fields={"ust": _plane(), "tsk": _plane()},
        rthratenlw=np.zeros((3, 4, 5), np.float32), _pending_rainbl=_plane(),
        olr=_plane(), tsk_held=_plane(),
        pbl_tendencies=SimpleNamespace(ru=np.zeros((3, 4, 6), np.float32),
                                       rtheta=np.zeros((3, 4, 5), np.float32)),
        cumulus_callable=SimpleNamespace(w0avg=np.zeros((4, 4, 5), np.float32)))
    return state


def _manifest(state):
    """Keys and reads as woof/io/restart.py's manifest builders make them."""
    driver = state.physics
    return {
        "state/u": state.u, "acoustic/ww_pp": state.ww_pp,
        "scratch/mp_rainnc": state._scratch["mp_rainnc"],
        "fields/ust": driver.fields["ust"], "fields/tsk": driver.fields["tsk"],
        "driver/rthratenlw": driver.rthratenlw,
        "driver/pending_rainbl": driver._pending_rainbl,
        "diag/olr": driver.olr, "held/tsk_held": driver.tsk_held,
        "driver/pbl_tendencies/ru": driver.pbl_tendencies.ru,
        "driver/pbl_tendencies/rtheta": driver.pbl_tendencies.rtheta,
        "cumulus/w0avg": driver.cumulus_callable.w0avg,
    }


def _domain(states, manifest=_manifest):
    dom = multigpu.MultiGPUDomain.__new__(multigpu.MultiGPUDomain)
    walks = []

    def inventory_fn(state, names=None):
        walks.append(id(state))
        return {key: value for key, value in sorted(manifest(state).items())}

    dom.states = list(states)
    dom.inventory_fn = inventory_fn
    dom.arrays = [inventory_fn(state) for state in dom.states]
    dom.names = list(dom.arrays[0])
    walks.clear()
    return dom, walks


def test_every_manifest_family_is_located():
    from tilestream.physics_inventory import carrier_locators

    state = _state()
    located, unlocated = carrier_locators(state, _manifest(state))
    assert unlocated == []
    assert sorted(located) == sorted(_manifest(state))
    for key, read in located.items():
        assert read(state) is _manifest(state)[key], key


def test_the_per_step_refresh_stops_walking_after_its_checks():
    """One walk builds the reads and LOCATED_REFRESH_CHECKS walks check them;
    every later per-step refresh walks no more.  At the 3.0.11 base every
    refresh walked (1.5 to 4.0 ms per rank per step on the 3 km cases)."""
    states = [_state(), _state()]
    dom, walks = _domain(states)
    steps = 8
    for _ in range(steps):
        for g in range(2):
            dom.refresh_rank(g)
    # getattr: the 3.0.11 base has no checks and must fail on the count.
    per_rank = 1 + getattr(multigpu.MultiGPUDomain, "LOCATED_REFRESH_CHECKS", 2)
    assert [walks.count(id(s)) for s in states] == [per_rank, per_rank], (
        f"{len(walks)} walks in {steps} steps of two ranks")


def test_rebinds_in_every_home_are_followed_without_a_walk():
    state = _state()
    dom, walks = _domain([state])
    for _ in range(1 + dom.LOCATED_REFRESH_CHECKS):
        dom.refresh_rank(0)
    walks.clear()
    before = dom.arrays[0]
    snapshot = dict(before)
    driver = state.physics
    state.u = np.ones_like(state.u)
    state._scratch["mp_rainnc"] = np.ones_like(state._scratch["mp_rainnc"])
    driver.fields["ust"] = np.ones_like(driver.fields["ust"])
    driver.rthratenlw = np.ones_like(driver.rthratenlw)
    driver._pending_rainbl = np.ones_like(driver._pending_rainbl)
    # The whole tendency container replaced, as a rebuild of it would.
    driver.pbl_tendencies = SimpleNamespace(
        ru=np.ones_like(driver.pbl_tendencies.ru),
        rtheta=np.ones_like(driver.pbl_tendencies.rtheta))
    dom.refresh_rank(0)
    assert walks == []
    for key, value in _manifest(state).items():
        assert dom.arrays[0][key] is value, key
    # The previous inventory is replaced, not edited, as the walk replaced it.
    assert dom.arrays[0] is not before
    assert all(before[key] is snapshot[key] for key in snapshot)
    assert list(dom.arrays[0]) == dom.names


def test_a_carrier_no_read_reaches_keeps_the_walk():
    def manifest(state):
        rows = _manifest(state)
        rows["chem/smoke"] = state.smoke
        return rows

    state = _state()
    state.smoke = _plane()
    dom, walks = _domain([state], manifest)
    for _ in range(6):
        dom.refresh_rank(0)
    assert len(walks) == 6


def test_a_read_that_lost_its_carrier_is_refused_at_the_next_walk():
    """The walk at a drain, checkpoint or frame re-checks every read."""
    moved = {"on": False}

    def manifest(state):
        rows = _manifest(state)
        if moved["on"]:
            rows["fields/ust"] = state.physics.ust_elsewhere
        return rows

    state = _state()
    dom, _ = _domain([state], manifest)
    for _ in range(1 + dom.LOCATED_REFRESH_CHECKS + 2):
        dom.refresh_rank(0)
    state.physics.ust_elsewhere = _plane()
    moved["on"] = True
    with pytest.raises(multigpu.MultiGPUError, match="'fields/ust' is no longer where"):
        dom.refresh_arrays()


def test_a_read_that_disagrees_while_checked_returns_the_rank_to_the_walk():
    """No step has used the reads while they are checked, so a disagreement
    there ends nothing: the walk's array is taken and the walk serves every
    later step.  A refusal here would end a forecast the walk runs correctly."""
    calls = {"n": 0}

    def manifest(state):
        calls["n"] += 1
        rows = _manifest(state)
        if calls["n"] > 2:  # after the construction walk and the one that built the reads
            rows["diag/olr"] = state.physics.olr_copy
        return rows

    state = _state()
    state.physics.olr_copy = _plane()
    dom, walks = _domain([state], manifest)
    dom.refresh_rank(0)  # builds
    dom.refresh_rank(0)  # first check: disagrees
    assert dom.arrays[0]["diag/olr"] is state.physics.olr_copy
    walks.clear()
    for _ in range(4):
        dom.refresh_rank(0)
    assert len(walks) == 4
    dom.refresh_arrays()


def test_a_vanished_or_reshaped_carrier_is_refused_per_step():
    state = _state()
    dom, _ = _domain([state])
    for _ in range(1 + dom.LOCATED_REFRESH_CHECKS):
        dom.refresh_rank(0)
    state.physics.fields["ust"] = np.zeros((5, 5), np.float32)
    with pytest.raises(multigpu.MultiGPUError, match="'fields/ust' changed from"):
        dom.refresh_rank(0)
    state.physics.fields.pop("ust")
    with pytest.raises(multigpu.MultiGPUError, match="'fields/ust'.*vanished"):
        dom.refresh_rank(0)
