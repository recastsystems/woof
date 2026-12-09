"""Two ranks on the located per-step refresh match the one-card run, and stop walking.

After every step ``MultiGPUDomain.refresh_rank`` re-derives each rank's carrier
inventory, because the driver re-binds some carriers every step.  It used to
walk the whole restart classification for it (1.5 to 4.0 ms per rank per step
on the 3 km cases); it now reads each carrier where restart's manifest
builders read it (``tilestream.physics_inventory.carrier_locators``), after a
build walk and ``LOCATED_REFRESH_CHECKS`` checked walks.

THE BREAKAGES THIS PINS, on the gate grid with real physics, an adaptive dt
change at mid-run and both suite families: a located refresh that does not
follow a re-bind (after every refresh the test takes the full walk on the same
state and requires each carrier the rank's seams will read to BE the array the
walk finds; the gate's digest alone cannot see a stale pointer here, because
the carriers that are re-bound every step do not change a value through their
seam halo on these rungs), a split run whose carriers and canonical digest
leave the one-card run's (``tilestream.ranks_gate.integrate`` refuses that),
and a split run that still walks on every step.
"""
import threading

import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("rung", ["lean", "mynn"])
def test_two_ranks_on_located_refresh_match_the_resident_run(monkeypatch, rung):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    from tilestream import multigpu, physics_inventory
    from tilestream.ranks_gate import config, integrate

    from woof.core.chem_history import pointer_inventory

    walked = threading.local()
    walk = physics_inventory.streaming_manifest

    def streaming_manifest(state):
        if not getattr(walked, "probing", False):
            walked.n = getattr(walked, "n", 0) + 1
        return walk(state)

    monkeypatch.setattr(physics_inventory, "streaming_manifest", streaming_manifest)
    rows = []
    stale = []
    refresh = multigpu.MultiGPUDomain.refresh_rank

    def refresh_rank(self, g):
        before = getattr(walked, "n", 0)
        refresh(self, g)
        rows.append((g, getattr(walked, "n", 0) != before))
        # The walk on the same state, not counted as one of the run's walks:
        # every carrier the seams read must be the array the walk finds now.
        walked.probing = True
        try:
            with pointer_inventory():
                truth = self.inventory_fn(self.states[g])
        finally:
            walked.probing = False
        held = self.arrays[g]
        names = [name for name, arr in truth.items() if held[name] is not arr]
        if names:
            stale.append((g, len(rows), names[:4]))

    monkeypatch.setattr(multigpu.MultiGPUDomain, "refresh_rank", refresh_rank)
    steps = 12
    # Raises unless every ranked carrier, the scalars and the canonical digest
    # equal the resident run's after the 12 steps (dt halves at step 6).
    result = integrate(config(96, 80, 12, rung=rung), grid=(1, 2), mode="threads",
                       nsteps=steps, devices=[0])
    assert result["completed_steps"] == steps
    assert stale == [], f"refreshes left carriers on arrays the walk no longer finds: {stale[:3]}"
    checks = multigpu.MultiGPUDomain.LOCATED_REFRESH_CHECKS
    for g in (0, 1):
        walks = [walked_now for rank, walked_now in rows if rank == g]
        assert len(walks) == steps
        assert walks[:1 + checks] == [True] * (1 + checks)
        assert not any(walks[1 + checks:]), (
            f"rank {g} walked on {sum(walks[1 + checks:])} of its "
            f"{steps - 1 - checks} located refreshes")
