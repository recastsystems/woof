"""A [tiles] run of hail-aware Thompson (mp 38) publishes the resident rows.

THE DEFECT.  GRAUPEL_MVD, GRAUPEL_MVD_MAX and GRAUPEL_DENSITY are written by
``stash_hail_size`` into three scratch slots (at initialization and on every
output-due reflectivity call) and published from them.  The tile transport
carried P3's output-only rows but not these, so the streamed frame plan could
not publish them and every ``[tiles]`` run of ``mp_physics = 38`` refused at
its start (3 km Plains case, 280 x 260 x 49).  The halves that need no card
are in ``tests/test_p3_streamed_inventory.py``, which also holds this file's
ROWS to ``woof.io.history_layout.THOMPSON_HAIL_SIZE_DIAGNOSTICS``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]

NX, NY, NZ = 60, 52, 40

#: (history row, scratch slot), written out so the test reads the same on a
#: tree that does not have the shared tuple.
ROWS = (("GRAUPEL_MVD", "mp_thompson_graupel_mvd"),
        ("GRAUPEL_MVD_MAX", "mp_thompson_graupel_mvd_max"),
        ("GRAUPEL_DENSITY", "mp_thompson_graupel_density"))
KEYS = tuple(f"diag/{name}" for name, _ in ROWS)


def _hail_state(seed=38):
    """An mp 38 state with graupel-hail in it, stashed as initialization does."""
    from woof.core.streaming import prime_lazy_carriers
    from woof.core.thompson_aerosol_state import stash_hail_size
    from tilestream import harness, physics_inventory

    cfg = harness.make_config(
        NX, NY, NZ, moist=True, mp_physics=38, ztop=20000.0,
        km_opt=4, sf_sfclay_physics=91)
    state, _ = physics_inventory.default_builder(cfg, 7)
    rng = np.random.default_rng(seed)
    shape = state.qg.shape
    qg = rng.uniform(0.0, 4e-3, shape) * (rng.uniform(size=shape) < 0.3)
    density = rng.uniform(300.0, 900.0, shape)
    state.qg[...] = cp.asarray(qg.astype(np.float32))
    state.ng[...] = cp.asarray((qg * rng.uniform(1e3, 1e6, shape)).astype(np.float32))
    state.qvolg[...] = cp.asarray((qg / density).astype(np.float32))
    stash_hail_size(state)
    prime_lazy_carriers(state, cfg)
    return state, cfg


def test_a_streamed_mp38_frame_plan_publishes_the_size_rows():
    """The refusal itself: the frame plan of a store built by the streamed
    inventory rule has nothing it cannot publish, and serves the three rows
    from the store."""
    from woof.core import streaming
    from tilestream import output

    state, _ = _hail_state()
    store_keys = streaming.streamed_store_inventory()(state, None).keys()
    plan = output.frame_plan(state, extra_available=store_keys)
    assert tuple(plan.unavailable) == ()
    for name, _ in ROWS:
        assert plan.origin[name] == f"diag/{name}"


def test_a_tile_buffer_holds_the_size_rows_before_its_first_sweep():
    """The store and the buffers are compared key for key before the first
    step; a buffer made the way the go route makes one holds the three rows."""
    from woof.core import streaming
    from tilestream import driver

    state, cfg = _hail_state()
    tile = driver.make_physics_tile_state(cfg, warmup=0)
    streaming.prime_lazy_carriers(tile, cfg)
    inventory = streaming.streamed_store_inventory()
    assert set(KEYS) <= set(inventory(tile, None))
    assert set(inventory(tile, None)) == set(inventory(state, None))


def test_priming_makes_the_size_rows_where_no_initialization_did():
    """A prepared slab or buffer the scheme's initialization never stashed
    gets the three rows from the scheme's own diagnosis of its state."""
    from woof.core import streaming

    state, cfg = _hail_state()
    want = {slot: cp.asnumpy(state.existing_scratch(slot)) for _, slot in ROWS}
    for _, slot in ROWS:
        state._scratch.pop(slot)
    assert state.existing_scratch("mp_thompson_graupel_mvd") is None
    primed = streaming.prime_lazy_carriers(state, cfg)
    assert set(KEYS) <= set(primed)
    for _, slot in ROWS:
        assert cp.asnumpy(state.existing_scratch(slot)).tobytes() == want[slot].tobytes()
    # A state that holds them keeps its own values.
    assert not set(KEYS) & set(streaming.prime_lazy_carriers(state, cfg))


@pytest.mark.parametrize("nbuffers", (1, 2))
def test_tiled_mp38_size_rows_are_the_resident_rows(nbuffers):
    """Every step output-due, so every tile recomputes the rows on its own
    window; the store ends holding the resident run's words, carriers and
    the three rows alike."""
    from woof.core import refl, streaming
    from tilestream import driver, harness, physics_inventory

    nsteps = 2
    state, cfg = _hail_state()
    inventory = streaming.streamed_store_inventory()
    start = {key: cp.asnumpy(value) for key, value in inventory(state, None).items()}
    assert set(KEYS) <= set(start)
    scalars = physics_inventory.carrier_scalars(state)
    for _ in range(nsteps):
        harness.run_steps(state, cfg, 1, refl_10cm_due=True)
        refl.consume_refl_10cm(state)
    cp.cuda.runtime.deviceSynchronize()
    keys = sorted(physics_inventory.carrier_inventory(state)) + list(KEYS)
    live = inventory(state, None)
    want = {key: cp.asnumpy(live[key]) for key in keys}
    for key in KEYS:
        # The rows moved: the stash ran on the stepped state.
        assert want[key].tobytes() != start[key].tobytes()
    del state, live

    def factory(tile_cfg):
        tile = driver.make_physics_tile_state(tile_cfg)
        streaming.prime_lazy_carriers(tile, tile_cfg)
        return tile

    store = {key: cp.asarray(value) for key, value in start.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        driver.run_tiled(
            store, cfg, 20, 26, halo=harness.halo_radius(cfg), nsteps=nsteps,
            nbuffers=nbuffers, inventory_fn=inventory, nz=NZ,
            tile_state_factory=factory, scalars=scalars,
            step_kwargs={"refl_10cm_due": True},
            post_step_hook=streaming.refl_handoff_hook())
    cp.cuda.runtime.deviceSynchronize()
    differ = [key for key in keys
              if want[key].tobytes() != cp.asnumpy(store[key]).tobytes()]
    assert differ == []
